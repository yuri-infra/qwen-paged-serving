"""
整块对齐压缩前缀树 (Block-Keyed Radix Tree) + `heapq` 最小堆 O(log N) 驱逐 + 边尾按需局部切分 + CoW 锁降级

核心工程设计：
1. 整块元组键控（`BlockKey = Tuple[int, ...]`）：
   以 `block_size` 个 Token 的元组作为 `children` 字典哈希键，从根源消除亚块级分叉（首 Token 相同但不足一整块）的槽位冲突。
2. 惰性最小堆 LRU 驱逐 + 边尾按需切分（`heapq` + Partial Edge-Tail Splitting）：
   - 维护 `_leaf_heap` 最小堆追踪所有 `ref_counter == 0` 的叶子节点（`O(log N)` 弹出最久未访问叶子，替代全树 DFS 排序）；
   - 当待淘汰叶子边持有 `M` 个块而调用方仅需释放 `K < M` 个块时，**仅从边尾截断释放最后 `K` 个冷块**，保留前 `M - K` 个热前缀块留在树中！
3. 写时复制（CoW）同步锁降级（`downgrade_lock_to_prefix_blocks`）：
   当活跃请求因 CoW 将共享尾块替换为私有新块而脱离原树节点尾块时，原位分裂并降级其 `matched_node` 引用锁至实际仍在共享的前缀块，
   彻底消除“请求已脱离旧块却仍锁死树叶子导致单请求紧缩显存自爆”的僵尸锁缺陷。
"""

import heapq
import time
from typing import Optional

from .block_manager import PagedBlockManager

BlockKey = tuple[int, ...]


class RadixTreeNode:
    """Radix Tree 节点：每条入边存储整块对齐的 Token 子序列及其对应的物理 Block IDs"""

    def __init__(
        self,
        edge_tokens: list[int],
        block_ids: list[int],
        parent: Optional["RadixTreeNode"] = None,
    ):
        self.edge_tokens: list[int] = list(edge_tokens)
        self.block_ids: list[int] = list(block_ids)
        self.children: dict[BlockKey, RadixTreeNode] = {}
        self.parent: RadixTreeNode | None = parent
        self.ref_counter: int = 0
        self.last_accessed_time: float = time.monotonic()

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class RadixTree:
    """支持最长公共前缀匹配、`heapq` 最小堆按需边尾切分驱逐与 CoW 锁降级的前缀缓存树"""

    def __init__(self, block_manager: PagedBlockManager):
        self.block_manager = block_manager
        self.block_size = block_manager.block_size
        self.root = RadixTreeNode(edge_tokens=[], block_ids=[], parent=None)
        self._cached_blocks_count: int = 0
        self._heap_seq: int = 0
        self._leaf_heap: list[tuple[float, int, RadixTreeNode]] = []

    @property
    def cached_blocks_count(self) -> int:
        return self._cached_blocks_count

    def _make_block_key(self, tokens: list[int], offset: int = 0) -> BlockKey:
        return tuple(tokens[offset : offset + self.block_size])

    def _push_if_evictable_leaf(self, node: RadixTreeNode | None) -> None:
        if (
            node is not None
            and node is not self.root
            and node.parent is not None
            and node.is_leaf
            and node.ref_counter == 0
        ):
            self._heap_seq += 1
            heapq.heappush(
                self._leaf_heap, (node.last_accessed_time, self._heap_seq, node)
            )

    def lock_ref(self, node: RadixTreeNode | None) -> None:
        """沿祖先链向上递增引用计数，锁定该前缀路径上的全部物理块不被 LRU 驱逐"""
        curr = node
        while curr is not None and curr is not self.root:
            curr.ref_counter += 1
            curr = curr.parent

    def unlock_ref(self, node: RadixTreeNode | None) -> None:
        """沿祖先链递减引用计数；若某叶子节点引用归零，立即推入最小淘汰堆"""
        curr = node
        while curr is not None and curr is not self.root:
            assert curr.ref_counter > 0, "RadixTreeNode 引用计数下溢异常"
            curr.ref_counter -= 1
            if curr.ref_counter == 0 and curr.is_leaf:
                self._push_if_evictable_leaf(curr)
            curr = curr.parent

    def _chain_from_root(self, node: RadixTreeNode | None) -> list[RadixTreeNode]:
        chain: list[RadixTreeNode] = []
        curr = node
        while curr is not None and curr is not self.root:
            chain.append(curr)
            curr = curr.parent
        chain.reverse()
        return chain

    def downgrade_lock_to_prefix_blocks(
        self,
        locked_node: RadixTreeNode | None,
        keep_blocks: int,
    ) -> RadixTreeNode | None:
        """
        当请求对第 `keep_blocks` 个物理块触发写时复制（CoW）脱钩后，
        将原本锁定在 `locked_node` 上的引用锁精确降级至前 `keep_blocks` 个共享块（必要时分裂边），
        使脱钩后的尾部块立即恢复 `ref_counter == 0` 可被 LRU 回收！
        """
        if locked_node is None or locked_node is self.root:
            return self.root
        if keep_blocks <= 0:
            self.unlock_ref(locked_node)
            return self.root

        chain = self._chain_from_root(locked_node)
        total_blks = sum(len(n.block_ids) for n in chain)
        if keep_blocks >= total_blks:
            return locked_node

        # 先全链解锁，再精确锁定前 keep_blocks 个块对应的节点
        self.unlock_ref(locked_node)

        acc = 0
        parent = self.root
        for n in chain:
            n_len = len(n.block_ids)
            if acc + n_len == keep_blocks:
                self.lock_ref(n)
                return n
            if acc + n_len > keep_blocks:
                split_cnt = keep_blocks - acc
                ekey = self._make_block_key(n.edge_tokens, 0)
                split_node = self._split_child_at_block_boundary(
                    parent, ekey, n, split_cnt
                )
                self._push_if_evictable_leaf(n)
                self.lock_ref(split_node)
                return split_node
            acc += n_len
            parent = n

        return self.root

    def count_matching_blocks_on_path(
        self,
        target_node: RadixTreeNode | None,
        block_table: list[int],
    ) -> int:
        """统计 `root -> target_node` 路径上与请求当前 `block_table` 实际物理块 ID 一致的前缀块数"""
        if target_node is None or target_node is self.root:
            return 0
        chain = self._chain_from_root(target_node)
        matched = 0
        for n in chain:
            for bid in n.block_ids:
                if matched < len(block_table) and block_table[matched] == bid:
                    matched += 1
                else:
                    return matched
        return matched

    def match_prefix(
        self, tokens: list[int]
    ) -> tuple[list[int], list[int], RadixTreeNode]:
        """检索与输入 tokens 重合的最长整块对齐前缀（必要时在整块边界原位分裂）"""
        aligned_limit = (len(tokens) // self.block_size) * self.block_size
        if aligned_limit == 0:
            return [], [], self.root

        curr = self.root
        matched_tokens: list[int] = []
        matched_blocks: list[int] = []
        idx = 0
        now = time.monotonic()

        while idx < aligned_limit:
            bkey = self._make_block_key(tokens, idx)
            child = curr.children.get(bkey)
            if child is None:
                break

            edge = child.edge_tokens
            num_edge_blocks = len(child.block_ids)
            max_blocks = min(num_edge_blocks, (aligned_limit - idx) // self.block_size)

            matched_blk_cnt = 1
            while matched_blk_cnt < max_blocks:
                s = matched_blk_cnt * self.block_size
                e = s + self.block_size
                if edge[s:e] == tokens[idx + s : idx + e]:
                    matched_blk_cnt += 1
                else:
                    break

            if matched_blk_cnt == num_edge_blocks:
                matched_tokens.extend(edge)
                matched_blocks.extend(child.block_ids)
                child.last_accessed_time = now
                curr = child
                idx += len(edge)
            else:
                split_node = self._split_child_at_block_boundary(
                    curr, bkey, child, matched_blk_cnt
                )
                split_node.last_accessed_time = now
                matched_tokens.extend(split_node.edge_tokens)
                matched_blocks.extend(split_node.block_ids)
                curr = split_node
                break

        return matched_tokens, matched_blocks, curr

    def _split_child_at_block_boundary(
        self,
        parent: RadixTreeNode,
        edge_key: BlockKey,
        child: RadixTreeNode,
        split_blocks_count: int,
    ) -> RadixTreeNode:
        split_len = split_blocks_count * self.block_size
        assert 0 < split_len < len(child.edge_tokens)

        split_tokens = child.edge_tokens[:split_len]
        split_blocks = child.block_ids[:split_blocks_count]
        rem_tokens = child.edge_tokens[split_len:]
        rem_blocks = child.block_ids[split_blocks_count:]

        split_node = RadixTreeNode(split_tokens, split_blocks, parent=parent)
        split_node.ref_counter = child.ref_counter
        split_node.last_accessed_time = child.last_accessed_time

        child.edge_tokens = rem_tokens
        child.block_ids = rem_blocks
        child.parent = split_node
        rem_key = self._make_block_key(rem_tokens, 0)
        split_node.children[rem_key] = child

        parent.children[edge_key] = split_node
        return split_node

    def insert_sequence(self, tokens: list[int], block_ids: list[int]) -> RadixTreeNode:
        """将已完成 Prefill 计算的整块对齐序列注册进 RadixTree，并将新叶子推入最小堆"""
        num_full_blocks = len(tokens) // self.block_size
        if num_full_blocks == 0:
            return self.root
        assert len(block_ids) >= num_full_blocks

        aligned_tokens = tokens[: num_full_blocks * self.block_size]
        aligned_blocks = block_ids[:num_full_blocks]

        curr = self.root
        idx = 0
        b_idx = 0
        now = time.monotonic()

        while idx < len(aligned_tokens):
            bkey = self._make_block_key(aligned_tokens, idx)
            child = curr.children.get(bkey)

            if child is None:
                new_toks = aligned_tokens[idx:]
                new_blks = aligned_blocks[b_idx:]
                for bid in new_blks:
                    self.block_manager.add_ref(bid)
                self._cached_blocks_count += len(new_blks)
                leaf = RadixTreeNode(new_toks, new_blks, parent=curr)
                leaf.last_accessed_time = now
                curr.children[bkey] = leaf
                self._push_if_evictable_leaf(leaf)
                return leaf

            edge = child.edge_tokens
            num_edge_blocks = len(child.block_ids)
            rem_input_blocks = (len(aligned_tokens) - idx) // self.block_size
            max_blocks = min(num_edge_blocks, rem_input_blocks)

            matched_blk_cnt = 1
            while matched_blk_cnt < max_blocks:
                s = matched_blk_cnt * self.block_size
                e = s + self.block_size
                if edge[s:e] == aligned_tokens[idx + s : idx + e]:
                    matched_blk_cnt += 1
                else:
                    break

            if matched_blk_cnt == num_edge_blocks:
                if child.ref_counter == 0:
                    for k in range(num_edge_blocks):
                        new_bid = aligned_blocks[b_idx + k]
                        old_bid = child.block_ids[k]
                        if old_bid != new_bid:
                            self.block_manager.add_ref(new_bid)
                            self.block_manager.free_block(old_bid)
                            child.block_ids[k] = new_bid
                child.last_accessed_time = now
                curr = child
                idx += len(edge)
                b_idx += num_edge_blocks
            else:
                if child.ref_counter == 0:
                    for k in range(matched_blk_cnt):
                        new_bid = aligned_blocks[b_idx + k]
                        old_bid = child.block_ids[k]
                        if old_bid != new_bid:
                            self.block_manager.add_ref(new_bid)
                            self.block_manager.free_block(old_bid)
                            child.block_ids[k] = new_bid
                split_node = self._split_child_at_block_boundary(
                    curr, bkey, child, matched_blk_cnt
                )
                split_node.last_accessed_time = now
                self._push_if_evictable_leaf(child)
                curr = split_node
                idx += matched_blk_cnt * self.block_size
                b_idx += matched_blk_cnt

                if idx < len(aligned_tokens):
                    rem_toks = aligned_tokens[idx:]
                    rem_blks = aligned_blocks[b_idx:]
                    rem_key = self._make_block_key(rem_toks, 0)
                    for bid in rem_blks:
                        self.block_manager.add_ref(bid)
                    self._cached_blocks_count += len(rem_blks)
                    new_leaf = RadixTreeNode(rem_toks, rem_blks, parent=curr)
                    new_leaf.last_accessed_time = now
                    curr.children[rem_key] = new_leaf
                    self._push_if_evictable_leaf(new_leaf)
                    return new_leaf
                return curr

        return curr

    def evict_lru_nodes(self, num_blocks_to_free: int) -> int:
        """
        【基于 `heapq` 最小堆 + 边尾按需局部截断的自底向上 LRU 驱逐】：
        - O(log N) 弹出最久未访问的无引用叶子；
        - 若该叶子持有的块数多于当前尚需释放的块数 `rem_needed`，仅从边尾截断释放 `rem_needed` 个物理块，
          保留前半段公共前缀继续驻留树中！
        """
        if num_blocks_to_free <= 0:
            return 0

        freed_blocks = 0
        while freed_blocks < num_blocks_to_free:
            victim: RadixTreeNode | None = None
            while self._leaf_heap:
                ts, _, cand = heapq.heappop(self._leaf_heap)
                if cand.parent is None or not cand.is_leaf or cand.ref_counter > 0:
                    continue
                if cand.last_accessed_time != ts:
                    self._push_if_evictable_leaf(cand)
                    continue
                victim = cand
                break

            if victim is None:
                break

            rem_needed = num_blocks_to_free - freed_blocks
            n_blks = len(victim.block_ids)

            if n_blks > rem_needed:
                # 边尾按需局部切分：仅淘汰尾部 rem_needed 个块，保住头部高频前缀！
                keep_cnt = n_blks - rem_needed
                tail_bids = victim.block_ids[keep_cnt:]
                for bid in tail_bids:
                    self.block_manager.free_block(bid)
                    freed_blocks += 1
                    self._cached_blocks_count -= 1
                victim.edge_tokens = victim.edge_tokens[: keep_cnt * self.block_size]
                victim.block_ids = victim.block_ids[:keep_cnt]
                self._push_if_evictable_leaf(victim)
            else:
                for bid in victim.block_ids:
                    self.block_manager.free_block(bid)
                    freed_blocks += 1
                    self._cached_blocks_count -= 1

                parent = victim.parent
                if parent is not None:
                    vkey = self._make_block_key(victim.edge_tokens, 0)
                    if parent.children.get(vkey) is victim:
                        del parent.children[vkey]
                    victim.parent = None
                    # 父节点在全部子节点被驱逐后若退化为无引用新叶子，自动入堆参与下一轮回收
                    self._push_if_evictable_leaf(parent)

        return freed_blocks
