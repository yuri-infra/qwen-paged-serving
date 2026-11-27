"""
逻辑-物理显存分页块管理器 (Paged Block Manager) + 写时复制 (CoW) + 流安全锁页内存异步换入换出 (Swap)

核心工程特性：
1. 虚拟内存分页映射（Virtual Memory Paging）：
   将 GPU KV 显存池划分为固定大小（如 `block_size = 16` tokens）的物理页帧，请求仅维护逻辑页表 `block_table: List[int]`，
   消除连续预分配的外部碎片并将尾部内部碎片压制在 `< block_size` 个槽位以内。
2. 写时复制（Copy-on-Write）：
   多路请求共享相同前缀物理块时只读零拷贝（`ref_count > 1`）；追加写入共享尾块时自动分配新物理块并完成设备内拷贝隔离。
3. 流同步安全的锁页内存换入换出（Stream-Safe Pinned Memory Swap）：
   CPU 备份池采用 `pin_memory=True` 配合独立 `swap_stream`；`swap_out_blocks` 与 `swap_in_blocks` 均严格建立跨流事件依赖
   （`swap_stream.wait_stream(curr_stream)` 防止覆写仍在计算读取中的刚回收页帧，并在归还 CPU 槽位前完成 DMA 同步），杜绝异步拷贝竞态污染。
"""

import collections

import torch


class PagedBlockManager:
    """管理真实 GPU KV Cache 物理显存池、引用计数、写时复制与 CPU Pinned Memory 换入换出"""

    def __init__(
        self,
        num_gpu_blocks: int,
        block_size: int = 16,
        num_layers: int = 6,
        num_kv_heads: int = 4,
        head_dim: int = 64,
        num_cpu_swap_blocks: int = 128,
        dtype: torch.dtype = torch.float16,
        device: torch.device | None = None,
    ):
        if device is None:
            device = torch.device("cuda:0")
        assert (
            num_gpu_blocks > 0
            and block_size > 0
            and (block_size & (block_size - 1)) == 0
        )
        self.num_gpu_blocks = num_gpu_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_cpu_swap_blocks = num_cpu_swap_blocks
        self.dtype = dtype
        self.device = device

        # 非连续寻址的 GPU 物理 KV 显存池:
        # [num_layers, 2 (K & V), num_gpu_blocks, block_size, num_kv_heads, head_dim]
        self.gpu_kv_pool = torch.zeros(
            (num_layers, 2, num_gpu_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )

        # CPU 锁页内存 (Pinned Memory) 换出缓冲池 + 独立 DMA Stream
        use_pin = device.type == "cuda" and num_cpu_swap_blocks > 0
        self.cpu_swap_pool = torch.empty(
            (
                num_layers,
                2,
                max(1, num_cpu_swap_blocks),
                block_size,
                num_kv_heads,
                head_dim,
            ),
            dtype=dtype,
            device="cpu",
            pin_memory=use_pin,
        )
        self.free_cpu_blocks: collections.deque[int] = collections.deque(
            range(num_cpu_swap_blocks)
        )
        self.swap_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )

        self.free_blocks: collections.deque[int] = collections.deque(
            range(num_gpu_blocks)
        )
        self.block_ref_counts: dict[int, int] = {}

        # 可观测统计计数器（供单测与压测硬断言核验）
        self.cow_copy_count: int = 0
        self.swap_out_blocks_count: int = 0
        self.swap_in_blocks_count: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def num_free_cpu_blocks(self) -> int:
        return len(self.free_cpu_blocks)

    @property
    def num_used_blocks(self) -> int:
        return self.num_gpu_blocks - len(self.free_blocks)

    @property
    def free_ratio(self) -> float:
        return len(self.free_blocks) / max(1, self.num_gpu_blocks)

    def allocate_block(self) -> int | None:
        """O(1) 弹出一个空闲物理页帧，初始引用计数设为 1"""
        if not self.free_blocks:
            return None
        block_id = self.free_blocks.popleft()
        self.block_ref_counts[block_id] = 1
        return block_id

    def add_ref(self, block_id: int) -> None:
        """共享物理块时递增引用计数"""
        assert (
            block_id in self.block_ref_counts and self.block_ref_counts[block_id] > 0
        ), f"试图对未分配或已释放的物理块 {block_id} 增加引用计数"
        self.block_ref_counts[block_id] += 1

    def free_block(self, block_id: int) -> None:
        """递减物理块引用计数；归零时回收到空闲队列"""
        assert block_id in self.block_ref_counts, f"重复释放或非法物理块 ID: {block_id}"
        self.block_ref_counts[block_id] -= 1
        if self.block_ref_counts[block_id] == 0:
            del self.block_ref_counts[block_id]
            self.free_blocks.append(block_id)

    def release_blocks(self, block_ids: list[int]) -> None:
        """批量释放一组 GPU 物理块引用"""
        for bid in block_ids:
            self.free_block(bid)

    def release_cpu_swap_blocks(self, cpu_block_ids: list[int]) -> None:
        """异常取消（Abort）已换出请求时直接回收其占用的 CPU Pinned 块"""
        for c_bid in cpu_block_ids:
            self.free_cpu_blocks.append(c_bid)

    def ensure_writable_tail_block(self, block_table: list[int]) -> bool:
        """
        【写时复制 Copy-on-Write】：
        当准备向最后一个物理块追加写入且该块被多方共享 (`ref_count > 1`) 时，
        分配私有新块并完成 GPU 内拷贝，原共享块引用计数减 1。
        """
        if not block_table:
            return True
        tail_bid = block_table[-1]
        if self.block_ref_counts.get(tail_bid, 0) <= 1:
            return True

        new_bid = self.allocate_block()
        if new_bid is None:
            return False

        self.gpu_kv_pool[:, :, new_bid].copy_(self.gpu_kv_pool[:, :, tail_bid])
        self.free_block(tail_bid)
        block_table[-1] = new_bid
        self.cow_copy_count += 1
        return True

    def swap_out_blocks(self, gpu_block_ids: list[int]) -> list[int] | None:
        """
        【OS 页面换出 Swap-Out】：
        将抢占挂起请求的物理页快照通过 `swap_stream` 拷贝至 CPU 锁页内存，同步完成后释放 GPU 页引用。
        """
        if not gpu_block_ids:
            return []
        if len(self.free_cpu_blocks) < len(gpu_block_ids):
            return None

        cpu_ids: list[int] = []
        if self.swap_stream is not None:
            curr_stream = torch.cuda.current_stream(self.device)
            self.swap_stream.wait_stream(curr_stream)
            with torch.cuda.stream(self.swap_stream):
                for g_bid in gpu_block_ids:
                    c_bid = self.free_cpu_blocks.popleft()
                    self.cpu_swap_pool[:, :, c_bid].copy_(
                        self.gpu_kv_pool[:, :, g_bid], non_blocking=True
                    )
                    cpu_ids.append(c_bid)
            self.swap_stream.synchronize()
        else:
            for g_bid in gpu_block_ids:
                c_bid = self.free_cpu_blocks.popleft()
                self.cpu_swap_pool[:, :, c_bid].copy_(self.gpu_kv_pool[:, :, g_bid])
                cpu_ids.append(c_bid)

        self.swap_out_blocks_count += len(gpu_block_ids)
        self.release_blocks(gpu_block_ids)
        return cpu_ids

    def swap_in_blocks(self, cpu_block_ids: list[int]) -> list[int] | None:
        """
        【OS 页面换入 Swap-In】：
        从 CPU 锁页内存搬回新分配的 GPU 物理页帧。
        严格等待 `current_stream` 先前核函数退出目标页帧，并在 DMA 完成后再将 `c_bid` 归还空闲池，杜绝读写竞态。
        """
        if not cpu_block_ids:
            return []
        if len(self.free_blocks) < len(cpu_block_ids):
            return None

        gpu_ids: list[int] = []
        for _ in cpu_block_ids:
            bid = self.allocate_block()
            assert bid is not None
            gpu_ids.append(bid)

        if self.swap_stream is not None:
            curr_stream = torch.cuda.current_stream(self.device)
            self.swap_stream.wait_stream(curr_stream)
            with torch.cuda.stream(self.swap_stream):
                for c_bid, g_bid in zip(cpu_block_ids, gpu_ids, strict=True):
                    self.gpu_kv_pool[:, :, g_bid].copy_(
                        self.cpu_swap_pool[:, :, c_bid], non_blocking=True
                    )
            self.swap_stream.synchronize()
            curr_stream.wait_stream(self.swap_stream)
        else:
            for c_bid, g_bid in zip(cpu_block_ids, gpu_ids, strict=True):
                self.gpu_kv_pool[:, :, g_bid].copy_(self.cpu_swap_pool[:, :, c_bid])

        self.swap_in_blocks_count += len(cpu_block_ids)
        for c_bid in cpu_block_ids:
            self.free_cpu_blocks.append(c_bid)
        return gpu_ids

    def compute_internal_fragmentation(self, active_seq_lens: list[int]) -> float:
        """内部碎片率 = (已分配槽位总数 - 有效 Token 总数) / 已分配槽位总数"""
        if not active_seq_lens:
            return 0.0
        total_tokens = sum(active_seq_lens)
        allocated_blocks = sum(
            (length + self.block_size - 1) // self.block_size
            for length in active_seq_lens
        )
        allocated_slots = allocated_blocks * self.block_size
        if allocated_slots == 0:
            return 0.0
        return (allocated_slots - total_tokens) / allocated_slots
