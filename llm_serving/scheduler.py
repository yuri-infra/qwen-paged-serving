"""
带真实抢占式换入换出 (Swap-Out / Swap-In) 闭环、CoW 引用锁同步降级、词表边界保护与核采样支持的分块预填充调度器
"""

import collections
import time
from collections.abc import Callable

import torch

from .block_manager import PagedBlockManager
from .model_runner import (
    MonolithicBaselineRunner,
    PagedTransformerRunner,
    SamplingParams,
    SequenceSliceMeta,
)
from .radix_cache import RadixTree, RadixTreeNode


class RequestState:
    WAITING = "WAITING"
    PREFILLING = "PREFILLING"
    DECODING = "DECODING"
    SWAPPED = "SWAPPED"
    FINISHED = "FINISHED"
    ABORTED = "ABORTED"


class InferenceRequest:
    """追踪单个在线推理请求全生命周期状态、采样参数与延迟指标（TTFT 与逐 Token ITL）"""

    def __init__(
        self,
        req_id: str,
        prompt_tokens: list[int],
        max_new_tokens: int = 16,
        arrival_time: float | None = None,
        on_token_callback: Callable[[int, bool], None] | None = None,
        eos_token_id: int | None = None,
        ignore_eos: bool = False,
        sampling_params: SamplingParams | None = None,
    ):
        if not isinstance(prompt_tokens, (list, tuple)) or len(prompt_tokens) == 0:
            raise ValueError("prompt_tokens 必须为非空整数列表")
        for idx, t in enumerate(prompt_tokens):
            if isinstance(t, bool) or not isinstance(t, int):
                raise ValueError(f"prompt_tokens[{idx}] 必须为整数，实际为: {t!r}")

        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens < 1
        ):
            raise ValueError(
                f"max_new_tokens 必须为 >= 1 的整数，实际为: {max_new_tokens!r}"
            )

        self.req_id = str(req_id)
        self.prompt_tokens = list(prompt_tokens)
        self.max_new_tokens = max_new_tokens
        self.arrival_time = (
            arrival_time if arrival_time is not None else time.perf_counter()
        )
        self.on_token_callback = on_token_callback
        self.eos_token_id = eos_token_id
        self.ignore_eos = bool(ignore_eos)
        self.sampling_params: SamplingParams = (
            sampling_params if sampling_params is not None else SamplingParams()
        )
        self.rng: torch.Generator | None = None

        self.state = RequestState.WAITING
        self.matched_prefix_tokens: int = 0
        self.kv_computed_tokens: int = 0
        self.matched_node: RadixTreeNode | None = None
        self.block_table: list[int] = []
        self.swapped_cpu_blocks: list[int] = []
        self.preempt_count: int = 0

        self.generated_tokens: list[int] = []
        self.first_token_time: float | None = None
        self.last_token_time: float | None = None
        self.itl_ms_list: list[float] = []
        self.finish_time: float | None = None

    @property
    def full_sequence_tokens(self) -> list[int]:
        return self.prompt_tokens + self.generated_tokens

    @property
    def uncomputed_tokens_count(self) -> int:
        return (
            len(self.prompt_tokens)
            + len(self.generated_tokens)
            - self.kv_computed_tokens
        )

    @property
    def is_finished(self) -> bool:
        return self.state in (RequestState.FINISHED, RequestState.ABORTED)

    @property
    def ttft_ms(self) -> float:
        if self.first_token_time is None:
            return 0.0
        return (self.first_token_time - self.arrival_time) * 1000.0

    def record_new_token(self, token_id: int, now: float) -> None:
        if self.first_token_time is None:
            self.first_token_time = now
        elif self.last_token_time is not None:
            self.itl_ms_list.append((now - self.last_token_time) * 1000.0)
        self.last_token_time = now
        self.generated_tokens.append(token_id)

        hit_eos = (
            (not self.ignore_eos)
            and (self.eos_token_id is not None)
            and (token_id == self.eos_token_id)
        )
        done = hit_eos or (len(self.generated_tokens) >= self.max_new_tokens)
        if done:
            self.state = RequestState.FINISHED
            self.finish_time = now
        cb = self.on_token_callback
        if cb is not None:
            cb(token_id, done)


class ChunkedPrefillScheduler:
    """结合 PagedBlockManager + RadixTree + 动态分块预算 + Pinned-Memory 抢占换入换出闭环的调度引擎"""

    def __init__(
        self,
        block_manager: PagedBlockManager,
        radix_tree: RadixTree,
        runner: PagedTransformerRunner,
        max_num_batched_tokens: int = 128,
        watermark_blocks: int = 4,
    ):
        self.bm = block_manager
        self.radix_tree = radix_tree
        self.runner = runner
        self.block_size = block_manager.block_size
        self.max_num_batched_tokens = max_num_batched_tokens
        self.watermark_blocks = watermark_blocks

        self.waiting_queue: collections.deque[InferenceRequest] = collections.deque()
        self.running_queue: list[InferenceRequest] = []
        self.swapped_queue: collections.deque[InferenceRequest] = collections.deque()
        self.finished_requests: list[InferenceRequest] = []
        self.aborted_requests: list[InferenceRequest] = []
        self.peak_fragmentation_samples: list[float] = []

        self.num_preemptions: int = 0
        self.num_swap_outs: int = 0
        self.num_swap_ins: int = 0
        self.num_recompute_preemptions: int = 0

    def has_unfinished_work(self) -> bool:
        return bool(self.waiting_queue or self.running_queue or self.swapped_queue)

    def validate_request(self, req: InferenceRequest) -> None:
        """只读校验词表范围、序列总长与池容量上限（防止越界 Token 触发 CUDA device-side assert）"""
        if not req.prompt_tokens:
            raise ValueError(f"请求 {req.req_id} 的 prompt_tokens 不能为空")
        vocab_size = self.runner.cfg.vocab_size
        for idx, tok in enumerate(req.prompt_tokens):
            if (
                isinstance(tok, bool)
                or not isinstance(tok, int)
                or tok < 0
                or tok >= vocab_size
            ):
                raise ValueError(
                    f"请求 {req.req_id} 的 prompt_tokens[{idx}]={tok!r} 越界，必须为 [0, {vocab_size}) 内的整数"
                )

        max_total_len = len(req.prompt_tokens) + req.max_new_tokens
        if max_total_len > self.runner.cfg.max_seq_len:
            raise ValueError(
                f"请求 {req.req_id} 最大总长度 {max_total_len} 超出模型上限 {self.runner.cfg.max_seq_len}"
            )
        max_blocks_needed = (max_total_len + self.block_size - 1) // self.block_size
        if max_blocks_needed > self.bm.num_gpu_blocks:
            raise ValueError(
                f"请求 {req.req_id} 所需最大物理块数 {max_blocks_needed} 超出 GPU 总块池容量 {self.bm.num_gpu_blocks}"
            )

    def add_request(self, req: InferenceRequest) -> None:
        self.validate_request(req)
        if req.eos_token_id is None and self.runner.cfg.eos_token_id >= 0:
            req.eos_token_id = self.runner.cfg.eos_token_id
        if req.sampling_params.seed is not None and req.rng is None:
            req.rng = torch.Generator(device=self.bm.device)
            req.rng.manual_seed(int(req.sampling_params.seed))

        self.waiting_queue.append(req)

    def _bind_radix_prefix_on_admit(self, req: InferenceRequest) -> None:
        if req.block_table or req.kv_computed_tokens > 0:
            return
        matched_toks, matched_blks, node = self.radix_tree.match_prefix(
            req.prompt_tokens
        )
        if not matched_toks:
            return

        if len(matched_toks) == len(req.prompt_tokens):
            req.matched_prefix_tokens = len(matched_toks) - 1
            req.kv_computed_tokens = len(matched_toks) - 1
        else:
            req.matched_prefix_tokens = len(matched_toks)
            req.kv_computed_tokens = len(matched_toks)

        for bid in matched_blks:
            self.bm.add_ref(bid)
        req.block_table.extend(matched_blks)
        req.matched_node = node
        self.radix_tree.lock_ref(node)

    def abort_request(self, req_id: str) -> bool:
        """立即终止指定请求并全额回收其持有的 RadixTree 引用锁、GPU 物理块或 CPU Swap 块"""
        for q in (self.waiting_queue, self.swapped_queue):
            for req in list(q):
                if req.req_id == req_id:
                    q.remove(req)
                    self._cleanup_request_resources(req)
                    req.state = RequestState.ABORTED
                    self.aborted_requests.append(req)
                    return True

        for req in list(self.running_queue):
            if req.req_id == req_id:
                self.running_queue.remove(req)
                self._cleanup_request_resources(req)
                req.state = RequestState.ABORTED
                self.aborted_requests.append(req)
                return True
        return False

    def abort_all_unfinished(self) -> list[InferenceRequest]:
        """引擎异常故障隔离或强制停机时，一次性全额回收所有在途请求占用的块与树引用锁"""
        aborted_now: list[InferenceRequest] = []
        for q in (self.waiting_queue, self.swapped_queue):
            while q:
                req = q.popleft()
                self._cleanup_request_resources(req)
                req.state = RequestState.ABORTED
                self.aborted_requests.append(req)
                aborted_now.append(req)

        while self.running_queue:
            req = self.running_queue.pop()
            self._cleanup_request_resources(req)
            req.state = RequestState.ABORTED
            self.aborted_requests.append(req)
            aborted_now.append(req)
        return aborted_now

    def _cleanup_request_resources(self, req: InferenceRequest) -> None:
        if req.matched_node is not None:
            self.radix_tree.unlock_ref(req.matched_node)
            req.matched_node = None
        if req.block_table:
            self.bm.release_blocks(req.block_table)
            req.block_table.clear()
        if req.swapped_cpu_blocks:
            self.bm.release_cpu_swap_blocks(req.swapped_cpu_blocks)
            req.swapped_cpu_blocks.clear()
        # 断开回调闭包引用环，避免积压循环垃圾触发 Python Gen-2 GC 停顿
        req.on_token_callback = None

    def _ensure_blocks_for_target_len(
        self, req: InferenceRequest, target_len: int
    ) -> bool:
        needed_blocks = (target_len + self.block_size - 1) // self.block_size
        missing = max(0, needed_blocks - len(req.block_table))

        first_write_blk = req.kv_computed_tokens // self.block_size
        cow_needed = 0
        if first_write_blk < len(req.block_table):
            bid = req.block_table[first_write_blk]
            if self.bm.block_ref_counts.get(bid, 0) > 1:
                cow_needed = 1

        total_needed = missing + cow_needed
        if total_needed > 0 and self.bm.num_free_blocks < total_needed:
            self.radix_tree.evict_lru_nodes(
                total_needed - self.bm.num_free_blocks + self.watermark_blocks
            )

        if (
            cow_needed == 1
            and self.bm.num_free_blocks < total_needed
            and req.matched_node is not None
        ):
            req.matched_node = self.radix_tree.downgrade_lock_to_prefix_blocks(
                req.matched_node, first_write_blk
            )
            self.radix_tree.evict_lru_nodes(
                max(1, total_needed - self.bm.num_free_blocks)
            )
            bid_after = req.block_table[first_write_blk]
            cow_needed = 1 if self.bm.block_ref_counts.get(bid_after, 0) > 1 else 0
            total_needed = missing + cow_needed

        if self.bm.num_free_blocks < total_needed:
            return False

        if cow_needed == 1:
            if first_write_blk == len(req.block_table) - 1:
                ok = self.bm.ensure_writable_tail_block(req.block_table)
                assert ok
            else:
                old_bid = req.block_table[first_write_blk]
                new_bid = self.bm.allocate_block()
                assert new_bid is not None
                self.bm.gpu_kv_pool[:, :, new_bid].copy_(
                    self.bm.gpu_kv_pool[:, :, old_bid]
                )
                self.bm.free_block(old_bid)
                req.block_table[first_write_blk] = new_bid
                self.bm.cow_copy_count += 1

            if req.matched_node is not None:
                req.matched_node = self.radix_tree.downgrade_lock_to_prefix_blocks(
                    req.matched_node, first_write_blk
                )

        for _ in range(missing):
            bid = self.bm.allocate_block()
            assert bid is not None
            req.block_table.append(bid)
        return True

    def _preempt_running_request(self, victim: InferenceRequest) -> None:
        self.running_queue.remove(victim)
        if victim.matched_node is not None:
            self.radix_tree.unlock_ref(victim.matched_node)
            victim.matched_node = None

        valid_blks_cnt = (
            victim.kv_computed_tokens + self.block_size - 1
        ) // self.block_size
        valid_blks = victim.block_table[:valid_blks_cnt]
        extra_blks = victim.block_table[valid_blks_cnt:]
        if extra_blks:
            self.bm.release_blocks(extra_blks)

        cpu_blks = self.bm.swap_out_blocks(valid_blks) if valid_blks else []
        victim.block_table.clear()
        victim.state = RequestState.SWAPPED
        victim.preempt_count += 1
        self.num_preemptions += 1

        if cpu_blks is not None:
            victim.swapped_cpu_blocks = cpu_blks
            if valid_blks:
                self.num_swap_outs += 1
        else:
            if valid_blks:
                self.bm.release_blocks(valid_blks)
            victim.swapped_cpu_blocks = []
            victim.kv_computed_tokens = 0
            self.num_recompute_preemptions += 1

        self.swapped_queue.appendleft(victim)
        if self.bm.num_free_blocks == 0:
            self.radix_tree.evict_lru_nodes(self.block_size)

    def step(self) -> int:
        budget = self.max_num_batched_tokens
        batch_meta: list[SequenceSliceMeta] = []
        step_requests: dict[str, tuple[InferenceRequest, int]] = {}

        self.running_queue.sort(
            key=lambda r: 0 if r.state == RequestState.DECODING else 1
        )

        # ---------------- 阶段 1：调度 RUNNING 队列 ----------------
        idx = 0
        while idx < len(self.running_queue) and budget > 0:
            req = self.running_queue[idx]
            full_seq = req.full_sequence_tokens
            rem = len(full_seq) - req.kv_computed_tokens
            assert rem >= 1

            is_decode_step = (req.state == RequestState.DECODING) and (rem == 1)
            chunk_len = 1 if is_decode_step else min(rem, budget)
            target_len = req.kv_computed_tokens + chunk_len

            while not self._ensure_blocks_for_target_len(req, target_len):
                self.radix_tree.evict_lru_nodes(self.bm.num_gpu_blocks)
                if self._ensure_blocks_for_target_len(req, target_len):
                    break

                if chunk_len > 1 and self.bm.num_free_blocks >= 1:
                    avail_tokens = self.bm.num_free_blocks * self.block_size
                    new_chunk = max(1, min(chunk_len - 1, avail_tokens))
                    chunk_len = new_chunk
                    target_len = req.kv_computed_tokens + chunk_len
                    if self._ensure_blocks_for_target_len(req, target_len):
                        break

                if len(self.running_queue) > 1 and self.running_queue[-1] is not req:
                    self._preempt_running_request(self.running_queue[-1])
                else:
                    break

            if not self._ensure_blocks_for_target_len(req, target_len):
                if idx == 0 and not batch_meta:
                    raise RuntimeError(
                        f"单请求 {req.req_id} 推进至 {target_len} tokens 所需物理块超出可用池上限 ({self.bm.num_gpu_blocks})"
                    )
                idx += 1
                continue

            start_pos = req.kv_computed_tokens
            slice_toks = full_seq[start_pos : start_pos + chunk_len]
            need_sample = (start_pos + chunk_len) == len(full_seq)

            batch_meta.append(
                SequenceSliceMeta(
                    req_id=req.req_id,
                    input_tokens=slice_toks,
                    start_pos=start_pos,
                    block_table=req.block_table,
                    need_next_token=need_sample,
                    sampling_params=req.sampling_params,
                    rng=req.rng,
                )
            )
            step_requests[req.req_id] = (req, chunk_len)
            budget -= chunk_len
            idx += 1

        # ---------------- 阶段 2：优先换入恢复 SWAPPED 请求 ----------------
        while self.swapped_queue and budget > 0:
            cand = self.swapped_queue[0]
            full_seq = cand.full_sequence_tokens
            rem = len(full_seq) - cand.kv_computed_tokens
            chunk_len = (
                1 if (len(cand.generated_tokens) > 0 and rem == 1) else min(rem, budget)
            )
            target_len = cand.kv_computed_tokens + chunk_len
            needed_total_blks = (target_len + self.block_size - 1) // self.block_size

            required_with_headroom = min(
                self.bm.num_gpu_blocks,
                needed_total_blks + min(2, self.watermark_blocks),
            )
            if self.bm.num_free_blocks < required_with_headroom:
                self.radix_tree.evict_lru_nodes(
                    required_with_headroom
                    - self.bm.num_free_blocks
                    + self.watermark_blocks
                )
            if self.bm.num_free_blocks < needed_total_blks:
                break

            had_cpu_swap = bool(cand.swapped_cpu_blocks)
            if had_cpu_swap:
                if self.bm.num_free_blocks < len(cand.swapped_cpu_blocks):
                    break
                restored_blks = self.bm.swap_in_blocks(cand.swapped_cpu_blocks)
                if restored_blks is None:
                    break
                cand.block_table = restored_blks
                cand.swapped_cpu_blocks = []

            if not self._ensure_blocks_for_target_len(cand, target_len):
                if cand.block_table:
                    re_cpu = self.bm.swap_out_blocks(cand.block_table)
                    if re_cpu is not None:
                        cand.swapped_cpu_blocks = re_cpu
                        self.num_swap_outs += 1
                    else:
                        self.bm.release_blocks(cand.block_table)
                        cand.swapped_cpu_blocks = []
                        cand.kv_computed_tokens = 0
                        self.num_recompute_preemptions += 1
                    cand.block_table.clear()
                break

            if had_cpu_swap:
                self.num_swap_ins += 1

            self.swapped_queue.popleft()
            cand.state = (
                RequestState.DECODING
                if (len(cand.generated_tokens) > 0 and rem == 1)
                else RequestState.PREFILLING
            )
            self.running_queue.append(cand)

            start_pos = cand.kv_computed_tokens
            slice_toks = full_seq[start_pos : start_pos + chunk_len]
            need_sample = (start_pos + chunk_len) == len(full_seq)
            batch_meta.append(
                SequenceSliceMeta(
                    req_id=cand.req_id,
                    input_tokens=slice_toks,
                    start_pos=start_pos,
                    block_table=cand.block_table,
                    need_next_token=need_sample,
                    sampling_params=cand.sampling_params,
                    rng=cand.rng,
                )
            )
            step_requests[cand.req_id] = (cand, chunk_len)
            budget -= chunk_len

        # ---------------- 阶段 3：接纳 WAITING 新请求 ----------------
        while (not self.swapped_queue) and self.waiting_queue and budget > 0:
            cand = self.waiting_queue[0]
            self._bind_radix_prefix_on_admit(cand)

            rem = len(cand.prompt_tokens) - cand.kv_computed_tokens
            chunk_len = min(rem, budget)
            target_len = cand.kv_computed_tokens + chunk_len

            if not self._ensure_blocks_for_target_len(cand, target_len):
                if cand.matched_node is not None:
                    self.radix_tree.unlock_ref(cand.matched_node)
                    cand.matched_node = None
                if cand.block_table:
                    self.bm.release_blocks(cand.block_table)
                    cand.block_table.clear()
                cand.kv_computed_tokens = 0
                cand.matched_prefix_tokens = 0
                break

            self.waiting_queue.popleft()
            cand.state = RequestState.PREFILLING
            self.running_queue.append(cand)

            start_pos = cand.kv_computed_tokens
            slice_toks = cand.prompt_tokens[start_pos : start_pos + chunk_len]
            need_sample = (start_pos + chunk_len) == len(cand.prompt_tokens)
            batch_meta.append(
                SequenceSliceMeta(
                    req_id=cand.req_id,
                    input_tokens=slice_toks,
                    start_pos=start_pos,
                    block_table=cand.block_table,
                    need_next_token=need_sample,
                    sampling_params=cand.sampling_params,
                    rng=cand.rng,
                )
            )
            step_requests[cand.req_id] = (cand, chunk_len)
            budget -= chunk_len

        if not batch_meta:
            return 0

        active_lens = [
            (r.kv_computed_tokens + step_requests.get(r.req_id, (r, 0))[1])
            for r in self.running_queue
            if (r.kv_computed_tokens + step_requests.get(r.req_id, (r, 0))[1]) > 0
        ]
        if active_lens:
            self.peak_fragmentation_samples.append(
                self.bm.compute_internal_fragmentation(active_lens)
            )

        # ---------------- 阶段 4：下发真实 Triton PagedAttention 混合前向并更新状态 ----------------
        sampled_map = self.runner.execute_mixed_step(batch_meta)
        if self.bm.device.type == "cuda":
            torch.cuda.synchronize(self.bm.device)
        now = time.perf_counter()

        newly_finished: list[InferenceRequest] = []
        for meta in batch_meta:
            req, advance_len = step_requests[meta.req_id]
            if req.is_finished:
                continue

            req.kv_computed_tokens += advance_len

            if meta.need_next_token:
                if len(req.generated_tokens) == 0:
                    leaf_node = self.radix_tree.insert_sequence(
                        req.prompt_tokens, req.block_table
                    )
                    if req.matched_node is not None:
                        self.radix_tree.unlock_ref(req.matched_node)
                    shared_cnt = self.radix_tree.count_matching_blocks_on_path(
                        leaf_node, req.block_table
                    )
                    self.radix_tree.lock_ref(leaf_node)
                    req.matched_node = self.radix_tree.downgrade_lock_to_prefix_blocks(
                        leaf_node, shared_cnt
                    )

                req.state = RequestState.DECODING
                next_tok = sampled_map[req.req_id]
                req.record_new_token(next_tok, now)
                if req.state == RequestState.FINISHED:
                    newly_finished.append(req)

        # ---------------- 阶段 5：清理已完成请求 ----------------
        for req in newly_finished:
            self._cleanup_request_resources(req)
            if req in self.running_queue:
                self.running_queue.remove(req)
            self.finished_requests.append(req)

        return sum(len(m.input_tokens) for m in batch_meta)


class BaselineContinuousScheduler:
    """传统连续批处理对照调度器（连续预分配 KV Cache + 原子全量 Prefill + 完整 SamplingParams 对齐）"""

    def __init__(self, runner: MonolithicBaselineRunner):
        self.runner = runner
        self.waiting_queue: collections.deque[InferenceRequest] = collections.deque()
        self.running_decodes: list[InferenceRequest] = []
        self.finished_requests: list[InferenceRequest] = []
        self.fragmentation_samples: list[float] = []

    def has_unfinished_work(self) -> bool:
        return bool(self.waiting_queue or self.running_decodes)

    def add_request(self, req: InferenceRequest) -> None:
        vocab_size = self.runner.cfg.vocab_size
        for idx, tok in enumerate(req.prompt_tokens):
            if (
                isinstance(tok, bool)
                or not isinstance(tok, int)
                or tok < 0
                or tok >= vocab_size
            ):
                raise ValueError(
                    f"请求 {req.req_id} 的 prompt_tokens[{idx}]={tok!r} 越界，必须为 [0, {vocab_size}) 内的整数"
                )
        max_total = len(req.prompt_tokens) + req.max_new_tokens
        if max_total > self.runner.max_seq_len:
            raise ValueError(
                f"请求 {req.req_id} 最大总长度 {max_total} 超出上限 {self.runner.max_seq_len}"
            )

        if req.eos_token_id is None and self.runner.cfg.eos_token_id >= 0:
            req.eos_token_id = self.runner.cfg.eos_token_id
        if req.sampling_params.seed is not None and req.rng is None:
            req.rng = torch.Generator(device=self.runner.device)
            req.rng.manual_seed(int(req.sampling_params.seed))
        self.waiting_queue.append(req)

    def step(self) -> int:
        if self.waiting_queue:
            cand = self.waiting_queue[0]
            slot = self.runner.alloc_slot(cand.req_id)
            if slot is not None:
                self.waiting_queue.popleft()
                first_tok = self.runner.run_atomic_prefill(
                    cand.req_id, cand.prompt_tokens, cand.sampling_params, cand.rng
                )
                if self.runner.device.type == "cuda":
                    torch.cuda.synchronize(self.runner.device)
                now = time.perf_counter()
                cand.kv_computed_tokens = len(cand.prompt_tokens)
                cand.state = RequestState.DECODING
                cand.record_new_token(first_tok, now)
                if cand.state == RequestState.FINISHED:
                    cand.on_token_callback = None
                    self.runner.free_slot(cand.req_id)
                    self.finished_requests.append(cand)
                else:
                    self.running_decodes.append(cand)
                return len(cand.prompt_tokens)

        if not self.running_decodes:
            return 0

        active_lens = [
            len(r.prompt_tokens) + len(r.generated_tokens) for r in self.running_decodes
        ]
        self.fragmentation_samples.append(
            self.runner.compute_contiguous_fragmentation(active_lens)
        )

        decode_items = [
            (
                r.req_id,
                r.generated_tokens[-1],
                len(r.prompt_tokens) + len(r.generated_tokens) - 1,
                r.sampling_params,
                r.rng,
            )
            for r in self.running_decodes
        ]
        next_map = self.runner.run_decode_batch(decode_items)  # type: ignore[arg-type]
        if self.runner.device.type == "cuda":
            torch.cuda.synchronize(self.runner.device)
        now = time.perf_counter()

        done_list: list[InferenceRequest] = []
        for req in self.running_decodes:
            req.kv_computed_tokens += 1
            req.record_new_token(next_map[req.req_id], now)
            if req.state == RequestState.FINISHED:
                done_list.append(req)

        for req in done_list:
            req.on_token_callback = None
            self.runner.free_slot(req.req_id)
            self.running_decodes.remove(req)
            self.finished_requests.append(req)

        return len(decode_items)
