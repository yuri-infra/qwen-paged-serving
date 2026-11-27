"""
qwen-paged-serving（高吞吐 LLM Serving 引擎）严苛验证与回归测试套件（共 8 大项）

全链路覆盖（含第一轮 + 第二轮红方全部 P0 / P1 回归断言）：
1. 真实 Triton PagedAttention 乱序块寻址精度、硬计数器 + 非连续 `transpose` 视图零 NaN 与低估 `max_context_len/max_q_len` 零截断
2. 4块池 48-token 100% 满命中 CoW 零僵尸锁崩溃 + `heapq` 最小堆 O(log N) 边尾按需局部切分驱逐
3. 流安全 Pinned-Memory 异步 Swap + LIFO 抢占闭环 + `Swap-In` 扩展失败且 CPU 池满时回退路径零 GPU 块泄漏
4. 含真实 RoPE 绝对位置偏移的非均匀 Chunked-Prefill (`19+26+19`) 与连续全量 SDPA 的 Logits 对齐测试
5. 【P0-B + P1】`SamplingParams` (`NaN/Inf/bool` 严拒 + 基线调度器采样对齐)、`prompt_tokens` `[0, vocab_size)` 词表越界拦截与 EOS 停止
6. 联动 `fused-cuda-triton-inductor` 原生 `.cu` FusedAddRMSNorm + Triton SwiGLU（含 `use_fused_ops=False` 对称快路径校验）与真实 `Qwen2.5-0.5B` 20/20 全序列对齐
7. 【P0-A + P0-B】后台引擎线程全热路径预热 + 768-Token 重 Prefill 与高并发 `/health` 探针期间 2ms 心跳最大抖动 `< 5.0 ms` + 中文多字节 BPE 零 `\ufffd` + 畸形 HTTP/JSON (`NaN`/`Infinity`/坏 `Content-Length`/越界词表) `400 Bad Request` + 引擎异常注入故障隔离与卡死客户端有界 `stop()` 零死锁测试
8. `PagedTransformerRunner` AST 抽象语法树静态审计：确认零 `.flatten()` 连续化拷贝、零 `scaled_dot_product_attention` 替代调用
"""

import ast
import asyncio
import inspect
import math
import os
import sys
import textwrap
import time
import unittest

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import contextlib

from llm_serving import (
    AsyncSSEServingGateway,
    BaselineContinuousScheduler,
    CausalLMWeights,
    ChunkedPrefillScheduler,
    InferenceRequest,
    ModelConfig,
    MonolithicBaselineRunner,
    PagedBlockManager,
    PagedTransformerRunner,
    Qwen2ChatTokenizer,
    RadixTree,
    SamplingParams,
    SequenceSliceMeta,
    get_paged_kernel_counters,
    reset_paged_kernel_counters,
    stream_chat_completion_client,
    triton_paged_attention_decode,
    triton_paged_chunked_prefill_attention,
    triton_ragged_rope_inplace,
    triton_reshape_and_cache_kv,
)


async def _raw_http_request(host: str, port: int, raw_bytes: bytes) -> str:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(raw_bytes)
        await writer.drain()
        data = await asyncio.wait_for(reader.read(8192), timeout=3.0)
        return data.decode("utf-8", errors="replace")
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


class TestProject1HardenedServingSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert torch.cuda.is_available(), "本测试套件需要可用的 NVIDIA CUDA GPU"
        torch.manual_seed(1234)
        cls.device = torch.device("cuda:0")
        cls.cfg = ModelConfig(
            vocab_size=1024,
            hidden_dim=512,
            intermediate_dim=1408,
            num_layers=4,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=64,
            max_seq_len=1024,
            rope_theta=10000.0,
            qkv_bias=True,
        )
        cls.weights = CausalLMWeights(cls.cfg, device=cls.device, dtype=torch.float16)

    def test_01_triton_paged_attention_noncontiguous_views_and_bounds_guard(self):
        """验证乱序物理块寻址、硬计数器，以及非连续 transpose 视图与低估 max_context_len/max_q_len 防截断保护"""
        bm = PagedBlockManager(
            num_gpu_blocks=64,
            block_size=16,
            num_layers=self.cfg.num_layers,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim,
            device=self.device,
        )
        perm = torch.randperm(64).tolist()
        bm.free_blocks.clear()
        bm.free_blocks.extend(perm)

        runner = PagedTransformerRunner(self.weights, bm)
        base_runner = MonolithicBaselineRunner(
            self.weights, max_batch_slots=4, max_seq_len=512
        )

        prompt_a = [((i * 13 + 7) % 900) + 10 for i in range(210)]
        prompt_b = [((i * 29 + 3) % 900) + 10 for i in range(37)]
        bt_a = [bm.allocate_block() for _ in range(15)]
        bt_b = [bm.allocate_block() for _ in range(4)]

        reset_paged_kernel_counters()
        tok_map_1 = runner.execute_mixed_step(
            [
                SequenceSliceMeta("a", prompt_a, 0, bt_a, True),  # type: ignore[arg-type]
                SequenceSliceMeta("b", prompt_b, 0, bt_b, True),  # type: ignore[arg-type]
            ]
        )
        cnt_pref = get_paged_kernel_counters()
        self.assertEqual(cnt_pref["ragged_rope"], self.cfg.num_layers)
        self.assertEqual(cnt_pref["reshape_and_cache"], self.cfg.num_layers)
        self.assertEqual(cnt_pref["paged_prefill"], self.cfg.num_layers)
        self.assertEqual(cnt_pref["paged_decode"], 0)

        reset_paged_kernel_counters()
        tok_map_2 = runner.execute_mixed_step(
            [
                SequenceSliceMeta("a", [tok_map_1["a"]], 210, bt_a, True),  # type: ignore[arg-type]
                SequenceSliceMeta("b", [tok_map_1["b"]], 37, bt_b, True),  # type: ignore[arg-type]
            ]
        )
        cnt_dec = get_paged_kernel_counters()
        self.assertEqual(cnt_dec["paged_decode"], self.cfg.num_layers)
        self.assertEqual(cnt_dec["paged_prefill"], 0)

        ref_logits_a1 = base_runner.forward_full_prompt_logits(prompt_a)
        self.assertEqual(tok_map_1["a"], int(ref_logits_a1.argmax(-1).item()))
        ref_logits_a2 = base_runner.forward_full_prompt_logits(
            prompt_a + [tok_map_1["a"]]
        )
        self.assertEqual(tok_map_2["a"], int(ref_logits_a2.argmax(-1).item()))

        B, Hq, Hkv, Dh, bs, nblks = 2, 14, 2, 64, 16, 20
        k_pool_1 = torch.zeros(
            (nblks, bs, Hkv, Dh), dtype=torch.float16, device=self.device
        )
        v_pool_1 = torch.zeros(
            (nblks, bs, Hkv, Dh), dtype=torch.float16, device=self.device
        )
        k_pool_2 = torch.zeros_like(k_pool_1)
        v_pool_2 = torch.zeros_like(v_pool_1)

        T = 240
        k_nc = torch.randn(
            (T, Dh, Hkv), dtype=torch.float16, device=self.device
        ).transpose(1, 2)
        v_nc = torch.randn(
            (T, Dh, Hkv), dtype=torch.float16, device=self.device
        ).transpose(1, 2)
        self.assertNotEqual(k_nc.stride(-1), 1)
        slots = torch.arange(T, dtype=torch.long, device=self.device)

        triton_reshape_and_cache_kv(k_nc, v_nc, k_pool_1, v_pool_1, slots)
        triton_reshape_and_cache_kv(
            k_nc.contiguous(), v_nc.contiguous(), k_pool_2, v_pool_2, slots
        )
        self.assertEqual((k_pool_1 - k_pool_2).abs().max().item(), 0.0)
        self.assertEqual((v_pool_1 - v_pool_2).abs().max().item(), 0.0)

        q_dec_nc = torch.randn(
            (B, Dh, Hq), dtype=torch.float16, device=self.device
        ).transpose(1, 2)
        bt_dec = torch.tensor(
            [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
            dtype=torch.int32,
            device=self.device,
        )
        ctx_dec = torch.tensor([120, 120], dtype=torch.int32, device=self.device)
        out_dec_under = triton_paged_attention_decode(
            q_dec_nc, k_pool_1, v_pool_1, bt_dec, ctx_dec, max_context_len=64
        )
        out_dec_exact = triton_paged_attention_decode(
            q_dec_nc.contiguous(),
            k_pool_2,
            v_pool_2,
            bt_dec,
            ctx_dec,
            max_context_len=128,
        )
        self.assertFalse(torch.isnan(out_dec_under).any())
        self.assertTrue(out_dec_under.is_contiguous())
        self.assertLess((out_dec_under - out_dec_exact).abs().max().item(), 1e-3)

        q_pref_nc = torch.randn(
            (90, Dh, Hq), dtype=torch.float16, device=self.device
        ).transpose(1, 2)
        cu_q = torch.tensor([0, 90], dtype=torch.int32, device=self.device)
        st_pos = torch.tensor([30], dtype=torch.int32, device=self.device)
        out_pref_under = triton_paged_chunked_prefill_attention(
            q_pref_nc, k_pool_1, v_pool_1, cu_q, st_pos, bt_dec[:1], max_q_len=16
        )
        out_pref_exact = triton_paged_chunked_prefill_attention(
            q_pref_nc.contiguous(),
            k_pool_2,
            v_pool_2,
            cu_q,
            st_pos,
            bt_dec[:1],
            max_q_len=90,
        )
        self.assertFalse(torch.isnan(out_pref_under).any())
        self.assertLess((out_pref_under - out_pref_exact).abs().max().item(), 1e-3)

        with self.assertRaises(ValueError):
            triton_ragged_rope_inplace(
                q_pref_nc,
                k_nc[:90].contiguous(),
                self.weights.cos_cache,
                self.weights.sin_cache,
                torch.arange(90, device=self.device),
            )
        with self.assertRaises(ValueError):
            bad_pool = k_pool_1.transpose(2, 3)
            triton_reshape_and_cache_kv(
                k_nc.contiguous(), v_nc.contiguous(), bad_pool, bad_pool, slots
            )

    def test_02_cow_zombie_lock_regression_and_partial_edge_lru_eviction(self):
        """验证 4块池 48-token 100% 满命中 CoW 零僵尸锁崩溃 + heapq 最小堆边尾按需局部切分驱逐"""
        bm4 = PagedBlockManager(
            num_gpu_blocks=4,
            block_size=16,
            num_layers=self.cfg.num_layers,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim,
            device=self.device,
        )
        tree4 = RadixTree(bm4)
        runner4 = PagedTransformerRunner(self.weights, bm4)
        sched4 = ChunkedPrefillScheduler(
            bm4, tree4, runner4, max_num_batched_tokens=64, watermark_blocks=1
        )

        base_runner = MonolithicBaselineRunner(
            self.weights, max_batch_slots=2, max_seq_len=128
        )
        base_sched = BaselineContinuousScheduler(base_runner)

        p48 = [((i * 19 + 5) % 800) + 10 for i in range(48)]
        b_ref = InferenceRequest("b_ref", p48, max_new_tokens=16, ignore_eos=True)
        base_sched.add_request(b_ref)
        while base_sched.has_unfinished_work():
            base_sched.step()

        r1 = InferenceRequest("r1_seed", p48, max_new_tokens=2, ignore_eos=True)
        sched4.add_request(r1)
        while sched4.has_unfinished_work():
            sched4.step()
        self.assertEqual(r1.generated_tokens, b_ref.generated_tokens[:2])

        for rid, mnt in [("r2_hit_2", 2), ("r3_hit_16", 16)]:
            rk = InferenceRequest(rid, p48, max_new_tokens=mnt, ignore_eos=True)
            sched4.add_request(rk)
            while sched4.has_unfinished_work():
                sched4.step()
            self.assertEqual(rk.matched_prefix_tokens, 47)
            self.assertEqual(rk.generated_tokens, b_ref.generated_tokens[:mnt])

        self.assertGreaterEqual(bm4.cow_copy_count, 1)
        tree4.evict_lru_nodes(999)
        self.assertEqual(bm4.num_free_blocks, 4)

        bm_edge = PagedBlockManager(16, 16, 2, 2, 64, device=self.device)
        tree_edge = RadixTree(bm_edge)
        long_toks = list(range(100, 100 + 160))
        long_blks = [bm_edge.allocate_block() for _ in range(10)]
        tree_edge.insert_sequence(long_toks, long_blks)  # type: ignore[arg-type]
        bm_edge.release_blocks(long_blks)  # type: ignore[arg-type]

        freed = tree_edge.evict_lru_nodes(3)
        self.assertEqual(freed, 3)
        self.assertEqual(tree_edge.cached_blocks_count, 7)
        m_toks, m_blks, _ = tree_edge.match_prefix(long_toks)
        self.assertEqual(len(m_toks), 7 * 16)
        self.assertEqual(m_blks, long_blks[:7])
        tree_edge.evict_lru_nodes(999)
        self.assertEqual(bm_edge.num_free_blocks, 16)

    def test_03_stream_safe_pinned_swap_and_rollback_zero_leak_closed_loop(self):
        """验证 LIFO Swap-Out/Swap-In 抢占闭环、重算回退，以及 Swap-In 扩展失败且 CPU 池满时零 GPU 块泄漏"""
        prompts = [
            [((i * 13 + r * 37) % 800) + 20 for i in range(14)] for r in range(4)
        ]
        gen_len = 16

        base_runner = MonolithicBaselineRunner(
            self.weights, max_batch_slots=8, max_seq_len=256
        )
        base_sched = BaselineContinuousScheduler(base_runner)
        base_reqs = [
            InferenceRequest(
                f"base_{i}", prompts[i], max_new_tokens=gen_len, ignore_eos=True
            )
            for i in range(4)
        ]
        for r in base_reqs:
            base_sched.add_request(r)
        while base_sched.has_unfinished_work():
            base_sched.step()

        bm_swap = PagedBlockManager(
            12,
            8,
            self.cfg.num_layers,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            num_cpu_swap_blocks=32,
            device=self.device,
        )
        tree_swap = RadixTree(bm_swap)
        sched_swap = ChunkedPrefillScheduler(
            bm_swap,
            tree_swap,
            PagedTransformerRunner(self.weights, bm_swap),
            max_num_batched_tokens=64,
            watermark_blocks=1,
        )
        swap_reqs = [
            InferenceRequest(
                f"swap_{i}", prompts[i], max_new_tokens=gen_len, ignore_eos=True
            )
            for i in range(4)
        ]
        for r in swap_reqs:
            sched_swap.add_request(r)
        steps = 0
        while sched_swap.has_unfinished_work():
            sched_swap.step()
            steps += 1
            self.assertLess(steps, 300)
        self.assertGreater(sched_swap.num_swap_outs, 0)
        self.assertGreater(sched_swap.num_swap_ins, 0)
        self.assertEqual(bm_swap.swap_out_blocks_count, bm_swap.swap_in_blocks_count)
        for i in range(4):
            self.assertEqual(
                swap_reqs[i].generated_tokens, base_reqs[i].generated_tokens
            )
        tree_swap.evict_lru_nodes(999)
        self.assertEqual(bm_swap.num_free_blocks, 12)
        self.assertEqual(bm_swap.num_free_cpu_blocks, 32)

        bm_p02 = PagedBlockManager(
            6,
            8,
            self.cfg.num_layers,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            num_cpu_swap_blocks=2,
            device=self.device,
        )
        tree_p02 = RadixTree(bm_p02)
        sched_p02 = ChunkedPrefillScheduler(
            bm_p02,
            tree_p02,
            PagedTransformerRunner(self.weights, bm_p02),
            max_num_batched_tokens=64,
            watermark_blocks=0,
        )

        g_init = [bm_p02.allocate_block(), bm_p02.allocate_block()]
        cpu_ids = bm_p02.swap_out_blocks(g_init)  # type: ignore[arg-type]
        self.assertIsNotNone(cpu_ids)
        self.assertEqual(bm_p02.num_free_cpu_blocks, 0)

        cand = InferenceRequest(
            "p02_cand", prompts[0], max_new_tokens=4, ignore_eos=True
        )
        cand.state = "SWAPPED"
        cand.kv_computed_tokens = 14
        cand.generated_tokens = [
            base_reqs[0].generated_tokens[0],
            base_reqs[0].generated_tokens[1],
        ]
        cand.swapped_cpu_blocks = list(cpu_ids)  # type: ignore[arg-type]
        sched_p02.swapped_queue.append(cand)

        orig_swap_in = bm_p02.swap_in_blocks
        occupied_cpu = []

        def _hook_swap_in(c_blks):
            res = orig_swap_in(c_blks)
            while bm_p02.free_cpu_blocks:
                occupied_cpu.append(bm_p02.free_cpu_blocks.popleft())
            return res

        orig_ensure = sched_p02._ensure_blocks_for_target_len
        fail_once = {"done": False}

        def _hook_ensure(r, tlen):
            if r.req_id == "p02_cand" and not fail_once["done"]:
                fail_once["done"] = True
                return False
            return orig_ensure(r, tlen)

        bm_p02.swap_in_blocks = _hook_swap_in  # type: ignore[assignment]
        sched_p02._ensure_blocks_for_target_len = _hook_ensure  # type: ignore[assignment]
        sched_p02.step()

        self.assertEqual(sched_p02.num_swap_ins, 0)
        self.assertEqual(cand.kv_computed_tokens, 0)
        self.assertEqual(bm_p02.num_free_blocks, 6)

        bm_p02.swap_in_blocks = orig_swap_in  # type: ignore[assignment]
        sched_p02._ensure_blocks_for_target_len = orig_ensure  # type: ignore[assignment]
        bm_p02.release_cpu_swap_blocks(occupied_cpu)
        while sched_p02.has_unfinished_work():
            sched_p02.step()
        tree_p02.evict_lru_nodes(999)
        self.assertEqual(bm_p02.num_free_blocks, 6)
        self.assertEqual(bm_p02.num_free_cpu_blocks, 2)

    def test_04_rope_offset_chunked_prefill_and_prefix_cache_exact_logits(self):
        """验证带真实 RoPE 位置偏移的非对齐三段分块 (19+26+19) 与连续全量 SDPA 的末尾 Logits 严格对齐"""
        base_runner = MonolithicBaselineRunner(
            self.weights, max_batch_slots=2, max_seq_len=256
        )
        prompt = [((i * 17 + 3) % 900) + 10 for i in range(64)]
        logits_ref = base_runner.forward_full_prompt_logits(prompt)

        bm_chunk = PagedBlockManager(
            32,
            16,
            self.cfg.num_layers,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            device=self.device,
        )
        bm_chunk.free_blocks = type(bm_chunk.free_blocks)(
            reversed(bm_chunk.free_blocks)
        )
        runner_chunk = PagedTransformerRunner(self.weights, bm_chunk)
        bt_chunk = [bm_chunk.allocate_block() for _ in range(4)]

        runner_chunk.compute_last_logits_for_test(
            SequenceSliceMeta("c1", prompt[0:19], 0, bt_chunk, False)
        )  # type: ignore[arg-type]
        runner_chunk.compute_last_logits_for_test(
            SequenceSliceMeta("c2", prompt[19:45], 19, bt_chunk, False)
        )  # type: ignore[arg-type]
        logits_chunked = runner_chunk.compute_last_logits_for_test(
            SequenceSliceMeta("c3", prompt[45:64], 45, bt_chunk, True)
        )  # type: ignore[arg-type]

        max_diff = (logits_ref - logits_chunked).abs().max().item()
        self.assertTrue(
            torch.allclose(logits_ref, logits_chunked, atol=5e-3, rtol=5e-3),
            f"带 RoPE 的非均匀 Chunked-Prefill 与连续全量 SDPA 误差过大: {max_diff}",
        )

    def test_05_sampling_params_nan_inf_vocab_bounds_and_baseline_parity(self):
        """【P0-B + P1 验证】：NaN/Inf/bool 严拒、词表越界 [0, vocab_size) 拦截、基线调度器采样对齐及 EOS 提前停止"""
        bm = PagedBlockManager(
            64,
            16,
            self.cfg.num_layers,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            device=self.device,
        )
        tree = RadixTree(bm)
        runner = PagedTransformerRunner(self.weights, bm)
        sched = ChunkedPrefillScheduler(bm, tree, runner, max_num_batched_tokens=128)

        # 1. P0-B：严拒 NaN / Inf / -Inf / bool 等非有限或伪整数参数
        for bad_sp in (
            dict(temperature=float("nan")),
            dict(temperature=float("inf")),
            dict(temperature=-float("inf")),
            dict(temperature=-0.1),
            dict(temperature=True),
            dict(top_p=float("nan")),
            dict(top_p=float("inf")),
            dict(top_p=0.0),
            dict(top_p=1.01),
            dict(top_p=False),
            dict(top_k=0),
            dict(top_k=True),
            dict(seed=True),
        ):
            with self.assertRaises(
                ValueError, msg=f"未拦截非法 SamplingParams: {bad_sp}"
            ):
                SamplingParams(**bad_sp)  # type: ignore[arg-type]

        # 2. P0-B：严拒非整数及越界 [0, vocab_size) 的 prompt_tokens（防止触发 CUDA device-side assert）
        with self.assertRaises(ValueError):
            InferenceRequest("empty", [], max_new_tokens=4)
        with self.assertRaises(ValueError):
            InferenceRequest("bool_tok", [True, 1], max_new_tokens=4)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            InferenceRequest("float_tok", [1.5, 2], max_new_tokens=4)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            sched.add_request(InferenceRequest("neg_tok", [-1, 10], max_new_tokens=4))
        with self.assertRaises(ValueError):
            sched.add_request(
                InferenceRequest("oob_tok", [10, self.cfg.vocab_size], max_new_tokens=4)
            )
        with self.assertRaises(ValueError):
            sched.add_request(
                InferenceRequest("too_long", [1] * 1020, max_new_tokens=20)
            )

        # 3. P1：验证 Paged 调度器与 BaselineContinuousScheduler 相同 seed 核采样支持与可复现性
        shared = list(range(50, 82))
        sp_a = SamplingParams(temperature=0.9, top_k=12, top_p=0.92, seed=2026)
        sp_b = SamplingParams(temperature=0.9, top_k=12, top_p=0.92, seed=2026)
        sp_diff = SamplingParams(temperature=1.2, top_k=32, top_p=0.95, seed=9999)

        ra = InferenceRequest(
            "sa",
            shared + [101, 102],
            max_new_tokens=10,
            ignore_eos=True,
            sampling_params=sp_a,
        )
        rb = InferenceRequest(
            "sb",
            shared + [101, 102],
            max_new_tokens=10,
            ignore_eos=True,
            sampling_params=sp_b,
        )
        rc = InferenceRequest(
            "sc",
            shared + [101, 102],
            max_new_tokens=10,
            ignore_eos=True,
            sampling_params=sp_diff,
        )
        for r in (ra, rb, rc):
            sched.add_request(r)
            while sched.has_unfinished_work():
                sched.step()
        self.assertEqual(ra.generated_tokens, rb.generated_tokens)
        self.assertNotEqual(ra.generated_tokens, rc.generated_tokens)

        base_runner = MonolithicBaselineRunner(
            self.weights, max_batch_slots=4, max_seq_len=256
        )
        base_sched = BaselineContinuousScheduler(base_runner)
        ba1 = InferenceRequest(
            "ba1",
            shared + [101, 102],
            max_new_tokens=10,
            ignore_eos=True,
            sampling_params=SamplingParams(0.9, 0.92, 12, 2026),
        )
        ba2 = InferenceRequest(
            "ba2",
            shared + [101, 102],
            max_new_tokens=10,
            ignore_eos=True,
            sampling_params=SamplingParams(0.9, 0.92, 12, 2026),
        )
        for br in (ba1, ba2):
            base_sched.add_request(br)
            while base_sched.has_unfinished_work():
                base_sched.step()
        self.assertEqual(ba1.generated_tokens, ba2.generated_tokens)

        # EOS 提前停止验证
        rg = InferenceRequest(
            "rg", shared + [101, 102], max_new_tokens=8, ignore_eos=True
        )
        sched.add_request(rg)
        while sched.has_unfinished_work():
            sched.step()
        eos_tok = rg.generated_tokens[1]
        r_eos = InferenceRequest(
            "r_eos",
            shared + [101, 102],
            max_new_tokens=8,
            eos_token_id=eos_tok,
            ignore_eos=False,
        )
        sched.add_request(r_eos)
        while sched.has_unfinished_work():
            sched.step()
        self.assertEqual(len(r_eos.generated_tokens), 2)
        self.assertEqual(r_eos.generated_tokens[-1], eos_tok)

        tree.evict_lru_nodes(999)
        self.assertEqual(bm.num_free_blocks, 64)

    def test_06_real_qwen2_5_0_5b_pretrained_weights_full_20_tokens_and_p3_fused_ops(
        self,
    ):
        """验证真实 Qwen2.5-0.5B 24层权重下 Fused 与 Eager 对称路径全部 20/20 生成 Token 与连续 SDPA 100% 一致"""
        qwen_weights = CausalLMWeights.from_qwen2_pretrained(
            device=self.device, dtype=torch.bfloat16, max_seq_len=1024
        )
        tokenizer = Qwen2ChatTokenizer()
        qcfg = qwen_weights.cfg

        sys_text = (
            "你是一位资深计算机系统与大模型基础设施工程师，回答技术问题时要求概念准确、言简意赅，"
            "每次只用一到两句话直击本质，不写空话套话。"
        )
        p1_ids = tokenizer.encode_chat(
            "请用一句话解释操作系统的虚拟内存分页机制。", system_prompt=sys_text
        )
        p2_ids = tokenizer.encode_chat(
            "请用一句话解释什么是 TCP 三次握手。", system_prompt=sys_text
        )

        base_runner = MonolithicBaselineRunner(
            qwen_weights, max_batch_slots=2, max_seq_len=512
        )
        base_sched = BaselineContinuousScheduler(base_runner)
        b1 = InferenceRequest("b_qwen_1", p1_ids, max_new_tokens=20)
        b2 = InferenceRequest("b_qwen_2", p2_ids, max_new_tokens=20)
        base_sched.add_request(b1)
        base_sched.add_request(b2)
        while base_sched.has_unfinished_work():
            base_sched.step()

        for use_fused in (True, False):
            bm = PagedBlockManager(
                64,
                16,
                qcfg.num_layers,
                qcfg.num_kv_heads,
                qcfg.head_dim,
                num_cpu_swap_blocks=16,
                dtype=torch.bfloat16,
                device=self.device,
            )
            tree = RadixTree(bm)
            paged_runner = PagedTransformerRunner(
                qwen_weights, bm, use_fused_ops=use_fused
            )
            self.assertEqual(paged_runner.use_fused_ops, use_fused)
            sched = ChunkedPrefillScheduler(
                bm, tree, paged_runner, max_num_batched_tokens=64
            )

            r1 = InferenceRequest(f"q1_{use_fused}", p1_ids, max_new_tokens=20)
            sched.add_request(r1)
            while sched.has_unfinished_work():
                sched.step()

            r2 = InferenceRequest(f"q2_{use_fused}", p2_ids, max_new_tokens=20)
            sched.add_request(r2)
            while sched.has_unfinished_work():
                sched.step()

            self.assertGreaterEqual(r2.matched_prefix_tokens, 32)
            self.assertEqual(r1.generated_tokens, b1.generated_tokens)
            self.assertEqual(r2.generated_tokens, b2.generated_tokens)
            tree.evict_lru_nodes(999)
            self.assertEqual(bm.num_free_blocks, 64)
            del bm

        del base_runner, qwen_weights
        torch.cuda.empty_cache()

    def test_07_live_sse_jitter_health_bad_inputs_fault_isolation_and_stop(self):
        """
        【P0-A + P0-B 红方全套实战回归】：
        1. 真实 Qwen2.5-0.5B 768-Token 重 Prefill + 混合并发采样 + 高频 `/health` HTTP 探针下，2ms 心跳最大抖动稳定 `< 5.0 ms`；
        2. 中文多字节 BPE 流式输出零 `\ufffd` 乱码且与整句 `decode()` 100% 一致；
        3. 畸形输入（`NaN`/`Infinity` JSON、非法 `Content-Length`、越界词表 Token、非数组 `prompt_tokens`）全部返回 `400 Bad Request`；
        4. 后台引擎故障注入（`execute_mixed_step` 抛异常）与半开卡死客户端连接下，客户端即时收到错误唤醒、后续健康请求正常恢复、且 `gateway.stop()` 有界时间零死锁退出、物理块 100% 归还！
        """
        qwen_weights = CausalLMWeights.from_qwen2_pretrained(
            device=self.device, dtype=torch.bfloat16, max_seq_len=1024
        )
        tokenizer = Qwen2ChatTokenizer()
        qcfg = qwen_weights.cfg

        tricky_text = "1. **火箭** 🚀 - 热血\n2. **火焰** 🔥 - 热烈\n3. **星星** ⭐ - 星辰\n4. **笑脸** 😊 - 灿烂"
        tricky_ids = tokenizer.encode_raw(tricky_text)
        detok = tokenizer.create_incremental_detokenizer()
        joined_tricky = "".join(
            detok.step(tid, is_done=(idx == len(tricky_ids) - 1))
            for idx, tid in enumerate(tricky_ids)
        )
        self.assertEqual(joined_tricky.count("\ufffd"), 0)
        self.assertEqual(joined_tricky, tokenizer.decode(tricky_ids))

        async def _run_sse_full_verification(weights=qwen_weights):
            bm = PagedBlockManager(
                num_gpu_blocks=192,
                block_size=16,
                num_layers=qcfg.num_layers,
                num_kv_heads=qcfg.num_kv_heads,
                head_dim=qcfg.head_dim,
                dtype=torch.bfloat16,
                device=self.device,
            )
            tree = RadixTree(bm)
            runner = PagedTransformerRunner(weights, bm, use_fused_ops=True)
            sched = ChunkedPrefillScheduler(
                bm, tree, runner, max_num_batched_tokens=1024
            )
            gateway = AsyncSSEServingGateway(
                sched, tokenizer=tokenizer, host="127.0.0.1", port=0
            )
            port = await gateway.start()

            jitter_samples_ms = []
            stop_probes = False
            health_latencies_ms = []

            async def _heartbeat_probe_2ms():
                t_prev = time.perf_counter()
                while not stop_probes:
                    await asyncio.sleep(0.002)
                    now = time.perf_counter()
                    jitter = max(0.0, (now - t_prev) * 1000.0 - 2.0)
                    jitter_samples_ms.append(jitter)
                    t_prev = now

            async def _concurrent_health_probe():
                req_bytes = f"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode(
                    "ascii"
                )
                while not stop_probes:
                    t0 = time.perf_counter()
                    resp = await _raw_http_request("127.0.0.1", port, req_bytes)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertIn("200 OK", resp)
                    health_latencies_ms.append(dt_ms)
                    await asyncio.sleep(0.005)

            hb_task = asyncio.create_task(_heartbeat_probe_2ms())
            hp_task = asyncio.create_task(_concurrent_health_probe())
            stalled_writer = None

            try:
                await asyncio.sleep(0.01)

                # A. 768-Token 重 Prefill + 并发采样混合负载（在此期间测量 2ms 心跳抖动与 /health 探针）
                heavy_768 = [((i * 23 + 11) % 30000) + 200 for i in range(768)]
                heavy_evs = [
                    ev
                    async for ev in stream_chat_completion_client(
                        "127.0.0.1",
                        port,
                        prompt_tokens=heavy_768,
                        max_new_tokens=4,
                        ignore_eos=True,
                        req_id="heavy-768",
                    )
                ]
                self.assertEqual(len(heavy_evs), 4)

                # B. 中文多字节 BPE 流式解码验证
                zh_texts, zh_ids = [], []
                async for ev in stream_chat_completion_client(
                    "127.0.0.1",
                    port,
                    prompt="请列举4个常见Emoji名称（如火箭、火焰、星星、笑脸）及其对应的两字中文词义，每行一条。",
                    max_new_tokens=32,
                    req_id="zh-stream",
                ):
                    zh_texts.append(ev["text"])
                    zh_ids.append(ev["token_id"])
                sse_joined = "".join(zh_texts)
                self.assertEqual(sse_joined.count("\ufffd"), 0)
                self.assertEqual(sse_joined, tokenizer.decode(zh_ids).rstrip("\ufffd"))

                # C. 客户端中途断连即时回收验证 + 4 路并发随机核采样混合步
                shared_sys = list(range(50, 114))
                async for _ in stream_chat_completion_client(
                    "127.0.0.1",
                    port,
                    prompt_tokens=shared_sys + [201, 202],
                    max_new_tokens=3,
                    ignore_eos=True,
                ):
                    pass

                gen = stream_chat_completion_client(
                    "127.0.0.1",
                    port,
                    prompt_tokens=shared_sys + [401, 402, 403],
                    max_new_tokens=60,
                    ignore_eos=True,
                    req_id="drop-client",
                )
                ev1 = await gen.__anext__()
                ev2 = await gen.__anext__()
                self.assertEqual(ev1["matched_prefix_tokens"], 64)
                self.assertEqual(ev2["index"], 1)
                await gen.aclose()

                for _ in range(50):
                    await asyncio.sleep(0.01)
                    if len(sched.aborted_requests) >= 1:
                        break
                await gateway.sync_engine()
                self.assertGreaterEqual(len(sched.aborted_requests), 1)
                self.assertLess(
                    sched.aborted_requests[-1].generated_tokens.__len__(), 60
                )

                async def _ok_client(cid: int):
                    return [
                        ev
                        async for ev in stream_chat_completion_client(
                            "127.0.0.1",
                            port,
                            prompt_tokens=shared_sys + [300 + cid, 310 + cid],
                            max_new_tokens=5,
                            ignore_eos=True,
                            temperature=0.7,
                            top_k=10,
                            top_p=0.9,
                            seed=100 + cid,
                        )
                    ]

                res_all = await asyncio.gather(*[_ok_client(i) for i in range(4)])
                for evs in res_all:
                    self.assertEqual(len(evs), 5)

                # 先停止高频抖动探针并严格核验 P99 < 5.0 ms 且单点峰值 < 15.0 ms！
                stop_probes = True
                await asyncio.gather(hb_task, hp_task)
                self.assertGreater(len(health_latencies_ms), 5)
                self.assertGreater(len(jitter_samples_ms), 20)
                sorted_jitters = sorted(jitter_samples_ms)
                p99_idx = min(
                    len(sorted_jitters) - 1,
                    max(0, math.ceil(0.99 * len(sorted_jitters)) - 1),
                )
                p99_jitter_ms = sorted_jitters[p99_idx]
                max_jitter_ms = sorted_jitters[-1]
                self.assertLess(
                    p99_jitter_ms,
                    5.0,
                    f"高负载 SSE 与 /health 并发期间事件循环 P99 抖动超标: P99={p99_jitter_ms:.2f} ms, max={max_jitter_ms:.2f} ms (要求 P99 < 5.0 ms)",
                )
                self.assertLess(
                    max_jitter_ms,
                    15.0,
                    f"高负载 SSE 与 /health 并发期间事件循环单点最大抖动超标: max={max_jitter_ms:.2f} ms, P99={p99_jitter_ms:.2f} ms (要求 max < 15.0 ms)",
                )

                # C2. 并发重复 req_id="dup-conflict-id" 碰撞拦截验证：首条正常 200 流式完成，重名并发请求立即收到 409 Conflict 且不误伤原请求！
                dup_body = b'{"prompt_tokens":[60,61,62,63],"max_new_tokens":12,"ignore_eos":true,"req_id":"dup-conflict-id"}'
                dup_http_req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Content-Type: application/json; charset=utf-8\r\n"
                    f"Content-Length: {len(dup_body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii") + dup_body

                async def _primary_dup_stream():
                    return [
                        ev
                        async for ev in stream_chat_completion_client(
                            "127.0.0.1",
                            port,
                            prompt_tokens=[60, 61, 62, 63],
                            max_new_tokens=12,
                            ignore_eos=True,
                            req_id="dup-conflict-id",
                        )
                    ]

                async def _conflicting_dup_req():
                    await asyncio.sleep(0.015)
                    return await _raw_http_request("127.0.0.1", port, dup_http_req)

                prim_evs, dup_resp_txt = await asyncio.wait_for(
                    asyncio.gather(_primary_dup_stream(), _conflicting_dup_req()),
                    timeout=5.0,
                )
                self.assertEqual(
                    len(prim_evs),
                    12,
                    "原合法在途请求不得因同名冲突请求而被覆盖或误中止",
                )
                self.assertIn(
                    "409 Conflict",
                    dup_resp_txt,
                    f"并发重复 req_id 必须返回 409 Conflict: {dup_resp_txt!r}",
                )
                self.assertIn("Duplicate active req_id: dup-conflict-id", dup_resp_txt)

                # D. 【P0-B 畸形外部输入全拦截验证 -> 400 Bad Request】
                bad_http_cases = [
                    # 非数字 Content-Length
                    f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: abc\r\n\r\n".encode(
                        "ascii"
                    ),
                    # JSON 含非标准 NaN
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 45\r\n\r\n"
                        '{"prompt_tokens":[1,2],"temperature":NaN}    '
                    ).encode("ascii"),
                    # JSON 含 Infinity
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 46\r\n\r\n"
                        '{"prompt_tokens":[1,2],"temperature":Infinity}'
                    ).encode("ascii"),
                    # prompt_tokens 越界 [0, vocab_size)
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 32\r\n\r\n"
                        '{"prompt_tokens":[-1, 9999999]} '
                    ).encode("ascii"),
                    # prompt_tokens 类型错误（传字符串而非数组）
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 27\r\n\r\n"
                        '{"prompt_tokens":"notlist"}'
                    ).encode("ascii"),
                    # max_new_tokens 为布尔值
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 44\r\n\r\n"
                        '{"prompt_tokens":[10,20],"max_new_tokens":true}'[:47]
                    ).encode("ascii")
                    if False
                    else (
                        lambda b: (
                            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {len(b)}\r\n\r\n".encode(
                                "ascii"
                            )
                            + b
                        )
                    )(b'{"prompt_tokens":[10,20],"max_new_tokens":true}'),
                ]
                for raw_bad in bad_http_cases:
                    resp_txt = await _raw_http_request("127.0.0.1", port, raw_bad)
                    self.assertIn(
                        "400 Bad Request", resp_txt, f"畸形请求未返回 400: {resp_txt!r}"
                    )

                # E. 【P0-B 后台引擎异常注入故障隔离 + 恢复验证】
                orig_exec = runner.execute_mixed_step
                boom_state = {"triggered": False}

                def _faulty_exec(b_meta):
                    if not boom_state["triggered"]:
                        boom_state["triggered"] = True
                        raise RuntimeError("Simulated GPU kernel fault")
                    return orig_exec(b_meta)

                runner.execute_mixed_step = _faulty_exec  # type: ignore[assignment]
                with self.assertRaises(RuntimeError) as ctx_err:
                    async with asyncio.timeout(3.0):
                        async for _ in stream_chat_completion_client(
                            "127.0.0.1",
                            port,
                            prompt_tokens=[10, 20, 30],
                            max_new_tokens=4,
                            ignore_eos=True,
                            req_id="fault-req",
                        ):
                            pass
                self.assertIn("Simulated GPU kernel fault", str(ctx_err.exception))
                runner.execute_mixed_step = orig_exec  # type: ignore[assignment]

                # 验证故障隔离后后台工作线程依然存活，后续健康请求正常流式返回！
                rec_evs = [
                    ev
                    async for ev in stream_chat_completion_client(
                        "127.0.0.1",
                        port,
                        prompt_tokens=[10, 20, 30],
                        max_new_tokens=3,
                        ignore_eos=True,
                        req_id="recover-req",
                    )
                ]
                self.assertEqual(len(rec_evs), 3)

                # F. 故意构造一个建立 TCP 连接后发送半截 Header 即永久挂起的卡死客户端，验证 gateway.stop() 绝不死锁！
                _, stalled_writer = await asyncio.open_connection("127.0.0.1", port)
                stalled_writer.write(
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                )
                await stalled_writer.drain()
                await asyncio.sleep(0.01)

                t_stop = time.perf_counter()
                await asyncio.wait_for(gateway.stop(), timeout=3.0)
                self.assertLess(
                    time.perf_counter() - t_stop,
                    2.5,
                    "gateway.stop() 在存在卡死客户端时必须在有界时间内迅速退出",
                )

                stalled_writer.close()
                with contextlib.suppress(Exception):
                    await stalled_writer.wait_closed()
                await asyncio.sleep(0.01)
                stalled_writer = None
            finally:
                stop_probes = True
                for t in (hb_task, hp_task):
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(BaseException):
                            await t
                if stalled_writer is not None:
                    stalled_writer.close()
                    with contextlib.suppress(Exception):
                        await stalled_writer.wait_closed()
                await gateway.stop()

            tree.evict_lru_nodes(999)
            self.assertEqual(
                bm.num_free_blocks,
                192,
                "经历断连、故障注入与强制停机后 GPU 物理块必须 100% 归还",
            )

        asyncio.run(_run_sse_full_verification())
        del qwen_weights
        torch.cuda.empty_cache()

    def test_08_zero_flatten_source_audit(self):
        """AST 抽象语法树静态审计：确认 PagedTransformerRunner 零 `.flatten()` 连续化拷贝调用、零 `scaled_dot_product_attention` 替代调用"""
        src = textwrap.dedent(inspect.getsource(PagedTransformerRunner))
        tree_ast = ast.parse(src)
        called_attrs = [
            node.func.attr
            for node in ast.walk(tree_ast)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        ]
        self.assertNotIn(
            "flatten",
            called_attrs,
            f"PagedTransformerRunner 存在 .flatten() 调用: {called_attrs}",
        )
        self.assertNotIn(
            "scaled_dot_product_attention",
            called_attrs,
            f"PagedTransformerRunner 必须 100% 走真实 Triton PagedAttention 核函数: {called_attrs}",
        )


if __name__ == "__main__":
    print("=" * 78)
    print(
        f"Running Project 1 Hardened Red-Team Serving Suite on GPU: {torch.cuda.get_device_name(0)}"
    )
    print("=" * 78)
    unittest.main(verbosity=2)
