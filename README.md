<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yuri-infra/qwen-paged-serving/main/assets/hero-dark.svg?v=4">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/yuri-infra/qwen-paged-serving/main/assets/hero-light.svg?v=4">
  <img alt="qwen-paged-serving — GPU Systems Lab 02" src="https://raw.githubusercontent.com/yuri-infra/qwen-paged-serving/main/assets/hero-light.svg?v=4" width="100%">
</picture>

<p align="center">
  <a href="https://yuri-infra.github.io/#serving"><strong>⚡ Live Simulator ↗</strong></a> &nbsp;·&nbsp;
  <a href="#system-architecture"><strong>Architecture</strong></a> &nbsp;·&nbsp;
  <a href="benchmarks/local_serving_benchmark_report.md"><strong>Benchmarks</strong></a> &nbsp;·&nbsp;
  <a href="tests/test_serving_all.py"><strong>Tests (8/8)</strong></a> &nbsp;·&nbsp;
  <a href="llm_serving/paged_attention.py"><strong>PagedAttn</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/yuri-infra"><strong>← Profile</strong></a>
</p>

<p align="center">
  <code>Triton PagedAttention</code> &nbsp;<code>Radix-Tree Cache</code> &nbsp;<code>Chunked-Prefill</code> &nbsp;<code>LIFO Pinned Swap</code> &nbsp;<code>asyncio SSE</code> &nbsp;<code>Qwen2.5-0.5B BF16</code>
</p>

# qwen-paged-serving · 基于真实 Triton PagedAttention、堆索引 Radix-Tree 与抢占式调度的 LLM 推理引擎

本工程以本机真实预训练大模型 **`Qwen/Qwen2.5-0.5B-Instruct`**（`24` 层，GQA `14Q/2KV`，词表 `151,936`，`BF16`）为负载，并跨仓库联动挂载 **[`fused-cuda-triton-inductor`](https://github.com/yuri-infra/fused-cuda-triton-inductor)** 已验收的原生 CUDA C++ (`.cu`) `FusedAddRMSNorm` 与 `Triton SwiGLU` 融合算子，实现从非连续块寻址 Triton 核函数、OS 分页与锁页内存换入换出、`heapq` 边尾局部切分前缀树到后台工作线程解耦 SSE 流式网关的推理闭环。

---

## System Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yuri-infra/qwen-paged-serving/main/assets/arch-dark.svg?v=4">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/yuri-infra/qwen-paged-serving/main/assets/arch-light.svg?v=4">
  <img alt="Async SSE Gateway, Radix-Tree Scheduler, and Triton PagedAttention Serving Engine Architecture" src="https://raw.githubusercontent.com/yuri-infra/qwen-paged-serving/main/assets/arch-light.svg?v=4" width="100%">
</picture>

---

## 1. 目录结构与模块职责

```text
qwen-paged-serving/
├── README.md
├── llm_serving/
│   ├── __init__.py
│   ├── paged_attention.py                    # [数据面核函数] 4 个真实 Triton 算子（含非连续步长保护与零截断 Split-KV / Grid-Stride 循环）
│   ├── block_manager.py                      # [OS 虚拟内存] 非连续 GPU 物理页池、引用计数、写时复制(CoW)、跨流同步安全的 CPU Pinned Memory Swap
│   ├── radix_cache.py                        # [数据结构] 16-Token 块元组键控压缩前缀树、heapq O(log N) 边尾按需局部切分驱逐与 CoW 同步锁降级
│   ├── model_runner.py                       # [模型执行器] 零 .flatten() Ragged 执行器 + 联动 .cu RMSNorm/Triton SwiGLU + Top-K/Top-P 采样 + UTF-8 安全增量解码
│   ├── scheduler.py                          # [抢占调度器] 统一 kv_computed_tokens 状态机、CoW 锁降级防死锁、LIFO Swap-Out/Swap-In 与零泄漏回退闭环
│   └── sse_gateway.py                        # [异步流式层] asyncio(epoll) 网络层 + 独立后台 GPU 工作线程 + call_soon_threadsafe 投递 + 断连即时 KV 回收
├── tests/
│   └── test_serving_all.py                   # 8 大项严苛单测与红方回归套件（全覆盖 CoW 僵尸锁、Swap 回退、2ms 心跳抖动、多字节 BPE 解码与非连续视图）
└── benchmarks/
    ├── bench_serving_e2e.py                  # ABA 多轮交替中位数压测脚本（含融合算子消融、torch.profiler 事件计数、空树冷启动与异步心跳探针）
    └── local_serving_benchmark_report.md     # 本机实测生成的性能对比、微架构剖析与核函数计数报告
```

---

## 2. 运行与验证命令

```bash
# 可选：将 fused-cuda-triton-inductor 克隆为同级目录（或设置 FUSED_OPS_ROOT）以自动启用 .cu RMSNorm + Triton SwiGLU 跨仓库融合
export PATH="/usr/local/cuda-12.6/bin:$PATH"
cd qwen-paged-serving

# 1. 运行全部 8 大项底层机制、边界回归、真实 Qwen2.5 20/20 全序列对齐与 AST 审计单测
python3 tests/test_serving_all.py

# 2. 运行 ABA 交替中位数压测与跨仓库融合消融实验，生成 local_serving_benchmark_report.md
python3 benchmarks/bench_serving_e2e.py
```

---

## 3. 核心工程设计与微架构说明

### 3.1 真实 Triton PagedAttention 数据面与输入边界加固（`paged_attention.py`）
- **GQA 分组 Tensor Core `tl.dot` + 自适应零截断 Split-KV Decode**：针对 `Qwen2.5` 的 `14Q / 2KV`（7:1 异构头比），将同组 `7` 个 Query 头填充至 `BLOCK_G=16` 调动硬件 Tensor Core，每块物理 KV 页仅从显存读取 **1 次** 即同时服务同组全部 Query 头；核函数内部按每条序列真实 `ctx_len` 独立计算 `local_bps = tl.cdiv(total_seq_blks, NUM_SPLITS)`，杜绝低估 `max_context_len` 引发尾部截断。在 `B=16, Context=1024` 5 轮 ABA 实测中，单层耗时 **`65.4 us`**（旧版 `.flatten()` 重排拷贝 + SDPA 为 `115.1 us`，提速 **`1.76x`**，且消除每次 `8.22 MB` 的连续 KV 临时拷贝）。
- **步长契约与 Grid-Stride Prefill**：严格区分只读输入（非连续视图自动 `.contiguous()` 保护并用 `torch.empty` 分配连续输出）与原地写张量（`k_pool/v_pool` 及原位旋转 `q/k` 强制校验 `stride(-1) == 1`），`triton_paged_chunked_prefill_attention` 沿 Query 维采用 Grid-Stride 循环确保任意 `max_q_len` 零遗漏。

### 3.2 `heapq` 边尾局部切分 `RadixTree`、CoW 同步锁降级与无泄漏抢占闭环
- **`heapq` 最小堆 + 边尾按需切分驱逐**（`radix_cache.py`）：维护惰性最小堆以 $O(\log N)$ 弹出最久未访问无引用叶子；当长压缩叶子边持有 $M$ 块而仅需淘汰 $K < M$ 块时，仅从边尾截断释放最后 $K$ 个冷块，保留前 $M - K$ 个热公共前缀继续驻留缓存。
- **CoW 同步锁降级与词表越界守卫**（`scheduler.py`）：当 100% 满命中尾块重算触发 CoW 替换为私有新块后，立即调用 `downgrade_lock_to_prefix_blocks` 解除对脱钩旧块的树引用锁，并在首轮 Prefill 完成后对无引用旧块原地去重合并；`validate_request` 严格校验 `prompt_tokens` 全部为 `[0, vocab_size)` 内整数；`Swap-In` 失败回退且 CPU 池已满时显式归还 GPU 块并回退重算，确保零块泄漏。

### 3.3 后台引擎线程故障隔离网关与全热路径预热（`sse_gateway.py`）
- **事件循环非阻塞解耦与架构演进权衡**：`start()` 对外监听前一次性预热 `CUDACachingAllocator` 多档位缓存段、`M={4, 33, 64, 128, 512, 768}` Prefill、`q_len=1` Decode、Prefill+Decode 混合步、Split-KV `{1,2,4,8}` 及核采样算子链，并在后台工作线程逐层执行 `gil_scoped_release` 同步与微秒级定时让出。在高并发 `/health` 探针与 768-Token 重 Prefill 期间，2ms 心跳探针 `P99` 事件循环抖动稳定 **`< 5.0 ms`**（常态实测 `~1.1 ms`，基准压测单轮峰值 `2.45 ms`）。单进程多线程方案需通过逐层同步让出以换取低延迟事件响应；面向更高并发生产部署时，可进一步演进为多进程 + ZMQ / 共享内存（SHM）完全隔离 GIL 的解耦架构。
- **严密输入边界、重名请求防碰撞与故障隔离**：通过 `parse_constant` 严拒 `NaN/Infinity` JSON，全量捕获畸形输入统一返回 `400 Bad Request`；对并发重复 `req_id` 在锁内原子校验并立即返回 `409 Conflict`（杜绝覆盖或误中止原在途请求）；后台工作线程异常时自动清理在途请求并向挂起客户端投递错误哨兵，`stop()` 对卡死连接施加有界取消与传输层 `abort()`，绝不死锁。

---

## 4. 实测指标摘要（真实 `Qwen2.5-0.5B-Instruct` 24层 BF16 · 对称消融 ABA 中位数）

完整数据与微架构剖析见 [local_serving_benchmark_report.md](benchmarks/local_serving_benchmark_report.md)：
- **1056-Token TTFT 与对称跨仓库融合消融**：连续 SDPA 强基线为 `54.62 ms`；本引擎冷启动（0% 命中）为 **`45.09 ms`**（`1.21x`）；命中 `1024` 共享前缀（仅算 32 tokens）时，共享相同注意力快路径的纯 Eager Norm/MLP 为 `19.85 ms`（单步 `814` 个 CUDA 事件），联动挂载 **[`fused-cuda-triton-inductor`](https://github.com/yuri-infra/fused-cuda-triton-inductor)** 原生 `.cu` `FusedAddRMSNorm` + `Triton SwiGLU` 后压减至 `400` 个事件（消除 `414` 次冗余小内核发射），命中 TTFT 进一步降至 **`15.28 ms`**（较基线降低 **`72.0%` / `3.57x`**，较对称纯 Eager 提速 **`23.0%`**）。
- **突发长文本冲击下流式尾延迟**：12 路活跃 Decode 遭遇 `4 × 768` 长文本突发注入时，Chunked-Prefill（预算 `96`）将 `ITL P99` 从原子预填充基线的 `289.03 ms` 降至 **`27.45 ms`**（降低 **`90.5%`**，`10.53x`）。
- **同等 `16,384` KV 槽位预算 · `t=0` 空树冷启动 24 路多轮吞吐**：从连续预分配基线的 `114.0 tokens/s` 提升至 **`839.9 tokens/s`**（**`7.37x`**，内部碎片率从 `35.99%` 降至 **`0.63%`**）。
