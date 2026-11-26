# `qwen-paged-serving` 实机性能验证报告（真实 `Qwen2.5-0.5B-Instruct` 权重 · 跨仓库融合消融 · ABA 交替中位数）

- **实测时间**：2026-11-20 01:52:38
- **实测硬件**：`NVIDIA GeForce RTX 5060 Laptop GPU`（`26` SMs，显存 `7.93 GB`，256MB 持续 D2D 物理带宽上限 `~312.6 GB/s`）
- **实测模型**：本地真实预训练 **`Qwen/Qwen2.5-0.5B-Instruct`**（`24` 层，`Hidden=896`，GQA `14Q/2KV`，`HeadDim=64`，`Vocab=151936`，`BF16` 权重总计 `0.92 GB`）
- **真实中文推理抽样校验**：Prompt `"用一句话说明分页内存如何消除外部碎片。"` → 引擎流式输出：`"分页内存通过将数据分散到多个页面中，减少了内存碎片，提高了内存的利用率。"`
- **数据面底层 Triton 核函数单轮实测调用计数**：`{'ragged_rope': 792, 'reshape_and_cache': 792, 'paged_decode': 720, 'paged_prefill': 240}`（零 `.flatten()` 连续化拷贝）

---

## 1. 数据面单算子对比：假分页 `.flatten()` 连续拷贝 vs 真实 Triton `PagedAttention` (`B=16, Context=1024`)

| 数据面实现方式 | 单层中位耗时 (us) | 单次调用额外临时显存拷贝 (MB) | **速度比与显存开销说明** |
| :--- | :---: | :---: | :--- |
| 旧版 `.flatten()` 重排拷贝 + SDPA | 115.1 | 8.22 MB | 每次需在显存中物化连续 `[B, S, Hkv, Dh]` 副本 |
| **真实 Triton `PagedAttention` (Split-KV)** | **65.4** | **0.22 MB** | **1.76x 速度，消除连续 KV 重排拷贝** |

---

## 2. 端到端服务指标总表（强基线连续 SDPA vs Paged + Radix-Cache + `fused-cuda-triton-inductor` 融合算子，ABA 中位数）

| 评测工况与指标 | 连续预分配强基线 (原生 SDPA) | **本引擎实测表现** | **客观对比说明** |
| :--- | :---: | :---: | :--- |
| **1056-Token 首字延迟 TTFT（冷启动 0% 命中）** | 54.62 ms | **45.09 ms** | 未命中缓存时全量计算 1056 tokens（1.21x） |
| **1056-Token 首字延迟 TTFT（命中 1024 前缀 · 纯 Eager 归一化/激活）** | 54.62 ms | **19.85 ms** | 仅算新增 32 tokens（单步 `814` 次 CUDA Kernel 发射） |
| **1056-Token 首字延迟 TTFT（命中 1024 前缀 · 联动 `.cu` RMSNorm + SwiGLU）** | 54.62 ms | **15.28 ms** | **总降幅 72.0% (3.57x)**，较纯 Eager 进一步降低 **23.0%** |
| **12 路流式 Decode 遭 4×768 突发长文本冲击 ITL P50 / P99** | 39.16 / 289.03 ms | **18.37 / 27.45 ms** | **P99 尾延迟降低 90.5% (10.53x)**，消除队头阻塞 |
| **同等 16,384 KV 槽位预算 · 空树冷启动 24 路多轮吞吐** | 114.0 tokens/s | **839.9 tokens/s** | **提升 7.37x**（`t=0` 空树起算，动态前缀命中率 `83.8%`） |
| **运行期 KV Cache 显存内部碎片率** | 35.99% | **0.63%** | 16-Token 页帧按需分配，仅尾部未满页存在少量内部碎片 |
| **SSE 网关在 768-Token 重 Prefill 期间 2ms 事件循环最大抖动** | 41.67 ms (旧同步协程) | **2.45 ms** | 后台引擎工作线程解耦 + `call_soon_threadsafe` 跨线程投递（`< 5 ms`） |

---

## 3. 微架构瓶颈剖析与跨项目联动消融（为什么 32-Token 命中 TTFT 高于理论带宽下界）

1. **纯物理显存带宽下界估算**：`Qwen2.5-0.5B-Instruct` 全模型 BF16 参数约 `0.92 GB`，按本机 RTX 5060 实测持续 D2D 物理带宽上限 `312.6 GB/s` 折算，单次读取全部权重的纯 DRAM 传输下界约为 **`2.94 ms`**。
2. **Host 内核发射税（Launch Overhead）定量拆解**：在 `M=32` 的小 Batch 尾块重算场景下，单算子 GPU 实际执行耗时仅十余微秒，瓶颈转移至 WSL2 CPU 端 Python/ATen Dispatcher 与 Triton 发射开销：
   - 未启用融合算子时（`use_fused_ops=False`），`torch.profiler` 实测单步共发射 **`814`** 个 CUDA Kernels（每层 `_qwen2_rmsnorm` 拆分为 `to(fp32)/pow/mean/rsqrt/mul/to(bf16)/mul` 等零碎逐元素内核 + `chunk/silu/mul`），CPU 发射排队延迟将该步拉长至 **`19.85 ms`**；
   - 联动挂载 **`fused-cuda-triton-inductor`** 的原生 CUDA C++ `.cu` `FusedAddRMSNorm`（`uint4` 128-bit 向量化单 Pass 寄存器驻留）与 `Triton SwiGLU` 后，单步 CUDA Kernel 发射数压减至 **`400`** 个（消除 `414` 次冗余小内核发射与中间激活读写），命中 TTFT 进一步降至 **`15.28 ms`**（提速 **`23.0%`**）。
   - 剩余耗时与 `~3.0 ms` 纯带宽下界的差距主要来自 24 层未启用 `CUDA Graphs` 捕获的 Python 循环调度及独立 `q/k/v` 小矩阵 GEMM 波次量化；若对固定 Decode Batch 进一步引入 `CUDA Graphs` 固化整图发射，可继续逼近硬件带宽下界。

---

## 4. 紧缩显存池 LIFO `Swap-Out / Swap-In` 抢占闭环实测

- **测试配置**：物理池仅限 `36` 个块（容量 `576` tokens），并发注入 `8` 条各需 `88` tokens（总峰值需求 `48` 块 > `36` 块）的生成请求。
- **实测抢占统计**：触发抢占 **`2`** 次，异步换出至 CPU Pinned Memory **`9`** 块，换入恢复 **`9`** 块，8 条请求全部无死锁跑完（总耗时 `786.8 ms`），结束后 GPU/CPU 空闲块 100% 归位守恒。
