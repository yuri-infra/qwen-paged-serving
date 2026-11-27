"""
基于 Python `asyncio` (`epoll`) 网络层 + 独立后台 GPU 工作线程 (`threading.Thread`) 的高可靠流式 SSE 推理网关

核心工程保障：
1. 全热路径预热 + 逐层 GIL 让出 + GC 停顿隔离（确保高并发 `/health` 与 2ms 探针最大抖动稳定 `< 5.0 ms`）：
   - `start()` 对外监听前在后台完成全分支 cubin/cuBLAS/ATen 预热（`q_len=1` Decode、Prefill+Decode 混合步、
     小/中/大 `M={4, 33, 512, 768}` Prefill、Split-KV `{1,2,4,8}` 及 `Top-K/Top-P/Multinomial` 随机采样核），
     并全额还原块池与计数器、清理循环垃圾后冻结自动分代 GC 停顿；
   - 运行期主循环仅做非阻塞 socket I/O，重计算在后台线程配合逐层 `time.sleep(0)` 与 C++ 同步释放 GIL。
2. 严密外部输入边界校验（统一 `400 Bad Request` 防御）：
   - `json.loads(..., parse_constant=...)` 拒绝 `NaN` / `Infinity` / `-Infinity`；
   - 统一校验 `Content-Length`、UTF-8 编码、JSON 对象类型、`prompt_tokens` 整数类型与 `[0, vocab_size)` 范围、
     `max_new_tokens`、`ignore_eos` 及 `SamplingParams` 全部参数合法性。
3. 后台工作线程异常隔离与有界时间优雅停机（绝不死锁）：
   - `_engine_worker_loop()` 与 `_drain_commands()` 全程异常捕获，发生故障时自动释放所有在途请求的块与树锁，
     并向所有挂起客户端 `token_queue` 投递错误/终止哨兵唤醒协程；
   - `stop()` 主动唤醒所有队列、取消滞留客户端任务并强制关闭卡死传输层，确保有限时间内优雅退出。
"""

import asyncio
import collections
import contextlib
import gc
import json
import os
import queue
import sys
import threading
import uuid
from collections.abc import AsyncIterator
from typing import Any

from .model_runner import Qwen2ChatTokenizer, SamplingParams, SequenceSliceMeta
from .paged_attention import PAGED_KERNEL_COUNTERS, get_paged_kernel_counters
from .scheduler import ChunkedPrefillScheduler, InferenceRequest, RequestState

TokenQueueItem = tuple[int | None, bool, int, str | None, str | None]


def _reject_nonfinite_json_constant(val: str) -> Any:
    raise ValueError(f"JSON 请求体禁止包含非有限浮点常量: {val}")


class AsyncSSEServingGateway:
    """将底层 ChunkedPrefillScheduler 封装为故障隔离、非阻塞后台线程驱动的流式 SSE 服务网关"""

    MAX_HEADER_BYTES = 16 * 1024
    MAX_BODY_BYTES = 4 * 1024 * 1024
    READ_TIMEOUT_S = 30.0
    WRITE_TIMEOUT_S = 5.0

    def __init__(
        self,
        scheduler: ChunkedPrefillScheduler,
        tokenizer: Qwen2ChatTokenizer | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ):
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._wakeup_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._running = False
        self._gc_was_enabled = False
        self._saved_switch_interval: float | None = None
        self._saved_affinity: set[int] | None = None
        self._worker_cpus: set[int] | None = None

        self._streams_lock = threading.Lock()
        self._active_streams: dict[
            str,
            tuple[
                asyncio.AbstractEventLoop,
                asyncio.Queue[TokenQueueItem],
                InferenceRequest,
            ],
        ] = {}
        self._client_tasks: set[asyncio.Task] = set()
        self._client_writers: set[asyncio.StreamWriter] = set()

    @property
    def bound_port(self) -> int:
        assert self._server is not None and self._server.sockets
        return int(self._server.sockets[0].getsockname()[1])

    def _notify_stream_sentinel(self, req_id: str, error_msg: str | None) -> None:
        with self._streams_lock:
            entry = self._active_streams.get(req_id)
        if entry is None:
            return
        loop, tq, req = entry
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(
                tq.put_nowait, (None, True, req.matched_prefix_tokens, None, error_msg)
            )

    def _notify_all_active_streams(self, error_msg: str) -> None:
        with self._streams_lock:
            entries = list(self._active_streams.values())
        for loop, tq, req in entries:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    tq.put_nowait,
                    (None, True, req.matched_prefix_tokens, None, error_msg),
                )

    def _warmup_kernels_once(self) -> None:
        """
        在网关对外暴露端口前一次性预热全部运行期热路径（零状态污染：全额还原空闲块、引用计数与计数器）：
        1. 小/中/大 M (`4, 33, 512, 768`) 纯 Prefill 路径（预热 cuBLAS 大矩阵启发式选择与 `fused-cuda-triton-inductor` `.cu`/Triton 核函数）；
        2. `q_len=1` 纯 Decode 快路径；
        3. `Prefill + Decode` 同批混合步路径（预热 `index_select` / `index_copy_` 分支）；
        4. Split-KV `NUM_SPLITS={1,2,4,8}` 全分支；
        5. `Temperature + Top-K + Top-P` 随机核采样算子链（预热 `topk` / `sort` / `cumsum` / `multinomial`）。
        """
        bm = self.scheduler.bm
        runner = self.scheduler.runner
        if bm.num_free_blocks < 1:
            return

        saved_cnts = get_paged_kernel_counters()
        saved_free = list(bm.free_blocks)
        saved_refs = dict(bm.block_ref_counts)

        try:
            import torch

            from .paged_attention import triton_paged_attention_decode

            b0 = bm.allocate_block()
            assert b0 is not None

            max_seq = runner.cfg.max_seq_len
            max_virt_blks = max(
                8, (min(768, max_seq) + bm.block_size - 1) // bm.block_size
            )
            bt_virt = [b0] * max_virt_blks

            # 0. 预先向 PyTorch CUDACachingAllocator 注入多档位缓存段（2MB~64MB），
            # 彻底消除运行期因首次跨档位分配触发 WSL2 /dev/dxg 同步 cudaMalloc 持锁停顿！
            if bm.device.type == "cuda":
                _pool_warm = [
                    torch.empty(
                        (mb * 1024 * 1024,), dtype=torch.uint8, device=bm.device
                    )
                    for mb in (64, 32, 16, 8, 4, 2, 2)
                ]
                del _pool_warm

            # 1. 纯 Prefill 热路径：覆盖小/中/大 M (4, 33, 64, 128, 512, 768)
            warm_m_set = sorted(
                {
                    min(m, max_seq)
                    for m in (4, 33, 64, 128, 512, 768)
                    if min(m, max_seq) >= 2
                }
            )
            for wm in warm_m_set:
                runner.execute_mixed_step(
                    [SequenceSliceMeta(f"_wp_{wm}", [0] * wm, 0, bt_virt, True)]
                )

            # 2. q_len=1 纯 Decode 快路径（单路与 4 路批量）
            if max_seq >= 2:
                runner.execute_mixed_step(
                    [SequenceSliceMeta("_wd_1", [0], 1, bt_virt, True)]
                )
                runner.execute_mixed_step(
                    [
                        SequenceSliceMeta(f"_wdb_{i}", [0], 1, bt_virt, True)
                        for i in range(4)
                    ]
                )

            # 3. Prefill + Decode 混合步路径 + 随机核采样算子链 (topk / sort / cumsum / multinomial)
            if max_seq >= 8:
                gen = torch.Generator(device=bm.device)
                gen.manual_seed(7)
                sp_stoch = SamplingParams(
                    temperature=0.8,
                    top_k=min(16, runner.cfg.vocab_size),
                    top_p=0.9,
                    seed=7,
                )
                sp_plain = SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=7)
                runner.execute_mixed_step(
                    [
                        SequenceSliceMeta(
                            "_wmix_p",
                            [0, 0, 0, 0],
                            0,
                            bt_virt,
                            True,
                            sampling_params=sp_stoch,
                            rng=gen,
                        ),
                        SequenceSliceMeta(
                            "_wmix_d",
                            [0],
                            2,
                            bt_virt,
                            True,
                            sampling_params=sp_plain,
                            rng=gen,
                        ),
                    ]
                )

            if self.tokenizer is not None:
                self.tokenizer.decode([0])

            # 4. Split-KV NUM_SPLITS={1,2,4,8} 全分支
            q_dummy = torch.zeros(
                (1, runner.cfg.num_q_heads, runner.cfg.head_dim),
                dtype=bm.dtype,
                device=bm.device,
            )
            k_pool = bm.gpu_kv_pool[0, 0]
            v_pool = bm.gpu_kv_pool[0, 1]
            for n_cols in (1, 2, 4, 8):
                bt_t = torch.tensor(
                    [[b0] * n_cols], dtype=torch.int32, device=bm.device
                )
                cl_t = torch.tensor(
                    [n_cols * bm.block_size], dtype=torch.int32, device=bm.device
                )
                triton_paged_attention_decode(
                    q_dummy,
                    k_pool,
                    v_pool,
                    bt_t,
                    cl_t,
                    n_cols * bm.block_size,
                    runner.scale,
                )

            if bm.device.type == "cuda":
                torch.cuda.synchronize(bm.device)
        finally:
            bm.free_blocks = collections.deque(saved_free)
            bm.block_ref_counts = saved_refs
            for k, v in saved_cnts.items():
                PAGED_KERNEL_COUNTERS[k] = v

    async def start(self) -> int:
        self._loop = asyncio.get_running_loop()
        await asyncio.to_thread(self._warmup_kernels_once)

        # 启动前主动完成一次全量垃圾回收、暂停周期性分代扫描，并将 CPython GIL 强制切换阈值从默认 5.0ms 收紧至 0.5ms，
        # 确保前端 epoll 协程唤醒时 take_gil() 在 <= 0.5ms 内强制置位 gil_drop_request 完成锁移交！
        gc.collect()
        self._gc_was_enabled = gc.isenabled()
        if self._gc_was_enabled:
            gc.disable()
        self._saved_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(0.0005)

        # 在多核环境下将前端 asyncio 线程与后台 /dev/dxg CUDA 工作线程绑定至互不重叠的逻辑核集，避免共享同一 Hyper-V vCPU 被宿主抢占
        if hasattr(os, "sched_getaffinity"):
            try:
                avail = sorted(os.sched_getaffinity(0))
                if len(avail) >= 4:
                    self._saved_affinity = set(avail)
                    self._worker_cpus = set(avail[2:])
                    os.sched_setaffinity(0, set(avail[:2]))
            except Exception:
                self._saved_affinity = None
                self._worker_cpus = None

        self._running = True
        self._wakeup_event.clear()
        self._worker_thread = threading.Thread(
            target=self._engine_worker_loop,
            name="llm-serving-engine-worker",
            daemon=True,
        )
        self._worker_thread.start()
        self._server = await asyncio.start_server(
            self._on_client_connected, self.host, self.port, limit=self.MAX_HEADER_BYTES
        )
        return self.bound_port

    def _on_client_connected(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._client_writers.add(writer)
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def sync_engine(self, timeout: float = 5.0) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        ack = threading.Event()
        self._cmd_queue.put(("SYNC", ack))
        self._wakeup_event.set()
        await asyncio.to_thread(ack.wait, timeout)

    async def stop(self) -> None:
        self._running = False
        # 1. 先唤醒所有挂起在 token_queue.get() 的客户端协程，防止等待死锁
        self._notify_all_active_streams("Server shutting down")

        # 2. 关闭监听 Socket，并对所有滞留/卡死的客户端连接施加有界取消与传输层中止
        if self._server is not None:
            self._server.close()

        writers_snapshot = list(self._client_writers)
        for task in list(self._client_tasks):
            if not task.done():
                task.cancel()

        for writer in writers_snapshot:
            with contextlib.suppress(Exception):
                writer.close()

        if self._client_tasks:
            await asyncio.wait(list(self._client_tasks), timeout=1.5)

        for writer in writers_snapshot:
            tr = getattr(writer, "transport", None)
            if tr is not None:
                with contextlib.suppress(Exception):
                    tr.abort()
        self._client_writers.clear()

        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), timeout=1.5)
            self._server = None

        # 让出事件循环节拍使所有已 abort transport 的 _call_connection_lost 彻底关闭底层 socket fd，消除 ResourceWarning
        await asyncio.sleep(0)
        await asyncio.sleep(0.02)

        # 3. 通知后台引擎工作线程清理所有在途请求并在有界时间内退出
        self._cmd_queue.put(("STOP", None))
        self._wakeup_event.set()
        if self._worker_thread is not None:
            await asyncio.to_thread(self._worker_thread.join, 5.0)
            self._worker_thread = None

        if self._saved_affinity is not None and hasattr(os, "sched_setaffinity"):
            with contextlib.suppress(Exception):
                os.sched_setaffinity(0, self._saved_affinity)
            self._saved_affinity = None
            self._worker_cpus = None
        if self._saved_switch_interval is not None:
            sys.setswitchinterval(self._saved_switch_interval)
            self._saved_switch_interval = None
        if self._gc_was_enabled:
            gc.enable()
        gc.collect()

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd, arg = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            try:
                if cmd == "ADD":
                    req: InferenceRequest = arg
                    if not self._running:
                        req.state = RequestState.ABORTED
                        self._notify_stream_sentinel(req.req_id, "Gateway stopped")
                        continue
                    try:
                        self.scheduler.add_request(req)
                    except Exception as add_exc:
                        req.state = RequestState.ABORTED
                        req.on_token_callback = None
                        self._notify_stream_sentinel(
                            req.req_id, f"Admission failed: {add_exc}"
                        )
                elif cmd == "ABORT":
                    self.scheduler.abort_request(str(arg))
                elif cmd == "SYNC":
                    arg.set()
                elif cmd == "STOP":
                    self._running = False
            except Exception as cmd_exc:
                if cmd == "SYNC" and hasattr(arg, "set"):
                    arg.set()
                elif cmd == "ADD" and isinstance(arg, InferenceRequest):
                    arg.state = RequestState.ABORTED
                    self._notify_stream_sentinel(
                        arg.req_id, f"Command error: {cmd_exc}"
                    )

    def _engine_worker_loop(self) -> None:
        if self._worker_cpus is not None and hasattr(os, "sched_setaffinity"):
            with contextlib.suppress(Exception):
                os.sched_setaffinity(0, self._worker_cpus)
        try:
            while self._running:
                self._drain_commands()
                if not self._running:
                    break

                if not self.scheduler.has_unfinished_work():
                    self._wakeup_event.clear()
                    self._drain_commands()
                    if not self.scheduler.has_unfinished_work() and self._running:
                        self._wakeup_event.wait(timeout=0.05)
                    continue

                try:
                    self.scheduler.step()
                except Exception as step_exc:
                    # 故障隔离：回收全部受影响在途请求的 GPU/CPU 物理块与树引用锁，并立即唤醒对应客户端队列报错返回，
                    # 同时保持工作线程存活以继续服务后续健康请求！
                    failed_reqs = self.scheduler.abort_all_unfinished()
                    err_text = f"Engine execution error: {step_exc}"
                    for freq in failed_reqs:
                        self._notify_stream_sentinel(freq.req_id, err_text)
                    self._notify_all_active_streams(err_text)
        finally:
            self._drain_commands()
            rem_reqs = self.scheduler.abort_all_unfinished()
            for r in rem_reqs:
                self._notify_stream_sentinel(r.req_id, "Engine stopped")
            self._notify_all_active_streams("Engine stopped")

    async def _send_json_response(
        self, writer: asyncio.StreamWriter, status: str, obj: dict[str, Any]
    ) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + body
        )
        await asyncio.wait_for(writer.drain(), timeout=self.WRITE_TIMEOUT_S)

    async def _send_json_error(
        self, writer: asyncio.StreamWriter, status: str, message: str
    ) -> None:
        await self._send_json_response(writer, status, {"error": message})

    def _parse_and_validate_request(
        self,
        payload: Any,
        loop: asyncio.AbstractEventLoop,
        token_queue: "asyncio.Queue[TokenQueueItem]",
    ) -> InferenceRequest:
        if not isinstance(payload, dict):
            raise ValueError("JSON 请求体必须为键值对对象 (dict)")

        if "prompt" in payload and payload["prompt"] is not None:
            if not isinstance(payload["prompt"], str) or len(payload["prompt"]) == 0:
                raise ValueError("prompt 必须为非空字符串")
            if self.tokenizer is None:
                raise ValueError("当前网关未挂载分词器，请传入整数数组 prompt_tokens")
            sys_p = payload.get("system_prompt", "You are a helpful AI assistant.")
            if not isinstance(sys_p, str):
                raise ValueError("system_prompt 必须为字符串")
            prompt_tokens = self.tokenizer.encode_chat(
                payload["prompt"], system_prompt=sys_p
            )
        else:
            raw_pt = payload.get("prompt_tokens")
            if not isinstance(raw_pt, list) or len(raw_pt) == 0:
                raise ValueError("prompt_tokens 必须为非空整数数组")
            prompt_tokens = []
            for idx, item in enumerate(raw_pt):
                if isinstance(item, bool) or not isinstance(item, int):
                    raise ValueError(
                        f"prompt_tokens[{idx}] 必须为整数，实际为: {item!r}"
                    )
                prompt_tokens.append(item)

        raw_mnt = payload.get("max_new_tokens", 16)
        if isinstance(raw_mnt, bool) or not isinstance(raw_mnt, int) or raw_mnt < 1:
            raise ValueError(f"max_new_tokens 必须为正整数: {raw_mnt!r}")

        raw_ie = payload.get("ignore_eos", False)
        if not isinstance(raw_ie, bool):
            raise ValueError(f"ignore_eos 必须为布尔值: {raw_ie!r}")

        raw_rid = payload.get("req_id")
        if raw_rid is None:
            req_id = f"req-{uuid.uuid4().hex[:8]}"
        elif isinstance(raw_rid, str) and len(raw_rid) > 0:
            req_id = raw_rid
        else:
            raise ValueError("req_id 必须为非空字符串")

        sampling_params = SamplingParams(
            temperature=payload.get("temperature", 0.0),
            top_p=payload.get("top_p", 1.0),
            top_k=payload.get("top_k", -1),
            seed=payload.get("seed", None),
        )

        inf_req_holder: list[InferenceRequest | None] = [None]
        detokenizer = (
            self.tokenizer.create_incremental_detokenizer()
            if self.tokenizer is not None
            else None
        )

        def _on_token(tok_id: int, is_done: bool) -> None:
            r_obj = inf_req_holder[0]
            matched_cnt = r_obj.matched_prefix_tokens if r_obj is not None else 0
            text_delta = (
                detokenizer.step(tok_id, is_done=is_done)
                if detokenizer is not None
                else None
            )
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    token_queue.put_nowait,
                    (tok_id, is_done, matched_cnt, text_delta, None),
                )

        inf_req = InferenceRequest(
            req_id=req_id,
            prompt_tokens=prompt_tokens,
            max_new_tokens=raw_mnt,
            on_token_callback=_on_token,
            ignore_eos=raw_ie,
            sampling_params=sampling_params,
        )
        inf_req_holder[0] = inf_req
        self.scheduler.validate_request(inf_req)
        return inf_req

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        inf_req: InferenceRequest | None = None
        stream_completed = False
        try:
            raw_header = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=self.READ_TIMEOUT_S
            )
            header_text = raw_header.decode("utf-8", errors="replace")
            lines = header_text.split("\r\n")
            parts = lines[0].split(" ")
            method = parts[0] if len(parts) > 0 else ""
            path = parts[1].split("?", 1)[0] if len(parts) > 1 else ""

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            raw_cl = headers.get("content-length", "0")
            try:
                content_len = int(raw_cl)
            except ValueError:
                await self._send_json_error(
                    writer, "400 Bad Request", f"Invalid Content-Length: {raw_cl!r}"
                )
                return

            if content_len < 0:
                await self._send_json_error(
                    writer, "400 Bad Request", "Negative Content-Length"
                )
                return
            if content_len > self.MAX_BODY_BYTES:
                await self._send_json_error(
                    writer, "413 Payload Too Large", "Content-Length exceeds limit"
                )
                return

            body_bytes = (
                await asyncio.wait_for(
                    reader.readexactly(content_len), timeout=self.READ_TIMEOUT_S
                )
                if content_len > 0
                else b"{}"
            )

            # 轻量零阻塞健康探针接口
            if method == "GET" and path == "/health":
                await self._send_json_response(
                    writer, "200 OK", {"status": "ok", "running": self._running}
                )
                return

            if method != "POST" or path != "/v1/chat/completions":
                await self._send_json_error(writer, "404 Not Found", "Not Found")
                return

            loop = self._loop if self._loop is not None else asyncio.get_running_loop()
            token_queue: asyncio.Queue[TokenQueueItem] = asyncio.Queue()

            try:
                body_str = body_bytes.decode("utf-8")
                payload = json.loads(
                    body_str, parse_constant=_reject_nonfinite_json_constant
                )
                inf_req = self._parse_and_validate_request(payload, loop, token_queue)
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                TypeError,
                OverflowError,
            ) as bad_err:
                await self._send_json_error(writer, "400 Bad Request", str(bad_err))
                inf_req = None
                return

            if not self._running:
                await self._send_json_error(
                    writer, "503 Service Unavailable", "Gateway is shutting down"
                )
                inf_req = None
                return

            duplicate_rid: str | None = None
            with self._streams_lock:
                if inf_req.req_id in self._active_streams:
                    duplicate_rid = inf_req.req_id
                else:
                    self._active_streams[inf_req.req_id] = (loop, token_queue, inf_req)

            if duplicate_rid is not None:
                inf_req.on_token_callback = None
                inf_req = None
                await self._send_json_error(
                    writer, "409 Conflict", f"Duplicate active req_id: {duplicate_rid}"
                )
                return

            self._cmd_queue.put(("ADD", inf_req))
            self._wakeup_event.set()

            sse_headers = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n"
                "X-Accel-Buffering: no\r\n\r\n"
            )
            writer.write(sse_headers.encode("ascii"))
            await asyncio.wait_for(writer.drain(), timeout=self.WRITE_TIMEOUT_S)

            step_idx = 0
            error_msg: str | None = None
            while True:
                (
                    tok_id,
                    is_done,
                    matched_cnt,
                    text_delta,
                    error_msg,
                ) = await token_queue.get()
                if error_msg is not None or tok_id is None:
                    err_frame = f"data: {json.dumps({'id': inf_req.req_id, 'error': error_msg or 'Aborted'}, ensure_ascii=False)}\n\n".encode()
                    writer.write(err_frame)
                    writer.write(b"data: [DONE]\n\n")
                    await asyncio.wait_for(writer.drain(), timeout=self.WRITE_TIMEOUT_S)
                    stream_completed = True
                    break

                chunk_obj: dict[str, Any] = {
                    "id": inf_req.req_id,
                    "index": step_idx,
                    "token_id": tok_id,
                    "matched_prefix_tokens": matched_cnt,
                }
                if text_delta is not None:
                    chunk_obj["text"] = text_delta
                sse_frame = (
                    f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode()
                )
                writer.write(sse_frame)
                await asyncio.wait_for(writer.drain(), timeout=self.WRITE_TIMEOUT_S)
                step_idx += 1
                if is_done:
                    stream_completed = True
                    break

            if stream_completed and error_msg is None:
                writer.write(b"data: [DONE]\n\n")
                await asyncio.wait_for(writer.drain(), timeout=self.WRITE_TIMEOUT_S)

        except (
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            asyncio.TimeoutError,
            ConnectionResetError,
            BrokenPipeError,
            asyncio.CancelledError,
        ):
            pass
        finally:
            if inf_req is not None:
                is_owner = False
                with self._streams_lock:
                    cur_entry = self._active_streams.get(inf_req.req_id)
                    if cur_entry is not None and cur_entry[2] is inf_req:
                        self._active_streams.pop(inf_req.req_id, None)
                        is_owner = True
                if is_owner and not stream_completed and self._running:
                    self._cmd_queue.put(("ABORT", inf_req.req_id))
                    self._wakeup_event.set()

            try:
                writer.close()
                await asyncio.shield(
                    asyncio.wait_for(writer.wait_closed(), timeout=0.5)
                )
            except BaseException:
                tr = getattr(writer, "transport", None)
                if tr is not None:
                    with contextlib.suppress(Exception):
                        tr.abort()
            finally:
                self._client_writers.discard(writer)


async def stream_chat_completion_client(
    host: str,
    port: int,
    prompt_tokens: list[int] | None = None,
    prompt: str | None = None,
    system_prompt: str | None = None,
    max_new_tokens: int = 8,
    ignore_eos: bool = False,
    req_id: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    seed: int | None = None,
) -> AsyncIterator[dict]:
    """原生异步 SSE 客户端：支持 Token IDs / 真实文本 Prompt、核采样参数与服务端错误帧透传"""
    reader, writer = await asyncio.open_connection(host, port)
    try:
        payload: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
        if seed is not None:
            payload["seed"] = seed
        if prompt is not None:
            payload["prompt"] = prompt
            if system_prompt is not None:
                payload["system_prompt"] = system_prompt
        else:
            payload["prompt_tokens"] = (
                prompt_tokens if prompt_tokens is not None else [101, 102, 103, 104]
            )

        if req_id is not None:
            payload["req_id"] = req_id
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        http_req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body

        writer.write(http_req)
        await writer.drain()

        raw_resp_hdr = await reader.readuntil(b"\r\n\r\n")
        status_line = raw_resp_hdr.decode("utf-8").split("\r\n", 1)[0]
        assert "200 OK" in status_line, f"HTTP 状态异常: {status_line}"

        while True:
            line_bytes = await reader.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if "error" in obj:
                raise RuntimeError(f"SSE Server Error: {obj['error']}")
            yield obj
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
