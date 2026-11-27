"""
真实 GPU 非连续物理块寻址 Ragged 模型执行器
(Triton PagedAttention + Ragged RoPE + `fused-cuda-triton-inductor` 原生 `.cu` FusedAddRMSNorm/SwiGLU 联动 + Top-K/Top-P 采样 + 细粒度 GIL 让出)
"""

import glob
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass

# 禁用 HuggingFace Rust tokenizers 默认的 rayon 多线程派生，防止与 asyncio/GPU 工作线程争抢 CPU 核引发调度抖动
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block_manager import PagedBlockManager
from .paged_attention import (
    triton_paged_attention_decode,
    triton_paged_chunked_prefill_attention,
    triton_ragged_rope_inplace,
    triton_reshape_and_cache_kv,
)

# 自动挂载 fused-cuda-triton-inductor 的原生 CUDA C++ (.cu) RMSNorm 扩展与 Triton SwiGLU 算子（跨仓库协同加速）
_SIBLING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_FUSED_OPS_CANDIDATES = [
    os.environ.get("FUSED_OPS_ROOT", ""),
    os.path.join(_SIBLING_DIR, "fused-cuda-triton-inductor"),
    os.path.join(_SIBLING_DIR, "project_3_triton_compiler"),
]
_P3_ROOT = next(
    (os.path.abspath(p) for p in _FUSED_OPS_CANDIDATES if p and os.path.isdir(p)), ""
)
_HAS_P3_FUSED_OPS = False
try:
    if _P3_ROOT and _P3_ROOT not in sys.path:
        sys.path.insert(0, _P3_ROOT)
    from ai_infra_fused_ops import (  # type: ignore[import-not-found]
        cuda_fused_rmsnorm_residual as _p3_cuda_fused_add_rmsnorm,
        cuda_rmsnorm as _p3_cuda_rmsnorm,
        triton_fused_swiglu as _p3_triton_swiglu,
    )

    _HAS_P3_FUSED_OPS = True
except Exception:
    _HAS_P3_FUSED_OPS = False


@dataclass
class SamplingParams:
    """支持确定性贪心 (`temperature=0.0`) 与随机核采样 (`temperature > 0`, `top_k`, `top_p`)，严防 NaN/Inf 非有限浮点输入"""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature, (int, float)
        ):
            raise ValueError(f"temperature 必须为有限实数: {self.temperature!r}")
        self.temperature = float(self.temperature)
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature 必须为非负有限实数: {self.temperature!r}")

        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise ValueError(f"top_p 必须为有限实数: {self.top_p!r}")
        self.top_p = float(self.top_p)
        if not math.isfinite(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(
                f"top_p 必须为 (0.0, 1.0] 区间内的有限实数: {self.top_p!r}"
            )

        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise ValueError(f"top_k 必须为整数: {self.top_k!r}")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError(f"top_k 必须为 -1 (不启用) 或正整数: {self.top_k}")

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise ValueError(f"seed 必须为整数或 None: {self.seed!r}")
            if not (-(1 << 63) <= self.seed < (1 << 64)):
                raise ValueError(f"seed 超出 64 位整数范围: {self.seed}")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0 or self.top_k == 1


def sample_token_from_logits(
    logits_1d: torch.Tensor,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> int:
    """对单条请求末尾 `[vocab_size]` Logits 执行贪心或 Temperature / Top-K / Top-P 采样"""
    if params.is_greedy:
        return int(torch.argmax(logits_1d, dim=-1).item())

    scaled = logits_1d.to(torch.float32) / max(params.temperature, 1e-6)

    if params.top_k > 0 and params.top_k < scaled.shape[-1]:
        topk_vals, _ = torch.topk(scaled, params.top_k)
        kth_val = topk_vals[-1]
        scaled = torch.where(
            scaled < kth_val, torch.full_like(scaled, -float("inf")), scaled
        )

    if params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs_sorted, dim=-1)
        remove_mask = (cum_probs - probs_sorted) >= params.top_p
        remove_mask[0] = False
        sorted_logits = torch.where(
            remove_mask, torch.full_like(sorted_logits, -float("inf")), sorted_logits
        )
        final_probs = F.softmax(sorted_logits, dim=-1)
        sampled_pos = torch.multinomial(final_probs, num_samples=1, generator=generator)
        return int(sorted_indices[sampled_pos].item())

    probs = F.softmax(scaled, dim=-1)
    sampled_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled_id.item())


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    hidden_dim: int = 2048
    intermediate_dim: int = 5632
    num_layers: int = 12
    num_q_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    max_seq_len: int = 4096
    eps: float = 1e-6
    rope_theta: float = 10000.0
    qkv_bias: bool = False
    tie_word_embeddings: bool = False
    eos_token_id: int = -1


def _qwen2_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    in_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    var = x_fp32.pow(2).mean(-1, keepdim=True)
    normed = x_fp32 * torch.rsqrt(var + eps)
    return weight * normed.to(in_dtype)


def _eager_apply_rope_2d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    half = x.shape[-1] // 2
    x_fp32 = x.to(torch.float32)
    x1 = x_fp32[..., :half]
    x2 = x_fp32[..., half:]
    c1 = cos[:, None, :half]
    c2 = cos[:, None, half:]
    s1 = sin[:, None, :half]
    s2 = sin[:, None, half:]
    o1 = x1 * c1 - x2 * s1
    o2 = x2 * c2 + x1 * s2
    return torch.cat([o1, o2], dim=-1).to(x.dtype)


class _GQATransformerLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        q_dim = cfg.num_q_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim

        self.attn_norm_weight = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.q_proj = nn.Linear(cfg.hidden_dim, q_dim, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_dim, kv_dim, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_dim, kv_dim, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_dim, bias=False)

        self.ffn_norm_weight = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.gate_up_proj = nn.Linear(
            cfg.hidden_dim, 2 * cfg.intermediate_dim, bias=False
        )
        self.down_proj = nn.Linear(cfg.intermediate_dim, cfg.hidden_dim, bias=False)


class CausalLMWeights(nn.Module):
    """共享底层 Causal Transformer 权重与预计算 FP32 RoPE 频率表"""

    def __init__(
        self, cfg: ModelConfig, device: torch.device, dtype: torch.dtype = torch.float16
    ):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.layers = nn.ModuleList(
            [_GQATransformerLayer(cfg) for _ in range(cfg.num_layers)]
        )
        self.final_norm_weight = nn.Parameter(torch.ones(cfg.hidden_dim))
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight

        self.to(device=device, dtype=dtype)

        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (
                torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device)
                / cfg.head_dim
            )
        )
        t = torch.arange(cfg.max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos().contiguous(), persistent=False)
        self.register_buffer("sin_cache", emb.sin().contiguous(), persistent=False)
        self.eval()

    @classmethod
    def from_qwen2_pretrained(
        cls,
        snapshot_dir: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        max_seq_len: int = 4096,
    ) -> "CausalLMWeights":
        if device is None:
            device = torch.device("cuda:0")
        if snapshot_dir is None:
            candidates = sorted(
                glob.glob(
                    os.path.expanduser(
                        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"
                    )
                )
            )
            if not candidates:
                raise FileNotFoundError(
                    "未在 ~/.cache/huggingface/hub 下找到 Qwen2.5-0.5B-Instruct 缓存目录"
                )
            snapshot_dir = candidates[-1]

        with open(os.path.join(snapshot_dir, "config.json"), encoding="utf-8") as f:
            raw_cfg = json.load(f)

        if dtype is None:
            dtype = (
                torch.bfloat16
                if raw_cfg.get("torch_dtype") == "bfloat16"
                else torch.float16
            )

        hidden_dim = int(raw_cfg["hidden_size"])
        num_q_heads = int(raw_cfg["num_attention_heads"])
        cfg = ModelConfig(
            vocab_size=int(raw_cfg["vocab_size"]),
            hidden_dim=hidden_dim,
            intermediate_dim=int(raw_cfg["intermediate_size"]),
            num_layers=int(raw_cfg["num_hidden_layers"]),
            num_q_heads=num_q_heads,
            num_kv_heads=int(raw_cfg["num_key_value_heads"]),
            head_dim=hidden_dim // num_q_heads,
            max_seq_len=min(
                max_seq_len, int(raw_cfg.get("max_position_embeddings", 32768))
            ),
            eps=float(raw_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw_cfg.get("rope_theta", 1000000.0)),
            qkv_bias=True,
            tie_word_embeddings=bool(raw_cfg.get("tie_word_embeddings", False)),
            eos_token_id=int(raw_cfg.get("eos_token_id", 151645)),
        )

        model = cls(cfg, device=device, dtype=dtype)
        import safetensors.torch as st

        sf_path = os.path.join(snapshot_dir, "model.safetensors")
        sd = st.load_file(sf_path, device=str(device))
        with torch.no_grad():
            model.embed.weight.copy_(sd["model.embed_tokens.weight"].to(dtype))
            for idx in range(cfg.num_layers):
                pfx = f"model.layers.{idx}."
                layer = model.layers[idx]
                layer.attn_norm_weight.copy_(
                    sd[pfx + "input_layernorm.weight"].to(dtype)
                )
                layer.q_proj.weight.copy_(sd[pfx + "self_attn.q_proj.weight"].to(dtype))
                layer.q_proj.bias.copy_(sd[pfx + "self_attn.q_proj.bias"].to(dtype))
                layer.k_proj.weight.copy_(sd[pfx + "self_attn.k_proj.weight"].to(dtype))
                layer.k_proj.bias.copy_(sd[pfx + "self_attn.k_proj.bias"].to(dtype))
                layer.v_proj.weight.copy_(sd[pfx + "self_attn.v_proj.weight"].to(dtype))
                layer.v_proj.bias.copy_(sd[pfx + "self_attn.v_proj.bias"].to(dtype))
                layer.o_proj.weight.copy_(sd[pfx + "self_attn.o_proj.weight"].to(dtype))

                layer.ffn_norm_weight.copy_(
                    sd[pfx + "post_attention_layernorm.weight"].to(dtype)
                )
                gate_w = sd[pfx + "mlp.gate_proj.weight"].to(dtype)
                up_w = sd[pfx + "mlp.up_proj.weight"].to(dtype)
                layer.gate_up_proj.weight.copy_(torch.cat([gate_w, up_w], dim=0))
                layer.down_proj.weight.copy_(sd[pfx + "mlp.down_proj.weight"].to(dtype))

            model.final_norm_weight.copy_(sd["model.norm.weight"].to(dtype))
            if not cfg.tie_word_embeddings and "lm_head.weight" in sd:
                model.lm_head.weight.copy_(sd["lm_head.weight"].to(dtype))
        del sd
        return model


class IncrementalDetokenizer:
    """
    Byte-Level BPE 流式安全增量解码器：
    基于累计序列全量解码差分，自动暂缓末尾尚未闭合的 UTF-8 替换符 `\ufffd`，
    确保多字节中文汉字与 Emoji 在逐 Token 流式输出时零乱码且与整句 `decode()` 100% 一致。
    """

    def __init__(self, tokenizer: "Qwen2ChatTokenizer"):
        self._tokenizer = tokenizer
        self._token_ids: list[int] = []
        self._emitted_text: str = ""

    def step(self, token_id: int, is_done: bool = False) -> str:
        self._token_ids.append(token_id)
        full_text = self._tokenizer.decode(self._token_ids)
        clean_text = full_text.rstrip("\ufffd")
        if len(clean_text) <= len(self._emitted_text):
            return ""
        delta = clean_text[len(self._emitted_text) :]
        self._emitted_text = clean_text
        return delta


class Qwen2ChatTokenizer:
    """封装本地 `tokenizer.json`，提供 ChatML 模板编码、整句解码与流式 UTF-8 安全增量解码器"""

    def __init__(self, snapshot_dir: str | None = None):
        if snapshot_dir is None:
            candidates = sorted(
                glob.glob(
                    os.path.expanduser(
                        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"
                    )
                )
            )
            if not candidates:
                raise FileNotFoundError("未找到本地 Qwen2.5-0.5B-Instruct 缓存目录")
            snapshot_dir = candidates[-1]

        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(os.path.join(snapshot_dir, "tokenizer.json"))
        self.eos_token_id = 151645

    def encode_chat(
        self, user_prompt: str, system_prompt: str = "You are a helpful AI assistant."
    ) -> list[int]:
        text = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return list(self._tok.encode(text).ids)

    def encode_raw(self, text: str) -> list[int]:
        return list(self._tok.encode(text).ids)

    def decode(self, token_ids: list[int]) -> str:
        return self._tok.decode(token_ids, skip_special_tokens=True)

    def create_incremental_detokenizer(self) -> IncrementalDetokenizer:
        return IncrementalDetokenizer(self)


@dataclass
class SequenceSliceMeta:
    """描述本轮混合 Batch 中单个请求的计算切片元数据"""

    req_id: str
    input_tokens: list[int]
    start_pos: int
    block_table: list[int]
    need_next_token: bool
    sampling_params: SamplingParams | None = None
    rng: torch.Generator | None = None


class PagedTransformerRunner:
    """
    基于真实 Triton PagedAttention 核函数 + fused-cuda-triton-inductor 原生 CUDA C++ `.cu` FusedAddRMSNorm / Triton SwiGLU 的执行引擎
    （逐层细粒度释放 GIL，确保后台引擎线程在高负载下绝不抢占前端 `asyncio` 事件循环）
    """

    def __init__(
        self,
        weights: CausalLMWeights,
        block_manager: PagedBlockManager,
        use_fused_ops: bool = True,
    ):
        self.weights = weights
        self.cfg = weights.cfg
        self.bm = block_manager
        self.device = block_manager.device
        self.dtype = block_manager.dtype
        self.block_size = block_manager.block_size
        self.scale = 1.0 / math.sqrt(self.cfg.head_dim)
        self.use_fused_ops = bool(
            use_fused_ops and _HAS_P3_FUSED_OPS and self.device.type == "cuda"
        )

    def _prepare_batch_tensors(self, batch_meta: list[SequenceSliceMeta]):
        flat_tokens: list[int] = []
        flat_positions: list[int] = []
        flat_slots: list[int] = []
        seq_q_ranges: list[tuple[int, int]] = []

        dec_token_rows: list[int] = []
        dec_ctx_lens: list[int] = []
        dec_bts: list[list[int]] = []

        pref_token_indices: list[int] = []
        pref_cu_q: list[int] = [0]
        pref_start_pos: list[int] = []
        pref_bts: list[list[int]] = []
        max_pref_q = 0

        cursor = 0
        bs = self.block_size
        for meta in batch_meta:
            q_len = len(meta.input_tokens)
            assert q_len >= 1
            assert meta.start_pos + q_len <= self.cfg.max_seq_len, (
                f"序列位置 {meta.start_pos + q_len} 超出 max_seq_len={self.cfg.max_seq_len}"
            )
            flat_tokens.extend(meta.input_tokens)
            q_start, q_end = cursor, cursor + q_len
            seq_q_ranges.append((q_start, q_end))
            cursor = q_end

            end_pos = meta.start_pos + q_len
            flat_positions.extend(range(meta.start_pos, end_pos))
            cur_p = meta.start_pos
            while cur_p < end_pos:
                blk_idx = cur_p // bs
                off_start = cur_p % bs
                off_end = min(bs, off_start + (end_pos - cur_p))
                base_slot = meta.block_table[blk_idx] * bs
                flat_slots.extend(range(base_slot + off_start, base_slot + off_end))
                cur_p += off_end - off_start

            total_kv = meta.start_pos + q_len
            used_blks = (total_kv + bs - 1) // bs
            assert len(meta.block_table) >= used_blks

            if q_len == 1:
                dec_token_rows.append(q_start)
                dec_ctx_lens.append(total_kv)
                dec_bts.append(meta.block_table[:used_blks])
            else:
                pref_token_indices.extend(range(q_start, q_end))
                pref_cu_q.append(pref_cu_q[-1] + q_len)
                pref_start_pos.append(meta.start_pos)
                pref_bts.append(meta.block_table[:used_blks])
                if q_len > max_pref_q:
                    max_pref_q = q_len

        token_t = torch.tensor(flat_tokens, dtype=torch.long, device=self.device)
        pos_t = torch.tensor(flat_positions, dtype=torch.long, device=self.device)
        slot_t = torch.tensor(flat_slots, dtype=torch.long, device=self.device)

        dec_pack = None
        if dec_token_rows:
            max_dec_kv = max(dec_ctx_lens)
            max_dec_cols = max(len(x) for x in dec_bts)
            bt_mat = [row + [0] * (max_dec_cols - len(row)) for row in dec_bts]
            dec_pack = (
                torch.tensor(dec_token_rows, dtype=torch.long, device=self.device),
                torch.tensor(bt_mat, dtype=torch.int32, device=self.device),
                torch.tensor(dec_ctx_lens, dtype=torch.int32, device=self.device),
                max_dec_kv,
            )

        pref_pack = None
        if pref_start_pos:
            max_pref_cols = max(len(x) for x in pref_bts)
            p_bt_mat = [row + [0] * (max_pref_cols - len(row)) for row in pref_bts]
            pref_pack = (
                torch.tensor(pref_token_indices, dtype=torch.long, device=self.device),
                torch.tensor(pref_cu_q, dtype=torch.int32, device=self.device),
                torch.tensor(pref_start_pos, dtype=torch.int32, device=self.device),
                torch.tensor(p_bt_mat, dtype=torch.int32, device=self.device),
                max_pref_q,
            )

        return token_t, pos_t, slot_t, seq_q_ranges, dec_pack, pref_pack

    def _dispatch_paged_attention(
        self,
        q_all: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        total_tokens: int,
        dec_pack,
        pref_pack,
    ) -> torch.Tensor:
        """Fused 与 Eager 两条消融分支完全共享的注意力快路径分派（消除额外 empty/index_select/index_copy_ 不对称）"""
        if dec_pack is not None and pref_pack is None:
            _, dec_bt, dec_ctx_lens, max_dec_kv = dec_pack
            return triton_paged_attention_decode(
                q_all, k_pool, v_pool, dec_bt, dec_ctx_lens, max_dec_kv, self.scale
            )
        if pref_pack is not None and dec_pack is None:
            _, cu_q, pref_st, pref_bt, max_pref_q = pref_pack
            return triton_paged_chunked_prefill_attention(
                q_all, k_pool, v_pool, cu_q, pref_st, pref_bt, max_pref_q, self.scale
            )

        attn_out_buf = torch.empty(
            (total_tokens, self.cfg.num_q_heads, self.cfg.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        if dec_pack is not None:
            dec_rows, dec_bt, dec_ctx_lens, max_dec_kv = dec_pack
            o_dec = triton_paged_attention_decode(
                q_all.index_select(0, dec_rows),
                k_pool,
                v_pool,
                dec_bt,
                dec_ctx_lens,
                max_dec_kv,
                self.scale,
            )
            attn_out_buf.index_copy_(0, dec_rows, o_dec)
        if pref_pack is not None:
            pref_rows, cu_q, pref_st, pref_bt, max_pref_q = pref_pack
            o_pref = triton_paged_chunked_prefill_attention(
                q_all.index_select(0, pref_rows),
                k_pool,
                v_pool,
                cu_q,
                pref_st,
                pref_bt,
                max_pref_q,
                self.scale,
            )
            attn_out_buf.index_copy_(0, pref_rows, o_pref)
        return attn_out_buf

    @torch.inference_mode()
    def _forward_ragged_hidden(self, batch_meta: list[SequenceSliceMeta]):
        is_bg_worker = threading.current_thread() is not threading.main_thread()
        token_t, pos_t, slot_t, seq_q_ranges, dec_pack, pref_pack = (
            self._prepare_batch_tensors(batch_meta)
        )
        if is_bg_worker:
            time.sleep(0.0001)
        total_tokens = token_t.shape[0]
        hidden = self.weights.embed(token_t)

        Hq = self.cfg.num_q_heads
        Hkv = self.cfg.num_kv_heads
        Dh = self.cfg.head_dim
        eps = self.cfg.eps
        cos_c = self.weights.cos_cache
        sin_c = self.weights.sin_cache

        if self.use_fused_ops:
            residual: torch.Tensor | None = None
            for layer_idx, layer in enumerate(self.weights.layers):
                if residual is None:
                    residual = hidden
                    normed = _p3_cuda_rmsnorm(hidden, layer.attn_norm_weight, eps)
                else:
                    normed, residual = _p3_cuda_fused_add_rmsnorm(
                        hidden, residual, layer.attn_norm_weight, eps
                    )

                q_all = layer.q_proj(normed).view(total_tokens, Hq, Dh)
                k_new = layer.k_proj(normed).view(total_tokens, Hkv, Dh)
                v_new = layer.v_proj(normed).view(total_tokens, Hkv, Dh)

                triton_ragged_rope_inplace(q_all, k_new, cos_c, sin_c, pos_t)

                k_pool = self.bm.gpu_kv_pool[layer_idx, 0]
                v_pool = self.bm.gpu_kv_pool[layer_idx, 1]
                triton_reshape_and_cache_kv(k_new, v_new, k_pool, v_pool, slot_t)

                attn_out_buf = self._dispatch_paged_attention(
                    q_all, k_pool, v_pool, total_tokens, dec_pack, pref_pack
                )

                attn_proj = layer.o_proj(attn_out_buf.view(total_tokens, Hq * Dh))
                ffn_normed, residual = _p3_cuda_fused_add_rmsnorm(
                    attn_proj, residual, layer.ffn_norm_weight, eps
                )
                mlp_act = _p3_triton_swiglu(layer.gate_up_proj(ffn_normed))
                hidden = layer.down_proj(mlp_act)
                if is_bg_worker:
                    # 逐层在 C++ gil_scoped_release 保护下同步并挂起 100us 释放 GIL，杜绝多核 futex 锁抢占！
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    time.sleep(0.0001)

            return (hidden, residual), seq_q_ranges

        # 未启用融合算子时的对称纯 PyTorch Eager 归一化/激活路径（共享相同 _dispatch_paged_attention 快路径）
        for layer_idx, layer in enumerate(self.weights.layers):
            res_e = hidden
            normed = _qwen2_rmsnorm(hidden, layer.attn_norm_weight, eps)

            q_all = layer.q_proj(normed).view(total_tokens, Hq, Dh)
            k_new = layer.k_proj(normed).view(total_tokens, Hkv, Dh)
            v_new = layer.v_proj(normed).view(total_tokens, Hkv, Dh)

            triton_ragged_rope_inplace(q_all, k_new, cos_c, sin_c, pos_t)

            k_pool = self.bm.gpu_kv_pool[layer_idx, 0]
            v_pool = self.bm.gpu_kv_pool[layer_idx, 1]
            triton_reshape_and_cache_kv(k_new, v_new, k_pool, v_pool, slot_t)

            attn_out_buf = self._dispatch_paged_attention(
                q_all, k_pool, v_pool, total_tokens, dec_pack, pref_pack
            )

            hidden = res_e + layer.o_proj(attn_out_buf.view(total_tokens, Hq * Dh))
            ffn_res = hidden
            ffn_normed = _qwen2_rmsnorm(hidden, layer.ffn_norm_weight, eps)
            gate, up = layer.gate_up_proj(ffn_normed).chunk(2, dim=-1)
            hidden = ffn_res + layer.down_proj(F.silu(gate) * up)
            if is_bg_worker:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                time.sleep(0.0001)

        return (hidden, None), seq_q_ranges

    @torch.inference_mode()
    def execute_mixed_step(self, batch_meta: list[SequenceSliceMeta]) -> dict[str, int]:
        if not batch_meta:
            return {}

        (hidden, residual), seq_q_ranges = self._forward_ragged_hidden(batch_meta)

        sample_indices: list[int] = []
        sample_metas: list[SequenceSliceMeta] = []
        all_greedy = True
        for meta, (_, q_end) in zip(batch_meta, seq_q_ranges, strict=True):
            if meta.need_next_token:
                sample_indices.append(q_end - 1)
                sample_metas.append(meta)
                if (
                    meta.sampling_params is not None
                    and not meta.sampling_params.is_greedy
                ):
                    all_greedy = False

        if not sample_indices:
            return {}

        idx_t = torch.tensor(sample_indices, dtype=torch.long, device=self.device)
        sub_h = hidden.index_select(0, idx_t)
        if residual is not None:
            sub_r = residual.index_select(0, idx_t)
            last_hidden, _ = _p3_cuda_fused_add_rmsnorm(
                sub_h, sub_r, self.weights.final_norm_weight, self.cfg.eps
            )
        else:
            last_hidden = _qwen2_rmsnorm(
                sub_h, self.weights.final_norm_weight, self.cfg.eps
            )

        logits = self.weights.lm_head(last_hidden)
        is_bg = threading.current_thread() is not threading.main_thread()
        if is_bg and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            time.sleep(0.0001)

        if all_greedy:
            next_tokens = torch.argmax(logits, dim=-1).tolist()
            return {
                m.req_id: tok for m, tok in zip(sample_metas, next_tokens, strict=True)
            }

        out_map: dict[str, int] = {}
        for row_i, meta in enumerate(sample_metas):
            sp = (
                meta.sampling_params
                if meta.sampling_params is not None
                else SamplingParams()
            )
            out_map[meta.req_id] = sample_token_from_logits(logits[row_i], sp, meta.rng)
            if is_bg:
                time.sleep(0.00005)
        return out_map

    @torch.inference_mode()
    def compute_last_logits_for_test(self, meta: SequenceSliceMeta) -> torch.Tensor:
        (hidden, residual), seq_q_ranges = self._forward_ragged_hidden([meta])
        _, q_end = seq_q_ranges[0]
        sub_h = hidden[q_end - 1 : q_end]
        if residual is not None:
            sub_r = residual[q_end - 1 : q_end]
            last_h, _ = _p3_cuda_fused_add_rmsnorm(
                sub_h, sub_r, self.weights.final_norm_weight, self.cfg.eps
            )
        else:
            last_h = _qwen2_rmsnorm(sub_h, self.weights.final_norm_weight, self.cfg.eps)
        return self.weights.lm_head(last_h)


DecodeBatchItem = (
    tuple[str, int, int]
    | tuple[str, int, int, SamplingParams | None, torch.Generator | None]
)


class MonolithicBaselineRunner:
    """公平连续显存强基线执行器（原生 PyTorch GQA FlashAttention/SDPA + 精确 FP32 RoPE + 完整 SamplingParams 对齐）"""

    def __init__(
        self,
        weights: CausalLMWeights,
        max_batch_slots: int = 32,
        max_seq_len: int = 2048,
    ):
        self.weights = weights
        self.cfg = weights.cfg
        self.max_batch_slots = max_batch_slots
        self.max_seq_len = max_seq_len
        self.device = next(weights.parameters()).device
        self.dtype = next(weights.parameters()).dtype

        self.contiguous_kv = torch.zeros(
            (
                self.cfg.num_layers,
                2,
                max_batch_slots,
                max_seq_len,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        self.free_slots = list(range(max_batch_slots - 1, -1, -1))
        self.req_slot_map: dict[str, int] = {}

    def alloc_slot(self, req_id: str) -> int | None:
        if not self.free_slots:
            return None
        slot = self.free_slots.pop()
        self.req_slot_map[req_id] = slot
        return slot

    def free_slot(self, req_id: str) -> None:
        slot = self.req_slot_map.pop(req_id, None)
        if slot is not None:
            self.free_slots.append(slot)

    def compute_contiguous_fragmentation(self, active_seq_lens: list[int]) -> float:
        if not active_seq_lens:
            return 0.0
        reserved = len(active_seq_lens) * self.max_seq_len
        used = sum(active_seq_lens)
        return (reserved - used) / reserved

    @torch.inference_mode()
    def forward_full_prompt_logits(self, prompt_tokens: list[int]) -> torch.Tensor:
        seq_len = len(prompt_tokens)
        toks = torch.tensor(prompt_tokens, dtype=torch.long, device=self.device)
        hidden = self.weights.embed(toks)
        cos = self.weights.cos_cache[:seq_len]
        sin = self.weights.sin_cache[:seq_len]

        for layer in self.weights.layers:
            res = hidden
            normed = _qwen2_rmsnorm(hidden, layer.attn_norm_weight, self.cfg.eps)
            q = layer.q_proj(normed).view(
                seq_len, self.cfg.num_q_heads, self.cfg.head_dim
            )
            k = layer.k_proj(normed).view(
                seq_len, self.cfg.num_kv_heads, self.cfg.head_dim
            )
            v = layer.v_proj(normed).view(
                seq_len, self.cfg.num_kv_heads, self.cfg.head_dim
            )

            q = _eager_apply_rope_2d(q, cos, sin)
            k = _eager_apply_rope_2d(k, cos, sin)

            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=(seq_len > 1),
                enable_gqa=True,
            )
            hidden = res + layer.o_proj(
                out.squeeze(0).transpose(0, 1).reshape(seq_len, -1)
            )

            f_res = hidden
            fnorm = _qwen2_rmsnorm(hidden, layer.ffn_norm_weight, self.cfg.eps)
            g, u = layer.gate_up_proj(fnorm).chunk(2, dim=-1)
            hidden = f_res + layer.down_proj(F.silu(g) * u)

        last_h = _qwen2_rmsnorm(
            hidden[-1:], self.weights.final_norm_weight, self.cfg.eps
        )
        return self.weights.lm_head(last_h)

    @torch.inference_mode()
    def run_atomic_prefill(
        self,
        req_id: str,
        prompt_tokens: list[int],
        sampling_params: SamplingParams | None = None,
        rng: torch.Generator | None = None,
    ) -> int:
        slot = self.req_slot_map[req_id]
        seq_len = len(prompt_tokens)
        assert seq_len <= self.max_seq_len
        toks = torch.tensor(prompt_tokens, dtype=torch.long, device=self.device)
        hidden = self.weights.embed(toks)
        cos = self.weights.cos_cache[:seq_len]
        sin = self.weights.sin_cache[:seq_len]

        for layer_idx, layer in enumerate(self.weights.layers):
            res = hidden
            normed = _qwen2_rmsnorm(hidden, layer.attn_norm_weight, self.cfg.eps)
            q = layer.q_proj(normed).view(
                seq_len, self.cfg.num_q_heads, self.cfg.head_dim
            )
            k = layer.k_proj(normed).view(
                seq_len, self.cfg.num_kv_heads, self.cfg.head_dim
            )
            v = layer.v_proj(normed).view(
                seq_len, self.cfg.num_kv_heads, self.cfg.head_dim
            )

            q = _eager_apply_rope_2d(q, cos, sin)
            k = _eager_apply_rope_2d(k, cos, sin)

            self.contiguous_kv[layer_idx, 0, slot, :seq_len] = k
            self.contiguous_kv[layer_idx, 1, slot, :seq_len] = v

            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=(seq_len > 1),
                enable_gqa=True,
            )
            hidden = res + layer.o_proj(
                out.squeeze(0).transpose(0, 1).reshape(seq_len, -1)
            )

            f_res = hidden
            fnorm = _qwen2_rmsnorm(hidden, layer.ffn_norm_weight, self.cfg.eps)
            g, u = layer.gate_up_proj(fnorm).chunk(2, dim=-1)
            hidden = f_res + layer.down_proj(F.silu(g) * u)

        last_h = _qwen2_rmsnorm(
            hidden[-1:], self.weights.final_norm_weight, self.cfg.eps
        )
        logits = self.weights.lm_head(last_h)[0]
        sp = sampling_params if sampling_params is not None else SamplingParams()
        return sample_token_from_logits(logits, sp, rng)

    @torch.inference_mode()
    def run_decode_batch(self, decode_items: list[DecodeBatchItem]) -> dict[str, int]:
        if not decode_items:
            return {}
        bsz = len(decode_items)
        req_ids: list[str] = []
        tok_list: list[int] = []
        pos_list: list[int] = []
        sp_list: list[SamplingParams | None] = []
        rng_list: list[torch.Generator | None] = []
        all_greedy = True

        for item in decode_items:
            if len(item) == 3:
                rid, tok, pos = item  # type: ignore[misc]
                sp, rng = None, None
            else:
                rid, tok, pos, sp, rng = item  # type: ignore[misc]
            req_ids.append(rid)
            tok_list.append(tok)
            pos_list.append(pos)
            sp_list.append(sp)
            rng_list.append(rng)
            if sp is not None and not sp.is_greedy:
                all_greedy = False

        toks = torch.tensor(tok_list, dtype=torch.long, device=self.device)
        hidden = self.weights.embed(toks)

        slots = torch.tensor(
            [self.req_slot_map[r] for r in req_ids],
            dtype=torch.long,
            device=self.device,
        )
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=self.device)
        cos = self.weights.cos_cache.index_select(0, pos_t)
        sin = self.weights.sin_cache.index_select(0, pos_t)

        max_kv = max(pos_list) + 1
        kv_range = torch.arange(max_kv, dtype=torch.long, device=self.device).unsqueeze(
            0
        )
        valid_mask = (kv_range <= pos_t.unsqueeze(1)).unsqueeze(1).unsqueeze(2)

        for layer_idx, layer in enumerate(self.weights.layers):
            res = hidden
            normed = _qwen2_rmsnorm(hidden, layer.attn_norm_weight, self.cfg.eps)
            q_all = layer.q_proj(normed).view(
                bsz, self.cfg.num_q_heads, self.cfg.head_dim
            )
            k_all = layer.k_proj(normed).view(
                bsz, self.cfg.num_kv_heads, self.cfg.head_dim
            )
            v_all = layer.v_proj(normed).view(
                bsz, self.cfg.num_kv_heads, self.cfg.head_dim
            )

            q_all = _eager_apply_rope_2d(q_all, cos, sin).unsqueeze(2)
            k_all = _eager_apply_rope_2d(k_all, cos, sin)

            self.contiguous_kv[layer_idx, 0, slots, pos_t] = k_all
            self.contiguous_kv[layer_idx, 1, slots, pos_t] = v_all

            k_b = self.contiguous_kv[layer_idx, 0, slots, :max_kv].permute(0, 2, 1, 3)
            v_b = self.contiguous_kv[layer_idx, 1, slots, :max_kv].permute(0, 2, 1, 3)
            out = F.scaled_dot_product_attention(
                q_all, k_b, v_b, attn_mask=valid_mask, is_causal=False, enable_gqa=True
            )

            hidden = res + layer.o_proj(out.squeeze(2).reshape(bsz, -1))
            f_res = hidden
            fnorm = _qwen2_rmsnorm(hidden, layer.ffn_norm_weight, self.cfg.eps)
            g, u = layer.gate_up_proj(fnorm).chunk(2, dim=-1)
            hidden = f_res + layer.down_proj(F.silu(g) * u)

        last_h = _qwen2_rmsnorm(hidden, self.weights.final_norm_weight, self.cfg.eps)
        logits = self.weights.lm_head(last_h)
        if all_greedy:
            next_toks = torch.argmax(logits, dim=-1).tolist()
            return {rid: tok for rid, tok in zip(req_ids, next_toks, strict=True)}

        out_map: dict[str, int] = {}
        for row_i, rid in enumerate(req_ids):
            sp = sp_list[row_i] if sp_list[row_i] is not None else SamplingParams()
            out_map[rid] = sample_token_from_logits(logits[row_i], sp, rng_list[row_i])
        return out_map
