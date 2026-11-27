"""非连续物理块寻址 Triton PagedAttention 与 Ragged RoPE 算子库（零 `.flatten()` 拷贝）。

核心机制：
- 严格步长契约：只读输入若 `stride(-1) != 1` 自动 `.contiguous()`；原地写张量显式校验并抛 `ValueError`；
- 零截断自适应分块：Decode 核按序列真实 `ctx_len` 计算 Split-KV，Prefill 核沿 Query 维使用 Grid-Stride 循环。
"""

import torch
import triton
import triton.language as tl

PAGED_KERNEL_COUNTERS: dict[str, int] = {
    "ragged_rope": 0,
    "reshape_and_cache": 0,
    "paged_decode": 0,
    "paged_prefill": 0,
}


def reset_paged_kernel_counters() -> None:
    for k in PAGED_KERNEL_COUNTERS:
        PAGED_KERNEL_COUNTERS[k] = 0


def get_paged_kernel_counters() -> dict[str, int]:
    return dict(PAGED_KERNEL_COUNTERS)


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


# ==============================================================================
# 1. Ragged In-Place RoPE Kernel
# ==============================================================================


@triton.jit
def _ragged_rope_inplace_kernel(
    Q_ptr,
    K_ptr,
    Cos_ptr,
    Sin_ptr,
    Pos_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_cos_p,
    max_pos,
    Hq: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tok_idx = tl.program_id(0)
    head_combined = tl.program_id(1)

    pos = tl.load(Pos_ptr + tok_idx)
    if pos < 0 or pos >= max_pos:
        return

    half_offs = tl.arange(0, HALF_D)
    cos_row = Cos_ptr + pos * stride_cos_p
    sin_row = Sin_ptr + pos * stride_cos_p

    cos1 = tl.load(cos_row + half_offs).to(tl.float32)
    cos2 = tl.load(cos_row + HALF_D + half_offs).to(tl.float32)
    sin1 = tl.load(sin_row + half_offs).to(tl.float32)
    sin2 = tl.load(sin_row + HALF_D + half_offs).to(tl.float32)

    if head_combined < Hq:
        q_base = Q_ptr + tok_idx * stride_qt + head_combined * stride_qh
        x1 = tl.load(q_base + half_offs).to(tl.float32)
        x2 = tl.load(q_base + HALF_D + half_offs).to(tl.float32)
        o1 = x1 * cos1 - x2 * sin1
        o2 = x2 * cos2 + x1 * sin2
        tl.store(q_base + half_offs, o1.to(Q_ptr.dtype.element_ty))
        tl.store(q_base + HALF_D + half_offs, o2.to(Q_ptr.dtype.element_ty))
    else:
        kv_h = head_combined - Hq
        k_base = K_ptr + tok_idx * stride_kt + kv_h * stride_kh
        x1 = tl.load(k_base + half_offs).to(tl.float32)
        x2 = tl.load(k_base + HALF_D + half_offs).to(tl.float32)
        o1 = x1 * cos1 - x2 * sin1
        o2 = x2 * cos2 + x1 * sin2
        tl.store(k_base + half_offs, o1.to(K_ptr.dtype.element_ty))
        tl.store(k_base + HALF_D + half_offs, o2.to(K_ptr.dtype.element_ty))


def triton_ragged_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """原位对 Ragged `q: [T, Hq, Dh]` 与 `k: [T, Hkv, Dh]` 按 `positions: [T]` 施加旋转位置编码"""
    assert q.ndim == 3 and k.ndim == 3 and q.is_cuda and k.is_cuda
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError(
            "triton_ragged_rope_inplace 要求原位修改张量 q 与 k 最后一维连续 (stride(-1) == 1)"
        )

    T, Hq, Dh = q.shape
    Tk, Hkv, Dhk = k.shape
    assert Tk == T and Dh == Dhk and Dh > 0 and (Dh & (Dh - 1)) == 0
    assert positions.ndim == 1 and positions.shape[0] == T
    assert (
        cos_cache.ndim == 2
        and cos_cache.shape == sin_cache.shape
        and cos_cache.shape[1] == Dh
    )

    if T == 0:
        return

    cos_c = _ensure_last_dim_contiguous(cos_cache)
    sin_c = _ensure_last_dim_contiguous(sin_cache)
    pos_c = positions if positions.is_contiguous() else positions.contiguous()
    if sin_c.stride(0) != cos_c.stride(0):
        cos_c = cos_c.contiguous()
        sin_c = sin_c.contiguous()

    PAGED_KERNEL_COUNTERS["ragged_rope"] += 1
    max_pos = cos_c.shape[0]
    _ragged_rope_inplace_kernel[(T, Hq + Hkv)](
        q,
        k,
        cos_c,
        sin_c,
        pos_c,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        cos_c.stride(0),
        max_pos,
        Hq=Hq,
        HALF_D=Dh // 2,
        num_warps=2 if Dh <= 128 else 4,
    )


# ==============================================================================
# 2. Reshape and Cache KV Kernel
# ==============================================================================


@triton.jit
def _reshape_and_cache_kv_kernel(
    K_new_ptr,
    V_new_ptr,
    K_pool_ptr,
    V_pool_ptr,
    SlotMap_ptr,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_p_blk,
    stride_p_slot,
    stride_p_h,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    tok_idx = tl.program_id(0)
    kv_h = tl.program_id(1)

    slot = tl.load(SlotMap_ptr + tok_idx)
    if slot < 0:
        return
    phys_blk = slot // BLOCK_SIZE
    blk_off = slot % BLOCK_SIZE
    if phys_blk >= num_blocks:
        return

    d_offs = tl.arange(0, HEAD_DIM)
    k_val = tl.load(K_new_ptr + tok_idx * stride_kt + kv_h * stride_kh + d_offs)
    v_val = tl.load(V_new_ptr + tok_idx * stride_vt + kv_h * stride_vh + d_offs)

    pool_offset = (
        phys_blk * stride_p_blk + blk_off * stride_p_slot + kv_h * stride_p_h + d_offs
    )
    tl.store(K_pool_ptr + pool_offset, k_val)
    tl.store(V_pool_ptr + pool_offset, v_val)


def triton_reshape_and_cache_kv(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """将 `[T, Hkv, Dh]` 的新 K/V 直接散列写入 `[num_blocks, block_size, Hkv, Dh]` 物理页池"""
    assert k_new.ndim == 3 and v_new.shape == k_new.shape
    assert k_pool.ndim == 4 and v_pool.shape == k_pool.shape
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        raise ValueError("k_pool / v_pool 物理页池最后一维必须连续 (stride(-1) == 1)")
    if (k_pool.stride(0), k_pool.stride(1), k_pool.stride(2)) != (
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
    ):
        raise ValueError("k_pool 与 v_pool 步长布局必须一致")

    T, Hkv, Dh = k_new.shape
    num_blocks, block_size, pool_hkv, pool_dh = k_pool.shape
    assert Hkv == pool_hkv and Dh == pool_dh and Dh > 0 and (Dh & (Dh - 1)) == 0
    assert slot_mapping.ndim == 1 and slot_mapping.shape[0] == T

    if T == 0:
        return

    # 只读输入若最后一维非连续（如 transpose 视图）自动连续化，防止错误读取！
    k_in = _ensure_last_dim_contiguous(k_new)
    v_in = _ensure_last_dim_contiguous(v_new)
    slot_in = (
        slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
    )

    PAGED_KERNEL_COUNTERS["reshape_and_cache"] += 1
    _reshape_and_cache_kv_kernel[(T, Hkv)](
        k_in,
        v_in,
        k_pool,
        v_pool,
        slot_in,
        k_in.stride(0),
        k_in.stride(1),
        v_in.stride(0),
        v_in.stride(1),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        num_blocks,
        BLOCK_SIZE=block_size,
        HEAD_DIM=Dh,
        num_warps=2 if Dh <= 128 else 4,
    )


# ==============================================================================
# 3. PagedAttention Decode Kernel (GQA Tensor-Core + Per-Seq Exact Split-KV)
# ==============================================================================


@triton.jit
def _paged_decode_split_kv_stage1_kernel(
    Q_ptr,
    K_pool_ptr,
    V_pool_ptr,
    BlockTables_ptr,
    ContextLens_ptr,
    MidOut_ptr,
    MidLSE_ptr,
    stride_qb,
    stride_qh,
    stride_p_blk,
    stride_p_slot,
    stride_p_h,
    stride_bt_b,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mlb,
    stride_mlh,
    scale,
    num_blocks,
    max_bt_cols,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    b_idx = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_idx = tl.program_id(2)

    g_offs = tl.arange(0, BLOCK_G)
    g_mask = g_offs < GROUP_SIZE
    q_heads = kv_h * GROUP_SIZE + g_offs
    d_offs = tl.arange(0, HEAD_DIM)

    ctx_len = tl.load(ContextLens_ptr + b_idx)
    if ctx_len <= 0:
        if NUM_SPLITS == 1:
            out_ptrs = (
                MidOut_ptr
                + b_idx * stride_mob
                + q_heads[:, None] * stride_moh
                + d_offs[None, :]
            )
            tl.store(
                out_ptrs,
                tl.zeros([BLOCK_G, HEAD_DIM], dtype=MidOut_ptr.dtype.element_ty),
                mask=g_mask[:, None],
            )
        else:
            lse_ptrs = (
                MidLSE_ptr + b_idx * stride_mlb + q_heads * stride_mlh + split_idx
            )
            tl.store(
                lse_ptrs,
                tl.full([BLOCK_G], -float("inf"), dtype=tl.float32),
                mask=g_mask,
            )
        return

    # 【防截断核心设计】：在内核内部由每个序列真实的 ctx_len 独立计算 local_bps，
    # 即使外部调用者传入偏小的 max_context_len 提示值，也保证 100% 扫描完 [0, total_seq_blks) 零丢块！
    total_seq_blks = tl.cdiv(ctx_len, BLOCK_SIZE)
    local_bps = tl.cdiv(total_seq_blks, NUM_SPLITS)
    blk_start = split_idx * local_bps
    blk_end = tl.minimum(total_seq_blks, blk_start + local_bps)

    if blk_start >= blk_end:
        if NUM_SPLITS > 1:
            lse_ptrs = (
                MidLSE_ptr + b_idx * stride_mlb + q_heads * stride_mlh + split_idx
            )
            tl.store(
                lse_ptrs,
                tl.full([BLOCK_G], -float("inf"), dtype=tl.float32),
                mask=g_mask,
            )
        return

    q_ptrs = Q_ptr + b_idx * stride_qb + q_heads[:, None] * stride_qh + d_offs[None, :]
    q_group_raw = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0)
    q_group_f32 = q_group_raw.to(tl.float32)

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)
    slot_offs = tl.arange(0, BLOCK_SIZE)

    for logical_blk in range(blk_start, blk_end):
        if logical_blk < max_bt_cols:
            phys_blk = tl.load(BlockTables_ptr + b_idx * stride_bt_b + logical_blk)
            if phys_blk >= 0 and phys_blk < num_blocks:
                tok_pos = logical_blk * BLOCK_SIZE + slot_offs
                valid_k = tok_pos < ctx_len

                base_kv = (
                    phys_blk * stride_p_blk
                    + slot_offs[:, None] * stride_p_slot
                    + kv_h * stride_p_h
                    + d_offs[None, :]
                )
                k_raw = tl.load(K_pool_ptr + base_kv, mask=valid_k[:, None], other=0.0)
                v_raw = tl.load(V_pool_ptr + base_kv, mask=valid_k[:, None], other=0.0)

                if USE_DOT:
                    scores = tl.dot(q_group_raw, tl.trans(k_raw)) * scale
                else:
                    scores = (
                        tl.sum(
                            q_group_f32[:, None, :] * k_raw.to(tl.float32)[None, :, :],
                            axis=2,
                        )
                        * scale
                    )

                valid_2d = g_mask[:, None] & valid_k[None, :]
                scores = tl.where(valid_2d, scores, -float("inf"))

                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                m_i_safe = tl.where(m_i == -float("inf"), 0.0, m_i)

                alpha = tl.where(
                    m_i == -float("inf"), 0.0, tl.exp(m_i_safe - m_new_safe)
                )
                p = tl.where(valid_2d, tl.exp(scores - m_new_safe[:, None]), 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                if USE_DOT:
                    acc = acc * alpha[:, None] + tl.dot(p.to(v_raw.dtype), v_raw)
                else:
                    acc = acc * alpha[:, None] + tl.sum(
                        p[:, :, None] * v_raw.to(tl.float32)[None, :, :], axis=1
                    )
                m_i = m_new

    out_group = acc / tl.maximum(l_i[:, None], 1e-20)
    if NUM_SPLITS == 1:
        out_ptrs = (
            MidOut_ptr
            + b_idx * stride_mob
            + q_heads[:, None] * stride_moh
            + d_offs[None, :]
        )
        tl.store(
            out_ptrs, out_group.to(MidOut_ptr.dtype.element_ty), mask=g_mask[:, None]
        )
    else:
        mid_ptrs = (
            MidOut_ptr
            + b_idx * stride_mob
            + q_heads[:, None] * stride_moh
            + split_idx * stride_mos
            + d_offs[None, :]
        )
        tl.store(mid_ptrs, out_group, mask=g_mask[:, None])
        lse = m_i + tl.log(tl.maximum(l_i, 1e-20))
        lse_ptrs = MidLSE_ptr + b_idx * stride_mlb + q_heads * stride_mlh + split_idx
        tl.store(lse_ptrs, lse, mask=g_mask)


@triton.jit
def _paged_decode_split_kv_stage2_reduce_kernel(
    MidOut_ptr,
    MidLSE_ptr,
    Out_ptr,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mlb,
    stride_mlh,
    stride_ob,
    stride_oh,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b_idx = tl.program_id(0)
    q_h = tl.program_id(1)
    d_offs = tl.arange(0, HEAD_DIM)

    m_global = -float("inf")
    for s in range(NUM_SPLITS):
        lse_s = tl.load(MidLSE_ptr + b_idx * stride_mlb + q_h * stride_mlh + s)
        m_global = tl.maximum(m_global, lse_s)

    if m_global == -float("inf"):
        tl.store(
            Out_ptr + b_idx * stride_ob + q_h * stride_oh + d_offs,
            tl.zeros([HEAD_DIM], dtype=Out_ptr.dtype.element_ty),
        )
        return

    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    denom = 0.0
    for s in range(NUM_SPLITS):
        lse_s = tl.load(MidLSE_ptr + b_idx * stride_mlb + q_h * stride_mlh + s)
        if lse_s > -float("inf"):
            w = tl.exp(lse_s - m_global)
            denom += w
            mid_v = tl.load(
                MidOut_ptr
                + b_idx * stride_mob
                + q_h * stride_moh
                + s * stride_mos
                + d_offs
            )
            acc += w * mid_v

    out = acc / tl.maximum(denom, 1e-20)
    tl.store(
        Out_ptr + b_idx * stride_ob + q_h * stride_oh + d_offs,
        out.to(Out_ptr.dtype.element_ty),
    )


def triton_paged_attention_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    max_context_len: int | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """非连续物理块直接寻址的 PagedAttention Decode 算子（全输入步长与长度安全加固）"""
    assert q.ndim == 3 and k_pool.ndim == 4 and v_pool.shape == k_pool.shape
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        raise ValueError("k_pool / v_pool 最后一维必须连续 (stride(-1) == 1)")

    B, Hq, Dh = q.shape
    num_blocks, block_size, Hkv, pool_dh = k_pool.shape
    assert Dh == pool_dh and Hq % Hkv == 0 and Dh > 0 and (Dh & (Dh - 1)) == 0
    assert block_tables.ndim == 2 and block_tables.shape[0] == B
    assert context_lens.ndim == 1 and context_lens.shape[0] == B

    # 使用 torch.empty 显式分配连续输出（严禁对可能非连续的 q 使用 empty_like！）
    out = torch.empty((B, Hq, Dh), dtype=q.dtype, device=q.device)
    if B == 0:
        return out

    q_in = _ensure_last_dim_contiguous(q)
    bt_in = _ensure_last_dim_contiguous(block_tables)
    cl_in = context_lens if context_lens.is_contiguous() else context_lens.contiguous()

    if scale is None:
        scale = 1.0 / (Dh**0.5)

    PAGED_KERNEL_COUNTERS["paged_decode"] += 1
    group_size = Hq // Hkv
    use_dot = bool(
        block_size >= 16 and Dh >= 16 and q_in.dtype in (torch.float16, torch.bfloat16)
    )
    block_g = (
        max(16, triton.next_power_of_2(group_size))
        if use_dot
        else max(1, triton.next_power_of_2(group_size))
    )

    max_bt_cols = bt_in.shape[1]
    # 使用 max(调用方提示值, 块表容量上界) 作为并行度切分参考，且内核内部按真实 ctx_len 自适应计算 local_bps 保证零截断
    hint_ctx = (
        max_bt_cols * block_size if max_context_len is None else max(max_context_len, 1)
    )
    est_blks = max(1, min(max_bt_cols, triton.cdiv(hint_ctx, block_size)))

    if est_blks >= 4 and B * Hkv < 64:
        target_splits = min(8, max(2, 128 // max(1, B * Hkv)), max_bt_cols)
        if target_splits >= 8:
            num_splits = 8
        elif target_splits >= 4:
            num_splits = 4
        elif target_splits >= 2:
            num_splits = 2
        else:
            num_splits = 1
    else:
        num_splits = 1

    if num_splits == 1:
        dummy_lse = torch.empty((1, 1, 1), dtype=torch.float32, device=q_in.device)
        _paged_decode_split_kv_stage1_kernel[(B, Hkv, 1)](
            q_in,
            k_pool,
            v_pool,
            bt_in,
            cl_in,
            out,
            dummy_lse,
            q_in.stride(0),
            q_in.stride(1),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            bt_in.stride(0),
            out.stride(0),
            out.stride(1),
            0,
            0,
            0,
            scale,
            num_blocks,
            max_bt_cols,
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            BLOCK_SIZE=block_size,
            HEAD_DIM=Dh,
            NUM_SPLITS=1,
            USE_DOT=use_dot,
            num_warps=4,
        )
    else:
        mid_out = torch.empty(
            (B, Hq, num_splits, Dh), dtype=torch.float32, device=q_in.device
        )
        mid_lse = torch.empty(
            (B, Hq, num_splits), dtype=torch.float32, device=q_in.device
        )
        _paged_decode_split_kv_stage1_kernel[(B, Hkv, num_splits)](
            q_in,
            k_pool,
            v_pool,
            bt_in,
            cl_in,
            mid_out,
            mid_lse,
            q_in.stride(0),
            q_in.stride(1),
            k_pool.stride(0),
            k_pool.stride(1),
            k_pool.stride(2),
            bt_in.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            scale,
            num_blocks,
            max_bt_cols,
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            BLOCK_SIZE=block_size,
            HEAD_DIM=Dh,
            NUM_SPLITS=num_splits,
            USE_DOT=use_dot,
            num_warps=4,
        )
        _paged_decode_split_kv_stage2_reduce_kernel[(B, Hq)](
            mid_out,
            mid_lse,
            out,
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            out.stride(0),
            out.stride(1),
            NUM_SPLITS=num_splits,
            HEAD_DIM=Dh,
            num_warps=2,
        )

    return out


# ==============================================================================
# 4. Ragged Paged Chunked-Prefill + Prefix-Cache Attention Kernel
# ==============================================================================


@triton.jit
def _paged_chunked_prefill_attn_kernel(
    Q_ptr,
    K_pool_ptr,
    V_pool_ptr,
    Out_ptr,
    CuSeqlensQ_ptr,
    StartPos_ptr,
    BlockTables_ptr,
    stride_qt,
    stride_qh,
    stride_p_blk,
    stride_p_slot,
    stride_p_h,
    stride_ot,
    stride_oh,
    stride_bt_s,
    scale,
    num_blocks,
    max_bt_cols,
    Hq: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    q_tile_idx = tl.program_id(0)
    num_q_tiles = tl.num_programs(0)
    seq_head_idx = tl.program_id(1)

    seq_idx = seq_head_idx // Hq
    q_h = seq_head_idx % Hq
    kv_h = q_h // GROUP_SIZE

    q_seq_start = tl.load(CuSeqlensQ_ptr + seq_idx)
    q_seq_end = tl.load(CuSeqlensQ_ptr + seq_idx + 1)
    q_len = q_seq_end - q_seq_start
    start_pos = tl.load(StartPos_ptr + seq_idx)

    d_offs = tl.arange(0, HEAD_DIM)
    slot_offs = tl.arange(0, BLOCK_SIZE)

    # 采用 Grid-Stride 循环覆盖全部 Query 行：即便调用方传入偏小的 max_q_len 也保证 100% 完整计算无遗漏！
    for m_start in range(q_tile_idx * BLOCK_M, q_len, num_q_tiles * BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < q_len
        abs_q_pos = start_pos + offs_m

        tile_max_kv = start_pos + tl.minimum(q_len, m_start + BLOCK_M)
        num_kv_blks = tl.cdiv(tile_max_kv, BLOCK_SIZE)

        q_ptrs = (
            Q_ptr
            + (q_seq_start + offs_m[:, None]) * stride_qt
            + q_h * stride_qh
            + d_offs[None, :]
        )
        q_tile = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for logical_blk in range(0, num_kv_blks):
            if logical_blk < max_bt_cols:
                phys_blk = tl.load(
                    BlockTables_ptr + seq_idx * stride_bt_s + logical_blk
                )
                if phys_blk >= 0 and phys_blk < num_blocks:
                    k_abs_pos = logical_blk * BLOCK_SIZE + slot_offs
                    base_kv = (
                        phys_blk * stride_p_blk
                        + slot_offs[:, None] * stride_p_slot
                        + kv_h * stride_p_h
                        + d_offs[None, :]
                    )
                    valid_k = k_abs_pos < tile_max_kv
                    k_tile = tl.load(
                        K_pool_ptr + base_kv, mask=valid_k[:, None], other=0.0
                    )
                    v_tile = tl.load(
                        V_pool_ptr + base_kv, mask=valid_k[:, None], other=0.0
                    )

                    if USE_DOT:
                        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale
                    else:
                        scores = (
                            tl.sum(
                                q_tile.to(tl.float32)[:, None, :]
                                * k_tile.to(tl.float32)[None, :, :],
                                axis=2,
                            )
                            * scale
                        )

                    causal_mask = (k_abs_pos[None, :] <= abs_q_pos[:, None]) & mask_m[
                        :, None
                    ]
                    scores = tl.where(causal_mask, scores, -float("inf"))

                    m_tile = tl.max(scores, axis=1)
                    m_new = tl.maximum(m_i, m_tile)
                    m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                    m_i_safe = tl.where(m_i == -float("inf"), 0.0, m_i)

                    alpha = tl.where(
                        m_i == -float("inf"), 0.0, tl.exp(m_i_safe - m_new_safe)
                    )
                    p = tl.where(causal_mask, tl.exp(scores - m_new_safe[:, None]), 0.0)

                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    if USE_DOT:
                        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
                    else:
                        acc = acc * alpha[:, None] + tl.sum(
                            p[:, :, None] * v_tile.to(tl.float32)[None, :, :], axis=1
                        )
                    m_i = m_new

        out_tile = acc / tl.maximum(l_i[:, None], 1e-20)
        out_ptrs = (
            Out_ptr
            + (q_seq_start + offs_m[:, None]) * stride_ot
            + q_h * stride_oh
            + d_offs[None, :]
        )
        tl.store(out_ptrs, out_tile.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])


def triton_paged_chunked_prefill_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    start_positions: torch.Tensor,
    block_tables: torch.Tensor,
    max_q_len: int | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """单次发射 Ragged 分页因果注意力（含最后一维连续化校验与 Grid-Stride 全覆盖保护）"""
    assert q.ndim == 3 and k_pool.ndim == 4 and v_pool.shape == k_pool.shape
    if k_pool.stride(-1) != 1 or v_pool.stride(-1) != 1:
        raise ValueError("k_pool / v_pool 最后一维必须连续 (stride(-1) == 1)")

    total_q, Hq, Dh = q.shape
    num_blocks, block_size, Hkv, pool_dh = k_pool.shape
    assert Dh == pool_dh and Hq % Hkv == 0 and Dh > 0 and (Dh & (Dh - 1)) == 0
    assert (block_size & (block_size - 1)) == 0

    num_seqs = start_positions.shape[0]
    assert cu_seqlens_q.shape[0] == num_seqs + 1
    assert block_tables.shape[0] == num_seqs

    out = torch.empty((total_q, Hq, Dh), dtype=q.dtype, device=q.device)
    if total_q == 0 or num_seqs == 0:
        return out

    q_in = _ensure_last_dim_contiguous(q)
    cu_in = cu_seqlens_q if cu_seqlens_q.is_contiguous() else cu_seqlens_q.contiguous()
    st_in = (
        start_positions
        if start_positions.is_contiguous()
        else start_positions.contiguous()
    )
    bt_in = _ensure_last_dim_contiguous(block_tables)

    if scale is None:
        scale = 1.0 / (Dh**0.5)

    eff_max_q = total_q if (max_q_len is None or max_q_len <= 0) else max_q_len

    PAGED_KERNEL_COUNTERS["paged_prefill"] += 1
    group_size = Hq // Hkv
    block_m = 32 if eff_max_q >= 32 else 16
    use_dot = bool(
        block_size >= 16 and Dh >= 16 and q_in.dtype in (torch.float16, torch.bfloat16)
    )

    grid = (max(1, triton.cdiv(eff_max_q, block_m)), num_seqs * Hq)
    _paged_chunked_prefill_attn_kernel[grid](
        q_in,
        k_pool,
        v_pool,
        out,
        cu_in,
        st_in,
        bt_in,
        q_in.stride(0),
        q_in.stride(1),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        out.stride(0),
        out.stride(1),
        bt_in.stride(0),
        scale,
        num_blocks,
        bt_in.shape[1],
        Hq=Hq,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        HEAD_DIM=Dh,
        USE_DOT=use_dot,
        num_warps=4,
    )
    return out
