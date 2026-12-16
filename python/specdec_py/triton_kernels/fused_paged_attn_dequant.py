"""Fused Paged GQA Attention with On-The-Fly INT4 / INT8 KV Dequantization.

Provides a Triton @triton.jit GPU kernel for CUDA execution and a vectorized
PyTorch fallback that shares the exact same quantization layout and numerical
semantics on CPU and GPU.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def quantize_kv_int4(
    x: torch.Tensor, group_size: int = 16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [..., head_dim] float/fp16 tensor to asymmetric packed uint8 INT4."""
    assert x.shape[-1] % group_size == 0
    orig_shape = x.shape
    head_dim = orig_shape[-1]
    num_groups = head_dim // group_size
    xf = x.float().reshape(*orig_shape[:-1], num_groups, group_size)
    vmin = xf.amin(dim=-1, keepdim=True)
    vmax = xf.amax(dim=-1, keepdim=True)
    scale = torch.clamp((vmax - vmin) / 15.0, min=1e-7)
    q = torch.clamp(torch.round((xf - vmin) / scale), 0, 15).to(torch.uint8)
    q_flat = q.reshape(*orig_shape[:-1], head_dim)
    even = q_flat[..., 0::2] & 0x0F
    odd = q_flat[..., 1::2] & 0x0F
    packed = (odd << 4) | even
    return (
        packed.contiguous(),
        scale.squeeze(-1).to(x.dtype).contiguous(),
        vmin.squeeze(-1).to(x.dtype).contiguous(),
    )


def quantize_kv_int8(
    x: torch.Tensor, group_size: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., head_dim] float/fp16 tensor to symmetric int8 + per-group scales."""
    assert x.shape[-1] % group_size == 0
    orig_shape = x.shape
    head_dim = orig_shape[-1]
    num_groups = head_dim // group_size
    xf = x.float().reshape(*orig_shape[:-1], num_groups, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / 127.0, min=1e-7)
    q = torch.clamp(torch.round(xf / scale), -127, 127).to(torch.int8)
    return q.reshape(*orig_shape[:-1], head_dim).contiguous(), scale.squeeze(-1).to(x.dtype).contiguous()


def dequantize_kv_int4(
    packed: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int = 16
) -> torch.Tensor:
    head_dim = packed.shape[-1] * 2
    num_groups = head_dim // group_size
    even = (packed & 0x0F).to(torch.float32)
    odd = ((packed >> 4) & 0x0F).to(torch.float32)
    unpacked = torch.stack([even, odd], dim=-1).reshape(*packed.shape[:-1], num_groups, group_size)
    return (unpacked * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)).reshape(
        *packed.shape[:-1], head_dim
    )


def dequantize_kv_int8(
    q: torch.Tensor, scales: torch.Tensor, group_size: int = 16
) -> torch.Tensor:
    head_dim = q.shape[-1]
    num_groups = head_dim // group_size
    qf = q.float().reshape(*q.shape[:-1], num_groups, group_size)
    return (qf * scales.float().unsqueeze(-1)).reshape(*q.shape[:-1], head_dim)


if HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["HEAD_DIM", "BLOCK_SIZE"],
    )
    @triton.jit
    def _fused_paged_attn_int4_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        k_scales_ptr,
        k_zeros_ptr,
        v_scales_ptr,
        v_zeros_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_blk_b,
        stride_k_blk,
        stride_k_h,
        stride_k_t,
        stride_s_blk,
        stride_s_h,
        stride_s_t,
        gqa_ratio,
        softmax_scale,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        q_head = tl.program_id(1)
        kv_head = (q_head // gqa_ratio).to(tl.int64)
        seq_len = tl.load(seq_lens_ptr + batch_idx)

        offs_half = tl.arange(0, HEAD_DIM // 2)
        offs_grp = offs_half // (GROUP_SIZE // 2)
        q_even = tl.load(q_ptr + batch_idx * stride_qb + q_head * stride_qh + offs_half * 2).to(tl.float32)
        q_odd = tl.load(q_ptr + batch_idx * stride_qb + q_head * stride_qh + offs_half * 2 + 1).to(tl.float32)

        m_i = -1e30
        l_i = 0.0
        acc_even = tl.zeros([HEAD_DIM // 2], dtype=tl.float32)
        acc_odd = tl.zeros([HEAD_DIM // 2], dtype=tl.float32)

        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        for lb in range(0, num_blocks):
            phys_blk = tl.load(block_tables_ptr + batch_idx * stride_blk_b + lb).to(tl.int64)
            blk_start = lb * BLOCK_SIZE
            for t in range(0, BLOCK_SIZE):
                tok_idx = blk_start + t
                if tok_idx < seq_len:
                    slot_base = phys_blk * stride_k_blk + kv_head * stride_k_h + t * stride_k_t
                    meta_base = phys_blk * stride_s_blk + kv_head * stride_s_h + t * stride_s_t
                    kb = tl.load(k_cache_ptr + slot_base + offs_half).to(tl.uint32)
                    ks = tl.load(k_scales_ptr + meta_base + offs_grp).to(tl.float32)
                    kz = tl.load(k_zeros_ptr + meta_base + offs_grp).to(tl.float32)
                    k_even = ((kb & 0x0F).to(tl.float32)) * ks + kz
                    k_odd = (((kb >> 4) & 0x0F).to(tl.float32)) * ks + kz

                    score = tl.sum(q_even * k_even + q_odd * k_odd) * softmax_scale
                    new_m = tl.maximum(m_i, score)
                    rescale = tl.exp(m_i - new_m)
                    w = tl.exp(score - new_m)
                    l_i = l_i * rescale + w

                    vb = tl.load(v_cache_ptr + slot_base + offs_half).to(tl.uint32)
                    vs = tl.load(v_scales_ptr + meta_base + offs_grp).to(tl.float32)
                    vz = tl.load(v_zeros_ptr + meta_base + offs_grp).to(tl.float32)
                    v_even = ((vb & 0x0F).to(tl.float32)) * vs + vz
                    v_odd = (((vb >> 4) & 0x0F).to(tl.float32)) * vs + vz
                    acc_even = acc_even * rescale + w * v_even
                    acc_odd = acc_odd * rescale + w * v_odd
                    m_i = new_m

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        tl.store(out_ptr + batch_idx * stride_qb + q_head * stride_qh + offs_half * 2, acc_even * inv_l)
        tl.store(out_ptr + batch_idx * stride_qb + q_head * stride_qh + offs_half * 2 + 1, acc_odd * inv_l)


def paged_attn_dequant(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    k_zeros: torch.Tensor | None,
    v_scales: torch.Tensor,
    v_zeros: torch.Tensor | None,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    dtype: str = "int4",
    group_size: int = 16,
) -> torch.Tensor:
    """Fused paged GQA attention with INT4 or INT8 on-the-fly dequantization.

    Args:
        q: [batch, num_q_heads, head_dim]
        k_cache, v_cache: [num_blocks, num_kv_heads, block_size, packed_dim]
        k_scales, v_scales: [num_blocks, num_kv_heads, block_size, head_dim // group_size]
        block_tables: [batch, max_blocks_per_seq]
        seq_lens: [batch]
    """
    batch, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, _ = k_cache.shape
    gqa_ratio = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    if q.is_cuda and HAS_TRITON and dtype == "int4" and k_zeros is not None and v_zeros is not None:
        out = torch.empty_like(q, dtype=torch.float32)
        grid = (batch, num_q_heads)
        _fused_paged_attn_int4_kernel[grid](
            q,
            k_cache,
            v_cache,
            k_scales,
            k_zeros,
            v_scales,
            v_zeros,
            block_tables,
            seq_lens,
            out,
            q.stride(0),
            q.stride(1),
            block_tables.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_scales.stride(0),
            k_scales.stride(1),
            k_scales.stride(2),
            gqa_ratio,
            scale,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            GROUP_SIZE=group_size,
        )
        return out.to(q.dtype)

    # Vectorized PyTorch reference path (runs on both CPU and CUDA)
    out = torch.zeros(batch, num_q_heads, head_dim, dtype=torch.float32, device=q.device)
    for b in range(batch):
        slen = int(seq_lens[b].item())
        if slen <= 0:
            continue
        num_blks = (slen + block_size - 1) // block_size
        phys_blks = block_tables[b, :num_blks].long()
        k_sel = k_cache[phys_blks]
        v_sel = v_cache[phys_blks]
        ks_sel = k_scales[phys_blks]
        vs_sel = v_scales[phys_blks]

        if dtype == "int4":
            assert k_zeros is not None and v_zeros is not None
            k_full = dequantize_kv_int4(k_sel, ks_sel, k_zeros[phys_blks], group_size=group_size)
            v_full = dequantize_kv_int4(v_sel, vs_sel, v_zeros[phys_blks], group_size=group_size)
        elif dtype == "int8":
            k_full = dequantize_kv_int8(k_sel, ks_sel, group_size=group_size)
            v_full = dequantize_kv_int8(v_sel, vs_sel, group_size=group_size)
        else:
            raise ValueError(f"Unsupported KV dtype: {dtype}")

        # Reshape [num_blks, num_kv_heads, block_size, D] -> [num_kv_heads, T, D]
        k_seq = k_full.permute(1, 0, 2, 3).reshape(num_kv_heads, num_blks * block_size, head_dim)[:, :slen, :]
        v_seq = v_full.permute(1, 0, 2, 3).reshape(num_kv_heads, num_blks * block_size, head_dim)[:, :slen, :]

        if gqa_ratio > 1:
            k_seq = k_seq.repeat_interleave(gqa_ratio, dim=0)
            v_seq = v_seq.repeat_interleave(gqa_ratio, dim=0)

        qb = q[b].float()
        scores = torch.bmm(qb.unsqueeze(1), k_seq.transpose(1, 2)).squeeze(1) * scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.bmm(probs.unsqueeze(1), v_seq).squeeze(1)

    return out.to(q.dtype)
