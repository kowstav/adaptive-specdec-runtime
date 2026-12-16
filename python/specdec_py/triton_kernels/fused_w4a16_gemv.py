"""Fused W4A16 Decode GEMV (8x INT4 packed weights per int32 word)."""

from __future__ import annotations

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


def quantize_w4(
    weight: torch.Tensor, group_size: int = 128
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight matrix into uint32-compatible int32 packed nibbles + scales/zeros."""
    n, k = weight.shape
    assert k % group_size == 0 and group_size % 8 == 0
    groups = k // group_size
    wf = weight.float().reshape(n, groups, group_size)
    vmin = wf.amin(dim=-1, keepdim=True)
    vmax = wf.amax(dim=-1, keepdim=True)
    scale = torch.clamp((vmax - vmin) / 15.0, min=1e-7)
    q = torch.clamp(torch.round((wf - vmin) / scale), 0, 15).to(torch.int64).reshape(n, k // 8, 8)
    shifts = torch.arange(8, dtype=torch.int64, device=weight.device) * 4
    packed = torch.sum(q << shifts, dim=-1).to(torch.int32)
    return packed.contiguous(), scale.squeeze(-1).to(weight.dtype).contiguous(), vmin.squeeze(-1).to(weight.dtype).contiguous()


if HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_K_WORDS": 32}, num_warps=4),
            triton.Config({"BLOCK_K_WORDS": 64}, num_warps=8),
        ],
        key=["K"],
    )
    @triton.jit
    def _fused_w4a16_gemv_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        z_ptr,
        y_ptr,
        N,
        K,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K_WORDS: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        words_per_row = K // 8
        groups_per_row = K // GROUP_SIZE
        acc = 0.0
        shifts = (tl.arange(0, 8) * 4).to(tl.uint32)
        for w_start in range(0, words_per_row, BLOCK_K_WORDS):
            w_offs = w_start + tl.arange(0, BLOCK_K_WORDS)
            mask = w_offs < words_per_row
            packed = tl.load(w_ptr + row * words_per_row + w_offs, mask=mask, other=0).to(tl.uint32)
            grp = (w_offs * 8) // GROUP_SIZE
            sc = tl.load(s_ptr + row * groups_per_row + grp, mask=mask, other=0.0).to(tl.float32)
            zr = tl.load(z_ptr + row * groups_per_row + grp, mask=mask, other=0.0).to(tl.float32)

            nib = (packed[:, None] >> shifts[None, :]) & 0x0F
            w_hat = nib.to(tl.float32) * sc[:, None] + zr[:, None]
            k_offs = w_offs[:, None] * 8 + tl.arange(0, 8)[None, :]
            xv = tl.load(x_ptr + k_offs, mask=k_offs < K, other=0.0).to(tl.float32)
            acc += tl.sum(w_hat * xv)

        tl.store(y_ptr + row, acc)


def w4a16_gemv(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Compute y = W_hat @ x for decode batch size 1."""
    n, words = packed_w.shape
    k = words * 8
    if x.is_cuda and HAS_TRITON:
        y = torch.empty(n, dtype=torch.float32, device=x.device)
        _fused_w4a16_gemv_kernel[(n,)](x, packed_w, scales, zeros, y, n, k, GROUP_SIZE=group_size)
        return y.to(x.dtype)

    shifts = torch.arange(8, dtype=torch.int64, device=x.device) * 4
    w_u32 = packed_w.to(torch.int64) & 0xFFFFFFFF
    nibbles = ((w_u32.unsqueeze(-1) >> shifts) & 0x0F).to(torch.float32).reshape(n, k // group_size, group_size)
    w_hat = (nibbles * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)).reshape(n, k)
    return torch.matmul(w_hat, x.float()).to(x.dtype)
