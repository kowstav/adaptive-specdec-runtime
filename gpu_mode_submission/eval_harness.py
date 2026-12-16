#!/usr/bin/env python3
"""Evaluation harness for the GPU MODE submission (correctness + timing)."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gpu_mode_submission"))

from specdec_py.triton_kernels.fused_paged_attn_dequant import (
    dequantize_kv_int4,
    quantize_kv_int4,
)
from specdec_py.triton_kernels.fused_w4a16_gemv import quantize_w4
from submission import custom_kernel


def verify_paged_attn_int4(device: str) -> float:
    torch.manual_seed(123)
    batch, num_kv_heads, num_q_heads, block_size, head_dim = 4, 2, 8, 16, 128
    num_blocks = 32
    q = torch.randn(batch, num_q_heads, head_dim, device=device, dtype=torch.float32) * 0.4
    k_fp = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, device=device, dtype=torch.float32) * 0.4
    v_fp = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, device=device, dtype=torch.float32) * 0.4

    k_i4, ks, kz = quantize_kv_int4(k_fp, group_size=16)
    v_i4, vs, vz = quantize_kv_int4(v_fp, group_size=16)
    block_tables = torch.tensor(
        [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]],
        dtype=torch.int32,
        device=device,
    )
    seq_lens = torch.tensor([61, 45, 33, 19], dtype=torch.int32, device=device)

    out = custom_kernel(
        {
            "task": "paged_attn_int4",
            "q": q,
            "k_cache": k_i4,
            "v_cache": v_i4,
            "k_scales": ks,
            "k_zeros": kz,
            "v_scales": vs,
            "v_zeros": vz,
            "block_tables": block_tables,
            "seq_lens": seq_lens,
            "group_size": 16,
        }
    )

    # Compare against exact dequantized FP32 reference
    gqa = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    k_dq = dequantize_kv_int4(k_i4, ks, kz, group_size=16)
    v_dq = dequantize_kv_int4(v_i4, vs, vz, group_size=16)
    ref_list = []
    for b in range(batch):
        sl = int(seq_lens[b].item())
        blks = block_tables[b, : (sl + block_size - 1) // block_size].long()
        k_s = k_dq[blks].permute(1, 0, 2, 3).reshape(num_kv_heads, -1, head_dim)[:, :sl]
        v_s = v_dq[blks].permute(1, 0, 2, 3).reshape(num_kv_heads, -1, head_dim)[:, :sl]
        k_s = k_s.repeat_interleave(gqa, dim=0)
        v_s = v_s.repeat_interleave(gqa, dim=0)
        sc = torch.bmm(q[b].unsqueeze(1), k_s.transpose(1, 2)).squeeze(1) * scale
        pr = torch.softmax(sc, dim=-1)
        ref_list.append(torch.bmm(pr.unsqueeze(1), v_s).squeeze(1))
    ref = torch.stack(ref_list, dim=0)
    err = torch.max(torch.abs(out.float() - ref)).item()
    assert err < 1e-4, f"paged_attn_int4 parity error too high: {err}"
    return err


def verify_w4a16_gemv(device: str) -> float:
    torch.manual_seed(456)
    n, k = 128, 512
    w = torch.randn(n, k, device=device, dtype=torch.float32)
    x = torch.randn(k, device=device, dtype=torch.float32)
    packed_w, scales, zeros = quantize_w4(w, group_size=128)
    y = custom_kernel(
        {
            "task": "w4a16_gemv",
            "x": x,
            "packed_w": packed_w,
            "scales": scales,
            "zeros": zeros,
            "group_size": 128,
        }
    )

    shifts = torch.arange(8, dtype=torch.int64, device=device) * 4
    w_u32 = packed_w.to(torch.int64) & 0xFFFFFFFF
    w_dq = (
        (((w_u32.unsqueeze(-1) >> shifts) & 0x0F).float().reshape(n, k // 128, 128))
        * scales.float().unsqueeze(-1)
        + zeros.float().unsqueeze(-1)
    ).reshape(n, k)
    ref = torch.matmul(w_dq, x.float())
    err = torch.max(torch.abs(y.float() - ref)).item()
    assert err < 1e-4, f"w4a16_gemv parity error too high: {err}"
    return err


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU MODE Kernel Harness")
    parser.add_argument("--cpu-verify", action="store_true")
    parser.add_argument("--cuda-bench", action="store_true")
    args = parser.parse_args()

    device = "cuda" if (args.cuda_bench and torch.cuda.is_available()) else "cpu"
    attn_err = verify_paged_attn_int4(device)
    gemv_err = verify_w4a16_gemv(device)
    print(
        f"[gpu_mode_eval] device={device} paged_attn_int4_err={attn_err:.2e} "
        f"w4a16_gemv_err={gemv_err:.2e} PASS"
    )

    if args.cuda_bench and device == "cuda":
        # Warmup and measure CUDA kernel latency
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            verify_paged_attn_int4(device)
        torch.cuda.synchronize()
        print(f"[gpu_mode_eval] CUDA 50x eval elapsed: {(time.perf_counter() - t0)*1000:.2f} ms")


if __name__ == "__main__":
    main()
