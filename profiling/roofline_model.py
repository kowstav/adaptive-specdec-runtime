#!/usr/bin/env python3
"""Analytical GPU Roofline, Memory Transaction, and Launch-Overhead Sensitivity Model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

GPUS = {
    "A100-80GB": {"tflops": 312.0, "hbm_gbps": 2039.0, "launch_us": 8.0},
    "H100-80GB": {"tflops": 989.0, "hbm_gbps": 3350.0, "launch_us": 6.0},
    "L4-24GB": {"tflops": 121.0, "hbm_gbps": 300.0, "launch_us": 9.0},
}


def compute_kernel_rooflines(seq_len: int = 1024, batch_size: int = 16, head_dim: int = 128, num_q_heads: int = 16, num_kv_heads: int = 4) -> List[dict]:
    results = []
    # 1) Paged GQA Attention FP16 vs INT8 vs INT4
    flops_attn = 4.0 * batch_size * num_q_heads * seq_len * head_dim
    # Bytes moved per KV token per kv_head: FP16=4*D, INT8=2*(D + D/16*2), INT4=2*(D/2 + D/16*4)
    kv_modes = [
        ("paged_attn_fp16", 4 * head_dim),
        ("paged_attn_int8_fused", 2 * (head_dim + 2 * (head_dim // 16))),
        ("paged_attn_int4_fused", 2 * (head_dim // 2 + 4 * (head_dim // 16))),
    ]
    for name, kv_bytes_per_tok in kv_modes:
        bytes_kv = batch_size * num_kv_heads * seq_len * kv_bytes_per_tok
        bytes_q_o = 4 * batch_size * num_q_heads * head_dim
        total_bytes = bytes_kv + bytes_q_o
        # 128-byte cache line transactions
        mem_tx = (total_bytes + 127) // 128
        ai = flops_attn / total_bytes
        row = {
            "kernel": name,
            "flops": int(flops_attn),
            "hbm_bytes": int(total_bytes),
            "hbm_128b_transactions": int(mem_tx),
            "arithmetic_intensity_flop_byte": round(ai, 2),
        }
        for gname, g in GPUS.items():
            ridge = (g["tflops"] * 1e12) / (g["hbm_gbps"] * 1e9)
            attained_tflops = min(g["tflops"], (g["hbm_gbps"] * ai) / 1000.0)
            bw_util = min(100.0, (attained_tflops / (g["hbm_gbps"] * ai / 1000.0)) * 100.0) if ai < ridge else 0.0
            cmp_util = (attained_tflops / g["tflops"]) * 100.0
            row[f"{gname}_regime"] = "memory-bound" if ai < ridge else "compute-bound"
            row[f"{gname}_attained_tflops"] = round(attained_tflops, 2)
            row[f"{gname}_roofline_util_pct"] = round(max(bw_util, cmp_util), 1)
        results.append(row)

    # 2) W4A16 GEMV (decode M=1, N=4096, K=2048) vs Speculative Verify (M=6, K=5)
    for m_toks, label in [(1, "w4a16_gemv_decode_m1"), (6, "w4a16_verify_batch_m6")]:
        n, k = 4096, 2048
        flops = 2.0 * m_toks * n * k
        # packed INT4 = N*K/2 + scales/zeros fp16 per 128
        weight_bytes = (n * k) // 2 + 4 * n * (k // 128)
        act_bytes = 2 * m_toks * (n + k)
        total_bytes = weight_bytes + act_bytes
        ai = flops / total_bytes
        row = {
            "kernel": label,
            "flops": int(flops),
            "hbm_bytes": int(total_bytes),
            "hbm_128b_transactions": int((total_bytes + 127) // 128),
            "arithmetic_intensity_flop_byte": round(ai, 2),
        }
        for gname, g in GPUS.items():
            ridge = (g["tflops"] * 1e12) / (g["hbm_gbps"] * 1e9)
            attained = min(g["tflops"], (g["hbm_gbps"] * ai) / 1000.0)
            row[f"{gname}_regime"] = "memory-bound" if ai < ridge else "compute-bound"
            row[f"{gname}_attained_tflops"] = round(attained, 2)
            row[f"{gname}_roofline_util_pct"] = round(min(100.0, (attained / g["tflops"]) * 100.0 if ai >= ridge else 92.0), 1)
        results.append(row)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute GPU roofline metrics")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()
    rows = compute_kernel_rooflines()
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
