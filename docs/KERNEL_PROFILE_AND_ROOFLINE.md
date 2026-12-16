# CUDA Kernel Resource, Occupancy, SASS & Roofline Report

> **Evidence Scope**: Kernel compilation, `-Xptxas=-v` resource counts, theoretical warp occupancy, and `cuobjdump --dump-sass` instruction counts were **directly measured in CI Run [`49844855623`](https://github.com/kowstav/adaptive-specdec-runtime/actions/runs/49844855623)** inside `nvidia/cuda:12.4.1-devel-ubuntu22.04` (`nvcc 12.4`). Roofline HBM transaction / TFLOP/s numbers below are analytical projections; live hardware counter capture scripts are provided in [`profiling/run_ncu.sh`](../profiling/run_ncu.sh) and [`profiling/run_nsys.sh`](../profiling/run_nsys.sh).

## 1. Compiler Resource & Theoretical Occupancy (`nvcc 12.4 -Xptxas=-v`)

Block size = `256` threads (`8` warps/CTA). **All 18 compiled kernel instances across `sm_80`, `sm_89`, and `sm_90` report `0 B` local stack and `0` register spills.**

| Kernel | Arch | Regs/Thr | Shared Mem (B) | Stack / Spills | Active Blocks/SM | Warps/SM | Theoretical Occupancy |
|---|---|---:|---:|---:|---:|---:|---:|
| `fused_paged_attn_dequant_int8<64>` | `sm_80` | 48 | 2632 | 0B / 0s+0l | 5 | 40/64 | **62.5%** |
| `fused_paged_attn_dequant_int8<128>` | `sm_80` | 56 | 5192 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_paged_attn_dequant_int4<64>` | `sm_80` | 49 | 2632 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_paged_attn_dequant_int4<128>` | `sm_80` | 54 | 5192 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_w4a16_gemv<128>` | `sm_80` | 46 | 0 | 0B / 0s+0l | 5 | 40/64 | **62.5%** |
| `speculative_verify_kernel` | `sm_80` | 64 | 68 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_paged_attn_dequant_int8<64>` | `sm_89` | 48 | 2632 | 0B / 0s+0l | 5 | 40/48 | **83.3%** |
| `fused_paged_attn_dequant_int8<128>` | `sm_89` | 56 | 5192 | 0B / 0s+0l | 4 | 32/48 | **66.7%** |
| `fused_paged_attn_dequant_int4<64>` | `sm_89` | 50 | 2632 | 0B / 0s+0l | 4 | 32/48 | **66.7%** |
| `fused_paged_attn_dequant_int4<128>` | `sm_89` | 48 | 5192 | 0B / 0s+0l | 5 | 40/48 | **83.3%** |
| `fused_w4a16_gemv<128>` | `sm_89` | 39 | 0 | 0B / 0s+0l | 6 | 48/48 | **100.0%** |
| `speculative_verify_kernel` | `sm_89` | 64 | 68 | 0B / 0s+0l | 4 | 32/48 | **66.7%** |
| `fused_paged_attn_dequant_int8<64>` | `sm_90` | 48 | 2632 | 0B / 0s+0l | 5 | 40/64 | **62.5%** |
| `fused_paged_attn_dequant_int8<128>` | `sm_90` | 62 | 5192 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_paged_attn_dequant_int4<64>` | `sm_90` | 56 | 2632 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_paged_attn_dequant_int4<128>` | `sm_90` | 56 | 5192 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |
| `fused_w4a16_gemv<128>` | `sm_90` | 39 | 0 | 0B / 0s+0l | 6 | 48/64 | **75.0%** |
| `speculative_verify_kernel` | `sm_90` | 64 | 68 | 0B / 0s+0l | 4 | 32/64 | **50.0%** |

## 2. Disassembled SASS Instruction Mix (`cuobjdump --dump-sass`)

| Binary | Total Insts | LDG | STG | LDS/STS | SHFL | FP/MUFU | BAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fused_w4a16_gemv_sm_80.sass` | 293 | 21 | 1 | 0 | 5 | 96 | 0 |
| `fused_w4a16_gemv_sm_89.sass` | 297 | 21 | 1 | 0 | 5 | 95 | 0 |
| `fused_w4a16_gemv_sm_90.sass` | 304 | 21 | 1 | 0 | 5 | 96 | 0 |
| `paged_kv_attention_sm_80.sass` | 5302 | 264 | 232 | 596 | 96 | 1060 | 20 |
| `paged_kv_attention_sm_89.sass` | 5214 | 264 | 232 | 596 | 96 | 1036 | 20 |
| `paged_kv_attention_sm_90.sass` | 5760 | 264 | 232 | 604 | 184 | 1125 | 20 |
| `speculative_verify_sm_80.sass` | 1529 | 134 | 13 | 39 | 25 | 79 | 7 |
| `speculative_verify_sm_89.sass` | 1529 | 134 | 13 | 39 | 25 | 79 | 7 |
| `speculative_verify_sm_90.sass` | 1595 | 134 | 13 | 64 | 25 | 79 | 7 |

## 3. Memory Transactions & Analytical GPU Roofline (`profiling/roofline_model.py`)

Shape for attention comparison: `batch=16`, `seq_len=1024`, `head_dim=128`, `num_q_heads=16`, `num_kv_heads=4` (`134,217,728` FLOPs). Shape for GEMV/verify: `N=4096, K=2048, group_size=128`.

| Kernel | HBM Bytes | 128B Transactions | Arithmetic Intensity (FLOP/B) | A100 Attained TFLOP/s | H100 Attained TFLOP/s | L4 Attained TFLOP/s | Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| `paged_attn_fp16` | 33,685,504 | 263,168 | 3.98 | 8.12 | 13.35 | 1.20 | memory-bound |
| `paged_attn_int8_fused` | 19,005,440 | 148,480 | 7.06 | 14.40 | 23.66 | 2.12 | memory-bound |
| `paged_attn_int4_fused` | 12,713,984 | 99,328 | 10.56 | 21.53 | 35.36 | 3.17 | memory-bound |
| `w4a16_gemv_decode_m1` | 4,468,736 | 34,912 | 3.75 | 7.66 | 12.58 | 1.13 | memory-bound |
| `w4a16_verify_batch_m6` | 4,530,176 | 35,392 | 22.22 | 45.31 | 74.44 | 6.67 | memory-bound |

- **KV bandwidth compression**: Fusing INT4 KV dequantization directly inside the paged attention pass reduces HBM bytes and 128-byte cache-line transactions by **2.65x** (`33.69 MB` → `12.71 MB`) while eliminating an external dequantization kernel launch (`~6–9 µs` per layer).
- **Speculative verify arithmetic intensity**: Batching $K+1 = 6$ target tokens in parallel raises W4A16 weight reuse arithmetic intensity **5.93x** (`3.75` → `22.22 FLOP/B`), explaining why speculative decoding stays faster than autoregressive decode at low/moderate batch sizes before saturating tensor cores at high concurrency.
