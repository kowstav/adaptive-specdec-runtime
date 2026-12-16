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

---

## 4. Live NVIDIA Tesla T4 (`sm_75`) CUDA C++ Hardware Verification & Telemetry

Measured live on Google Colab **NVIDIA Tesla T4** (`15,360 MiB GDDR6`, `40 SMs`, `CC 7.5`, `320.06 GB/s` theoretical peak memory bandwidth, `CUDA 13.0 V13.0.88`, `PyTorch 2.14.1+cu130`, `Triton 3.8.0`) via `./build-cuda/specdec_cuda_bench` (raw JSON in [`docs/gpu_benchmark_results.json`](gpu_benchmark_results.json)).

### Compiler Resource & Driver Occupancy (`nvcc 13.0 sm_75`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`)

| Kernel (`256` threads = `8` warps/CTA) | Regs/Thr | Shared Mem (B) | Stack / Spills | Driver Active Blocks/SM | Driver Warp Occupancy |
|---|---:|---:|---:|---:|---:|
| `fused_w4a16_gemv_kernel<128>` | 48 | 0 | 0B / 0s+0l | 4 | **100.0%** (`32/32`) |
| `fused_paged_attn_dequant_int4_kernel<64>` | 46 | 2636 | 0B / 0s+0l | 4 | **100.0%** (`32/32`) |
| `fused_paged_attn_dequant_int4_kernel<128>` | 55 | 5196 | 0B / 0s+0l | 4 | **100.0%** (`32/32`) |
| `fused_paged_attn_dequant_int8_kernel<64>` | 46 | 2636 | 0B / 0s+0l | 4 | **100.0%** (`32/32`) |
| `fused_paged_attn_dequant_int8_kernel<128>` | 53 | 5196 | 0B / 0s+0l | 4 | **100.0%** (`32/32`) |
| `speculative_verify_kernel` | 64 | 68 | 0B / 0s+0l | 4 | **100.0%** (`32/32`) |

### Native CUDA C++ Hardware Parity & CUDA-Event Latency (`specdec_cuda_bench`)

| Kernel & Shape | Hardware Max Abs Error vs C++20 Ref | Mean Latency (µs) | Achieved HBM BW (GB/s) | % of T4 Peak (`320.06 GB/s`) |
|---|---:|---:|---:|---:|
| `paged_attn_int4` (`d=64`, `b=2, qh=8, kvh=2, seq=48`) | `0.000099` (`PASS`) | — | — | — |
| `paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=128`) | `0.000074` (`PASS`) | `80.36` | `21.20` | `6.6%` |
| `paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=512`) | — | `344.83` | `18.63` | `5.8%` |
| `paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=1024`) | — | `640.17` | `19.86` | `6.2%` |
| `paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=2048`) | — | `994.60` | `25.43` | `7.9%` |
| `paged_attn_int8` (`b=8, qh=32, kvh=8, d=128, seq=48/512`) | `0.000068` (`PASS`) | `241.17` | `39.67` | `12.4%` |
| `paged_attn_int8` (`b=8, qh=32, kvh=8, d=128, seq=2048`) | — | `1044.77` | `36.26` | `11.3%` |
| `w4a16_gemv<128>` (`N=4096, K=4096`) | `0.003965` (`PASS`) | **`45.00`** | **`198.42`** | **`62.0%`** |
| `w4a16_gemv<128>` (`N=11008, K=4096`) | — | **`118.85`** | **`201.81`** | **`63.1%`** |
| `speculative_verify` (`b=16, K=6, V=32000`, greedy) | `exact` (`PASS`) | **`16.53`** | — | — |
| `speculative_verify` (`b=16, K=6, V=32000`, stochastic) | `exact` (`PASS`) | `2505.53` | — | — |

## 5. Live Nsight (`ncu`/`nsys`), CUDA Graph Launch & `torch.profiler` Telemetry

- **Nsight Compute (`ncu --launch-count 12`) hardware counters on Tesla T4**:
  For the `fused_paged_attn_dequant_int4_kernel<64>` parity launch (`(8, 2, 1)` grid = `16` blocks on `40` SMs), hardware PMU counters measured:
  - `dram__bytes.sum`: `59.74–63.71 KB` (`~61.2 KB` across steady launches)
  - `lts__t_sectors_op_read.sum`: `6,210–6,271` sectors (`L2` read transactions)
  - `smsp__inst_executed.sum`: `116,704` instructions
  - `sm__warps_active.avg.pct_of_peak_sustained_active`: `24.74–24.75%` (limited purely by the `16`-block parity grid on `40` SMs, vs `100.0%` resident warp capacity when the grid saturates all `40` SMs as in `w4a16_gemv`).
- **Nsight Systems (`nsys`) CUDA API & Eager vs. CUDA Graph Launch Overhead (`1000` launches of `w4a16_gemv<128>`)**:
  - `nsys cuda_api_sum`: `cudaLaunchKernel` averaged `5.53 µs` across `3,462` launches (`median 5.45 µs`); `cudaGraphLaunch` averaged `13.01 µs` across `110` 16-kernel graph replays.
  - Amortized per-kernel host launch latency dropped **5.59x** under CUDA Graph capture: **`2.67 µs` eager CPU dispatch** (`55.94 µs` GPU wall) vs **`0.48 µs` CUDA Graph CPU dispatch** (`57.71 µs` amortized GPU).
- **`torch.profiler` on live `Qwen/Qwen2.5-1.5B + Qwen/Qwen2.5-0.5B` adaptive decode (`32` tokens, eager Python HF on T4)**:
  - `Self CPU time total`: **`1.999 s`** vs `Self CUDA time total`: **`461.837 ms`** (`76.9%` of wall time spent in host ATen dispatch across `6,815` `aten::linear`, `8,907` `aten::mul`, and `4,802` `aten::copy_` calls, quantifying why CUDA Graph capture / C++ scheduling eliminates the Python launch bottleneck).

## 6. Live Triton `@triton.jit` GPU MODE Parity & Speedup vs. Unfused PyTorch (`Tesla T4`)

Executed via `gpu_mode_submission/eval_harness.py --cuda-bench` and custom CUDA-event sweep on T4 (`triton 3.8.0`):
- **GPU MODE Harness**: `paged_attn_int4_err=7.45e-08`, `w4a16_gemv_err=7.63e-06` (**PASS**, 50x CUDA eval = `172.11 ms`).

| Triton Kernel & Shape | Max Abs Err vs FP32 Ref | Triton Latency (µs) | Unfused PyTorch (µs) | Speedup vs Unfused | Achieved HBM BW (GB/s) |
|---|---:|---:|---:|---:|---:|
| `_fused_paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=128`) | `3.05e-05` | `162.53` | `3788.32` | **23.31x** | `10.48` |
| `_fused_paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=512`) | `1.53e-05` | `706.31` | `5042.30` | **7.14x** | `9.09` |
| `_fused_paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=1024`) | `1.51e-05` | `1065.66` | `7825.69` | **7.34x** | `11.93` |
| `_fused_paged_attn_int4` (`b=8, qh=32, kvh=8, d=128, seq=2048`) | `1.29e-05` | `2033.00` | `14845.19` | **7.30x** | `12.44` |
| `_fused_w4a16_gemv` (`N=4096, K=4096, g=128`) | `3.90e-03` | `152.99` | `4359.45` | **28.50x** | `58.37` |
| `_fused_w4a16_gemv` (`N=11008, K=4096, g=128`) | `3.90e-03` | `504.45` | `11686.67` | **23.17x** | `47.54` |

*(Comparing Sections 4 and 6: our custom hand-tuned CUDA C++ kernels run **2.0x faster** than Triton on `paged_attn_int4` at `seq=128`/`2048` and **3.4–4.2x faster** on `w4a16_gemv`, reaching **63.1% of T4 peak HBM bandwidth**.)*
