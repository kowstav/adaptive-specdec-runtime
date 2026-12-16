# GPU MODE Kernel Submission Notes

## Target Kernel & Design (`submission.py`)
Implements `custom_kernel(data)` covering two coupled decode-stage bandwidth bottlenecks in single-GPU speculative decoding:
1. **`paged_attn_int4` (`cpp/src/kernels/paged_kv_attention.cu` + `python/specdec_py/triton_kernels/fused_paged_attn_dequant.py`)**:
   - Single-pass FlashDecoding online softmax over non-contiguous KV pages (`block_size=16`, `head_dim ∈ {64, 128}`).
   - Packed asymmetric INT4 KV storage (`2` values per `uint8` byte, group-16 FP16 scales/zeros) reduces KV HBM reads by **2.67x** vs. FP16 (`0.75 B/elem` vs `2.0 B/elem`) while eliminating an external dequantize kernel launch and DRAM round-trip.
   - Explicitly bounded (`__launch_bounds__(256, 4)`) with register-held `q_reg` and `__shfl_xor_sync` warp reductions for zero local-memory register spills.
2. **`w4a16_gemv` (`cpp/src/kernels/fused_w4a16_gemv.cu` + `python/specdec_py/triton_kernels/fused_w4a16_gemv.py`)**:
   - 8x INT4 nibbles packed per `uint32_t` with vectorized `half2` activation loads and warp-parallel K reduction.

## Local Verification Command
```bash
python3 gpu_mode_submission/eval_harness.py --cpu-verify
python3 gpu_mode_submission/eval_harness.py --cuda-bench  # On CUDA GPU runner
```
