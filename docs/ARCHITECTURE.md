# Architecture: Adaptive Speculative-Decoding Inference Runtime

```
                   +------------------------------------------+
                   |  OpenAI HTTP Server (python/server.py)   |
                   |  POST /v1/completions, /health, /metrics |
                   +---------------------+--------------------+
                                         |
          +------------------------------+------------------------------+
          v                                                             v
+-----------------------------------+                     +----------------------------------+
| Continuous Batch Scheduler (Rust) |                     | Adaptive Draft Policy            |
| - Chunked prefill + decode batch  | <-----------------> | - EWMA alpha acceptance tracking |
| - PagedKvManager (block pool,     |                     | - Roofline step latency model    |
|   O(1) alloc & speculative        |                     | - Queueing + KV headroom damping |
|   rejected-token rollback)        |                     +----------------------------------+
| - TTFT/TPOT/p95/Goodput/Cost      |
+-----------------+-----------------+
                  |  C ABI (cpp/include/specdec/c_api.h -> specdec-core/src/ffi.rs)
                  v
+----------------------------------------------------------------------------------------+
| C++20 Engine + CUDA / Triton Kernels                                                   |
| 1. Fused Paged GQA Attention + INT4/INT8 KV Dequant (paged_kv_attention.cu / Triton)   |
| 2. Fused W4A16 Decode GEMV (8x INT4/word, half2)     (fused_w4a16_gemv.cu / Triton)    |
| 3. Lossless Speculative Rejection Verification       (speculative_verify.cu / Torch)   |
+----------------------------------------------------------------------------------------+
```

## Key Design Invariants
1. **Zero-Allocation Speculative Rollback**: `PagedKvManager` reserves candidate blocks up to `committed + K + 1` before verification and pops rejected trailing blocks back onto `free_blocks` in O(1), preserving `free_blocks + sum(req_blocks) == total_blocks` and zero aliasing across requests.
2. **Exact Target Sampling Equivalence**: Both greedy (`d[t] == argmax(p[t])`) and stochastic Leviathan/Chen rejection sampling ($\min(1, p/q)$ + residual $\text{norm}(\max(0, p - q))$) are implemented consistently across CUDA C++20 (`speculative_verify.cu`), C++20 reference (`cpu_reference.cpp`), Rust (`verify.rs`), and PyTorch (`sampling.py`).
3. **Roofline-Driven Adaptation**: When batch concurrency or waiting queue pressure pushes target verification toward compute saturation—or when acceptance $\hat{\alpha}$ drops or KV headroom falls—`AdaptiveDraftPolicy` reduces $K^*$ dynamically to avoid speculative thrashing and preemption cascades.
