# Adaptive Speculative-Decoding Inference Runtime

A single-GPU speculative-decoding inference runtime combining **CUDA C++20 kernels**, **Triton / PyTorch open-weight execution**, a **Rust continuous-batching scheduler & paged KV manager** (bridged over a C ABI), **real `nvcc`/`ptxas`/`cuobjdump` kernel & roofline profiling**, a **GPU MODE kernel submission**, and an **upstream vLLM/FlashInfer RFC patch**.

## Components

| Component | Path | Purpose |
|---|---|---|
| C++20 & CUDA Kernels | [`cpp/`](cpp/include/specdec/c_api.h) | Fused Paged GQA Attention (`INT4`/`INT8` KV dequant), Fused `W4A16` decode GEMV, and parallel lossless speculative verification (`sm_80`/`sm_89`/`sm_90`) + C++20 C ABI |
| Rust Runtime & Scheduler | [`crates/specdec-core`](crates/specdec-core/src/lib.rs) | `PagedKvManager` (with O(1) draft rollback & non-aliasing checks), `AdaptiveDraftPolicy`, `ContinuousBatchScheduler`, metrics/cost engine, C++ FFI bridge |
| Benchmark CLI | [`crates/specdec-cli`](crates/specdec-cli/src/main.rs) | Adaptive vs. fixed-$K$ ($K \in \{0,2,4,8\}$) matrix across concurrencies (`1..64`) × seq lengths (`128..2048`) on A100/H100/L4 |
| PyTorch + Triton Decoder | [`python/specdec_py/`](python/specdec_py/model_runner.py) | Triton `@triton.jit` fused kernels + Open-weight HuggingFace causal LM decoder (`EleutherAI/pythia-70m` + `EleutherAI/pythia-14m`) + OpenAI HTTP server |
| Profiling & Roofline | [`profiling/`](profiling/analyze_ptxas.py) | `nvcc -Xptxas=-v` & `cuobjdump --dump-sass` analyzer, A100/H100/L4 roofline model, and turnkey `ncu` / `nsys` scripts |
| GPU MODE & Upstream Patch | [`gpu_mode_submission/`](gpu_mode_submission/submission.py), [`patches/`](patches/vllm_adaptive_specdec_rfc.patch) | Competitive `custom_kernel(data)` submission + vLLM/FlashInfer adaptive speculation RFC patch |

## Quickstart

```bash
# Build & test C++20 reference engine + C ABI
cmake -B build/cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build/cpp -j
ctest --test-dir build/cpp --output-on-failure

# Run Rust tests (including C++ FFI parity) & serving benchmark
SPECDEC_LIB_DIR=$PWD/build/cpp cargo test --workspace --release --features specdec-core/cpp-ffi
cargo run --release -p specdec-cli -- bench --output serving-benchmark.md --json serving-benchmark.json

# Run PyTorch / Triton & open-weight parity suite
PYTHONPATH=python pytest -v python/tests/
python3 benchmarks/run_parity_and_bench.py --out-md parity-report.md --out-json parity-report.json
```
