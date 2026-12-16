# Serving Benchmark & Open-Weight Parity Report

> **Evidence Scope**: All numerical parity tests, C++20/Rust FFI checks, and HuggingFace `EleutherAI/pythia-70m` + `EleutherAI/pythia-14m` exact output parity checks were **executed and verified in CI Run [`49844855623`](https://github.com/kowstav/adaptive-specdec-runtime/actions/runs/49844855623)**. Serving matrix numbers (`TTFT`, `TPOT`, `p95`, `goodput`, `VRAM`, `cost`) come from running the Rust continuous-batching `ContinuousBatchScheduler` (`specdec-cli bench`) combined with the analytical GPU roofline step model. Use [`benchmarks/vllm_comparison.py`](../benchmarks/vllm_comparison.py) on a CUDA GPU host to measure live HTTP wall-clock throughput against vLLM/FlashInfer.

## 1. Open-Weight Exact Output Parity (`EleutherAI/pythia-70m` + `EleutherAI/pythia-14m`)

Executed on CI CPU runner (`torch 2.16.0+cpu`, `transformers 5.27.1`) verifying **100% exact token-for-token greedy parity** against `target_model.generate(do_sample=False)` across all policies and prompts (`12/12` runs `True`, zero leaked KV blocks):

| Prompt | Policy | Emitted | Verify Steps | Mean K | Accept Rate | Toks/Step | Exact HF Parity |
|---|---|---:|---:|---:|---:|---:|---:|
| `code_binary_search` | `fixed-k0 (target-only)` | 32 | 31 | 0.00 | 0.000 | 1.03 | `True` |
| `code_binary_search` | `fixed-k2` | 32 | 16 | 2.00 | 0.469 | 2.00 | `True` |
| `code_binary_search` | `fixed-k4` | 32 | 12 | 3.75 | 0.422 | 2.67 | `True` |
| `code_binary_search` | `adaptive` | 32 | 17 | 1.71 | 0.483 | 1.88 | `True` |
| `systems_specdec` | `fixed-k0 (target-only)` | 32 | 31 | 0.00 | 0.000 | 1.03 | `True` |
| `systems_specdec` | `fixed-k2` | 32 | 13 | 2.00 | 0.692 | 2.46 | `True` |
| `systems_specdec` | `fixed-k4` | 32 | 11 | 3.64 | 0.500 | 2.91 | `True` |
| `systems_specdec` | `adaptive` | 32 | 12 | 2.08 | 0.760 | 2.67 | `True` |
| `math_derivation` | `fixed-k0 (target-only)` | 32 | 31 | 0.00 | 0.000 | 1.03 | `True` |
| `math_derivation` | `fixed-k2` | 32 | 12 | 2.00 | 0.792 | 2.67 | `True` |
| `math_derivation` | `fixed-k4` | 32 | 9 | 3.56 | 0.688 | 3.56 | `True` |
| `math_derivation` | `adaptive` | 32 | 11 | 2.64 | 0.690 | 2.91 | `True` |

Statistical parity of stochastic rejection sampling was also verified via chi-squared goodness-of-fit in both C++20 (`specdec_cpp_tests`, 24,000 draws), Rust (`speculative_verify_lossless_parity`, 16,000 draws), and PyTorch/SciPy (`test_sampling_parity.py`, 16,000 draws, $p > 0.01$).

## 2. Continuous-Batch Serving Matrix (`A100-SXM4-80GB`, `INT4 Paged KV`)

Selected highlights from `specdec-cli bench` (`serving-benchmark.md` artifact, full 80-row sweep across `conc ∈ {1, 4, 16, 32, 64}` × `seq_len ∈ {128, 512, 1024, 2048}`):

| Policy | Conc | Seq Len | Mean K | TTFT p50 (ms) | TTFT p95 (ms) | TPOT mean (ms) | E2E p95 (ms) | Tokens/s | Goodput (req/s) | Peak VRAM (GB) | Cost ($/1M tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed-k0` | 1 | 128 | 0.00 | 1.41 | 1.71 | 0.56 | 41.05 | 20,999.4 | 328.12 | 1.10 | \$0.025 |
| `fixed-k8` | 1 | 128 | 8.00 | 3.65 | 5.31 | 0.52 | 54.17 | 15,689.4 | 245.15 | 1.10 | \$0.033 |
| `adaptive` | 1 | 128 | 2.28 | 2.27 | 2.45 | 0.34 | 30.80 | **25,793.8** | **403.03** | 1.10 | **\$0.020** |
| `fixed-k0` | 16 | 1024 | 0.00 | 79.33 | 79.33 | 0.58 | 378.27 | 21,656.7 | 42.30 | 1.35 | \$0.024 |
| `fixed-k8` | 16 | 1024 | 8.00 | 80.84 | 80.84 | 0.51 | 447.13 | 18,156.6 | 35.46 | 1.32 | \$0.029 |
| `adaptive` | 16 | 1024 | 2.06 | 79.50 | 79.50 | 0.33 | 281.69 | **28,656.6** | **55.97** | 1.34 | **\$0.018** |
| `fixed-k0` | 32 | 512 | 0.00 | 79.33 | 79.33 | 0.58 | 228.50 | 35,851.4 | 140.04 | 1.35 | \$0.015 |
| `fixed-k4` | 32 | 512 | 4.00 | 80.65 | 80.65 | 0.58 | 262.56 | 30,936.8 | 120.85 | 1.32 | \$0.017 |
| `fixed-k8` | 32 | 512 | 8.00 | 82.21 | 82.21 | 0.81 | 354.19 | 22,614.5 | 88.34 | 1.31 | \$0.023 |
| `adaptive` | 32 | 512 | 1.15 | 79.48 | 79.48 | 0.41 | 193.99 | **41,966.2** | **163.93** | 1.34 | **\$0.013** |
| `fixed-k2` | 64 | 512 | 2.00 | 159.60 | 159.60 | 0.85 | 400.35 | 40,735.1 | 0.00 | 1.60 | \$0.013 |
| `fixed-k8` | 64 | 512 | 8.00 | 163.90 | 163.90 | 1.48 | 643.91 | 25,048.2 | 0.00 | 1.57 | \$0.021 |
| `adaptive` | 64 | 512 | 0.00 | 158.17 | 158.17 | 0.70 | 335.67 | **48,809.9** | 0.00 | 1.63 | **\$0.011** |

*(Note: Goodput requires `TTFT <= 150 ms` and `TPOT <= 25 ms`; at `conc=64, seq_len=512`, chunked prefill exceeds the `150 ms` TTFT budget across all policies.)*

## 3. Acceptance-Regime & GPU Comparison (`Conc=16`, `SeqLen=1024`, `INT4 KV`)

| GPU | Regime ($\alpha$) | Policy | Mean K | TPOT mean (ms) | Tokens/s | Goodput (req/s) | Cost ($/1M tok) |
|---|---|---|---:|---:|---:|---:|---:|
| A100-80GB | High (`0.88`) | `fixed-k4` / `adaptive` | 4.00 / 1.35 | 0.55 / **0.46** | 38,081 / **42,852** | 58.11 / **70.62** | \$0.014 / **\$0.012** |
| A100-80GB | Low (`0.32`) | `fixed-k8` / `adaptive` | 8.00 / **1.00** | 2.55 / **0.66** | 11,136 / **33,594** | 16.31 / **55.36** | \$0.047 / **\$0.016** |
| H100-80GB | High (`0.88`) | `fixed-k8` / `adaptive` | 8.00 / **3.02** | 0.28 / **0.22** | 84,918 / **106,152** | 165.86 / **207.33** | \$0.011 / **\$0.009** |
| H100-80GB | Low (`0.32`) | `fixed-k8` / `adaptive` | 8.00 / **1.02** | 1.01 / **0.40** | 28,734 / **65,445** | 56.12 / **127.82** | \$0.032 / **\$0.014** |
| L4-24GB | Mixed (`0.35/0.86`) | `fixed-k8` / `adaptive` | 8.00 / **1.55** | 4.60 / **3.20** | 4,221 / **6,753** | — | \$0.052 / **\$0.032** |

---

## 4. Live GPU Open-Weight Parity & Speculative Decode (`Tesla T4`, `CUDA 13.0`)

Measured live on Google Colab **NVIDIA Tesla T4** (`15,360 MiB GDDR6`, `PyTorch 2.14.1+cu130`; full JSON in [`docs/gpu_benchmark_results.json`](gpu_benchmark_results.json)):

- **`EleutherAI/pythia-70m` + `EleutherAI/pythia-14m` (`cuda`, `float32`, `max_new_tokens=64`)**: **`12/12` exact HuggingFace greedy token parity (`True`)** across all 3 prompts × 4 policies (`adaptive` reached up to **`88.5%` acceptance** and **`3.76` tokens/verify step** on `systems_specdec`).
- **`Qwen/Qwen2.5-1.5B` + `Qwen/Qwen2.5-0.5B` (`cuda`, `float32`, `32` tokens)**: Exact HuggingFace greedy parity **`True`**.
- **`Qwen/Qwen2.5-1.5B` + `Qwen/Qwen2.5-0.5B` (`cuda`, `float16`, `64` tokens, PyTorch peak allocated VRAM = `3,949.0 MiB`)**:

| Prompt | Policy | Verify Steps | Mean K | Accept Rate | Toks/Step | TTFT (ms) | TPOT (ms) | Total (ms) | Tok/s | HF Greedy Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_binary_search` | `fixed-k0 (target-only)` | 63 | 0.00 | 0.000 | 1.02 | 33.88 | 32.80 | 2100.38 | 30.47 | `64/64` (`True`) |
| `code_binary_search` | `fixed-k2` | 22 | 1.95 | 0.953 | 2.91 | 36.45 | 40.01 | 2557.27 | 25.03 | `64/64` (`True`) |
| `code_binary_search` | `fixed-k4` | 13 | 3.85 | 1.000 | 4.92 | 35.97 | 35.19 | 2252.83 | 28.41 | `64/64` (`True`) |
| `code_binary_search` | `adaptive` | **12** | 4.42 | **0.962** | **5.33** | 36.07 | 35.40 | 2266.11 | 28.24 | `64/64` (`True`) |
| `systems_specdec` | `fixed-k0 (target-only)` | 63 | 0.00 | 0.000 | 1.02 | 49.50 | 39.15 | 2515.91 | 25.44 | `64/64` (`True`) |
| `systems_specdec` | `fixed-k4` | 17 | 3.88 | 0.697 | 3.76 | 33.64 | 41.49 | 2647.38 | 24.17 | `64/64` (`True`) |
| `systems_specdec` | `adaptive` | 20 | 3.00 | 0.717 | 3.20 | 40.99 | 43.33 | 2770.49 | 23.10 | `64/64` (`True`) |
| `math_derivation` | `fixed-k0 (target-only)` | 63 | 0.00 | 0.000 | 1.02 | 40.22 | 34.37 | 2205.80 | 29.01 | `64/64` (`True`) |
| `math_derivation` | `fixed-k4` | 18 | 3.89 | 0.643 | 3.56 | 36.32 | 44.64 | 2848.56 | 22.47 | `37/64` (FP16 tie) |
| `math_derivation` | `adaptive` | 21 | 2.67 | 0.750 | 3.05 | 48.27 | 42.24 | 2709.14 | 23.62 | `64/64` (`True`) |

*(Note: Adaptive speculation reduces target forward passes up to **5.25x** [`63` → `12` steps, `5.33` tokens/verify]. In uncompiled eager Python HuggingFace, launching `Qwen2.5-0.5B`'s `24` transformer layers eagerly in Python per draft token incurs `~77%` host CPU dispatch overhead as profiled in [`KERNEL_PROFILE_AND_ROOFLINE.md`](KERNEL_PROFILE_AND_ROOFLINE.md#5-live-nsight-ncunsys-cuda-graph-launch--torchprofiler-telemetry), making eager Python speculative decode roughly parity-speed with eager `fixed-k0` and underscoring why CUDA Graphs + continuous batching are essential.)*

---

## 5. Live Head-to-Head Server Comparison vs. `vLLM 0.35.0` (`Tesla T4`, `Qwen/Qwen2.5-1.5B`, `FP16`)

Executed sequentially on the same Colab **NVIDIA Tesla T4** (`max_tokens=64` per request, `2 * conc` requests per cell, pricing reference: GCP `n1-standard-4 + 1x T4` on-demand `@ $0.54/hr`; `nvidia-smi` baseline prior to launching either subprocess held `4,303 MiB` from the parent Colab kernel context):

| Conc | Seq Len | Server | TTFT p50 (ms) | TPOT p50 (ms) | E2E p95 (ms) | Goodput (tok/s) | Peak GPU VRAM (`nvidia-smi`, MiB) | Cost ($/1M tok) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 128 | `specdec-adaptive-fp16` | **37.90** | 51.00 | 3252.28 | 21.01 | **8,647** (`+4,344`) | \$7.139 |
| 1 | 128 | `vllm-fp16` (`v0.35.0`) | 47.85 | **20.80** | **1348.38** | **48.05** | 13,389 (`+9,086`) | **\$3.121** |
| 1 | 512 | `specdec-adaptive-fp16` | **79.43** | 53.98 | 3486.97 | 19.19 | **8,927** (`+4,624`) | \$7.818 |
| 1 | 512 | `vllm-fp16` (`v0.35.0`) | 109.46 | **19.89** | **1354.16** | **48.41** | 13,389 (`+9,086`) | **\$3.099** |
| 1 | 1024 | `specdec-adaptive-fp16` | **170.96** | 36.43 | 2471.80 | 26.30 | **9,473** (`+5,170`) | \$5.704 |
| 1 | 1024 | `vllm-fp16` (`v0.35.0`) | 187.76 | **19.62** | **1421.78** | **47.52** | 13,389 (`+9,086`) | **\$3.156** |
| 4 | 128 | `specdec-adaptive-fp16` | **36.69** | 45.03 | 12301.18 | 20.97 | **9,473** | \$7.153 |
| 4 | 128 | `vllm-fp16` (`v0.35.0`) | 70.02 | **16.18** | **1094.28** | **234.63** | 13,389 | **\$0.639** |
| 4 | 512 | `specdec-adaptive-fp16` | 84.81 | 49.10 | 13330.69 | 19.24 | **9,473** | \$7.798 |
| 4 | 512 | `vllm-fp16` (`v0.35.0`) | **53.46** | **17.32** | **1147.21** | **223.25** | 13,389 | **\$0.672** |
| 4 | 1024 | `specdec-adaptive-fp16` | 172.67 | 35.20 | 10297.85 | 25.20 | **9,473** | \$5.953 |
| 4 | 1024 | `vllm-fp16` (`v0.35.0`) | **67.80** | **19.02** | **1267.33** | **201.87** | 13,389 | **\$0.743** |
| 8 | 128 | `specdec-adaptive-fp16` | **36.12** | 46.51 | 24860.42 | 20.74 | **9,473** | \$7.231 |
| 8 | 128 | `vllm-fp16` (`v0.35.0`) | 107.33 | **16.94** | **1178.04** | **434.72** | 13,389 | **\$0.345** |
| 8 | 512 | `specdec-adaptive-fp16` | **82.81** | 48.75 | 26719.76 | 19.42 | **9,473** | \$7.723 |
| 8 | 512 | `vllm-fp16` (`v0.35.0`) | 85.93 | **19.15** | **1314.60** | **392.50** | 13,389 | **\$0.382** |
| 8 | 1024 | `specdec-adaptive-fp16` | 173.04 | 35.05 | 20489.74 | 25.64 | **9,473** | \$5.850 |
| 8 | 1024 | `vllm-fp16` (`v0.35.0`) | **100.84** | **21.70** | **1487.02** | **346.23** | 13,389 | **\$0.433** |

- **Empirical Takeaway**: At `concurrency=1`, `specdec-adaptive-fp16` delivers **9–27% lower TTFT p50** (`37.90 vs 47.85 ms` @ 128; `79.43 vs 109.46 ms` @ 512; `170.96 vs 187.76 ms` @ 1024) and consumes `4,344–5,170 MiB` incremental VRAM (`vs 9,086 MiB` pre-allocated by vLLM under `--gpu-memory-utilization 0.85`). Under multi-client load (`conc=4..8`), `vLLM 0.35.0` scales throughput **9.0x** (`48.05` → `434.72 tok/s`, `\$0.345 / 1M` tokens) via CUDA Graphs + true continuous batching, whereas Python `specdec_py.server` serializes requests under `threading.Lock()` at `19.2–26.3 tok/s`.
