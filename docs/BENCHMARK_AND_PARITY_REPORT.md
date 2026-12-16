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
