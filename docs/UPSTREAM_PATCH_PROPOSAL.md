# Upstream Patch Proposal: Adaptive Roofline & Queue-Aware Speculative Depth for vLLM / FlashInfer

## Problem Statement
Upstream vLLM currently gates speculative decoding using a binary static threshold (`speculative_disable_by_batch_size`) and a fixed `num_speculative_tokens = K`. That policy suffers from two failure modes in single-GPU serving:
1. **Low-acceptance thrashing**: When user traffic shifts from high-$\alpha$ code/structured prompts ($\alpha \approx 0.85$) to creative or OOD prompts ($\alpha \approx 0.30$), fixed $K=8$ wastes draft forward passes and inflates TPOT.
2. **Batch/queue saturation & VRAM cliffs**: As active concurrency climbs past the roofline ridge point or waiting queue depth rises, verifying $B \cdot (K + 1)$ tokens transitions from memory-bandwidth-bound to compute-bound while tentative KV block reservations risk preemptions.

## Proposed Patch ([`patches/vllm_adaptive_specdec_rfc.patch`](../patches/vllm_adaptive_specdec_rfc.patch))
1. **`SpeculativeConfig.adaptive_speculation`**: Opt-in flag enabling per-step dynamic depth selection bounded by `[0, num_speculative_tokens]`.
2. **`SpecDecodeWorker.select_adaptive_speculative_tokens(...)`**:
   - Tracks online EWMA acceptance rate $\hat{\alpha}$ (`decay = 0.20`).
   - Maximizes expected committed tokens per step latency $\frac{\sum_{i=0}^K \hat{\alpha}^i}{T_{\text{draft}}(B, K) + T_{\text{verify}}(B, K, L_{\text{seq}})}$ penalized by queueing pressure (`waiting_queue_len / B`).
   - Halves depth cap below `14%` free KV blocks and disables drafting (`K = 0`) below `6%` free KV blocks to eliminate draft-induced preemption churn.
3. **Target Verification Preservation**: Unchanged — target verification (`FlashInfer` / `PagedAttention` + rejection sampler) still operates on exact target distributions for $K^*$ draft tokens, guaranteeing identical sampling semantics.
