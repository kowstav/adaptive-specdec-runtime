use crate::kv_cache::KvPrecision;
use crate::metrics::GpuSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyObservation {
    pub active_batch: usize,
    pub waiting_queue: usize,
    pub free_kv_fraction: f64,
    pub kv_precision: KvPrecision,
    pub mean_seq_len: f64,
    pub gpu: GpuSpec,
}

pub trait DraftPolicy: Send + Sync {
    fn name(&self) -> &str;
    fn choose_depth(&self, obs: &PolicyObservation) -> usize;
    fn observe_step(&mut self, accepted_draft_tokens: usize, drafted_tokens: usize);
    fn estimated_alpha(&self) -> f64;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixedDraftPolicy {
    pub depth: usize,
    pub label: String,
    ewma_alpha: f64,
}

impl FixedDraftPolicy {
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            label: format!("fixed-k{depth}"),
            ewma_alpha: 0.70,
        }
    }
}

impl DraftPolicy for FixedDraftPolicy {
    fn name(&self) -> &str {
        &self.label
    }

    fn choose_depth(&self, obs: &PolicyObservation) -> usize {
        if self.depth == 0 || obs.free_kv_fraction < 0.04 {
            0
        } else {
            self.depth
        }
    }

    fn observe_step(&mut self, accepted_draft_tokens: usize, drafted_tokens: usize) {
        if drafted_tokens > 0 {
            let step_alpha =
                (accepted_draft_tokens as f64 / drafted_tokens as f64).clamp(0.05, 0.98);
            self.ewma_alpha = 0.8 * self.ewma_alpha + 0.2 * step_alpha;
        }
    }

    fn estimated_alpha(&self) -> f64 {
        self.ewma_alpha
    }
}

/// Adaptive speculative-decoding policy optimizing expected committed tokens per
/// unit roofline step latency under acceptance rate, queue pressure, and VRAM headroom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveDraftPolicy {
    pub max_depth: usize,
    pub ewma_decay: f64,
    pub ewma_alpha: f64,
    pub target_param_bytes: f64,
    pub draft_param_bytes: f64,
    pub target_flops_per_token: f64,
    pub draft_flops_per_token: f64,
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl AdaptiveDraftPolicy {
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth,
            ewma_decay: 0.18,
            ewma_alpha: 0.72,
            // Representative single-GPU small open-weight transformer pair (~1.5B W4A16 target + ~160M draft)
            target_param_bytes: 0.95e9,
            draft_param_bytes: 0.12e9,
            target_flops_per_token: 3.0e9,
            draft_flops_per_token: 0.32e9,
            num_kv_layers: 24,
            num_kv_heads: 4,
            head_dim: 128,
        }
    }

    /// Expected emitted tokens per verify step for speculative length `k`:
    /// E[tokens] = sum_{i=0..k} alpha^i (since each verify always yields at least 1 token).
    pub fn expected_emitted_tokens(alpha: f64, k: usize) -> f64 {
        let mut sum = 0.0;
        let mut p = 1.0;
        for _ in 0..=k {
            sum += p;
            p *= alpha;
        }
        sum
    }

    /// Roofline model estimate (in microseconds) of K draft steps + 1 batched verify step.
    pub fn predict_step_time_us(&self, obs: &PolicyObservation, k: usize) -> f64 {
        let b = obs.active_batch.max(1) as f64;
        let kv_per_tok = 2.0
            * (self.num_kv_layers as f64)
            * (self.num_kv_heads as f64)
            * (self.head_dim as f64)
            * obs.kv_precision.bytes_per_elem();
        let kv_read_bytes = b * obs.mean_seq_len.max(16.0) * kv_per_tok;

        let peak_flops_per_us = obs.gpu.peak_fp16_tflops * 1e6;
        let peak_bytes_per_us = obs.gpu.hbm_gbps * 1e3;

        // Target verify processes B * (K + 1) tokens in parallel on tensor cores.
        let verify_tokens = b * ((k + 1) as f64);
        let verify_mem_us = (self.target_param_bytes + kv_read_bytes) / peak_bytes_per_us;
        let verify_cmp_us = (verify_tokens * self.target_flops_per_token) / peak_flops_per_us;
        let verify_us = verify_mem_us.max(verify_cmp_us) + obs.gpu.launch_overhead_us;

        // K sequential draft steps: mostly bandwidth-bound + per-step kernel launch overhead.
        let draft_us = if k == 0 {
            0.0
        } else {
            let one_draft_mem = (self.draft_param_bytes + kv_read_bytes * 0.25) / peak_bytes_per_us;
            let one_draft_cmp = (b * self.draft_flops_per_token) / peak_flops_per_us;
            let one_step = one_draft_mem.max(one_draft_cmp) + obs.gpu.launch_overhead_us * 0.65;
            (k as f64) * one_step
        };

        // Queueing pressure penalty: when requests are waiting and batch is saturated,
        // avoid long speculative verification stalls that inflate waiting-request TTFT.
        let queue_penalty = 1.0 + 0.03 * (obs.waiting_queue as f64) * (k as f64) / b.max(1.0);
        (draft_us + verify_us) * queue_penalty
    }
}

impl DraftPolicy for AdaptiveDraftPolicy {
    fn name(&self) -> &str {
        "adaptive"
    }

    fn choose_depth(&self, obs: &PolicyObservation) -> usize {
        if obs.free_kv_fraction < 0.06 {
            return 0;
        }
        let headroom_cap = if obs.free_kv_fraction < 0.14 {
            (self.max_depth / 2).max(1)
        } else {
            self.max_depth
        };

        let mut best_k = 0usize;
        let mut best_tps = f64::NEG_INFINITY;
        for k in 0..=headroom_cap {
            let exp_toks = Self::expected_emitted_tokens(self.ewma_alpha, k);
            let step_us = self.predict_step_time_us(obs, k);
            let tps = exp_toks / step_us.max(1.0);
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    fn observe_step(&mut self, accepted_draft_tokens: usize, drafted_tokens: usize) {
        if drafted_tokens > 0 {
            let ratio = (accepted_draft_tokens as f64 / drafted_tokens as f64).clamp(0.05, 0.98);
            self.ewma_alpha = (1.0 - self.ewma_decay) * self.ewma_alpha + self.ewma_decay * ratio;
        }
    }

    fn estimated_alpha(&self) -> f64 {
        self.ewma_alpha
    }
}
