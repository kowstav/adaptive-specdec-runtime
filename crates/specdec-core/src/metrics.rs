use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSpec {
    pub name: String,
    pub peak_fp16_tflops: f64,
    pub hbm_gbps: f64,
    pub vram_gb: f64,
    pub hourly_cost_usd: f64,
    pub launch_overhead_us: f64,
}

impl GpuSpec {
    pub fn a100_80gb() -> Self {
        Self {
            name: "NVIDIA A100-SXM4-80GB".to_string(),
            peak_fp16_tflops: 312.0,
            hbm_gbps: 2039.0,
            vram_gb: 80.0,
            hourly_cost_usd: 1.89,
            launch_overhead_us: 8.0,
        }
    }

    pub fn h100_80gb() -> Self {
        Self {
            name: "NVIDIA H100-SXM5-80GB".to_string(),
            peak_fp16_tflops: 989.0,
            hbm_gbps: 3350.0,
            vram_gb: 80.0,
            hourly_cost_usd: 3.29,
            launch_overhead_us: 6.0,
        }
    }

    pub fn l4_24gb() -> Self {
        Self {
            name: "NVIDIA L4-24GB".to_string(),
            peak_fp16_tflops: 121.0,
            hbm_gbps: 300.0,
            vram_gb: 24.0,
            hourly_cost_usd: 0.79,
            launch_overhead_us: 9.0,
        }
    }

    pub fn cost_per_1m_tokens(&self, output_tokens_per_sec: f64) -> f64 {
        if output_tokens_per_sec <= 0.0 {
            return f64::INFINITY;
        }
        let tokens_per_hour = output_tokens_per_sec * 3600.0;
        (self.hourly_cost_usd / tokens_per_hour) * 1_000_000.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsSummary {
    pub policy_name: String,
    pub gpu_name: String,
    pub kv_precision: String,
    pub concurrency: usize,
    pub seq_len: usize,
    pub num_requests: usize,
    pub total_output_tokens: usize,
    pub total_time_s: f64,
    pub tokens_per_sec: f64,
    pub ttft_mean_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub tpot_mean_ms: f64,
    pub tpot_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub e2e_p95_ms: f64,
    pub goodput_req_per_sec: f64,
    pub sla_compliance_pct: f64,
    pub peak_kv_vram_gb: f64,
    pub peak_total_vram_gb: f64,
    pub cost_per_1m_tokens_usd: f64,
    pub mean_draft_depth: f64,
    pub empirical_accept_rate: f64,
    pub preemptions: usize,
    pub rolled_back_blocks: usize,
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}
