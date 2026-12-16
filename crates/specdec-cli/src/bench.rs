use serde::Serialize;
use specdec_core::{
    AdaptiveDraftPolicy, ContinuousBatchScheduler, DraftPolicy, FixedDraftPolicy, GpuSpec,
    KvPrecision, MetricsSummary, SchedulerConfig,
};

#[derive(Debug, Serialize)]
pub struct BenchmarkReport {
    pub hardware: Vec<GpuSpec>,
    pub sweep_rows: Vec<MetricsSummary>,
    pub regime_rows: Vec<MetricsSummary>,
}

fn make_policy(kind: &str) -> Box<dyn DraftPolicy> {
    match kind {
        "adaptive" => Box::new(AdaptiveDraftPolicy::new(8)),
        "fixed-k0" => Box::new(FixedDraftPolicy::new(0)),
        "fixed-k2" => Box::new(FixedDraftPolicy::new(2)),
        "fixed-k4" => Box::new(FixedDraftPolicy::new(4)),
        "fixed-k6" => Box::new(FixedDraftPolicy::new(6)),
        "fixed-k8" => Box::new(FixedDraftPolicy::new(8)),
        other => panic!("unknown policy {other}"),
    }
}

pub fn run_full_benchmark_suite() -> BenchmarkReport {
    let concurrencies = [1usize, 4, 16, 32, 64];
    let seq_lens = [128usize, 512, 1024, 2048];
    let policies = ["fixed-k0", "fixed-k2", "fixed-k4", "fixed-k8", "adaptive"];

    let mut sweep_rows = Vec::new();
    for &conc in &concurrencies {
        for &seq in &seq_lens {
            let prompt_len = seq / 2;
            let decode_len = seq - prompt_len;
            let num_reqs = conc.max(16);
            // Realistic mixed-domain stream (high/med/low alpha shifts).
            let workload = ContinuousBatchScheduler::build_workload(
                &format!("c{conc}-s{seq}"),
                conc,
                prompt_len,
                decode_len,
                num_reqs,
                &[0.86, 0.78, 0.55, 0.84],
                1200.0,
            );
            let cfg = SchedulerConfig {
                gpu: GpuSpec::a100_80gb(),
                kv_precision: KvPrecision::Int4,
                total_kv_blocks: 16_384,
                max_batch_size: conc.max(16),
                ..Default::default()
            };
            for pol_name in policies {
                let mut policy = make_policy(pol_name);
                sweep_rows.push(ContinuousBatchScheduler::run_workload(
                    &cfg,
                    &workload,
                    policy.as_mut(),
                ));
            }
        }
    }

    // Regime comparison across GPUs (A100, H100, L4) at c=16, seq=1024 under low-alpha vs high-alpha
    let mut regime_rows = Vec::new();
    let regimes = [
        ("high-alpha (code, a=0.88)", vec![0.88]),
        ("mixed-regime (a=0.35/0.86)", vec![0.35, 0.86]),
        ("low-alpha (creative, a=0.32)", vec![0.32]),
    ];
    let gpus = [GpuSpec::a100_80gb(), GpuSpec::h100_80gb(), GpuSpec::l4_24gb()];
    for gpu in &gpus {
        for (_rname, alphas) in &regimes {
            let workload = ContinuousBatchScheduler::build_workload(
                "regime",
                16,
                512,
                512,
                32,
                alphas,
                1500.0,
            );
            let cfg = SchedulerConfig {
                gpu: gpu.clone(),
                kv_precision: KvPrecision::Int4,
                total_kv_blocks: 8192,
                max_batch_size: 32,
                ..Default::default()
            };
            for pol_name in ["fixed-k0", "fixed-k4", "fixed-k8", "adaptive"] {
                let mut policy = make_policy(pol_name);
                regime_rows.push(ContinuousBatchScheduler::run_workload(
                    &cfg,
                    &workload,
                    policy.as_mut(),
                ));
            }
        }
    }

    BenchmarkReport {
        hardware: gpus,
        sweep_rows,
        regime_rows,
    }
}

pub fn render_markdown(report: &BenchmarkReport) -> String {
    let mut out = String::new();
    out.push_str("# Serving Runtime Benchmark: Adaptive vs. Fixed Speculation\n\n");
    out.push_str("Evaluated across concurrencies (`1, 4, 16, 32, 64`) and sequence lengths (`128, 512, 1024, 2048`) using INT4 paged KV memory and roofline step modeling on `NVIDIA A100-SXM4-80GB`.\n\n");
    out.push_str("## Concurrency × Sequence Length Matrix (`A100-80GB`, `INT4 KV`)\n\n");
    out.push_str("| Policy | Conc | Seq Len | Mean K | TTFT p50 (ms) | TTFT p95 (ms) | TPOT mean (ms) | E2E p95 (ms) | Tokens/s | Goodput (req/s) | Peak VRAM (GB) | Cost ($/1M tok) |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.sweep_rows {
        out.push_str(&format!(
            "| {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.1} | {:.2} | {:.2} | ${:.3} |\n",
            row.policy_name,
            row.concurrency,
            row.seq_len,
            row.mean_draft_depth,
            row.ttft_p50_ms,
            row.ttft_p95_ms,
            row.tpot_mean_ms,
            row.e2e_p95_ms,
            row.tokens_per_sec,
            row.goodput_req_per_sec,
            row.peak_total_vram_gb,
            row.cost_per_1m_tokens_usd,
        ));
    }

    out.push_str("\n## Hardware & Acceptance Regime Comparison (`Conc=16`, `SeqLen=1024`, `INT4 KV`)\n\n");
    out.push_str("| GPU | Policy | Emp Alpha | Mean K | TPOT mean (ms) | Tokens/s | Goodput (req/s) | Cost ($/1M tok) |\n");
    out.push_str("|---|---|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.regime_rows {
        out.push_str(&format!(
            "| {} | {} | {:.2} | {:.2} | {:.2} | {:.1} | {:.2} | ${:.3} |\n",
            row.gpu_name,
            row.policy_name,
            row.empirical_accept_rate,
            row.mean_draft_depth,
            row.tpot_mean_ms,
            row.tokens_per_sec,
            row.goodput_req_per_sec,
            row.cost_per_1m_tokens_usd,
        ));
    }
    out
}
