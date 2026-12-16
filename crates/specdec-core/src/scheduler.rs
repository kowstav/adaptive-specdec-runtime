use crate::kv_cache::{KvPrecision, PagedKvManager};
use crate::metrics::{mean, percentile, GpuSpec, MetricsSummary};
use crate::policy::{AdaptiveDraftPolicy, DraftPolicy, PolicyObservation};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestWorkload {
    pub id: u64,
    pub arrival_us: f64,
    pub prompt_len: usize,
    pub decode_len: usize,
    pub accept_prob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadTraceSpec {
    pub label: String,
    pub concurrency: usize,
    pub seq_len: usize,
    pub requests: Vec<RequestWorkload>,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub gpu: GpuSpec,
    pub kv_precision: KvPrecision,
    pub total_kv_blocks: usize,
    pub block_size: usize,
    pub num_kv_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_batch_size: usize,
    pub chunk_prefill_size: usize,
    pub ttft_sla_ms: f64,
    pub tpot_sla_ms: f64,
    pub model_weights_vram_gb: f64,
    pub seed: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            gpu: GpuSpec::a100_80gb(),
            kv_precision: KvPrecision::Int4,
            total_kv_blocks: 4096,
            block_size: 16,
            num_kv_layers: 24,
            num_kv_heads: 4,
            head_dim: 128,
            max_batch_size: 64,
            chunk_prefill_size: 256,
            ttft_sla_ms: 150.0,
            tpot_sla_ms: 25.0,
            model_weights_vram_gb: 1.07,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
struct LiveRequest {
    spec: RequestWorkload,
    prefill_done: usize,
    decoded: usize,
    first_token_us: Option<f64>,
    last_token_us: f64,
    token_tpots_ms: Vec<f64>,
    finish_us: Option<f64>,
}

pub struct ContinuousBatchScheduler;

impl ContinuousBatchScheduler {
    pub fn build_workload(
        label: &str,
        concurrency: usize,
        prompt_len: usize,
        decode_len: usize,
        num_requests: usize,
        accept_probs: &[f64],
        inter_arrival_us: f64,
    ) -> WorkloadTraceSpec {
        let mut reqs = Vec::with_capacity(num_requests);
        for i in 0..num_requests {
            let alpha = accept_probs[i % accept_probs.len()];
            let arrival = if i < concurrency {
                0.0
            } else {
                ((i - concurrency) as f64) * inter_arrival_us
            };
            reqs.push(RequestWorkload {
                id: i as u64,
                arrival_us: arrival,
                prompt_len,
                decode_len,
                accept_prob: alpha,
            });
        }
        WorkloadTraceSpec {
            label: label.to_string(),
            concurrency,
            seq_len: prompt_len + decode_len,
            requests: reqs,
        }
    }

    pub fn run_workload(
        cfg: &SchedulerConfig,
        workload: &WorkloadTraceSpec,
        policy: &mut dyn DraftPolicy,
    ) -> MetricsSummary {
        let mut kv = PagedKvManager::new(
            cfg.total_kv_blocks,
            cfg.block_size,
            cfg.num_kv_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.kv_precision,
        );
        let roof = AdaptiveDraftPolicy::new(8);
        let mut rng = SplitMix64(cfg.seed ^ 0xfeed_face);

        let mut pending: Vec<RequestWorkload> = workload.requests.clone();
        pending.sort_by(|a, b| a.arrival_us.total_cmp(&b.arrival_us));
        let mut pending_idx = 0usize;

        let mut waiting: VecDeque<LiveRequest> = VecDeque::new();
        let mut active: Vec<LiveRequest> = Vec::new();
        let mut finished: Vec<LiveRequest> = Vec::with_capacity(pending.len());

        let mut clock_us = 0.0f64;
        let mut total_drafted = 0usize;
        let mut total_accepted_draft = 0usize;
        let mut total_depth_sum = 0usize;
        let mut decode_steps = 0usize;
        let mut preemptions = 0usize;
        let mut rolled_back_blocks = 0usize;

        while pending_idx < pending.len() || !waiting.is_empty() || !active.is_empty() {
            if active.is_empty() && waiting.is_empty() && pending_idx < pending.len() {
                clock_us = clock_us.max(pending[pending_idx].arrival_us);
            }
            while pending_idx < pending.len() && pending[pending_idx].arrival_us <= clock_us {
                let req = pending[pending_idx].clone();
                pending_idx += 1;
                waiting.push_back(LiveRequest {
                    last_token_us: req.arrival_us,
                    spec: req,
                    prefill_done: 0,
                    decoded: 0,
                    first_token_us: None,
                    token_tpots_ms: Vec::new(),
                    finish_us: None,
                });
            }

            // Admit waiting requests up to active batch and KV pool limits.
            while active.len() < cfg.max_batch_size {
                let Some(front) = waiting.front() else {
                    break;
                };
                let init_toks = front.spec.prompt_len.min(cfg.chunk_prefill_size);
                if kv.register_request(front.spec.id, init_toks).is_ok() {
                    let req = waiting.pop_front().expect("checked front");
                    active.push(req);
                } else {
                    break;
                }
            }

            if active.is_empty() {
                if !waiting.is_empty() {
                    // Wait shouldn't deadlock when active is empty; ensure pool fits at least 1 req.
                    let req = waiting.pop_front().expect("non-empty waiting");
                    kv.register_request(req.spec.id, 1)
                        .expect("empty pool must fit single request");
                    active.push(req);
                } else {
                    continue;
                }
            }

            // Chunked prefill step for requests not yet prefilled.
            let mut did_prefill = false;
            let mut prefill_toks = 0usize;
            for req in &mut active {
                if req.prefill_done < req.spec.prompt_len {
                    did_prefill = true;
                    let chunk =
                        (req.spec.prompt_len - req.prefill_done).min(cfg.chunk_prefill_size);
                    let target_toks = req.prefill_done + chunk;
                    if kv
                        .ensure_capacity_for_tokens(req.spec.id, target_toks)
                        .is_ok()
                    {
                        req.prefill_done = target_toks;
                        prefill_toks += chunk;
                    }
                }
            }
            if did_prefill && prefill_toks > 0 {
                let prefill_flops = (prefill_toks as f64) * roof.target_flops_per_token;
                let prefill_mem_bytes = roof.target_param_bytes
                    + (prefill_toks as f64)
                        * 2.0
                        * (cfg.num_kv_layers as f64)
                        * (cfg.num_kv_heads as f64)
                        * (cfg.head_dim as f64)
                        * cfg.kv_precision.bytes_per_elem();
                let cmp_us = prefill_flops / (cfg.gpu.peak_fp16_tflops * 1e6);
                let mem_us = prefill_mem_bytes / (cfg.gpu.hbm_gbps * 1e3);
                clock_us += cmp_us.max(mem_us) + cfg.gpu.launch_overhead_us;
            }

            // Decode + speculative verification step across ready requests.
            let ready_count = active
                .iter()
                .filter(|r| r.prefill_done >= r.spec.prompt_len)
                .count();
            if ready_count == 0 {
                continue;
            }

            let mean_seq = active
                .iter()
                .map(|r| (r.prefill_done + r.decoded) as f64)
                .sum::<f64>()
                / (active.len().max(1) as f64);

            let obs = PolicyObservation {
                active_batch: ready_count,
                waiting_queue: waiting.len(),
                free_kv_fraction: kv.free_fraction(),
                kv_precision: cfg.kv_precision,
                mean_seq_len: mean_seq,
                gpu: cfg.gpu.clone(),
            };
            let k = policy.choose_depth(&obs);

            // Reserve KV space for `k + 1` candidate tokens; preempt newest request if OOM.
            let mut idx = 0usize;
            while idx < active.len() {
                if active[idx].prefill_done < active[idx].spec.prompt_len {
                    idx += 1;
                    continue;
                }
                let needed = active[idx].spec.prompt_len + active[idx].decoded + k + 1;
                if kv
                    .ensure_capacity_for_tokens(active[idx].spec.id, needed)
                    .is_err()
                    && active.len() > 1
                {
                    let victim = active.pop().expect("len > 1");
                    let _ = kv.free_request(victim.spec.id);
                    waiting.push_front(LiveRequest {
                        prefill_done: 0,
                        decoded: 0,
                        first_token_us: victim.first_token_us,
                        last_token_us: clock_us,
                        token_tpots_ms: victim.token_tpots_ms,
                        finish_us: None,
                        spec: victim.spec,
                    });
                    preemptions += 1;
                    continue;
                }
                idx += 1;
            }

            let step_us = roof.predict_step_time_us(&obs, k);
            clock_us += step_us;
            decode_steps += 1;
            total_depth_sum += k;

            let mut step_drafted = 0usize;
            let mut step_accepted = 0usize;

            let mut finish_indices = Vec::new();
            for (pos, req) in active.iter_mut().enumerate() {
                if req.prefill_done < req.spec.prompt_len {
                    continue;
                }
                let mut acc_draft = 0usize;
                for _ in 0..k {
                    if rng.next_f64() <= req.spec.accept_prob {
                        acc_draft += 1;
                    } else {
                        break;
                    }
                }
                let emitted = (acc_draft + 1).min(req.spec.decode_len - req.decoded);
                let first_emit = req.decoded == 0;
                req.decoded += emitted;
                step_drafted += k;
                step_accepted += acc_draft;

                if first_emit && req.first_token_us.is_none() {
                    req.first_token_us = Some(clock_us);
                    if emitted > 1 {
                        let extra = emitted - 1;
                        let dt_ms = (step_us / (emitted as f64)) / 1000.0;
                        for _ in 0..extra {
                            req.token_tpots_ms.push(dt_ms);
                        }
                    }
                } else if emitted > 0 {
                    let per_tok_ms = ((clock_us - req.last_token_us) / (emitted as f64)) / 1000.0;
                    for _ in 0..emitted {
                        req.token_tpots_ms.push(per_tok_ms);
                    }
                }
                req.last_token_us = clock_us;

                let committed_total = req.spec.prompt_len + req.decoded;
                rolled_back_blocks += kv
                    .commit_and_rollback(req.spec.id, committed_total)
                    .unwrap_or(0);

                if req.decoded >= req.spec.decode_len {
                    req.finish_us = Some(clock_us);
                    finish_indices.push(pos);
                }
            }

            total_drafted += step_drafted;
            total_accepted_draft += step_accepted;
            policy.observe_step(step_accepted, step_drafted);

            for &pos in finish_indices.iter().rev() {
                let req = active.swap_remove(pos);
                let _ = kv.free_request(req.spec.id);
                finished.push(req);
            }
            debug_assert!(kv.verify_invariants().is_ok());
        }

        assert!(
            kv.verify_invariants().is_ok(),
            "KV cache block invariant violated"
        );

        let mut ttfts_ms: Vec<f64> = finished
            .iter()
            .filter_map(|r| r.first_token_us.map(|t| (t - r.spec.arrival_us) / 1000.0))
            .collect();
        let mut tpots_ms: Vec<f64> = finished
            .iter()
            .flat_map(|r| r.token_tpots_ms.iter().copied())
            .collect();
        let mut e2es_ms: Vec<f64> = finished
            .iter()
            .filter_map(|r| r.finish_us.map(|f| (f - r.spec.arrival_us) / 1000.0))
            .collect();

        ttfts_ms.sort_by(f64::total_cmp);
        tpots_ms.sort_by(f64::total_cmp);
        e2es_ms.sort_by(f64::total_cmp);

        let sla_met = finished
            .iter()
            .filter(|r| {
                let ttft = r
                    .first_token_us
                    .map(|t| (t - r.spec.arrival_us) / 1000.0)
                    .unwrap_or(f64::INFINITY);
                let req_tpot = mean(&r.token_tpots_ms);
                ttft <= cfg.ttft_sla_ms && req_tpot <= cfg.tpot_sla_ms
            })
            .count();

        let min_arr = workload
            .requests
            .iter()
            .map(|r| r.arrival_us)
            .fold(f64::INFINITY, f64::min);
        let max_fin = finished
            .iter()
            .filter_map(|r| r.finish_us)
            .fold(0.0f64, f64::max);
        let total_time_s = ((max_fin - min_arr) / 1e6).max(1e-6);
        let total_output_tokens: usize = finished.iter().map(|r| r.decoded).sum();
        let tokens_per_sec = (total_output_tokens as f64) / total_time_s;
        let goodput_req_per_sec = (sla_met as f64) / total_time_s;
        let sla_compliance_pct = if finished.is_empty() {
            0.0
        } else {
            (sla_met as f64 / finished.len() as f64) * 100.0
        };
        let peak_kv_vram_gb = kv.peak_vram_gb();
        let peak_total_vram_gb = cfg.model_weights_vram_gb + peak_kv_vram_gb;

        MetricsSummary {
            policy_name: policy.name().to_string(),
            gpu_name: cfg.gpu.name.clone(),
            kv_precision: cfg.kv_precision.name().to_string(),
            concurrency: workload.concurrency,
            seq_len: workload.seq_len,
            num_requests: finished.len(),
            total_output_tokens,
            total_time_s,
            tokens_per_sec,
            ttft_mean_ms: mean(&ttfts_ms),
            ttft_p50_ms: percentile(&ttfts_ms, 50.0),
            ttft_p95_ms: percentile(&ttfts_ms, 95.0),
            tpot_mean_ms: mean(&tpots_ms),
            tpot_p50_ms: percentile(&tpots_ms, 50.0),
            tpot_p95_ms: percentile(&tpots_ms, 95.0),
            e2e_p95_ms: percentile(&e2es_ms, 95.0),
            goodput_req_per_sec,
            sla_compliance_pct,
            peak_kv_vram_gb,
            peak_total_vram_gb,
            cost_per_1m_tokens_usd: cfg.gpu.cost_per_1m_tokens(tokens_per_sec),
            mean_draft_depth: if decode_steps == 0 {
                0.0
            } else {
                total_depth_sum as f64 / decode_steps as f64
            },
            empirical_accept_rate: if total_drafted == 0 {
                0.0
            } else {
                total_accepted_draft as f64 / total_drafted as f64
            },
            preemptions,
            rolled_back_blocks,
        }
    }
}
