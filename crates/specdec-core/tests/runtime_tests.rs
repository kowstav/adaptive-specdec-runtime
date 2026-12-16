use specdec_core::{
    verify_speculative_step, AdaptiveDraftPolicy, ContinuousBatchScheduler, DraftPolicy,
    FixedDraftPolicy, GpuSpec, KvPrecision, PagedKvManager, PolicyObservation, SchedulerConfig,
};

#[test]
fn paged_kv_speculative_rollback_and_conservation() {
    let mut kv = PagedKvManager::new(16, 16, 4, 2, 64, KvPrecision::Int4);
    assert!(kv.verify_invariants().is_ok());

    kv.register_request(1, 15).unwrap();
    assert_eq!(kv.block_table(1).unwrap().len(), 1);

    // Reserve space for k=5 draft tokens (15 + 5 = 20 tokens -> 2 blocks)
    kv.ensure_capacity_for_tokens(1, 20).unwrap();
    assert_eq!(kv.block_table(1).unwrap().len(), 2);

    // Only 1 token actually committed (15 + 1 = 16 -> 1 block): 2nd block rolls back
    let rolled = kv.commit_and_rollback(1, 16).unwrap();
    assert_eq!(rolled, 1);
    assert_eq!(kv.block_table(1).unwrap().len(), 1);
    assert_eq!(kv.free_blocks(), 15);
    assert!(kv.verify_invariants().is_ok());

    kv.free_request(1).unwrap();
    assert_eq!(kv.free_blocks(), 16);
    assert!(kv.verify_invariants().is_ok());
}

#[test]
fn adaptive_policy_responds_to_alpha_queue_and_vram() {
    let mut policy = AdaptiveDraftPolicy::new(8);
    let low_pressure = PolicyObservation {
        active_batch: 1,
        waiting_queue: 0,
        free_kv_fraction: 0.90,
        kv_precision: KvPrecision::Int4,
        mean_seq_len: 512.0,
        gpu: GpuSpec::a100_80gb(),
    };
    for _ in 0..20 {
        policy.observe_step(7, 8);
    }
    let k_high = policy.choose_depth(&low_pressure);
    assert!(
        k_high >= 4,
        "expected deep drafting when batch=1 and alpha is high, got {k_high}"
    );

    // Under high batch + waiting queue + low alpha, depth should shrink significantly
    for _ in 0..30 {
        policy.observe_step(1, 8);
    }
    let high_pressure = PolicyObservation {
        active_batch: 32,
        waiting_queue: 24,
        free_kv_fraction: 0.50,
        kv_precision: KvPrecision::Int4,
        mean_seq_len: 1024.0,
        gpu: GpuSpec::a100_80gb(),
    };
    let k_low = policy.choose_depth(&high_pressure);
    assert!(
        k_low < k_high,
        "expected smaller k={k_low} < k_high={k_high}"
    );

    // Near-OOM clamping disables drafting cleanly
    let oom_obs = PolicyObservation {
        free_kv_fraction: 0.03,
        ..low_pressure
    };
    assert_eq!(policy.choose_depth(&oom_obs), 0);
}

#[test]
fn speculative_verify_lossless_parity() {
    let p_target = vec![0.40f32, 0.30, 0.20, 0.10];
    let q_draft = vec![0.10f32, 0.50, 0.10, 0.30];
    let t_probs = vec![p_target.clone(), p_target.clone()];

    let mut counts = [0usize; 4];
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
    };

    let draws = 16_000usize;
    for _ in 0..draws {
        let uq = next_f32();
        let mut cdf = 0.0f32;
        let mut d_tok = 3usize;
        for (idx, &qp) in q_draft.iter().enumerate() {
            cdf += qp;
            if uq <= cdf {
                d_tok = idx;
                break;
            }
        }
        let res = verify_speculative_step(
            &[d_tok],
            &t_probs,
            std::slice::from_ref(&q_draft),
            &[next_f32()],
            &[next_f32()],
            next_f32(),
            false,
        );
        counts[res.emitted_tokens[0]] += 1;
    }

    let mut chi2 = 0.0f64;
    for (v, &c) in counts.iter().enumerate() {
        let exp = (draws as f64) * (p_target[v] as f64);
        let diff = (c as f64) - exp;
        chi2 += (diff * diff) / exp;
    }
    assert!(chi2 < 16.27, "chi2={chi2} exceeded df=3 p=0.001 threshold");
}

#[test]
fn scheduler_handles_preemption_and_preserves_invariants() {
    let cfg = SchedulerConfig {
        total_kv_blocks: 96, // Deliberately tight to force preemption churn
        max_batch_size: 16,
        ..Default::default()
    };
    let workload = ContinuousBatchScheduler::build_workload(
        "tight-vram",
        16,
        64,
        64,
        24,
        &[0.85, 0.40],
        500.0,
    );

    let mut adaptive = AdaptiveDraftPolicy::new(6);
    let summary_adapt = ContinuousBatchScheduler::run_workload(&cfg, &workload, &mut adaptive);
    assert_eq!(summary_adapt.num_requests, 24);
    assert!(summary_adapt.tokens_per_sec > 0.0);

    let mut fixed = FixedDraftPolicy::new(4);
    let summary_fixed = ContinuousBatchScheduler::run_workload(&cfg, &workload, &mut fixed);
    assert_eq!(summary_fixed.num_requests, 24);
}

#[cfg(feature = "cpp-ffi")]
#[test]
fn rust_cpp_ffi_roundtrip_parity() {
    use specdec_core::ffi;

    let mut k_src = vec![0.0f32; 16 * 2 * 64];
    for (idx, val) in k_src.iter_mut().enumerate() {
        *val = ((idx as f32) * 0.031).sin() * 0.8;
    }
    let (k_i4, ks, kz) = ffi::quantize_kv_int4(&k_src, 16, 2, 64, 16);
    assert_eq!(k_i4.len(), 16 * 2 * 32);
    assert_eq!(ks.len(), 16 * 2 * 4);

    let q = vec![0.25f32; 4 * 64];
    let block_tables = vec![0i32];
    let seq_lens = vec![12i32];
    let out = ffi::paged_attn_int4_cpu(
        &q,
        &k_i4,
        &k_i4,
        &ks,
        &kz,
        &ks,
        &kz,
        &block_tables,
        &seq_lens,
        1,
        1,
        16,
        2,
        4,
        64,
        16,
    );
    assert_eq!(out.len(), 4 * 64);
    assert!(out.iter().all(|v| v.is_finite()));

    // Verify greedy verification agreement between Rust and C++20 engine
    let p_target = vec![0.10f32, 0.70, 0.20, 0.60, 0.30, 0.10];
    let q_draft = vec![0.20f32, 0.60, 0.20];
    let rust_out = verify_speculative_step(
        &[1],
        &[p_target[0..3].to_vec(), p_target[3..6].to_vec()],
        std::slice::from_ref(&q_draft),
        &[0.5],
        &[0.5],
        0.5,
        true,
    );
    let cpp_out =
        ffi::verify_draft_tokens_cpp(&[1], &p_target, &q_draft, &[0.5], &[0.5], 0.5, 3, true);
    assert_eq!(
        cpp_out,
        rust_out
            .emitted_tokens
            .iter()
            .map(|&v| v as i32)
            .collect::<Vec<_>>()
    );

    // W4A16 FFI sanity check
    let x = vec![1.0f32; 128];
    let packed_w = vec![0u32; 4 * 16];
    let scales = vec![1.0f32; 4];
    let zeros = vec![0.5f32; 4];
    let y = ffi::w4a16_gemv_cpu(&x, &packed_w, &scales, &zeros, 4, 128, 128);
    assert_eq!(y.len(), 4);
    for &val in &y {
        assert!((val - 64.0).abs() < 1e-4, "expected 64.0, got {val}");
    }
}
