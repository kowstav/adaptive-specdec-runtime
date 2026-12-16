//! Safe Rust FFI wrappers into the C++20 reference engine (`cpp/include/specdec/c_api.h`).

use std::os::raw::c_int;

extern "C" {
    fn specdec_quantize_kv_int4(
        src: *const f32,
        dst_packed: *mut u8,
        scales: *mut f32,
        zeros: *mut f32,
        num_tokens: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        group_size: c_int,
    );

    fn specdec_paged_attn_int4_cpu(
        q: *const f32,
        k_cache: *const u8,
        v_cache: *const u8,
        k_scales: *const f32,
        k_zeros: *const f32,
        v_scales: *const f32,
        v_zeros: *const f32,
        block_tables: *const i32,
        seq_lens: *const i32,
        out: *mut f32,
        batch_size: c_int,
        max_blocks_per_seq: c_int,
        block_size: c_int,
        num_kv_heads: c_int,
        num_q_heads: c_int,
        head_dim: c_int,
        group_size: c_int,
    );

    fn specdec_w4a16_gemv_cpu(
        x: *const f32,
        packed_w: *const u32,
        scales: *const f32,
        zeros: *const f32,
        y: *mut f32,
        n: c_int,
        k: c_int,
        group_size: c_int,
    );

    fn specdec_verify_draft_tokens(
        draft_tokens: *const i32,
        target_probs: *const f32,
        draft_probs: *const f32,
        uniform_accept: *const f32,
        uniform_res: *const f32,
        uniform_bonus: f32,
        out_tokens: *mut i32,
        draft_len: c_int,
        vocab_size: c_int,
        greedy: c_int,
    ) -> c_int;
}

pub fn quantize_kv_int4(
    src: &[f32],
    num_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let slots = num_tokens * num_kv_heads;
    assert_eq!(src.len(), slots * head_dim);
    let num_groups = head_dim / group_size;
    let mut dst = vec![0u8; slots * (head_dim / 2)];
    let mut scales = vec![0f32; slots * num_groups];
    let mut zeros = vec![0f32; slots * num_groups];
    unsafe {
        specdec_quantize_kv_int4(
            src.as_ptr(),
            dst.as_mut_ptr(),
            scales.as_mut_ptr(),
            zeros.as_mut_ptr(),
            num_tokens as c_int,
            num_kv_heads as c_int,
            head_dim as c_int,
            group_size as c_int,
        );
    }
    (dst, scales, zeros)
}

#[allow(clippy::too_many_arguments)]
pub fn paged_attn_int4_cpu(
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    k_scales: &[f32],
    k_zeros: &[f32],
    v_scales: &[f32],
    v_zeros: &[f32],
    block_tables: &[i32],
    seq_lens: &[i32],
    batch_size: usize,
    max_blocks_per_seq: usize,
    block_size: usize,
    num_kv_heads: usize,
    num_q_heads: usize,
    head_dim: usize,
    group_size: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; batch_size * num_q_heads * head_dim];
    unsafe {
        specdec_paged_attn_int4_cpu(
            q.as_ptr(),
            k_cache.as_ptr(),
            v_cache.as_ptr(),
            k_scales.as_ptr(),
            k_zeros.as_ptr(),
            v_scales.as_ptr(),
            v_zeros.as_ptr(),
            block_tables.as_ptr(),
            seq_lens.as_ptr(),
            out.as_mut_ptr(),
            batch_size as c_int,
            max_blocks_per_seq as c_int,
            block_size as c_int,
            num_kv_heads as c_int,
            num_q_heads as c_int,
            head_dim as c_int,
            group_size as c_int,
        );
    }
    out
}

pub fn w4a16_gemv_cpu(
    x: &[f32],
    packed_w: &[u32],
    scales: &[f32],
    zeros: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
) -> Vec<f32> {
    let mut y = vec![0f32; n];
    unsafe {
        specdec_w4a16_gemv_cpu(
            x.as_ptr(),
            packed_w.as_ptr(),
            scales.as_ptr(),
            zeros.as_ptr(),
            y.as_mut_ptr(),
            n as c_int,
            k as c_int,
            group_size as c_int,
        );
    }
    y
}

#[allow(clippy::too_many_arguments)]
pub fn verify_draft_tokens_cpp(
    draft_tokens: &[i32],
    target_probs: &[f32],
    draft_probs: &[f32],
    uniform_accept: &[f32],
    uniform_res: &[f32],
    uniform_bonus: f32,
    vocab_size: usize,
    greedy: bool,
) -> Vec<i32> {
    let k = draft_tokens.len();
    let mut out = vec![0i32; k + 1];
    let emitted = unsafe {
        specdec_verify_draft_tokens(
            draft_tokens.as_ptr(),
            target_probs.as_ptr(),
            draft_probs.as_ptr(),
            uniform_accept.as_ptr(),
            uniform_res.as_ptr(),
            uniform_bonus,
            out.as_mut_ptr(),
            k as c_int,
            vocab_size as c_int,
            c_int::from(greedy),
        )
    };
    out.truncate(emitted as usize);
    out
}
