#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Quantize float tensor [num_tokens, num_kv_heads, head_dim] into INT4 packed buffer + scales/zeros.
void specdec_quantize_kv_int4(
    const float* src,
    uint8_t* dst_packed,
    float* scales,
    float* zeros,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t group_size);

// Quantize float tensor [num_tokens, num_kv_heads, head_dim] into INT8 buffer + symmetric scales.
void specdec_quantize_kv_int8(
    const float* src,
    int8_t* dst_int8,
    float* scales,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t group_size);

// CPU C++20 paged GQA attention with fused INT4 KV dequantization.
void specdec_paged_attn_int4_cpu(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* k_zeros,
    const float* v_scales,
    const float* v_zeros,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    float* out,
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t group_size);

// CPU C++20 paged GQA attention with fused INT8 KV dequantization.
void specdec_paged_attn_int8_cpu(
    const float* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    float* out,
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    int32_t block_size,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t group_size);

// CPU C++20 fused W4A16 GEMV reference.
void specdec_w4a16_gemv_cpu(
    const float* x,
    const uint32_t* packed_w,
    const float* scales,
    const float* zeros,
    float* y,
    int32_t n,
    int32_t k,
    int32_t group_size);

// Lossless speculative verification (returns emitted token count in [1, draft_len + 1]).
int32_t specdec_verify_draft_tokens(
    const int32_t* draft_tokens,
    const float* target_probs,
    const float* draft_probs,
    const float* uniform_accept,
    const float* uniform_res,
    float uniform_bonus,
    int32_t* out_tokens,
    int32_t draft_len,
    int32_t vocab_size,
    int32_t greedy);

#ifdef __cplusplus
}
#endif
