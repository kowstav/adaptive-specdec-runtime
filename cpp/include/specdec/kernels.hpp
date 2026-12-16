#pragma once

#include "specdec/types.hpp"

#include <cstdint>

namespace specdec {

// Reference C++20 paged GQA attention with fused INT4 KV dequantization.
void paged_attention_dequant_int4_ref(
    const float* q,              // [batch, num_q_heads, head_dim]
    const uint8_t* k_cache,      // [num_blocks, num_kv_heads, block_size, head_dim/2]
    const uint8_t* v_cache,      // [num_blocks, num_kv_heads, block_size, head_dim/2]
    const float* k_scales,       // [num_blocks, num_kv_heads, block_size, num_groups]
    const float* k_zeros,        // [num_blocks, num_kv_heads, block_size, num_groups]
    const float* v_scales,       // [num_blocks, num_kv_heads, block_size, num_groups]
    const float* v_zeros,        // [num_blocks, num_kv_heads, block_size, num_groups]
    const int32_t* block_tables, // [batch, max_blocks_per_seq]
    const int32_t* seq_lens,     // [batch]
    float* out,                  // [batch, num_q_heads, head_dim]
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    const PagedKvConfig& cfg);

// Reference C++20 paged GQA attention with fused INT8 symmetric KV dequantization.
void paged_attention_dequant_int8_ref(
    const float* q,              // [batch, num_q_heads, head_dim]
    const int8_t* k_cache,       // [num_blocks, num_kv_heads, block_size, head_dim]
    const int8_t* v_cache,       // [num_blocks, num_kv_heads, block_size, head_dim]
    const float* k_scales,       // [num_blocks, num_kv_heads, block_size, num_groups]
    const float* v_scales,       // [num_blocks, num_kv_heads, block_size, num_groups]
    const int32_t* block_tables, // [batch, max_blocks_per_seq]
    const int32_t* seq_lens,     // [batch]
    float* out,                  // [batch, num_q_heads, head_dim]
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    const PagedKvConfig& cfg);

// Reference C++20 fused W4A16 GEMV (8x INT4 weights packed per uint32).
void w4a16_gemv_ref(
    const float* x,            // [K]
    const uint32_t* packed_w,  // [N, K / 8]
    const float* scales,       // [N, K / group_size]
    const float* zeros,        // [N, K / group_size]
    float* y,                  // [N]
    int32_t n,
    int32_t k,
    int32_t group_size);

// Lossless Leviathan/Chen speculative verification + residual distribution sampling.
// Returns total accepted tokens including replacement/bonus token in [1, draft_len + 1].
int32_t speculative_verify_ref(
    const int32_t* draft_tokens, // [draft_len]
    const float* target_probs,   // [draft_len + 1, vocab_size]
    const float* draft_probs,    // [draft_len, vocab_size]
    const float* uniform_accept, // [draft_len]
    const float* uniform_res,    // [draft_len]
    float uniform_bonus,
    int32_t* out_tokens,         // [draft_len + 1]
    const SpecVerifyParams& params);

} // namespace specdec
