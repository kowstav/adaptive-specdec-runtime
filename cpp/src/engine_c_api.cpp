#include "specdec/c_api.h"
#include "specdec/kernels.hpp"
#include "specdec/paged_kv.hpp"

#include <span>

extern "C" {

void specdec_quantize_kv_int4(
    const float* src,
    uint8_t* dst_packed,
    float* scales,
    float* zeros,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t group_size) {
  const int32_t num_groups = head_dim / group_size;
  const int32_t packed_dim = head_dim / 2;
  const int32_t packed_per_group = group_size / 2;

  for (int32_t t = 0; t < num_tokens; ++t) {
    for (int32_t h = 0; h < num_kv_heads; ++h) {
      const size_t base_slot = static_cast<size_t>(t) * num_kv_heads + h;
      const float* src_ptr = src + base_slot * head_dim;
      uint8_t* dst_ptr = dst_packed + base_slot * packed_dim;
      const size_t meta_off = base_slot * num_groups;

      for (int32_t g = 0; g < num_groups; ++g) {
        specdec::quantize_int4_group(
            std::span<const float>(src_ptr + g * group_size, static_cast<size_t>(group_size)),
            std::span<uint8_t>(dst_ptr + g * packed_per_group, static_cast<size_t>(packed_per_group)),
            scales[meta_off + g],
            zeros[meta_off + g]);
      }
    }
  }
}

void specdec_quantize_kv_int8(
    const float* src,
    int8_t* dst_int8,
    float* scales,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t group_size) {
  const int32_t num_groups = head_dim / group_size;

  for (int32_t t = 0; t < num_tokens; ++t) {
    for (int32_t h = 0; h < num_kv_heads; ++h) {
      const size_t base_slot = static_cast<size_t>(t) * num_kv_heads + h;
      const float* src_ptr = src + base_slot * head_dim;
      int8_t* dst_ptr = dst_int8 + base_slot * head_dim;
      const size_t meta_off = base_slot * num_groups;

      for (int32_t g = 0; g < num_groups; ++g) {
        specdec::quantize_int8_group(
            std::span<const float>(src_ptr + g * group_size, static_cast<size_t>(group_size)),
            std::span<int8_t>(dst_ptr + g * group_size, static_cast<size_t>(group_size)),
            scales[meta_off + g]);
      }
    }
  }
}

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
    int32_t group_size) {
  specdec::PagedKvConfig cfg;
  cfg.block_size = block_size;
  cfg.num_kv_heads = num_kv_heads;
  cfg.num_q_heads = num_q_heads;
  cfg.head_dim = head_dim;
  cfg.group_size = group_size;
  cfg.dtype = specdec::KvDtype::INT4;

  specdec::paged_attention_dequant_int4_ref(
      q, k_cache, v_cache, k_scales, k_zeros, v_scales, v_zeros,
      block_tables, seq_lens, out, batch_size, max_blocks_per_seq, cfg);
}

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
    int32_t group_size) {
  specdec::PagedKvConfig cfg;
  cfg.block_size = block_size;
  cfg.num_kv_heads = num_kv_heads;
  cfg.num_q_heads = num_q_heads;
  cfg.head_dim = head_dim;
  cfg.group_size = group_size;
  cfg.dtype = specdec::KvDtype::INT8;

  specdec::paged_attention_dequant_int8_ref(
      q, k_cache, v_cache, k_scales, v_scales,
      block_tables, seq_lens, out, batch_size, max_blocks_per_seq, cfg);
}

void specdec_w4a16_gemv_cpu(
    const float* x,
    const uint32_t* packed_w,
    const float* scales,
    const float* zeros,
    float* y,
    int32_t n,
    int32_t k,
    int32_t group_size) {
  specdec::w4a16_gemv_ref(x, packed_w, scales, zeros, y, n, k, group_size);
}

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
    int32_t greedy) {
  specdec::SpecVerifyParams params;
  params.draft_len = draft_len;
  params.vocab_size = vocab_size;
  params.greedy = (greedy != 0);
  return specdec::speculative_verify_ref(
      draft_tokens, target_probs, draft_probs, uniform_accept, uniform_res,
      uniform_bonus, out_tokens, params);
}

} // extern "C"
