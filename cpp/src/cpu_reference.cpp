#include "specdec/kernels.hpp"
#include "specdec/paged_kv.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace specdec {
namespace {

template <typename LoadKVFn>
void paged_attention_gqa_impl(
    const float* q,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    float* out,
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    const PagedKvConfig& cfg,
    LoadKVFn&& load_kv_pair) {
  const int32_t head_dim = cfg.head_dim;
  const int32_t num_q_heads = cfg.num_q_heads;
  const int32_t num_kv_heads = cfg.num_kv_heads;
  const int32_t block_size = cfg.block_size;
  const int32_t gqa_ratio = cfg.gqa_ratio();
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<float> k_buf(static_cast<size_t>(head_dim));
  std::vector<float> v_buf(static_cast<size_t>(head_dim));
  std::vector<float> acc(static_cast<size_t>(head_dim));

  for (int32_t b = 0; b < batch_size; ++b) {
    const int32_t seq_len = seq_lens[b];
    const int32_t* blk_tbl = block_tables + static_cast<size_t>(b) * max_blocks_per_seq;

    for (int32_t qh = 0; qh < num_q_heads; ++qh) {
      const int32_t kvh = qh / gqa_ratio;
      const float* q_ptr = q + (static_cast<size_t>(b) * num_q_heads + qh) * head_dim;
      float* o_ptr = out + (static_cast<size_t>(b) * num_q_heads + qh) * head_dim;

      if (seq_len <= 0) {
        std::fill_n(o_ptr, head_dim, 0.0f);
        continue;
      }

      // Online numerically stable softmax over KV blocks (FlashDecoding order).
      float running_max = -std::numeric_limits<float>::infinity();
      float running_sum = 0.0f;
      std::fill(acc.begin(), acc.end(), 0.0f);

      for (int32_t t = 0; t < seq_len; ++t) {
        const int32_t logical_blk = t / block_size;
        const int32_t tok_in_blk = t % block_size;
        const int32_t phys_blk = blk_tbl[logical_blk];

        load_kv_pair(phys_blk, kvh, tok_in_blk, k_buf.data(), v_buf.data());

        float dot = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) {
          dot += q_ptr[d] * k_buf[d];
        }
        const float score = dot * inv_sqrt_d;

        const float new_max = std::max(running_max, score);
        const float rescale = std::exp(running_max - new_max);
        const float weight = std::exp(score - new_max);
        running_sum = running_sum * rescale + weight;

        for (int32_t d = 0; d < head_dim; ++d) {
          acc[d] = acc[d] * rescale + weight * v_buf[d];
        }
        running_max = new_max;
      }

      const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
      for (int32_t d = 0; d < head_dim; ++d) {
        o_ptr[d] = acc[d] * inv_sum;
      }
    }
  }
}

int32_t sample_categorical(const float* probs, int32_t vocab_size, float u) noexcept {
  float cdf = 0.0f;
  int32_t last_nonzero = 0;
  for (int32_t v = 0; v < vocab_size; ++v) {
    if (probs[v] > 0.0f) {
      last_nonzero = v;
      cdf += probs[v];
      if (u <= cdf) {
        return v;
      }
    }
  }
  return last_nonzero;
}

int32_t argmax_prob(const float* probs, int32_t vocab_size) noexcept {
  int32_t best_idx = 0;
  float best_val = probs[0];
  for (int32_t v = 1; v < vocab_size; ++v) {
    if (probs[v] > best_val) {
      best_val = probs[v];
      best_idx = v;
    }
  }
  return best_idx;
}

} // namespace

void paged_attention_dequant_int4_ref(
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
    const PagedKvConfig& cfg) {
  const int32_t head_dim = cfg.head_dim;
  const int32_t num_kv_heads = cfg.num_kv_heads;
  const int32_t block_size = cfg.block_size;
  const int32_t group_size = cfg.group_size;
  const int32_t num_groups = cfg.num_groups();
  const int32_t packed_dim = head_dim / 2;

  paged_attention_gqa_impl(
      q, block_tables, seq_lens, out, batch_size, max_blocks_per_seq, cfg,
      [=](int32_t phys_blk, int32_t kvh, int32_t tok_in_blk, float* k_out, float* v_out) {
        const size_t tok_slot =
            (static_cast<size_t>(phys_blk) * num_kv_heads + kvh) * block_size + tok_in_blk;
        const size_t packed_off = tok_slot * packed_dim;
        const size_t meta_off = tok_slot * num_groups;

        for (int32_t d = 0; d < head_dim; d += 2) {
          const int32_t g0 = d / group_size;
          const int32_t g1 = (d + 1) / group_size;
          const uint8_t kb = k_cache[packed_off + d / 2];
          const uint8_t vb = v_cache[packed_off + d / 2];

          const float kq0 = static_cast<float>(kb & 0x0F);
          const float kq1 = static_cast<float>((kb >> 4) & 0x0F);
          k_out[d] = kq0 * k_scales[meta_off + g0] + k_zeros[meta_off + g0];
          k_out[d + 1] = kq1 * k_scales[meta_off + g1] + k_zeros[meta_off + g1];

          const float vq0 = static_cast<float>(vb & 0x0F);
          const float vq1 = static_cast<float>((vb >> 4) & 0x0F);
          v_out[d] = vq0 * v_scales[meta_off + g0] + v_zeros[meta_off + g0];
          v_out[d + 1] = vq1 * v_scales[meta_off + g1] + v_zeros[meta_off + g1];
        }
      });
}

void paged_attention_dequant_int8_ref(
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
    const PagedKvConfig& cfg) {
  const int32_t head_dim = cfg.head_dim;
  const int32_t num_kv_heads = cfg.num_kv_heads;
  const int32_t block_size = cfg.block_size;
  const int32_t group_size = cfg.group_size;
  const int32_t num_groups = cfg.num_groups();

  paged_attention_gqa_impl(
      q, block_tables, seq_lens, out, batch_size, max_blocks_per_seq, cfg,
      [=](int32_t phys_blk, int32_t kvh, int32_t tok_in_blk, float* k_out, float* v_out) {
        const size_t tok_slot =
            (static_cast<size_t>(phys_blk) * num_kv_heads + kvh) * block_size + tok_in_blk;
        const size_t data_off = tok_slot * head_dim;
        const size_t meta_off = tok_slot * num_groups;

        for (int32_t d = 0; d < head_dim; ++d) {
          const int32_t g = d / group_size;
          k_out[d] = static_cast<float>(k_cache[data_off + d]) * k_scales[meta_off + g];
          v_out[d] = static_cast<float>(v_cache[data_off + d]) * v_scales[meta_off + g];
        }
      });
}

void w4a16_gemv_ref(
    const float* x,
    const uint32_t* packed_w,
    const float* scales,
    const float* zeros,
    float* y,
    int32_t n,
    int32_t k,
    int32_t group_size) {
  const int32_t words_per_row = k / 8;
  const int32_t groups_per_row = k / group_size;
  const int32_t words_per_group = group_size / 8;

  for (int32_t row = 0; row < n; ++row) {
    const uint32_t* w_row = packed_w + static_cast<size_t>(row) * words_per_row;
    const float* s_row = scales + static_cast<size_t>(row) * groups_per_row;
    const float* z_row = zeros + static_cast<size_t>(row) * groups_per_row;

    float acc = 0.0f;
    for (int32_t g = 0; g < groups_per_row; ++g) {
      const float scale = s_row[g];
      const float zero = z_row[g];
      const int32_t base_word = g * words_per_group;
      for (int32_t w = 0; w < words_per_group; ++w) {
        const uint32_t packed = w_row[base_word + w];
        const int32_t k_base = (base_word + w) * 8;
        for (int32_t lane = 0; lane < 8; ++lane) {
          const uint32_t qval = (packed >> (4 * lane)) & 0x0Fu;
          const float weight = static_cast<float>(qval) * scale + zero;
          acc += weight * x[k_base + lane];
        }
      }
    }
    y[row] = acc;
  }
}

int32_t speculative_verify_ref(
    const int32_t* draft_tokens,
    const float* target_probs,
    const float* draft_probs,
    const float* uniform_accept,
    const float* uniform_res,
    float uniform_bonus,
    int32_t* out_tokens,
    const SpecVerifyParams& params) {
  const int32_t K = params.draft_len;
  const int32_t V = params.vocab_size;

  std::vector<float> residual(static_cast<size_t>(V));

  for (int32_t t = 0; t < K; ++t) {
    const float* p_row = target_probs + static_cast<size_t>(t) * V;
    const float* q_row = draft_probs + static_cast<size_t>(t) * V;
    const int32_t tok = draft_tokens[t];

    if (params.greedy) {
      const int32_t target_tok = argmax_prob(p_row, V);
      if (tok == target_tok) {
        out_tokens[t] = tok;
      } else {
        out_tokens[t] = target_tok;
        return t + 1;
      }
    } else {
      const float pt = p_row[tok];
      const float qt = std::max(q_row[tok], params.eps);
      const float accept_prob = std::min(1.0f, pt / qt);

      if (uniform_accept[t] <= accept_prob) {
        out_tokens[t] = tok;
      } else {
        float res_sum = 0.0f;
        for (int32_t v = 0; v < V; ++v) {
          const float diff = std::max(0.0f, p_row[v] - q_row[v]);
          residual[static_cast<size_t>(v)] = diff;
          res_sum += diff;
        }
        if (res_sum > params.eps) {
          const float inv_sum = 1.0f / res_sum;
          for (int32_t v = 0; v < V; ++v) {
            residual[static_cast<size_t>(v)] *= inv_sum;
          }
          out_tokens[t] = sample_categorical(residual.data(), V, uniform_res[t]);
        } else {
          out_tokens[t] = sample_categorical(p_row, V, uniform_res[t]);
        }
        return t + 1;
      }
    }
  }

  // All K draft tokens accepted: emit bonus token from p_target[K].
  const float* p_bonus = target_probs + static_cast<size_t>(K) * V;
  out_tokens[K] = params.greedy ? argmax_prob(p_bonus, V)
                                : sample_categorical(p_bonus, V, uniform_bonus);
  return K + 1;
}

} // namespace specdec
