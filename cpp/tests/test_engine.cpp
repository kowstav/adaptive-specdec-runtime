#include "specdec/c_api.h"
#include "specdec/kernels.hpp"
#include "specdec/paged_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <span>
#include <vector>

#define SPECDEC_CHECK(cond)                                                 \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                         \
    }                                                                       \
  } while (false)

namespace {

void naive_paged_attention_fp32(
    const float* q,
    const float* k_full, // [num_blocks, num_kv_heads, block_size, head_dim]
    const float* v_full,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    float* out,
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    const specdec::PagedKvConfig& cfg) {
  const int32_t gqa = cfg.gqa_ratio();
  const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

  for (int32_t b = 0; b < batch_size; ++b) {
    const int32_t T = seq_lens[b];
    const int32_t* tbl = block_tables + b * max_blocks_per_seq;
    for (int32_t qh = 0; qh < cfg.num_q_heads; ++qh) {
      const int32_t kvh = qh / gqa;
      const float* qp = q + (b * cfg.num_q_heads + qh) * cfg.head_dim;
      float* op = out + (b * cfg.num_q_heads + qh) * cfg.head_dim;

      std::vector<float> logits(static_cast<size_t>(T), 0.0f);
      float mmax = -std::numeric_limits<float>::infinity();
      for (int32_t t = 0; t < T; ++t) {
        const int32_t pb = tbl[t / cfg.block_size];
        const int32_t tb = t % cfg.block_size;
        const size_t off =
            ((static_cast<size_t>(pb) * cfg.num_kv_heads + kvh) * cfg.block_size + tb) *
            cfg.head_dim;
        float dot = 0.0f;
        for (int32_t d = 0; d < cfg.head_dim; ++d) {
          dot += qp[d] * k_full[off + d];
        }
        logits[static_cast<size_t>(t)] = dot * scale;
        mmax = std::max(mmax, logits[static_cast<size_t>(t)]);
      }

      float denom = 0.0f;
      for (int32_t t = 0; t < T; ++t) {
        logits[static_cast<size_t>(t)] = std::exp(logits[static_cast<size_t>(t)] - mmax);
        denom += logits[static_cast<size_t>(t)];
      }
      std::fill_n(op, cfg.head_dim, 0.0f);
      for (int32_t t = 0; t < T; ++t) {
        const float w = logits[static_cast<size_t>(t)] / denom;
        const int32_t pb = tbl[t / cfg.block_size];
        const int32_t tb = t % cfg.block_size;
        const size_t off =
            ((static_cast<size_t>(pb) * cfg.num_kv_heads + kvh) * cfg.block_size + tb) *
            cfg.head_dim;
        for (int32_t d = 0; d < cfg.head_dim; ++d) {
          op[d] += w * v_full[off + d];
        }
      }
    }
  }
}

void test_paged_attention_shape(int32_t head_dim) {
  std::mt19937 rng(42 + static_cast<uint32_t>(head_dim));
  std::normal_distribution<float> norm(0.0f, 0.5f);

  specdec::PagedKvConfig cfg;
  cfg.block_size = 16;
  cfg.num_kv_heads = 2;
  cfg.num_q_heads = 8; // GQA 4:1
  cfg.head_dim = head_dim;
  cfg.group_size = 16;

  const int32_t batch = 2;
  const int32_t max_blks = 3;
  const int32_t num_blocks = 8;
  const std::vector<int32_t> seq_lens = {37, 19};
  // Non-contiguous physical blocks
  const std::vector<int32_t> block_tables = {
      5, 1, 7,
      2, 6, 0,
  };

  std::vector<float> q(static_cast<size_t>(batch * cfg.num_q_heads * head_dim));
  for (float& v : q) {
    v = norm(rng);
  }

  const size_t kv_slots = static_cast<size_t>(num_blocks) * cfg.num_kv_heads * cfg.block_size;
  std::vector<float> k_fp32(kv_slots * head_dim);
  std::vector<float> v_fp32(kv_slots * head_dim);
  for (size_t i = 0; i < kv_slots * head_dim; ++i) {
    k_fp32[i] = norm(rng);
    v_fp32[i] = norm(rng);
  }

  std::vector<float> ref_out(q.size(), 0.0f);
  naive_paged_attention_fp32(
      q.data(), k_fp32.data(), v_fp32.data(),
      block_tables.data(), seq_lens.data(), ref_out.data(),
      batch, max_blks, cfg);

  // INT8 test via C ABI
  const int32_t num_groups = cfg.num_groups();
  std::vector<int8_t> k_i8(kv_slots * head_dim);
  std::vector<int8_t> v_i8(kv_slots * head_dim);
  std::vector<float> ks_i8(kv_slots * num_groups);
  std::vector<float> vs_i8(kv_slots * num_groups);
  specdec_quantize_kv_int8(
      k_fp32.data(), k_i8.data(), ks_i8.data(),
      num_blocks * cfg.block_size, cfg.num_kv_heads, head_dim, cfg.group_size);
  specdec_quantize_kv_int8(
      v_fp32.data(), v_i8.data(), vs_i8.data(),
      num_blocks * cfg.block_size, cfg.num_kv_heads, head_dim, cfg.group_size);

  std::vector<float> out_i8(q.size(), 0.0f);
  specdec_paged_attn_int8_cpu(
      q.data(), k_i8.data(), v_i8.data(), ks_i8.data(), vs_i8.data(),
      block_tables.data(), seq_lens.data(), out_i8.data(),
      batch, max_blks, cfg.block_size, cfg.num_kv_heads, cfg.num_q_heads,
      head_dim, cfg.group_size);

  float max_err_i8 = 0.0f;
  for (size_t i = 0; i < ref_out.size(); ++i) {
    max_err_i8 = std::max(max_err_i8, std::abs(out_i8[i] - ref_out[i]));
  }
  std::printf("[cpp_test] head_dim=%d INT8 max_abs_err=%.6f\n", head_dim, max_err_i8);
  SPECDEC_CHECK(max_err_i8 < 0.015f);

  // INT4 test via C ABI
  std::vector<uint8_t> k_i4(kv_slots * (head_dim / 2));
  std::vector<uint8_t> v_i4(kv_slots * (head_dim / 2));
  std::vector<float> ks_i4(kv_slots * num_groups), kz_i4(kv_slots * num_groups);
  std::vector<float> vs_i4(kv_slots * num_groups), vz_i4(kv_slots * num_groups);
  specdec_quantize_kv_int4(
      k_fp32.data(), k_i4.data(), ks_i4.data(), kz_i4.data(),
      num_blocks * cfg.block_size, cfg.num_kv_heads, head_dim, cfg.group_size);
  specdec_quantize_kv_int4(
      v_fp32.data(), v_i4.data(), vs_i4.data(), vz_i4.data(),
      num_blocks * cfg.block_size, cfg.num_kv_heads, head_dim, cfg.group_size);

  std::vector<float> out_i4(q.size(), 0.0f);
  specdec_paged_attn_int4_cpu(
      q.data(), k_i4.data(), v_i4.data(),
      ks_i4.data(), kz_i4.data(), vs_i4.data(), vz_i4.data(),
      block_tables.data(), seq_lens.data(), out_i4.data(),
      batch, max_blks, cfg.block_size, cfg.num_kv_heads, cfg.num_q_heads,
      head_dim, cfg.group_size);

  float max_err_i4 = 0.0f;
  for (size_t i = 0; i < ref_out.size(); ++i) {
    max_err_i4 = std::max(max_err_i4, std::abs(out_i4[i] - ref_out[i]));
  }
  std::printf("[cpp_test] head_dim=%d INT4 max_abs_err=%.6f\n", head_dim, max_err_i4);
  SPECDEC_CHECK(max_err_i4 < 0.08f);
}

void test_w4a16_gemv() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const int32_t n = 64;
  const int32_t k = 256;
  const int32_t group_size = 128;

  std::vector<float> x(k);
  for (float& v : x) {
    v = dist(rng);
  }
  std::vector<float> w_fp32(static_cast<size_t>(n) * k);
  for (float& v : w_fp32) {
    v = dist(rng);
  }

  std::vector<uint32_t> packed_w(static_cast<size_t>(n) * (k / 8));
  std::vector<float> scales(static_cast<size_t>(n) * (k / group_size));
  std::vector<float> zeros(static_cast<size_t>(n) * (k / group_size));

  for (int32_t row = 0; row < n; ++row) {
    specdec::quantize_w4_row(
        std::span<const float>(w_fp32.data() + static_cast<size_t>(row) * k, k),
        group_size,
        std::span<uint32_t>(packed_w.data() + static_cast<size_t>(row) * (k / 8), k / 8),
        std::span<float>(scales.data() + static_cast<size_t>(row) * (k / group_size), k / group_size),
        std::span<float>(zeros.data() + static_cast<size_t>(row) * (k / group_size), k / group_size));
  }

  std::vector<float> y_gemv(n, 0.0f);
  specdec_w4a16_gemv_cpu(x.data(), packed_w.data(), scales.data(), zeros.data(), y_gemv.data(), n, k, group_size);

  // Compare against dequantized FP32 matvec to verify packing + bit manipulation exactness.
  float max_pack_err = 0.0f;
  float max_quant_err = 0.0f;
  double sum_sq_err = 0.0;
  double sum_sq_ref = 0.0;
  for (int32_t row = 0; row < n; ++row) {
    float exact_dequant_dot = 0.0f;
    float exact_fp32_dot = 0.0f;
    for (int32_t col = 0; col < k; ++col) {
      const int32_t g = col / group_size;
      const uint32_t word = packed_w[static_cast<size_t>(row) * (k / 8) + col / 8];
      const uint32_t qval = (word >> (4 * (col % 8))) & 0x0Fu;
      const float w_hat = static_cast<float>(qval) * scales[row * (k / group_size) + g] +
                          zeros[row * (k / group_size) + g];
      exact_dequant_dot += w_hat * x[col];
      exact_fp32_dot += w_fp32[static_cast<size_t>(row) * k + col] * x[col];
    }
    max_pack_err = std::max(max_pack_err, std::abs(y_gemv[row] - exact_dequant_dot));
    const float q_err = y_gemv[row] - exact_fp32_dot;
    max_quant_err = std::max(max_quant_err, std::abs(q_err));
    sum_sq_err += static_cast<double>(q_err) * q_err;
    sum_sq_ref += static_cast<double>(exact_fp32_dot) * exact_fp32_dot;
  }
  const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
  std::printf(
      "[cpp_test] W4A16 GEMV exact_pack_err=%.8f fp32_max_err=%.6f rel_l2=%.6f\n",
      max_pack_err, max_quant_err, rel_l2);
  SPECDEC_CHECK(max_pack_err < 1e-5f);
  SPECDEC_CHECK(rel_l2 < 0.12);
}

void test_lossless_speculative_verification() {
  // Verify statistical equivalence: for any skewed draft distribution q,
  // outputting token 0 of speculative verification yields target distribution p.
  const int32_t V = 6;
  const std::vector<float> p_target = {0.35f, 0.25f, 0.15f, 0.12f, 0.08f, 0.05f};
  const std::vector<float> q_draft  = {0.10f, 0.45f, 0.05f, 0.20f, 0.15f, 0.05f};

  std::vector<float> p_both(2 * V, 0.0f);
  std::copy(p_target.begin(), p_target.end(), p_both.begin());
  std::copy(p_target.begin(), p_target.end(), p_both.begin() + V);

  std::mt19937 rng(999);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);

  const int32_t draws = 24000;
  std::vector<int32_t> counts(V, 0);
  int32_t out_toks[2] = {0, 0};

  for (int32_t i = 0; i < draws; ++i) {
    // Sample draft token from q_draft
    const float uq = uni(rng);
    float cdf = 0.0f;
    int32_t d_tok = V - 1;
    for (int32_t v = 0; v < V; ++v) {
      cdf += q_draft[v];
      if (uq <= cdf) {
        d_tok = v;
        break;
      }
    }
    const float u_acc = uni(rng);
    const float u_res = uni(rng);
    const float u_bon = uni(rng);
    (void)specdec_verify_draft_tokens(
        &d_tok, p_both.data(), q_draft.data(), &u_acc, &u_res, u_bon, out_toks, 1, V, 0);
    counts[out_toks[0]] += 1;
  }

  double chi2 = 0.0;
  for (int32_t v = 0; v < V; ++v) {
    const double expected = static_cast<double>(draws) * p_target[v];
    const double diff = static_cast<double>(counts[v]) - expected;
    chi2 += (diff * diff) / expected;
  }
  // df = 5, 99.9% quantile is 20.515
  std::printf("[cpp_test] Speculative verification chi2=%.3f (df=5, threshold<20.5)\n", chi2);
  SPECDEC_CHECK(chi2 < 20.5);

  // Greedy check
  const int32_t draft_bad = 4;
  const int32_t emitted = specdec_verify_draft_tokens(
      &draft_bad, p_both.data(), q_draft.data(), &p_target[0], &p_target[0], 0.5f, out_toks, 1, V, 1);
  SPECDEC_CHECK(emitted == 1);
  SPECDEC_CHECK(out_toks[0] == 0);
}

} // namespace

int main() {
  test_paged_attention_shape(64);
  test_paged_attention_shape(128);
  test_w4a16_gemv();
  test_lossless_speculative_verification();
  std::printf("[cpp_test] ALL TESTS PASSED\n");
  return 0;
}
