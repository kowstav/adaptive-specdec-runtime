#include "specdec/c_api.h"
#include "specdec/paged_kv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace specdec {
namespace cuda {

void launch_paged_attn_int4(
    const half* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const half* k_scales,
    const half* k_zeros,
    const half* v_scales,
    const half* v_zeros,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    half* out,
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    int32_t head_dim,
    float softmax_scale,
    cudaStream_t stream);

void launch_paged_attn_int8(
    const half* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const half* k_scales,
    const half* v_scales,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    half* out,
    int32_t batch_size,
    int32_t max_blocks_per_seq,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    int32_t head_dim,
    float softmax_scale,
    cudaStream_t stream);

void launch_w4a16_gemv(
    const half* x,
    const uint32_t* packed_w,
    const half* scales,
    const half* zeros,
    half* y,
    int32_t n,
    int32_t k,
    cudaStream_t stream);

void launch_speculative_verify(
    const int32_t* draft_tokens,
    const float* target_probs,
    const float* draft_probs,
    const float* uniform_accept,
    const float* uniform_res,
    const float* uniform_bonus,
    int32_t* out_tokens,
    int32_t* out_accepted_lens,
    int32_t batch_size,
    int32_t draft_len,
    int32_t vocab_size,
    bool greedy,
    cudaStream_t stream);

int query_paged_attn_max_active_blocks(bool is_int8, int head_dim);
int query_w4a16_gemv_max_active_blocks();
int query_spec_verify_max_active_blocks();

} // namespace cuda
} // namespace specdec

#define CUDA_CHECK(expr)                                                                  \
  do {                                                                                    \
    cudaError_t err__ = (expr);                                                           \
    if (err__ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA ERROR (%s:%d): %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(err__));                                            \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (false)

#define BENCH_CHECK(cond)                                                                 \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);      \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (false)

namespace {

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  size_t count = 0;

  explicit DeviceBuf(size_t n) : count(n) {
    if (n > 0) {
      CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
  }
  ~DeviceBuf() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  void copy_from_host(const T* src, size_t n) {
    CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void copy_to_host(T* dst, size_t n) const {
    CUDA_CHECK(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

std::vector<half> floats_to_halves(const std::vector<float>& src) {
  std::vector<half> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    dst[i] = __float2half(src[i]);
  }
  return dst;
}

std::vector<float> halves_to_floats(const std::vector<half>& src) {
  std::vector<float> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    dst[i] = __half2float(src[i]);
  }
  return dst;
}

template <typename LaunchFn>
double time_cuda_kernel_us(LaunchFn&& fn, int warmup, int iters, cudaStream_t stream) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  cudaEvent_t ev_start{}, ev_stop{};
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));
  CUDA_CHECK(cudaEventRecord(ev_start, stream));
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  CUDA_CHECK(cudaEventRecord(ev_stop, stream));
  CUDA_CHECK(cudaEventSynchronize(ev_stop));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));
  return (static_cast<double>(elapsed_ms) * 1000.0) / static_cast<double>(iters);
}

struct AttnBenchRow {
  const char* kind;
  int batch;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int seq_len;
  double latency_us;
  double bw_gbps;
  double max_abs_err;
};

struct GemvBenchRow {
  int n;
  int k;
  double latency_us;
  double bw_gbps;
  double max_abs_err;
};

double test_and_bench_paged_attn(
    bool is_int8,
    int32_t batch,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t seq_len,
    bool verify_parity,
    cudaStream_t stream,
    AttnBenchRow& out_row) {
  const int32_t block_size = 16;
  const int32_t group_size = 16;
  const int32_t num_groups = head_dim / group_size;
  const int32_t blocks_per_seq = (seq_len + block_size - 1) / block_size;
  const int32_t num_blocks = batch * blocks_per_seq;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::mt19937 rng(100 + seq_len + head_dim + (is_int8 ? 17 : 0));
  std::normal_distribution<float> norm(0.0f, 0.35f);

  std::vector<int32_t> seq_lens(batch, seq_len);
  std::vector<int32_t> block_tables(static_cast<size_t>(batch) * blocks_per_seq);
  std::iota(block_tables.begin(), block_tables.end(), 0);
  std::shuffle(block_tables.begin(), block_tables.end(), rng);

  const size_t q_elems = static_cast<size_t>(batch) * num_q_heads * head_dim;
  std::vector<float> q_fp32(q_elems);
  for (float& v : q_fp32) v = norm(rng);
  const std::vector<half> q_h = floats_to_halves(q_fp32);

  const size_t kv_slots = static_cast<size_t>(num_blocks) * num_kv_heads * block_size;
  std::vector<float> k_fp32(kv_slots * head_dim);
  std::vector<float> v_fp32(kv_slots * head_dim);
  for (size_t i = 0; i < kv_slots * head_dim; ++i) {
    k_fp32[i] = norm(rng);
    v_fp32[i] = norm(rng);
  }

  DeviceBuf<half> d_q(q_elems), d_out(q_elems);
  DeviceBuf<int32_t> d_bt(block_tables.size()), d_sl(seq_lens.size());
  d_q.copy_from_host(q_h.data(), q_elems);
  d_bt.copy_from_host(block_tables.data(), block_tables.size());
  d_sl.copy_from_host(seq_lens.data(), seq_lens.size());

  double max_err = 0.0;
  double lat_us = 0.0;
  double bytes_moved = 0.0;

  if (!is_int8) {
    const size_t p_elems = kv_slots * (head_dim / 2);
    const size_t m_elems = kv_slots * num_groups;
    std::vector<uint8_t> k_q(p_elems), v_q(p_elems);
    std::vector<float> ks(m_elems), kz(m_elems), vs(m_elems), vz(m_elems);
    specdec_quantize_kv_int4(
        k_fp32.data(), k_q.data(), ks.data(), kz.data(),
        num_blocks * block_size, num_kv_heads, head_dim, group_size);
    specdec_quantize_kv_int4(
        v_fp32.data(), v_q.data(), vs.data(), vz.data(),
        num_blocks * block_size, num_kv_heads, head_dim, group_size);

    auto ks_h = floats_to_halves(ks), kz_h = floats_to_halves(kz);
    auto vs_h = floats_to_halves(vs), vz_h = floats_to_halves(vz);

    DeviceBuf<uint8_t> d_k(p_elems), d_v(p_elems);
    DeviceBuf<half> d_ks(m_elems), d_kz(m_elems), d_vs(m_elems), d_vz(m_elems);
    d_k.copy_from_host(k_q.data(), p_elems);
    d_v.copy_from_host(v_q.data(), p_elems);
    d_ks.copy_from_host(ks_h.data(), m_elems);
    d_kz.copy_from_host(kz_h.data(), m_elems);
    d_vs.copy_from_host(vs_h.data(), m_elems);
    d_vz.copy_from_host(vz_h.data(), m_elems);

    auto launch = [&]() {
      specdec::cuda::launch_paged_attn_int4(
          d_q.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_kz.ptr, d_vs.ptr, d_vz.ptr,
          d_bt.ptr, d_sl.ptr, d_out.ptr, batch, blocks_per_seq,
          num_kv_heads, num_q_heads, head_dim, scale, stream);
    };

    if (verify_parity) {
      launch();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<half> out_h(q_elems);
      d_out.copy_to_host(out_h.data(), q_elems);
      std::vector<float> out_cuda = halves_to_floats(out_h);
      std::vector<float> out_cpu(q_elems, 0.0f);
      specdec_paged_attn_int4_cpu(
          q_fp32.data(), k_q.data(), v_q.data(), ks.data(), kz.data(), vs.data(), vz.data(),
          block_tables.data(), seq_lens.data(), out_cpu.data(), batch, blocks_per_seq,
          block_size, num_kv_heads, num_q_heads, head_dim, group_size);
      for (size_t i = 0; i < q_elems; ++i) {
        max_err = std::max(max_err, static_cast<double>(std::abs(out_cuda[i] - out_cpu[i])));
      }
      BENCH_CHECK(max_err < 1e-2);
    }

    lat_us = time_cuda_kernel_us(launch, 20, 200, stream);
    const double kv_bytes = static_cast<double>(batch) * seq_len * num_kv_heads *
                            (static_cast<double>(head_dim) + 4.0 * num_groups * 2.0);
    bytes_moved = kv_bytes + 2.0 * static_cast<double>(q_elems) * sizeof(half);
    out_row.kind = "paged_attn_int4";
  } else {
    const size_t d_elems = kv_slots * head_dim;
    const size_t m_elems = kv_slots * num_groups;
    std::vector<int8_t> k_q(d_elems), v_q(d_elems);
    std::vector<float> ks(m_elems), vs(m_elems);
    specdec_quantize_kv_int8(
        k_fp32.data(), k_q.data(), ks.data(),
        num_blocks * block_size, num_kv_heads, head_dim, group_size);
    specdec_quantize_kv_int8(
        v_fp32.data(), v_q.data(), vs.data(),
        num_blocks * block_size, num_kv_heads, head_dim, group_size);

    auto ks_h = floats_to_halves(ks), vs_h = floats_to_halves(vs);

    DeviceBuf<int8_t> d_k(d_elems), d_v(d_elems);
    DeviceBuf<half> d_ks(m_elems), d_vs(m_elems);
    d_k.copy_from_host(k_q.data(), d_elems);
    d_v.copy_from_host(v_q.data(), d_elems);
    d_ks.copy_from_host(ks_h.data(), m_elems);
    d_vs.copy_from_host(vs_h.data(), m_elems);

    auto launch = [&]() {
      specdec::cuda::launch_paged_attn_int8(
          d_q.ptr, d_k.ptr, d_v.ptr, d_ks.ptr, d_vs.ptr,
          d_bt.ptr, d_sl.ptr, d_out.ptr, batch, blocks_per_seq,
          num_kv_heads, num_q_heads, head_dim, scale, stream);
    };

    if (verify_parity) {
      launch();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<half> out_h(q_elems);
      d_out.copy_to_host(out_h.data(), q_elems);
      std::vector<float> out_cuda = halves_to_floats(out_h);
      std::vector<float> out_cpu(q_elems, 0.0f);
      specdec_paged_attn_int8_cpu(
          q_fp32.data(), k_q.data(), v_q.data(), ks.data(), vs.data(),
          block_tables.data(), seq_lens.data(), out_cpu.data(), batch, blocks_per_seq,
          block_size, num_kv_heads, num_q_heads, head_dim, group_size);
      for (size_t i = 0; i < q_elems; ++i) {
        max_err = std::max(max_err, static_cast<double>(std::abs(out_cuda[i] - out_cpu[i])));
      }
      BENCH_CHECK(max_err < 1e-2);
    }

    lat_us = time_cuda_kernel_us(launch, 20, 200, stream);
    const double kv_bytes = static_cast<double>(batch) * seq_len * num_kv_heads *
                            (2.0 * head_dim + 2.0 * num_groups * 2.0);
    bytes_moved = kv_bytes + 2.0 * static_cast<double>(q_elems) * sizeof(half);
    out_row.kind = "paged_attn_int8";
  }

  const double bw_gbps = (bytes_moved / 1e9) / (lat_us / 1e6);
  out_row.batch = batch;
  out_row.num_q_heads = num_q_heads;
  out_row.num_kv_heads = num_kv_heads;
  out_row.head_dim = head_dim;
  out_row.seq_len = seq_len;
  out_row.latency_us = lat_us;
  out_row.bw_gbps = bw_gbps;
  out_row.max_abs_err = max_err;
  return bw_gbps;
}

void test_and_bench_gemv(
    int32_t n,
    int32_t k,
    bool verify_parity,
    cudaStream_t stream,
    GemvBenchRow& out_row) {
  const int32_t group_size = 128;
  std::mt19937 rng(777 + n);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  std::vector<float> x_fp32(k);
  for (float& v : x_fp32) v = dist(rng);
  const auto x_h = floats_to_halves(x_fp32);

  std::vector<float> w_fp32(static_cast<size_t>(n) * k);
  for (float& v : w_fp32) v = dist(rng);

  const size_t w_words = static_cast<size_t>(n) * (k / 8);
  const size_t meta_elems = static_cast<size_t>(n) * (k / group_size);
  std::vector<uint32_t> packed_w(w_words);
  std::vector<float> scales(meta_elems), zeros(meta_elems);

  for (int32_t row = 0; row < n; ++row) {
    specdec::quantize_w4_row(
        std::span<const float>(w_fp32.data() + static_cast<size_t>(row) * k, k),
        group_size,
        std::span<uint32_t>(packed_w.data() + static_cast<size_t>(row) * (k / 8), k / 8),
        std::span<float>(scales.data() + static_cast<size_t>(row) * (k / group_size), k / group_size),
        std::span<float>(zeros.data() + static_cast<size_t>(row) * (k / group_size), k / group_size));
  }

  auto s_h = floats_to_halves(scales);
  auto z_h = floats_to_halves(zeros);

  DeviceBuf<half> d_x(k), d_s(meta_elems), d_z(meta_elems), d_y(n);
  DeviceBuf<uint32_t> d_w(w_words);
  d_x.copy_from_host(x_h.data(), k);
  d_w.copy_from_host(packed_w.data(), w_words);
  d_s.copy_from_host(s_h.data(), meta_elems);
  d_z.copy_from_host(z_h.data(), meta_elems);

  auto launch = [&]() {
    specdec::cuda::launch_w4a16_gemv(
        d_x.ptr, d_w.ptr, d_s.ptr, d_z.ptr, d_y.ptr, n, k, stream);
  };

  double max_err = 0.0;
  if (verify_parity) {
    launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> y_h(n);
    d_y.copy_to_host(y_h.data(), n);
    std::vector<float> y_cuda = halves_to_floats(y_h);
    std::vector<float> y_cpu(n, 0.0f);
    specdec_w4a16_gemv_cpu(x_fp32.data(), packed_w.data(), scales.data(), zeros.data(), y_cpu.data(), n, k, group_size);
    for (int32_t i = 0; i < n; ++i) {
      max_err = std::max(max_err, static_cast<double>(std::abs(y_cuda[i] - y_cpu[i])));
    }
    BENCH_CHECK(max_err < 2e-2);
  }

  const double lat_us = time_cuda_kernel_us(launch, 20, 200, stream);
  const double bytes_moved = static_cast<double>(w_words) * sizeof(uint32_t) +
                             2.0 * static_cast<double>(meta_elems) * sizeof(half) +
                             static_cast<double>(k + n) * sizeof(half);
  const double bw_gbps = (bytes_moved / 1e9) / (lat_us / 1e6);
  out_row.n = n;
  out_row.k = k;
  out_row.latency_us = lat_us;
  out_row.bw_gbps = bw_gbps;
  out_row.max_abs_err = max_err;
}

void measure_gemv_graph_vs_eager(
    int32_t n,
    int32_t k,
    cudaStream_t stream,
    double& out_eager_cpu_us,
    double& out_eager_gpu_us,
    double& out_graph_cpu_us,
    double& out_graph_gpu_us) {
  const int32_t group_size = 128;
  const size_t w_words = static_cast<size_t>(n) * (k / 8);
  const size_t meta_elems = static_cast<size_t>(n) * (k / group_size);

  DeviceBuf<half> d_x(k), d_s(meta_elems), d_z(meta_elems), d_y(n);
  DeviceBuf<uint32_t> d_w(w_words);
  CUDA_CHECK(cudaMemset(d_x.ptr, 0, k * sizeof(half)));
  CUDA_CHECK(cudaMemset(d_w.ptr, 0, w_words * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_s.ptr, 0, meta_elems * sizeof(half)));
  CUDA_CHECK(cudaMemset(d_z.ptr, 0, meta_elems * sizeof(half)));

  // Warmup
  for (int i = 0; i < 20; ++i) {
    specdec::cuda::launch_w4a16_gemv(d_x.ptr, d_w.ptr, d_s.ptr, d_z.ptr, d_y.ptr, n, k, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int iters = 1000;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    specdec::cuda::launch_w4a16_gemv(d_x.ptr, d_w.ptr, d_s.ptr, d_z.ptr, d_y.ptr, n, k, stream);
  }
  auto t1 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  auto t2 = std::chrono::steady_clock::now();

  out_eager_cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  out_eager_gpu_us = std::chrono::duration<double, std::micro>(t2 - t0).count() / iters;

  // Capture a 16-launch micro-graph (simulating 16 layer projections batched into one graph)
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec_graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int layer = 0; layer < 16; ++layer) {
    specdec::cuda::launch_w4a16_gemv(d_x.ptr, d_w.ptr, d_s.ptr, d_z.ptr, d_y.ptr, n, k, stream);
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec_graph, graph, nullptr, nullptr, 0));

  for (int i = 0; i < 10; ++i) {
    CUDA_CHECK(cudaGraphLaunch(exec_graph, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int graph_iters = 100; // 100 x 16 = 1600 kernel executions
  auto g0 = std::chrono::steady_clock::now();
  for (int i = 0; i < graph_iters; ++i) {
    CUDA_CHECK(cudaGraphLaunch(exec_graph, stream));
  }
  auto g1 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  auto g2 = std::chrono::steady_clock::now();

  out_graph_cpu_us = std::chrono::duration<double, std::micro>(g1 - g0).count() / (graph_iters * 16.0);
  out_graph_gpu_us = std::chrono::duration<double, std::micro>(g2 - g0).count() / (graph_iters * 16.0);

  CUDA_CHECK(cudaGraphExecDestroy(exec_graph));
  CUDA_CHECK(cudaGraphDestroy(graph));
}

void test_and_bench_spec_verify(
    cudaStream_t stream,
    double& out_greedy_us,
    double& out_stochastic_us) {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> uni(0.01f, 0.99f);

  const int32_t batch = 16;
  const int32_t K = 6;
  const int32_t V = 32000;

  std::vector<int32_t> draft_tokens(batch * K);
  std::vector<float> target_probs(static_cast<size_t>(batch) * (K + 1) * V);
  std::vector<float> draft_probs(static_cast<size_t>(batch) * K * V);
  std::vector<float> u_acc(batch * K), u_res(batch * K), u_bon(batch);

  for (int b = 0; b < batch; ++b) {
    u_bon[b] = uni(rng);
    for (int t = 0; t < K; ++t) {
      draft_tokens[b * K + t] = (b * 17 + t * 131) % V;
      u_acc[b * K + t] = uni(rng);
      u_res[b * K + t] = uni(rng);
      double sum_p = 0.0, sum_q = 0.0;
      float* pr = target_probs.data() + (static_cast<size_t>(b) * (K + 1) + t) * V;
      float* qr = draft_probs.data() + (static_cast<size_t>(b) * K + t) * V;
      for (int v = 0; v < V; ++v) {
        const float pv = ((v % 97) == 0) ? 1.0f : 0.01f;
        const float qv = ((v % 89) == 0) ? 1.0f : 0.01f;
        pr[v] = pv;
        qr[v] = qv;
        sum_p += pv;
        sum_q += qv;
      }
      for (int v = 0; v < V; ++v) {
        pr[v] /= static_cast<float>(sum_p);
        qr[v] /= static_cast<float>(sum_q);
      }
    }
    float* pb = target_probs.data() + (static_cast<size_t>(b) * (K + 1) + K) * V;
    double sum_pb = 0.0;
    for (int v = 0; v < V; ++v) {
      pb[v] = (v == ((b * 13) % V)) ? 0.5f : (0.5f / static_cast<float>(V - 1));
      sum_pb += pb[v];
    }
    for (int v = 0; v < V; ++v) pb[v] /= static_cast<float>(sum_pb);
  }

  DeviceBuf<int32_t> d_dt(draft_tokens.size()), d_out(batch * (K + 1)), d_lens(batch);
  DeviceBuf<float> d_p(target_probs.size()), d_q(draft_probs.size());
  DeviceBuf<float> d_ua(u_acc.size()), d_ur(u_res.size()), d_ub(u_bon.size());
  d_dt.copy_from_host(draft_tokens.data(), draft_tokens.size());
  d_p.copy_from_host(target_probs.data(), target_probs.size());
  d_q.copy_from_host(draft_probs.data(), draft_probs.size());
  d_ua.copy_from_host(u_acc.data(), u_acc.size());
  d_ur.copy_from_host(u_res.data(), u_res.size());
  d_ub.copy_from_host(u_bon.data(), u_bon.size());

  // Parity check for stochastic + greedy against CPU reference
  for (int greedy_mode = 0; greedy_mode <= 1; ++greedy_mode) {
    specdec::cuda::launch_speculative_verify(
        d_dt.ptr, d_p.ptr, d_q.ptr, d_ua.ptr, d_ur.ptr, d_ub.ptr,
        d_out.ptr, d_lens.ptr, batch, K, V, greedy_mode != 0, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> gpu_out(batch * (K + 1)), gpu_lens(batch);
    d_out.copy_to_host(gpu_out.data(), gpu_out.size());
    d_lens.copy_to_host(gpu_lens.data(), gpu_lens.size());

    for (int b = 0; b < batch; ++b) {
      std::vector<int32_t> cpu_out(K + 1, 0);
      const int32_t cpu_len = specdec_verify_draft_tokens(
          draft_tokens.data() + b * K,
          target_probs.data() + static_cast<size_t>(b) * (K + 1) * V,
          draft_probs.data() + static_cast<size_t>(b) * K * V,
          u_acc.data() + b * K,
          u_res.data() + b * K,
          u_bon[b],
          cpu_out.data(),
          K,
          V,
          greedy_mode);
      BENCH_CHECK(gpu_lens[b] == cpu_len);
      for (int i = 0; i < cpu_len; ++i) {
        BENCH_CHECK(gpu_out[b * (K + 1) + i] == cpu_out[i]);
      }
    }
  }

  out_greedy_us = time_cuda_kernel_us([&]() {
    specdec::cuda::launch_speculative_verify(
        d_dt.ptr, d_p.ptr, d_q.ptr, d_ua.ptr, d_ur.ptr, d_ub.ptr,
        d_out.ptr, d_lens.ptr, batch, K, V, true, stream);
  }, 10, 100, stream);

  out_stochastic_us = time_cuda_kernel_us([&]() {
    specdec::cuda::launch_speculative_verify(
        d_dt.ptr, d_p.ptr, d_q.ptr, d_ua.ptr, d_ur.ptr, d_ub.ptr,
        d_out.ptr, d_lens.ptr, batch, K, V, false, stream);
  }, 10, 100, stream);
}

} // namespace

int main() {
  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  BENCH_CHECK(dev_count > 0);
  CUDA_CHECK(cudaSetDevice(0));

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int mem_clk_khz = 0;
  cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0);
  const double peak_bw_gbps =
      2.0 * (static_cast<double>(mem_clk_khz) * 1e3) * (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1e9;

  std::printf(
      "[cuda_device] name=\"%s\" cc=%d.%d sms=%d bus_bits=%d mem_clk_khz=%d peak_hbm_gbps=%.2f "
      "max_threads_per_sm=%d regs_per_sm=%d smem_per_sm=%zu\n",
      prop.name, prop.major, prop.minor, prop.multiProcessorCount,
      prop.memoryBusWidth, mem_clk_khz, peak_bw_gbps,
      prop.maxThreadsPerMultiProcessor, prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor);

  const int max_warps_per_sm = prop.maxThreadsPerMultiProcessor / 32;
  const int blk_attn_i4_64 = specdec::cuda::query_paged_attn_max_active_blocks(false, 64);
  const int blk_attn_i4_128 = specdec::cuda::query_paged_attn_max_active_blocks(false, 128);
  const int blk_attn_i8_128 = specdec::cuda::query_paged_attn_max_active_blocks(true, 128);
  const int blk_gemv = specdec::cuda::query_w4a16_gemv_max_active_blocks();
  const int blk_verify = specdec::cuda::query_spec_verify_max_active_blocks();

  const double occ_attn_i4_64 = (blk_attn_i4_64 * 8.0 * 100.0) / max_warps_per_sm;
  const double occ_attn_i4_128 = (blk_attn_i4_128 * 8.0 * 100.0) / max_warps_per_sm;
  const double occ_attn_i8_128 = (blk_attn_i8_128 * 8.0 * 100.0) / max_warps_per_sm;
  const double occ_gemv = (blk_gemv * 8.0 * 100.0) / max_warps_per_sm;
  const double occ_verify = (blk_verify * 8.0 * 100.0) / max_warps_per_sm;

  std::printf(
      "[cuda_occupancy] attn_i4_d64=%d blk (%.1f%%) attn_i4_d128=%d blk (%.1f%%) "
      "attn_i8_d128=%d blk (%.1f%%) w4a16_gemv=%d blk (%.1f%%) spec_verify=%d blk (%.1f%%)\n",
      blk_attn_i4_64, occ_attn_i4_64, blk_attn_i4_128, occ_attn_i4_128,
      blk_attn_i8_128, occ_attn_i8_128, blk_gemv, occ_gemv, blk_verify, occ_verify);

  cudaStream_t stream{};
  CUDA_CHECK(cudaStreamCreate(&stream));

  // Verify parity on d=64 and d=128 before benchmarking sweep
  AttnBenchRow r_p64{};
  test_and_bench_paged_attn(false, 2, 8, 2, 64, 48, true, stream, r_p64);
  std::printf("[cuda_parity] paged_attn_int4 d=64 max_abs_err=%.6f PASS\n", r_p64.max_abs_err);

  AttnBenchRow r_p128_i8{};
  test_and_bench_paged_attn(true, 2, 8, 2, 128, 48, true, stream, r_p128_i8);
  std::printf("[cuda_parity] paged_attn_int8 d=128 max_abs_err=%.6f PASS\n", r_p128_i8.max_abs_err);

  std::vector<AttnBenchRow> attn_rows;
  for (int seq_len : {128, 512, 1024, 2048}) {
    AttnBenchRow row{};
    test_and_bench_paged_attn(false, 8, 32, 8, 128, seq_len, seq_len == 128, stream, row);
    std::printf(
        "[cuda_bench] %s b=8 qh=32 kvh=8 d=128 seq=%d lat=%.2fus bw=%.2fGB/s (%.1f%% peak) err=%.5f\n",
        row.kind, row.seq_len, row.latency_us, row.bw_gbps, (row.bw_gbps * 100.0) / peak_bw_gbps, row.max_abs_err);
    attn_rows.push_back(row);
  }
  for (int seq_len : {512, 2048}) {
    AttnBenchRow row{};
    test_and_bench_paged_attn(true, 8, 32, 8, 128, seq_len, false, stream, row);
    std::printf(
        "[cuda_bench] %s b=8 qh=32 kvh=8 d=128 seq=%d lat=%.2fus bw=%.2fGB/s (%.1f%% peak)\n",
        row.kind, row.seq_len, row.latency_us, row.bw_gbps, (row.bw_gbps * 100.0) / peak_bw_gbps);
    attn_rows.push_back(row);
  }

  std::vector<GemvBenchRow> gemv_rows(2);
  test_and_bench_gemv(4096, 4096, true, stream, gemv_rows[0]);
  std::printf(
      "[cuda_bench] w4a16_gemv N=4096 K=4096 lat=%.2fus bw=%.2fGB/s (%.1f%% peak) err=%.5f\n",
      gemv_rows[0].latency_us, gemv_rows[0].bw_gbps, (gemv_rows[0].bw_gbps * 100.0) / peak_bw_gbps,
      gemv_rows[0].max_abs_err);
  test_and_bench_gemv(11008, 4096, false, stream, gemv_rows[1]);
  std::printf(
      "[cuda_bench] w4a16_gemv N=11008 K=4096 lat=%.2fus bw=%.2fGB/s (%.1f%% peak)\n",
      gemv_rows[1].latency_us, gemv_rows[1].bw_gbps, (gemv_rows[1].bw_gbps * 100.0) / peak_bw_gbps);

  double eager_cpu_us = 0.0, eager_gpu_us = 0.0, graph_cpu_us = 0.0, graph_gpu_us = 0.0;
  measure_gemv_graph_vs_eager(4096, 4096, stream, eager_cpu_us, eager_gpu_us, graph_cpu_us, graph_gpu_us);
  std::printf(
      "[cuda_launch] gemv_4096x4096 eager_cpu=%.2fus eager_gpu=%.2fus cuda_graph_cpu=%.2fus cuda_graph_gpu=%.2fus\n",
      eager_cpu_us, eager_gpu_us, graph_cpu_us, graph_gpu_us);

  double verify_greedy_us = 0.0, verify_stoch_us = 0.0;
  test_and_bench_spec_verify(stream, verify_greedy_us, verify_stoch_us);
  std::printf(
      "[cuda_bench] speculative_verify b=16 K=6 V=32000 greedy=%.2fus stochastic=%.2fus PASS\n",
      verify_greedy_us, verify_stoch_us);

  CUDA_CHECK(cudaStreamDestroy(stream));

  // Emit structured JSON block
  std::printf("\n=== CUDA_BENCH_JSON_START ===\n");
  std::printf("{\n");
  std::printf(
      "  \"device\": {\"name\": \"%s\", \"cc\": \"%d.%d\", \"sm_count\": %d, \"bus_bits\": %d, \"mem_clk_khz\": %d, \"peak_hbm_gbps\": %.2f},\n",
      prop.name, prop.major, prop.minor, prop.multiProcessorCount,
      prop.memoryBusWidth, mem_clk_khz, peak_bw_gbps);
  std::printf(
      "  \"occupancy\": {\"attn_i4_d64_pct\": %.1f, \"attn_i4_d128_pct\": %.1f, \"attn_i8_d128_pct\": %.1f, \"w4a16_gemv_pct\": %.1f, \"spec_verify_pct\": %.1f},\n",
      occ_attn_i4_64, occ_attn_i4_128, occ_attn_i8_128, occ_gemv, occ_verify);
  std::printf("  \"attention\": [\n");
  for (size_t i = 0; i < attn_rows.size(); ++i) {
    const auto& r = attn_rows[i];
    std::printf(
        "    {\"kind\": \"%s\", \"batch\": %d, \"q_heads\": %d, \"kv_heads\": %d, \"head_dim\": %d, \"seq_len\": %d, \"latency_us\": %.3f, \"bw_gbps\": %.2f, \"max_abs_err\": %.6f}%s\n",
        r.kind, r.batch, r.num_q_heads, r.num_kv_heads, r.head_dim, r.seq_len,
        r.latency_us, r.bw_gbps, r.max_abs_err, (i + 1 < attn_rows.size()) ? "," : "");
  }
  std::printf("  ],\n");
  std::printf("  \"w4a16_gemv\": [\n");
  for (size_t i = 0; i < gemv_rows.size(); ++i) {
    const auto& r = gemv_rows[i];
    std::printf(
        "    {\"n\": %d, \"k\": %d, \"latency_us\": %.3f, \"bw_gbps\": %.2f, \"max_abs_err\": %.6f}%s\n",
        r.n, r.k, r.latency_us, r.bw_gbps, r.max_abs_err, (i + 1 < gemv_rows.size()) ? "," : "");
  }
  std::printf("  ],\n");
  std::printf(
      "  \"launch_overhead\": {\"eager_cpu_us\": %.3f, \"eager_gpu_us\": %.3f, \"cuda_graph_cpu_us\": %.3f, \"cuda_graph_gpu_us\": %.3f},\n",
      eager_cpu_us, eager_gpu_us, graph_cpu_us, graph_gpu_us);
  std::printf(
      "  \"speculative_verify\": {\"batch\": 16, \"draft_len\": 6, \"vocab_size\": 32000, \"greedy_us\": %.3f, \"stochastic_us\": %.3f}\n",
      verify_greedy_us, verify_stoch_us);
  std::printf("}\n=== CUDA_BENCH_JSON_END ===\n");
  return 0;
}
