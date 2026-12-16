#include <cuda_runtime.h>
#include <cstdint>

namespace specdec {
namespace cuda {

namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr int kThreadsPerBlock = 256;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, off);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val, int32_t& idx) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float other_val = __shfl_xor_sync(kFullMask, val, off);
    const int32_t other_idx = __shfl_xor_sync(kFullMask, idx, off);
    if (other_val > val || (other_val == val && other_idx < idx)) {
      val = other_val;
      idx = other_idx;
    }
  }
  return val;
}

} // namespace

// Parallel batched lossless speculative verification kernel.
// One block verifies one request (`blockIdx.x == batch_idx`).
// Evaluates draft rejection mask in parallel across draft positions, finds the
// first rejected position via warp ballot (`__ffs(__ballot_sync(...))`), and computes
// residual/bonus token on device.
__global__ void __launch_bounds__(kThreadsPerBlock, 4)
speculative_verify_kernel(
    const int32_t* __restrict__ draft_tokens,    // [batch, draft_len]
    const float* __restrict__ target_probs,      // [batch, draft_len + 1, vocab_size]
    const float* __restrict__ draft_probs,       // [batch, draft_len, vocab_size]
    const float* __restrict__ uniform_accept,    // [batch, draft_len]
    const float* __restrict__ uniform_res,       // [batch, draft_len]
    const float* __restrict__ uniform_bonus,     // [batch]
    int32_t* __restrict__ out_tokens,            // [batch, draft_len + 1]
    int32_t* __restrict__ out_accepted_lens,     // [batch]
    int32_t draft_len,
    int32_t vocab_size,
    int32_t greedy) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  const int32_t* req_draft = draft_tokens + static_cast<int64_t>(b) * draft_len;
  const float* req_p = target_probs + static_cast<int64_t>(b) * (draft_len + 1) * vocab_size;
  const float* req_q = draft_probs + static_cast<int64_t>(b) * draft_len * vocab_size;
  const float* req_u = uniform_accept + static_cast<int64_t>(b) * draft_len;
  const float* req_ures = uniform_res + static_cast<int64_t>(b) * draft_len;
  int32_t* req_out = out_tokens + static_cast<int64_t>(b) * (draft_len + 1);

  __shared__ int32_t smem_first_reject;
  __shared__ float smem_warp_val[kThreadsPerBlock / 32];
  __shared__ int32_t smem_warp_idx[kThreadsPerBlock / 32];

  if (tid == 0) {
    smem_first_reject = draft_len;
  }
  __syncthreads();

  // Phase 1: Parallel acceptance decision over draft positions (warp 0 handles K <= 32).
  if (warp_id == 0) {
    bool rejected = false;
    if (lane_id < draft_len && greedy == 0) {
      const int32_t tok = req_draft[lane_id];
      const float pt = req_p[static_cast<int64_t>(lane_id) * vocab_size + tok];
      const float qt = fmaxf(req_q[static_cast<int64_t>(lane_id) * vocab_size + tok], 1e-9f);
      const float alpha = fminf(1.0f, pt / qt);
      rejected = (req_u[lane_id] > alpha);
    }
    if (greedy == 0) {
      const uint32_t mask = __ballot_sync(kFullMask, rejected);
      if (lane_id == 0 && mask != 0u) {
        smem_first_reject = __ffs(static_cast<int>(mask)) - 1;
      }
    }
  }
  __syncthreads();

  if (greedy != 0) {
    // Check each position's parallel argmax cleanly.
    for (int32_t t = 0; t < draft_len; ++t) {
      const float* p_row = req_p + static_cast<int64_t>(t) * vocab_size;
      float local_max = -1e30f;
      int32_t local_idx = vocab_size;
      for (int32_t v = tid; v < vocab_size; v += kThreadsPerBlock) {
        const float val = p_row[v];
        if (val > local_max || (val == local_max && v < local_idx)) {
          local_max = val;
          local_idx = v;
        }
      }
      local_max = warp_reduce_max(local_max, local_idx);
      if (lane_id == 0) {
        smem_warp_val[warp_id] = local_max;
        smem_warp_idx[warp_id] = local_idx;
      }
      __syncthreads();

      if (tid == 0) {
        float best_val = smem_warp_val[0];
        int32_t best_idx = smem_warp_idx[0];
        for (int w = 1; w < kThreadsPerBlock / 32; ++w) {
          if (smem_warp_val[w] > best_val ||
              (smem_warp_val[w] == best_val && smem_warp_idx[w] < best_idx)) {
            best_val = smem_warp_val[w];
            best_idx = smem_warp_idx[w];
          }
        }
        if (req_draft[t] == best_idx) {
          req_out[t] = best_idx;
        } else {
          req_out[t] = best_idx;
          smem_first_reject = t;
        }
      }
      __syncthreads();
      if (smem_first_reject < draft_len) {
        if (tid == 0) {
          out_accepted_lens[b] = smem_first_reject + 1;
        }
        return;
      }
    }
    // Bonus greedy token
    const float* p_bonus = req_p + static_cast<int64_t>(draft_len) * vocab_size;
    float local_max = -1e30f;
    int32_t local_idx = vocab_size;
    for (int32_t v = tid; v < vocab_size; v += kThreadsPerBlock) {
      const float val = p_bonus[v];
      if (val > local_max || (val == local_max && v < local_idx)) {
        local_max = val;
        local_idx = v;
      }
    }
    local_max = warp_reduce_max(local_max, local_idx);
    if (lane_id == 0) {
      smem_warp_val[warp_id] = local_max;
      smem_warp_idx[warp_id] = local_idx;
    }
    __syncthreads();
    if (tid == 0) {
      float best_val = smem_warp_val[0];
      int32_t best_idx = smem_warp_idx[0];
      for (int w = 1; w < kThreadsPerBlock / 32; ++w) {
        if (smem_warp_val[w] > best_val ||
            (smem_warp_val[w] == best_val && smem_warp_idx[w] < best_idx)) {
          best_val = smem_warp_val[w];
          best_idx = smem_warp_idx[w];
        }
      }
      req_out[draft_len] = best_idx;
      out_accepted_lens[b] = draft_len + 1;
    }
    return;
  }

  // Stochastic path: copy accepted prefix in parallel.
  const int32_t first_rej = smem_first_reject;
  for (int32_t t = tid; t < first_rej; t += kThreadsPerBlock) {
    req_out[t] = req_draft[t];
  }
  __syncthreads();

  if (first_rej < draft_len) {
    // Compute residual sum in parallel, then draw corrected token.
    const float* p_row = req_p + static_cast<int64_t>(first_rej) * vocab_size;
    const float* q_row = req_q + static_cast<int64_t>(first_rej) * vocab_size;
    float local_sum = 0.0f;
    for (int32_t v = tid; v < vocab_size; v += kThreadsPerBlock) {
      local_sum += fmaxf(0.0f, p_row[v] - q_row[v]);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane_id == 0) {
      smem_warp_val[warp_id] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
      float res_sum = 0.0f;
      for (int w = 0; w < kThreadsPerBlock / 32; ++w) {
        res_sum += smem_warp_val[w];
      }
      const float target_u = req_ures[first_rej];
      int32_t sampled = 0;
      if (res_sum > 1e-9f) {
        const float inv = 1.0f / res_sum;
        float cdf = 0.0f;
        for (int32_t v = 0; v < vocab_size; ++v) {
          const float r = fmaxf(0.0f, p_row[v] - q_row[v]) * inv;
          if (r > 0.0f) {
            sampled = v;
            cdf += r;
            if (target_u <= cdf) {
              break;
            }
          }
        }
      } else {
        float cdf = 0.0f;
        for (int32_t v = 0; v < vocab_size; ++v) {
          if (p_row[v] > 0.0f) {
            sampled = v;
            cdf += p_row[v];
            if (target_u <= cdf) {
              break;
            }
          }
        }
      }
      req_out[first_rej] = sampled;
      out_accepted_lens[b] = first_rej + 1;
    }
  } else {
    if (tid == 0) {
      const float* p_bonus = req_p + static_cast<int64_t>(draft_len) * vocab_size;
      const float ub = uniform_bonus[b];
      float cdf = 0.0f;
      int32_t sampled = 0;
      for (int32_t v = 0; v < vocab_size; ++v) {
        if (p_bonus[v] > 0.0f) {
          sampled = v;
          cdf += p_bonus[v];
          if (ub <= cdf) {
            break;
          }
        }
      }
      req_out[draft_len] = sampled;
      out_accepted_lens[b] = draft_len + 1;
    }
  }
}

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
    cudaStream_t stream) {
  speculative_verify_kernel<<<static_cast<uint32_t>(batch_size), kThreadsPerBlock, 0, stream>>>(
      draft_tokens, target_probs, draft_probs, uniform_accept, uniform_res, uniform_bonus,
      out_tokens, out_accepted_lens, draft_len, vocab_size, greedy ? 1 : 0);
}

int query_spec_verify_max_active_blocks() {
  int max_blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks, speculative_verify_kernel, kThreadsPerBlock, 0);
  return max_blocks;
}

} // namespace cuda
} // namespace specdec
