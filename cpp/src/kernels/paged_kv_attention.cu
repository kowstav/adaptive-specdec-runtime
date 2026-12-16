#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace specdec {
namespace cuda {

namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ float fast_expf(float x) {
  return __expf(x);
}

} // namespace

// Fused Paged GQA Attention with On-The-Fly INT4 KV Dequantization.
// k_cache / v_cache layout: [num_blocks, num_kv_heads, block_size, head_dim / 2] (uint8_t)
// scales / zeros layout:    [num_blocks, num_kv_heads, block_size, head_dim / 16] (half)
template <int HEAD_DIM, int BLOCK_SIZE, int GROUP_SIZE>
__global__ void __launch_bounds__(kThreadsPerBlock, 4)
fused_paged_attn_dequant_int4_kernel(
    const half* __restrict__ q,            // [batch, num_q_heads, HEAD_DIM]
    const uint8_t* __restrict__ k_cache,   // packed INT4
    const uint8_t* __restrict__ v_cache,   // packed INT4
    const half* __restrict__ k_scales,
    const half* __restrict__ k_zeros,
    const half* __restrict__ v_scales,
    const half* __restrict__ v_zeros,
    const int32_t* __restrict__ block_tables, // [batch, max_blocks_per_seq]
    const int32_t* __restrict__ seq_lens,     // [batch]
    half* __restrict__ out,                   // [batch, num_q_heads, HEAD_DIM]
    int32_t max_blocks_per_seq,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    float softmax_scale) {
  static_assert(HEAD_DIM == 64 || HEAD_DIM == 128, "Supported head_dim is 64 or 128");
  static_assert(BLOCK_SIZE == 16, "Supported block_size is 16");
  constexpr int kPackedBytes = HEAD_DIM / 2;
  constexpr int kNumGroups = HEAD_DIM / GROUP_SIZE;
  constexpr int kElemsPerThread = HEAD_DIM / 32; // 2 for dim=64, 4 for dim=128

  const int32_t batch_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  if (q_head >= num_q_heads) {
    return;
  }

  const int32_t seq_len = seq_lens[batch_idx];
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  __shared__ float smem_q[HEAD_DIM];
  __shared__ float smem_acc[HEAD_DIM];
  __shared__ float smem_scores[BLOCK_SIZE];
  __shared__ float smem_v_accum[kWarpsPerBlock][HEAD_DIM];
  __shared__ float smem_running_max;
  __shared__ float smem_running_sum;

  const half* q_ptr = q + (static_cast<int64_t>(batch_idx) * num_q_heads + q_head) * HEAD_DIM;
  half* out_ptr = out + (static_cast<int64_t>(batch_idx) * num_q_heads + q_head) * HEAD_DIM;

  for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
    smem_q[d] = __half2float(q_ptr[d]) * softmax_scale;
    smem_acc[d] = 0.0f;
  }
  if (tid == 0) {
    smem_running_max = -1e30f;
    smem_running_sum = 0.0f;
  }
  __syncthreads();

  if (seq_len <= 0) {
    for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
      out_ptr[d] = __float2half(0.0f);
    }
    return;
  }

  // Load thread-local scaled Q elements into registers.
  float q_reg[kElemsPerThread];
  #pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const int d = lane_id * kElemsPerThread + i;
    q_reg[i] = smem_q[d];
  }

  const int32_t num_logical_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const int32_t* req_blocks = block_tables + static_cast<int64_t>(batch_idx) * max_blocks_per_seq;

  for (int32_t lb = 0; lb < num_logical_blocks; ++lb) {
    const int32_t phys_block = req_blocks[lb];
    const int32_t tok_start = lb * BLOCK_SIZE;
    const int32_t valid_tokens = min(BLOCK_SIZE, seq_len - tok_start);

    // Step 1: Parallel QK^T across the 8 warps (each warp handles 2 tokens per KV block).
    for (int t_in_blk = warp_id; t_in_blk < BLOCK_SIZE; t_in_blk += kWarpsPerBlock) {
      float score = -1e30f;
      if (t_in_blk < valid_tokens) {
        const int64_t slot =
            (static_cast<int64_t>(phys_block) * num_kv_heads + kv_head) * BLOCK_SIZE + t_in_blk;
        const uint8_t* k_row = k_cache + slot * kPackedBytes;
        const half* ks_row = k_scales + slot * kNumGroups;
        const half* kz_row = k_zeros + slot * kNumGroups;

        float dot = 0.0f;
        const int d_base = lane_id * kElemsPerThread;
        if constexpr (kElemsPerThread == 2) {
          const uint8_t packed = k_row[d_base >> 1];
          const int g = d_base / GROUP_SIZE;
          const float scale = __half2float(ks_row[g]);
          const float zero = __half2float(kz_row[g]);
          const float k0 = static_cast<float>(packed & 0x0Fu) * scale + zero;
          const float k1 = static_cast<float>((packed >> 4) & 0x0Fu) * scale + zero;
          dot = q_reg[0] * k0 + q_reg[1] * k1;
        } else {
          // kElemsPerThread == 4 (HEAD_DIM == 128) -> load 2 contiguous bytes cleanly
          const uint16_t packed2 = *reinterpret_cast<const uint16_t*>(k_row + (d_base >> 1));
          const int g = d_base / GROUP_SIZE;
          const float scale = __half2float(ks_row[g]);
          const float zero = __half2float(kz_row[g]);
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t nib = (packed2 >> (4 * i)) & 0x0Fu;
            const float kv = static_cast<float>(nib) * scale + zero;
            dot += q_reg[i] * kv;
          }
        }
        score = warp_reduce_sum(dot);
      }
      if (lane_id == 0) {
        smem_scores[t_in_blk] = score;
      }
    }
    __syncthreads();

    // Step 2: Compute block local max and softmax update across warp 0.
    __shared__ float smem_rescale;
    if (warp_id == 0 && lane_id < BLOCK_SIZE) {
      float s = (lane_id < valid_tokens) ? smem_scores[lane_id] : -1e30f;
      float bmax = s;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor_sync(0x0000FFFFu, bmax, off));
      }
      const float prev_max = smem_running_max;
      __syncwarp(0x0000FFFFu);
      const float new_max = fmaxf(prev_max, bmax);
      const float rescale = fast_expf(prev_max - new_max);
      const float prob = (lane_id < valid_tokens) ? fast_expf(s - new_max) : 0.0f;
      smem_scores[lane_id] = prob;

      float bsum = prob;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        bsum += __shfl_xor_sync(0x0000FFFFu, bsum, off);
      }
      if (lane_id == 0) {
        smem_rescale = rescale;
        smem_running_sum = smem_running_sum * rescale + bsum;
        smem_running_max = new_max;
      }
    }
    __syncthreads();

    // Step 3: Accumulate weighted V with fused INT4 dequantization across warps.
    float v_acc[kElemsPerThread];
    #pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      v_acc[i] = 0.0f;
    }

    for (int t_in_blk = warp_id; t_in_blk < valid_tokens; t_in_blk += kWarpsPerBlock) {
      const float w = smem_scores[t_in_blk];
      const int64_t slot =
          (static_cast<int64_t>(phys_block) * num_kv_heads + kv_head) * BLOCK_SIZE + t_in_blk;
      const uint8_t* v_row = v_cache + slot * kPackedBytes;
      const half* vs_row = v_scales + slot * kNumGroups;
      const half* vz_row = v_zeros + slot * kNumGroups;

      const int d_base = lane_id * kElemsPerThread;
      const int g = d_base / GROUP_SIZE;
      const float scale = __half2float(vs_row[g]);
      const float zero = __half2float(vz_row[g]);

      if constexpr (kElemsPerThread == 2) {
        const uint8_t packed = v_row[d_base >> 1];
        v_acc[0] += w * (static_cast<float>(packed & 0x0Fu) * scale + zero);
        v_acc[1] += w * (static_cast<float>((packed >> 4) & 0x0Fu) * scale + zero);
      } else {
        const uint16_t packed2 = *reinterpret_cast<const uint16_t*>(v_row + (d_base >> 1));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t nib = (packed2 >> (4 * i)) & 0x0Fu;
          v_acc[i] += w * (static_cast<float>(nib) * scale + zero);
        }
      }
    }

    #pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      smem_v_accum[warp_id][lane_id * kElemsPerThread + i] = v_acc[i];
    }
    __syncthreads();

    const float rescale = smem_rescale;
    for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
      float sum_warps = smem_acc[d] * rescale;
      #pragma unroll
      for (int w = 0; w < kWarpsPerBlock; ++w) {
        sum_warps += smem_v_accum[w][d];
      }
      smem_acc[d] = sum_warps;
    }
    __syncthreads();
  }

  const float inv_sum = (smem_running_sum > 0.0f) ? (1.0f / smem_running_sum) : 0.0f;
  for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
    out_ptr[d] = __float2half(smem_acc[d] * inv_sum);
  }
}

// Fused Paged GQA Attention with On-The-Fly INT8 Symmetric KV Dequantization.
template <int HEAD_DIM, int BLOCK_SIZE, int GROUP_SIZE>
__global__ void __launch_bounds__(kThreadsPerBlock, 4)
fused_paged_attn_dequant_int8_kernel(
    const half* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    half* __restrict__ out,
    int32_t max_blocks_per_seq,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    float softmax_scale) {
  static_assert(HEAD_DIM == 64 || HEAD_DIM == 128, "Supported head_dim is 64 or 128");
  static_assert(BLOCK_SIZE == 16, "Supported block_size is 16");
  constexpr int kNumGroups = HEAD_DIM / GROUP_SIZE;
  constexpr int kElemsPerThread = HEAD_DIM / 32;

  const int32_t batch_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  if (q_head >= num_q_heads) {
    return;
  }

  const int32_t seq_len = seq_lens[batch_idx];
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  __shared__ float smem_q[HEAD_DIM];
  __shared__ float smem_acc[HEAD_DIM];
  __shared__ float smem_scores[BLOCK_SIZE];
  __shared__ float smem_v_accum[kWarpsPerBlock][HEAD_DIM];
  __shared__ float smem_running_max;
  __shared__ float smem_running_sum;

  const half* q_ptr = q + (static_cast<int64_t>(batch_idx) * num_q_heads + q_head) * HEAD_DIM;
  half* out_ptr = out + (static_cast<int64_t>(batch_idx) * num_q_heads + q_head) * HEAD_DIM;

  for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
    smem_q[d] = __half2float(q_ptr[d]) * softmax_scale;
    smem_acc[d] = 0.0f;
  }
  if (tid == 0) {
    smem_running_max = -1e30f;
    smem_running_sum = 0.0f;
  }
  __syncthreads();

  if (seq_len <= 0) {
    for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
      out_ptr[d] = __float2half(0.0f);
    }
    return;
  }

  float q_reg[kElemsPerThread];
  #pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    q_reg[i] = smem_q[lane_id * kElemsPerThread + i];
  }

  const int32_t num_logical_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const int32_t* req_blocks = block_tables + static_cast<int64_t>(batch_idx) * max_blocks_per_seq;

  for (int32_t lb = 0; lb < num_logical_blocks; ++lb) {
    const int32_t phys_block = req_blocks[lb];
    const int32_t tok_start = lb * BLOCK_SIZE;
    const int32_t valid_tokens = min(BLOCK_SIZE, seq_len - tok_start);

    for (int t_in_blk = warp_id; t_in_blk < BLOCK_SIZE; t_in_blk += kWarpsPerBlock) {
      float score = -1e30f;
      if (t_in_blk < valid_tokens) {
        const int64_t slot =
            (static_cast<int64_t>(phys_block) * num_kv_heads + kv_head) * BLOCK_SIZE + t_in_blk;
        const int8_t* k_row = k_cache + slot * HEAD_DIM;
        const half* ks_row = k_scales + slot * kNumGroups;

        const int d_base = lane_id * kElemsPerThread;
        const float scale = __half2float(ks_row[d_base / GROUP_SIZE]);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
          dot += q_reg[i] * (static_cast<float>(k_row[d_base + i]) * scale);
        }
        score = warp_reduce_sum(dot);
      }
      if (lane_id == 0) {
        smem_scores[t_in_blk] = score;
      }
    }
    __syncthreads();

    __shared__ float smem_rescale;
    if (warp_id == 0 && lane_id < BLOCK_SIZE) {
      float s = (lane_id < valid_tokens) ? smem_scores[lane_id] : -1e30f;
      float bmax = s;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor_sync(0x0000FFFFu, bmax, off));
      }
      const float prev_max = smem_running_max;
      __syncwarp(0x0000FFFFu);
      const float new_max = fmaxf(prev_max, bmax);
      const float rescale = fast_expf(prev_max - new_max);
      const float prob = (lane_id < valid_tokens) ? fast_expf(s - new_max) : 0.0f;
      smem_scores[lane_id] = prob;

      float bsum = prob;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        bsum += __shfl_xor_sync(0x0000FFFFu, bsum, off);
      }
      if (lane_id == 0) {
        smem_rescale = rescale;
        smem_running_sum = smem_running_sum * rescale + bsum;
        smem_running_max = new_max;
      }
    }
    __syncthreads();

    float v_acc[kElemsPerThread];
    #pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      v_acc[i] = 0.0f;
    }

    for (int t_in_blk = warp_id; t_in_blk < valid_tokens; t_in_blk += kWarpsPerBlock) {
      const float w = smem_scores[t_in_blk];
      const int64_t slot =
          (static_cast<int64_t>(phys_block) * num_kv_heads + kv_head) * BLOCK_SIZE + t_in_blk;
      const int8_t* v_row = v_cache + slot * HEAD_DIM;
      const half* vs_row = v_scales + slot * kNumGroups;

      const int d_base = lane_id * kElemsPerThread;
      const float scale = __half2float(vs_row[d_base / GROUP_SIZE]);
      #pragma unroll
      for (int i = 0; i < kElemsPerThread; ++i) {
        v_acc[i] += w * (static_cast<float>(v_row[d_base + i]) * scale);
      }
    }

    #pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
      smem_v_accum[warp_id][lane_id * kElemsPerThread + i] = v_acc[i];
    }
    __syncthreads();

    const float rescale = smem_rescale;
    for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
      float sum_warps = smem_acc[d] * rescale;
      #pragma unroll
      for (int w = 0; w < kWarpsPerBlock; ++w) {
        sum_warps += smem_v_accum[w][d];
      }
      smem_acc[d] = sum_warps;
    }
    __syncthreads();
  }

  const float inv_sum = (smem_running_sum > 0.0f) ? (1.0f / smem_running_sum) : 0.0f;
  for (int d = tid; d < HEAD_DIM; d += kThreadsPerBlock) {
    out_ptr[d] = __float2half(smem_acc[d] * inv_sum);
  }
}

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
    cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(num_q_heads), static_cast<uint32_t>(batch_size), 1u);
  const dim3 block(kThreadsPerBlock, 1u, 1u);
  if (head_dim == 128) {
    fused_paged_attn_dequant_int4_kernel<128, 16, 16><<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, k_scales, k_zeros, v_scales, v_zeros,
        block_tables, seq_lens, out, max_blocks_per_seq, num_kv_heads, num_q_heads, softmax_scale);
  } else {
    fused_paged_attn_dequant_int4_kernel<64, 16, 16><<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, k_scales, k_zeros, v_scales, v_zeros,
        block_tables, seq_lens, out, max_blocks_per_seq, num_kv_heads, num_q_heads, softmax_scale);
  }
}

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
    cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(num_q_heads), static_cast<uint32_t>(batch_size), 1u);
  const dim3 block(kThreadsPerBlock, 1u, 1u);
  if (head_dim == 128) {
    fused_paged_attn_dequant_int8_kernel<128, 16, 16><<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, k_scales, v_scales,
        block_tables, seq_lens, out, max_blocks_per_seq, num_kv_heads, num_q_heads, softmax_scale);
  } else {
    fused_paged_attn_dequant_int8_kernel<64, 16, 16><<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, k_scales, v_scales,
        block_tables, seq_lens, out, max_blocks_per_seq, num_kv_heads, num_q_heads, softmax_scale);
  }
}

int query_paged_attn_max_active_blocks(bool is_int8, int head_dim) {
  int max_blocks = 0;
  if (is_int8) {
    if (head_dim == 128) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks, fused_paged_attn_dequant_int8_kernel<128, 16, 16>, kThreadsPerBlock, 0);
    } else {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks, fused_paged_attn_dequant_int8_kernel<64, 16, 16>, kThreadsPerBlock, 0);
    }
  } else {
    if (head_dim == 128) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks, fused_paged_attn_dequant_int4_kernel<128, 16, 16>, kThreadsPerBlock, 0);
    } else {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks, fused_paged_attn_dequant_int4_kernel<64, 16, 16>, kThreadsPerBlock, 0);
    }
  }
  return max_blocks;
}

} // namespace cuda
} // namespace specdec
