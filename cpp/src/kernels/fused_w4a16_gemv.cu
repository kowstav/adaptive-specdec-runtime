#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace specdec {
namespace cuda {

namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr int kThreadsPerBlock = 256;
constexpr int kRowsPerBlock = kThreadsPerBlock / 32; // 8 warps -> 8 output rows per CTA

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, off);
  }
  return val;
}

} // namespace

// Fused W4A16 GEMV kernel for decode (M=1).
// packed_w: [N, K / 8] uint32_t (8 unsigned 4-bit weights per word)
// scales / zeros: [N, K / GROUP_SIZE] half
// x: [K] half, y: [N] half
template <int GROUP_SIZE>
__global__ void __launch_bounds__(kThreadsPerBlock, 4)
fused_w4a16_gemv_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ packed_w,
    const half* __restrict__ scales,
    const half* __restrict__ zeros,
    half* __restrict__ y,
    int32_t n,
    int32_t k) {
  static_assert(GROUP_SIZE == 128, "Fused W4A16 GEMV assumes group_size=128");
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane_id = static_cast<int>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kRowsPerBlock + warp_id;
  if (row >= n) {
    return;
  }

  const int32_t words_per_row = k / 8;
  const int32_t groups_per_row = k / GROUP_SIZE;

  const uint32_t* w_row = packed_w + static_cast<int64_t>(row) * words_per_row;
  const half* s_row = scales + static_cast<int64_t>(row) * groups_per_row;
  const half* z_row = zeros + static_cast<int64_t>(row) * groups_per_row;

  float acc = 0.0f;
  for (int32_t w_idx = lane_id; w_idx < words_per_row; w_idx += 32) {
    const uint32_t packed = w_row[w_idx];
    const int32_t k_base = w_idx * 8;
    const int32_t grp = k_base / GROUP_SIZE;
    const float scale = __half2float(s_row[grp]);
    const float zero = __half2float(z_row[grp]);

    // Vectorized 4x half2 activation load (16 bytes coalesced per thread).
    const half2* x2_ptr = reinterpret_cast<const half2*>(x + k_base);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const half2 xv = x2_ptr[p];
      const float x0 = __low2float(xv);
      const float x1 = __high2float(xv);
      const float w0 = static_cast<float>((packed >> (8 * p)) & 0x0Fu) * scale + zero;
      const float w1 = static_cast<float>((packed >> (8 * p + 4)) & 0x0Fu) * scale + zero;
      acc += w0 * x0 + w1 * x1;
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane_id == 0) {
    y[row] = __float2half(acc);
  }
}

void launch_w4a16_gemv(
    const half* x,
    const uint32_t* packed_w,
    const half* scales,
    const half* zeros,
    half* y,
    int32_t n,
    int32_t k,
    cudaStream_t stream) {
  const int32_t grid_x = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  fused_w4a16_gemv_kernel<128><<<static_cast<uint32_t>(grid_x), kThreadsPerBlock, 0, stream>>>(
      x, packed_w, scales, zeros, y, n, k);
}

int query_w4a16_gemv_max_active_blocks() {
  int max_blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks, fused_w4a16_gemv_kernel<128>, kThreadsPerBlock, 0);
  return max_blocks;
}

} // namespace cuda
} // namespace specdec
