#pragma once

#include "specdec/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>

namespace specdec {

inline constexpr int32_t kDefaultBlockSize = 16;
inline constexpr int32_t kDefaultKvGroupSize = 16;
inline constexpr int32_t kDefaultW4GroupSize = 128;

// Quantize a single vector of `group_size` floats into asymmetric INT4 [0, 15]
// packed two values per byte (low nibble = even index, high nibble = odd index).
inline void quantize_int4_group(
    std::span<const float> src,
    std::span<uint8_t> dst_packed,
    float& out_scale,
    float& out_zero) noexcept {
  float vmin = src[0];
  float vmax = src[0];
  for (float v : src) {
    vmin = std::min(vmin, v);
    vmax = std::max(vmax, v);
  }
  const float range = vmax - vmin;
  const float scale = (range > 1e-7f) ? (range / 15.0f) : 1e-7f;
  const float inv_scale = 1.0f / scale;
  out_scale = scale;
  out_zero = vmin;

  const size_t n = src.size();
  for (size_t i = 0; i < n; i += 2) {
    const float q0f = std::round((src[i] - vmin) * inv_scale);
    const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int32_t>(q0f), 0, 15));
    uint8_t q1 = 0;
    if (i + 1 < n) {
      const float q1f = std::round((src[i + 1] - vmin) * inv_scale);
      q1 = static_cast<uint8_t>(std::clamp(static_cast<int32_t>(q1f), 0, 15));
    }
    dst_packed[i / 2] = static_cast<uint8_t>((q1 << 4) | (q0 & 0x0F));
  }
}

// Quantize a vector of `group_size` floats into symmetric INT8 [-127, 127].
inline void quantize_int8_group(
    std::span<const float> src,
    std::span<int8_t> dst_int8,
    float& out_scale) noexcept {
  float amax = 0.0f;
  for (float v : src) {
    amax = std::max(amax, std::abs(v));
  }
  const float scale = (amax > 1e-7f) ? (amax / 127.0f) : 1e-7f;
  const float inv_scale = 1.0f / scale;
  out_scale = scale;
  for (size_t i = 0; i < src.size(); ++i) {
    const int32_t q = static_cast<int32_t>(std::round(src[i] * inv_scale));
    dst_int8[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
  }
}

// Pack 8 unsigned 4-bit integers along K into one uint32_t for W4A16 GEMV.
inline void quantize_w4_row(
    std::span<const float> src_row,
    int32_t group_size,
    std::span<uint32_t> dst_packed,
    std::span<float> out_scales,
    std::span<float> out_zeros) noexcept {
  const int32_t k = static_cast<int32_t>(src_row.size());
  const int32_t groups = k / group_size;
  for (int32_t g = 0; g < groups; ++g) {
    const int32_t base = g * group_size;
    float vmin = src_row[base];
    float vmax = src_row[base];
    for (int32_t j = 1; j < group_size; ++j) {
      vmin = std::min(vmin, src_row[base + j]);
      vmax = std::max(vmax, src_row[base + j]);
    }
    const float range = vmax - vmin;
    const float scale = (range > 1e-7f) ? (range / 15.0f) : 1e-7f;
    const float inv_scale = 1.0f / scale;
    out_scales[g] = scale;
    out_zeros[g] = vmin;

    for (int32_t j = 0; j < group_size; j += 8) {
      uint32_t word = 0;
      for (int32_t lane = 0; lane < 8; ++lane) {
        const int32_t q = static_cast<int32_t>(std::round((src_row[base + j + lane] - vmin) * inv_scale));
        const uint32_t nibble = static_cast<uint32_t>(std::clamp(q, 0, 15));
        word |= (nibble << (4 * lane));
      }
      dst_packed[(base + j) / 8] = word;
    }
  }
}

} // namespace specdec
