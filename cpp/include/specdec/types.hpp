#pragma once

#include <cstdint>

namespace specdec {

enum class KvDtype : uint8_t {
  FP16 = 0,
  INT8 = 1,
  INT4 = 2,
};

struct PagedKvConfig {
  int32_t block_size = 16;
  int32_t num_kv_heads = 4;
  int32_t num_q_heads = 8;
  int32_t head_dim = 64;   // Supported: 64 or 128
  int32_t group_size = 16; // Elements per quant scale/zero group
  KvDtype dtype = KvDtype::INT4;

  [[nodiscard]] constexpr int32_t num_groups() const noexcept {
    return head_dim / group_size;
  }

  [[nodiscard]] constexpr int32_t gqa_ratio() const noexcept {
    return num_q_heads / num_kv_heads;
  }

  [[nodiscard]] constexpr int32_t packed_k_bytes_per_token() const noexcept {
    return dtype == KvDtype::INT4 ? (head_dim / 2)
         : (dtype == KvDtype::INT8 ? head_dim : head_dim * 2);
  }
};

struct SpecVerifyParams {
  int32_t draft_len = 0;
  int32_t vocab_size = 0;
  bool greedy = false;
  float eps = 1e-9f;
};

struct KernelLaunchConfig {
  int32_t threads_per_block = 256;
  int32_t warps_per_block = 8;
  int32_t shared_mem_bytes = 0;
};

} // namespace specdec
