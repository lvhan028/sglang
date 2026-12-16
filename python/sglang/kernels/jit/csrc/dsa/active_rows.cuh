#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang {

// Vectorized 16-byte (uint4) pack/scatter between a paged/row pool and a
// contiguous compact staging buffer. The caller supplies deduplicated ids,
// so each scatter destination has at most one writer. One CTA row maps to
// one id (blockIdx.x), eliminating integer division in the inner loop and
// broadcasting the physical row index across the CTA.
template <typename Index, bool kPack, uint32_t kBlockThreads>
__global__ void dsa_active_rows_kernel(
    uint4* __restrict__ pool,
    const Index* __restrict__ ids,
    uint4* __restrict__ compact,
    uint32_t row_vecs,
    int64_t capacity) {
  const uint64_t row_idx = static_cast<uint64_t>(blockIdx.x);
  const int64_t phys_row = static_cast<int64_t>(ids[row_idx]);
  const bool valid = static_cast<uint64_t>(phys_row) < static_cast<uint64_t>(capacity);
  if constexpr (!kPack) {
    if (!valid) return;
  }

  uint4* __restrict__ compact_row = compact + row_idx * row_vecs;
  uint4* __restrict__ pool_row = valid ? (pool + static_cast<uint64_t>(phys_row) * row_vecs) : nullptr;
  const uint32_t stride = gridDim.y * kBlockThreads;
  uint32_t idx = blockIdx.y * kBlockThreads + threadIdx.x;

  // Unroll 4x to hide global load latency on full pages (4 KB - 72 KB).
  const uint32_t unroll_step = stride * 4;
  for (; idx + stride * 3 < row_vecs; idx += unroll_step) {
    if constexpr (kPack) {
      uint4 v0{}, v1{}, v2{}, v3{};
      if (valid) {
        v0 = pool_row[idx];
        v1 = pool_row[idx + stride];
        v2 = pool_row[idx + stride * 2];
        v3 = pool_row[idx + stride * 3];
      }
      compact_row[idx] = v0;
      compact_row[idx + stride] = v1;
      compact_row[idx + stride * 2] = v2;
      compact_row[idx + stride * 3] = v3;
    } else {
      const uint4 v0 = compact_row[idx];
      const uint4 v1 = compact_row[idx + stride];
      const uint4 v2 = compact_row[idx + stride * 2];
      const uint4 v3 = compact_row[idx + stride * 3];
      pool_row[idx] = v0;
      pool_row[idx + stride] = v1;
      pool_row[idx + stride * 2] = v2;
      pool_row[idx + stride * 3] = v3;
    }
  }
  for (; idx < row_vecs; idx += stride) {
    if constexpr (kPack) {
      compact_row[idx] = valid ? pool_row[idx] : uint4{};
    } else {
      pool_row[idx] = compact_row[idx];
    }
  }
}

template <typename Index, bool kPack>
void launch_dsa_active_rows(
    tvm::ffi::TensorView pool,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView compact,
    uint32_t row_vecs) {
  const int64_t n_rows = ids.size(0);
  const int64_t capacity = pool.size(0);
  auto* pool_ptr = static_cast<uint4*>(pool.data_ptr());
  const auto* ids_ptr = static_cast<const Index*>(ids.data_ptr());
  auto* compact_ptr = static_cast<uint4*>(compact.data_ptr());

  if (row_vecs <= 64) {
    const dim3 grid(static_cast<uint32_t>(n_rows), 1);
    host::LaunchKernel(grid, 64, pool.device())(
        dsa_active_rows_kernel<Index, kPack, 64>, pool_ptr, ids_ptr, compact_ptr, row_vecs, capacity);
    return;
  }
  if (row_vecs <= 128) {
    const dim3 grid(static_cast<uint32_t>(n_rows), 1);
    host::LaunchKernel(grid, 128, pool.device())(
        dsa_active_rows_kernel<Index, kPack, 128>, pool_ptr, ids_ptr, compact_ptr, row_vecs, capacity);
    return;
  }

  // Spread small row counts across multiple CTAs per row to saturate wide GPUs
  // while keeping gridDim.y within CUDA's 65535 limit.
  constexpr uint32_t kBlock = 256;
  constexpr uint32_t kTargetBlocks = 512;
  const uint32_t max_bpr = std::min<uint32_t>(host::div_ceil(row_vecs, kBlock), 65535u);
  const uint32_t clamped_rows = static_cast<uint32_t>(std::min<int64_t>(n_rows, kTargetBlocks));
  const uint32_t target_bpr = host::div_ceil(kTargetBlocks, clamped_rows);
  const uint32_t blocks_per_row = std::max<uint32_t>(1u, std::min<uint32_t>(max_bpr, target_bpr));
  const dim3 grid(static_cast<uint32_t>(n_rows), blocks_per_row);
  host::LaunchKernel(grid, kBlock, pool.device())(
      dsa_active_rows_kernel<Index, kPack, kBlock>, pool_ptr, ids_ptr, compact_ptr, row_vecs, capacity);
}

bool copy_active_rows(tvm::ffi::TensorView pool, tvm::ffi::TensorView ids, tvm::ffi::TensorView compact, bool pack) {
  using namespace host;
  const auto device = pool.device();
  if (device.device_type != kDLCUDA || ids.device() != device || compact.device() != device ||
      !is_type<uint8_t>(pool.dtype()) || !is_type<uint8_t>(compact.dtype()) ||
      (!is_type<int64_t>(ids.dtype()) && !is_type<int32_t>(ids.dtype())) || ids.ndim() != 1 || pool.ndim() != 2 ||
      compact.ndim() != 2 || pool.size(0) <= 0 || compact.size(0) != ids.size(0) || pool.size(1) != compact.size(1) ||
      !pool.is_contiguous() || !compact.is_contiguous() || !ids.is_contiguous() ||
      reinterpret_cast<uintptr_t>(pool.data_ptr()) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(compact.data_ptr()) % 16 != 0) {
    return false;
  }

  const int64_t row_bytes = pool.size(1);
  if (row_bytes <= 0 || row_bytes % 16 != 0 || row_bytes / 16 > static_cast<int64_t>(UINT32_MAX)) {
    return false;
  }
  const int64_t n_rows = ids.size(0);
  if (n_rows == 0) {
    return true;
  }
  if (n_rows > static_cast<int64_t>(INT32_MAX)) {
    return false;
  }

  const auto row_vecs = static_cast<uint32_t>(row_bytes / 16);
  if (is_type<int64_t>(ids.dtype())) {
    if (pack) {
      launch_dsa_active_rows<int64_t, true>(pool, ids, compact, row_vecs);
    } else {
      launch_dsa_active_rows<int64_t, false>(pool, ids, compact, row_vecs);
    }
  } else {
    if (pack) {
      launch_dsa_active_rows<int32_t, true>(pool, ids, compact, row_vecs);
    } else {
      launch_dsa_active_rows<int32_t, false>(pool, ids, compact, row_vecs);
    }
  }
  return true;
}

}  // namespace sglang
