#pragma once

#include <sgl_kernel/utils.h>

#include <dlfcn.h>
#include <dlpack/dlpack.h>
#include <link.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace sglang {

namespace direct_batch_copy_detail {

// CUDA runtime constants and ABI-compatible structs (CUDA 12.8+ / CUDA 13.0+).
// Layout offsets are verified by static_assert against CUDA 13 driver_types.h.
inline constexpr int kCudaSuccess = 0;
inline constexpr int kCudaErrorCallRequiresNewerDriver = 36;
inline constexpr int kCudaErrorNotSupported = 801;

inline constexpr int kCudaMemcpyHostToDevice = 1;
inline constexpr int kCudaMemcpyDeviceToHost = 2;

inline constexpr int kCudaMemcpyOperandTypePointer = 1;
inline constexpr int kCudaMemcpySrcAccessOrderStream = 1;
inline constexpr int kCudaMemLocationTypeDevice = 1;
inline constexpr int kCudaMemLocationTypeHost = 2;

struct CudaMemLocation {
  int type;
  int id;
};
static_assert(sizeof(CudaMemLocation) == 8);
static_assert(offsetof(CudaMemLocation, type) == 0);
static_assert(offsetof(CudaMemLocation, id) == 4);

struct CudaMemcpyAttributes {
  int srcAccessOrder;
  CudaMemLocation srcLocHint;
  CudaMemLocation dstLocHint;
  unsigned int flags;
};
static_assert(sizeof(CudaMemcpyAttributes) == 24);
static_assert(offsetof(CudaMemcpyAttributes, srcAccessOrder) == 0);
static_assert(offsetof(CudaMemcpyAttributes, srcLocHint) == 4);
static_assert(offsetof(CudaMemcpyAttributes, dstLocHint) == 12);
static_assert(offsetof(CudaMemcpyAttributes, flags) == 20);

struct CudaExtent {
  size_t width;
  size_t height;
  size_t depth;
};
static_assert(sizeof(CudaExtent) == 24);

struct CudaMemcpy3DOperandPtr {
  void* ptr;
  size_t rowLength;
  size_t layerHeight;
  CudaMemLocation locHint;
};
static_assert(sizeof(CudaMemcpy3DOperandPtr) == 32);

struct CudaMemcpy3DOperand {
  int type;
  int _pad;
  union {
    CudaMemcpy3DOperandPtr ptr;
    unsigned char _raw[32];
  } op;
};
static_assert(sizeof(CudaMemcpy3DOperand) == 40);
static_assert(offsetof(CudaMemcpy3DOperand, type) == 0);
static_assert(offsetof(CudaMemcpy3DOperand, op) == 8);

struct CudaMemcpy3DBatchOp {
  CudaMemcpy3DOperand src;
  CudaMemcpy3DOperand dst;
  CudaExtent extent;
  int srcAccessOrder;
  unsigned int flags;
};
static_assert(sizeof(CudaMemcpy3DBatchOp) == 112);
static_assert(offsetof(CudaMemcpy3DBatchOp, src) == 0);
static_assert(offsetof(CudaMemcpy3DBatchOp, dst) == 40);
static_assert(offsetof(CudaMemcpy3DBatchOp, extent) == 80);
static_assert(offsetof(CudaMemcpy3DBatchOp, srcAccessOrder) == 104);
static_assert(offsetof(CudaMemcpy3DBatchOp, flags) == 108);

using FnRuntimeGetVersion = int (*)(int*);
using FnGetLastError = int (*)();
using FnGetErrorString = const char* (*)(int);
using FnMemcpyAsync = int (*)(void*, const void*, size_t, int, void*);
using FnMemcpy2DAsync = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int, void*);
using FnMemcpyBatchAsyncV12 = int (*)(
    void**, void**, size_t*, size_t, CudaMemcpyAttributes*, size_t*, size_t, size_t*, void*);
using FnMemcpyBatchAsyncV13 = int (*)(
    void* const*, const void* const*, const size_t*, size_t, CudaMemcpyAttributes*, size_t*, size_t, void*);
using FnMemcpy3DBatchAsyncV13 = int (*)(size_t, CudaMemcpy3DBatchOp*, unsigned long long, void*);

struct CudartApi {
  bool ready = false;
  int runtime_version = 0;
  FnRuntimeGetVersion runtime_get_version = nullptr;
  FnGetLastError get_last_error = nullptr;
  FnGetErrorString get_error_string = nullptr;
  FnMemcpyAsync memcpy_async = nullptr;
  FnMemcpy2DAsync memcpy_2d_async = nullptr;
  void* memcpy_batch_async_sym = nullptr;
  FnMemcpy3DBatchAsyncV13 memcpy_3d_batch_async_v13 = nullptr;
};

inline CudartApi& api_state() {
  static CudartApi api;
  return api;
}

inline std::mutex& api_mutex() {
  static std::mutex mu;
  return mu;
}

inline void* lookup_symbol(void* handle, const char* name) {
  if (handle != nullptr) {
    if (void* sym = dlsym(handle, name)) {
      return sym;
    }
  }
  return dlsym(RTLD_DEFAULT, name);
}

inline std::string find_loaded_cudart_path() {
  std::string found;
  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t, void* data) -> int {
        if (info->dlpi_name != nullptr && std::strstr(info->dlpi_name, "libcudart") != nullptr) {
          *static_cast<std::string*>(data) = info->dlpi_name;
          return 1;
        }
        return 0;
      },
      &found);
  return found;
}

inline bool init_cudart_symbols(const std::string& cudart_path) {
  std::lock_guard<std::mutex> lock(api_mutex());
  auto& api = api_state();
  if (api.ready) {
    return true;
  }

  std::string resolved_path = cudart_path.empty() ? find_loaded_cudart_path() : cudart_path;
  void* handle = nullptr;
  if (!resolved_path.empty()) {
    handle = dlopen(resolved_path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
    if (handle == nullptr) {
      handle = dlopen(resolved_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    }
  }
  if (handle == nullptr) {
    handle = dlopen(nullptr, RTLD_LAZY);
  }

  auto runtime_get_version = reinterpret_cast<FnRuntimeGetVersion>(lookup_symbol(handle, "cudaRuntimeGetVersion"));
  auto memcpy_async = reinterpret_cast<FnMemcpyAsync>(lookup_symbol(handle, "cudaMemcpyAsync"));
  auto memcpy_2d_async = reinterpret_cast<FnMemcpy2DAsync>(lookup_symbol(handle, "cudaMemcpy2DAsync"));
  if (runtime_get_version == nullptr || memcpy_async == nullptr || memcpy_2d_async == nullptr) {
    return false;
  }

  int rt_ver = 0;
  if (runtime_get_version(&rt_ver) != kCudaSuccess || rt_ver <= 0) {
    return false;
  }

  api.runtime_version = rt_ver;
  api.runtime_get_version = runtime_get_version;
  api.get_last_error = reinterpret_cast<FnGetLastError>(lookup_symbol(handle, "cudaGetLastError"));
  api.get_error_string = reinterpret_cast<FnGetErrorString>(lookup_symbol(handle, "cudaGetErrorString"));
  api.memcpy_async = memcpy_async;
  api.memcpy_2d_async = memcpy_2d_async;
  api.memcpy_batch_async_sym = lookup_symbol(handle, "cudaMemcpyBatchAsync");
  if (rt_ver >= 13000) {
    api.memcpy_3d_batch_async_v13 =
        reinterpret_cast<FnMemcpy3DBatchAsyncV13>(lookup_symbol(handle, "cudaMemcpy3DBatchAsync"));
  } else {
    api.memcpy_3d_batch_async_v13 = nullptr;
  }
  api.ready = true;
  return true;
}

inline std::string cuda_err_msg(const CudartApi& api, int code) {
  if (api.get_error_string != nullptr) {
    const char* s = api.get_error_string(code);
    if (s != nullptr) {
      return std::string(s) + " (code " + std::to_string(code) + ")";
    }
  }
  return "code " + std::to_string(code);
}

struct PageRun {
  int64_t host_page;
  int64_t dev_start;
  int64_t count;
};

struct ShortPage {
  int64_t host_page;
  int64_t dev_start;
};

struct ScratchBuffers {
  std::vector<PageRun> long_runs;
  std::vector<ShortPage> short_pages;
  std::vector<CudaMemcpy3DBatchOp> ops_3d;
  std::vector<void*> batch_srcs;
  std::vector<void*> batch_dsts;
  std::vector<size_t> batch_sizes;
};

inline ScratchBuffers& thread_scratch() {
  thread_local ScratchBuffers scratch;
  return scratch;
}

template <typename HIdxT, typename DIdxT>
inline void scan_page_runs(
    const HIdxT* host_idx,
    const DIdxT* dev_idx,
    int64_t num_pages,
    int64_t page_size,
    int64_t min_pages_for_3d,
    int64_t max_pages_per_op,
    bool allow_merge,
    std::vector<PageRun>& long_runs,
    std::vector<ShortPage>& short_pages) {
  long_runs.clear();
  short_pages.clear();
  if (num_pages <= 0) {
    return;
  }

  auto emit_run = [&](int64_t start_hp, int64_t start_ds, int64_t len) {
    if (!allow_merge || len < min_pages_for_3d) {
      for (int64_t k = 0; k < len; ++k) {
        short_pages.push_back(ShortPage{start_hp + k, start_ds + k * page_size});
      }
      return;
    }
    int64_t off = 0;
    while (off < len) {
      const int64_t cnt = std::min<int64_t>(max_pages_per_op, len - off);
      if (cnt >= min_pages_for_3d) {
        long_runs.push_back(PageRun{start_hp + off, start_ds + off * page_size, cnt});
      } else {
        for (int64_t k = 0; k < cnt; ++k) {
          short_pages.push_back(ShortPage{start_hp + off + k, start_ds + (off + k) * page_size});
        }
      }
      off += cnt;
    }
  };

  int64_t run_hp = static_cast<int64_t>(host_idx[0]) / page_size;
  int64_t run_ds = static_cast<int64_t>(dev_idx[0]);
  int64_t prev_hp = run_hp;
  int64_t prev_ds = run_ds;
  int64_t run_len = 1;

  for (int64_t i = 1; i < num_pages; ++i) {
    const int64_t hp = static_cast<int64_t>(host_idx[i * page_size]) / page_size;
    const int64_t ds = static_cast<int64_t>(dev_idx[i * page_size]);
    if (hp == prev_hp + 1 && ds == prev_ds + page_size) {
      ++run_len;
    } else {
      emit_run(run_hp, run_ds, run_len);
      run_hp = hp;
      run_ds = ds;
      run_len = 1;
    }
    prev_hp = hp;
    prev_ds = ds;
  }
  emit_run(run_hp, run_ds, run_len);
}

inline bool is_cpu_int_1d(const tvm::ffi::TensorView& t, int& bits) {
  if (t.device().device_type != kDLCPU || t.ndim() != 1 || !t.is_contiguous()) {
    return false;
  }
  const auto dt = t.dtype();
  if (dt.code != kDLInt || dt.lanes != 1 || (dt.bits != 64 && dt.bits != 32)) {
    return false;
  }
  bits = static_cast<int>(dt.bits);
  return true;
}

}  // namespace direct_batch_copy_detail

inline bool init_direct_batch_copy(const std::string& cudart_path) {
  return direct_batch_copy_detail::init_cudart_symbols(cudart_path);
}

// Pure 0-SM host-side direct page copy using CUDA Copy Engines:
// - Contiguous runs (>= min_pages_for_3d) are batched via cudaMemcpy3DBatchAsync
//   on CUDA 13.0+ (falling back to cudaMemcpy2DAsync on older runtimes or the
//   legacy NULL stream).
// - Scattered/short pages are submitted in layer-outer, page-inner order via
//   cudaMemcpyBatchAsync on CUDA 12.8+ (falling back to cudaMemcpyAsync).
//
// Returns the number of merged 2D/3D run operations submitted (>= 0), or -1 if
// CUDA runtime symbols are not available yet.
inline int64_t copy_pages_direct_batch(
    int64_t host_base_ptr,
    int64_t host_page_stride_bytes,
    int64_t host_layer_stride_bytes,
    tvm::ffi::TensorView dev_layer_ptrs,
    int64_t dev_row_stride_bytes,
    int64_t start_layer_id,
    int64_t page_size,
    int64_t min_pages_for_3d,
    int64_t max_pages_per_op,
    bool is_d2h,
    int64_t device_id,
    int64_t stream_ptr,
    tvm::ffi::TensorView host_indices,
    tvm::ffi::TensorView dev_indices) {
  using namespace direct_batch_copy_detail;

  auto& api = api_state();
  if (!api.ready) {
    if (!init_cudart_symbols("")) {
      return -1;
    }
  }

  int ptr_bits = 0;
  int h_bits = 0;
  int d_bits = 0;
  host::RuntimeCheck(is_cpu_int_1d(dev_layer_ptrs, ptr_bits) && ptr_bits == 64, "dev_layer_ptrs must be CPU int64 1D");
  host::RuntimeCheck(is_cpu_int_1d(host_indices, h_bits), "host_indices must be contiguous CPU int32/int64 1D");
  host::RuntimeCheck(is_cpu_int_1d(dev_indices, d_bits), "dev_indices must be contiguous CPU int32/int64 1D");
  host::RuntimeCheck(host_indices.size(0) == dev_indices.size(0), "host_indices and dev_indices length mismatch");
  host::RuntimeCheck(page_size > 0, "page_size must be positive");
  host::RuntimeCheck(host_indices.size(0) % page_size == 0, "indices length must be a multiple of page_size");
  host::RuntimeCheck(dev_row_stride_bytes > 0, "dev_row_stride_bytes must be positive");

  const int64_t num_layers = dev_layer_ptrs.size(0);
  const int64_t num_pages = host_indices.size(0) / page_size;
  if (num_layers <= 0 || num_pages <= 0) {
    return 0;
  }

  const int64_t page_bytes = page_size * dev_row_stride_bytes;
  const int64_t eff_min_pages = std::max<int64_t>(1, min_pages_for_3d);
  const int64_t eff_max_pages = max_pages_per_op > 0 ? max_pages_per_op : 2048;
  const bool allow_merge = host_page_stride_bytes >= page_bytes;

  auto& scratch = thread_scratch();
  if (h_bits == 64 && d_bits == 64) {
    scan_page_runs(
        static_cast<const int64_t*>(host_indices.data_ptr()),
        static_cast<const int64_t*>(dev_indices.data_ptr()),
        num_pages,
        page_size,
        eff_min_pages,
        eff_max_pages,
        allow_merge,
        scratch.long_runs,
        scratch.short_pages);
  } else if (h_bits == 32 && d_bits == 32) {
    scan_page_runs(
        static_cast<const int32_t*>(host_indices.data_ptr()),
        static_cast<const int32_t*>(dev_indices.data_ptr()),
        num_pages,
        page_size,
        eff_min_pages,
        eff_max_pages,
        allow_merge,
        scratch.long_runs,
        scratch.short_pages);
  } else if (h_bits == 64 && d_bits == 32) {
    scan_page_runs(
        static_cast<const int64_t*>(host_indices.data_ptr()),
        static_cast<const int32_t*>(dev_indices.data_ptr()),
        num_pages,
        page_size,
        eff_min_pages,
        eff_max_pages,
        allow_merge,
        scratch.long_runs,
        scratch.short_pages);
  } else {
    scan_page_runs(
        static_cast<const int32_t*>(host_indices.data_ptr()),
        static_cast<const int64_t*>(dev_indices.data_ptr()),
        num_pages,
        page_size,
        eff_min_pages,
        eff_max_pages,
        allow_merge,
        scratch.long_runs,
        scratch.short_pages);
  }

  const auto* dev_ptrs = static_cast<const int64_t*>(dev_layer_ptrs.data_ptr());
  const auto host_base = static_cast<uintptr_t>(static_cast<uint64_t>(host_base_ptr));
  void* stream = reinterpret_cast<void*>(static_cast<uintptr_t>(static_cast<uint64_t>(stream_ptr)));
  const int kind = is_d2h ? kCudaMemcpyDeviceToHost : kCudaMemcpyHostToDevice;

  int64_t merged_op_count = 0;

  // 1. Long contiguous runs: cudaMemcpy3DBatchAsync (CUDA 13.0+, non-NULL stream),
  //    or cudaMemcpy2DAsync fallback. Ordered layer-outer, run-inner for GPU TLB/L2 locality.
  if (!scratch.long_runs.empty()) {
    const size_t total_ops = static_cast<size_t>(num_layers) * scratch.long_runs.size();
    bool launched_3d = false;
    if (api.memcpy_3d_batch_async_v13 != nullptr && stream != nullptr) {
      scratch.ops_3d.clear();
      scratch.ops_3d.reserve(total_ops);
      const CudaMemLocation host_loc{kCudaMemLocationTypeHost, 0};
      const CudaMemLocation dev_loc{kCudaMemLocationTypeDevice, static_cast<int>(device_id)};

      for (int64_t l = 0; l < num_layers; ++l) {
        const auto dev_base = static_cast<uintptr_t>(static_cast<uint64_t>(dev_ptrs[l]));
        const int64_t layer_off = (start_layer_id + l) * host_layer_stride_bytes;
        for (const PageRun& r : scratch.long_runs) {
          void* host_ptr = reinterpret_cast<void*>(host_base + r.host_page * host_page_stride_bytes + layer_off);
          void* dev_ptr = reinterpret_cast<void*>(dev_base + r.dev_start * dev_row_stride_bytes);

          CudaMemcpy3DBatchOp op{};
          op.src.type = kCudaMemcpyOperandTypePointer;
          op.dst.type = kCudaMemcpyOperandTypePointer;
          if (is_d2h) {
            op.src.op.ptr.ptr = dev_ptr;
            op.src.op.ptr.rowLength = static_cast<size_t>(page_bytes);
            op.src.op.ptr.layerHeight = static_cast<size_t>(r.count);
            op.src.op.ptr.locHint = dev_loc;

            op.dst.op.ptr.ptr = host_ptr;
            op.dst.op.ptr.rowLength = static_cast<size_t>(host_page_stride_bytes);
            op.dst.op.ptr.layerHeight = static_cast<size_t>(r.count);
            op.dst.op.ptr.locHint = host_loc;
          } else {
            op.src.op.ptr.ptr = host_ptr;
            op.src.op.ptr.rowLength = static_cast<size_t>(host_page_stride_bytes);
            op.src.op.ptr.layerHeight = static_cast<size_t>(r.count);
            op.src.op.ptr.locHint = host_loc;

            op.dst.op.ptr.ptr = dev_ptr;
            op.dst.op.ptr.rowLength = static_cast<size_t>(page_bytes);
            op.dst.op.ptr.layerHeight = static_cast<size_t>(r.count);
            op.dst.op.ptr.locHint = dev_loc;
          }
          op.extent.width = static_cast<size_t>(page_bytes);
          op.extent.height = static_cast<size_t>(r.count);
          op.extent.depth = 1;
          op.srcAccessOrder = kCudaMemcpySrcAccessOrderStream;
          op.flags = 0;
          scratch.ops_3d.push_back(op);
        }
      }

      const int err = api.memcpy_3d_batch_async_v13(scratch.ops_3d.size(), scratch.ops_3d.data(), 0ULL, stream);
      if (err == kCudaSuccess) {
        launched_3d = true;
      } else if (err == kCudaErrorNotSupported || err == kCudaErrorCallRequiresNewerDriver) {
        if (api.get_last_error != nullptr) {
          (void)api.get_last_error();
        }
      } else {
        host::RuntimeCheck(false, "cudaMemcpy3DBatchAsync failed: ", cuda_err_msg(api, err));
      }
    }

    if (!launched_3d) {
      for (int64_t l = 0; l < num_layers; ++l) {
        const auto dev_base = static_cast<uintptr_t>(static_cast<uint64_t>(dev_ptrs[l]));
        const int64_t layer_off = (start_layer_id + l) * host_layer_stride_bytes;
        for (const PageRun& r : scratch.long_runs) {
          void* host_ptr = reinterpret_cast<void*>(host_base + r.host_page * host_page_stride_bytes + layer_off);
          void* dev_ptr = reinterpret_cast<void*>(dev_base + r.dev_start * dev_row_stride_bytes);
          const int err = is_d2h
                              ? api.memcpy_2d_async(
                                    host_ptr,
                                    static_cast<size_t>(host_page_stride_bytes),
                                    dev_ptr,
                                    static_cast<size_t>(page_bytes),
                                    static_cast<size_t>(page_bytes),
                                    static_cast<size_t>(r.count),
                                    kind,
                                    stream)
                              : api.memcpy_2d_async(
                                    dev_ptr,
                                    static_cast<size_t>(page_bytes),
                                    host_ptr,
                                    static_cast<size_t>(host_page_stride_bytes),
                                    static_cast<size_t>(page_bytes),
                                    static_cast<size_t>(r.count),
                                    kind,
                                    stream);
          host::RuntimeCheck(err == kCudaSuccess, "cudaMemcpy2DAsync failed: ", cuda_err_msg(api, err));
        }
      }
    }
    merged_op_count = static_cast<int64_t>(total_ops);
  }

  // 2. Short/scattered pages: cudaMemcpyBatchAsync (CUDA 12.8+, non-NULL stream),
  //    or cudaMemcpyAsync fallback. Ordered layer-outer, page-inner so consecutive
  //    entries stay within one GPU layer buffer (avoids L2/TLB write thrashing).
  if (!scratch.short_pages.empty()) {
    const size_t total_copies = static_cast<size_t>(num_layers) * scratch.short_pages.size();
    bool launched_batch = false;

    if (api.memcpy_batch_async_sym != nullptr && api.runtime_version >= 12080 && stream != nullptr) {
      scratch.batch_srcs.clear();
      scratch.batch_dsts.clear();
      scratch.batch_sizes.clear();
      scratch.batch_srcs.reserve(total_copies);
      scratch.batch_dsts.reserve(total_copies);
      scratch.batch_sizes.reserve(total_copies);

      for (int64_t l = 0; l < num_layers; ++l) {
        const auto dev_base = static_cast<uintptr_t>(static_cast<uint64_t>(dev_ptrs[l]));
        const int64_t layer_off = (start_layer_id + l) * host_layer_stride_bytes;
        for (const ShortPage& sp : scratch.short_pages) {
          void* host_ptr = reinterpret_cast<void*>(host_base + sp.host_page * host_page_stride_bytes + layer_off);
          void* dev_ptr = reinterpret_cast<void*>(dev_base + sp.dev_start * dev_row_stride_bytes);
          if (is_d2h) {
            scratch.batch_srcs.push_back(dev_ptr);
            scratch.batch_dsts.push_back(host_ptr);
          } else {
            scratch.batch_srcs.push_back(host_ptr);
            scratch.batch_dsts.push_back(dev_ptr);
          }
          scratch.batch_sizes.push_back(static_cast<size_t>(page_bytes));
        }
      }

      CudaMemcpyAttributes attrs{};
      attrs.srcAccessOrder = kCudaMemcpySrcAccessOrderStream;
      if (is_d2h) {
        attrs.srcLocHint = CudaMemLocation{kCudaMemLocationTypeDevice, static_cast<int>(device_id)};
        attrs.dstLocHint = CudaMemLocation{kCudaMemLocationTypeHost, 0};
      } else {
        attrs.srcLocHint = CudaMemLocation{kCudaMemLocationTypeHost, 0};
        attrs.dstLocHint = CudaMemLocation{kCudaMemLocationTypeDevice, static_cast<int>(device_id)};
      }
      attrs.flags = 0;
      size_t attr_idx = 0;

      int err = kCudaSuccess;
      if (api.runtime_version >= 13000) {
        auto fn = reinterpret_cast<FnMemcpyBatchAsyncV13>(api.memcpy_batch_async_sym);
        err = fn(
            scratch.batch_dsts.data(),
            scratch.batch_srcs.data(),
            scratch.batch_sizes.data(),
            total_copies,
            &attrs,
            &attr_idx,
            1,
            stream);
      } else {
        auto fn = reinterpret_cast<FnMemcpyBatchAsyncV12>(api.memcpy_batch_async_sym);
        size_t fail_idx = std::numeric_limits<size_t>::max();
        err = fn(
            scratch.batch_dsts.data(),
            scratch.batch_srcs.data(),
            scratch.batch_sizes.data(),
            total_copies,
            &attrs,
            &attr_idx,
            1,
            &fail_idx,
            stream);
      }

      if (err == kCudaSuccess) {
        launched_batch = true;
      } else if (err == kCudaErrorNotSupported || err == kCudaErrorCallRequiresNewerDriver) {
        if (api.get_last_error != nullptr) {
          (void)api.get_last_error();
        }
      } else {
        host::RuntimeCheck(false, "cudaMemcpyBatchAsync failed: ", cuda_err_msg(api, err));
      }
    }

    if (!launched_batch) {
      for (int64_t l = 0; l < num_layers; ++l) {
        const auto dev_base = static_cast<uintptr_t>(static_cast<uint64_t>(dev_ptrs[l]));
        const int64_t layer_off = (start_layer_id + l) * host_layer_stride_bytes;
        for (const ShortPage& sp : scratch.short_pages) {
          void* host_ptr = reinterpret_cast<void*>(host_base + sp.host_page * host_page_stride_bytes + layer_off);
          void* dev_ptr = reinterpret_cast<void*>(dev_base + sp.dev_start * dev_row_stride_bytes);
          const int err = is_d2h
                              ? api.memcpy_async(host_ptr, dev_ptr, static_cast<size_t>(page_bytes), kind, stream)
                              : api.memcpy_async(dev_ptr, host_ptr, static_cast<size_t>(page_bytes), kind, stream);
          host::RuntimeCheck(err == kCudaSuccess, "cudaMemcpyAsync failed: ", cuda_err_msg(api, err));
        }
      }
    }
  }

  return merged_op_count;
}

}  // namespace sglang
