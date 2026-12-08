#pragma once

// CUDA compute backend (NVIDIA GPUs, Windows + Linux). Same matmul contract as the Vulkan backend so the models'
// existing GPU dispatch points use it unchanged: Y[M, N] = X[M, K] * W[N, K]^T with W either row-major F32 or
// winfer P_ROWPANEL8 Q8_0. Kernels are embedded cubins per GPU generation plus PTX for the rest (scripts/gen_cuda_ptx.py).
#include "core/types.hpp"
#include "gpu_cuda/cuda_driver.hpp"

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>

namespace winfer::cuda {

struct CudaDeviceInfo {
    std::string name;
    int ordinal = -1;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    int driver_version = 0;
    bool integrated = false;
    uint64_t vram_bytes = 0;
    uint64_t l2_bytes = 0;
    double peak_dram_gbps = 0.0; // from memory clock x bus width (theoretical)
    std::string kernel_source;   // "cubin sm_XY" (precompiled) or "PTX JIT"
    double kernel_load_ms = 0.0; // time to load all kernel modules
};

class CudaBackend {
public:
    CudaBackend() = default;
    ~CudaBackend();
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    Result<void> init();
    void shutdown();
    bool is_ready() const { return ready_; }
    const CudaDeviceInfo& info() const { return info_; }
    std::string describe() const;

    Result<void> matmul_f32(const float* X, const float* W, float* Y, uint32_t M, uint32_t N, uint32_t K,
                            bool static_weight);
    Result<void> matmul_q8_0_panel8(const float* X, const uint8_t* W_panel8, float* Y, uint32_t M, uint32_t N,
                                    uint32_t K, bool static_weight);
    // Q8_K activations; weights remain in their original packed K-quant representation.
    Result<void> matmul_kquant(const int8_t* X, const float* scales, const uint8_t* W, float* Y,
                               uint32_t M, uint32_t N, uint32_t K, GGMLType type, bool static_weight);
    // Admission without eviction: models fall back to CPU once the resident prefix fills VRAM.
    bool can_cache_weight(const void* host, size_t bytes) const;
    void enable_model_kquant(bool enabled) { model_kquant_enabled_ = enabled; }
    bool model_kquant_enabled() const { return model_kquant_enabled_; }
    void limit_weight_cache(uint64_t bytes) { if (bytes < cache_budget_) cache_budget_ = bytes; }
    Result<bool> cache_resident_weight(const void* host, size_t bytes);
    void clear_weight_cache();
    uint64_t dispatch_count() const { return dispatches_; }
    // GPU time of the kernels in the most recent matmul call (CUDA events; excludes PCIe copies).
    double last_kernel_ms() const { return last_kernel_ms_; }
    uint64_t cached_weight_bytes() const { return cache_bytes_; }

    // ---- Low-level access for device-resident model code (cuda_decoder) ----
    const DriverApi* api() const { return api_; }
    CUstream stream() const { return stream_; }
    Result<void> make_current() const;
    // Kernel by name from any embedded module (matmul.cu, decode.cu).
    Result<CUfunction> function(const char* name) const;
    // Lets matmul_*() reuse weights another component already holds in VRAM (keyed by host pointer, not owned:
    // never evicted or freed here). Dropping them also recomputes the weight-cache budget from free VRAM.
    void register_external_weight(const void* host, CUdeviceptr dev, size_t bytes);
    void drop_external_weights();
    // Frees the LRU weight cache and re-derives its budget from the VRAM that is free now.
    void recompute_cache_budget();

private:
    struct DevBuf {
        CUdeviceptr ptr = 0;
        size_t bytes = 0;
    };
    struct CachedWeight {
        DevBuf buf;
        std::list<const void*>::iterator lru_it;
    };

    Result<void> ensure(DevBuf& b, size_t bytes);
    Result<void> ensure_host(size_t bytes);
    Result<CUdeviceptr> weight_on_device(const void* host, size_t bytes, bool static_weight);
    Result<void> run_matmul(CUfunction gemm, CUfunction gemv, const float* X, CUdeviceptr w, float* Y,
                            uint32_t M, uint32_t N, uint32_t K);
    Result<void> check(CUresult r, const char* what) const;

    const DriverApi* api_ = nullptr;
    bool ready_ = false;
    bool model_kquant_enabled_ = false;
    CUdevice dev_ = 0;
    CUcontext ctx_ = nullptr;
    CUmodule mod_ = nullptr;
    CUmodule mod_decode_ = nullptr, mod_qwen35_ = nullptr;
    CUmodule mod_sm80_ = nullptr;
    CUstream stream_ = nullptr;
    CUfunction fn_q8p8_gemm_ = nullptr, fn_q8p8_gemv_ = nullptr, fn_f32_gemm_ = nullptr;
    CUfunction fn_kq_[3]{};
    CUfunction fn_kq_gemm_[3]{};
    CUfunction fn_kq_gemm_tc_[3]{};
    CUevent ev0_ = nullptr, ev1_ = nullptr;
    double last_kernel_ms_ = 0.0;
    CudaDeviceInfo info_;

    DevBuf x_buf_, y_buf_, w_scratch_;
    void* host_stage_ = nullptr; // pinned staging for X uploads and Y downloads
    size_t host_stage_bytes_ = 0;

    std::unordered_map<const void*, CachedWeight> cache_;
    std::list<const void*> lru_; // front = most recently used
    std::unordered_map<const void*, DevBuf> external_;
    uint64_t cache_bytes_ = 0;
    uint64_t cache_budget_ = 0;
    uint64_t dispatches_ = 0;
};

} // namespace winfer::cuda
