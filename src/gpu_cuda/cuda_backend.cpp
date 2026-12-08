#include "gpu_cuda/cuda_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>
#include "kernels/kquant.hpp"
#ifdef _WIN32
#include <windows.h>
#endif

namespace winfer::cuda {

namespace {
#include "gpu_cuda/kernels_ptx.inc"
#include "gpu_cuda/kernels_cubin.inc"
void release_mapped_host_pages(const void* host, size_t bytes) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION info{};
    if (VirtualQuery(host, &info, sizeof(info)) && info.Type == MEM_MAPPED && info.Protect == PAGE_READONLY) {
        // For unlocked mapped pages, VirtualUnlock removes them from this process's
        // working set. Their read-only file backing remains intact for CPU fallback.
        (void)VirtualUnlock(const_cast<void*>(host), bytes);
    }
#else
    (void)host; (void)bytes;
#endif
}
} // namespace

CudaBackend::~CudaBackend() {
    shutdown();
}

Result<void> CudaBackend::check(CUresult r, const char* what) const {
    if (r == CUDA_SUCCESS) return {};
    return fail(std::string("cuda: ") + what + " failed: " + error_string(*api_, r));
}

Result<void> CudaBackend::make_current() const {
    return check(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
}

Result<void> CudaBackend::init() {
    shutdown();
    std::string why;
    api_ = load_driver(&why);
    if (!api_) return fail("cuda: " + why);

    int n = 0;
    if (auto r = check(api_->cuDeviceGetCount(&n), "cuDeviceGetCount"); !r) return r;
    if (n <= 0) return fail("cuda: no NVIDIA GPU found");

    // Pick the GPU with the most memory bandwidth x SMs (discrete over integrated).
    double best_score = -1.0;
    for (int i = 0; i < n; ++i) {
        CUdevice d = 0;
        if (api_->cuDeviceGet(&d, i) != CUDA_SUCCESS) continue;
        CudaDeviceInfo di;
        di.ordinal = i;
        char name[256]{};
        api_->cuDeviceGetName(name, sizeof(name) - 1, d);
        di.name = name;
        auto attr = [&](int a) { int v = 0; api_->cuDeviceGetAttribute(&v, a, d); return v; };
        di.cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        di.cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        di.sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        di.integrated = attr(CU_DEVICE_ATTRIBUTE_INTEGRATED) != 0;
        di.l2_bytes = static_cast<uint64_t>(attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE));
        const double mem_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
        const double bus_bits = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
        di.peak_dram_gbps = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9; // DDR: 2 transfers per clock
        size_t vram = 0;
        api_->cuDeviceTotalMem(&vram, d);
        di.vram_bytes = vram;
        if (di.cc_major < 7 || (di.cc_major == 7 && di.cc_minor < 5)) continue; // PTX targets compute_75+
        const double score = (di.integrated ? 0.25 : 1.0) * (di.peak_dram_gbps + 1.0) * (di.sm_count + 1);
        if (score > best_score) {
            best_score = score;
            info_ = di;
            dev_ = d;
        }
    }
    if (best_score < 0) return fail("cuda: no NVIDIA GPU with compute capability >= 7.5 (Turing)");
    api_->cuDriverGetVersion(&info_.driver_version);

    if (auto r = check(api_->cuDevicePrimaryCtxRetain(&ctx_, dev_), "cuDevicePrimaryCtxRetain"); !r) return r;
    if (auto r = make_current(); !r) return r;

    // Load each kernel module: the precompiled cubin for this GPU generation when one is embedded (instant, and it
    // works with any driver that supports CUDA 12), else the PTX, which the driver JIT-compiles (seconds to minutes
    // on a slow CPU the first time, cached on disk afterwards; needs a driver at least as new as the PTX).
    const auto t_load0 = std::chrono::steady_clock::now();
    int jit_modules = 0;
    auto load_module = [&](CUmodule* mod, const char* name, const char* ptx) -> Result<void> {
        const CubinEntry* best = nullptr;
        const int dev_sm = info_.cc_major * 10 + info_.cc_minor;
        if (!std::getenv("RI_CUDA_FORCE_PTX")) {
            for (const CubinEntry& e : kCubins) {
                // SASS runs on the same major architecture with an equal or newer minor version.
                if (std::strcmp(e.module, name) != 0 || e.sm / 10 != info_.cc_major || e.sm > dev_sm) continue;
                if (!best || e.sm > best->sm) best = &e;
            }
        }
        if (best && api_->cuModuleLoadData(mod, best->data) == CUDA_SUCCESS) {
            if (info_.kernel_source.empty()) info_.kernel_source = "cubin sm_" + std::to_string(best->sm);
            return {};
        }
        std::vector<char> err_log(8192, 0);
        int opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* vals[2] = {err_log.data(), reinterpret_cast<void*>(static_cast<uintptr_t>(err_log.size()))};
        const CUresult lr = api_->cuModuleLoadDataEx(mod, ptx, 2, opts, vals);
        if (lr != CUDA_SUCCESS)
            return fail(std::string("cuda: PTX JIT (") + name + ") failed: " + error_string(*api_, lr) + " " +
                        err_log.data() + (lr == CUDA_ERROR_UNSUPPORTED_PTX_VERSION
                                              ? " (the NVIDIA driver is older than the kernels; update the driver)"
                                              : ""));
        ++jit_modules;
        info_.kernel_source = "PTX JIT";
        return {};
    };
    for (auto [mod, name, ptx] : {std::tuple{&mod_, "matmul", kPtx_matmul}, std::tuple{&mod_decode_, "decode", kPtx_decode},
                                  std::tuple{&mod_qwen35_, "qwen35", kPtx_qwen35}}) {
        if (auto r = load_module(mod, name, ptx); !r) {
            shutdown();
            return r;
        }
    }
    if (auto r = check(api_->cuModuleGetFunction(&fn_q8p8_gemm_, mod_, "q8p8_gemm"), "get q8p8_gemm"); !r) return r;
    if (auto r = check(api_->cuModuleGetFunction(&fn_q8p8_gemv_, mod_, "q8p8_gemv"), "get q8p8_gemv"); !r) return r;
    if (auto r = check(api_->cuModuleGetFunction(&fn_f32_gemm_, mod_, "f32_gemm"), "get f32_gemm"); !r) return r;
    if (auto r = check(api_->cuStreamCreate(&stream_, 1 /*non-blocking*/), "cuStreamCreate"); !r) return r;
    if (auto r = check(api_->cuEventCreate(&ev0_, 0), "cuEventCreate"); !r) return r;
    if (auto r = check(api_->cuEventCreate(&ev1_, 0), "cuEventCreate"); !r) return r;

    const char* kq_names[] = {"q4k_gemv", "q5k_gemv", "q6k_gemv"};
    const char* kq_gemm_names[] = {"q4k_gemm", "q5k_gemm", "q6k_gemm"};
    for (int i = 0; i < 3; ++i) {
        if (auto r = check(api_->cuModuleGetFunction(&fn_kq_[i], mod_, kq_names[i]), kq_names[i]); !r) return r;
        if (auto r = check(api_->cuModuleGetFunction(&fn_kq_gemm_[i], mod_, kq_gemm_names[i]), kq_gemm_names[i]); !r) return r;
    }
    if (info_.cc_major >= 8) {
        if (auto r = load_module(&mod_sm80_, "matmul_sm80", kPtx_matmul_sm80); !r) {
            shutdown();
            return r;
        }
        const char* kq_tc_names[] = {"q4k_gemm_tc", "q5k_gemm_tc", "q6k_gemm_tc"};
        for (int i = 0; i < 3; ++i) {
            if (auto r = check(api_->cuModuleGetFunction(&fn_kq_gemm_tc_[i], mod_sm80_, kq_tc_names[i]), kq_tc_names[i]); !r) return r;
        }
    }
    info_.kernel_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    if (jit_modules > 0) info_.kernel_source = "PTX JIT";
    recompute_cache_budget();
    ready_ = true;
    return {};
}

void CudaBackend::recompute_cache_budget() {
    clear_weight_cache();
    size_t free_b = 0, total_b = 0;
    api_->cuMemGetInfo(&free_b, &total_b);
    // Weight cache may use free VRAM minus a reserve for activations, the display and other processes.
    const uint64_t reserve = std::max<uint64_t>(512ull << 20, total_b / 10);
    cache_budget_ = free_b > reserve ? free_b - reserve : 0;
}

Result<CUfunction> CudaBackend::function(const char* name) const {
    CUfunction f = nullptr;
    for (CUmodule m : {mod_, mod_decode_, mod_qwen35_, mod_sm80_}) {
        if (m && api_->cuModuleGetFunction(&f, m, name) == CUDA_SUCCESS && f) return f;
    }
    return fail(std::string("cuda: kernel not found: ") + name);
}

void CudaBackend::register_external_weight(const void* host, CUdeviceptr dev, size_t bytes) {
    external_[host] = DevBuf{dev, bytes};
}

void CudaBackend::drop_external_weights() {
    external_.clear();
    if (api_ && ctx_) recompute_cache_budget();
}

void CudaBackend::shutdown() {
    if (!api_) return;
    if (ctx_) api_->cuCtxSetCurrent(ctx_);
    clear_weight_cache();
    for (DevBuf* b : {&x_buf_, &y_buf_, &w_scratch_}) {
        if (b->ptr) api_->cuMemFree(b->ptr);
        *b = DevBuf{};
    }
    if (host_stage_) api_->cuMemFreeHost(host_stage_);
    host_stage_ = nullptr;
    host_stage_bytes_ = 0;
    if (ev0_) api_->cuEventDestroy(ev0_);
    if (ev1_) api_->cuEventDestroy(ev1_);
    ev0_ = ev1_ = nullptr;
    if (stream_) api_->cuStreamDestroy(stream_);
    stream_ = nullptr;
    if (mod_) api_->cuModuleUnload(mod_);
    mod_ = nullptr;
    if (mod_decode_) api_->cuModuleUnload(mod_decode_);
    mod_decode_ = nullptr;
    if (mod_qwen35_) api_->cuModuleUnload(mod_qwen35_);
    mod_qwen35_ = nullptr;
    if (mod_sm80_) api_->cuModuleUnload(mod_sm80_);
    mod_sm80_ = nullptr;
    for (int i = 0; i < 3; ++i) fn_kq_gemm_tc_[i] = nullptr;
    external_.clear();
    if (ctx_) api_->cuDevicePrimaryCtxRelease(dev_);
    ctx_ = nullptr;
    ready_ = false;
    model_kquant_enabled_ = false;
}

std::string CudaBackend::describe() const {
    char buf[384];
    std::snprintf(buf, sizeof(buf), "%s (CUDA sm_%d%d, %d SMs, %.1f GiB, ~%.0f GB/s, driver %d.%d, kernels: %s in %.0f ms)",
                  info_.name.c_str(), info_.cc_major, info_.cc_minor, info_.sm_count,
                  info_.vram_bytes / (1024.0 * 1024.0 * 1024.0), info_.peak_dram_gbps,
                  info_.driver_version / 1000, (info_.driver_version % 1000) / 10, info_.kernel_source.c_str(),
                  info_.kernel_load_ms);
    return buf;
}

Result<void> CudaBackend::ensure(DevBuf& b, size_t bytes) {
    if (b.bytes >= bytes) return {};
    if (b.ptr) api_->cuMemFree(b.ptr);
    b = DevBuf{};
    const size_t want = std::max<size_t>(bytes, 1u << 20);
    if (auto r = check(api_->cuMemAlloc(&b.ptr, want), "cuMemAlloc"); !r) return r;
    b.bytes = want;
    return {};
}

Result<void> CudaBackend::ensure_host(size_t bytes) {
    if (host_stage_bytes_ >= bytes) return {};
    if (host_stage_) api_->cuMemFreeHost(host_stage_);
    host_stage_ = nullptr;
    const size_t want = std::max<size_t>(bytes, 4u << 20);
    if (auto r = check(api_->cuMemAllocHost(&host_stage_, want), "cuMemAllocHost"); !r) return r;
    host_stage_bytes_ = want;
    return {};
}

void CudaBackend::clear_weight_cache() {
    if (!api_) return;
    for (auto& kv : cache_) api_->cuMemFree(kv.second.buf.ptr);
    cache_.clear();
    lru_.clear();
    cache_bytes_ = 0;
}

Result<CUdeviceptr> CudaBackend::weight_on_device(const void* host, size_t bytes, bool static_weight) {
    if (auto ex = external_.find(host); ex != external_.end() && ex->second.bytes == bytes) return ex->second.ptr;
    if (static_weight) {
        auto it = cache_.find(host);
        if (it != cache_.end() && it->second.buf.bytes == bytes) {
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            return it->second.buf.ptr;
        }
        if (bytes <= cache_budget_) {
            while (cache_bytes_ + bytes > cache_budget_ && !lru_.empty()) { // evict least recently used
                const void* victim = lru_.back();
                auto vit = cache_.find(victim);
                cache_bytes_ -= vit->second.buf.bytes;
                api_->cuMemFree(vit->second.buf.ptr);
                cache_.erase(vit);
                lru_.pop_back();
            }
            CUdeviceptr p = 0;
            if (api_->cuMemAlloc(&p, bytes) == CUDA_SUCCESS) {
                if (auto r = check(api_->cuMemcpyHtoDAsync(p, host, bytes, stream_), "upload weight"); !r) {
                    api_->cuMemFree(p);
                    return r.error();
                }
                lru_.push_front(host);
                cache_[host] = CachedWeight{DevBuf{p, bytes}, lru_.begin()};
                cache_bytes_ += bytes;
                return p;
            }
        }
    }
    // Uncached (dynamic or over budget): stream through a scratch buffer.
    if (auto r = ensure(w_scratch_, bytes); !r) return r.error();
    if (auto r = check(api_->cuMemcpyHtoDAsync(w_scratch_.ptr, host, bytes, stream_), "upload weight"); !r) {
        return r.error();
    }
    return w_scratch_.ptr;
}

Result<void> CudaBackend::run_matmul(CUfunction gemm, CUfunction gemv, const float* X, CUdeviceptr w, float* Y,
                                     uint32_t M, uint32_t N, uint32_t K) {
    const size_t x_bytes = size_t(M) * K * sizeof(float);
    const size_t y_bytes = size_t(M) * N * sizeof(float);
    if (auto r = ensure(x_buf_, x_bytes); !r) return r;
    if (auto r = ensure(y_buf_, y_bytes); !r) return r;
    if (auto r = ensure_host(std::max(x_bytes, y_bytes)); !r) return r;
    std::memcpy(host_stage_, X, x_bytes);
    if (auto r = check(api_->cuMemcpyHtoDAsync(x_buf_.ptr, host_stage_, x_bytes, stream_), "upload X"); !r) return r;

    api_->cuEventRecord(ev0_, stream_);
    if (M > 8 || !gemv) {
        CUdeviceptr xp = x_buf_.ptr, yp = y_buf_.ptr;
        void* args[] = {&xp, &w, &yp, &M, &N, &K};
        const unsigned gx = (N + 63) / 64, gy = (M + 63) / 64;
        if (auto r = check(api_->cuLaunchKernel(gemm, gx, gy, 1, 256, 1, 1, 0, stream_, args, nullptr), "launch gemm"); !r) {
            return r;
        }
    } else {
        // One warp per 8-row panel (4 warps per 128-thread block), up to 4 activation rows per launch.
        for (uint32_t m0 = 0; m0 < M; m0 += 4) {
            uint32_t mc = std::min<uint32_t>(4, M - m0);
            CUdeviceptr xp = x_buf_.ptr + size_t(m0) * K * sizeof(float);
            CUdeviceptr yp = y_buf_.ptr + size_t(m0) * N * sizeof(float);
            void* args[] = {&xp, &w, &yp, &mc, &N, &K};
            const unsigned panels = (N + 7) / 8;
            const unsigned blocks = (panels + 3) / 4;
            if (auto r = check(api_->cuLaunchKernel(gemv, blocks, 1, 1, 128, 1, 1, 0, stream_, args, nullptr), "launch gemv"); !r) {
                return r;
            }
        }
    }
    api_->cuEventRecord(ev1_, stream_);
    if (auto r = check(api_->cuMemcpyDtoHAsync(host_stage_, y_buf_.ptr, y_bytes, stream_), "download Y"); !r) return r;
    if (auto r = check(api_->cuStreamSynchronize(stream_), "cuStreamSynchronize"); !r) return r;
    float kms = 0.0f;
    if (api_->cuEventElapsedTime(&kms, ev0_, ev1_) == CUDA_SUCCESS) last_kernel_ms_ = kms;
    std::memcpy(Y, host_stage_, y_bytes);
    ++dispatches_;
    return {};
}

Result<void> CudaBackend::matmul_q8_0_panel8(const float* X, const uint8_t* W_panel8, float* Y, uint32_t M,
                                             uint32_t N, uint32_t K, bool static_weight) {
    if (!ready_) return fail("cuda: backend not ready");
    if ((K & 31u) != 0 || M == 0 || N == 0) return fail("cuda: q8 matmul needs K % 32 == 0 and M, N > 0");
    if (auto r = make_current(); !r) return r;
    const size_t w_bytes = size_t(N) * (K / 32) * 34;
    auto w = weight_on_device(W_panel8, w_bytes, static_weight);
    if (!w) return w.error();
    return run_matmul(fn_q8p8_gemm_, fn_q8p8_gemv_, X, *w, Y, M, N, K);
}

Result<bool> CudaBackend::cache_resident_weight(const void* host, size_t bytes) {
    if (!can_cache_weight(host, bytes)) return false;
    if (cache_.find(host) != cache_.end()) return true;
    if (auto r = make_current(); !r) return r.error();
    CUdeviceptr pointer = 0;
    if (api_->cuMemAlloc(&pointer, bytes) != CUDA_SUCCESS) return false;
    auto copied = check(api_->cuMemcpyHtoDAsync(pointer, host, bytes, stream_), "upload resident weight");
    if (copied) copied = check(api_->cuStreamSynchronize(stream_), "cache resident weight");
    if (!copied) {
        api_->cuMemFree(pointer);
        return copied.error();
    }
    lru_.push_front(host);
    cache_[host] = CachedWeight{DevBuf{pointer, bytes}, lru_.begin()};
    cache_bytes_ += bytes;
    if (model_kquant_enabled_) release_mapped_host_pages(host, bytes);
    return true;
}

bool CudaBackend::can_cache_weight(const void* host, size_t bytes) const {
    if (!ready_) return false;
    if (auto it = cache_.find(host); it != cache_.end()) return it->second.buf.bytes == bytes;
    return bytes <= cache_budget_ && cache_bytes_ <= cache_budget_ - bytes;
}

Result<void> CudaBackend::matmul_kquant(const int8_t* X, const float* scales, const uint8_t* W, float* Y,
                                       uint32_t M, uint32_t N, uint32_t K, GGMLType type, bool static_weight) {
    if (!ready_) return fail("cuda: backend not ready");
    if (!is_kquant(type) || !M || !N || !K || N % 8 || K % 256 || M > 65535)
        return fail("cuda: K-quant requires Q4_K/Q5_K/Q6_K, N % 8 == 0, K % 256 == 0, 0 < M <= 65535");
    if (auto r = make_current(); !r) return r;
    const size_t wb = size_t(N / 8) * (K / 256) * kq_panel_sb_bytes(type);
    if (model_kquant_enabled_ && static_weight) {
        auto admitted = cache_resident_weight(W, wb);
        if (!admitted) return admitted.error();
        if (!*admitted) return fail("cuda: resident K-quant allocation unavailable; use CPU fallback");
    }
    auto w = weight_on_device(W, wb, static_weight);
    if (!w) return w.error();
    const size_t xb = size_t(M) * K, doff = (xb + 255) & ~size_t(255);
    const size_t db = size_t(M) * (K / 256) * sizeof(float), yb = size_t(M) * N * sizeof(float);
    if (auto r = ensure(x_buf_, doff + db); !r) return r;
    if (auto r = ensure(y_buf_, yb); !r) return r;
    if (auto r = ensure_host(std::max(doff + db, yb)); !r) return r;
    std::memcpy(host_stage_, X, xb);
    std::memcpy(static_cast<char*>(host_stage_) + doff, scales, db);
    if (auto r = check(api_->cuMemcpyHtoDAsync(x_buf_.ptr, host_stage_, doff + db, stream_), "upload Q8_K"); !r) return r;
    CUdeviceptr xp = x_buf_.ptr, dp = xp + doff, wp = *w, yp = y_buf_.ptr;
    uint32_t qt = type == GGMLType::Q4_K ? 4 : type == GGMLType::Q5_K ? 5 : 6;
    void* args[] = {&xp, &dp, &wp, &yp, &M, &N, &K};
    api_->cuEventRecord(ev0_, stream_);
    if (M >= 2u && fn_kq_gemm_tc_[qt - 4]) {
        const unsigned grid_m = (M + 63u) / 64u;
        if (auto r = check(api_->cuLaunchKernel(fn_kq_gemm_tc_[qt - 4], ((N / 8) + 7) / 8, grid_m, 1, 256, 1, 1, 0, stream_, args, nullptr), "launch kq gemm tc"); !r) return r;
    } else if (M >= 2u && fn_kq_gemm_[qt - 4]) {
        const unsigned grid_m = (M + 7u) / 8u;
        if (auto r = check(api_->cuLaunchKernel(fn_kq_gemm_[qt - 4], ((N / 8) + 3) / 4, grid_m, 1, 128, 1, 1, 0, stream_, args, nullptr), "launch kq gemm"); !r) return r;
    } else {
        if (auto r = check(api_->cuLaunchKernel(fn_kq_[qt - 4], ((N / 8) + 3) / 4, M, 1, 128, 1, 1, 0, stream_, args, nullptr), "launch kq"); !r) return r;
    }
    api_->cuEventRecord(ev1_, stream_);
    if (auto r = check(api_->cuMemcpyDtoHAsync(host_stage_, yp, yb, stream_), "download KQ output"); !r) return r;
    if (auto r = check(api_->cuStreamSynchronize(stream_), "sync KQ"); !r) return r;
    float ms = 0;
    if (api_->cuEventElapsedTime(&ms, ev0_, ev1_) == CUDA_SUCCESS) last_kernel_ms_ = ms;
    std::memcpy(Y, host_stage_, yb);
    ++dispatches_;
    return {};
}

Result<void> CudaBackend::matmul_f32(const float* X, const float* W, float* Y, uint32_t M, uint32_t N, uint32_t K,
                                     bool static_weight) {
    if (!ready_) return fail("cuda: backend not ready");
    if (M == 0 || N == 0 || K == 0) return fail("cuda: empty matmul");
    if (auto r = make_current(); !r) return r;
    auto w = weight_on_device(W, size_t(N) * K * sizeof(float), static_weight);
    if (!w) return w.error();
    return run_matmul(fn_f32_gemm_, nullptr, X, *w, Y, M, N, K);
}

} // namespace winfer::cuda
