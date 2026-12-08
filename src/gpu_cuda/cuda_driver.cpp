#include "gpu_cuda/cuda_driver.hpp"

#include <mutex>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace winfer::cuda {

namespace {

void* open_lib() {
#ifdef _WIN32
    return reinterpret_cast<void*>(LoadLibraryW(L"nvcuda.dll"));
#else
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    return h;
#endif
}

void* sym(void* lib, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

template <class Fn>
bool bind(void* lib, Fn& fn, const char* name, const char* name_v2 = nullptr) {
    void* p = name_v2 ? sym(lib, name_v2) : nullptr; // prefer the _v2 (64-bit size_t) entry points
    if (!p) p = sym(lib, name);
    fn = reinterpret_cast<Fn>(p);
    return p != nullptr;
}

} // namespace

const DriverApi* load_driver(std::string* why_not) {
    static DriverApi api;
    static bool tried = false;
    static bool ok = false;
    static std::string reason;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (!tried) {
        tried = true;
        api.lib = open_lib();
        if (!api.lib) {
            reason = "no NVIDIA driver (nvcuda.dll / libcuda.so.1 not found)";
        } else {
            bool all = true;
            all &= bind(api.lib, api.cuInit, "cuInit");
            all &= bind(api.lib, api.cuDriverGetVersion, "cuDriverGetVersion");
            all &= bind(api.lib, api.cuDeviceGetCount, "cuDeviceGetCount");
            all &= bind(api.lib, api.cuDeviceGet, "cuDeviceGet");
            all &= bind(api.lib, api.cuDeviceGetName, "cuDeviceGetName");
            all &= bind(api.lib, api.cuDeviceGetAttribute, "cuDeviceGetAttribute");
            all &= bind(api.lib, api.cuDeviceTotalMem, "cuDeviceTotalMem", "cuDeviceTotalMem_v2");
            all &= bind(api.lib, api.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
            all &= bind(api.lib, api.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease", "cuDevicePrimaryCtxRelease_v2");
            all &= bind(api.lib, api.cuCtxSetCurrent, "cuCtxSetCurrent");
            all &= bind(api.lib, api.cuCtxSynchronize, "cuCtxSynchronize");
            all &= bind(api.lib, api.cuMemGetInfo, "cuMemGetInfo", "cuMemGetInfo_v2");
            all &= bind(api.lib, api.cuMemAlloc, "cuMemAlloc", "cuMemAlloc_v2");
            all &= bind(api.lib, api.cuMemFree, "cuMemFree", "cuMemFree_v2");
            all &= bind(api.lib, api.cuMemAllocHost, "cuMemAllocHost", "cuMemAllocHost_v2");
            all &= bind(api.lib, api.cuMemFreeHost, "cuMemFreeHost");
            all &= bind(api.lib, api.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync", "cuMemcpyHtoDAsync_v2");
            all &= bind(api.lib, api.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync", "cuMemcpyDtoHAsync_v2");
            all &= bind(api.lib, api.cuMemsetD8Async, "cuMemsetD8Async");
            all &= bind(api.lib, api.cuStreamCreate, "cuStreamCreate");
            all &= bind(api.lib, api.cuStreamDestroy, "cuStreamDestroy", "cuStreamDestroy_v2");
            all &= bind(api.lib, api.cuStreamSynchronize, "cuStreamSynchronize");
            all &= bind(api.lib, api.cuModuleLoadDataEx, "cuModuleLoadDataEx");
            all &= bind(api.lib, api.cuModuleLoadData, "cuModuleLoadData");
            all &= bind(api.lib, api.cuModuleUnload, "cuModuleUnload");
            all &= bind(api.lib, api.cuModuleGetFunction, "cuModuleGetFunction");
            all &= bind(api.lib, api.cuLaunchKernel, "cuLaunchKernel");
            bind(api.lib, api.cuGetErrorString, "cuGetErrorString");
            all &= bind(api.lib, api.cuEventCreate, "cuEventCreate");
            all &= bind(api.lib, api.cuEventRecord, "cuEventRecord");
            all &= bind(api.lib, api.cuEventSynchronize, "cuEventSynchronize");
            all &= bind(api.lib, api.cuEventElapsedTime, "cuEventElapsedTime");
            all &= bind(api.lib, api.cuEventDestroy, "cuEventDestroy", "cuEventDestroy_v2");
            bind(api.lib, api.cuStreamBeginCapture, "cuStreamBeginCapture", "cuStreamBeginCapture_v2");
            bind(api.lib, api.cuStreamEndCapture, "cuStreamEndCapture");
            bind(api.lib, api.cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
            bind(api.lib, api.cuGraphLaunch, "cuGraphLaunch");
            bind(api.lib, api.cuGraphExecDestroy, "cuGraphExecDestroy");
            bind(api.lib, api.cuGraphDestroy, "cuGraphDestroy");
            if (!all) {
                reason = "NVIDIA driver too old (missing driver API entry points)";
            } else if (api.cuInit(0) != CUDA_SUCCESS) {
                reason = "cuInit failed (driver present but no usable NVIDIA GPU)";
            } else {
                ok = true;
            }
        }
    }
    if (!ok) {
        if (why_not) *why_not = reason;
        return nullptr;
    }
    return &api;
}

std::string error_string(const DriverApi& api, CUresult r) {
    const char* s = nullptr;
    if (api.cuGetErrorString && api.cuGetErrorString(r, &s) == CUDA_SUCCESS && s) return std::string(s);
    return "CUDA error " + std::to_string(r);
}

} // namespace winfer::cuda
