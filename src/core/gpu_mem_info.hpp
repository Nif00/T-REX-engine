#pragma once
// Physical GPU memory query via NVML (dynamically loaded on Windows/WDDM) with
// cudaMemGetInfo fallback.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace trex {

namespace detail {

struct NvmlMemInfo {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

#ifdef _WIN32
struct NvmlApi {
    using InitFn    = int (*)();
    using ByBusFn   = int (*)(const char*, void**);
    using ByIdxFn   = int (*)(unsigned int, void**);
    using MemInfoFn = int (*)(void*, NvmlMemInfo*);

    HMODULE   lib    = nullptr;
    ByBusFn   by_bus = nullptr;
    ByIdxFn   by_idx = nullptr;
    MemInfoFn mem    = nullptr;
    bool      ready  = false;

    NvmlApi() {
        lib = LoadLibraryA("nvml.dll");
        if (!lib) lib = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (!lib) lib = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
        if (!lib) return;
        auto init = reinterpret_cast<InitFn>(GetProcAddress(lib, "nvmlInit_v2"));
        by_bus    = reinterpret_cast<ByBusFn>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        by_idx    = reinterpret_cast<ByIdxFn>(GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2"));
        mem       = reinterpret_cast<MemInfoFn>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo"));
        if (init && mem && (by_bus || by_idx) && init() == 0) {
            ready = true;
        }
    }
};

inline const NvmlApi& nvml_api() {
    static const NvmlApi api;
    return api;
}
#endif

} // namespace detail

inline bool gpu_mem_info_nvml(size_t& free_bytes, size_t& total_bytes) {
#ifdef _WIN32
    const auto& api = detail::nvml_api();
    if (!api.ready) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    void* handle = nullptr;
    char bus[32] = {};
    bool ok = false;
    if (api.by_bus && cudaDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), dev) == cudaSuccess) {
        ok = (api.by_bus(bus, &handle) == 0 && handle != nullptr);
    } else {
        (void)cudaGetLastError();
    }
    if (!ok && api.by_idx) {
        ok = (api.by_idx(static_cast<unsigned int>(dev), &handle) == 0 && handle != nullptr);
    }
    if (!ok) return false;
    detail::NvmlMemInfo m{};
    if (api.mem(handle, &m) != 0 || m.total == 0) return false;
    free_bytes  = static_cast<size_t>(m.free);
    total_bytes = static_cast<size_t>(m.total);
    return true;
#else
    (void)free_bytes;
    (void)total_bytes;
    return false;
#endif
}

inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    cudaError_t err = cudaMemGetInfo(free_bytes, total_bytes);
    if (err != cudaSuccess) return err;
    size_t nvml_free = 0, nvml_total = 0;
    if (gpu_mem_info_nvml(nvml_free, nvml_total)) {
        if (free_bytes)  *free_bytes  = std::min(*free_bytes, nvml_free);
        if (total_bytes) *total_bytes = std::min(*total_bytes, nvml_total);
    }
    return cudaSuccess;
}

} // namespace trex
