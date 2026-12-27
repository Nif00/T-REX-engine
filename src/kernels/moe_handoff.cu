// Zero-SM-occupancy GPU<->CPU flag handoff adapted from exllamav3
// cpu/moe_handoff.cu (MIT, see THIRD_PARTY_NOTICES.md).

#include "kernels/moe_handoff.cuh"
#include "kernels/ptx.cuh"

#include <cuda.h>
#include <atomic>
#include <cstdint>

#ifdef __linux__
#include <dlfcn.h>
#else
#include <windows.h>
#endif

namespace trex {
namespace handoff {
namespace {

// Wait timeout: generous, the CPU may be chewing a full prefill chunk.
constexpr uint64_t MOE_WAIT_TIMEOUT_NS = 30000000000ull;
constexpr uint32_t MOE_SLEEP_MIN = 64;
constexpr uint32_t MOE_SLEEP_MAX = 2048;

// ---------------------------------------------------------------------------
// Fallback flag kernels (used when stream memory ops are unavailable/disabled)
// ---------------------------------------------------------------------------
__global__ void moe_flag_write_kernel(uint32_t* flag, uint32_t value) {
    ptx::stg_release_sys_u32(flag, value);
}

__global__ void moe_flag_wait_kernel(uint32_t* flag, uint32_t value, uint32_t* abort_flag) {
    uint64_t sleep = MOE_SLEEP_MIN;
    uint64_t waited = 0;
    while (true) {
        const uint32_t v = ptx::ldg_acquire_sys_u32(flag);
        if ((int32_t)(v - value) >= 0) return;
        __nanosleep((unsigned int)sleep);
        waited += sleep;
        if (sleep < MOE_SLEEP_MAX) sleep <<= 1;
        if (waited > MOE_WAIT_TIMEOUT_NS) {
            ptx::stg_release_sys_u32(abort_flag, 1u);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic resolution of the stream memory-operation entry points
// ---------------------------------------------------------------------------
typedef CUresult (CUDAAPI* fn_stream_wait32)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
typedef CUresult (CUDAAPI* fn_stream_write32)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

struct MemOps {
    fn_stream_wait32  wait  = nullptr;
    fn_stream_write32 write = nullptr;
    bool resolved = false;

    MemOps() {
#ifdef __linux__
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY);
        if (!h) return;
        wait = (fn_stream_wait32)dlsym(h, "cuStreamWaitValue32_v2");
        if (!wait) wait = (fn_stream_wait32)dlsym(h, "cuStreamWaitValue32");
        write = (fn_stream_write32)dlsym(h, "cuStreamWriteValue32_v2");
        if (!write) write = (fn_stream_write32)dlsym(h, "cuStreamWriteValue32");
#else
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        if (!h) h = LoadLibraryA("nvcuda.dll");
        if (!h) return;
        wait = (fn_stream_wait32)GetProcAddress(h, "cuStreamWaitValue32_v2");
        if (!wait) wait = (fn_stream_wait32)GetProcAddress(h, "cuStreamWaitValue32");
        write = (fn_stream_write32)GetProcAddress(h, "cuStreamWriteValue32_v2");
        if (!write) write = (fn_stream_write32)GetProcAddress(h, "cuStreamWriteValue32");
#endif
        resolved = (wait != nullptr) && (write != nullptr);
    }
};

MemOps& memops() {
    static MemOps m;
    return m;
}

std::atomic<bool> g_memops_ok{ true };
std::atomic<bool> g_memops_enabled{ true };

} // namespace

bool memops_resolved() { return memops().resolved; }

void set_memops_enabled(bool enabled) {
    g_memops_enabled.store(enabled, std::memory_order_relaxed);
}

bool memops_enabled() {
    return memops().resolved && g_memops_enabled.load(std::memory_order_relaxed);
}

void flag_write(uintptr_t flag, uint32_t value, cudaStream_t stream) {
    MemOps& m = memops();
    if (m.resolved && g_memops_enabled.load(std::memory_order_relaxed)
        && g_memops_ok.load(std::memory_order_relaxed)) {
        CUresult r = m.write((CUstream)stream, (CUdeviceptr)flag, (cuuint32_t)value, 0);
        if (r == CUDA_SUCCESS) return;
        g_memops_ok.store(false, std::memory_order_relaxed);
    }
    moe_flag_write_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint32_t*>(flag), value);
}

void flag_wait(uintptr_t flag, uint32_t value, uintptr_t abort_flag, cudaStream_t stream) {
    MemOps& m = memops();
    if (m.resolved && g_memops_enabled.load(std::memory_order_relaxed)
        && g_memops_ok.load(std::memory_order_relaxed)) {
        CUresult r = m.wait((CUstream)stream, (CUdeviceptr)flag, (cuuint32_t)value,
                            CU_STREAM_WAIT_VALUE_GEQ);
        if (r == CUDA_SUCCESS) return;
        g_memops_ok.store(false, std::memory_order_relaxed);
    }
    moe_flag_wait_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<uint32_t*>(flag), value, reinterpret_cast<uint32_t*>(abort_flag));
}

void host_store_release_u32(uint32_t* p, uint32_t v) {
#ifdef _MSC_VER
    (void)_InterlockedExchange(reinterpret_cast<volatile long*>(p), static_cast<long>(v));
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

uint32_t host_load_acquire_u32(const uint32_t* p) {
#ifdef _MSC_VER
    return static_cast<uint32_t>(_InterlockedCompareExchange(
        reinterpret_cast<volatile long*>(const_cast<uint32_t*>(p)), 0L, 0L));
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

} // namespace handoff
} // namespace trex
