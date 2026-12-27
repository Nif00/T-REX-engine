#pragma once
// Zero-SM-occupancy GPU<->CPU flag handoff adapted from exllamav3
// cpu/moe_handoff.cu (MIT, see THIRD_PARTY_NOTICES.md).
//
// The GPU side prefers cuStreamWaitValue32_v2 / cuStreamWriteValue32_v2,
// resolved dynamically from nvcuda.dll (Windows) or libcuda.so.1 (Linux):
// the stream front-end executes the wait/write with no SM occupancy and no
// kernel-launch cost. Fallback 1-block kernels use system-scope
// acquire/release with exponential __nanosleep and an abort flag.

#include <cuda_runtime.h>
#include <cstdint>

namespace trex {
namespace handoff {

// Dynamic driver symbol resolution (done once on first call).
bool memops_resolved();
void set_memops_enabled(bool enabled);
bool memops_enabled();

// Flag operations enqueued on `stream`. `flag` may point to device memory or
// registered/mapped pinned host memory (UVA). Only enabled for CPTC16 hybrid use.
void flag_write(uintptr_t flag, uint32_t value, cudaStream_t stream);
void flag_wait(uintptr_t flag, uint32_t value, uintptr_t abort_flag, cudaStream_t stream);

// Host side of the handoff (release store / acquire load on pinned flags).
void host_store_release_u32(uint32_t* p, uint32_t v);
uint32_t host_load_acquire_u32(const uint32_t* p);

} // namespace handoff
} // namespace trex
