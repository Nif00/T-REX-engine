#pragma once
// Persistent CPU worker pool adapted from exllamav3 cpu/moe_mul1.cpp
// (Pool/worker_loop; MIT, see THIRD_PARTY_NOTICES.md).
//
// Idle workers spin briefly then park on WaitOnAddress/WakeByAddressAll
// (Windows, Synchronization.lib) or a Linux futex. Dispatch carries the
// generation and participant count in one 64-bit word so a preempted worker
// can never pair a stale generation with the next dispatch's count.

#include <cstdint>

namespace trex {
namespace cpu {

using PoolFn = void (*)(void* ctx, int worker, int nworkers);

// threads <= 0: auto (physical cores, or TREX_CPU_THREADS env override).
void pool_init(int threads = 0);
void pool_set_threads(int threads);
int  pool_threads();
void pool_run(PoolFn fn, void* ctx, int participants = 0);
void pool_prime();

// Windows only (no-op elsewhere): OS physical-core-first thread pinning.
// TREX_CPU_PIN=0 (or EXL3_MOE_CPU_PIN=0) disables.
bool pool_pin_enabled();
void pool_shutdown();

} // namespace cpu
} // namespace trex
