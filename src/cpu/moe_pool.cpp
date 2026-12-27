// Persistent CPU worker pool adapted from exllamav3 cpu/moe_mul1.cpp
// (MIT, see THIRD_PARTY_NOTICES.md).

#include "cpu/moe_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <windows.h>
#else
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#endif

namespace trex {
namespace cpu {
namespace {

inline void cpu_pause() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__linux__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

bool pin_enabled_env() {
    static const bool v = [] {
        const char* e = std::getenv("TREX_CPU_PIN");
        if (!e) e = std::getenv("EXL3_MOE_CPU_PIN");
        return !(e && e[0] == '0');
    }();
    return v;
}

#if defined(_WIN32)
struct CoreOrder {
    std::vector<int> order;
    int n_phys = 0;
};

CoreOrder physical_core_order_win() {
    CoreOrder co;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return co;
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        return co;
    }
    std::vector<int> smt_siblings;
    size_t off = 0;
    while (off < len) {
        auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Relationship == RelationProcessorCore) {
            bool first = true;
            for (WORD g = 0; g < rec->Processor.GroupCount; ++g) {
                const GROUP_AFFINITY& ga = rec->Processor.GroupMask[g];
                for (int bit = 0; bit < 64; ++bit) {
                    if (ga.Mask & (KAFFINITY(1) << bit)) {
                        const int enc = (static_cast<int>(ga.Group) << 16) | bit;
                        if (first) { co.order.push_back(enc); first = false; }
                        else smt_siblings.push_back(enc);
                    }
                }
            }
        }
        off += rec->Size;
    }
    co.n_phys = static_cast<int>(co.order.size());
    co.order.insert(co.order.end(), smt_siblings.begin(), smt_siblings.end());
    return co;
}
#endif

struct Pool {
    static constexpr int DISPATCH_NW_BITS = 16;
    static int dispatch_nw(uint64_t d) {
        return static_cast<int>(d & ((1ull << DISPATCH_NW_BITS) - 1));
    }

    std::atomic<uint64_t> dispatch{ 0 };
    uint64_t generation = 0;
    std::atomic<uint64_t> done{ 0 };
    std::atomic<PoolFn> fn{ nullptr };
    void* ctx = nullptr;
    int num_workers = 1;
    std::atomic<int> limit{ 1 };
    std::atomic<int> live{ 0 };
    int spawned = 0;
    std::vector<int> core_order;
    bool pin = false;
#ifndef _WIN32
    std::atomic<uint32_t> futex_word{ 0 };
    void futex_wait(uint32_t expect) {
#if defined(__linux__)
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&futex_word),
                FUTEX_WAIT_PRIVATE, expect, nullptr, nullptr, 0);
#else
        (void)expect;
        std::this_thread::yield();
#endif
    }
    void futex_wake_all() {
        futex_word.fetch_add(1, std::memory_order_acq_rel);
#if defined(__linux__)
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&futex_word),
                FUTEX_WAKE_PRIVATE, 0x7fffffff, nullptr, nullptr, 0);
#endif
    }
#else
    void wake_all() { WakeByAddressAll(const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(&dispatch))); }
#endif

    void pin_self(int idx) {
#if defined(_WIN32)
        if (!pin || core_order.empty()) return;
        const int enc = core_order[(idx) % core_order.size()];
        GROUP_AFFINITY ga{};
        ga.Group = static_cast<WORD>(enc >> 16);
        ga.Mask = KAFFINITY(1) << (enc & 0xffff);
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
        (void)idx;
#endif
    }

    void worker_loop(int idx, uint64_t seen) {
        pin_self(idx);
        int idle = 0;
        while (true) {
            const uint64_t g = dispatch.load(std::memory_order_acquire);
            if (g == seen) {
                if (idx >= limit.load(std::memory_order_relaxed)) {
                    live.fetch_sub(1, std::memory_order_release);
                    return;
                }
                if (++idle < 65536) { cpu_pause(); continue; }
#ifdef _WIN32
                uint64_t cmp = seen;
                WaitOnAddress(reinterpret_cast<volatile void*>(&dispatch), &cmp, sizeof(uint64_t), INFINITE);
#else
                const uint32_t w = futex_word.load(std::memory_order_acquire);
                if (dispatch.load(std::memory_order_acquire) == seen) futex_wait(w);
#endif
                idle = 0;
                continue;
            }
            idle = 0;
            seen = g;
            const int nw = dispatch_nw(g);
            if (idx < nw) {
                fn.load(std::memory_order_relaxed)(ctx, idx, nw);
                done.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void wake_workers() {
#ifdef _WIN32
        wake_all();
#else
        futex_wake_all();
#endif
    }

    void ensure(int n) {
        if (n < 1) n = 1;
#if defined(_WIN32)
        if (pin_enabled_env() && core_order.empty()) {
            CoreOrder co = physical_core_order_win();
            core_order = std::move(co.order);
            pin = !core_order.empty();
        } else if (!pin_enabled_env()) {
            pin = false;
        }
#endif
        if (spawned > n - 1) {
            limit.store(n, std::memory_order_relaxed);
            wake_workers();
            while (live.load(std::memory_order_acquire) > n - 1) {
                wake_workers();
                std::this_thread::yield();
            }
            spawned = n - 1;
        }
        limit.store(std::max(n, 1), std::memory_order_relaxed);
        while (spawned < n - 1) {
            live.fetch_add(1, std::memory_order_relaxed);
            std::thread(&Pool::worker_loop, this, spawned + 1,
                        dispatch.load(std::memory_order_relaxed)).detach();
            ++spawned;
        }
        num_workers = n;
        pin_self(0);
    }

    void prime() {
        dispatch.store((++generation) << DISPATCH_NW_BITS, std::memory_order_release);
        wake_workers();
    }

    void run(PoolFn f, void* c, int n_req) {
        int n = num_workers;
        if (n_req > 0 && n_req < n) n = n_req;
        if (n <= 1) { f(c, 0, 1); return; }
        ctx = c;
        fn.store(f, std::memory_order_relaxed);
        const uint64_t d0 = done.load(std::memory_order_acquire);
        ++generation;
        dispatch.store((generation << DISPATCH_NW_BITS) | static_cast<uint64_t>(n),
                       std::memory_order_release);
        wake_workers();
        f(c, 0, n);
        while (static_cast<int64_t>(done.load(std::memory_order_acquire) - d0) < n - 1)
            cpu_pause();
    }

    void shutdown() {
        limit.store(0, std::memory_order_relaxed);
        dispatch.store((++generation) << DISPATCH_NW_BITS, std::memory_order_release);
        wake_workers();
        while (live.load(std::memory_order_acquire) > 0) {
            wake_workers();
            std::this_thread::yield();
        }
        spawned = 0;
        num_workers = 1;
        limit.store(1, std::memory_order_relaxed);
    }
};

Pool g_pool;
std::mutex g_pool_mutex;
bool g_pool_ready = false;

int default_threads() {
    if (const char* e = std::getenv("TREX_CPU_THREADS")) {
        int t = std::atoi(e);
        if (t > 0) return t;
    }
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
#if defined(_WIN32)
    if (pin_enabled_env()) {
        CoreOrder co = physical_core_order_win();
        if (co.n_phys > 0) return co.n_phys;
    }
#endif
    // Assume 2-way SMT when the count looks like an SMT topology.
    return (hc > 1) ? static_cast<int>(hc / 2) : 1;
}

} // namespace

void pool_init(int threads) {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    const int n = threads > 0 ? threads : default_threads();
    g_pool.ensure(n);
    g_pool_ready = true;
}

void pool_set_threads(int threads) {
    pool_init(threads);
}

int pool_threads() {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    return g_pool.num_workers;
}

void pool_run(PoolFn fn, void* ctx, int participants) {
    if (!g_pool_ready) pool_init(0);
    g_pool.run(fn, ctx, participants);
}

void pool_prime() {
    if (!g_pool_ready) return;
    g_pool.prime();
}

bool pool_pin_enabled() {
    return pin_enabled_env();
}

void pool_shutdown() {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    if (g_pool_ready) {
        g_pool.shutdown();
        g_pool_ready = false;
    }
}

} // namespace cpu
} // namespace trex
