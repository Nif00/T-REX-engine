#include "runtime/cpu_moe_hybrid.hpp"
#include "kernels/moe_handoff.cuh"

#include <chrono>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace trex {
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

} // namespace

HybridMoeController::HybridMoeController() = default;

HybridMoeController::~HybridMoeController() {
    stop();
}

void HybridMoeController::start(int threads) {
    std::lock_guard<std::mutex> lk(m_);
    if (running_) return;
    threads_ = threads;
    quit_ = false;
    running_ = true;
    th_ = std::thread(&HybridMoeController::loop, this);
}

void HybridMoeController::stop() {
    {
        std::lock_guard<std::mutex> lk(m_);
        if (!running_) return;
        quit_ = true;
        cv_.notify_all();
    }
    if (th_.joinable()) th_.join();
    {
        std::lock_guard<std::mutex> lk(m_);
        running_ = false;
        q_.clear();
    }
}

bool HybridMoeController::running() const {
    return running_;
}

void HybridMoeController::enqueue(HybridMoeRequest&& req) {
    {
        std::lock_guard<std::mutex> lk(m_);
        q_.push_back(std::move(req));
    }
    cv_.notify_one();
}

void HybridMoeController::loop() {
    while (true) {
        HybridMoeRequest req;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
            if (quit_ && q_.empty()) return;
            req = std::move(q_.front());
            q_.pop_front();
        }
        // Wait for the GPU stream to publish the staged latent input (stream
        // memop write -> mapped pinned flag) with a short spin.
        if (req.data_flag) {
            while ((int32_t)(handoff::host_load_acquire_u32(req.data_flag) - req.seq) < 0) {
                {
                    std::lock_guard<std::mutex> lk(m_);
                    if (quit_) return;
                }
                cpu_pause();
            }
        }
        if (req.n_jobs > 0 && req.y2_out && req.lat) {
            cpu::cpu_moe_forward(req.jobs.data(), req.n_jobs, req.lat, req.lat_stride,
                                 req.y2_out, threads_);
        }
        if (req.done_flag) {
            handoff::host_store_release_u32(req.done_flag, req.seq);
        }
    }
}

} // namespace trex
