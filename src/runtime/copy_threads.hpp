#pragma once
// A few helper threads for copying file-mapped experts into locked memory before the DMA.
// One thread is far slower than the bus, and takes the page faults one at a time.
// The threads are deliberately not pinned to cores: a busy core would stall the whole copy.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace trex {

struct CopyPiece {
    uint8_t* dst;
    const uint8_t* src;
    size_t n;
};

class CopyThreads {
public:
    explicit CopyThreads(int helpers) {
        for (int i = 0; i < helpers; ++i) threads_.emplace_back([this] { loop(); });
    }
    ~CopyThreads() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto& t : threads_) t.join();
    }
    CopyThreads(const CopyThreads&) = delete;
    CopyThreads& operator=(const CopyThreads&) = delete;

    // Total copying threads to use on this PC, the caller included.
    static int default_threads() {
        return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 2, 8);
    }

    // Copies every piece; the calling thread helps. One caller at a time.
    void run(const CopyPiece* pieces, int count) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            pieces_ = pieces;
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            running_ = static_cast<int>(threads_.size());
            generation_++;
        }
        start_.notify_all();
        work(pieces, count);
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [this] { return running_ == 0; });
    }

private:
    void work(const CopyPiece* pieces, int count) {
        for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count;)
            std::memcpy(pieces[i].dst, pieces[i].src, pieces[i].n);
    }

    void loop() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            start_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            const CopyPiece* pieces = pieces_;
            const int count = count_;
            lk.unlock();
            work(pieces, count);
            lk.lock();
            if (--running_ == 0) done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable start_, done_;
    std::vector<std::thread> threads_;
    const CopyPiece* pieces_ = nullptr;
    int count_ = 0;
    std::atomic<int> next_{ 0 };
    int running_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

} // namespace trex
