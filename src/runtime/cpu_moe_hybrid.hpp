#pragma once
// Persistent single-process CPU controller for hybrid (GPU hits + CPU misses)
// decode handoff. Requests are processed FIFO by one thread which runs the
// CPU pool and then publishes a host done flag consumed by a GPU stream wait.

#include "cpu/moe_cpu.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace trex {

struct HybridMoeRequest {
    uint32_t seq = 0;
    int n_jobs = 0;
    const uint16_t* lat = nullptr; // pinned BF16 [768]
    int lat_stride = 768;
    float* y2_out = nullptr;       // pinned float [n_jobs][768]
    std::vector<cpu::CpuMoEExpert> experts;
    std::vector<cpu::CpuMoEJob> jobs;
    uint32_t* data_flag = nullptr; // pinned mapped flag written by GPU after lat copy
    uint32_t* done_flag = nullptr; // pinned mapped flag published by CPU after y2_out
};

class HybridMoeController {
public:
    HybridMoeController();
    ~HybridMoeController();

    void start(int threads);
    void stop();
    bool running() const;

    // Copies/moves the request into the FIFO and wakes the controller.
    void enqueue(HybridMoeRequest&& req);

private:
    void loop();

    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<HybridMoeRequest> q_;
    bool quit_ = false;
    bool running_ = false;
    int threads_ = 0;
};

} // namespace trex
