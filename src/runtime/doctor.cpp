#include "runtime/doctor.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <unistd.h>
#endif

namespace trex {
namespace {

struct Report {
    int problems = 0;
    void ok(const char* what, const std::string& detail) { std::printf("  [ ok ] %-12s %s\n", what, detail.c_str()); }
    void note(const char* what, const std::string& detail) { std::printf("  [note] %-12s %s\n", what, detail.c_str()); }
    void fail(const char* what, const std::string& detail) { std::printf("  [FAIL] %-12s %s\n", what, detail.c_str()); ++problems; }
};

std::string gib(double bytes) {
    char s[32];
    std::snprintf(s, sizeof(s), "%.1f GiB", bytes / (1024.0 * 1024.0 * 1024.0));
    return s;
}

bool cpu_has(const char* feature) {
#ifdef _WIN32
    int regs[4] = {};
    __cpuidex(regs, 7, 0);
    if (std::strcmp(feature, "avx2") == 0) return (regs[1] >> 5) & 1;
    return ((regs[1] >> 16) & 1) && ((regs[1] >> 30) & 1); // AVX-512 F and BW
#else
    __builtin_cpu_init();
    if (std::strcmp(feature, "avx2") == 0) return __builtin_cpu_supports("avx2");
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#endif
}

bool memory(uint64_t& total, uint64_t& available) {
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return false;
    total = m.ullTotalPhys;
    available = m.ullAvailPhys;
#else
    const long page = sysconf(_SC_PAGESIZE);
    total = static_cast<uint64_t>(sysconf(_SC_PHYS_PAGES)) * page;
    available = static_cast<uint64_t>(sysconf(_SC_AVPHYS_PAGES)) * page;
#endif
    return true;
}

} // namespace

int run_doctor(const std::string& model_path, int device) {
    Report r;
    std::printf("t-rex-engine doctor\n");

    int driver = 0;
    cudaDriverGetVersion(&driver);
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        r.fail("GPU", "no NVIDIA GPU that CUDA can use (check that the driver is installed and current)");
    } else {
        const std::string version = std::to_string(driver / 1000) + "." + std::to_string((driver % 1000) / 10);
        if (driver < 12000) r.fail("driver", "supports CUDA " + version + "; 12.0 or later is needed. Update the NVIDIA driver.");
        else if (driver < 12090) r.note("driver", "supports CUDA " + version + "; built with 12.9, so a newer driver is advisable");
        else r.ok("driver", "supports CUDA " + version);

        for (int i = 0; i < count; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
            const std::string name = "GPU " + std::to_string(i);
            const std::string what = std::string(p.name) + ", compute " + std::to_string(p.major) + "." +
                                     std::to_string(p.minor) + ", " + gib(static_cast<double>(p.totalGlobalMem));
            if (p.major < 8) r.note(name.c_str(), what + " (too old: RTX 30 series or newer is needed)");
            else r.ok(name.c_str(), what);
            if (i == device && p.major < 8) r.fail("--device", "the selected GPU is too old");
        }
        if (device < 0 || device >= count) {
            r.fail("--device", "there is no GPU " + std::to_string(device));
        } else {
            size_t free_bytes = 0, total_bytes = 0;
            if (cudaSetDevice(device) == cudaSuccess && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                const std::string text = gib(static_cast<double>(free_bytes)) + " free of " + gib(static_cast<double>(total_bytes));
                if (free_bytes < (5ull << 30)) r.note("free VRAM", text + "; close other programs that use the GPU");
                else r.ok("free VRAM", text);
            }
        }
    }

    if (cpu_has("avx2")) {
        r.ok("CPU", std::to_string(std::thread::hardware_concurrency()) + " threads, AVX2" +
                    (cpu_has("avx512") ? " and AVX-512" : ""));
    } else {
        r.fail("CPU", "AVX2 is needed");
    }

    uint64_t total = 0, available = 0;
    if (memory(total, available)) {
        const std::string text = gib(static_cast<double>(available)) + " available of " + gib(static_cast<double>(total));
        if (total < (30ull << 30)) r.note("RAM", text + "; expert layers will be read from the model file (slower)");
        else r.ok("RAM", text);
    }

    std::error_code ec;
    namespace fs = std::filesystem;
    if (fs::is_regular_file(model_path, ec)) {
        char magic[8] = {};
        FILE* f = std::fopen(model_path.c_str(), "rb");
        const size_t got = f ? std::fread(magic, 1, 8, f) : 0;
        if (f) std::fclose(f);
        if (got == 8 && std::memcmp(magic, "TREX\0\0\0\0", 8) == 0) {
            r.ok("model", model_path + " (" + gib(static_cast<double>(fs::file_size(model_path, ec))) + ")");
        } else {
            r.fail("model", model_path + " is not a .trex model");
        }
    } else if (fs::exists(fs::path(model_path) / "non_experts.trex", ec) || fs::exists(fs::path(model_path) / "non_experts.ncq", ec)) {
        r.ok("model", "model folder " + model_path);
    } else {
        r.fail("model", "no model at \"" + model_path + "\" (pass it with -m)");
    }

    if (r.problems) std::printf("%d problem(s) to fix before the engine can run.\n", r.problems);
    else std::printf("Nothing here stops the engine from running.\n");
    return r.problems ? 1 : 0;
}

} // namespace trex
