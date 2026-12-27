#pragma once
// CPU CPTC16 routed-MoE forward: persistent pool + wide int8 rows + streaming GEMV.
// Core patterns adapted from exllamav3 cpu/moe_mul1.cpp (MIT, see THIRD_PARTY_NOTICES.md).

#include <cstdint>

namespace trex {
namespace cpu {

// Host pointers into a NCQ-v2-CPTC16 expert slab (see ExpertHostMeta offsets).
struct CpuMoEExpert {
    const void*    w1_tiles = nullptr; // [256][48][nw1] uint32, row-tile-major
    const uint16_t* su1     = nullptr; // fp16 [768]
    const uint16_t* sv1     = nullptr; // fp16 [4096]
    const void*    w2_tiles = nullptr; // [48][256][nw2] uint32
    const uint16_t* su2     = nullptr; // fp16 [4096]
    const uint16_t* sv2     = nullptr; // fp16 [768]
    int w1_rid = 0, w2_rid = 0;
    int w1_lbits = 12, w2_lbits = 12;
};

struct CpuMoEJob {
    const CpuMoEExpert* expert = nullptr;
    int tok_idx = 0; // row index into lat_in (BF16 [T, 768])
};

// Full routed-expert forward on CPU: x prep (su1 + H128 + int8 + optional wide rows),
// W1 GEMV + H128/relu2/su2/H128 quant, W2 GEMV + H128/sv2.
// `y2_out[j]` receives the 768-float output for input job j.
void cpu_moe_forward(
    const CpuMoEJob* jobs, int n_jobs,
    const uint16_t* lat_in_bf16, int lat_stride_bf16,
    float* y2_out,
    int n_threads
);

void cpu_moe_set_threads(int n_threads);
int  cpu_moe_threads();
void cpu_moe_set_wide(bool enabled);
bool cpu_moe_wide();
void cpu_moe_set_prof(bool enabled); // print phase timings for debug/tests

bool cpu_moe_has_avx2();
bool cpu_moe_has_avx512_vbmi(); // compiled-in path AND runtime CPU support

// Diagnostics: cumulative counts of wide (high/low split) rows prepared for
// W1 input and W2 input, and executed CPU jobs.
void cpu_moe_get_counts(uint64_t& jobs, uint64_t& wide_x, uint64_t& wide_h);

} // namespace cpu
} // namespace trex
