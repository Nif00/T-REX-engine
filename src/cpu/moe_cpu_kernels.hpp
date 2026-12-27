#pragma once
// Shared declarations for the CPTC16 CPU kernels (AVX2 TU and AVX-512 VBMI TU).

#include <cstdint>

namespace trex {
namespace cpu {

static constexpr int CPTC_LAT_DIM = 768;
static constexpr int CPTC_HID_DIM = 4096;
static constexpr float CPTC_G_SCALE_128 = 0.02094541313872015f;
static constexpr float CPTC_INV_SQRT128 = 0.08838834764831845f;
static constexpr int CPTC_MAX_ROWS = 32;         // tokens per expert run / pass
static constexpr int CPTC_SLOT_STRIDE = 2;       // fixed 2 slots per job (hi/lo wide rows)

// CPTC16 matrix GEMV: out[slot] = sum over kt (int-dot(weights, x_i8[slot])) * x_sc[slot][block],
// per-64 scale blocks, matching cptc16_w1_body / cptc16_w2_body accumulator order.
// `tiles` is host memory laid out [rt_count][kt_count][nw] uint32.
struct GemvKernelDesc {
    const uint32_t* tiles = nullptr;
    int rt_count = 0;
    int kt_count = 0;
    int rid = 0;
    int l_bits = 12;
    int nw = 0;
    const int8_t* x_i8 = nullptr;      // [max_slot][x_stride_k]
    const float* x_sc = nullptr;       // [max_slot][x_sc_stride]
    int x_stride_k = 0;
    int x_sc_stride = 0;
    const int32_t* slot_ids = nullptr; // [n_slots]
    int n_slots = 0;
    float* out = nullptr;              // [max_slot][out_stride]
    int out_stride = 0;
};

void gemv_cptc16_avx2(const GemvKernelDesc* descs, int n_descs, int worker, int nworkers);
void gemv_cptc16_avx512(const GemvKernelDesc* descs, int n_descs, int worker, int nworkers);

// Reference / test decoders: decode one 16x16 tile (nw uint32 words) to row-major int8[256].
void decode_tile_scalar_cpu(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]);
bool decode_tile_avx2_cpu(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]);
bool decode_tile_avx512_cpu(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]);

} // namespace cpu
} // namespace trex
