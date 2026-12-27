// CPU CPTC16 routed-MoE forward: persistent pool + wide int8 rows + streaming GEMV.
// Adapted from exllamav3 cpu/moe_mul1.cpp patterns (Pool, prepare_rows/fold_rows,
// k-major streaming GEMV, wide WIDE_LEVELS = 127*128 rows) and retargeted to the
// NCQ-v2-CPTC16 16x16 codebook (MIT, see THIRD_PARTY_NOTICES.md).

#include "cpu/moe_cpu.hpp"
#include "cpu/moe_cpu_kernels.hpp"
#include "cpu/moe_pool.hpp"
#include "kernels/codebook.cuh"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

namespace trex {
namespace cpu {
namespace {

// AVX-512 VBMI/VNNI translation unit is always built (see CMakeLists.txt);
// runtime CPUID decides whether it is ever entered.
static bool avx512_compiled() { return true; }

static constexpr int WIDE_LEVELS = 127 * 128; // 15-bit dynamic range per block
static constexpr int WIDE_ZERO_DIV = 16;      // go wide when > 1/16 activations round to 0
static constexpr int MAX_SLOTS_BATCH = 64;    // <= CPTC_MAX_ROWS * 2

// ---------------------------------------------------------------------------
// Scalar / conversion helpers
// ---------------------------------------------------------------------------

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        exp = 113;
        while (!(mant & 0x400u)) { mant <<= 1; --exp; }
        mant &= 0x3FFu;
        out = sign | (exp << 23) | (mant << 13);
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // NaN
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb; // round-to-nearest-even
    return (uint16_t)(u >> 16);
}

inline float clamped_relu2_bf16(float x) {
    // 16 * tanh(x/16), rounded to BF16, then clamp to >=0 and square.
    float t = 16.0f * std::tanh(x * 0.0625f);
    float c = bf16_to_f32(f32_to_bf16(t));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

inline int rint_i32(float x) {
    return _mm_cvtss_si32(_mm_set_ss(x));
}

inline void fwht128_scaled(float* v) {
    // Exact operation order of the GPU cptc_fwht128_warp (hadamard.cuh):
    // local 4-point butterfly on lane + k*32, then shuffle stages 16..1,
    // then multiply by 1/sqrt(128). This keeps CPU int8 quantization rounds
    // aligned with the GPU path on all but libm/bf16 boundary cases.
    for (int l = 0; l < 32; ++l) {
        float v0 = v[l], v1 = v[l + 32], v2 = v[l + 64], v3 = v[l + 96];
        float a, b;
        a = v0; b = v2; v0 = a + b; v2 = a - b;
        a = v1; b = v3; v1 = a + b; v3 = a - b;
        a = v0; b = v1; v0 = a + b; v1 = a - b;
        a = v2; b = v3; v2 = a + b; v3 = a - b;
        v[l] = v0; v[l + 32] = v1; v[l + 64] = v2; v[l + 96] = v3;
    }
    for (int step = 16; step >= 1; step >>= 1) {
        for (int base = 0; base < 32; base += 2 * step) {
            for (int l = base; l < base + step; ++l) {
                for (int k = 0; k < 4; ++k) {
                    const int lo = l + k * 32;
                    const int hi = l + step + k * 32;
                    const float a = v[lo];
                    const float b = v[hi];
                    v[lo] = b + a;
                    v[hi] = a - b;
                }
            }
        }
    }
    const float s = CPTC_INV_SQRT128;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

// ---------------------------------------------------------------------------
// CPTC16 CPU codebook
// ---------------------------------------------------------------------------

template <int RID> struct RateT;
template <> struct RateT<0> { static constexpr int K0 = 2, K1 = 1, K2 = 2, K3 = 1; };
template <> struct RateT<1> { static constexpr int K0 = 2, K1 = 2, K2 = 2, K3 = 1; };
template <> struct RateT<2> { static constexpr int K0 = 2, K1 = 2, K2 = 2, K3 = 2; };
template <> struct RateT<3> { static constexpr int K0 = 3, K1 = 2, K2 = 2, K3 = 2; };
template <> struct RateT<4> { static constexpr int K0 = 3, K1 = 2, K2 = 3, K3 = 2; };
template <> struct RateT<5> { static constexpr int K0 = 3, K1 = 3, K2 = 3, K3 = 2; };
template <> struct RateT<6> { static constexpr int K0 = 3, K1 = 3, K2 = 3, K3 = 3; };
template <> struct RateT<7> { static constexpr int K0 = 4, K1 = 3, K2 = 3, K3 = 3; };
template <> struct RateT<8> { static constexpr int K0 = 4, K1 = 3, K2 = 4, K3 = 3; };
template <int RID> struct RateV {
    using R = RateT<RID>;
    static constexpr int B4 = R::K0 + R::K1 + R::K2 + R::K3;
    static constexpr int NW = 2 * B4;
};

// Reference scalar 16x16 tile decode.
void decode_tile_scalar_raw(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]) {
    uint32_t pad[64];
    for (int i = 0; i < nw; ++i) pad[i] = tw[i];
    pad[nw] = pad[0];
    const int K0 = cptc::KTAB[rid][0];
    const int K1 = cptc::KTAB[rid][1];
    const int K2 = cptc::KTAB[rid][2];
    const int K3 = cptc::KTAB[rid][3];
    const int B4 = K0 + K1 + K2 + K3;
    const uint32_t lmask = (1u << l_bits) - 1u;
    for (int q = 0; q < 64; ++q) {
        const int bp = (63 - q) * B4;
        const int wi = bp >> 5;
        const int bo = bp & 31;
        const uint64_t win = ((static_cast<uint64_t>(pad[wi]) |
                               (static_cast<uint64_t>(pad[wi + 1]) << 32)) >> bo);
        const uint32_t s3 = static_cast<uint32_t>(win) & lmask;
        const uint32_t s2 = static_cast<uint32_t>(win >> K3) & lmask;
        const uint32_t s1 = static_cast<uint32_t>(win >> (K3 + K2)) & lmask;
        const uint32_t s0 = static_cast<uint32_t>(win >> (K3 + K2 + K1)) & lmask;
        const int8_t v0 = cptc::T128_I8[cptc::xor128(s0, K0)];
        const int8_t v1 = cptc::T128_I8[cptc::xor128(s1, K1)];
        const int8_t v2 = cptc::T128_I8[cptc::xor128(s2, K2)];
        const int8_t v3 = cptc::T128_I8[cptc::xor128(s3, K3)];
        const int row = q >> 2;
        const int cq = (q & 3) * 4;
        out[row * 16 + cq + 0] = v0;
        out[row * 16 + cq + 1] = v1;
        out[row * 16 + cq + 2] = v2;
        out[row * 16 + cq + 3] = v3;
    }
}

// ---------------------------------------------------------------------------
// AVX2 tile decode: 4x vpshufb + 3x vpblendvb + vpsignb over 32 weights,
// exploiting the T128 antisymmetry (64 magnitudes, sign from index bit 6).
// ---------------------------------------------------------------------------

template <int K>
inline __m256i hash8_avx2(__m256i s) {
    const __m256i mult = _mm256_set1_epi32(0x9E3779B1u);
    const __m256i h = _mm256_mullo_epi32(_mm256_srli_epi32(s, K), mult);
    const __m256i sh = _mm256_slli_epi32(s, 7 - K);
    return _mm256_and_si256(_mm256_xor_si256(sh, _mm256_srli_epi32(h, 25)),
                            _mm256_set1_epi32(127));
}

inline __m128i pack16_dwords_avx2(__m256i v0, __m256i v1) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i t0 = _mm256_shuffle_epi8(v0, shuf);
    const __m256i t1 = _mm256_shuffle_epi8(v1, shuf);
    const __m128i a0 = _mm256_castsi256_si128(t0);
    const __m128i a1 = _mm256_extracti128_si256(t0, 1);
    const __m128i b0 = _mm256_castsi256_si128(t1);
    const __m128i b1 = _mm256_extracti128_si256(t1, 1);
    const __m128i l0 = _mm_unpacklo_epi32(a0, a1);
    const __m128i l1 = _mm_unpacklo_epi32(b0, b1);
    return _mm_unpacklo_epi64(l0, l1);
}

// Decode two 16-byte index vectors (32 weights) with the antisymmetric 64-mag LUT.
inline __m256i lut128_x2_avx2(__m128i idx_a, __m128i idx_b) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(idx_a), idx_b, 1);
    const __m256i mask3f = _mm256_set1_epi8(0x3F);
    const __m256i lo6 = _mm256_and_si256(idx, mask3f);
    const __m256i bit6clear = _mm256_cmpeq_epi8(
        _mm256_and_si256(idx, _mm256_set1_epi8(0x40)), zero);
    const __m256i mi = _mm256_xor_si256(lo6, _mm256_and_si256(bit6clear, mask3f));

    const __m256i M0 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(cptc::T128_I8 + 64 + 0)));
    const __m256i M1 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(cptc::T128_I8 + 64 + 16)));
    const __m256i M2 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(cptc::T128_I8 + 64 + 32)));
    const __m256i M3 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(cptc::T128_I8 + 64 + 48)));
    const __m256i low = _mm256_and_si256(mi, _mm256_set1_epi8(0x0F));
    const __m256i q0 = _mm256_shuffle_epi8(M0, low);
    const __m256i q1 = _mm256_shuffle_epi8(M1, low);
    const __m256i q2 = _mm256_shuffle_epi8(M2, low);
    const __m256i q3 = _mm256_shuffle_epi8(M3, low);
    const __m256i b4 = _mm256_cmpgt_epi8(_mm256_and_si256(mi, _mm256_set1_epi8(0x10)), zero);
    const __m256i b5 = _mm256_cmpgt_epi8(_mm256_and_si256(mi, _mm256_set1_epi8(0x20)), zero);
    const __m256i r01 = _mm256_blendv_epi8(q0, q1, b4);
    const __m256i r23 = _mm256_blendv_epi8(q2, q3, b4);
    const __m256i mag = _mm256_blendv_epi8(r01, r23, b5);
    const __m256i sign = _mm256_blendv_epi8(_mm256_set1_epi8(1),
                                            _mm256_set1_epi8(static_cast<char>(-1)),
                                            bit6clear);
    return _mm256_sign_epi8(mag, sign);
}

template <int RID, int CQ>
inline void extract_quads16(const uint32_t* tw, uint32_t lmask, uint32_t (&f)[4][16]) {
    using R = RateT<RID>;
    constexpr int B4 = RateV<RID>::B4;
    for (int r = 0; r < 16; ++r) {
        const int bp = (63 - (4 * r + CQ)) * B4;
        const int wi = bp >> 5;
        const int bo = bp & 31;
        const uint64_t win = ((static_cast<uint64_t>(tw[wi]) |
                               (static_cast<uint64_t>(tw[wi + 1]) << 32)) >> bo);
        f[0][r] = static_cast<uint32_t>(win >> (R::K3 + R::K2 + R::K1)) & lmask;
        f[1][r] = static_cast<uint32_t>(win >> (R::K3 + R::K2)) & lmask;
        f[2][r] = static_cast<uint32_t>(win >> R::K3) & lmask;
        f[3][r] = static_cast<uint32_t>(win) & lmask;
    }
}

template <int RID, int CQ>
inline void decode_cq_avx2(const uint32_t* tw, uint32_t lmask, __m128i out[4]) {
    using R = RateT<RID>;
    alignas(32) uint32_t f[4][16];
    extract_quads16<RID, CQ>(tw, lmask, f);
    auto hash_field = [&](int p, auto kconst) -> __m128i {
        constexpr int K = decltype(kconst)::value;
        (void)kconst;
        __m256i a = hash8_avx2<K>(_mm256_load_si256(reinterpret_cast<const __m256i*>(&f[p][0])));
        __m256i b = hash8_avx2<K>(_mm256_load_si256(reinterpret_cast<const __m256i*>(&f[p][8])));
        return pack16_dwords_avx2(a, b);
    };
    const __m128i i0 = hash_field(0, std::integral_constant<int, R::K0>{});
    const __m128i i1 = hash_field(1, std::integral_constant<int, R::K1>{});
    const __m128i i2 = hash_field(2, std::integral_constant<int, R::K2>{});
    const __m128i i3 = hash_field(3, std::integral_constant<int, R::K3>{});
    const __m256i w01 = lut128_x2_avx2(i0, i1);
    const __m256i w23 = lut128_x2_avx2(i2, i3);
    const __m128i c0 = _mm256_castsi256_si128(w01);
    const __m128i c1 = _mm256_extracti128_si256(w01, 1);
    const __m128i c2 = _mm256_castsi256_si128(w23);
    const __m128i c3 = _mm256_extracti128_si256(w23, 1);
    // 4 columns x 16 rows -> 4 row groups of 4 rows x 4 cols
    const __m128i t0 = _mm_unpacklo_epi8(c0, c1); // rows 0..7, c0/c1
    const __m128i t1 = _mm_unpacklo_epi8(c2, c3);
    const __m128i t2 = _mm_unpackhi_epi8(c0, c1); // rows 8..15
    const __m128i t3 = _mm_unpackhi_epi8(c2, c3);
    out[0] = _mm_unpacklo_epi16(t0, t1); // rows 0..3
    out[1] = _mm_unpackhi_epi16(t0, t1); // rows 4..7
    out[2] = _mm_unpacklo_epi16(t2, t3); // rows 8..11
    out[3] = _mm_unpackhi_epi16(t2, t3); // rows 12..15
}

template <int RID>
inline void decode_tile_avx2_t(const uint32_t* tw, uint32_t lmask, int8_t W[256]) {
    __m128i chunk[4][4];
    decode_cq_avx2<RID, 0>(tw, lmask, chunk[0]);
    decode_cq_avx2<RID, 1>(tw, lmask, chunk[1]);
    decode_cq_avx2<RID, 2>(tw, lmask, chunk[2]);
    decode_cq_avx2<RID, 3>(tw, lmask, chunk[3]);
    for (int g = 0; g < 4; ++g) {
        const __m128i a0 = chunk[0][g];
        const __m128i a1 = chunk[1][g];
        const __m128i a2 = chunk[2][g];
        const __m128i a3 = chunk[3][g];
        const __m128i t01l = _mm_unpacklo_epi32(a0, a1);
        const __m128i t01h = _mm_unpackhi_epi32(a0, a1);
        const __m128i t23l = _mm_unpacklo_epi32(a2, a3);
        const __m128i t23h = _mm_unpackhi_epi32(a2, a3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(W + (4 * g + 0) * 16), _mm_unpacklo_epi64(t01l, t23l));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(W + (4 * g + 1) * 16), _mm_unpackhi_epi64(t01l, t23l));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(W + (4 * g + 2) * 16), _mm_unpacklo_epi64(t01h, t23h));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(W + (4 * g + 3) * 16), _mm_unpackhi_epi64(t01h, t23h));
    }
}

inline int32_t hsum4_epi32(__m128i v) {
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

// ---------------------------------------------------------------------------
// AVX2 streaming GEMV worker: output tiles split across workers, each tile
// streams kt contiguously and holds 16-row accumulators per active slot.
// ---------------------------------------------------------------------------

template <int RID>
void gemv_tiles_avx2(const GemvKernelDesc& d, int rt_begin, int rt_end) {
    using RV = RateV<RID>;
    constexpr int NW = RV::NW;
    const uint32_t lmask = (1u << d.l_bits) - 1u;
    const int n_slots = d.n_slots;

    const int8_t* xp[MAX_SLOTS_BATCH];
    const float*  sp[MAX_SLOTS_BATCH];
    float*        op[MAX_SLOTS_BATCH];
    // Two accumulators per output row mirror the GPU decode GEMV's
    // lane_half split (columns 0..7 and 8..15), then add at the end.
    alignas(32) int32_t iacc0[MAX_SLOTS_BATCH][16];
    alignas(32) int32_t iacc1[MAX_SLOTS_BATCH][16];
    alignas(32) float   acc0[MAX_SLOTS_BATCH][16];
    alignas(32) float   acc1[MAX_SLOTS_BATCH][16];
    for (int si = 0; si < n_slots; ++si) {
        const int sid = d.slot_ids[si];
        xp[si] = d.x_i8 + static_cast<size_t>(sid) * d.x_stride_k;
        sp[si] = d.x_sc + static_cast<size_t>(sid) * d.x_sc_stride;
        op[si] = d.out + static_cast<size_t>(sid) * d.out_stride;
    }

    for (int rt = rt_begin; rt < rt_end; ++rt) {
        for (int si = 0; si < n_slots; ++si) {
            std::memset(iacc0[si], 0, sizeof(iacc0[si]));
            std::memset(iacc1[si], 0, sizeof(iacc1[si]));
            std::memset(acc0[si], 0, sizeof(acc0[si]));
            std::memset(acc1[si], 0, sizeof(acc1[si]));
        }
        const uint32_t* row_ptr = d.tiles + static_cast<size_t>(rt) * d.kt_count * NW;
        for (int kt = 0; kt < d.kt_count; ++kt) {
            uint32_t tw[NW + 1];
            for (int i = 0; i < NW; ++i) tw[i] = row_ptr[static_cast<size_t>(kt) * NW + i];
            tw[NW] = tw[0];
            alignas(16) int8_t W[256];
            decode_tile_avx2_t<RID>(tw, lmask, W);
            for (int si = 0; si < n_slots; ++si) {
                const __m256i xw = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp[si] + kt * 16)));
                for (int r = 0; r < 16; ++r) {
                    const __m256i wr = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(W + r * 16)));
                    const __m256i pr = _mm256_madd_epi16(wr, xw);
                    const __m128i lo = _mm256_castsi256_si128(pr);
                    const __m128i hi = _mm256_extracti128_si256(pr, 1);
                    iacc0[si][r] += hsum4_epi32(lo);
                    iacc1[si][r] += hsum4_epi32(hi);
                }
                if ((kt & 3) == 3) {
                    const float sc = sp[si][kt >> 2];
                    for (int r = 0; r < 16; ++r) {
                        acc0[si][r] = std::fmaf(static_cast<float>(iacc0[si][r]), sc, acc0[si][r]);
                        acc1[si][r] = std::fmaf(static_cast<float>(iacc1[si][r]), sc, acc1[si][r]);
                        iacc0[si][r] = 0;
                        iacc1[si][r] = 0;
                    }
                }
            }
        }
        for (int si = 0; si < n_slots; ++si) {
            float* dst = op[si] + rt * 16;
            for (int r = 0; r < 16; ++r) dst[r] = acc0[si][r] + acc1[si][r];
        }
    }
}

// ---------------------------------------------------------------------------
// Row preparation: quantize transformed float rows into int8 slots with
// wide high/low splitting (WIDE_LEVELS = 127*128, per-64 block scales).
// ---------------------------------------------------------------------------

struct RowPlan {
    int m = 0;
    int slot[CPTC_MAX_ROWS];  // first slot index per row (fixed 2*job layout: 2*job)
    uint8_t wide[CPTC_MAX_ROWS];
};

void prepare_rows(
    const float* tin, int m, int k,
    int first_job,
    int8_t* x_i8, float* x_sc,
    uint8_t* wide_out, bool allow_wide
) {
    const int nblk = k / 64;
    for (int r = 0; r < m; ++r) {
        const int job = first_job + r;
        const int slot0 = job * CPTC_SLOT_STRIDE;
        const float* v = tin + static_cast<size_t>(r) * k;
        float sc0[CPTC_HID_DIM / 64];
        float amax[CPTC_HID_DIM / 64];
        int zeros = 0;
        float row_absmax = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            float mx = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float a = std::fabs(v[b * 64 + i]);
                if (a > mx) mx = a;
            }
            amax[b] = mx;
            if (mx > row_absmax) row_absmax = mx;
            const float q = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
            sc0[b] = q;
            const float inv = 1.0f / q;
            for (int i = 0; i < 64; ++i) {
                int qi = rint_i32(v[b * 64 + i] * inv);
                qi = std::clamp(qi, -127, 127);
                if (qi == 0) ++zeros;
            }
        }
        const bool wide = allow_wide && row_absmax > 0.0f && (zeros * WIDE_ZERO_DIV > k);
        wide_out[job] = wide ? 1u : 0u;

        if (!wide) {
            int8_t* dst = x_i8 + static_cast<size_t>(slot0) * k;
            float* dst_sc = x_sc + static_cast<size_t>(slot0) * nblk;
            for (int b = 0; b < nblk; ++b) {
                const float q = sc0[b];
                const float inv = 1.0f / q;
                dst_sc[b] = q;
                for (int i = 0; i < 64; ++i) {
                    int qi = rint_i32(v[b * 64 + i] * inv);
                    qi = std::clamp(qi, -127, 127);
                    dst[b * 64 + i] = static_cast<int8_t>(qi);
                }
            }
        } else {
            int8_t* dst_hi = x_i8 + static_cast<size_t>(slot0) * k;
            int8_t* dst_lo = x_i8 + static_cast<size_t>(slot0 + 1) * k;
            float* sc_hi = x_sc + static_cast<size_t>(slot0) * nblk;
            float* sc_lo = x_sc + static_cast<size_t>(slot0 + 1) * nblk;
            for (int b = 0; b < nblk; ++b) {
                const float mx = amax[b];
                const float qw = (mx > 0.0f) ? (mx * (1.0f / static_cast<float>(WIDE_LEVELS))) : 1.0f;
                const float inv = 1.0f / qw;
                sc_hi[b] = qw * 128.0f;
                sc_lo[b] = qw;
                for (int i = 0; i < 64; ++i) {
                    int vi = rint_i32(v[b * 64 + i] * inv);
                    vi = std::clamp(vi, -WIDE_LEVELS, WIDE_LEVELS);
                    const int hi = (vi + 64) >> 7; // arithmetic shift (C++20)
                    const int lo = vi - (hi << 7);
                    dst_hi[b * 64 + i] = static_cast<int8_t>(hi);
                    dst_lo[b * 64 + i] = static_cast<int8_t>(lo);
                }
            }
        }
    }
}

// Fold high+low GEMV rows (wide tokens) into compact token rows.
void fold_rows(
    float* tout, const float* tin_slots, const RowPlan& p, int m, int n
) {
    for (int r = 0; r < m; ++r) {
        const float* a = tin_slots + static_cast<size_t>(p.slot[r]) * n;
        float* dst = tout + static_cast<size_t>(r) * n;
        if (p.wide[r]) {
            const float* b = a + n;
            for (int c = 0; c < n; ++c) dst[c] = a[c] + b[c];
        } else {
            std::memcpy(dst, a, static_cast<size_t>(n) * sizeof(float));
        }
    }
}

// ---------------------------------------------------------------------------
// Forward orchestration
// ---------------------------------------------------------------------------

struct Group {
    const CpuMoEExpert* ex = nullptr;
    int job_start = 0; // in grouped order
    int job_count = 0;
};

struct ForwardCtx {
    const CpuMoEJob* jobs = nullptr;
    const int32_t* order = nullptr; // grouped position -> original job index
    const std::vector<Group>* groups = nullptr;
    int n_jobs = 0;
    const uint16_t* lat_in = nullptr;
    int lat_stride = CPTC_LAT_DIM;
    // W1 input rows (2 slots per grouped job, fixed layout)
    int8_t* x_i8 = nullptr;
    float* x_sc = nullptr;
    uint8_t* x_wide = nullptr;
    // W1 output u (4096 per slot) / W2 input h (4096 per slot)
    float* u_slot = nullptr;
    int8_t* h_i8 = nullptr;
    float* h_sc = nullptr;
    uint8_t* h_wide = nullptr;
    // W2 output y2 slots (768 per slot)
    float* y2_slot = nullptr;
    float* y2_out = nullptr;
    const std::vector<int32_t>* w1_slot_ids = nullptr;
    const std::vector<int32_t>* w1_offsets = nullptr; // per group [n_groups+1]
    const std::vector<int32_t>* w2_slot_ids = nullptr;
    const std::vector<int32_t>* w2_offsets = nullptr;
    bool allow_wide = true;
};

inline void assign_range(int worker, int nworkers, int total, int& b, int& e) {
    b = static_cast<int>((static_cast<int64_t>(total) * worker) / nworkers);
    e = static_cast<int>((static_cast<int64_t>(total) * (worker + 1)) / nworkers);
}

void prep_x_worker(void* pctx, int worker, int nworkers) {
    auto& c = *static_cast<ForwardCtx*>(pctx);
    int b, e;
    assign_range(worker, nworkers, c.n_jobs, b, e);
    for (int gp = b; gp < e; ++gp) {
        const int oi = c.order[gp];
        const CpuMoEJob& j = c.jobs[oi];
        const CpuMoEExpert& ex = *j.expert;
        const uint16_t* xsrc = c.lat_in + static_cast<size_t>(j.tok_idx) * c.lat_stride;
        alignas(32) float tin[CPTC_LAT_DIM];
        for (int i = 0; i < CPTC_LAT_DIM; i += 128) {
            for (int k = 0; k < 128; ++k) {
                tin[i + k] = bf16_to_f32(xsrc[i + k]) * f16_to_f32(ex.su1[i + k]);
            }
            fwht128_scaled(tin + i);
        }
        prepare_rows(tin, 1, CPTC_LAT_DIM, gp, c.x_i8, c.x_sc, c.x_wide, c.allow_wide);
    }
}

void w1_epilogue_worker(void* pctx, int worker, int nworkers) {
    auto& c = *static_cast<ForwardCtx*>(pctx);
    int b, e;
    assign_range(worker, nworkers, c.n_jobs, b, e);
    alignas(32) float tile[CPTC_HID_DIM];
    for (int gp = b; gp < e; ++gp) {
        const int oi = c.order[gp];
        const CpuMoEJob& j = c.jobs[oi];
        const CpuMoEExpert& ex = *j.expert;
        const size_t s0 = static_cast<size_t>(gp * CPTC_SLOT_STRIDE);
        RowPlan plan;
        plan.m = 1;
        plan.slot[0] = 0;
        plan.wide[0] = c.x_wide[gp];
        fold_rows(tile, c.u_slot + s0 * CPTC_HID_DIM, plan, 1, CPTC_HID_DIM);
        for (int i = 0; i < CPTC_HID_DIM; ++i) tile[i] *= CPTC_G_SCALE_128;
        for (int ch = 0; ch < CPTC_HID_DIM / 128; ++ch) {
            float* c128 = tile + ch * 128;
            fwht128_scaled(c128);
            for (int k = 0; k < 128; ++k) {
                const int idx = ch * 128 + k;
                float v = c128[k] * f16_to_f32(ex.sv1[idx]);
                v = clamped_relu2_bf16(v);
                c128[k] = v * f16_to_f32(ex.su2[idx]);
            }
            fwht128_scaled(c128);
        }
        prepare_rows(tile, 1, CPTC_HID_DIM, gp, c.h_i8, c.h_sc, c.h_wide, c.allow_wide);
    }
}

void w2_epilogue_worker(void* pctx, int worker, int nworkers) {
    auto& c = *static_cast<ForwardCtx*>(pctx);
    int b, e;
    assign_range(worker, nworkers, c.n_jobs, b, e);
    alignas(32) float v[CPTC_LAT_DIM];
    for (int gp = b; gp < e; ++gp) {
        const int oi = c.order[gp];
        const CpuMoEJob& j = c.jobs[oi];
        const CpuMoEExpert& ex = *j.expert;
        const size_t s0 = static_cast<size_t>(gp * CPTC_SLOT_STRIDE);
        RowPlan plan;
        plan.m = 1;
        plan.slot[0] = 0;
        plan.wide[0] = c.h_wide[gp];
        fold_rows(v, c.y2_slot + s0 * CPTC_LAT_DIM, plan, 1, CPTC_LAT_DIM);
        for (int i = 0; i < CPTC_LAT_DIM; ++i) v[i] *= CPTC_G_SCALE_128;
        for (int ch = 0; ch < CPTC_LAT_DIM / 128; ++ch) {
            float* c128 = v + ch * 128;
            fwht128_scaled(c128);
            for (int k = 0; k < 128; ++k) {
                const int idx = ch * 128 + k;
                c128[k] *= f16_to_f32(ex.sv2[idx]);
            }
        }
        std::memcpy(c.y2_out + static_cast<size_t>(oi) * CPTC_LAT_DIM, v,
                    sizeof(float) * CPTC_LAT_DIM);
    }
}

struct GemvBatchWrap {
    const GemvKernelDesc* descs = nullptr;
    int n_descs = 0;
    bool use_avx512 = false;
};

void gemv_dispatch_worker(void* pctx, int worker, int nworkers) {
    auto* c = static_cast<GemvBatchWrap*>(pctx);
    if (c->use_avx512) {
        gemv_cptc16_avx512(c->descs, c->n_descs, worker, nworkers);
    } else {
        gemv_cptc16_avx2(c->descs, c->n_descs, worker, nworkers);
    }
}

} // namespace

// Public decode test helpers (declared in moe_cpu_kernels.hpp).
void decode_tile_scalar_cpu(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]) {
    decode_tile_scalar_raw(tw, nw, rid, l_bits, out);
}

bool decode_tile_avx2_cpu(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]) {
#if defined(__AVX2__) || defined(_MSC_VER)
    uint32_t pad[64];
    for (int i = 0; i < nw; ++i) pad[i] = tw[i];
    pad[nw] = pad[0];
    const uint32_t lmask = (1u << l_bits) - 1u;
    switch (rid) {
        case 0: decode_tile_avx2_t<0>(pad, lmask, out); return true;
        case 1: decode_tile_avx2_t<1>(pad, lmask, out); return true;
        case 2: decode_tile_avx2_t<2>(pad, lmask, out); return true;
        case 3: decode_tile_avx2_t<3>(pad, lmask, out); return true;
        case 4: decode_tile_avx2_t<4>(pad, lmask, out); return true;
        case 5: decode_tile_avx2_t<5>(pad, lmask, out); return true;
        case 6: decode_tile_avx2_t<6>(pad, lmask, out); return true;
        case 7: decode_tile_avx2_t<7>(pad, lmask, out); return true;
        case 8: decode_tile_avx2_t<8>(pad, lmask, out); return true;
        default: return false;
    }
#else
    (void)tw; (void)nw; (void)rid; (void)l_bits; (void)out;
    return false;
#endif
}

void gemv_cptc16_avx2(const GemvKernelDesc* descs, int n_descs, int worker, int nworkers) {
#if defined(__AVX2__) || defined(_MSC_VER)
    int64_t total = 0;
    for (int d = 0; d < n_descs; ++d) total += descs[d].rt_count;
    const int64_t b = (total * worker) / nworkers;
    const int64_t e = (total * (worker + 1)) / nworkers;
    int64_t base = 0;
    for (int di = 0; di < n_descs; ++di) {
        const GemvKernelDesc& d = descs[di];
        const int64_t lo = std::max(b, base);
        const int64_t hi = std::min(e, base + d.rt_count);
        if (lo < hi) {
            const int rb = static_cast<int>(lo - base);
            const int re = static_cast<int>(hi - base);
            switch (d.rid) {
                case 0: gemv_tiles_avx2<0>(d, rb, re); break;
                case 1: gemv_tiles_avx2<1>(d, rb, re); break;
                case 2: gemv_tiles_avx2<2>(d, rb, re); break;
                case 3: gemv_tiles_avx2<3>(d, rb, re); break;
                case 4: gemv_tiles_avx2<4>(d, rb, re); break;
                case 5: gemv_tiles_avx2<5>(d, rb, re); break;
                case 6: gemv_tiles_avx2<6>(d, rb, re); break;
                case 7: gemv_tiles_avx2<7>(d, rb, re); break;
                case 8: gemv_tiles_avx2<8>(d, rb, re); break;
                default: break;
            }
        }
        base += d.rt_count;
    }
#else
    (void)descs; (void)n_descs; (void)worker; (void)nworkers;
#endif
}

// CPUID-based AVX-512 VBMI+VNNI runtime check (kept in the default-arch TU so
// the detection code itself never requires AVX-512).
static bool detect_avx512_vbmi_vnni() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    int regs[4] = {};
#if defined(_MSC_VER)
    __cpuid(regs, 1);
#else
    __asm__ __volatile__("cpuid" : "=a"(regs[0]), "=b"(regs[1]), "=c"(regs[2]), "=d"(regs[3]) : "a"(1));
#endif
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
#if defined(_MSC_VER)
    const uint64_t xcr0 = _xgetbv(0);
#else
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    const uint64_t xcr0 = (static_cast<uint64_t>(edx) << 32) | eax;
#endif
    if ((xcr0 & 0xE6) != 0xE6) return false; // SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM
#if defined(_MSC_VER)
    __cpuidex(regs, 7, 0);
#else
    __asm__ __volatile__("cpuid" : "=a"(regs[0]), "=b"(regs[1]), "=c"(regs[2]), "=d"(regs[3]) : "a"(7), "c"(0));
#endif
    const bool avx512f  = (regs[1] & (1 << 16)) != 0;
    const bool avx512bw = (regs[1] & (1 << 30)) != 0;
    const bool avx512vl = (regs[1] & (1 << 31)) != 0;
    const bool vbmi     = (regs[2] & (1 << 1)) != 0;
    const bool vnni     = (regs[2] & (1 << 11)) != 0;
    return avx512f && avx512bw && avx512vl && vbmi && vnni;
#else
    return false;
#endif
}

static std::atomic<bool> g_use_avx512{ false };
static std::atomic<bool> g_wide{ true };
static std::atomic<bool> g_prof{ false };
static std::atomic<int>  g_threads{ 0 };
static std::atomic<uint64_t> g_count_jobs{ 0 };
static std::atomic<uint64_t> g_count_wide_x{ 0 };
static std::atomic<uint64_t> g_count_wide_h{ 0 };

static void init_avx512_flag() {
    static const bool once = [] {
        bool on = detect_avx512_vbmi_vnni() && avx512_compiled();
        if (const char* e = std::getenv("TREX_CPU_AVX512")) {
            if (e[0] == '0') on = false;
        }
        g_use_avx512.store(on, std::memory_order_relaxed);
        return true;
    }();
    (void)once;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void cpu_moe_set_threads(int n_threads) { g_threads.store(n_threads, std::memory_order_relaxed); }
int  cpu_moe_threads() { return g_threads.load(std::memory_order_relaxed); }
void cpu_moe_set_wide(bool enabled) { g_wide.store(enabled, std::memory_order_relaxed); }
bool cpu_moe_wide() { return g_wide.load(std::memory_order_relaxed); }
void cpu_moe_set_prof(bool enabled) { g_prof.store(enabled, std::memory_order_relaxed); }
void cpu_moe_get_counts(uint64_t& jobs, uint64_t& wide_x, uint64_t& wide_h) {
    jobs   = g_count_jobs.load(std::memory_order_relaxed);
    wide_x = g_count_wide_x.load(std::memory_order_relaxed);
    wide_h = g_count_wide_h.load(std::memory_order_relaxed);
}

bool cpu_moe_has_avx2() {
#if defined(__AVX2__) || defined(_MSC_VER)
    return true;
#else
    return false;
#endif
}

bool cpu_moe_has_avx512_vbmi() {
    init_avx512_flag();
    return g_use_avx512.load(std::memory_order_relaxed);
}

void cpu_moe_forward(
    const CpuMoEJob* jobs, int n_jobs,
    const uint16_t* lat_in_bf16, int lat_stride_bf16,
    float* y2_out,
    int n_threads
) {
    if (n_jobs <= 0) return;
    init_avx512_flag();
    const bool prof = g_prof.load(std::memory_order_relaxed);
    auto t_start = std::chrono::steady_clock::now();
    auto ms_now = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    int threads = n_threads;
    if (threads <= 0) threads = g_threads.load(std::memory_order_relaxed);
    if (threads <= 0) threads = pool_threads();
    if (threads < 1) threads = 1;

    // Group jobs by expert pointer (stable by pointer): contiguous slots per group.
    std::vector<int32_t> order(n_jobs);
    for (int i = 0; i < n_jobs; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return reinterpret_cast<uintptr_t>(jobs[a].expert) < reinterpret_cast<uintptr_t>(jobs[b].expert);
    });
    std::vector<Group> raw_groups;
    for (int g = 0; g < n_jobs; ++g) {
        const CpuMoEExpert* ex = jobs[order[g]].expert;
        if (raw_groups.empty() || raw_groups.back().ex != ex) {
            raw_groups.push_back(Group{ ex, g, 1 });
        } else {
            raw_groups.back().job_count++;
        }
    }
    // At most CPTC_MAX_ROWS jobs per GEMV batch group so active slots (<= 2 per
    // wide job) fit the 64-slot worker arrays (prefill can reuse one expert for
    // more tokens than a decode batch).
    std::vector<Group> groups;
    groups.reserve(raw_groups.size());
    for (const Group& gr : raw_groups) {
        for (int off = 0; off < gr.job_count; off += CPTC_MAX_ROWS) {
            const int cnt = std::min(CPTC_MAX_ROWS, gr.job_count - off);
            groups.push_back(Group{ gr.ex, gr.job_start + off, cnt });
        }
    }
    const int n_groups = static_cast<int>(groups.size());
    const int slots_total = n_jobs * CPTC_SLOT_STRIDE;

    // Workspace (persists across calls to avoid per-token allocation).
    static std::mutex ws_mutex;
    static std::vector<int8_t> x_i8, h_i8;
    static std::vector<float> x_sc, h_sc, u_slot, y2_slot;
    static std::vector<uint8_t> x_wide, h_wide;
    static std::vector<int32_t> w1_slot_ids, w2_slot_ids, w1_offsets, w2_offsets;
    std::lock_guard<std::mutex> wsl(ws_mutex);

    x_i8.resize(static_cast<size_t>(slots_total) * CPTC_LAT_DIM);
    x_sc.resize(static_cast<size_t>(slots_total) * (CPTC_LAT_DIM / 64));
    u_slot.resize(static_cast<size_t>(slots_total) * CPTC_HID_DIM);
    h_i8.resize(static_cast<size_t>(slots_total) * CPTC_HID_DIM);
    h_sc.resize(static_cast<size_t>(slots_total) * (CPTC_HID_DIM / 64));
    y2_slot.resize(static_cast<size_t>(slots_total) * CPTC_LAT_DIM);
    x_wide.assign(n_jobs, 0);
    h_wide.assign(n_jobs, 0);

    ForwardCtx c;
    c.jobs = jobs;
    c.order = order.data();
    c.groups = &groups;
    c.n_jobs = n_jobs;
    c.lat_in = lat_in_bf16;
    c.lat_stride = lat_stride_bf16 > 0 ? lat_stride_bf16 : CPTC_LAT_DIM;
    c.x_i8 = x_i8.data();
    c.x_sc = x_sc.data();
    c.x_wide = x_wide.data();
    c.u_slot = u_slot.data();
    c.h_i8 = h_i8.data();
    c.h_sc = h_sc.data();
    c.h_wide = h_wide.data();
    c.y2_slot = y2_slot.data();
    c.y2_out = y2_out;
    c.allow_wide = g_wide.load(std::memory_order_relaxed);

    // Phase 1: x transform (su1 + H128) + wide int8 quantize.
    g_count_jobs.fetch_add(static_cast<uint64_t>(n_jobs), std::memory_order_relaxed);
    pool_run(prep_x_worker, &c, std::min(threads, n_jobs));
    if (c.allow_wide) {
        uint64_t nwx = 0;
        for (int i = 0; i < n_jobs; ++i) nwx += x_wide[i] ? 1u : 0u;
        g_count_wide_x.fetch_add(nwx, std::memory_order_relaxed);
    }
    if (prof) std::fprintf(stderr, "[cpu_moe] prep %d jobs: %.2f ms\n", n_jobs, ms_now());

    // Phase 2: W1 GEMV (K-major streaming, slots = active hi/lo rows per group).
    w1_slot_ids.clear();
    w1_offsets.assign(n_groups + 1, 0);
    for (int g = 0; g < n_groups; ++g) {
        const Group& gr = groups[g];
        w1_offsets[g] = static_cast<int32_t>(w1_slot_ids.size());
        for (int j = 0; j < gr.job_count; ++j) {
            const int gp = gr.job_start + j;
            w1_slot_ids.push_back(gp * CPTC_SLOT_STRIDE);
            if (x_wide[gp]) w1_slot_ids.push_back(gp * CPTC_SLOT_STRIDE + 1);
        }
    }
    w1_offsets[n_groups] = static_cast<int32_t>(w1_slot_ids.size());
    std::vector<GemvKernelDesc> descs;
    descs.reserve(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        const Group& gr = groups[g];
        GemvKernelDesc d;
        d.tiles = static_cast<const uint32_t*>(gr.ex->w1_tiles);
        d.rt_count = CPTC_HID_DIM / 16; // 256
        d.kt_count = CPTC_LAT_DIM / 16; // 48
        d.rid = gr.ex->w1_rid;
        d.l_bits = gr.ex->w1_lbits;
        d.nw = 2 * (cptc::KTAB[d.rid][0] + cptc::KTAB[d.rid][1] + cptc::KTAB[d.rid][2] + cptc::KTAB[d.rid][3]);
        d.x_i8 = x_i8.data();
        d.x_stride_k = CPTC_LAT_DIM;
        d.x_sc = x_sc.data();
        d.x_sc_stride = CPTC_LAT_DIM / 64;
        d.slot_ids = w1_slot_ids.data() + w1_offsets[g];
        d.n_slots = w1_offsets[g + 1] - w1_offsets[g];
        d.out = u_slot.data();
        d.out_stride = CPTC_HID_DIM;
        descs.push_back(d);
    }
    {
        GemvBatchWrap bw{ descs.data(), static_cast<int>(descs.size()),
                          g_use_avx512.load(std::memory_order_relaxed) };
        pool_run(gemv_dispatch_worker, &bw, threads);
    }
    if (prof) std::fprintf(stderr, "[cpu_moe] w1 gemv: %.2f ms\n", ms_now());

    // Phase 3: fold wide rows, W1 epilogue (H128/relu2/su2/H128) + quantize h.
    pool_run(w1_epilogue_worker, &c, std::min(threads, n_jobs));
    if (c.allow_wide) {
        uint64_t nwh = 0;
        for (int i = 0; i < n_jobs; ++i) nwh += h_wide[i] ? 1u : 0u;
        g_count_wide_h.fetch_add(nwh, std::memory_order_relaxed);
    }
    if (prof) std::fprintf(stderr, "[cpu_moe] w1 epi: %.2f ms\n", ms_now());

    // Phase 4: W2 GEMV.
    w2_slot_ids.clear();
    w2_offsets.assign(n_groups + 1, 0);
    for (int g = 0; g < n_groups; ++g) {
        const Group& gr = groups[g];
        w2_offsets[g] = static_cast<int32_t>(w2_slot_ids.size());
        for (int j = 0; j < gr.job_count; ++j) {
            const int gp = gr.job_start + j;
            w2_slot_ids.push_back(gp * CPTC_SLOT_STRIDE);
            if (h_wide[gp]) w2_slot_ids.push_back(gp * CPTC_SLOT_STRIDE + 1);
        }
    }
    w2_offsets[n_groups] = static_cast<int32_t>(w2_slot_ids.size());
    descs.clear();
    for (int g = 0; g < n_groups; ++g) {
        const Group& gr = groups[g];
        GemvKernelDesc d;
        d.tiles = static_cast<const uint32_t*>(gr.ex->w2_tiles);
        d.rt_count = CPTC_LAT_DIM / 16; // 48
        d.kt_count = CPTC_HID_DIM / 16; // 256
        d.rid = gr.ex->w2_rid;
        d.l_bits = gr.ex->w2_lbits;
        d.nw = 2 * (cptc::KTAB[d.rid][0] + cptc::KTAB[d.rid][1] + cptc::KTAB[d.rid][2] + cptc::KTAB[d.rid][3]);
        d.x_i8 = h_i8.data();
        d.x_stride_k = CPTC_HID_DIM;
        d.x_sc = h_sc.data();
        d.x_sc_stride = CPTC_HID_DIM / 64;
        d.slot_ids = w2_slot_ids.data() + w2_offsets[g];
        d.n_slots = w2_offsets[g + 1] - w2_offsets[g];
        d.out = y2_slot.data();
        d.out_stride = CPTC_LAT_DIM;
        descs.push_back(d);
    }
    {
        GemvBatchWrap bw{ descs.data(), static_cast<int>(descs.size()),
                          g_use_avx512.load(std::memory_order_relaxed) };
        pool_run(gemv_dispatch_worker, &bw, threads);
    }
    if (prof) std::fprintf(stderr, "[cpu_moe] w2 gemv: %.2f ms\n", ms_now());

    // Phase 5: fold + W2 epilogue (H128 * sv2) -> y2_out[original job].
    pool_run(w2_epilogue_worker, &c, std::min(threads, n_jobs));
    if (prof) std::fprintf(stderr, "[cpu_moe] w2 epi: %.2f ms (total %.2f)\n", ms_now(), ms_now());
}

} // namespace cpu
} // namespace trex
