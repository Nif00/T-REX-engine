// AVX-512 VBMI/VNNI CPTC16 CPU GEMV (compiled as one /arch:AVX512 TU; runtime
// CPUID gates entry). Decode uses 2x vpermb + masked blend over the full 128-entry
// T128 table (split in two 64-byte halves) and feeds vpdpbusd on 64 weights at once
// (signed weights biased by +128, then corrected by 128*sum(x)).

#include "cpu/moe_cpu_kernels.hpp"
#include "kernels/codebook.cuh"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace trex {
namespace cpu {
namespace {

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
    static constexpr int B4 = RateT<RID>::K0 + RateT<RID>::K1 + RateT<RID>::K2 + RateT<RID>::K3;
    static constexpr int NW = 2 * B4;
};

template <int K>
inline __m512i hash16_avx512(__m512i s) {
    const __m512i mult = _mm512_set1_epi32(0x9E3779B1u);
    const __m512i h = _mm512_mullo_epi32(_mm512_srli_epi32(s, K), mult);
    const __m512i sh = _mm512_slli_epi32(s, 7 - K);
    return _mm512_and_si512(_mm512_xor_si512(sh, _mm512_srli_epi32(h, 25)),
                            _mm512_set1_epi32(127));
}

// 128-entry T128 lookup: two 64-byte vpermb tables + blend on index bit 6.
inline __m128i lut128_vpermb(__m128i idx) {
    const __m512i t0 = _mm512_loadu_si512(reinterpret_cast<const void*>(cptc::T128_I8));
    const __m512i t1 = _mm512_loadu_si512(reinterpret_cast<const void*>(cptc::T128_I8 + 64));
    const __m512i idx512 = _mm512_inserti32x4(_mm512_setzero_si512(), idx, 0);
    const __m512i p0 = _mm512_permutexvar_epi8(idx512, t0);
    const __m512i p1 = _mm512_permutexvar_epi8(idx512, t1);
    const __mmask64 km = _mm512_test_epi8_mask(idx512, _mm512_set1_epi8(0x40));
    const __m512i r = _mm512_mask_blend_epi8(km, p0, p1);
    return _mm512_castsi512_si128(r);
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
inline __m512i decode_cq_avx512(const uint32_t* tw, uint32_t lmask) {
    using R = RateT<RID>;
    alignas(64) uint32_t f[4][16];
    extract_quads16<RID, CQ>(tw, lmask, f);
    auto dec_field = [&](int p, auto kconst) -> __m128i {
        constexpr int K = decltype(kconst)::value;
        (void)kconst;
        const __m512i s = _mm512_load_si512(reinterpret_cast<const void*>(&f[p][0]));
        const __m512i idx = hash16_avx512<K>(s);
        const __m128i ib = _mm512_cvtepi32_epi8(idx);
        return lut128_vpermb(ib);
    };
    const __m128i c0 = dec_field(0, std::integral_constant<int, R::K0>{});
    const __m128i c1 = dec_field(1, std::integral_constant<int, R::K1>{});
    const __m128i c2 = dec_field(2, std::integral_constant<int, R::K2>{});
    const __m128i c3 = dec_field(3, std::integral_constant<int, R::K3>{});
    const __m128i t0 = _mm_unpacklo_epi8(c0, c1);
    const __m128i t1 = _mm_unpacklo_epi8(c2, c3);
    const __m128i t2 = _mm_unpackhi_epi8(c0, c1);
    const __m128i t3 = _mm_unpackhi_epi8(c2, c3);
    const __m128i r0 = _mm_unpacklo_epi16(t0, t1); // rows 0..3
    const __m128i r1 = _mm_unpackhi_epi16(t0, t1); // rows 4..7
    const __m128i r2 = _mm_unpacklo_epi16(t2, t3); // rows 8..11
    const __m128i r3 = _mm_unpackhi_epi16(t2, t3); // rows 12..15
    __m512i w = _mm512_castsi128_si512(r0);
    w = _mm512_inserti32x4(w, r1, 1);
    w = _mm512_inserti32x4(w, r2, 2);
    w = _mm512_inserti32x4(w, r3, 3);
    return w;
}

template <int RID>
inline void decode_tile_avx512_t(const uint32_t* tw, uint32_t lmask, int8_t W[256]) {
    alignas(64) int8_t tmp[4][64];
    _mm512_store_si512(reinterpret_cast<void*>(tmp[0]), decode_cq_avx512<RID, 0>(tw, lmask));
    _mm512_store_si512(reinterpret_cast<void*>(tmp[1]), decode_cq_avx512<RID, 1>(tw, lmask));
    _mm512_store_si512(reinterpret_cast<void*>(tmp[2]), decode_cq_avx512<RID, 2>(tw, lmask));
    _mm512_store_si512(reinterpret_cast<void*>(tmp[3]), decode_cq_avx512<RID, 3>(tw, lmask));
    for (int cq = 0; cq < 4; ++cq) {
        for (int r = 0; r < 16; ++r) {
            std::memcpy(W + r * 16 + cq * 4, tmp[cq] + r * 4, 4);
        }
    }
}

template <int RID>
void gemv_tiles_avx512(const GemvKernelDesc& d, int rt_begin, int rt_end) {
    constexpr int NW = RateV<RID>::NW;
    const uint32_t lmask = (1u << d.l_bits) - 1u;
    const int n_slots = d.n_slots;
    if (n_slots > 64) return;

    const int8_t* xp[64];
    const float* sp[64];
    float* op[64];
    alignas(64) __m512i iacc0_vec[64];
    alignas(64) __m512i iacc1_vec[64];
    alignas(64) __m512 acc0_vec[64];
    alignas(64) __m512 acc1_vec[64];
    for (int si = 0; si < n_slots; ++si) {
        const int sid = d.slot_ids[si];
        xp[si] = d.x_i8 + static_cast<size_t>(sid) * d.x_stride_k;
        sp[si] = d.x_sc + static_cast<size_t>(sid) * d.x_sc_stride;
        op[si] = d.out + static_cast<size_t>(sid) * d.out_stride;
    }

    const __m512i bias = _mm512_set1_epi8(static_cast<char>(0x80));
    for (int rt = rt_begin; rt < rt_end; ++rt) {
        for (int si = 0; si < n_slots; ++si) {
            iacc0_vec[si] = _mm512_setzero_si512();
            iacc1_vec[si] = _mm512_setzero_si512();
            acc0_vec[si] = _mm512_setzero_ps();
            acc1_vec[si] = _mm512_setzero_ps();
        }
        const uint32_t* row_ptr = d.tiles + static_cast<size_t>(rt) * d.kt_count * NW;
        for (int kt = 0; kt < d.kt_count; ++kt) {
            uint32_t tw[NW + 1];
            for (int i = 0; i < NW; ++i) tw[i] = row_ptr[static_cast<size_t>(kt) * NW + i];
            tw[NW] = tw[0];
            const __m512i w0 = decode_cq_avx512<RID, 0>(tw, lmask);
            const __m512i w1 = decode_cq_avx512<RID, 1>(tw, lmask);
            const __m512i w2 = decode_cq_avx512<RID, 2>(tw, lmask);
            const __m512i w3 = decode_cq_avx512<RID, 3>(tw, lmask);
            const __m512i wu0 = _mm512_xor_si512(w0, bias);
            const __m512i wu1 = _mm512_xor_si512(w1, bias);
            const __m512i wu2 = _mm512_xor_si512(w2, bias);
            const __m512i wu3 = _mm512_xor_si512(w3, bias);
            for (int si = 0; si < n_slots; ++si) {
                const int8_t* xptr = xp[si] + kt * 16;
                int32_t xq[4];
                std::memcpy(xq, xptr, 16);
                int sum0 = 0, sum1 = 0;
                for (int c = 0; c < 8; ++c) sum0 += xptr[c];
                for (int c = 8; c < 16; ++c) sum1 += xptr[c];
                __m512i iv0 = _mm512_setzero_si512();
                iv0 = _mm512_dpbusd_epi32(iv0, wu0, _mm512_broadcast_i32x4(_mm_cvtsi32_si128(xq[0])));
                iv0 = _mm512_dpbusd_epi32(iv0, wu1, _mm512_broadcast_i32x4(_mm_cvtsi32_si128(xq[1])));
                iv0 = _mm512_sub_epi32(iv0, _mm512_set1_epi32(128 * sum0));
                __m512i iv1 = _mm512_setzero_si512();
                iv1 = _mm512_dpbusd_epi32(iv1, wu2, _mm512_broadcast_i32x4(_mm_cvtsi32_si128(xq[2])));
                iv1 = _mm512_dpbusd_epi32(iv1, wu3, _mm512_broadcast_i32x4(_mm_cvtsi32_si128(xq[3])));
                iv1 = _mm512_sub_epi32(iv1, _mm512_set1_epi32(128 * sum1));
                iacc0_vec[si] = _mm512_add_epi32(iacc0_vec[si], iv0);
                iacc1_vec[si] = _mm512_add_epi32(iacc1_vec[si], iv1);
                if ((kt & 3) == 3) {
                    const __m512 sc = _mm512_set1_ps(sp[si][kt >> 2]);
                    acc0_vec[si] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc0_vec[si]), sc, acc0_vec[si]);
                    acc1_vec[si] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc1_vec[si]), sc, acc1_vec[si]);
                    iacc0_vec[si] = _mm512_setzero_si512();
                    iacc1_vec[si] = _mm512_setzero_si512();
                }
            }
        }
        for (int si = 0; si < n_slots; ++si) {
            _mm512_storeu_ps(op[si] + rt * 16, _mm512_add_ps(acc0_vec[si], acc1_vec[si]));
        }
    }
}

} // namespace

bool decode_tile_avx512_cpu(const uint32_t* tw, int nw, int rid, int l_bits, int8_t out[256]) {
    uint32_t pad[64];
    if (nw < 1 || nw > 63) return false;
    for (int i = 0; i < nw; ++i) pad[i] = tw[i];
    pad[nw] = pad[0];
    const uint32_t lmask = (1u << l_bits) - 1u;
    switch (rid) {
        case 0: decode_tile_avx512_t<0>(pad, lmask, out); return true;
        case 1: decode_tile_avx512_t<1>(pad, lmask, out); return true;
        case 2: decode_tile_avx512_t<2>(pad, lmask, out); return true;
        case 3: decode_tile_avx512_t<3>(pad, lmask, out); return true;
        case 4: decode_tile_avx512_t<4>(pad, lmask, out); return true;
        case 5: decode_tile_avx512_t<5>(pad, lmask, out); return true;
        case 6: decode_tile_avx512_t<6>(pad, lmask, out); return true;
        case 7: decode_tile_avx512_t<7>(pad, lmask, out); return true;
        case 8: decode_tile_avx512_t<8>(pad, lmask, out); return true;
        default: return false;
    }
}

void gemv_cptc16_avx512(const GemvKernelDesc* descs, int n_descs, int worker, int nworkers) {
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
                case 0: gemv_tiles_avx512<0>(d, rb, re); break;
                case 1: gemv_tiles_avx512<1>(d, rb, re); break;
                case 2: gemv_tiles_avx512<2>(d, rb, re); break;
                case 3: gemv_tiles_avx512<3>(d, rb, re); break;
                case 4: gemv_tiles_avx512<4>(d, rb, re); break;
                case 5: gemv_tiles_avx512<5>(d, rb, re); break;
                case 6: gemv_tiles_avx512<6>(d, rb, re); break;
                case 7: gemv_tiles_avx512<7>(d, rb, re); break;
                case 8: gemv_tiles_avx512<8>(d, rb, re); break;
                default: break;
            }
        }
        base += d.rt_count;
    }
}

} // namespace cpu
} // namespace trex
