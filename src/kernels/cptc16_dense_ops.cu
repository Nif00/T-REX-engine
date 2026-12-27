// cptc16_dense_ops.cu - High-rate CPTC16 (RID 9..13, 4.0-6.0 bpw, L=12)
// dense non-expert GEMV (decode T=1) and mma.m16n8k32.s8 Tensor Core GEMM (prefill T>=2).
//
// Optimized for sm_80..sm_120:
//   - cp.async16 (16B) vectorized tile loads for NW in {32, 36, 40, 48}, cp.async8 for NW=34
//   - 3-stage cp.async ring in decode GEMV (hides GDDR6 latency across 16-col tiles)
//   - Fused in-CTA SMEM prep_x (H128 + per-64 INT8 quant) eliminates ~270 launches/tok
//   - Fused multi4 (GDP wq/wk/wv/wo_gate -> 144 blocks) and multi3 (DSA q/k/v -> 36 blocks)
//     saturating all SMs on 38-SM RTX 3060 Ti and cutting launch overhead by another 112/tok
//   - NTOK=64 (NTILES=8) mma.m16n8k32.s8 prefill GEMM (halves prefill weight reads vs NTOK=32)

#include "kernels/ncq_ops.cuh"
#include "kernels/codebook.cuh"
#include "kernels/ptx.cuh"
#include "kernels/hadamard.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <math.h>
#include <stdint.h>

namespace trex {
namespace {

static constexpr float DENSE_G_SCALE_128 = 0.02094541313872015f;
static constexpr float DENSE_INV_SQRT128 = 0.08838834764831845f;
static constexpr int   DENSE_TILE_CHUNK  = 64;
static constexpr int   DENSE_GEMV_STAGES = 3;
static constexpr int   DENSE_PRECISE_CHUNK = CPTC16_PRECISE_CHUNK;

__device__ __constant__ int8_t c_DENSE_T128[128] = {
    -127, -108,  -99,  -92,  -86,  -82,  -78,  -75,  -72,  -69,  -66,  -64,  -62,  -60,  -58,  -56,
     -54,  -52,  -51,  -49,  -47,  -46,  -44,  -43,  -42,  -40,  -39,  -38,  -36,  -35,  -34,  -33,
     -32,  -30,  -29,  -28,  -27,  -26,  -25,  -24,  -23,  -22,  -21,  -20,  -19,  -18,  -17,  -16,
     -15,  -14,  -13,  -12,  -11,  -10,   -9,   -8,   -7,   -6,   -5,   -4,   -3,   -2,   -1,    0,
       0,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,   15,
      16,   17,   18,   19,   20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,   32,
      33,   34,   35,   36,   38,   39,   40,   42,   43,   44,   46,   47,   49,   51,   52,   54,
      56,   58,   60,   62,   64,   66,   69,   72,   75,   78,   82,   86,   92,   99,  108,  127
};

template <int RID> struct DenseRate;
template <> struct DenseRate<9>  { static constexpr int K0=4, K1=4, K2=4, K3=4, B4=16, NW=32; };
template <> struct DenseRate<10> { static constexpr int K0=5, K1=4, K2=4, K3=4, B4=17, NW=34; };
template <> struct DenseRate<11> { static constexpr int K0=5, K1=4, K2=5, K3=4, B4=18, NW=36; };
template <> struct DenseRate<12> { static constexpr int K0=5, K1=5, K2=5, K3=5, B4=20, NW=40; };
template <> struct DenseRate<13> { static constexpr int K0=6, K1=6, K2=6, K3=6, B4=24, NW=48; };

__device__ __forceinline__ float dense_relu2_bf16(float x, float clamp_scale) {
    __nv_bfloat16 xb = __float2bfloat16_rn(x);
    float xf = __bfloat162float(xb);
    if (xf <= 0.0f) return 0.0f;
    float c = __bfloat162float(__float2bfloat16_rn(clamp_scale * tanhf(xf / clamp_scale)));
    return c * c;
}

__device__ __forceinline__ void dense_quant64_i8(
    float v0, float v1, int lane, int base64, int8_t* out_i8, float* out_sc
) {
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    out_i8[base64 + lane]      = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
    out_i8[base64 + lane + 32] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
    if (lane == 0) out_sc[base64 >> 6] = sc;
}

template <int K0, int K1, int K2, int K3, int NW>
__device__ __forceinline__ int32_t dense_decode_quad_l12(
    const uint32_t* __restrict__ st, int bp, const uint32_t (*__restrict__ s_lut)[128]
) {
    const int wi = bp >> 5;
    const int bo = bp & 31;
    const uint32_t w0 = st[wi];
    const uint32_t w1 = st[(wi + 1 == NW) ? 0 : (wi + 1)];
    const uint32_t win = __funnelshift_r(w0, w1, bo);
    constexpr uint32_t LMASK = 0xFFFu;
    const uint32_t s3 =  win                    & LMASK;
    const uint32_t s2 = (win >>  K3)            & LMASK;
    const uint32_t s1 = (win >> (K3 + K2))      & LMASK;
    const uint32_t s0 = (win >> (K3 + K2 + K1)) & LMASK;
    return (int32_t)(
        s_lut[0][cptc::xor128(s0, K0)] |
        s_lut[1][cptc::xor128(s1, K1)] |
        s_lut[2][cptc::xor128(s2, K2)] |
        s_lut[3][cptc::xor128(s3, K3)]
    );
}

template <int NW>
__device__ __forceinline__ void dense_cp_async_words(uint32_t* dst, const uint32_t* src, int lane) {
    if constexpr ((NW & 3) == 0) {
        constexpr int N4 = NW >> 2;
        if (lane < N4) ptx::cp_async16(dst + lane * 4, src + lane * 4);
    } else if constexpr ((NW & 1) == 0) {
        constexpr int N2 = NW >> 1;
        if (lane < N2) ptx::cp_async8(dst + lane * 2, src + lane * 2);
    } else {
        #pragma unroll
        for (int i = lane; i < NW; i += 32) ptx::cp_async4(dst + i, src + i);
    }
}

template <int NW, int STAGES>
__device__ __forceinline__ void dense_issue_tile(
    uint32_t (*ring)[8][NW], int slot, int warp, int lane,
    const uint32_t* row_ptr, int kt, int n_kt
) {
    if (kt < n_kt) {
        dense_cp_async_words<NW>(ring[slot][warp], row_ptr + (size_t)kt * NW, lane);
    }
}

template <int NW>
__device__ __forceinline__ void dense_issue_pair(
    uint32_t (*ring)[8][2][NW], int slot, int warp, int lane,
    const uint32_t* row_ptr, int pair_idx, int n_pairs
) {
    if (pair_idx < n_pairs) {
        const uint32_t* s0 = row_ptr + (size_t)(pair_idx * 2) * NW;
        dense_cp_async_words<NW>(ring[slot][warp][0], s0, lane);
        dense_cp_async_words<NW>(ring[slot][warp][1], s0 + NW, lane);
    }
}

// Inline helper: compute H128(x * su) -> per-64 INT8 inside dynamic SMEM
__device__ __forceinline__ void dense_prep_x_smem(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ su,
    int8_t* s_xi8, float* s_xsc, int cols, int warp, int lane
) {
    const int n_grp = cols >> 7;
    for (int grp = warp; grp < n_grp; grp += 8) {
        const int base = grp * 128;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + lane + k * 32;
            v[k] = __bfloat162float(x[idx]) * __half2float(su[idx]);
        }
        had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
        dense_quant64_i8(v[0], v[1], lane, base,      s_xi8, s_xsc);
        dense_quant64_i8(v[2], v[3], lane, base + 64, s_xi8, s_xsc);
    }
}

// Separate prep_x kernel (used for prefill GEMM and huge output.weight [262144, 3072])
__global__ void __launch_bounds__(256) cptc16_dense_prep_x_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ su,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc,
    int cols
) {
    const int t = blockIdx.x;
    const int grp = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int n_grp = cols >> 7;
    if (grp >= n_grp) return;
    const int lane = threadIdx.x & 31;
    const int base = grp * 128;
    const __nv_bfloat16* xt = x + (size_t)t * cols;
    int8_t* oi = x_i8 + (size_t)t * cols;
    float*  os = x_sc + (size_t)t * (cols >> 6);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = base + lane + k * 32;
        v[k] = __bfloat162float(xt[idx]) * __half2float(su[idx]);
    }
    had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
    dense_quant64_i8(v[0], v[1], lane, base,      oi, os);
    dense_quant64_i8(v[2], v[3], lane, base + 64, oi, os);
}

// Two-level version of the prep above: x_i8[0] is the usual rounding, x_i8[1] rounds what that
// one lost. Running the GEMM on both and adding the outputs keeps activations to about 15 bits.
__global__ void __launch_bounds__(256) cptc16_dense_prep_x2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ su,
    int8_t* __restrict__ x_i8, float* __restrict__ x_sc,    // first level
    int8_t* __restrict__ r_i8, float* __restrict__ r_sc,    // second level
    int cols
) {
    const int t = blockIdx.x;
    const int grp = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int n_grp = cols >> 7;
    if (grp >= n_grp) return;
    const int lane = threadIdx.x & 31;
    const int base = grp * 128;
    const __nv_bfloat16* xt = x + (size_t)t * cols;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = base + lane + k * 32;
        v[k] = __bfloat162float(xt[idx]) * __half2float(su[idx]);
    }
    had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base64 = base + half * 64;
        const float v0 = v[half * 2], v1 = v[half * 2 + 1];
        float mx = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v0 / sc)));
        const int q1 = max(-127, min(127, __float2int_rn(v1 / sc)));
        x_i8[(size_t)t * cols + base64 + lane]      = (int8_t)q0;
        x_i8[(size_t)t * cols + base64 + lane + 32] = (int8_t)q1;
        if (lane == 0) x_sc[(size_t)t * (cols >> 6) + (base64 >> 6)] = sc;
        dense_quant64_i8(v0 - q0 * sc, v1 - q1 * sc, lane, base64,
                         r_i8 + (size_t)t * cols, r_sc + (size_t)t * (cols >> 6));
    }
}

__global__ void cptc16_dense_sum_kernel(
    const float* __restrict__ a, const float* __restrict__ b, __nv_bfloat16* __restrict__ y, size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(a[i] + b[i]);
}

// Core 3-stage cp.async16 GEMV body for one 128-row output block.
template <typename OutT, bool RELU2, bool ADD_ADDEND, int RID>
__device__ __forceinline__ void dense_gemv_block_body(
    const Cptc16Weight& w, int blk_row128,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    OutT* __restrict__ y, const __nv_bfloat16* __restrict__ addend, float clamp_scale,
    const uint32_t (*s_lut)[128], uint32_t (*s_tile)[8][DenseRate<RID>::NW], float* s_y,
    int warp, int lane
) {
    using R = DenseRate<RID>;
    const int rt = blk_row128 * 8 + warp;
    const int n_kt = w.cols >> 4;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int bp0 = (63 - q0) * R::B4;
    const int bp1 = bp0 - R::B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(w.tiles) + (size_t)rt * n_kt * R::NW;
    const int32_t* xi = reinterpret_cast<const int32_t*>(x_i8);

    #pragma unroll
    for (int s = 0; s < DENSE_GEMV_STAGES - 1; ++s) {
        dense_issue_tile<R::NW, DENSE_GEMV_STAGES>(s_tile, s, warp, lane, row_ptr, s, n_kt);
        ptx::cp_async_commit();
    }

    float acc = 0.0f;
    int32_t iacc = 0;
    for (int kt = 0; kt < n_kt; ++kt) {
        ptx::cp_async_wait<DENSE_GEMV_STAGES - 2>();
        __syncwarp();
        const int np = kt + DENSE_GEMV_STAGES - 1;
        dense_issue_tile<R::NW, DENSE_GEMV_STAGES>(s_tile, np % DENSE_GEMV_STAGES, warp, lane, row_ptr, np, n_kt);
        ptx::cp_async_commit();

        const uint32_t* st = s_tile[kt % DENSE_GEMV_STAGES][warp];
        int32_t wp0 = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(st, bp0, s_lut);
        int32_t wp1 = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(st, bp1, s_lut);
        const int xbase = kt * 4 + lane_half * 2;
        iacc = __dp4a(wp0, xi[xbase + 0], iacc);
        iacc = __dp4a(wp1, xi[xbase + 1], iacc);
        if ((kt & 3) == 3) {
            acc = fmaf((float)iacc, x_sc[kt >> 2], acc);
            iacc = 0;
        }
    }
    ptx::cp_async_wait_all();

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane_half == 0) s_y[warp * 16 + lane_row] = acc * DENSE_G_SCALE_128;
    __syncthreads();

    if (warp == 0) {
        const int row_base = blk_row128 * 128;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[lane + k * 32];
        had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r = row_base + lane + k * 32;
            float val = v[k] * __half2float(w.sv[r]);
            if constexpr (sizeof(OutT) == 2) {
                if constexpr (RELU2) {
                    val = dense_relu2_bf16(val, clamp_scale);
                    y[r] = __float2bfloat16_rn(val);
                } else if constexpr (ADD_ADDEND) {
                    float b = __bfloat162float(__float2bfloat16_rn(val));
                    y[r] = __float2bfloat16_rn(b + __bfloat162float(addend[r]));
                } else {
                    y[r] = __float2bfloat16_rn(val);
                }
            } else {
                y[r] = val;
            }
        }
    }
}

// Decode GEMV with pre-prepared global x_i8/x_sc (used for huge output.weight [262144, 3072])
template <typename OutT, bool RELU2, bool ADD_ADDEND, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemv_ext_kernel(
    Cptc16Weight w, const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    OutT* __restrict__ y, const __nv_bfloat16* __restrict__ addend, float clamp_scale
) {
    using R = DenseRate<RID>;
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[DENSE_GEMV_STAGES][8][R::NW];
    __shared__ float s_y[128];
    const int tid = threadIdx.x;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    __syncthreads();
    dense_gemv_block_body<OutT, RELU2, ADD_ADDEND, RID>(
        w, blockIdx.x, x_i8, x_sc, y, addend, clamp_scale,
        s_lut, s_tile, s_y, tid >> 5, tid & 31);
}

// Decode GEMV with FUSED in-CTA SMEM prep_x (1 kernel launch per matrix, ZERO global x_i8!)
template <typename OutT, bool RELU2, bool ADD_ADDEND, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemv_fused_kernel(
    Cptc16Weight w, const __nv_bfloat16* __restrict__ x,
    OutT* __restrict__ y, const __nv_bfloat16* __restrict__ addend, float clamp_scale
) {
    using R = DenseRate<RID>;
    extern __shared__ uint8_t dyn_smem[];
    int8_t* s_xi8 = reinterpret_cast<int8_t*>(dyn_smem);
    float*  s_xsc = reinterpret_cast<float*>(dyn_smem + w.cols);
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[DENSE_GEMV_STAGES][8][R::NW];
    __shared__ float s_y[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    dense_prep_x_smem(x, w.su, s_xi8, s_xsc, w.cols, warp, lane);
    __syncthreads();
    dense_gemv_block_body<OutT, RELU2, ADD_ADDEND, RID>(
        w, blockIdx.x, s_xi8, s_xsc, y, addend, clamp_scale,
        s_lut, s_tile, s_y, warp, lane);
}

struct MultiCptcSpec4 {
    Cptc16Weight w[4];
    __nv_bfloat16* y[4];
    int blk_end[4];
    int total_blks;
    int cols;
};

template <int NMAT, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemv_multi_kernel(
    MultiCptcSpec4 sp, const __nv_bfloat16* __restrict__ x
) {
    using R = DenseRate<RID>;
    extern __shared__ uint8_t dyn_smem[];
    int8_t* s_xi8 = reinterpret_cast<int8_t*>(dyn_smem);
    float*  s_xsc = reinterpret_cast<float*>(dyn_smem + sp.cols);
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[DENSE_GEMV_STAGES][8][R::NW];
    __shared__ float s_y[128];

    const int gblk = blockIdx.x;
    if (gblk >= sp.total_blks) return;
    int m = 0, base = 0;
    #pragma unroll
    for (int i = 0; i < NMAT; ++i) {
        if (gblk < sp.blk_end[i]) { m = i; break; }
        base = sp.blk_end[i];
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    dense_prep_x_smem(x, sp.w[m].su, s_xi8, s_xsc, sp.cols, warp, lane);
    __syncthreads();
    dense_gemv_block_body<__nv_bfloat16, false, false, RID>(
        sp.w[m], gblk - base, s_xi8, s_xsc, sp.y[m], nullptr, 0.0f,
        s_lut, s_tile, s_y, warp, lane);
}

// Prefill Tensor Core GEMM (mma.m16n8k32.s8, NTOK=64 per CTA)
// SMEM at NW=48: s_lut 2KB + s_tile 6KB + s_a 4.5KB + s_y 32KB = 44.5KB <= 48KB!
template <typename OutT, bool RELU2, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemm_tc_kernel(
    Cptc16Weight w,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    OutT* __restrict__ y,
    int T, float clamp_scale
) {
    using R = DenseRate<RID>;
    constexpr int NTILES = 8; // 64 tokens
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[2][8][2][R::NW];
    __shared__ __align__(16) uint8_t s_a[8][16 * 36];
    __shared__ float s_y[64][128];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    __syncthreads();

    const int row_base = blockIdx.x * 128;
    const int rt = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * 64;
    const int nt_valid = min(64, T - t0);
    const int n_kt = w.cols >> 4;
    const int n_pairs = n_kt >> 1;
    const int n_sc = w.cols >> 6;

    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int bp0 = (63 - q0) * R::B4;
    const int bp1 = bp0 - R::B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(w.tiles) + (size_t)rt * n_kt * R::NW;
    uint8_t* wa = s_a[warp];
    const int off0 = lane_row * 36 + lane_half * 8;
    const int off1 = off0 + 16;

    float facc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) facc[nt][0] = facc[nt][1] = facc[nt][2] = facc[nt][3] = 0.0f;
    int32_t c[NTILES][4];

    dense_issue_pair<R::NW>(s_tile, 0, warp, lane, row_ptr, 0, n_pairs);
    ptx::cp_async_commit();
    for (int pair = 0; pair < n_pairs; ++pair) {
        if (pair + 1 < n_pairs) {
            dense_issue_pair<R::NW>(s_tile, (pair + 1) & 1, warp, lane, row_ptr, pair + 1, n_pairs);
        }
        ptx::cp_async_commit();
        ptx::cp_async_wait<1>();
        __syncwarp();
        const int slot = pair & 1;

        const int32_t wp0a = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][0], bp0, s_lut);
        const int32_t wp1a = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][0], bp1, s_lut);
        const int32_t wp0b = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][1], bp0, s_lut);
        const int32_t wp1b = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][1], bp1, s_lut);
        *reinterpret_cast<uint32_t*>(wa + off0)     = (uint32_t)wp0a;
        *reinterpret_cast<uint32_t*>(wa + off0 + 4) = (uint32_t)wp1a;
        *reinterpret_cast<uint32_t*>(wa + off1)     = (uint32_t)wp0b;
        *reinterpret_cast<uint32_t*>(wa + off1 + 4) = (uint32_t)wp1b;
        __syncwarp();

        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wa + (gid + 0) * 36 + tig * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wa + (gid + 8) * 36 + tig * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wa + (gid + 0) * 36 + 16 + tig * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wa + (gid + 8) * 36 + 16 + tig * 4);
        const bool reset = ((pair & 1) == 0);
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u;
            if (tok < nt_valid) {
                const int8_t* xrow = x_i8 + (size_t)(t0 + tok) * w.cols;
                b0 = *reinterpret_cast<const uint32_t*>(xrow + pair * 32 + tig * 4);
                b1 = *reinterpret_cast<const uint32_t*>(xrow + pair * 32 + 16 + tig * 4);
            }
            if (reset) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0;
            ptx::mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
        }
        if (pair & 1) {
            const int blk = pair >> 1;
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tokA = nt * 8 + 2 * tig;
                const int tokB = tokA + 1;
                const float scA = (tokA < nt_valid) ? x_sc[(size_t)(t0 + tokA) * n_sc + blk] : 0.0f;
                const float scB = (tokB < nt_valid) ? x_sc[(size_t)(t0 + tokB) * n_sc + blk] : 0.0f;
                facc[nt][0] = fmaf((float)c[nt][0], scA, facc[nt][0]);
                facc[nt][1] = fmaf((float)c[nt][1], scB, facc[nt][1]);
                facc[nt][2] = fmaf((float)c[nt][2], scA, facc[nt][2]);
                facc[nt][3] = fmaf((float)c[nt][3], scB, facc[nt][3]);
            }
        }
    }
    ptx::cp_async_wait_all();

    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int tokA = nt * 8 + 2 * tig;
        const int tokB = tokA + 1;
        if (tokA < nt_valid) {
            s_y[tokA][warp * 16 + gid]     = facc[nt][0] * DENSE_G_SCALE_128;
            s_y[tokA][warp * 16 + gid + 8] = facc[nt][2] * DENSE_G_SCALE_128;
        }
        if (tokB < nt_valid) {
            s_y[tokB][warp * 16 + gid]     = facc[nt][1] * DENSE_G_SCALE_128;
            s_y[tokB][warp * 16 + gid + 8] = facc[nt][3] * DENSE_G_SCALE_128;
        }
    }
    __syncthreads();

    for (int g = warp; g < nt_valid; g += 8) {
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[g][lane + k * 32];
        had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r = row_base + lane + k * 32;
            float val = v[k] * __half2float(w.sv[r]);
            if constexpr (sizeof(OutT) == 2) {
                if constexpr (RELU2) val = dense_relu2_bf16(val, clamp_scale);
                y[(size_t)(t0 + g) * w.rows + r] = __float2bfloat16_rn(val);
            } else {
                y[(size_t)(t0 + g) * w.rows + r] = val;
            }
        }
    }
}

template <typename OutT, bool RELU2, bool ADD_ADDEND>
static void dispatch_gemv(
    const Cptc16Weight& w, const __nv_bfloat16* x, OutT* y,
    const __nv_bfloat16* addend, float clamp_scale,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    const int grid = w.rows >> 7;
    if (w.rows > 16384) {
        dim3 pgrid(1, ((w.cols >> 7) + 7) / 8);
        cptc16_dense_prep_x_kernel<<<pgrid, 256, 0, s>>>(x, w.su, d_xi8, d_xsc, w.cols);
        switch (w.rate_id) {
            case 9:  cptc16_dense_gemv_ext_kernel<OutT, RELU2, ADD_ADDEND, 9> <<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y, addend, clamp_scale); break;
            case 10: cptc16_dense_gemv_ext_kernel<OutT, RELU2, ADD_ADDEND, 10><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y, addend, clamp_scale); break;
            case 11: cptc16_dense_gemv_ext_kernel<OutT, RELU2, ADD_ADDEND, 11><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y, addend, clamp_scale); break;
            case 12: cptc16_dense_gemv_ext_kernel<OutT, RELU2, ADD_ADDEND, 12><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y, addend, clamp_scale); break;
            default: cptc16_dense_gemv_ext_kernel<OutT, RELU2, ADD_ADDEND, 13><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y, addend, clamp_scale); break;
        }
        return;
    }
    const size_t smem = (size_t)w.cols + (size_t)(w.cols >> 6) * sizeof(float);
    switch (w.rate_id) {
        case 9:  cptc16_dense_gemv_fused_kernel<OutT, RELU2, ADD_ADDEND, 9> <<<grid, 256, smem, s>>>(w, x, y, addend, clamp_scale); break;
        case 10: cptc16_dense_gemv_fused_kernel<OutT, RELU2, ADD_ADDEND, 10><<<grid, 256, smem, s>>>(w, x, y, addend, clamp_scale); break;
        case 11: cptc16_dense_gemv_fused_kernel<OutT, RELU2, ADD_ADDEND, 11><<<grid, 256, smem, s>>>(w, x, y, addend, clamp_scale); break;
        case 12: cptc16_dense_gemv_fused_kernel<OutT, RELU2, ADD_ADDEND, 12><<<grid, 256, smem, s>>>(w, x, y, addend, clamp_scale); break;
        default: cptc16_dense_gemv_fused_kernel<OutT, RELU2, ADD_ADDEND, 13><<<grid, 256, smem, s>>>(w, x, y, addend, clamp_scale); break;
    }
}

template <int NMAT>
static void dispatch_multi(const MultiCptcSpec4& sp, const __nv_bfloat16* x, cudaStream_t s) {
    const size_t smem = (size_t)sp.cols + (size_t)(sp.cols >> 6) * sizeof(float);
    switch (sp.w[0].rate_id) {
        case 9:  cptc16_dense_gemv_multi_kernel<NMAT, 9> <<<sp.total_blks, 256, smem, s>>>(sp, x); break;
        case 10: cptc16_dense_gemv_multi_kernel<NMAT, 10><<<sp.total_blks, 256, smem, s>>>(sp, x); break;
        case 11: cptc16_dense_gemv_multi_kernel<NMAT, 11><<<sp.total_blks, 256, smem, s>>>(sp, x); break;
        case 12: cptc16_dense_gemv_multi_kernel<NMAT, 12><<<sp.total_blks, 256, smem, s>>>(sp, x); break;
        default: cptc16_dense_gemv_multi_kernel<NMAT, 13><<<sp.total_blks, 256, smem, s>>>(sp, x); break;
    }
}

template <typename OutT, bool RELU2>
static void dispatch_gemm(
    const Cptc16Weight& w, const __nv_bfloat16* x, OutT* y, int T,
    float clamp_scale, int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    if (T <= 0) return;
    if (T == 1) {
        dispatch_gemv<OutT, RELU2, false>(w, x, y, nullptr, clamp_scale, d_xi8, d_xsc, s);
        return;
    }
    const int n_grp_blk = ((w.cols >> 7) + 7) / 8;
    const int r_blk = w.rows >> 7;
    for (int ts = 0; ts < T; ts += DENSE_TILE_CHUNK) {
        const int nt = std::min(DENSE_TILE_CHUNK, T - ts);
        const __nv_bfloat16* xs = x + (size_t)ts * w.cols;
        OutT* ys = y + (size_t)ts * w.rows;
        dim3 pgrid(nt, n_grp_blk);
        cptc16_dense_prep_x_kernel<<<pgrid, 256, 0, s>>>(xs, w.su, d_xi8, d_xsc, w.cols);
        dim3 grid(r_blk, (nt + 63) / 64);
        switch (w.rate_id) {
            case 9:  cptc16_dense_gemm_tc_kernel<OutT, RELU2, 9> <<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt, clamp_scale); break;
            case 10: cptc16_dense_gemm_tc_kernel<OutT, RELU2, 10><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt, clamp_scale); break;
            case 11: cptc16_dense_gemm_tc_kernel<OutT, RELU2, 11><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt, clamp_scale); break;
            case 12: cptc16_dense_gemm_tc_kernel<OutT, RELU2, 12><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt, clamp_scale); break;
            default: cptc16_dense_gemm_tc_kernel<OutT, RELU2, 13><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt, clamp_scale); break;
        }
    }
}

} // namespace

void launch_cptc16_dense_gemv_bf16(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemv<__nv_bfloat16, false, false>(w, x, y, nullptr, 0.0f, d_xi8, d_xsc, s);
}

void launch_cptc16_dense_gemv_bf16_relu2(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    float clamp_scale, int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemv<__nv_bfloat16, true, false>(w, x, y, nullptr, clamp_scale, d_xi8, d_xsc, s);
}

void launch_cptc16_dense_gemv_bf16_add(
    const Cptc16Weight& w, const __nv_bfloat16* x, const __nv_bfloat16* addend,
    __nv_bfloat16* y, int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemv<__nv_bfloat16, false, true>(w, x, y, addend, 0.0f, d_xi8, d_xsc, s);
}

void launch_cptc16_dense_gemv_f32(
    const Cptc16Weight& w, const __nv_bfloat16* x, float* y,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemv<float, false, false>(w, x, y, nullptr, 0.0f, d_xi8, d_xsc, s);
}

void launch_cptc16_dense_gemv_multi4_bf16(
    const Cptc16Weight& w0, __nv_bfloat16* y0,
    const Cptc16Weight& w1, __nv_bfloat16* y1,
    const Cptc16Weight& w2, __nv_bfloat16* y2,
    const Cptc16Weight& w3, __nv_bfloat16* y3,
    const __nv_bfloat16* x, cudaStream_t s
) {
    MultiCptcSpec4 sp;
    sp.w[0] = w0; sp.y[0] = y0; sp.blk_end[0] = w0.rows >> 7;
    sp.w[1] = w1; sp.y[1] = y1; sp.blk_end[1] = sp.blk_end[0] + (w1.rows >> 7);
    sp.w[2] = w2; sp.y[2] = y2; sp.blk_end[2] = sp.blk_end[1] + (w2.rows >> 7);
    sp.w[3] = w3; sp.y[3] = y3; sp.blk_end[3] = sp.blk_end[2] + (w3.rows >> 7);
    sp.total_blks = sp.blk_end[3];
    sp.cols = w0.cols;
    dispatch_multi<4>(sp, x, s);
}

void launch_cptc16_dense_gemv_multi3_bf16(
    const Cptc16Weight& w0, __nv_bfloat16* y0,
    const Cptc16Weight& w1, __nv_bfloat16* y1,
    const Cptc16Weight& w2, __nv_bfloat16* y2,
    const __nv_bfloat16* x, cudaStream_t s
) {
    MultiCptcSpec4 sp;
    sp.w[0] = w0; sp.y[0] = y0; sp.blk_end[0] = w0.rows >> 7;
    sp.w[1] = w1; sp.y[1] = y1; sp.blk_end[1] = sp.blk_end[0] + (w1.rows >> 7);
    sp.w[2] = w2; sp.y[2] = y2; sp.blk_end[2] = sp.blk_end[1] + (w2.rows >> 7);
    sp.blk_end[3] = sp.blk_end[2];
    sp.total_blks = sp.blk_end[2];
    sp.cols = w0.cols;
    dispatch_multi<3>(sp, x, s);
}

void launch_cptc16_dense_gemm_bf16(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int T, int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemm<__nv_bfloat16, false>(w, x, y, T, 0.0f, d_xi8, d_xsc, s);
}

template <int RID>
static void launch_two_level(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T,
    int8_t* d_xi8, float* d_xsc, float* d_part, cudaStream_t s
) {
    const int r_blk = w.rows >> 7;
    const size_t cells = (size_t)DENSE_PRECISE_CHUNK * w.cols;
    const size_t scales = (size_t)DENSE_PRECISE_CHUNK * (w.cols >> 6);
    float* part1 = d_part + (size_t)DENSE_PRECISE_CHUNK * w.rows;
    for (int ts = 0; ts < T; ts += DENSE_PRECISE_CHUNK) {
        const int nt = std::min(DENSE_PRECISE_CHUNK, T - ts);
        dim3 pgrid(nt, ((w.cols >> 7) + 7) / 8);
        cptc16_dense_prep_x2_kernel<<<pgrid, 256, 0, s>>>(
            x + (size_t)ts * w.cols, w.su, d_xi8, d_xsc, d_xi8 + cells, d_xsc + scales, w.cols);
        dim3 grid(r_blk, (nt + 63) / 64);
        cptc16_dense_gemm_tc_kernel<float, false, RID><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, d_part, nt, 0.0f);
        cptc16_dense_gemm_tc_kernel<float, false, RID><<<grid, 256, 0, s>>>(w, d_xi8 + cells, d_xsc + scales, part1, nt, 0.0f);
        const size_t n = (size_t)nt * w.rows;
        cptc16_dense_sum_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(d_part, part1, y + (size_t)ts * w.rows, n);
    }
}

void launch_cptc16_dense_gemm_bf16_precise(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int T, int8_t* d_xi8, float* d_xsc, float* d_part, cudaStream_t s
) {
    switch (w.rate_id) {
        case 9:  launch_two_level<9>(w, x, y, T, d_xi8, d_xsc, d_part, s); break;
        case 10: launch_two_level<10>(w, x, y, T, d_xi8, d_xsc, d_part, s); break;
        case 11: launch_two_level<11>(w, x, y, T, d_xi8, d_xsc, d_part, s); break;
        case 12: launch_two_level<12>(w, x, y, T, d_xi8, d_xsc, d_part, s); break;
        default: launch_two_level<13>(w, x, y, T, d_xi8, d_xsc, d_part, s); break;
    }
}

void launch_cptc16_dense_gemm_bf16_relu2(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int T, float clamp_scale, int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemm<__nv_bfloat16, true>(w, x, y, T, clamp_scale, d_xi8, d_xsc, s);
}

void launch_cptc16_dense_gemm_f32(
    const Cptc16Weight& w, const __nv_bfloat16* x, float* y,
    int T, int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemm<float, false>(w, x, y, T, 0.0f, d_xi8, d_xsc, s);
}

} // namespace trex
