#include "kernels/ncq_ops.cuh"
#include <cfloat>
#include <cmath>
#include <cstdio>

namespace trex {
namespace {

static const int8_t h_T64_GAUSS_I8[64] = {
    -127, -104,  -93,  -84,  -77,  -72,  -67,  -62,
     -58,  -55,  -51,  -48,  -45,  -42,  -39,  -37,
     -34,  -32,  -29,  -27,  -25,  -22,  -20,  -18,
     -16,  -14,  -11,   -9,   -7,   -5,   -3,   -1,
       1,    3,    5,    7,    9,   11,   14,   16,
      18,   20,   22,   25,   27,   29,   32,   34,
      37,   39,   42,   45,   48,   51,   55,   58,
      62,   67,   72,   77,   84,   93,  104,  127,
};

static const int8_t h_T64_E2M1_I8[64] = {
    -12,  -8,  -8,  -6,  -6,  -6,  -4,  -4,  -4,  -4,  -4,  -3,  -3,  -3,  -3,  -3,
     -3,  -2,  -2,  -2,  -2,  -2,  -2,  -2,  -1,  -1,  -1,  -1,  -1,  -1,   0,   0,
      0,   0,   1,   1,   1,   1,   1,   1,   2,   2,   2,   2,   2,   2,   2,   3,
      3,   3,   3,   3,   3,   4,   4,   4,   4,   4,   6,   6,   6,   8,   8,  12,
};

__constant__ int8_t c_T64_GAUSS[64];
__constant__ int8_t c_T64_E2M1[64];

template <int K>
__host__ __device__ __forceinline__ uint32_t cptc_xor_idx(uint32_t s) {
    uint32_t h = s >> K;
    return ((s << (6 - K)) ^ ((h * 0x9E3779B1u) >> 26)) & 63u;
}

template <int L_BITS>
__device__ __forceinline__ uint32_t bfe_L(uint32_t val, uint32_t pos) {
    uint32_t res;
    if constexpr (L_BITS == 12)      asm("bfe.u32 %0, %1, %2, 12;" : "=r"(res) : "r"(val), "r"(pos));
    else if constexpr (L_BITS == 14) asm("bfe.u32 %0, %1, %2, 14;" : "=r"(res) : "r"(val), "r"(pos));
    else                             asm("bfe.u32 %0, %1, %2, 16;" : "=r"(res) : "r"(val), "r"(pos));
    return res;
}

template <int RID> struct RateSpec;
template <> struct RateSpec<0> { static constexpr int K0=2, K1=1, K2=2, K3=1, B4=6,  W_FULL=3, HAS_HALF=0; };
template <> struct RateSpec<1> { static constexpr int K0=2, K1=2, K2=2, K3=1, B4=7,  W_FULL=3, HAS_HALF=1; };
template <> struct RateSpec<2> { static constexpr int K0=2, K1=2, K2=2, K3=2, B4=8,  W_FULL=4, HAS_HALF=0; };
template <> struct RateSpec<3> { static constexpr int K0=3, K1=2, K2=2, K3=2, B4=9,  W_FULL=4, HAS_HALF=1; };
template <> struct RateSpec<4> { static constexpr int K0=3, K1=2, K2=3, K3=2, B4=10, W_FULL=5, HAS_HALF=0; };
template <> struct RateSpec<5> { static constexpr int K0=3, K1=3, K2=3, K3=2, B4=11, W_FULL=5, HAS_HALF=1; };
template <> struct RateSpec<6> { static constexpr int K0=3, K1=3, K2=3, K3=3, B4=12, W_FULL=6, HAS_HALF=0; };
template <> struct RateSpec<7> { static constexpr int K0=4, K1=3, K2=3, K3=3, B4=13, W_FULL=6, HAS_HALF=1; };
template <> struct RateSpec<8> { static constexpr int K0=4, K1=3, K2=4, K3=3, B4=14, W_FULL=7, HAS_HALF=0; };

__device__ __forceinline__ size_t warp_step_bytes(int rid) {
    return (size_t)(6 + rid) * 64u;
}

template <int RID>
__device__ __forceinline__ void load_chunk64_varrate(const uint8_t* __restrict__ step_ptr, int lane_id, uint32_t r[9]) {
    using S = RateSpec<RID>;
    const uint32_t* u32p = reinterpret_cast<const uint32_t*>(step_ptr);
    #pragma unroll
    for (int w = 0; w < S::W_FULL; ++w) r[w] = u32p[w * 32 + lane_id];
    int prev_lane = (lane_id & ~3) | ((lane_id + 3) & 3);
    uint32_t prev_r0 = __shfl_sync(0xFFFFFFFFu, r[0], prev_lane);
    if constexpr (S::HAS_HALF) {
        const uint16_t* u16p = reinterpret_cast<const uint16_t*>(step_ptr + S::W_FULL * 128);
        uint32_t htail = (uint32_t)u16p[lane_id];
        r[S::W_FULL]     = htail | (prev_r0 << 16);
        r[S::W_FULL + 1] = prev_r0 >> 16;
    } else {
        r[S::W_FULL] = prev_r0;
    }
}

template <int RID, int L_BITS>
__device__ __forceinline__ int32_t eval_w1_chunk64(
    const uint8_t* __restrict__ step_ptr, int lane_id, const int32_t* __restrict__ xblk, const int32_t (&s_T64)[64][32]
) {
    using S = RateSpec<RID>;
    constexpr int BITS_CHUNK = S::B4 * 16;
    constexpr int OFF0 = S::K1 + S::K2 + S::K3;
    constexpr int OFF1 = S::K2 + S::K3;
    constexpr int OFF2 = S::K3;
    constexpr uint32_t LMASK = (1u << L_BITS) - 1u;
    uint32_t r[9];
    load_chunk64_varrate<RID>(step_ptr, lane_id, r);
    int32_t acc = 0;
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
        int bpos = BITS_CHUNK - S::B4 * (q + 1);
        uint32_t win = __funnelshift_r(r[bpos >> 5], r[(bpos >> 5) + 1], bpos & 31);
        uint32_t a0 = (uint32_t)s_T64[cptc_xor_idx<S::K0>(bfe_L<L_BITS>(win, OFF0))][lane_id];
        uint32_t a1 = (uint32_t)s_T64[cptc_xor_idx<S::K1>(bfe_L<L_BITS>(win, OFF1))][lane_id];
        uint32_t a2 = (uint32_t)s_T64[cptc_xor_idx<S::K2>(bfe_L<L_BITS>(win, OFF2))][lane_id];
        uint32_t a3 = (uint32_t)s_T64[cptc_xor_idx<S::K3>(win & LMASK)][lane_id];
        uint32_t w01 = __byte_perm(a0, a1, 0x0040u);
        uint32_t w23 = __byte_perm(a2, a3, 0x0040u);
        acc = __dp4a((int32_t)__byte_perm(w01, w23, 0x5410u), xblk[q], acc);
    }
    return acc;
}

template <int RID, int L_BITS>
__device__ __forceinline__ int32_t eval_w2_chunk64(
    const uint8_t* __restrict__ step_ptr, int lane_id, const int32_t* __restrict__ xblk,
    uint32_t sel0, uint32_t sel1, const uint32_t (&s_T64_sh)[64][32]
) {
    using S = RateSpec<RID>;
    constexpr int BITS_CHUNK = S::B4 * 16;
    constexpr int OFF0 = S::K1 + S::K2 + S::K3;
    constexpr int OFF1 = S::K2 + S::K3;
    constexpr int OFF2 = S::K3;
    constexpr uint32_t LMASK = (1u << L_BITS) - 1u;
    uint32_t r[9];
    load_chunk64_varrate<RID>(step_ptr, lane_id, r);
    int32_t acc = 0;
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
        uint32_t sel = (q < 8) ? sel0 : sel1;
        int bpos = BITS_CHUNK - S::B4 * (q + 1);
        uint32_t win = __funnelshift_r(r[bpos >> 5], r[(bpos >> 5) + 1], bpos & 31);
        uint32_t p0 = s_T64_sh[cptc_xor_idx<S::K0>(bfe_L<L_BITS>(win, OFF0))][lane_id];
        uint32_t p1 = s_T64_sh[cptc_xor_idx<S::K1>(bfe_L<L_BITS>(win, OFF1))][lane_id];
        uint32_t p2 = s_T64_sh[cptc_xor_idx<S::K2>(bfe_L<L_BITS>(win, OFF2))][lane_id];
        uint32_t p3 = s_T64_sh[cptc_xor_idx<S::K3>(win & LMASK)][lane_id];
        uint32_t w01 = __byte_perm(p0, p1, sel);
        uint32_t w23 = __byte_perm(p2, p3, sel);
        acc = __dp4a((int32_t)__byte_perm(w01, w23, 0x5410u), xblk[q], acc);
    }
    return acc;
}

__device__ __forceinline__ float det_sign(uint32_t seed, uint32_t idx) {
    uint32_t h = (idx ^ seed) * 0x9E3779B1u;
    h ^= h >> 16;
    return (h & 1u) ? 1.0f : -1.0f;
}

__global__ void router_topk10_batch_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ d_ids,
    float*   __restrict__ d_weights,
    int32_t* __restrict__ h_ids_mapped,
    float routed_scale
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* lt = logits + (size_t)t * 512;
    __shared__ float s_sp[512];
    __shared__ float s_key[512];
    __shared__ float s_bval[8];
    __shared__ int32_t s_bidx[8];
    __shared__ int32_t s_topi[10];
    __shared__ float s_topsp[10];
    for (int i = tid; i < 512; i += blockDim.x) {
        float sp = 1.0f / (1.0f + expf(-lt[i]));
        s_sp[i] = sp;
        s_key[i] = sp + biases[i];
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (int i = tid; i < 512; i += blockDim.x) {
            float kv = s_key[i];
            if (kv > bv || (kv == bv && i < bi)) { bv = kv; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bval[wid] = bv; s_bidx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_bval[lane] : -FLT_MAX;
            int32_t id = (lane < 8) ? s_bidx[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0) {
                if (id < 0 || id >= 512) {
                    printf("[router_topk10] NaN/invalid logits at t=%d k=%d\n", t, k);
                    for (int i = 0; i < 512; ++i) {
                        if (s_key[i] > -FLT_MAX) { id = i; break; }
                    }
                    if (id < 0 || id >= 512) id = 0;
                }
                s_key[id] = -FLT_MAX;
                s_topi[k] = id;
                s_topsp[k] = s_sp[id];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_sp = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; ++k) sum_sp += s_topsp[k];
        float inv_s = routed_scale / fmaxf(sum_sp, 1e-12f);
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            d_ids[t * 10 + k] = s_topi[k];
            d_weights[t * 10 + k] = s_topsp[k] * inv_s;
            if (h_ids_mapped) h_ids_mapped[t * 10 + k] = s_topi[k];
        }
    }
}

template <int L_BITS>
__global__ void mkcp_w1_gemv_kernel(
    const ExpertDescW1* __restrict__ descs,
    const int8_t*       __restrict__ x_int8,
    const float*        __restrict__ d_x_scale,
    float* __restrict__ y_out,
    int n_jobs, int rows, int cols
) {
    constexpr int ROWS_PER_WARP = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int sub_row = lane_id >> 2;
    const int sub_lane = lane_id & 3;

    __shared__ int32_t s_T64[64][32];
    for (int i = threadIdx.x; i < 64 * 32; i += blockDim.x) {
        s_T64[i >> 5][i & 31] = (int32_t)c_T64_GAUSS[i >> 5];
    }
    __syncthreads();

    const int n_t256 = cols >> 8;
    const int n_wrg = (rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    const int total_jobs = n_jobs * n_wrg;
    const int n_warps_grid = gridDim.x * (blockDim.x >> 5);
    const int32_t* x_i32_base = reinterpret_cast<const int32_t*>(x_int8);

    for (int job = blockIdx.x * (blockDim.x >> 5) + warp_id; job < total_jobs; job += n_warps_grid) {
        const int exp_id = job / n_wrg;
        const int wrg = job - exp_id * n_wrg;
        const int row = wrg * ROWS_PER_WARP + sub_row;
        const ExpertDescW1 ed = descs[exp_id];
        const size_t sb = warp_step_bytes(ed.rate_id);
        const uint8_t* warp_soa = ed.ptr + (size_t)wrg * n_t256 * sb;
        const int32_t* x_i32 = x_i32_base + ed.tok_idx * (cols >> 2);
        const float x_scale = d_x_scale[ed.tok_idx];

        int32_t acc = 0;
        for (int step = 0; step < n_t256; ++step) {
            const int32_t* xblk = x_i32 + (step * 4 + sub_lane) * 16;
            switch (ed.rate_id) {
                case 0: acc += eval_w1_chunk64<0, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 1: acc += eval_w1_chunk64<1, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 2: acc += eval_w1_chunk64<2, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 3: acc += eval_w1_chunk64<3, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 4: acc += eval_w1_chunk64<4, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 5: acc += eval_w1_chunk64<5, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 6: acc += eval_w1_chunk64<6, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                case 7: acc += eval_w1_chunk64<7, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
                default:acc += eval_w1_chunk64<8, L_BITS>(warp_soa + step * sb, lane_id, xblk, s_T64); break;
            }
        }
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 4);
        if (sub_lane == 0 && row < rows) {
            y_out[(size_t)exp_id * rows + row] = (float)acc * ed.alpha[row] * x_scale;
        }
    }
}

__global__ void fused_invh256_sqrelu_per64_quant_kernel(
    const float* __restrict__ u_rot,
    const ExpertDescW1* __restrict__ descs,
    int8_t* __restrict__ v_int8,
    __half* __restrict__ v_scale64
) {
    const int exp_id = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int base_idx = warp_id * 256 + lane_id * 8;

    const float4* in4 = reinterpret_cast<const float4*>(u_rot + (size_t)exp_id * 4096 + warp_id * 256);
    float4 f0 = in4[lane_id * 2 + 0];
    float4 f1 = in4[lane_id * 2 + 1];
    float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

    auto bfly = [](float& a, float& b) { float t = a + b; b = a - b; a = t; };
    bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
    bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
    bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool hi = (lane_id & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }

    const uint32_t seed1 = descs[exp_id].w1_seed;
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float u = v[i] * 0.0625f * det_sign(seed1, (uint32_t)(base_idx + i));
        float sq = 0.0f;
        if (u > 0.0f) {
            float up = __bfloat162float(__float2bfloat16_rn(16.0f * tanhf(u * 0.0625f)));
            sq = up * up;
        }
        v[i] = sq;
        bmax = fmaxf(bmax, sq);
    }

    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
    bmax = fmaxf(bmax, 1e-12f);

    const int blk64 = warp_id * 4 + (lane_id >> 3);
    if ((lane_id & 7) == 0) v_scale64[exp_id * 64 + blk64] = __float2half_rn(bmax * (1.0f / 127.0f));
    const float inv_sc = 127.0f / bmax;

    uint32_t q0 = 0, q1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) q0 |= ((uint32_t)(uint8_t)(int8_t)min(127, __float2int_rn(v[i] * inv_sc))) << (i * 8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) q1 |= ((uint32_t)(uint8_t)(int8_t)min(127, __float2int_rn(v[4 + i] * inv_sc))) << (i * 8);
    uint2* out2 = reinterpret_cast<uint2*>(v_int8 + (size_t)exp_id * 4096 + warp_id * 256);
    out2[lane_id] = make_uint2(q0, q1);
}

template <int L_BITS>
__global__ void mkcp_w2_per64_gemv_kernel(
    const ExpertDescW2* __restrict__ descs,
    const int8_t*       __restrict__ v_int8,
    const __half*       __restrict__ v_scale64,
    float* __restrict__ y_out,
    int rows, int cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int exp_id = blockIdx.y;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;

    __shared__ uint32_t s_T64_sh[64][32];
    __shared__ int32_t  s_v[1024];
    __shared__ float    s_vsc[64];

    for (int i = threadIdx.x; i < 64 * 32; i += blockDim.x) {
        int idx = i >> 5;
        int8_t a = c_T64_E2M1[idx];
        s_T64_sh[idx][i & 31] =
            ((uint32_t)(uint8_t)(int8_t)(a << 0)) |
            ((uint32_t)(uint8_t)(int8_t)(a << 1) << 8) |
            ((uint32_t)(uint8_t)(int8_t)(a << 2) << 16) |
            ((uint32_t)(uint8_t)(int8_t)(a << 3) << 24);
    }
    const int32_t* v_g = reinterpret_cast<const int32_t*>(v_int8 + (size_t)exp_id * cols);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_v[i] = v_g[i];
    if (threadIdx.x < 64) s_vsc[threadIdx.x] = __half2float(v_scale64[exp_id * 64 + threadIdx.x]);
    __syncthreads();
    if (row >= rows) return;

    const ExpertDescW2 ed = descs[exp_id];
    const int n_steps = cols >> 11;
    const size_t sb = warp_step_bytes(ed.rate_id);
    const uint8_t* row_soa = ed.ptr + (size_t)row * n_steps * sb;
    const uint8_t* row_sh  = ed.shifts + (size_t)row * (cols >> 7);

    float acc_f = 0.0f;
    for (int step = 0; step < n_steps; ++step) {
        int c64 = step * 32 + lane_id;
        uint8_t sbyte = row_sh[c64 >> 1];
        int soff = (c64 & 1) << 2;
        uint32_t d0 = (sbyte >> soff) & 3u;
        uint32_t d1 = (sbyte >> (soff + 2)) & 3u;
        uint32_t sel0 = d0 | ((d0 + 4u) << 4);
        uint32_t sel1 = d1 | ((d1 + 4u) << 4);
        const int32_t* xblk = s_v + c64 * 16;

        int32_t acc_chunk = 0;
        switch (ed.rate_id) {
            case 0: acc_chunk = eval_w2_chunk64<0, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 1: acc_chunk = eval_w2_chunk64<1, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 2: acc_chunk = eval_w2_chunk64<2, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 3: acc_chunk = eval_w2_chunk64<3, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 4: acc_chunk = eval_w2_chunk64<4, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 5: acc_chunk = eval_w2_chunk64<5, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 6: acc_chunk = eval_w2_chunk64<6, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            case 7: acc_chunk = eval_w2_chunk64<7, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
            default:acc_chunk = eval_w2_chunk64<8, L_BITS>(row_soa + step * sb, lane_id, xblk, sel0, sel1, s_T64_sh); break;
        }
        acc_f = fmaf((float)acc_chunk, s_vsc[c64], acc_f);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc_f += __shfl_down_sync(0xFFFFFFFFu, acc_f, off);
    if (lane_id == 0) y_out[(size_t)exp_id * rows + row] = acc_f * ed.alpha[row];
}

// Where each routed expert's output row is. Cached experts are computed first, so the rows are in an
// order that depends on what the cache held; the sum is always taken in the router's order, which
// keeps its rounding the same from run to run.
struct MoEWeightMap {
    int32_t row[10]; // row of y2 that holds router slot s
};

__global__ void moe_weighted_reduce_norm_kernel(
    const float* __restrict__ y2,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float eps,
    MoEWeightMap wmap
) {
    __shared__ float s_buf[768];
    __shared__ float s_red[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int i = m * 256 + threadIdx.x;
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < 10; ++e) acc = fmaf(weights[e], y2[wmap.row[e] * 768 + i], acc);
        acc = __bfloat162float(__float2bfloat16_rn(acc));
        s_buf[i] = acc;
        sum_sq = fmaf(acc, acc, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_red[0] = rsqrtf(v * (1.0f / 768.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int i = m * 256 + threadIdx.x;
        out[i] = __float2bfloat16_rn(s_buf[i] * inv_rms * __bfloat162float(norm_w[i]));
    }
}

// The batched sums are kept in 32.32 fixed point. Experts finish in no particular order, and
// integer addition gives the same total in any order, where float addition would not.
constexpr float ACC_ONE = 4294967296.0f;

__global__ void moe_accum_add_kernel(
    long long* __restrict__ accum,
    const float* __restrict__ y2,
    const float* __restrict__ weights,
    const int32_t* __restrict__ job_tok,
    const int32_t* __restrict__ job_slot,
    int n_jobs
) {
    const int j = blockIdx.x;
    const int t = job_tok[j];
    const int sl = job_slot[j];
    const float wt = weights[t * 10 + sl];
    const int d = threadIdx.x;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int i = m * 256 + d;
        // Unsigned because atomicAdd has no signed 64-bit form; two's complement sums are the same bits.
        atomicAdd(reinterpret_cast<unsigned long long*>(accum) + (size_t)t * 768 + i,
                  static_cast<unsigned long long>(llrintf(wt * y2[(size_t)j * 768 + i] * ACC_ONE)));
    }
}

__device__ __forceinline__ float acc_value(float v) { return v; }
__device__ __forceinline__ float acc_value(long long v) { return (float)v * (1.0f / ACC_ONE); }

template <class Acc>
__global__ void rmsnorm_f32_to_bf16_batch_kernel(
    const Acc* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float eps
) {
    const int t = blockIdx.x;
    const Acc* xt = x + (size_t)t * 768;
    __nv_bfloat16* ot = out + (size_t)t * 768;
    __shared__ float s_buf[768];
    __shared__ float s_red[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int i = m * 256 + threadIdx.x;
        float v = __bfloat162float(__float2bfloat16_rn(acc_value(xt[i])));
        s_buf[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_red[0] = rsqrtf(v * (1.0f / 768.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int i = m * 256 + threadIdx.x;
        ot[i] = __float2bfloat16_rn(s_buf[i] * inv_rms * __bfloat162float(norm_w[i]));
    }
}

} // namespace

void mkcp_init_tables() {
    cudaMemcpyToSymbol(c_T64_GAUSS, h_T64_GAUSS_I8, 64);
    cudaMemcpyToSymbol(c_T64_E2M1,  h_T64_E2M1_I8,  64);
}

void launch_router_topk10_batch(
    const float* logits, const float* biases,
    int32_t* d_ids, float* d_weights,
    int32_t* h_ids_mapped,
    float routed_scale, int T, cudaStream_t s
) {
    router_topk10_batch_kernel<<<T, 256, 0, s>>>(logits, biases, d_ids, d_weights, h_ids_mapped, routed_scale);
}

void launch_mkcp_w1_gemv(
    const ExpertDescW1* d_descs, const int8_t* x_i8, const float* d_x_scale,
    float* u_out, int n_jobs, int l_bits, cudaStream_t s
) {
    const int threads = 256;
    const int blocks = 152;
    if (l_bits == 12)      mkcp_w1_gemv_kernel<12><<<blocks, threads, 0, s>>>(d_descs, x_i8, d_x_scale, u_out, n_jobs, 4096, 768);
    else if (l_bits == 14) mkcp_w1_gemv_kernel<14><<<blocks, threads, 0, s>>>(d_descs, x_i8, d_x_scale, u_out, n_jobs, 4096, 768);
    else                   mkcp_w1_gemv_kernel<16><<<blocks, threads, 0, s>>>(d_descs, x_i8, d_x_scale, u_out, n_jobs, 4096, 768);
}

void launch_fused_invh256_sqrelu_per64_quant(
    const float* u_rot, const ExpertDescW1* d_descs, int8_t* v_i8, __half* v_scale64,
    int n_jobs, cudaStream_t s
) {
    fused_invh256_sqrelu_per64_quant_kernel<<<n_jobs, 512, 0, s>>>(u_rot, d_descs, v_i8, v_scale64);
}

void launch_mkcp_w2_per64_gemv(
    const ExpertDescW2* d_descs, const int8_t* v_i8, const __half* v_scale64,
    float* y_out, int n_jobs, int l_bits, cudaStream_t s
) {
    dim3 block(256);
    dim3 grid((768 + 7) / 8, n_jobs);
    if (l_bits == 12)      mkcp_w2_per64_gemv_kernel<12><<<grid, block, 0, s>>>(d_descs, v_i8, v_scale64, y_out, 768, 4096);
    else if (l_bits == 14) mkcp_w2_per64_gemv_kernel<14><<<grid, block, 0, s>>>(d_descs, v_i8, v_scale64, y_out, 768, 4096);
    else                   mkcp_w2_per64_gemv_kernel<16><<<grid, block, 0, s>>>(d_descs, v_i8, v_scale64, y_out, 768, 4096);
}

void launch_moe_weighted_reduce_norm(
    const float* y2, const float* weights, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, float eps, cudaStream_t s, const int32_t* h_job_map
) {
    MoEWeightMap wm;
    for (int e = 0; e < 10; ++e) wm.row[h_job_map ? h_job_map[e] : e] = e; // h_job_map[row] = slot
    moe_weighted_reduce_norm_kernel<<<1, 256, 0, s>>>(y2, weights, norm_w, out, eps, wm);
}

void launch_moe_accum_add(
    long long* accum, const float* y2, const float* weights,
    const int32_t* job_tok, const int32_t* job_slot, int n_jobs, cudaStream_t s
) {
    if (n_jobs <= 0) return;
    moe_accum_add_kernel<<<n_jobs, 256, 0, s>>>(accum, y2, weights, job_tok, job_slot, n_jobs);
}

void launch_rmsnorm_f32_to_bf16_batch(
    const float* x, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
    float eps, int T, cudaStream_t s
) {
    rmsnorm_f32_to_bf16_batch_kernel<float><<<T, 256, 0, s>>>(x, norm_w, out, eps);
}

void launch_rmsnorm_f32_to_bf16_batch(
    const long long* x, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
    float eps, int T, cudaStream_t s
) {
    rmsnorm_f32_to_bf16_batch_kernel<long long><<<T, 256, 0, s>>>(x, norm_w, out, eps);
}

} // namespace trex
