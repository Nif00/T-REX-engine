#include "kernels/ncq_ops.cuh"
#include <cfloat>
#include <cmath>
#include <cstring>

namespace trex {
namespace {

__constant__ float c_fp8_e4m3_to_f32[256];

static float host_fp8_e4m3fn_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0xFu;
    const int m = b & 0x7u;
    if (e == 0) return sign * (static_cast<float>(m) / 512.0f);
    if (e == 15 && m == 7) return 0.0f; // NaN slot -> 0
    const float val = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    return sign * val;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu); // clamp to max finite 448.0
    if (ax < (1.0f / 1024.0f)) return (uint8_t)sign;  // round-to-zero tiny
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp = (int)((abits >> 23) & 0xFFu) - 127;
    if (exp < -6) {
        // subnormal: step = 1/512
        int m = __float2int_rn(ax * 512.0f);
        if (m <= 0) return (uint8_t)sign;
        if (m >= 8) return (uint8_t)(sign | 0x08u); // smallest normal 2^-6
        return (uint8_t)(sign | (uint32_t)m);
    }
    int e4 = exp + 7;
    uint32_t frac = abits & 0x7FFFFFu;
    // round-to-nearest-even to 3 mantissa bits
    uint32_t round_bit = 1u << 19;
    uint32_t sticky = frac & 0x7FFFFu;
    uint32_t m3 = frac >> 20;
    if ((frac & round_bit) && (sticky || (m3 & 1u))) {
        m3++;
        if (m3 == 8u) { m3 = 0u; e4++; }
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint32_t)e4 << 3) | m3);
}

__device__ __forceinline__ float fp8_e4m3_load(uint8_t b) {
    return c_fp8_e4m3_to_f32[b];
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t x = __float_as_uint(f);
    uint32_t mask = (x & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return x ^ mask;
}

__device__ __forceinline__ void gdp_conv1d_silu_channel(
    const __nv_bfloat16* in,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ hist,
    __nv_bfloat16* out,
    int C, int c, int T
) {
    float h0 = hist[c * 3 + 0];
    float h1 = hist[c * 3 + 1];
    float h2 = hist[c * 3 + 2];
    const __nv_bfloat16* w = weight + c * 4;
    const float w0 = __bfloat162float(w[0]);
    const float w1 = __bfloat162float(w[1]);
    const float w2 = __bfloat162float(w[2]);
    const float w3 = __bfloat162float(w[3]);

    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(in[(size_t)t * C + c]);
        float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        out[(size_t)t * C + c] = __float2bfloat16_rn(silu_f32(acc));
        h0 = h1; h1 = h2; h2 = x;
    }

    hist[c * 3 + 0] = h0;
    hist[c * 3 + 1] = h1;
    hist[c * 3 + 2] = h2;
}

__global__ void gdp_conv1d_silu_multi3_kernel(
    const __nv_bfloat16* in0, const __nv_bfloat16* __restrict__ w0, float* __restrict__ h0, __nv_bfloat16* out0, int C0,
    const __nv_bfloat16* in1, const __nv_bfloat16* __restrict__ w1, float* __restrict__ h1, __nv_bfloat16* out1, int C1,
    const __nv_bfloat16* in2, const __nv_bfloat16* __restrict__ w2, float* __restrict__ h2, __nv_bfloat16* out2, int C2,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C0 + C1 + C2) return;
    if (idx < C0) {
        gdp_conv1d_silu_channel(in0, w0, h0, out0, C0, idx, T);
    } else if (idx < C0 + C1) {
        int c = idx - C0;
        gdp_conv1d_silu_channel(in1, w1, h1, out1, C1, c, T);
    } else {
        int c = idx - C0 - C1;
        gdp_conv1d_silu_channel(in2, w2, h2, out2, C2, c, T);
    }
}

__global__ void gdp_conv1d_silu_batch_kernel(
    const __nv_bfloat16* __restrict__ in,     // [T, C]
    const __nv_bfloat16* __restrict__ weight, // [C, 4]
    float* __restrict__ hist,                 // [C, 3]
    __nv_bfloat16* __restrict__ out,          // [T, C]
    int C, int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float h0 = hist[c * 3 + 0];
    float h1 = hist[c * 3 + 1];
    float h2 = hist[c * 3 + 2];
    const __nv_bfloat16* w = weight + c * 4;
    const float w0 = __bfloat162float(w[0]);
    const float w1 = __bfloat162float(w[1]);
    const float w2 = __bfloat162float(w[2]);
    const float w3 = __bfloat162float(w[3]);

    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(in[(size_t)t * C + c]);
        float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        out[(size_t)t * C + c] = __float2bfloat16_rn(silu_f32(acc));
        h0 = h1; h1 = h2; h2 = x;
    }

    hist[c * 3 + 0] = h0;
    hist[c * 3 + 1] = h1;
    hist[c * 3 + 2] = h2;
}

__global__ void dsa_kv_append_batch_kernel(
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    int pos0
) {
    int t = blockIdx.x;
    int d = threadIdx.x;
    k_cache[(size_t)(pos0 + t) * 256 + d] = f32_to_fp8_e4m3fn(__bfloat162float(k_new[(size_t)t * 256 + d]));
    v_cache[(size_t)(pos0 + t) * 256 + d] = f32_to_fp8_e4m3fn(__bfloat162float(v_new[(size_t)t * 256 + d]));
}

__global__ void dsa_mqa_dense_batch_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int pos0
) {
    const int h = blockIdx.x;
    const int t_q = blockIdx.y;
    const int d = threadIdx.x;
    const int n_keys = pos0 + t_q + 1;
    const float q_d = __bfloat162float(q[((size_t)t_q * 16 + h) * 256 + d]) * 0.0625f;

    __shared__ float s_red[8];
    __shared__ float s_score;
    const int wid = d >> 5, lane = d & 31;

    float m_max = -FLT_MAX, l_sum = 0.0f, acc = 0.0f;
    for (int pos = 0; pos < n_keys; ++pos) {
        float dot = warp_sum(q_d * fp8_e4m3_load(k_cache[(size_t)pos * 256 + d]));
        if (lane == 0) s_red[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? s_red[lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) s_score = s;
        }
        __syncthreads();
        float s = s_score;
        float m_new = fmaxf(m_max, s);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float beta  = expf(s - m_new);
        l_sum = l_sum * alpha + beta;
        acc   = fmaf(beta, fp8_e4m3_load(v_cache[(size_t)pos * 256 + d]), acc * alpha);
        m_max = m_new;
    }
    out[((size_t)t_q * 16 + h) * 256 + d] = __float2bfloat16_rn(acc / fmaxf(l_sum, 1e-12f));
}

__global__ void dsa_idx_k_norm_append_batch_kernel(
    const float* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ kn_w,
    const __nv_bfloat16* __restrict__ kn_b,
    __nv_bfloat16* __restrict__ idx_k_cache,
    int pos0, float eps
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float s_red[4];
    float x = k_raw[(size_t)t * 128 + d];
    float s = warp_sum(x);
    if ((d & 31) == 0) s_red[d >> 5] = s;
    __syncthreads();
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);
    __syncthreads(); // s_red is reused below
    float diff = x - mean;
    float v = warp_sum(diff * diff);
    if ((d & 31) == 0) s_red[d >> 5] = v;
    __syncthreads();
    float inv_std = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    idx_k_cache[(size_t)(pos0 + t) * 128 + d] = __float2bfloat16_rn(diff * inv_std * __bfloat162float(kn_w[d]) + __bfloat162float(kn_b[d]));
}

__global__ void dsa_idx_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int seq_len
) {
    const int pos = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (pos >= seq_len) return;
    const float scale = 0.04419417382415922f;
    const __nv_bfloat16* kp = idx_k_cache + (size_t)pos * 128;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qp = q_idx + h * 128;
        float dot = 0.0f;
        #pragma unroll
        for (int i = lane; i < 128; i += 32) dot = fmaf(__bfloat162float(qp[i]), __bfloat162float(kp[i]), dot);
        dot = warp_sum(dot);
        if (dot > 0.0f) total = fmaf(w_idx[h] * scale, dot, total);
    }
    if (lane == 0) scores[pos] = total;
}

__global__ void dsa_idx_score_batch_kernel(
    const __nv_bfloat16* __restrict__ q_idx,       // [T, 4, 128]
    const float* __restrict__ w_idx,               // [T, 4]
    const __nv_bfloat16* __restrict__ idx_k_cache, // [max_ctx, 128]
    float* __restrict__ scores,                    // [T, seq_len]
    int pos0, int seq_len
) {
    const int t = blockIdx.y;
    const int pos = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (pos >= seq_len) return;
    if (pos > pos0 + t) {
        if (lane == 0) scores[(size_t)t * seq_len + pos] = -FLT_MAX;
        return;
    }
    const float scale = 0.04419417382415922f;
    const __nv_bfloat16* kp = idx_k_cache + (size_t)pos * 128;
    const __nv_bfloat16* qt = q_idx + (size_t)t * 512;
    const float* wt = w_idx + (size_t)t * 4;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qp = qt + h * 128;
        float dot = 0.0f;
        #pragma unroll
        for (int i = lane; i < 128; i += 32) dot = fmaf(__bfloat162float(qp[i]), __bfloat162float(kp[i]), dot);
        dot = warp_sum(dot);
        if (dot > 0.0f) total = fmaf(wt[h] * scale, dot, total);
    }
    if (lane == 0) scores[(size_t)t * seq_len + pos] = total;
}

// Exact GPU 4-pass 8-bit MSB radix top-k selector (1 block = 256 threads per query).
// Returns exact topk indices (order unspecified, no ties dropped, zero D2H copy).
__global__ void dsa_topk2048_batch_kernel(
    const float* __restrict__ scores, // [T, seq_len]
    int32_t* __restrict__ topk_idx,   // [T, topk]
    int pos0, int seq_len, int topk
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_valid = min(pos0 + t + 1, seq_len);
    const float* sc = scores + (size_t)t * seq_len;
    int32_t* out = topk_idx + (size_t)t * topk;

    if (n_valid <= topk) {
        for (int i = tid; i < n_valid; i += blockDim.x) out[i] = i;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_cnt[256]; // per thread: how many keys it writes, then where

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_need = (uint32_t)topk;
    }
    __syncthreads();

    // 4 passes from MSB byte (shift=24) down to LSB byte (shift=0).
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;
        for (int i = tid; i < n_valid; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(sc[i]);
            if ((key & mask) == pref) {
                uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = s_need;
            uint32_t pick = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t cnt = s_hist[b];
                if (need <= cnt) {
                    pick = (uint32_t)b;
                    break;
                }
                need -= cnt;
            }
            s_need = need;
            s_prefix = pref | (pick << shift);
            s_mask = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    __syncthreads();

    // Strictly greater keys first (fewer than topk of them), then keys equal to the threshold.
    // Each thread's write position comes from a scan over the threads, so the order depends only on
    // the scores: the attention sums in this order, and a racing counter would change its rounding.
    uint32_t base = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t mine = 0u;
        for (int i = tid; i < n_valid; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(sc[i]);
            mine += pass == 0 ? (key > thresh) : (key == thresh);
        }
        s_cnt[tid] = mine;
        __syncthreads();
        if (tid == 0) {
            uint32_t at = base;
            for (int k = 0; k < 256; ++k) { const uint32_t c = s_cnt[k]; s_cnt[k] = at; at += c; }
            s_prefix = at;
        }
        __syncthreads();
        uint32_t slot = s_cnt[tid];
        for (int i = tid; i < n_valid; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(sc[i]);
            if ((pass == 0 ? key > thresh : key == thresh) && slot < (uint32_t)topk) out[slot++] = i;
        }
        __syncthreads();
        base = s_prefix;
        __syncthreads();
    }
}

__global__ void dsa_mqa_sparse_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ out,
    int topk
) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float q_d = __bfloat162float(q[h * 256 + d]) * 0.0625f;
    __shared__ float s_red[8];
    __shared__ float s_score;
    const int wid = d >> 5, lane = d & 31;

    float m_max = -FLT_MAX, l_sum = 0.0f, acc = 0.0f;
    for (int t = 0; t < topk; ++t) {
        int pos = topk_idx[t];
        float dot = warp_sum(q_d * fp8_e4m3_load(k_cache[(size_t)pos * 256 + d]));
        if (lane == 0) s_red[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? s_red[lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) s_score = s;
        }
        __syncthreads();
        float s = s_score;
        float m_new = fmaxf(m_max, s);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float beta  = expf(s - m_new);
        l_sum = l_sum * alpha + beta;
        acc   = fmaf(beta, fp8_e4m3_load(v_cache[(size_t)pos * 256 + d]), acc * alpha);
        m_max = m_new;
    }
    out[h * 256 + d] = __float2bfloat16_rn(acc / fmaxf(l_sum, 1e-12f));
}

// Warp-per-query sparse MQA prefill: 8 heads share one SMEM FP8->float/bf16 KV chunk (16 keys).
__global__ void dsa_mqa_sparse_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ out,
    int pos0, int topk
) {
    constexpr int KCHUNK = 16;
    __align__(16) __shared__ uint8_t s_k[KCHUNK * 256];
    __align__(16) __shared__ uint8_t s_v[KCHUNK * 256];
    const int t_q = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 8 + warp;
    const int n_keys = min(pos0 + t_q + 1, topk);
    const int32_t* idx_row = topk_idx + (size_t)t_q * topk;

    const __nv_bfloat16* qp = q + ((size_t)t_q * 16 + h) * 256 + lane * 8;
    uint4 qraw = *reinterpret_cast<const uint4*>(qp);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(q2[i]);
        qv[2 * i] = f.x * 0.0625f;
        qv[2 * i + 1] = f.y * 0.0625f;
    }
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m_max = -FLT_MAX, l_sum = 0.0f;

    for (int k0 = 0; k0 < n_keys; k0 += KCHUNK) {
        const int nk = min(KCHUNK, n_keys - k0);
        const int total_u4 = nk * 16; // 256 bytes = 16 uint4 per key!
        for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
            int key = idx >> 4;
            int c = idx & 15;
            int pos = idx_row[k0 + key];
            reinterpret_cast<uint4*>(s_k)[key * 16 + c] = reinterpret_cast<const uint4*>(k_cache + (size_t)pos * 256)[c];
            reinterpret_cast<uint4*>(s_v)[key * 16 + c] = reinterpret_cast<const uint4*>(v_cache + (size_t)pos * 256)[c];
        }
        __syncthreads();
        for (int key = 0; key < nk; ++key) {
            const uint8_t* kp = s_k + key * 256 + lane * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], fp8_e4m3_load(kp[i]), dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float alpha = 0.0f, beta = 0.0f;
            if (lane == 0) {
                float m_new = fmaxf(m_max, dot);
                alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
                beta = expf(dot - m_new);
                l_sum = l_sum * alpha + beta;
                m_max = m_new;
            }
            alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
            beta  = __shfl_sync(0xFFFFFFFFu, beta, 0);
            const uint8_t* vp = s_v + key * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(beta, fp8_e4m3_load(vp[i]), acc[i] * alpha);
        }
        __syncthreads();
    }

    float inv_l = 0.0f;
    if (lane == 0) inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    inv_l = __shfl_sync(0xFFFFFFFFu, inv_l, 0);
    uint4 oraw;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) o2[i] = __floats2bfloat162_rn(acc[2 * i] * inv_l, acc[2 * i + 1] * inv_l);
    *reinterpret_cast<uint4*>(out + ((size_t)t_q * 16 + h) * 256 + lane * 8) = oraw;
}

// 256-thread (4-way split over the 128 state rows) GDP recurrent kernel.
__global__ void gdp_recurrent_onorm_batch_v2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ decay_l,
    const __nv_bfloat16* __restrict__ beta_l,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ o_norm,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ y_out,
    float eps, int T
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;   // 0..255
    const int vi = tid & 63;
    const int part = tid >> 6;     // 0..3
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ki0 = part * 32;
    const float a_neg_exp = -expf(__bfloat162float(A_log[h]));
    const float dtb = __bfloat162float(dt_bias[h]);
    const float on_w = __bfloat162float(o_norm[h * 64 + vi]);
    float* S_h_global = state + (size_t)h * (128 * 64);
    __shared__ float s_state[128 * 64];
    float* S_h = s_state;
    for (int i = tid; i < 128 * 64; i += 256) s_state[i] = S_h_global[i];
    __syncthreads();

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_beta[3];
    __shared__ float s_exp_g;
    __shared__ float s_red[8];
    __shared__ float s_part[4][64];

    for (int t = 0; t < T; ++t) {
        // q norm (128 dims, first 128 threads load one each)
        float qv = 0.0f;
        if (tid < 128) qv = __bfloat162float(q[(size_t)t * 3072 + h * 128 + tid]);
        float qsq = warp_sum(qv * qv);
        if (lane == 0) s_red[wid] = qsq;
        __syncthreads();
        if (wid == 0) {
            float vv = (lane < 8) ? s_red[lane] : 0.0f;
            vv = warp_sum(vv);
            if (lane == 0) s_red[0] = rsqrtf(vv + 1e-6f) * 0.08838834764831845f;
        }
        __syncthreads();
        if (tid < 128) s_q[tid] = qv * s_red[0];
        __syncthreads(); // s_red is reused below; every warp must have read the q norm first

        // k norm for all 3 householder streams
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            float kv = 0.0f;
            if (tid < 128) kv = __bfloat162float(k[(size_t)t * 9216 + h * 384 + hh * 128 + tid]);
            float ksq = warp_sum(kv * kv);
            if (lane == 0) s_red[wid] = ksq;
            __syncthreads();
            if (wid == 0) {
                float vv = (lane < 8) ? s_red[lane] : 0.0f;
                vv = warp_sum(vv);
                if (lane == 0) s_red[0] = rsqrtf(vv + 1e-6f);
            }
            __syncthreads();
            if (tid < 128) s_k[hh][tid] = kv * s_red[0];
            __syncthreads();
        }

        if (tid == 0) {
            float g = a_neg_exp * softplus_f32(__bfloat162float(decay_l[t * 24 + h]) + dtb);
            s_exp_g = expf(g);
        }
        if (tid < 3) {
            float bl = __bfloat162float(beta_l[t * 72 + h * 3 + tid]);
            s_beta[tid] = 1.0f / (1.0f + expf(-bl));
        }
        __syncthreads();

        const float exp_g = s_exp_g;
        const __nv_bfloat16* vt_base = v + (size_t)t * 4608 + h * 192;
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            float kv_part = 0.0f;
            const float* kh = s_k[hh];
            if (hh == 0) {
                #pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    int ki = ki0 + kk;
                    float sv = S_h[ki * 64 + vi] * exp_g;
                    S_h[ki * 64 + vi] = sv;
                    kv_part = fmaf(sv, kh[ki], kv_part);
                }
            } else {
                #pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) {
                    int ki = ki0 + kk;
                    kv_part = fmaf(S_h[ki * 64 + vi], kh[ki], kv_part);
                }
            }
            s_part[part][vi] = kv_part;
            __syncthreads();
            float kv_mem = s_part[0][vi] + s_part[1][vi] + s_part[2][vi] + s_part[3][vi];
            float vt = __bfloat162float(vt_base[hh * 64 + vi]);
            float delta = s_beta[hh] * (vt - kv_mem);
            #pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                int ki = ki0 + kk;
                S_h[ki * 64 + vi] = fmaf(delta, kh[ki], S_h[ki * 64 + vi]);
            }
            __syncthreads();
        }

        float out_part = 0.0f;
        #pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            int ki = ki0 + kk;
            out_part = fmaf(S_h[ki * 64 + vi], s_q[ki], out_part);
        }
        s_part[part][vi] = out_part;
        __syncthreads();
        float y = 0.0f;
        if (part == 0) {
            float out_v = s_part[0][vi] + s_part[1][vi] + s_part[2][vi] + s_part[3][vi];
            y = out_v * silu_f32(__bfloat162float(gate[(size_t)t * 1536 + h * 64 + vi]));
            float ysq = warp_sum(y * y);
            if (lane == 0) s_red[wid] = ysq;
        }
        __syncthreads();
        if (part == 0) {
            float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + eps);
            y_out[(size_t)t * 1536 + h * 64 + vi] = __float2bfloat16_rn(y * inv_rms * on_w);
        }
        __syncthreads();
    }
    for (int i = tid; i < 128 * 64; i += 256) S_h_global[i] = s_state[i];
}

// Warp-per-query dense MQA attention: 8 heads share one SMEM FP8 KV chunk (16 keys).
// Grid: (2 head-groups, T), Block: 256 (8 warps).
__global__ void dsa_mqa_dense_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int pos0
) {
    constexpr int KCHUNK = 16;
    __align__(16) __shared__ uint8_t s_k[KCHUNK * 256];
    __align__(16) __shared__ uint8_t s_v[KCHUNK * 256];
    const int t_q = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 8 + warp;
    const int n_keys = pos0 + t_q + 1;

    const __nv_bfloat16* qp = q + ((size_t)t_q * 16 + h) * 256 + lane * 8;
    uint4 qraw = *reinterpret_cast<const uint4*>(qp);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(q2[i]);
        qv[2 * i] = f.x * 0.0625f;
        qv[2 * i + 1] = f.y * 0.0625f;
    }
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m_max = -FLT_MAX, l_sum = 0.0f;

    for (int k0 = 0; k0 < n_keys; k0 += KCHUNK) {
        const int nk = min(KCHUNK, n_keys - k0);
        const int total_u4 = nk * 16; // 256 bytes = 16 uint4 per key!
        for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
            int key = idx >> 4;
            int c = idx & 15;
            reinterpret_cast<uint4*>(s_k)[key * 16 + c] = reinterpret_cast<const uint4*>(k_cache + (size_t)(k0 + key) * 256)[c];
            reinterpret_cast<uint4*>(s_v)[key * 16 + c] = reinterpret_cast<const uint4*>(v_cache + (size_t)(k0 + key) * 256)[c];
        }
        __syncthreads();
        for (int key = 0; key < nk; ++key) {
            const uint8_t* kp = s_k + key * 256 + lane * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], fp8_e4m3_load(kp[i]), dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float alpha = 0.0f, beta = 0.0f;
            if (lane == 0) {
                float m_new = fmaxf(m_max, dot);
                alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
                beta = expf(dot - m_new);
                l_sum = l_sum * alpha + beta;
                m_max = m_new;
            }
            alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
            beta  = __shfl_sync(0xFFFFFFFFu, beta, 0);
            const uint8_t* vp = s_v + key * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(beta, fp8_e4m3_load(vp[i]), acc[i] * alpha);
        }
        __syncthreads();
    }

    float inv_l = 0.0f;
    if (lane == 0) inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    inv_l = __shfl_sync(0xFFFFFFFFu, inv_l, 0);
    uint4 oraw;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&oraw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) o2[i] = __floats2bfloat162_rn(acc[2 * i] * inv_l, acc[2 * i + 1] * inv_l);
    *reinterpret_cast<uint4*>(out + ((size_t)t_q * 16 + h) * 256 + lane * 8) = oraw;
}

// ============================================================================
// Chunkwise Parallel WY-Representation GDP Prefill (C=16 tokens, N=48 steps)
// ============================================================================
// Workspace layout per (chunk, head):
//   W      : [48, 128] = 6144 floats
//   U      : [48,  64] = 3072 floats
//   G_qk   : [16,  48] =  768 floats
//   K_dec  : [48, 128] = 6144 floats
//   P_step : [48]      =   48 floats (log cumulative decay P_i)
//   P_tok  : [16]      =   16 floats (P_{3t+2})
//   total  = 16192 floats (63.25 KiB) per (chunk, head).
__global__ void __launch_bounds__(256) gdp_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_l,
    const __nv_bfloat16* __restrict__ beta_l,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ wy_ws,
    int T
) {
    constexpr int C = 16;
    constexpr int N = 48;
    const int h = blockIdx.x;
    const int ch = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int t0 = ch * C;
    const int nc = min(C, T - t0);
    const int ns = nc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float* base = wy_ws + ((size_t)ch * 24 + h) * GDP_WY_STRIDE_F32;
    float* o_W     = base;
    float* o_U     = o_W + N * 128;
    float* o_Gqk   = o_U + N * 64;
    float* o_Kdec  = o_Gqk + C * N;
    float* o_P     = o_Kdec + N * 128;
    float* o_Ptok  = o_P + N;

    __shared__ float s_K[N * 128];  // 24 KiB (normalized k)
    __shared__ float s_A[N * N];    //  9 KiB ((I + T)^-1)
    __shared__ float s_P[N];
    __shared__ float s_beta[N];
    __shared__ float s_red[8];

    const float a_neg_exp = -expf(__bfloat162float(A_log[h]));
    const float dtb = __bfloat162float(dt_bias[h]);

    // 1. Compute log-decay prefix P[0..N-1] and beta[0..N-1]
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int t = 0; t < C; ++t) {
            float g = 0.0f;
            if (t < nc) {
                g = a_neg_exp * softplus_f32(__bfloat162float(decay_l[(size_t)(t0 + t) * 24 + h]) + dtb);
            }
            acc_g += g;
            s_P[3 * t + 0] = acc_g;
            s_P[3 * t + 1] = acc_g;
            s_P[3 * t + 2] = acc_g;
            o_P[3 * t + 0] = acc_g;
            o_P[3 * t + 1] = acc_g;
            o_P[3 * t + 2] = acc_g;
            o_Ptok[t] = acc_g;
        }
    }
    if (tid < N) {
        int t = tid / 3, m = tid - t * 3;
        if (t < nc) {
            float bl = __bfloat162float(beta_l[(size_t)(t0 + t) * 72 + h * 3 + m]);
            s_beta[tid] = 1.0f / (1.0f + expf(-bl));
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Load & L2-norm K[0..N-1, 128] into s_K (each warp handles rows i = wid, wid+8, ...)
    for (int i = wid; i < N; i += 8) {
        int t = i / 3, m = i - t * 3;
        float sum_sq = 0.0f;
        float kv[4];
        if (t < nc) {
            const __nv_bfloat16* kp = k + (size_t)(t0 + t) * 9216 + h * 384 + m * 128;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kv[c] = __bfloat162float(kp[lane + c * 32]);
                sum_sq = fmaf(kv[c], kv[c], sum_sq);
            }
            sum_sq = warp_sum(sum_sq);
            float inv = rsqrtf(sum_sq + 1e-6f);
            #pragma unroll
            for (int c = 0; c < 4; ++c) s_K[i * 128 + lane + c * 32] = kv[c] * inv;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) s_K[i * 128 + lane + c * 32] = 0.0f;
        }
    }
    __syncthreads();

    // 3. Build strictly lower triangular T_ij = beta_i * exp(P_i - P_j) * (k_i . k_j)
    //    Store M = I + T in s_A.
    for (int idx = tid; idx < N * N; idx += 256) {
        int i = idx / N, j = idx - i * N;
        if (i == j) {
            s_A[idx] = 1.0f;
        } else if (i > j && i < ns) {
            float dot = 0.0f;
            const float* ki = s_K + i * 128;
            const float* kj = s_K + j * 128;
            #pragma unroll 4
            for (int d = 0; d < 128; ++d) dot = fmaf(ki[d], kj[d], dot);
            s_A[idx] = s_beta[i] * expf(s_P[i] - s_P[j]) * dot;
        } else {
            s_A[idx] = 0.0f;
        }
    }
    __syncthreads();

    // 4. Invert lower-triangular s_A in-place (unit diagonal): for each row i,
    //    A[i, j] = -sum_{m=j..i-1} T[i, m] * A[m, j]  (1..47, 1 thread per col j < i!).
    for (int i = 1; i < ns; ++i) {
        if (tid < i) {
            const int j = tid;
            float sum = 0.0f;
            for (int m = j; m < i; ++m) sum = fmaf(s_A[i * N + m], s_A[m * N + j], sum);
            s_A[i * N + j] = -sum;
        }
        __syncthreads();
    }

    // 5. Write W = A * (diag(beta * exp(P)) * K) and K_dec[j] = exp(P_{ns-1} - P_j) * k_j
    const float P_end = s_P[max(ns - 1, 0)];
    for (int idx = tid; idx < N * 128; idx += 256) {
        int i = idx >> 7, d = idx & 127;
        float wsum = 0.0f;
        if (i < ns) {
            for (int j = 0; j <= i; ++j) {
                float w0 = s_beta[j] * expf(s_P[j]) * s_K[j * 128 + d];
                wsum = fmaf(s_A[i * N + j], w0, wsum);
            }
        }
        o_W[idx] = wsum;
        o_Kdec[idx] = (i < ns) ? (expf(P_end - s_P[i]) * s_K[idx]) : 0.0f;
    }

    // 6. Write U = A * (diag(beta) * V)
    for (int idx = tid; idx < N * 64; idx += 256) {
        int i = idx >> 6, d = idx & 63;
        float usum = 0.0f;
        if (i < ns) {
            for (int j = 0; j <= i; ++j) {
                int tj = j / 3, mj = j - tj * 3;
                float vj = __bfloat162float(v[(size_t)(t0 + tj) * 4608 + h * 192 + mj * 64 + d]);
                usum = fmaf(s_A[i * N + j] * s_beta[j], vj, usum);
            }
        }
        o_U[idx] = usum;
    }

    // 7. Write G_qk[t, j] = 1[j <= 3t+2] * exp(P_{3t+2} - P_j) * (q_norm_t . k_j)
    for (int t = 0; t < C; ++t) {
        float qv = 0.0f;
        if (t < nc && tid < 128) qv = __bfloat162float(q[(size_t)(t0 + t) * 3072 + h * 128 + tid]);
        float qsq = warp_sum(qv * qv);
        if (lane == 0) s_red[wid] = qsq;
        __syncthreads();
        if (wid == 0) {
            float vv = (lane < 8) ? s_red[lane] : 0.0f;
            vv = warp_sum(vv);
            if (lane == 0) s_red[0] = rsqrtf(vv + 1e-6f) * 0.08838834764831845f;
        }
        __syncthreads();
        const float qsc = s_red[0];
        __shared__ float s_q[128];
        if (tid < 128) s_q[tid] = (t < nc) ? (qv * qsc) : 0.0f;
        __syncthreads();
        if (tid < N) {
            int j = tid;
            int bt = 3 * t + 2;
            if (t < nc && j <= bt) {
                float dot = 0.0f;
                const float* kj = s_K + j * 128;
                #pragma unroll 4
                for (int d = 0; d < 128; ++d) dot = fmaf(s_q[d], kj[d], dot);
                o_Gqk[t * N + j] = expf(s_P[bt] - s_P[j]) * dot;
            } else {
                o_Gqk[t * N + j] = 0.0f;
            }
        }
        __syncthreads();
    }
    (void)n_chunks;
}

__global__ void __launch_bounds__(256) gdp_wy_scan_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ o_norm,
    const float* __restrict__ wy_ws,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ y_out,
    float eps, int T
) {
    constexpr int C = 16;
    constexpr int N = 48;
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads = 4 parts x 64 vi
    const int vi = tid & 63;
    const int part = tid >> 6;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ki0 = part * 32;
    const int n_chunks = (T + C - 1) / C;

    float* S_g = state + (size_t)h * (128 * 64);
    __shared__ float s_S[128 * 64];  // 32 KiB
    __shared__ float s_Vt[N * 64];   // 12 KiB
    __shared__ float s_part[4][64];
    __shared__ float s_red[8];
    __shared__ float s_q[128];

    const float on_w = __bfloat162float(o_norm[h * 64 + vi]);
    for (int i = tid; i < 128 * 64; i += 256) s_S[i] = S_g[i];
    __syncthreads();

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * C;
        const int nc = min(C, T - t0);
        const int ns = nc * 3;
        const float* base = wy_ws + ((size_t)ch * 24 + h) * GDP_WY_STRIDE_F32;
        const float* W     = base;
        const float* U     = W + N * 128;
        const float* Gqk   = U + N * 64;
        const float* Kdec  = Gqk + C * N;
        const float* Pstep = Kdec + N * 128;
        const float* Ptok  = Pstep + N;

        // 1. V_tilde[i, vi] = U[i, vi] - sum_k W[i, k] * S[k, vi]
        for (int i = 0; i < ns; ++i) {
            const float* Wi = W + i * 128;
            float acc = 0.0f;
            #pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                int k = ki0 + kk;
                acc = fmaf(Wi[k], s_S[k * 64 + vi], acc);
            }
            s_part[part][vi] = acc;
            __syncthreads();
            if (part == 0) {
                float ws = s_part[0][vi] + s_part[1][vi] + s_part[2][vi] + s_part[3][vi];
                s_Vt[i * 64 + vi] = U[i * 64 + vi] - ws;
            }
            __syncthreads();
        }

        // 2. Output[t, vi] = exp(P_{3t+2}) * (q_norm_t . S[:, vi]) + sum_{j<=3t+2} Gqk[t, j] * Vt[j, vi]
        for (int t = 0; t < nc; ++t) {
            float qv = 0.0f;
            if (tid < 128) qv = __bfloat162float(q[(size_t)(t0 + t) * 3072 + h * 128 + tid]);
            float qsq = warp_sum(qv * qv);
            if (lane == 0) s_red[wid] = qsq;
            __syncthreads();
            if (wid == 0) {
                float vv = (lane < 8) ? s_red[lane] : 0.0f;
                vv = warp_sum(vv);
                if (lane == 0) s_red[0] = rsqrtf(vv + 1e-6f) * 0.08838834764831845f * expf(Ptok[t]);
            }
            __syncthreads();
            if (tid < 128) s_q[tid] = qv * s_red[0];
            __syncthreads();

            float acc = 0.0f;
            #pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                int k = ki0 + kk;
                acc = fmaf(s_q[k], s_S[k * 64 + vi], acc);
            }
            s_part[part][vi] = acc;
            __syncthreads();

            float y = 0.0f;
            if (part == 0) {
                float out_v = s_part[0][vi] + s_part[1][vi] + s_part[2][vi] + s_part[3][vi];
                const int bt = 3 * t + 2;
                const float* gr = Gqk + t * N;
                for (int j = 0; j <= bt; ++j) out_v = fmaf(gr[j], s_Vt[j * 64 + vi], out_v);
                y = out_v * silu_f32(__bfloat162float(gate[(size_t)(t0 + t) * 1536 + h * 64 + vi]));
                float ysq = warp_sum(y * y);
                if (lane == 0) s_red[wid] = ysq;
            }
            __syncthreads();
            if (part == 0) {
                float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + eps);
                y_out[(size_t)(t0 + t) * 1536 + h * 64 + vi] = __float2bfloat16_rn(y * inv_rms * on_w);
            }
            __syncthreads();
        }

        // 3. State update: S[k, vi] = exp(P_{ns-1}) * S[k, vi] + sum_{j<ns} Kdec[j, k] * Vt[j, vi]
        const float gamma = expf(Pstep[max(ns - 1, 0)]);
        for (int kk = 0; kk < 32; ++kk) {
            int k = ki0 + kk;
            float sv = s_S[k * 64 + vi] * gamma;
            for (int j = 0; j < ns; ++j) sv = fmaf(Kdec[j * 128 + k], s_Vt[j * 64 + vi], sv);
            s_S[k * 64 + vi] = sv;
        }
        __syncthreads();
    }

    for (int i = tid; i < 128 * 64; i += 256) S_g[i] = s_S[i];
}

} // namespace

void gdp_dsa_init_tables() {
    float h_lut[256];
    for (int i = 0; i < 256; ++i) h_lut[i] = host_fp8_e4m3fn_to_f32(static_cast<uint8_t>(i));
    cudaMemcpyToSymbol(c_fp8_e4m3_to_f32, h_lut, sizeof(h_lut));
}

void launch_gdp_conv1d_silu_batch(
    const __nv_bfloat16* in, const __nv_bfloat16* weight, float* hist, __nv_bfloat16* out,
    int C, int T, cudaStream_t s
) {
    gdp_conv1d_silu_batch_kernel<<<(C + 255) / 256, 256, 0, s>>>(in, weight, hist, out, C, T);
}

void launch_gdp_conv1d_silu_multi3(
    const __nv_bfloat16* in0, const __nv_bfloat16* w0, float* h0, __nv_bfloat16* out0, int C0,
    const __nv_bfloat16* in1, const __nv_bfloat16* w1, float* h1, __nv_bfloat16* out1, int C1,
    const __nv_bfloat16* in2, const __nv_bfloat16* w2, float* h2, __nv_bfloat16* out2, int C2,
    int T, cudaStream_t s
) {
    const int total = C0 + C1 + C2;
    gdp_conv1d_silu_multi3_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        in0, w0, h0, out0, C0, in1, w1, h1, out1, C1, in2, w2, h2, out2, C2, T);
}

void launch_dsa_kv_append_batch(
    uint8_t* k_cache, uint8_t* v_cache,
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    int pos0, int T, cudaStream_t s
) {
    dsa_kv_append_batch_kernel<<<T, 256, 0, s>>>(k_cache, v_cache, k_new, v_new, pos0);
}

void launch_gdp_recurrent_onorm_batch(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* gate, const __nv_bfloat16* decay_l, const __nv_bfloat16* beta_l,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm,
    float* state, __nv_bfloat16* y_out, float eps, int T, cudaStream_t s
) {
    gdp_recurrent_onorm_batch_v2_kernel<<<24, 256, 0, s>>>(q, k, v, gate, decay_l, beta_l,
        A_log, dt_bias, o_norm, state, y_out, eps, T);
}

void launch_gdp_wy_prefill(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* gate, const __nv_bfloat16* decay_l, const __nv_bfloat16* beta_l,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* o_norm,
    float* state, __nv_bfloat16* y_out, float* wy_ws, float eps, int T, cudaStream_t s
) {
    const int n_chunks = (T + (int)GDP_WY_CHUNK - 1) / (int)GDP_WY_CHUNK;
    dim3 gprep(24, n_chunks);
    gdp_wy_prep_kernel<<<gprep, 256, 0, s>>>(q, k, v, decay_l, beta_l, A_log, dt_bias, wy_ws, T);
    gdp_wy_scan_kernel<<<24, 256, 0, s>>>(q, gate, o_norm, wy_ws, state, y_out, eps, T);
}

void launch_dsa_mqa_dense_batch(
    const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
    __nv_bfloat16* out, int pos0, int T, cudaStream_t s
) {
    if (T >= 8) {
        dim3 grid(2, T);
        dsa_mqa_dense_prefill_kernel<<<grid, 256, 0, s>>>(q, k_cache, v_cache, out, pos0);
    } else {
        dim3 grid(16, T);
        dsa_mqa_dense_batch_kernel<<<grid, 256, 0, s>>>(q, k_cache, v_cache, out, pos0);
    }
}

void launch_dsa_idx_k_norm_append_batch(
    const float* k_raw, const __nv_bfloat16* kn_w, const __nv_bfloat16* kn_b,
    __nv_bfloat16* idx_k_cache, int pos0, int T, float eps, cudaStream_t s
) {
    dsa_idx_k_norm_append_batch_kernel<<<T, 128, 0, s>>>(k_raw, kn_w, kn_b, idx_k_cache, pos0, eps);
}

void launch_dsa_idx_score(
    const __nv_bfloat16* q_idx, const float* w_idx, const __nv_bfloat16* idx_k_cache,
    float* scores, int seq_len, cudaStream_t s
) {
    const int warps = 4;
    dsa_idx_score_kernel<<<(seq_len + warps - 1) / warps, warps * 32, 0, s>>>(q_idx, w_idx, idx_k_cache, scores, seq_len);
}

void launch_dsa_idx_score_batch(
    const __nv_bfloat16* q_idx, const float* w_idx, const __nv_bfloat16* idx_k_cache,
    float* scores, int pos0, int T, int seq_len, cudaStream_t s
) {
    const int warps = 4;
    dim3 grid((seq_len + warps - 1) / warps, T);
    dsa_idx_score_batch_kernel<<<grid, warps * 32, 0, s>>>(q_idx, w_idx, idx_k_cache, scores, pos0, seq_len);
}

void launch_dsa_topk2048_batch(
    const float* scores, int32_t* topk_idx, int pos0, int T, int seq_len, int topk, cudaStream_t s
) {
    if (T <= 0) return;
    dsa_topk2048_batch_kernel<<<T, 256, 0, s>>>(scores, topk_idx, pos0, seq_len, topk);
}

void launch_dsa_mqa_sparse(
    const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const int32_t* topk_idx, __nv_bfloat16* out, int topk, cudaStream_t s
) {
    dsa_mqa_sparse_kernel<<<16, 256, 0, s>>>(q, k_cache, v_cache, topk_idx, out, topk);
}

void launch_dsa_mqa_sparse_prefill(
    const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
    const int32_t* topk_idx, __nv_bfloat16* out, int pos0, int T, int topk, cudaStream_t s
) {
    if (T <= 0) return;
    dim3 grid(2, T);
    dsa_mqa_sparse_prefill_kernel<<<grid, 256, 0, s>>>(q, k_cache, v_cache, topk_idx, out, pos0, topk);
}

} // namespace trex
