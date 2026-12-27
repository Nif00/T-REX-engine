#include "kernels/ncq_ops.cuh"
#include <cfloat>
#include <cmath>

#include "kernels/ptx.cuh"

namespace trex {
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Compute dot product of one DF11 row against SMEM-cached BF16 x[cols]
__device__ __forceinline__ float df11_dot_smem(
    const Df11Weight& w, int row, const __nv_bfloat16* __restrict__ s_x, int lane_id
) {
    const int cols = w.cols;
    const int n_grp128 = cols >> 7;
    const uint32_t* row_a  = w.plane_a + (size_t)row * (cols >> 2);
    const uint32_t* row_e  = w.plane_e + (size_t)row * (n_grp128 * 12);
    const uint8_t*  row_em = w.emax    + (size_t)row * n_grp128;
    const uint2*    x_u2   = reinterpret_cast<const uint2*>(s_x);

    const int bit_start = lane_id * 12;
    const int w0 = bit_start >> 5;
    const int bo = bit_start & 31;
    const int w1 = (w0 < 11) ? (w0 + 1) : 11;

    float acc = 0.0f;
    uint32_t a4 = row_a[lane_id];
    uint32_t my_e = (lane_id < 12) ? row_e[lane_id] : 0u;
    uint32_t em_cur = row_em[0];
    for (int g = 0; g < n_grp128; ++g) {
        uint32_t na4 = 0u, nmy_e = 0u, nem = 0u;
        if (g + 1 < n_grp128) {
            na4   = row_a[(g + 1) * 32 + lane_id];
            nmy_e = (lane_id < 12) ? row_e[(g + 1) * 12 + lane_id] : 0u;
            nem   = row_em[g + 1];
        }
        uint32_t ew0 = __shfl_sync(0xFFFFFFFFu, my_e, w0);
        uint32_t ew1 = __shfl_sync(0xFFFFFFFFu, my_e, w1);
        uint32_t e12 = __funnelshift_r(ew0, ew1, bo) & 0xFFFu;
        uint32_t em_bias = (uint32_t)em_cur - 7u;

        uint2 xv = x_u2[g * 32 + lane_id];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t a0 = (a4 >> (p * 16)) & 0xFFu;
            uint32_t a1 = (a4 >> (p * 16 + 8)) & 0xFFu;
            uint32_t e0 = (e12 >> (p * 6)) & 7u;
            uint32_t e1 = (e12 >> (p * 6 + 3)) & 7u;

            uint32_t m0 = (uint32_t)(-(int32_t)(e0 != 0u));
            uint32_t m1 = (uint32_t)(-(int32_t)(e1 != 0u));
            uint32_t bf0 = ((a0 & 0x80u) << 8) | (((em_bias + e0) & m0) << 7) | (a0 & 0x7Fu);
            uint32_t bf1 = ((a1 & 0x80u) << 8) | (((em_bias + e1) & m1) << 7) | (a1 & 0x7Fu);

            uint32_t packed_bf2 = bf0 | (bf1 << 16);
            __nv_bfloat162 w2 = *reinterpret_cast<__nv_bfloat162*>(&packed_bf2);
            float2 wf = __bfloat1622float2(w2);
            float2 xf = __bfloat1622float2(x2[p]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
        a4 = na4; my_e = nmy_e; em_cur = nem;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
}

template <typename OutT, bool ADD_ADDEND = false>
__global__ void df11_gemv_smem_kernel(
    Df11Weight w,
    const __nv_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    const __nv_bfloat16* __restrict__ addend = nullptr
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const uint4* xg = reinterpret_cast<const uint4*>(x);
    uint4* xs = reinterpret_cast<uint4*>(s_x);
    const int n_u4 = w.cols >> 3;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) xs[i] = xg[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= w.rows) return;

    float acc = df11_dot_smem(w, row, s_x, lane_id);
    if (lane_id == 0) {
        if constexpr (sizeof(OutT) == 2) {
            if constexpr (ADD_ADDEND) {
                float b = __bfloat162float(__float2bfloat16_rn(acc));
                y[row] = __float2bfloat16_rn(b + __bfloat162float(addend[row]));
            } else {
                y[row] = __float2bfloat16_rn(acc);
            }
        } else {
            y[row] = acc;
        }
    }
}

struct MultiDf11Spec6 {
    Df11Weight w[6];
    __nv_bfloat16* y[6];
    int row_end[6];
    int total_rows;
    int cols;
};

__global__ void df11_gemv_multi6_kernel(MultiDf11Spec6 sp, const __nv_bfloat16* __restrict__ x) {
    extern __shared__ __nv_bfloat16 s_x[];
    const uint4* xg = reinterpret_cast<const uint4*>(x);
    uint4* xs = reinterpret_cast<uint4*>(s_x);
    const int n_u4 = sp.cols >> 3;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) xs[i] = xg[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int grow = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (grow >= sp.total_rows) return;

    int k = 0;
    int base = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (grow < sp.row_end[i]) { k = i; break; }
        base = sp.row_end[i];
    }
    const int row = grow - base;
    float acc = df11_dot_smem(sp.w[k], row, s_x, lane_id);
    if (lane_id == 0) sp.y[k][row] = __float2bfloat16_rn(acc);
}

__global__ void df11_gemv_gate_down_kernel(
    Df11Weight w_gate, float* __restrict__ y_gate,
    Df11Weight w_down, __nv_bfloat16* __restrict__ y_down,
    const __nv_bfloat16* __restrict__ x
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const uint4* xg = reinterpret_cast<const uint4*>(x);
    uint4* xs = reinterpret_cast<uint4*>(s_x);
    const int n_u4 = w_gate.cols >> 3;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) xs[i] = xg[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int grow = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (grow < w_gate.rows) {
        float acc = df11_dot_smem(w_gate, grow, s_x, lane_id);
        if (lane_id == 0) y_gate[grow] = acc;
    } else if (grow < w_gate.rows + w_down.rows) {
        int r = grow - w_gate.rows;
        float acc = df11_dot_smem(w_down, r, s_x, lane_id);
        if (lane_id == 0) y_down[r] = __float2bfloat16_rn(acc);
    }
}

__device__ __forceinline__ float int8_dot_row(
    const Int8RowWeight& w, int row, const __nv_bfloat16* __restrict__ x, int lane_id
) {
    const int4* w_row = reinterpret_cast<const int4*>(w.q + (size_t)row * w.cols);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int n16 = w.cols >> 4;
    float acc = 0.0f;
    for (int i = lane_id; i < n16; i += 32) {
        int4 wv = w_row[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        uint4 x0 = x_u4[2 * i + 0];
        uint4 x1 = x_u4[2 * i + 1];
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __bfloat1622float2(xb0[p]);
            acc = fmaf((float)wb[2 * p + 0], xf.x, acc);
            acc = fmaf((float)wb[2 * p + 1], xf.y, acc);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __bfloat1622float2(xb1[p]);
            acc = fmaf((float)wb[8 + 2 * p + 0], xf.x, acc);
            acc = fmaf((float)wb[8 + 2 * p + 1], xf.y, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc * w.scale[row];
}

__device__ __forceinline__ float int8_relu2_bf16_round(float v, float clamp_scale) {
    float vb = __bfloat162float(__float2bfloat16_rn(v));
    if (vb <= 0.0f) return 0.0f;
    float c = __bfloat162float(__float2bfloat16_rn(clamp_scale * tanhf(vb / clamp_scale)));
    return c * c;
}

template <bool RELU2>
__global__ void int8_row_gemv_bf16_kernel(
    Int8RowWeight w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
    float clamp_scale
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= w.rows) return;
    float v = int8_dot_row(w, row, x, lane_id);
    if (lane_id == 0) {
        if constexpr (RELU2) v = int8_relu2_bf16_round(v, clamp_scale);
        y[row] = __float2bfloat16_rn(v);
    }
}

struct MultiI8Spec3 {
    Int8RowWeight w[3];
    __nv_bfloat16* y[3];
    int row_end[3];
    int total_rows;
    int cols;
};

__global__ void int8_gemv_multi3_kernel(MultiI8Spec3 sp, const __nv_bfloat16* __restrict__ x) {
    extern __shared__ __nv_bfloat16 s_x[];
    const uint4* xg = reinterpret_cast<const uint4*>(x);
    uint4* xs = reinterpret_cast<uint4*>(s_x);
    const int n_u4 = sp.cols >> 3;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) xs[i] = xg[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int grow = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (grow >= sp.total_rows) return;

    int k = 0, base = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (grow < sp.row_end[i]) { k = i; break; }
        base = sp.row_end[i];
    }
    const int row = grow - base;
    float v = int8_dot_row(sp.w[k], row, s_x, lane_id);
    if (lane_id == 0) sp.y[k][row] = __float2bfloat16_rn(v);
}

// ============================================================================
// Batched DF11 GEMM (any T): 8 warps/block each own one output row; x is staged
// in a double-buffered SMEM tile shared by all 8 warps (cuts x L1/L2 traffic 8x).
// ============================================================================
template <bool FULL, typename OutT>
__device__ __forceinline__ void df11_gemm_tile_smem(
    const Df11Weight& w,
    const __nv_bfloat16* __restrict__ x, // [T, cols]
    OutT* __restrict__ y,                // [T, rows]
    int tb, int nt, int row, bool active,
    int lane_id, int tid, int cols, int n_grp128,
    const uint32_t* __restrict__ row_a,
    const uint32_t* __restrict__ row_e,
    const uint8_t*  __restrict__ row_em,
    uint2* s_x // [2][16][32]
) {
    constexpr int NT = 16;
    const int tok = tid >> 4;   // 0..15
    const int ch  = tid & 15;   // 0..15 (16 uint4 per token = 128 bf16)
    const int bit_start = lane_id * 12;
    const int w0 = bit_start >> 5;
    const int bo = bit_start & 31;
    const int w1 = (w0 < 11) ? (w0 + 1) : 11;

    auto load_x_u4 = [&](int g) -> uint4 {
        if (FULL || tok < nt) {
            const __nv_bfloat16* p = x + (size_t)(tb + tok) * cols + (size_t)g * 128;
            return reinterpret_cast<const uint4*>(p)[ch];
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x_u4 = [&](int buf, uint4 v) {
        uint2* dst = s_x + ((buf * NT + tok) * 32 + ch * 2);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    };

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    uint32_t a4 = 0u, my_e = 0u, em_cur = 0u;
    if (active) {
        a4 = row_a[lane_id];
        my_e = (lane_id < 12) ? row_e[lane_id] : 0u;
        em_cur = row_em[0];
    }
    __syncthreads();
    store_x_u4(0, load_x_u4(0));
    __syncthreads();
    int buf = 0;

    for (int g = 0; g < n_grp128; ++g) {
        uint4 nxt = (g + 1 < n_grp128) ? load_x_u4(g + 1) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t na4 = 0u, nmy_e = 0u, nem = 0u;
        if (active && g + 1 < n_grp128) {
            na4   = row_a[(g + 1) * 32 + lane_id];
            nmy_e = (lane_id < 12) ? row_e[(g + 1) * 12 + lane_id] : 0u;
            nem   = row_em[g + 1];
        }

        float wf[4];
        if (active) {
            uint32_t ew0 = __shfl_sync(0xFFFFFFFFu, my_e, w0);
            uint32_t ew1 = __shfl_sync(0xFFFFFFFFu, my_e, w1);
            uint32_t e12 = __funnelshift_r(ew0, ew1, bo) & 0xFFFu;
            uint32_t em_bias = (uint32_t)em_cur - 7u;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t a0 = (a4 >> (p * 16)) & 0xFFu;
                uint32_t a1 = (a4 >> (p * 16 + 8)) & 0xFFu;
                uint32_t e0 = (e12 >> (p * 6)) & 7u;
                uint32_t e1 = (e12 >> (p * 6 + 3)) & 7u;
                uint32_t m0 = (uint32_t)(-(int32_t)(e0 != 0u));
                uint32_t m1 = (uint32_t)(-(int32_t)(e1 != 0u));
                uint32_t bf0 = ((a0 & 0x80u) << 8) | (((em_bias + e0) & m0) << 7) | (a0 & 0x7Fu);
                uint32_t bf1 = ((a1 & 0x80u) << 8) | (((em_bias + e1) & m1) << 7) | (a1 & 0x7Fu);
                uint32_t packed_bf2 = bf0 | (bf1 << 16);
                __nv_bfloat162 w2 = *reinterpret_cast<__nv_bfloat162*>(&packed_bf2);
                float2 pair = __bfloat1622float2(w2);
                wf[2 * p + 0] = pair.x;
                wf[2 * p + 1] = pair.y;
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (FULL || t < nt) {
                    uint2 xv = s_x[(buf * NT + t) * 32 + lane_id];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf0 = __bfloat1622float2(x2[0]);
                    float2 xf1 = __bfloat1622float2(x2[1]);
                    acc[t] = fmaf(wf[0], xf0.x, acc[t]);
                    acc[t] = fmaf(wf[1], xf0.y, acc[t]);
                    acc[t] = fmaf(wf[2], xf1.x, acc[t]);
                    acc[t] = fmaf(wf[3], xf1.y, acc[t]);
                }
            }
        }
        a4 = na4; my_e = nmy_e; em_cur = nem;
        if (g + 1 < n_grp128) {
            store_x_u4(buf ^ 1, nxt);
            __syncthreads();
            buf ^= 1;
        }
    }

    if (active) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (FULL || t < nt) {
                float v = acc[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane_id == 0) {
                    if constexpr (sizeof(OutT) == 2) y[(size_t)(tb + t) * w.rows + row] = __float2bfloat16_rn(v);
                    else                             y[(size_t)(tb + t) * w.rows + row] = v;
                }
            }
        }
    }
}

template <typename OutT>
__global__ void df11_gemm_batch_kernel(
    Df11Weight w,
    const __nv_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    int T
) {
    alignas(16) __shared__ uint2 s_x[2 * 16 * 32];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 8 + warp_id;
    const bool active = (row < w.rows);

    const int cols = w.cols;
    const int n_grp128 = cols >> 7;
    const uint32_t* row_a = nullptr;
    const uint32_t* row_e = nullptr;
    const uint8_t*  row_em = nullptr;
    if (active) {
        row_a  = w.plane_a + (size_t)row * (cols >> 2);
        row_e  = w.plane_e + (size_t)row * (n_grp128 * 12);
        row_em = w.emax    + (size_t)row * n_grp128;
    }

    const int nfull = T >> 4;
    for (int ti = 0; ti < nfull; ++ti) {
        df11_gemm_tile_smem<true, OutT>(w, x, y, ti * 16, 16, row, active, lane_id, tid,
            cols, n_grp128, row_a, row_e, row_em, s_x);
    }
    const int rem = T & 15;
    if (rem) {
        df11_gemm_tile_smem<false, OutT>(w, x, y, nfull * 16, rem, row, active, lane_id, tid,
            cols, n_grp128, row_a, row_e, row_em, s_x);
    }
}

// ============================================================================
// Batched INT8-row GEMM (any T): 8 warps/block each own one row; x tile (16
// tokens x 512 cols = 16 KiB) staged in SMEM and shared by all 8 warps.
// ============================================================================
template <bool FULL, bool RELU2>
__device__ __forceinline__ void int8_gemm_tile_smem(
    const Int8RowWeight& w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int tb, int nt, int row, bool active,
    int lane_id, int tid, int cols, int n16, float sc,
    const int4* __restrict__ w_row,
    uint4* s_x, float clamp_scale // [16][64]
) {
    constexpr int NT = 16;
    const int nchunks = n16 >> 5; // 32 lanes * 16 cols = 512 cols/chunk

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    int4 wv_cur = make_int4(0, 0, 0, 0);
    if (active) wv_cur = w_row[lane_id];

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        int4 wv_nxt = make_int4(0, 0, 0, 0);
        if (active && chunk + 1 < nchunks) wv_nxt = w_row[(chunk + 1) * 32 + lane_id];
        // Cooperative load: 16 tokens x 64 uint4 = 1024 uint4; 256 threads x 4.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tid + j * 256;
            const int tok = idx >> 6;
            const int c   = idx & 63;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (FULL || tok < nt) {
                const __nv_bfloat16* p = x + (size_t)(tb + tok) * cols + (size_t)chunk * 512;
                v = reinterpret_cast<const uint4*>(p)[c];
            }
            s_x[tok * 64 + c] = v;
        }
        float wf[16];
        if (active) {
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wv_cur);
            #pragma unroll
            for (int j = 0; j < 16; ++j) wf[j] = (float)wb[j];
        }
        __syncthreads();
        if (active) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (FULL || t < nt) {
                    uint4 x0 = s_x[t * 64 + 2 * lane_id + 0];
                    uint4 x1 = s_x[t * 64 + 2 * lane_id + 1];
                    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xb0[p]);
                        acc[t] = fmaf(wf[2 * p + 0], xf.x, acc[t]);
                        acc[t] = fmaf(wf[2 * p + 1], xf.y, acc[t]);
                    }
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xb1[p]);
                    acc[t] = fmaf(wf[8 + 2 * p + 0], xf.x, acc[t]);
                    acc[t] = fmaf(wf[8 + 2 * p + 1], xf.y, acc[t]);
                    }
                }
            }
        }
        __syncthreads();
        wv_cur = wv_nxt;
    }

    if (active) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (FULL || t < nt) {
                float v = acc[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane_id == 0) {
                    float out = v * sc;
                    if constexpr (RELU2) out = int8_relu2_bf16_round(out, clamp_scale);
                    y[(size_t)(tb + t) * w.rows + row] = __float2bfloat16_rn(out);
                }
            }
        }
    }
}

template <bool RELU2>
__global__ void int8_gemm_batch_bf16_kernel(
    Int8RowWeight w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int T, float clamp_scale
) {
    alignas(16) __shared__ uint4 s_x[16 * 64];
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 8 + warp_id;
    const bool active = (row < w.rows);

    const int cols = w.cols;
    const int n16 = cols >> 4;
    const float sc = active ? w.scale[row] : 0.0f;
    const int4* w_row = active ? reinterpret_cast<const int4*>(w.q + (size_t)row * cols) : nullptr;

    const int nfull = T >> 4;
    for (int ti = 0; ti < nfull; ++ti) {
        int8_gemm_tile_smem<true, RELU2>(w, x, y, ti * 16, 16, row, active, lane_id, tid, cols, n16, sc, w_row, s_x, clamp_scale);
    }
    const int rem = T & 15;
    if (rem) {
        int8_gemm_tile_smem<false, RELU2>(w, x, y, nfull * 16, rem, row, active, lane_id, tid, cols, n16, sc, w_row, s_x, clamp_scale);
    }
}

template <typename OutT>
__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    OutT* __restrict__ y,
    int rows, int cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= rows) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w + (size_t)row * cols);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    const int n_u4 = cols >> 3;
    float acc = 0.0f;
    for (int i = lane_id; i < n_u4; i += 32) {
        uint4 wv = w_row[i];
        uint4 xv = x_vec[i];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(w2[k]);
            float2 xf = __bfloat1622float2(x2[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane_id == 0) {
        if constexpr (sizeof(OutT) == 2) y[row] = __float2bfloat16_rn(acc);
        else                             y[row] = acc;
    }
}

__global__ void wide_init_batch_kernel(__nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ emb, int dim) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    __nv_bfloat16 v = emb[(size_t)t * dim + i];
    __nv_bfloat16* st = streams + (size_t)t * (3 * dim);
    st[i]           = v;
    st[dim + i]     = v;
    st[2 * dim + i] = v;
}

__global__ void wide_read_rmsnorm_batch_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int dim, float eps
) {
    const int t = blockIdx.x;
    const __nv_bfloat16* st = streams + (size_t)t * (3 * dim);
    __nv_bfloat16* dst = out + (size_t)t * dim;

    __shared__ float s_buf[3072];
    __shared__ float s_red[8];
    const float f0 = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(__bfloat162float(read_logit[0]))));
    const float f1 = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(__bfloat162float(read_logit[1]))));
    const float f2 = __bfloat162float(__float2bfloat16_rn(fast_sigmoid(__bfloat162float(read_logit[2]))));

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float mix = f0 * __bfloat162float(st[i]) +
                    f1 * __bfloat162float(st[dim + i]) +
                    f2 * __bfloat162float(st[2 * dim + i]);
        mix = __bfloat162float(__float2bfloat16_rn(mix));
        s_buf[i] = mix;
        sum_sq = fmaf(mix, mix, sum_sq);
    }
    sum_sq = warp_sum_f32(sum_sq);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum_f32(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(s_buf[i] * inv_rms * __bfloat162float(norm_w[i]));
    }
}

__global__ void wide_write_batch_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int dim, float max_forget
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    __nv_bfloat16* st = streams + (size_t)t * (3 * dim);
    float u = __bfloat162float(update[(size_t)t * dim + i]);
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float w = 2.0f * fast_sigmoid(__bfloat162float(write_logit[s]));
        float r = 1.0f - max_forget * fast_sigmoid(-__bfloat162float(retention_logit[s]));
        float prev = __bfloat162float(st[s * dim + i]);
        st[s * dim + i] = __float2bfloat16_rn(prev * r + u * w);
    }
}

__global__ void clamped_relu2_bf16_kernel(__nv_bfloat16* __restrict__ x, int n, float clamp_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    if (v <= 0.0f) {
        x[i] = __float2bfloat16_rn(0.0f);
    } else {
        float c = __bfloat162float(__float2bfloat16_rn(clamp_scale * tanhf(v / clamp_scale)));
        x[i] = __float2bfloat16_rn(c * c);
    }
}

__global__ void vec_add_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ addend, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(addend[i]));
}

__global__ void quantize_x_i8_768_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float*  __restrict__ x_scale
) {
    const int t = blockIdx.x;
    const __nv_bfloat16* xt = x + (size_t)t * 768;
    int8_t* ot = x_i8 + (size_t)t * 768;

    __shared__ float s_max[8];
    float v[3];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx = k * 256 + threadIdx.x;
        v[k] = __bfloat162float(xt[idx]);
        amax = fmaxf(amax, fabsf(v[k]));
    }
    amax = warp_max_f32(amax);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) s_max[0] = fmaxf(m, 1e-12f);
    }
    __syncthreads();
    const float gmax = s_max[0];
    if (threadIdx.x == 0) x_scale[t] = gmax / 127.0f;
    const float inv_sc = 127.0f / gmax;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx = k * 256 + threadIdx.x;
        ot[idx] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v[k] * inv_sc))));
    }
}

__global__ void layernorm_f32_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int n, float eps
) {
    const int t = blockIdx.x;
    const __nv_bfloat16* xt = x + (size_t)t * n;
    __nv_bfloat16* ot = out + (size_t)t * n;
    __shared__ float s_red[8];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __bfloat162float(xt[i]);
    sum = warp_sum_f32(sum);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum_f32(v);
        if (lane == 0) s_red[0] = v / (float)n;
    }
    __syncthreads();
    const float mean = s_red[0];
    __syncthreads(); // s_red is reused below

    float var = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float d = __bfloat162float(xt[i]) - mean;
        var = fmaf(d, d, var);
    }
    var = warp_sum_f32(var);
    if (lane == 0) s_red[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum_f32(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    const float inv_std = s_red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float xn = (__bfloat162float(xt[i]) - mean) * inv_std;
        ot[i] = __float2bfloat16_rn(xn * __bfloat162float(w[i]) + __bfloat162float(b[i]));
    }
}

__global__ void argmax_stage1_kernel(
    const float* __restrict__ x, int n,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx
) {
    __shared__ float s_val[8];
    __shared__ int   s_idx[8];
    float bv = -FLT_MAX;
    int   bi = 0;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n; i += stride) {
        float v = x[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int   pi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        bi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   pi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (lane == 0) { part_val[blockIdx.x] = bv; part_idx[blockIdx.x] = bi; }
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int n_parts, int32_t* __restrict__ out_idx
) {
    __shared__ float s_val[8];
    __shared__ int   s_idx[8];
    float bv = -FLT_MAX;
    int   bi = 0;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) {
        float v = part_val[i];
        int   id = part_idx[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int   pi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        bi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   pi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (lane == 0) *out_idx = bi;
    }
}

__device__ __forceinline__ void tc_mma_bf16_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    ptx::mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

// Multi-stage cp.async tile loader helpers for the M64 x N64 x K32 prefill
// GEMMs below (cp.async 16B chunks land directly in the padded SMEM layout).
static constexpr int TC_STAGES = 3;

__device__ __forceinline__ void tc_async_bf16_a(
    const __nv_bfloat16* __restrict__ w, int rows, int cols, int row0, int k0,
    int tid, __nv_bfloat16* dstA
) {
    #pragma unroll
    for (int p2 = 0; p2 < 2; ++p2) {
        const int idx = tid + p2 * 128;
        const int row = idx >> 2;
        const int ch = idx & 3;
        const int grow = row0 + row;
        const bool pred = (grow < rows) && (k0 + ch * 8 < cols);
        ptx::cp_async16(&dstA[row * 40 + ch * 8], w + (size_t)grow * cols + k0 + ch * 8, pred);
    }
}

template <int NTOK>
__device__ __forceinline__ void tc_async_bf16_b(
    const __nv_bfloat16* __restrict__ x, int T, int cols, int t0, int k0,
    int tid, __nv_bfloat16* dstB
) {
    #pragma unroll
    for (int p2 = 0; p2 < (NTOK * 4 + 127) / 128; ++p2) {
        const int idx = tid + p2 * 128;
        if (idx < NTOK * 4) {
            const int tok = idx >> 2;
            const int ch = idx & 3;
            const bool pred = (t0 + tok < T) && (k0 + ch * 8 < cols);
            ptx::cp_async16(&dstB[tok * 40 + ch * 8], x + (size_t)(t0 + tok) * cols + k0 + ch * 8, pred);
        }
    }
}

// Raw DF11 A tile -> padded bf16 SMEM (row stride 40 bf16), decoded from the
// staged plane_a bytes (rawA) and the two 3-bit plane_e words (rawE).
__device__ __forceinline__ void tc_prepare_df11_a(
    const Df11Weight& w, int row0, int k0, int tid,
    const uint8_t* rawA, const uint32_t* rawE, int cols, int n_grp128,
    __nv_bfloat16* sA
) {
    const int row = tid >> 1;
    const int half = tid & 1;
    const int grow = row0 + row;
    const int basecol = k0 + half * 16;
    uint32_t outw[8];
    if (grow < w.rows) {
        const int grp = basecol >> 7;
        const int local = basecol - grp * 128;
        const uint32_t* aw = reinterpret_cast<const uint32_t*>(rawA + row * 32 + half * 16);
        const uint32_t wa = rawE[tid * 2 + 0];
        const uint32_t wb = rawE[tid * 2 + 1];
        const uint64_t win = (uint64_t)wa | ((uint64_t)wb << 32);
        const int bit0 = local * 3;
        const int bo = bit0 & 31;
        const uint32_t em_bias = (uint32_t)w.emax[(size_t)grow * n_grp128 + grp] - 7u;
        uint16_t bits[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t a8 = (aw[j >> 2] >> ((j & 3) * 8)) & 0xFFu;
            const uint32_t e3 = (uint32_t)((win >> (bo + 3 * j)) & 7ull);
            const uint32_t m = (uint32_t)(-(int32_t)(e3 != 0u));
            const uint32_t e = (em_bias + e3) & m;
            bits[j] = (uint16_t)(((a8 & 0x80u) << 8) | (e << 7) | (a8 & 0x7Fu));
        }
        #pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) outw[p2] = (uint32_t)bits[2 * p2] | ((uint32_t)bits[2 * p2 + 1] << 16);
    } else {
        #pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) outw[p2] = 0u;
    }
    uint4* dst = reinterpret_cast<uint4*>(&sA[row * 40 + half * 16]);
    dst[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    dst[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
}

// Raw INT8 A tile (row-major [64][32] int8) -> padded bf16 SMEM.
__device__ __forceinline__ void tc_prepare_int8_a(
    const uint8_t* rawA, int tid, __nv_bfloat16* sA
) {
    const int row = tid >> 1;
    const int half = tid & 1;
    const uint32_t* q = reinterpret_cast<const uint32_t*>(rawA + row * 32 + half * 16);
    const int8_t* b = reinterpret_cast<const int8_t*>(q);
    uint32_t outw[8];
    #pragma unroll
    for (int p2 = 0; p2 < 8; ++p2) {
        __nv_bfloat162 pair = __floats2bfloat162_rn((float)b[2 * p2], (float)b[2 * p2 + 1]);
        outw[p2] = *reinterpret_cast<const uint32_t*>(&pair);
    }
    uint4* dst = reinterpret_cast<uint4*>(&sA[row * 40 + half * 16]);
    dst[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    dst[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
}


template <typename OutT, int NTILES>
__global__ void __launch_bounds__(128) tc_df11_gemm_kernel(
    Df11Weight w, const __nv_bfloat16* __restrict__ x, OutT* __restrict__ y, int T
) {
    constexpr int NTOK = NTILES * 8;
    __shared__ __align__(16) __nv_bfloat16 sA[64 * 40];
    __shared__ __align__(16) __nv_bfloat16 sB[TC_STAGES][NTOK * 40];
    __shared__ __align__(16) uint8_t rawA[TC_STAGES][64 * 32];
    __shared__ __align__(16) uint32_t rawE[TC_STAGES][128 * 2];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int row0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * NTOK;
    const int cols = w.cols;
    const int n_grp128 = cols >> 7;
    const int n_tiles = cols / 32;

    float c[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;
    }

    const int lrow = tid >> 1;
    const int lhalf = tid & 1;
    const int lgrow = row0 + lrow;
    auto issue_df11 = [&](int k0i, int st) {
        if (lgrow < w.rows) {
            const int basecol = k0i + lhalf * 16;
            const int grp = basecol >> 7;
            const int local = basecol - grp * 128;
            const int wi0 = (local * 3) >> 5;
            const uint8_t* pa = reinterpret_cast<const uint8_t*>(w.plane_a) + (size_t)lgrow * cols + basecol;
            const uint32_t* pe = w.plane_e + ((size_t)lgrow * n_grp128 + grp) * 12 + wi0;
            ptx::cp_async16(&rawA[st][lrow * 32 + lhalf * 16], pa, true);
            ptx::cp_async4(&rawE[st][tid * 2 + 0], pe + 0, true);
            ptx::cp_async4(&rawE[st][tid * 2 + 1], pe + 1, true);
        }
        tc_async_bf16_b<NTOK>(x, T, cols, t0, k0i, tid, sB[st]);
    };

    #pragma unroll
    for (int s = 0; s < TC_STAGES - 1; ++s) {
        if (s < n_tiles) issue_df11(s * 32, s);
        ptx::cp_async_commit();
    }

    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    for (int kt = 0; kt < n_tiles; ++kt) {
        ptx::cp_async_wait<TC_STAGES - 2>();
        __syncthreads();
        const int np = kt + TC_STAGES - 1;
        if (np < n_tiles) issue_df11(np * 32, np % TC_STAGES);
        ptx::cp_async_commit();
        const int st = kt % TC_STAGES;
        tc_prepare_df11_a(w, row0, kt * 32, tid, rawA[st], rawE[st], cols, n_grp128, sA);
        __syncthreads();
        const __nv_bfloat16* sBc = sB[st];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16 + 2 * tig;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0 * 40 + kk]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1 * 40 + kk]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0 * 40 + kk + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1 * 40 + kk + 8]);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sBc[tok * 40 + kk]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sBc[tok * 40 + kk + 8]);
                tc_mma_bf16_m16n8k16(c[nt][0], c[nt][1], c[nt][2], c[nt][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
    }
    ptx::cp_async_wait_all();
    __syncthreads();

    const int gr0 = row0 + warp * 16 + gid;
    const int gr1 = gr0 + 8;
    const int rows = w.rows;
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int tok0 = t0 + nt * 8 + 2 * tig;
        const int tok1 = tok0 + 1;
        auto store = [&](int tok, int r, float v) {
            if (tok < T && r < rows) {
                if constexpr (sizeof(OutT) == 2) y[(size_t)tok * rows + r] = __float2bfloat16_rn(v);
                else                             y[(size_t)tok * rows + r] = v;
            }
        };
        store(tok0, gr0, c[nt][0]);
        store(tok1, gr0, c[nt][1]);
        store(tok0, gr1, c[nt][2]);
        store(tok1, gr1, c[nt][3]);
    }
}


template <bool RELU2, int NTILES>
__global__ void __launch_bounds__(128) tc_int8_gemm_kernel(
    Int8RowWeight w, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y, int T, float clamp_scale
) {
    constexpr int NTOK = NTILES * 8;
    __shared__ __align__(16) __nv_bfloat16 sA[64 * 40];
    __shared__ __align__(16) __nv_bfloat16 sB[TC_STAGES][NTOK * 40];
    __shared__ __align__(16) uint8_t rawA[TC_STAGES][64 * 32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int row0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * NTOK;
    const int cols = w.cols;
    const int n_tiles = cols / 32;

    float c[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;
    }

    const int lrow = tid >> 1;
    const int lhalf = tid & 1;
    const int lgrow = row0 + lrow;
    auto issue_int8 = [&](int k0i, int st) {
        const bool pred = (lgrow < w.rows);
        ptx::cp_async16(&rawA[st][lrow * 32 + lhalf * 16],
                        w.q + (size_t)lgrow * cols + k0i + lhalf * 16, pred);
        tc_async_bf16_b<NTOK>(x, T, cols, t0, k0i, tid, sB[st]);
    };

    #pragma unroll
    for (int s = 0; s < TC_STAGES - 1; ++s) {
        if (s < n_tiles) issue_int8(s * 32, s);
        ptx::cp_async_commit();
    }

    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    for (int kt = 0; kt < n_tiles; ++kt) {
        ptx::cp_async_wait<TC_STAGES - 2>();
        __syncthreads();
        const int np = kt + TC_STAGES - 1;
        if (np < n_tiles) issue_int8(np * 32, np % TC_STAGES);
        ptx::cp_async_commit();
        const int st = kt % TC_STAGES;
        tc_prepare_int8_a(rawA[st], tid, sA);
        __syncthreads();
        const __nv_bfloat16* sBc = sB[st];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16 + 2 * tig;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0 * 40 + kk]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1 * 40 + kk]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0 * 40 + kk + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1 * 40 + kk + 8]);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sBc[tok * 40 + kk]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sBc[tok * 40 + kk + 8]);
                tc_mma_bf16_m16n8k16(c[nt][0], c[nt][1], c[nt][2], c[nt][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
    }
    ptx::cp_async_wait_all();
    __syncthreads();

    const int gr0 = row0 + warp * 16 + gid;
    const int gr1 = gr0 + 8;
    const int rows = w.rows;
    const float sc0 = (gr0 < rows) ? w.scale[gr0] : 0.0f;
    const float sc1 = (gr1 < rows) ? w.scale[gr1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int tok0 = t0 + nt * 8 + 2 * tig;
        const int tok1 = tok0 + 1;
        auto store = [&](int tok, int r, float v, float sc) {
            if (tok < T && r < rows) {
                float out = v * sc;
                if constexpr (RELU2) out = int8_relu2_bf16_round(out, clamp_scale);
                y[(size_t)tok * rows + r] = __float2bfloat16_rn(out);
            }
        };
        store(tok0, gr0, c[nt][0], sc0);
        store(tok1, gr0, c[nt][1], sc0);
        store(tok0, gr1, c[nt][2], sc1);
        store(tok1, gr1, c[nt][3], sc1);
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128) tc_bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    OutT* __restrict__ y, int rows, int cols, int T
) {
    constexpr int NTILES = 8;
    constexpr int NTOK = 64;
    __shared__ __align__(16) __nv_bfloat16 sA[TC_STAGES][64 * 40];
    __shared__ __align__(16) __nv_bfloat16 sB[TC_STAGES][NTOK * 40];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int row0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * NTOK;
    const int n_tiles = cols / 32;

    float c[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;

    auto issue_bf16 = [&](int k0i, int st) {
        tc_async_bf16_a(w, rows, cols, row0, k0i, tid, sA[st]);
        tc_async_bf16_b<NTOK>(x, T, cols, t0, k0i, tid, sB[st]);
    };

    #pragma unroll
    for (int s = 0; s < TC_STAGES - 1; ++s) {
        if (s < n_tiles) issue_bf16(s * 32, s);
        ptx::cp_async_commit();
    }

    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    for (int kt = 0; kt < n_tiles; ++kt) {
        ptx::cp_async_wait<TC_STAGES - 2>();
        __syncthreads();
        const int np = kt + TC_STAGES - 1;
        if (np < n_tiles) issue_bf16(np * 32, np % TC_STAGES);
        ptx::cp_async_commit();
        const int st = kt % TC_STAGES;
        const __nv_bfloat16* sAc = sA[st];
        const __nv_bfloat16* sBc = sB[st];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16 + 2 * tig;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sAc[r0 * 40 + kk]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sAc[r1 * 40 + kk]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sAc[r0 * 40 + kk + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sAc[r1 * 40 + kk + 8]);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sBc[tok * 40 + kk]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sBc[tok * 40 + kk + 8]);
                tc_mma_bf16_m16n8k16(c[nt][0], c[nt][1], c[nt][2], c[nt][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
    }
    ptx::cp_async_wait_all();
    __syncthreads();

    const int gr0 = row0 + warp * 16 + gid;
    const int gr1 = gr0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int tok0 = t0 + nt * 8 + 2 * tig;
        const int tok1 = tok0 + 1;
        auto store = [&](int tok, int r, float v) {
            if (tok < T && r < rows) {
                if constexpr (sizeof(OutT) == 2) y[(size_t)tok * rows + r] = __float2bfloat16_rn(v);
                else                             y[(size_t)tok * rows + r] = v;
            }
        };
        store(tok0, gr0, c[nt][0]);
        store(tok1, gr0, c[nt][1]);
        store(tok0, gr1, c[nt][2]);
        store(tok1, gr1, c[nt][3]);
    }
}

} // namespace

void launch_df11_gemv_bf16(const Df11Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, cudaStream_t s) {
    constexpr int WPB = 8;
    const int grid = (w.rows + WPB - 1) / WPB;
    const size_t smem = (size_t)w.cols * sizeof(__nv_bfloat16);
    df11_gemv_smem_kernel<__nv_bfloat16><<<grid, WPB * 32, smem, s>>>(w, x, y);
}

void launch_df11_gemv_bf16_add(const Df11Weight& w, const __nv_bfloat16* x, const __nv_bfloat16* addend, __nv_bfloat16* y, cudaStream_t s) {
    constexpr int WPB = 8;
    const int grid = (w.rows + WPB - 1) / WPB;
    const size_t smem = (size_t)w.cols * sizeof(__nv_bfloat16);
    df11_gemv_smem_kernel<__nv_bfloat16, true><<<grid, WPB * 32, smem, s>>>(w, x, y, addend);
}

void launch_df11_gemv_f32(const Df11Weight& w, const __nv_bfloat16* x, float* y, cudaStream_t s) {
    constexpr int WPB = 8;
    const int grid = (w.rows + WPB - 1) / WPB;
    const size_t smem = (size_t)w.cols * sizeof(__nv_bfloat16);
    df11_gemv_smem_kernel<float><<<grid, WPB * 32, smem, s>>>(w, x, y);
}

void launch_df11_gemv_multi2_bf16(
    const Df11Weight& w0, __nv_bfloat16* y0,
    const Df11Weight& w1, __nv_bfloat16* y1,
    const __nv_bfloat16* x, cudaStream_t s
) {
    MultiDf11Spec6 sp;
    sp.w[0] = w0; sp.y[0] = y0; sp.row_end[0] = w0.rows;
    sp.w[1] = w1; sp.y[1] = y1; sp.row_end[1] = sp.row_end[0] + w1.rows;
    for (int i = 2; i < 6; ++i) sp.row_end[i] = sp.row_end[1];
    sp.total_rows = sp.row_end[1];
    sp.cols = w0.cols;
    constexpr int WPB = 8;
    const int grid = (sp.total_rows + WPB - 1) / WPB;
    df11_gemv_multi6_kernel<<<grid, WPB * 32, (size_t)sp.cols * sizeof(__nv_bfloat16), s>>>(sp, x);
}

void launch_df11_gemv_multi6_bf16(
    const Df11Weight& w0, __nv_bfloat16* y0,
    const Df11Weight& w1, __nv_bfloat16* y1,
    const Df11Weight& w2, __nv_bfloat16* y2,
    const Df11Weight& w3, __nv_bfloat16* y3,
    const Df11Weight& w4, __nv_bfloat16* y4,
    const Df11Weight& w5, __nv_bfloat16* y5,
    const __nv_bfloat16* x, cudaStream_t s
) {
    MultiDf11Spec6 sp;
    sp.w[0] = w0; sp.y[0] = y0; sp.row_end[0] = w0.rows;
    sp.w[1] = w1; sp.y[1] = y1; sp.row_end[1] = sp.row_end[0] + w1.rows;
    sp.w[2] = w2; sp.y[2] = y2; sp.row_end[2] = sp.row_end[1] + w2.rows;
    sp.w[3] = w3; sp.y[3] = y3; sp.row_end[3] = sp.row_end[2] + w3.rows;
    sp.w[4] = w4; sp.y[4] = y4; sp.row_end[4] = sp.row_end[3] + w4.rows;
    sp.w[5] = w5; sp.y[5] = y5; sp.row_end[5] = sp.row_end[4] + w5.rows;
    sp.total_rows = sp.row_end[5];
    sp.cols = w0.cols;
    constexpr int WPB = 8;
    const int grid = (sp.total_rows + WPB - 1) / WPB;
    df11_gemv_multi6_kernel<<<grid, WPB * 32, (size_t)sp.cols * sizeof(__nv_bfloat16), s>>>(sp, x);
}

void launch_df11_gemv_gate_down(
    const Df11Weight& w_gate, float* y_gate,
    const Df11Weight& w_down, __nv_bfloat16* y_down,
    const __nv_bfloat16* x, cudaStream_t s
) {
    constexpr int WPB = 8;
    const int total = w_gate.rows + w_down.rows;
    const int grid = (total + WPB - 1) / WPB;
    df11_gemv_gate_down_kernel<<<grid, WPB * 32, (size_t)w_gate.cols * sizeof(__nv_bfloat16), s>>>(w_gate, y_gate, w_down, y_down, x);
}

void launch_int8_gemv_bf16(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, cudaStream_t s) {
    constexpr int WPB = 4;
    int8_row_gemv_bf16_kernel<false><<<(w.rows + WPB - 1) / WPB, WPB * 32, 0, s>>>(w, x, y, 0.0f);
}


void launch_int8_gemv_bf16_relu2(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, float clamp_scale, cudaStream_t s) {
    constexpr int WPB = 4;
    int8_row_gemv_bf16_kernel<true><<<(w.rows + WPB - 1) / WPB, WPB * 32, 0, s>>>(w, x, y, clamp_scale);
}


void launch_int8_gemv_multi3_bf16(
    const Int8RowWeight& w0, __nv_bfloat16* y0,
    const Int8RowWeight& w1, __nv_bfloat16* y1,
    const Int8RowWeight& w2, __nv_bfloat16* y2,
    const __nv_bfloat16* x, cudaStream_t s
) {
    MultiI8Spec3 sp;
    sp.w[0] = w0; sp.y[0] = y0; sp.row_end[0] = w0.rows;
    sp.w[1] = w1; sp.y[1] = y1; sp.row_end[1] = sp.row_end[0] + w1.rows;
    sp.w[2] = w2; sp.y[2] = y2; sp.row_end[2] = sp.row_end[1] + w2.rows;
    sp.total_rows = sp.row_end[2];
    sp.cols = w0.cols;
    constexpr int WPB = 8;
    int8_gemv_multi3_kernel<<<(sp.total_rows + WPB - 1) / WPB, WPB * 32, (size_t)sp.cols * sizeof(__nv_bfloat16), s>>>(sp, x);
}

void launch_tc_df11_gemm_bf16(const Df11Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s) {
    dim3 grid((w.rows + 63) / 64, (T + 63) / 64);
    tc_df11_gemm_kernel<__nv_bfloat16, 8><<<grid, 128, 0, s>>>(w, x, y, T);
}

void launch_tc_df11_gemm_f32(const Df11Weight& w, const __nv_bfloat16* x, float* y, int T, cudaStream_t s) {
    dim3 grid((w.rows + 63) / 64, (T + 63) / 64);
    tc_df11_gemm_kernel<float, 8><<<grid, 128, 0, s>>>(w, x, y, T);
}

void launch_tc_int8_gemm_bf16(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s) {
    dim3 grid((w.rows + 63) / 64, (T + 63) / 64);
    tc_int8_gemm_kernel<false, 8><<<grid, 128, 0, s>>>(w, x, y, T, 0.0f);
}

void launch_tc_int8_gemm_bf16_relu2(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, float clamp_scale, cudaStream_t s) {
    dim3 grid((w.rows + 63) / 64, (T + 63) / 64);
    tc_int8_gemm_kernel<true, 8><<<grid, 128, 0, s>>>(w, x, y, T, clamp_scale);
}

void launch_df11_gemm_batch_bf16(const Df11Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s) {
    launch_tc_df11_gemm_bf16(w, x, y, T, s);
}

void launch_df11_gemm_batch_f32(const Df11Weight& w, const __nv_bfloat16* x, float* y, int T, cudaStream_t s) {
    // Keep router gate accumulation order identical to the T=1 DF11 GEMV so
    // prefill routing decisions match sequential decode exactly.
    constexpr int WPB = 8;
    df11_gemm_batch_kernel<float><<<(w.rows + WPB - 1) / WPB, WPB * 32, 0, s>>>(w, x, y, T);
}

void launch_int8_gemm_batch_bf16(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s) {
    launch_tc_int8_gemm_bf16(w, x, y, T, s);
}

void launch_int8_gemm_batch_bf16_relu2(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, float clamp_scale, cudaStream_t s) {
    launch_tc_int8_gemm_bf16_relu2(w, x, y, T, clamp_scale, s);
}

void launch_bf16_gemm_batch_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int rows, int cols, int T, cudaStream_t s) {
    dim3 grid((rows + 63) / 64, (T + 63) / 64);
    tc_bf16_gemm_kernel<float><<<grid, 128, 0, s>>>(w, x, y, rows, cols, T);
}

void launch_bf16_gemv_f32(const __nv_bfloat16* w, int rows, int cols, const __nv_bfloat16* x, float* y, cudaStream_t s) {
    constexpr int WPB = 4;
    bf16_gemv_kernel<float><<<(rows + WPB - 1) / WPB, WPB * 32, 0, s>>>(w, x, y, rows, cols);
}

void launch_bf16_gemv_bf16(const __nv_bfloat16* w, int rows, int cols, const __nv_bfloat16* x, __nv_bfloat16* y, cudaStream_t s) {
    constexpr int WPB = 4;
    bf16_gemv_kernel<__nv_bfloat16><<<(rows + WPB - 1) / WPB, WPB * 32, 0, s>>>(w, x, y, rows, cols);
}

void launch_wide_init(__nv_bfloat16* streams, const __nv_bfloat16* emb, int dim, int T, cudaStream_t s) {
    dim3 grid((dim + 255) / 256, T);
    wide_init_batch_kernel<<<grid, 256, 0, s>>>(streams, emb, dim);
}

void launch_wide_read_rmsnorm(
    const __nv_bfloat16* streams, const __nv_bfloat16* read_logit, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int dim, float eps, int T, cudaStream_t s
) {
    wide_read_rmsnorm_batch_kernel<<<T, 256, 0, s>>>(streams, read_logit, norm_w, out, dim, eps);
}

void launch_wide_write(
    __nv_bfloat16* streams, const __nv_bfloat16* update,
    const __nv_bfloat16* write_logit, const __nv_bfloat16* retention_logit,
    int dim, float max_forget, int T, cudaStream_t s
) {
    dim3 grid((dim + 255) / 256, T);
    wide_write_batch_kernel<<<grid, 256, 0, s>>>(streams, update, write_logit, retention_logit, dim, max_forget);
}

void launch_clamped_relu2_bf16(__nv_bfloat16* x, int n, float clamp_scale, cudaStream_t s) {
    clamped_relu2_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, n, clamp_scale);
}

void launch_vec_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* addend, int n, cudaStream_t s) {
    vec_add_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(dst, addend, n);
}

void launch_quantize_x_i8_768(const __nv_bfloat16* x, int8_t* x_i8, float* x_scale, int T, cudaStream_t s) {
    quantize_x_i8_768_batch_kernel<<<T, 256, 0, s>>>(x, x_i8, x_scale);
}

void launch_layernorm_f32_to_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int n, float eps, cudaStream_t s
) {
    layernorm_f32_to_bf16_kernel<<<1, 256, 0, s>>>(x, w, b, out, n, eps);
}

void launch_layernorm_f32_to_bf16_batch(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int n, float eps, int T, cudaStream_t s
) {
    if (T <= 0) return;
    layernorm_f32_to_bf16_kernel<<<T, 256, 0, s>>>(x, w, b, out, n, eps);
}

void launch_argmax_f32_2stage(
    const float* x, int n,
    float* d_part_val, int32_t* d_part_idx,
    int32_t* out_idx_mapped, cudaStream_t s
) {
    constexpr int NPARTS = 256;
    argmax_stage1_kernel<<<NPARTS, 256, 0, s>>>(x, n, d_part_val, d_part_idx);
    argmax_stage2_kernel<<<1, 256, 0, s>>>(d_part_val, d_part_idx, NPARTS, out_idx_mapped);
}

} // namespace trex
