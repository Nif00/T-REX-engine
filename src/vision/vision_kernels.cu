// vision_kernels.cu - the parts of the image encoder that the text model has no kernel for.
// Activations are [tokens, width] bf16; math is done in fp32.
#include "vision/vision_kernels.hpp"
#include <math.h>

namespace trex::vision {
namespace {

__device__ __forceinline__ float load_bf16(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// y[t][o] = sum_k w[o][k] * x[t][k]
__global__ void __launch_bounds__(256) patch_embed_kernel(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, __nv_bfloat16* __restrict__ y,
    int in, int out
) {
    const int o = blockIdx.y * 256 + threadIdx.x;
    if (o >= out) return;
    const float* xr = x + static_cast<size_t>(blockIdx.x) * in;
    const __nv_bfloat16* wr = w + static_cast<size_t>(o) * in;
    float acc = 0.0f;
    for (int k = 0; k < in; ++k) acc += load_bf16(wr + k) * xr[k];
    y[static_cast<size_t>(blockIdx.x) * out + o] = __float2bfloat16_rn(acc);
}

__global__ void __launch_bounds__(256) rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y,
    int dim, float eps
) {
    __shared__ float sums[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * dim;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        const float v = load_bf16(x + base + i);
        acc += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) sums[warp] = acc;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < 8; ++i) total += sums[i];
    const float scale = rsqrtf(total / dim + eps);
    for (int i = threadIdx.x; i < dim; i += 256) {
        y[base + i] = __float2bfloat16_rn(load_bf16(x + base + i) * scale * load_bf16(w + i));
    }
}

// 2D rotary embedding over (row, column): the first half of each head's pairs turns with the
// patch row, the second half with its column.
__global__ void __launch_bounds__(256) rope_2d_kernel(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, int grid_w, int n_tokens,
    int dim, int head_dim, float theta
) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int row = t / grid_w, col = t % grid_w;
    const int half = head_dim / 2;
    for (int pair = threadIdx.x; pair < dim / 2; pair += 256) {
        const int i = pair % half;
        const int quarter = half / 2;
        const int j = (i < quarter) ? 2 * i : 2 * (i - quarter) + 1;
        const float pos = static_cast<float>(i < quarter ? row : col);
        const float angle = pos * powf(theta, -2.0f * j / head_dim);
        float s, c;
        sincosf(angle, &s, &c);
        const size_t at = static_cast<size_t>(t) * dim + pair * 2;
        for (__nv_bfloat16* v : { q, k }) {
            const float a = load_bf16(v + at), b = load_bf16(v + at + 1);
            v[at] = __float2bfloat16_rn(a * c - b * s);
            v[at + 1] = __float2bfloat16_rn(a * s + b * c);
        }
    }
}

constexpr int HEAD = 128;
constexpr int KEYS = 32;

// Full (non-causal) attention. One warp per query, one head per block; keys arrive in blocks of 32
// shared by all eight warps, and the softmax is kept running.
__global__ void __launch_bounds__(256) attention_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ y,
    int n_tokens, int dim, int q_begin, int q_end
) {
    // One spare column, so the lanes of a warp (one key each) read different memory banks.
    __shared__ float sk[KEYS][HEAD + 1];
    __shared__ float sv[KEYS][HEAD];
    __shared__ float sq[8][HEAD];
    __shared__ float sp[8][KEYS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int head = blockIdx.y;
    const int query = q_begin + blockIdx.x * 8 + warp;
    const bool live = query < q_end;
    for (int d = lane; d < HEAD; d += 32) {
        sq[warp][d] = live ? load_bf16(q + static_cast<size_t>(query) * dim + head * HEAD + d) : 0.0f;
    }
    const float scale = rsqrtf(static_cast<float>(HEAD));
    float best = -1e30f, weight_sum = 0.0f;
    float acc[HEAD / 32] = {};
    for (int k0 = 0; k0 < n_tokens; k0 += KEYS) {
        const int nk = min(KEYS, n_tokens - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < KEYS * HEAD; i += 256) {
            const int key = i / HEAD, d = i % HEAD;
            const size_t at = static_cast<size_t>(k0 + key) * dim + head * HEAD + d;
            sk[key][d] = key < nk ? load_bf16(k + at) : 0.0f;
            sv[key][d] = key < nk ? load_bf16(v + at) : 0.0f;
        }
        __syncthreads();
        float score = 0.0f; // this lane's key
        #pragma unroll 8
        for (int d = 0; d < HEAD; ++d) score += sq[warp][d] * sk[lane][d];
        score = lane < nk ? score * scale : -1e30f;
        float block_best = score;
        for (int off = 16; off > 0; off >>= 1) {
            block_best = fmaxf(block_best, __shfl_xor_sync(0xFFFFFFFFu, block_best, off));
        }
        const float new_best = fmaxf(best, block_best);
        const float rescale = expf(best - new_best);
        best = new_best;
        const float p = lane < nk ? expf(score - best) : 0.0f;
        sp[warp][lane] = p;
        float block_sum = p;
        for (int off = 16; off > 0; off >>= 1) block_sum += __shfl_xor_sync(0xFFFFFFFFu, block_sum, off);
        weight_sum = weight_sum * rescale + block_sum;
        __syncwarp();
        for (int c = 0; c < HEAD / 32; ++c) {
            const int d = lane + c * 32;
            float sum = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < KEYS; ++j) sum += sp[warp][j] * sv[j][d];
            acc[c] = acc[c] * rescale + sum;
        }
    }
    if (!live) return;
    for (int c = 0; c < HEAD / 32; ++c) {
        y[static_cast<size_t>(query) * dim + head * HEAD + lane + c * 32] = __float2bfloat16_rn(acc[c] / weight_sum);
    }
}

__global__ void add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ d, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        x[i] = __float2bfloat16_rn(load_bf16(x + i) + load_bf16(d + i));
    }
}

// out = silu(gate) * up
__global__ void silu_gate_kernel(__nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float g = load_bf16(gate + i);
        gate[i] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * load_bf16(up + i));
    }
}

__global__ void gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const float v = load_bf16(x + i);
        x[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))));
    }
}

// 2x2 neighbouring patches become one token, ordered channel first: [channel][dy][dx].
__global__ void __launch_bounds__(256) merge_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int grid_w, int out_w,
    int n_out, int dim
) {
    const int t = blockIdx.x;
    if (t >= n_out) return;
    const int row = t / out_w, col = t % out_w;
    for (int i = threadIdx.x; i < dim * 4; i += 256) {
        const int channel = i >> 2, dy = (i >> 1) & 1, dx = i & 1;
        const size_t src = static_cast<size_t>((2 * row + dy) * grid_w + 2 * col + dx) * dim + channel;
        y[static_cast<size_t>(t) * dim * 4 + i] = x[src];
    }
}

constexpr int ELEMENT_BLOCKS = 1024;

} // namespace

void launch_patch_embed(const __nv_bfloat16* w, const float* x, __nv_bfloat16* y, int tokens, int in, int out,
                        cudaStream_t s) {
    patch_embed_kernel<<<dim3(tokens, (out + 255) / 256), 256, 0, s>>>(w, x, y, in, out);
}

void launch_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int tokens, int dim,
                    float eps, cudaStream_t s) {
    rmsnorm_kernel<<<tokens, 256, 0, s>>>(x, w, y, dim, eps);
}

void launch_rope_2d(__nv_bfloat16* q, __nv_bfloat16* k, int grid_w, int tokens, int dim, int head_dim,
                    float theta, cudaStream_t s) {
    rope_2d_kernel<<<tokens, 256, 0, s>>>(q, k, grid_w, tokens, dim, head_dim, theta);
}

void launch_attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* y,
                      int tokens, int dim, cudaStream_t s) {
    // Short launches: a single one over a large image could trip the driver's watchdog.
    constexpr int SLICE = 512;
    for (int begin = 0; begin < tokens; begin += SLICE) {
        const int end = begin + SLICE < tokens ? begin + SLICE : tokens;
        attention_kernel<<<dim3((end - begin + 7) / 8, dim / HEAD), 256, 0, s>>>(q, k, v, y, tokens, dim, begin, end);
        cudaStreamSynchronize(s);
    }
}

void launch_add(__nv_bfloat16* x, const __nv_bfloat16* d, size_t n, cudaStream_t s) {
    add_kernel<<<ELEMENT_BLOCKS, 256, 0, s>>>(x, d, n);
}

void launch_silu_gate(__nv_bfloat16* gate, const __nv_bfloat16* up, size_t n, cudaStream_t s) {
    silu_gate_kernel<<<ELEMENT_BLOCKS, 256, 0, s>>>(gate, up, n);
}

void launch_gelu_tanh(__nv_bfloat16* x, size_t n, cudaStream_t s) {
    gelu_tanh_kernel<<<ELEMENT_BLOCKS, 256, 0, s>>>(x, n);
}

void launch_merge(const __nv_bfloat16* x, __nv_bfloat16* y, int grid_w, int out_w, int n_out, int dim,
                  cudaStream_t s) {
    merge_kernel<<<n_out, 256, 0, s>>>(x, y, grid_w, out_w, n_out, dim);
}

} // namespace trex::vision
