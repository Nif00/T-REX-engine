#include "kernels/drafter_ops.cuh"

namespace trex {
namespace {

__global__ void rmsnorm_rows_kernel(
    const __nv_bfloat16* __restrict__ x, int in_stride, const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, int out_stride, int dim, float eps
) {
    const __nv_bfloat16* row = x + (size_t)blockIdx.x * in_stride;
    __nv_bfloat16* dst = out + (size_t)blockIdx.x * out_stride;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(row[i]);
        sum += v * v;
    }
    // Sum over the block: each warp first, then the warps' totals.
    __shared__ float s_warp[8];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if ((threadIdx.x & 31) == 0) s_warp[threadIdx.x >> 5] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) total += s_warp[w];
    const float inv = rsqrtf(total / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(row[i]) * inv * __bfloat162float(weight[i]));
    }
}

__global__ void weighted_add_kernel(float* __restrict__ acc, const __nv_bfloat16* __restrict__ y,
                                    const float* __restrict__ weight, int n) {
    const float w = *weight;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc[i] += w * __bfloat162float(y[i]);
    }
}

} // namespace

void launch_rmsnorm_rows_bf16(
    const __nv_bfloat16* x, int in_stride, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int out_stride, int dim, float eps, int rows, cudaStream_t s
) {
    rmsnorm_rows_kernel<<<rows, 256, 0, s>>>(x, in_stride, weight, out, out_stride, dim, eps);
}

void launch_weighted_add_f32(float* acc, const __nv_bfloat16* y, const float* weight, int n, cudaStream_t s) {
    weighted_add_kernel<<<(n + 255) / 256, 256, 0, s>>>(acc, y, weight, n);
}

} // namespace trex
