#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace trex {

// out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * weight, for `rows` rows of `dim` values that start
// `in_stride` / `out_stride` values apart.
void launch_rmsnorm_rows_bf16(
    const __nv_bfloat16* x, int in_stride, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int out_stride, int dim, float eps, int rows, cudaStream_t s);

// acc[i] += *weight * y[i]
void launch_weighted_add_f32(float* acc, const __nv_bfloat16* y, const float* weight, int n, cudaStream_t s);

} // namespace trex
