#pragma once
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace trex::vision {

void launch_patch_embed(const __nv_bfloat16* w, const float* x, __nv_bfloat16* y, int tokens, int in, int out,
                        cudaStream_t s);
void launch_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int tokens, int dim,
                    float eps, cudaStream_t s);
void launch_rope_2d(__nv_bfloat16* q, __nv_bfloat16* k, int grid_w, int tokens, int dim, int head_dim,
                    float theta, cudaStream_t s);
void launch_attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* y,
                      int tokens, int dim, cudaStream_t s);
void launch_add(__nv_bfloat16* x, const __nv_bfloat16* d, size_t n, cudaStream_t s);
void launch_silu_gate(__nv_bfloat16* gate, const __nv_bfloat16* up, size_t n, cudaStream_t s);
void launch_gelu_tanh(__nv_bfloat16* x, size_t n, cudaStream_t s);
void launch_merge(const __nv_bfloat16* x, __nv_bfloat16* y, int grid_w, int out_w, int n_out, int dim,
                  cudaStream_t s);

} // namespace trex::vision
