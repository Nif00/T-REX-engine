#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace trex {

struct Df11Weight {
    const uint32_t* plane_a = nullptr; // [rows * (cols / 4)]
    const uint32_t* plane_e = nullptr; // [rows * (cols / 128) * 12]
    const uint8_t*  emax    = nullptr; // [rows * (cols / 128)]
    int rows = 0;
    int cols = 0;
    bool valid() const { return plane_a != nullptr; }
};

struct Int8RowWeight {
    const int8_t* q     = nullptr; // [rows * cols]
    const float*  scale = nullptr; // [rows]
    int rows = 0;
    int cols = 0;
    bool valid() const { return q != nullptr; }
};

struct RawWeight {
    const void* ptr = nullptr;
    int rows = 0;
    int cols = 0;
    bool is_f32 = false;
    bool valid() const { return ptr != nullptr; }
};

struct Cptc16Weight {
    const uint8_t* tiles = nullptr; // [rows/16, cols/16, NW] uint32
    const __half*  su    = nullptr; // [cols] fp16
    const __half*  sv    = nullptr; // [rows] fp16
    int rows = 0;
    int cols = 0;
    int rate_id = 0;
    int l_bits = 12;
    bool valid() const { return tiles != nullptr; }
};

struct LinearWeight {
    Df11Weight    df11;
    Int8RowWeight i8;
    Cptc16Weight  cptc;
    bool is_cptc() const { return cptc.valid(); }
    bool is_df11() const { return df11.valid(); }
    bool is_i8()   const { return i8.valid(); }
    bool valid()   const { return cptc.valid() || df11.valid() || i8.valid(); }
};

struct ExpertDescW1 {
    const uint8_t* ptr   = nullptr;
    const float*   alpha = nullptr;
    int      rate_id = 0;
    uint32_t w1_seed = 0;
    int      tok_idx = 0; // 0 for decode T=1, 0..T-1 for grouped prefill!
};

struct ExpertDescW2 {
    const uint8_t* ptr    = nullptr;
    const uint8_t* shifts = nullptr;
    const float*   alpha  = nullptr;
    int rate_id = 0;
};

__host__ __device__ __forceinline__ uint16_t df11_decode_u16(uint8_t a8, uint32_t e3, uint32_t emax) {
    uint32_t mask = (uint32_t)(-(int32_t)(e3 != 0u));
    uint32_t e = (emax - 7u + e3) & mask;
    return (uint16_t)(((uint32_t)(a8 & 0x80u) << 8) | (e << 7) | (uint32_t)(a8 & 0x7Fu));
}

// ============================================================================
// DF11 / INT8 / BF16 / Fused / Batched Kernels (df11_int8_ops.cu)
// ============================================================================
void launch_df11_gemv_bf16(const Df11Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, cudaStream_t s);
void launch_df11_gemv_bf16_add(const Df11Weight& w, const __nv_bfloat16* x, const __nv_bfloat16* addend, __nv_bfloat16* y, cudaStream_t s);
void launch_df11_gemv_f32(const Df11Weight& w, const __nv_bfloat16* x, float* y, cudaStream_t s);
void launch_df11_gemv_multi2_bf16(
    const Df11Weight& w0, __nv_bfloat16* y0,
    const Df11Weight& w1, __nv_bfloat16* y1,
    const __nv_bfloat16* x, cudaStream_t s);
void launch_df11_gemv_multi6_bf16(
    const Df11Weight& w0, __nv_bfloat16* y0,
    const Df11Weight& w1, __nv_bfloat16* y1,
    const Df11Weight& w2, __nv_bfloat16* y2,
    const Df11Weight& w3, __nv_bfloat16* y3,
    const Df11Weight& w4, __nv_bfloat16* y4,
    const Df11Weight& w5, __nv_bfloat16* y5,
    const __nv_bfloat16* x, cudaStream_t s);
void launch_df11_gemv_gate_down(
    const Df11Weight& w_gate, float* y_gate,
    const Df11Weight& w_down, __nv_bfloat16* y_down,
    const __nv_bfloat16* x, cudaStream_t s);

void launch_int8_gemv_bf16(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, cudaStream_t s);
void launch_int8_gemv_bf16_relu2(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, float clamp_scale, cudaStream_t s);
void launch_int8_gemv_multi3_bf16(
    const Int8RowWeight& w0, __nv_bfloat16* y0,
    const Int8RowWeight& w1, __nv_bfloat16* y1,
    const Int8RowWeight& w2, __nv_bfloat16* y2,
    const __nv_bfloat16* x, cudaStream_t s);

void launch_bf16_gemv_f32(const __nv_bfloat16* w, int rows, int cols, const __nv_bfloat16* x, float* y, cudaStream_t s);
void launch_bf16_gemv_bf16(const __nv_bfloat16* w, int rows, int cols, const __nv_bfloat16* x, __nv_bfloat16* y, cudaStream_t s);

// Batched T <= 16 prefill GEMMs (load weights ONCE, reuse across all T tokens!)
void launch_df11_gemm_batch_bf16(const Df11Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s);
void launch_df11_gemm_batch_f32(const Df11Weight& w, const __nv_bfloat16* x, float* y, int T, cudaStream_t s);
void launch_int8_gemm_batch_bf16(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s);
void launch_int8_gemm_batch_bf16_relu2(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, float clamp_scale, cudaStream_t s);
void launch_tc_df11_gemm_bf16(const Df11Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s);
void launch_tc_df11_gemm_f32(const Df11Weight& w, const __nv_bfloat16* x, float* y, int T, cudaStream_t s);
void launch_tc_int8_gemm_bf16(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, cudaStream_t s);
void launch_tc_int8_gemm_bf16_relu2(const Int8RowWeight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int T, float clamp_scale, cudaStream_t s);
void launch_bf16_gemm_batch_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int rows, int cols, int T, cudaStream_t s);

void launch_wide_init(__nv_bfloat16* streams, const __nv_bfloat16* emb, int dim, int T, cudaStream_t s);
void launch_wide_read_rmsnorm(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int dim, float eps, int T, cudaStream_t s);
void launch_wide_write(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    int dim, float max_forget, int T, cudaStream_t s);
void launch_clamped_relu2_bf16(__nv_bfloat16* x, int n, float clamp_scale, cudaStream_t s);
void launch_vec_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* addend, int n, cudaStream_t s);
void launch_quantize_x_i8_768(const __nv_bfloat16* x, int8_t* x_i8, float* x_scale, int T, cudaStream_t s);
void launch_layernorm_f32_to_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int n, float eps, cudaStream_t s);
void launch_layernorm_f32_to_bf16_batch(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int n, float eps, int T, cudaStream_t s);
void launch_argmax_f32_2stage(
    const float* x, int n,
    float* d_part_val, int32_t* d_part_idx,
    int32_t* out_idx_mapped, cudaStream_t s);

// ============================================================================
// GDP Linear-Attention & DSA Sparse MQA Kernels (gdp_dsa_ops.cu)
// ============================================================================
void gdp_dsa_init_tables();

void launch_gdp_conv1d_silu_batch(
    const __nv_bfloat16* in,     // [T, C]
    const __nv_bfloat16* weight, // [C, 4]
    float* hist,                 // [C, 3]
    __nv_bfloat16* out,          // [T, C]
    int C, int T, cudaStream_t s);
void launch_gdp_conv1d_silu_multi3(
    const __nv_bfloat16* in0, const __nv_bfloat16* w0, float* h0, __nv_bfloat16* out0, int C0,
    const __nv_bfloat16* in1, const __nv_bfloat16* w1, float* h1, __nv_bfloat16* out1, int C1,
    const __nv_bfloat16* in2, const __nv_bfloat16* w2, float* h2, __nv_bfloat16* out2, int C2,
    int T, cudaStream_t s);

void launch_gdp_recurrent_onorm_batch(
    const __nv_bfloat16* q,       // [T, 3072]
    const __nv_bfloat16* k,       // [T, 9216]
    const __nv_bfloat16* v,       // [T, 4608]
    const __nv_bfloat16* gate,    // [T, 1536]
    const __nv_bfloat16* decay_l, // [T, 24]
    const __nv_bfloat16* beta_l,  // [T, 72]
    const __nv_bfloat16* A_log,   // [24]
    const __nv_bfloat16* dt_bias, // [24]
    const __nv_bfloat16* o_norm,  // [1536]
    float* state,                 // [24, 128, 64] FP32
    __nv_bfloat16* y_out,         // [T, 1536]
    float eps, int T, cudaStream_t s);

// Chunkwise parallel WY-representation GDP prefill (C=16 tokens = 48 Householder steps).
// wy_ws must hold >= (T_chunks * 24) * (48*128 + 48*64 + 16*48 + 48*128 + 48 + 16) floats;
// actually only Stage 1 -> Stage 2 per head uses workspace, or single-CTA-per-head fused/2-stage.
void launch_gdp_wy_prefill(
    const __nv_bfloat16* q,       // [T, 3072]
    const __nv_bfloat16* k,       // [T, 9216]
    const __nv_bfloat16* v,       // [T, 4608]
    const __nv_bfloat16* gate,    // [T, 1536]
    const __nv_bfloat16* decay_l, // [T, 24]
    const __nv_bfloat16* beta_l,  // [T, 72]
    const __nv_bfloat16* A_log,   // [24]
    const __nv_bfloat16* dt_bias, // [24]
    const __nv_bfloat16* o_norm,  // [1536]
    float* state,                 // [24, 128, 64] FP32
    __nv_bfloat16* y_out,         // [T, 1536]
    float* wy_ws,                 // workspace [ceil(T/16) * 24 * WY_STRIDE_F32]
    float eps, int T, cudaStream_t s);

static constexpr size_t GDP_WY_CHUNK = 16;
static constexpr size_t GDP_WY_STRIDE_F32 = 48 * 128 + 48 * 64 + 16 * 48 + 48 * 128 + 48 + 16; // 16192 floats = 63.25 KiB

// FP8 E4M3FN KV cache kernels (matches params.json fp8_kv_cache=true)
void launch_dsa_kv_append_batch(
    uint8_t* k_cache, uint8_t* v_cache,
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    int pos0, int T, cudaStream_t s);

void launch_dsa_mqa_dense_batch(
    const __nv_bfloat16* q,       // [T, 16, 256]
    const uint8_t* k_cache,       // [max_ctx, 256] FP8 E4M3FN
    const uint8_t* v_cache,       // [max_ctx, 256] FP8 E4M3FN
    __nv_bfloat16* out,           // [T, 16, 256]
    int pos0, int T, cudaStream_t s);

void launch_dsa_idx_k_norm_append_batch(
    const float* k_raw,           // [T, 128]
    const __nv_bfloat16* kn_w,    // [128]
    const __nv_bfloat16* kn_b,    // [128]
    __nv_bfloat16* idx_k_cache,   // [max_ctx, 128]
    int pos0, int T, float eps, cudaStream_t s);

void launch_dsa_idx_score(
    const __nv_bfloat16* q_idx,   // [4, 128]
    const float* w_idx,           // [4]
    const __nv_bfloat16* idx_k_cache, // [max_ctx, 128]
    float* scores,                // [seq_len]
    int seq_len, cudaStream_t s);

void launch_dsa_idx_score_batch(
    const __nv_bfloat16* q_idx,   // [T, 4, 128]
    const float* w_idx,           // [T, 4]
    const __nv_bfloat16* idx_k_cache, // [max_ctx, 128]
    float* scores,                // [T, seq_len]
    int pos0, int T, int seq_len, cudaStream_t s);

// Exact GPU 4-pass 8-bit MSB radix top-k selector (zero D2H copy, zero CPU sort!)
void launch_dsa_topk2048_batch(
    const float* scores,          // [T, seq_len]
    int32_t* topk_idx,            // [T, topk]
    int pos0, int T, int seq_len, int topk, cudaStream_t s);

void launch_dsa_mqa_sparse(
    const __nv_bfloat16* q,       // [16, 256]
    const uint8_t* k_cache,       // [max_ctx, 256] FP8 E4M3FN
    const uint8_t* v_cache,       // [max_ctx, 256] FP8 E4M3FN
    const int32_t* topk_idx,      // [topk]
    __nv_bfloat16* out,           // [16, 256]
    int topk, cudaStream_t s);

void launch_dsa_mqa_sparse_prefill(
    const __nv_bfloat16* q,       // [T, 16, 256]
    const uint8_t* k_cache,       // [max_ctx, 256] FP8 E4M3FN
    const uint8_t* v_cache,       // [max_ctx, 256] FP8 E4M3FN
    const int32_t* topk_idx,      // [T, topk]
    __nv_bfloat16* out,           // [T, 16, 256]
    int pos0, int T, int topk, cudaStream_t s);

// ============================================================================
// Asymmetric Hybrid MKCP MoE Kernels (mkcp_moe_ops.cu)
// ============================================================================
void mkcp_init_tables();

void launch_router_topk10_batch(
    const float* logits,          // [T, 512]
    const float* biases,          // [512]
    int32_t* d_ids,               // [T, 10]
    float* d_weights,             // [T, 10]
    int32_t* h_ids_mapped,        // [T, 10] pinned mapped host memory
    float routed_scale, int T, cudaStream_t s);

void launch_mkcp_w1_gemv(
    const ExpertDescW1* d_descs,
    const int8_t* x_i8,           // [T, 768] indexed by ed.tok_idx
    const float* d_x_scale,       // [T] indexed by ed.tok_idx
    float* u_out,                 // [n_jobs, 4096]
    int n_jobs, int l_bits, cudaStream_t s);

void launch_fused_invh256_sqrelu_per64_quant(
    const float* u_rot,           // [n_jobs, 4096]
    const ExpertDescW1* d_descs,
    int8_t* v_i8,                 // [n_jobs, 4096]
    __half* v_scale64,            // [n_jobs, 64]
    int n_jobs, cudaStream_t s);

void launch_mkcp_w2_per64_gemv(
    const ExpertDescW2* d_descs,
    const int8_t* v_i8,
    const __half* v_scale64,
    float* y_out,                 // [n_jobs, 768]
    int n_jobs, int l_bits, cudaStream_t s);

void launch_moe_weighted_reduce_norm(
    const float* y2,              // [10, 768]
    const float* weights,         // [10]
    const __nv_bfloat16* norm_w,  // [768]
    __nv_bfloat16* out,           // [768]
    float eps, cudaStream_t s,
    const int32_t* h_job_map = nullptr);

void launch_moe_accum_add(
    long long* accum,             // [T, 768], 32.32 fixed point
    const float* y2,              // [n_jobs, 768]
    const float* weights,         // [T, 10]
    const int32_t* job_tok,       // [n_jobs]
    const int32_t* job_slot,      // [n_jobs]
    int n_jobs, cudaStream_t s);

void launch_rmsnorm_f32_to_bf16_batch(
    const long long* x,           // [T, 768], as left by launch_moe_accum_add
    const __nv_bfloat16* norm_w, __nv_bfloat16* out, float eps, int T, cudaStream_t s);

void launch_rmsnorm_f32_to_bf16_batch(
    const float* x,               // [T, 768]
    const __nv_bfloat16* norm_w,  // [768]
    __nv_bfloat16* out,           // [T, 768]
    float eps, int T, cudaStream_t s);

// ============================================================================
// NCQ-v2-CPTC16 MoE Kernels (cptc16_moe_ops.cu)
// ============================================================================
struct ExpertDescV2W1 {
    const uint8_t* tiles = nullptr; // [256, 48, NW] uint32
    const __half*  su    = nullptr; // [768] fp16
    const __half*  sv    = nullptr; // [4096] fp16
    int rate_id = 0;
    int l_bits  = 12;
    int tok_idx = 0;
};

struct ExpertDescV2W2 {
    const uint8_t* tiles = nullptr; // [48, 256, NW] uint32
    const __half*  su    = nullptr; // [4096] fp16
    const __half*  sv    = nullptr; // [768] fp16
    int rate_id = 0;
    int l_bits  = 12;
};

struct RunV2 {
    int32_t job_start = 0;
    int32_t job_count = 1;
};

struct DecodeV2Meta {
    ExpertDescV2W1 d1[16];
    ExpertDescV2W2 d2[16];
};

void launch_cptc16_prep_x_rht_q64(
    const __nv_bfloat16* lat_in, const ExpertDescV2W1* descs,
    int8_t* x_i8, float* x_sc, int n_jobs, cudaStream_t s);
void launch_cptc16_prep_x_meta(
    const __nv_bfloat16* lat_in, const DecodeV2Meta& meta,
    int8_t* x_i8, float* x_sc, int n_jobs, cudaStream_t s);
void launch_cptc16_fused_w1_g1_meta(
    const DecodeV2Meta& meta, int n_runs,
    const int8_t* x_i8, const float* x_sc,
    int8_t* h_i8, float* h_sc, cudaStream_t s);
void launch_cptc16_w2_gemv_meta(
    const DecodeV2Meta& meta, const int8_t* h_i8, const float* h_sc,
    float* y2_out, int n_jobs, cudaStream_t s);
void launch_cptc16_w2_epilogue_meta(
    float* y2_out, const DecodeV2Meta& meta, int n_jobs, cudaStream_t s);

void launch_cptc16_w2_gemv(
    const ExpertDescV2W2* descs, const int8_t* h_i8, const float* h_sc,
    float* y2_out, int n_jobs, cudaStream_t s);
void launch_cptc16_w2_gemv_jobs(
    const ExpertDescV2W2* descs, const int8_t* h_i8, const float* h_sc,
    float* y2_out, const int32_t* d_job_list, int n_jobs, cudaStream_t s);

void launch_cptc16_w2_epilogue(
    float* y2_out, const ExpertDescV2W2* descs, int n_jobs, cudaStream_t s);

// Fused w1 + epilogue (GMAX=1 specialized for decode; jobs/runs referenced by RunV2)
void launch_cptc16_fused_w1_g1(
    const ExpertDescV2W1* descs1, const ExpertDescV2W2* descs2,
    const RunV2* runs, int n_runs,
    const int8_t* x_i8, const float* x_sc,
    int8_t* h_i8, float* h_sc, cudaStream_t s);

// Grouped multi-token fused w1+epilogue and w2+w2-epilogue (prefill)
void launch_cptc16_fused_w1_grouped(
    const ExpertDescV2W1* descs1, const ExpertDescV2W2* descs2,
    const RunV2* runs, int n_runs,
    const int8_t* x_i8, const float* x_sc,
    int8_t* h_i8, float* h_sc, cudaStream_t s);

void launch_cptc16_fused_w2_grouped(
    const ExpertDescV2W2* descs2, const RunV2* runs, int n_runs,
    const int8_t* h_i8, const float* h_sc, float* y2_out, cudaStream_t s);

// ============================================================================
// CPTC16 Dense Non-Expert Kernels (cptc16_dense_ops.cu, RID 9..13, 4-6 bpw)
// ============================================================================
void launch_cptc16_dense_gemv_bf16(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s);
void launch_cptc16_dense_gemv_bf16_relu2(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    float clamp_scale, int8_t* d_xi8, float* d_xsc, cudaStream_t s);
void launch_cptc16_dense_gemv_bf16_add(
    const Cptc16Weight& w, const __nv_bfloat16* x, const __nv_bfloat16* addend,
    __nv_bfloat16* y, int8_t* d_xi8, float* d_xsc, cudaStream_t s);
void launch_cptc16_dense_gemv_f32(
    const Cptc16Weight& w, const __nv_bfloat16* x, float* y,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s);
void launch_cptc16_dense_gemv_multi4_bf16(
    const Cptc16Weight& w0, __nv_bfloat16* y0,
    const Cptc16Weight& w1, __nv_bfloat16* y1,
    const Cptc16Weight& w2, __nv_bfloat16* y2,
    const Cptc16Weight& w3, __nv_bfloat16* y3,
    const __nv_bfloat16* x, cudaStream_t s);
void launch_cptc16_dense_gemv_multi3_bf16(
    const Cptc16Weight& w0, __nv_bfloat16* y0,
    const Cptc16Weight& w1, __nv_bfloat16* y1,
    const Cptc16Weight& w2, __nv_bfloat16* y2,
    const __nv_bfloat16* x, cudaStream_t s);

void launch_cptc16_dense_gemm_bf16(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int T, int8_t* d_xi8, float* d_xsc, cudaStream_t s);
// Like the plain GEMM but with activations kept to about 15 bits, for inputs with large outliers
// (the image encoder). With C = CPTC16_PRECISE_CHUNK, the scratch is d_xi8 [2, C, cols],
// d_xsc [2, C, cols / 64] and d_part [2, C, rows].
inline constexpr int CPTC16_PRECISE_CHUNK = 512; // rows of x per launch: enough to fill the GPU
void launch_cptc16_dense_gemm_bf16_precise(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int T, int8_t* d_xi8, float* d_xsc, float* d_part, cudaStream_t s);
void launch_cptc16_dense_gemm_bf16_relu2(
    const Cptc16Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y,
    int T, float clamp_scale, int8_t* d_xi8, float* d_xsc, cudaStream_t s);
void launch_cptc16_dense_gemm_f32(
    const Cptc16Weight& w, const __nv_bfloat16* x, float* y,
    int T, int8_t* d_xi8, float* d_xsc, cudaStream_t s);

} // namespace trex
