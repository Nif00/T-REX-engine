#include "runtime/trex_engine.hpp"
#include "runtime/cpu_moe_hybrid.hpp"
#include "runtime/drafter.hpp"
#include "core/gpu_mem_info.hpp"
#include "kernels/ncq_ops.cuh"
#include "kernels/moe_handoff.cuh"
#include "cpu/moe_cpu.hpp"
#include "cpu/moe_pool.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace trex {
namespace {

#define TREX_CU(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[t-rex][CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return false; \
    } \
} while (0)

template <typename T>
static bool cu_alloc(T** ptr, size_t count, size_t& acc_bytes) {
    size_t nb = count * sizeof(T);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), nb);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[t-rex] cudaMalloc(%zu B) failed: %s\n", nb, cudaGetErrorString(e));
        return false;
    }
    acc_bytes += nb;
    return true;
}

template <typename T>
static void cu_free(T*& ptr) {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
}

static inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static cpu::CpuMoEExpert make_cpu_expert(const MoELayerHost& ml, const ExpertHostMeta& em) {
    const uint8_t* slab = ml.data + em.slab_off;
    cpu::CpuMoEExpert e;
    e.w1_tiles = slab + em.off_w1_soa;
    e.su1      = reinterpret_cast<const uint16_t*>(slab + em.off_w1_alpha);
    e.sv1      = reinterpret_cast<const uint16_t*>(slab + em.off_w1_sv);
    e.w2_tiles = slab + em.off_w2_soa;
    e.su2      = reinterpret_cast<const uint16_t*>(slab + em.off_w2_shifts);
    e.sv2      = reinterpret_cast<const uint16_t*>(slab + em.off_w2_alpha);
    e.w1_rid   = em.w1_rid;
    e.w2_rid   = em.w2_rid;
    e.w1_lbits = em.w1_lbits;
    e.w2_lbits = em.w2_lbits;
    return e;
}

} // namespace

void PerfProfile::print() const {
    if (tokens <= 0) return;
    double inv = 1.0 / static_cast<double>(tokens);
    double tot = (embed_ms + gdp_ms + dsa_ms + dense_shared_ms +
                  moe_router_down_ms + moe_dma_wait_ms + moe_mkcp_up_ms + lm_head_ms) * inv;
    std::printf(
        "\n=== Per-Phase Decode Breakdown (%d toks, avg %.2f ms/tok -> %.2f tok/s) ===\n"
        "  embed             : %6.2f ms (%4.1f%%)\n"
        "  gdp (32L)         : %6.2f ms (%4.1f%%)\n"
        "  dsa (8L)          : %6.2f ms (%4.1f%%)\n"
        "  dense+shared (32L): %6.2f ms (%4.1f%%)\n"
        "  moe_router+down   : %6.2f ms (%4.1f%%)\n"
        "  moe_dma_wait      : %6.2f ms (%4.1f%%)\n"
        "  moe_mkcp+up (28L) : %6.2f ms (%4.1f%%)\n"
        "  lm_head+argmax    : %6.2f ms (%4.1f%%)\n",
        tokens, tot, tot > 0 ? 1000.0 / tot : 0.0,
        embed_ms * inv, 100.0 * embed_ms * inv / std::max(tot, 1e-6),
        gdp_ms * inv, 100.0 * gdp_ms * inv / std::max(tot, 1e-6),
        dsa_ms * inv, 100.0 * dsa_ms * inv / std::max(tot, 1e-6),
        dense_shared_ms * inv, 100.0 * dense_shared_ms * inv / std::max(tot, 1e-6),
        moe_router_down_ms * inv, 100.0 * moe_router_down_ms * inv / std::max(tot, 1e-6),
        moe_dma_wait_ms * inv, 100.0 * moe_dma_wait_ms * inv / std::max(tot, 1e-6),
        moe_mkcp_up_ms * inv, 100.0 * moe_mkcp_up_ms * inv / std::max(tot, 1e-6),
        lm_head_ms * inv, 100.0 * lm_head_ms * inv / std::max(tot, 1e-6));
    std::fflush(stdout);
}

void PerfProfile::print_prefill() const {
    if (pf_tokens <= 0) return;
    double tot = pf_embed_ms + pf_gdp_ms + pf_dsa_ms + pf_wide_ms + pf_dense_shared_ms +
                 pf_moe_router_ms + pf_moe_hits_ms + pf_moe_dma_ms + pf_moe_miss_ms +
                 pf_moe_up_ms + pf_lm_head_ms;
    auto row = [&](const char* name, double ms) {
        std::printf("  %-18s: %8.1f ms (%5.1f%%)\n", name, ms, tot > 0 ? 100.0 * ms / tot : 0.0);
    };
    std::printf("\n=== Prefill Phase Breakdown (%d toks, total %.1f ms -> %.2f tok/s) ===\n",
        pf_tokens, tot, tot > 0 ? 1000.0 * pf_tokens / tot : 0.0);
    row("embed", pf_embed_ms);
    row("gdp (proj)", pf_gdp_ms);
    row("dsa", pf_dsa_ms);
    row("wide/norms", pf_wide_ms);
    row("dense+shared", pf_dense_shared_ms);
    row("moe_router+down", pf_moe_router_ms);
    row("moe_hits(gpu)", pf_moe_hits_ms);
    row("moe_miss_dma", pf_moe_dma_ms);
    row("moe_miss(gpu)", pf_moe_miss_ms);
    row("moe_up/reduce", pf_moe_up_ms);
    row("lm_head", pf_lm_head_ms);
    std::printf("  moe_host(group)   : %8.1f ms\n", pf_moe_host_ms);
    std::fflush(stdout);
}

TrexEngine::TrexEngine() = default;

TrexEngine::~TrexEngine() {
    unload();
}

void TrexEngine::free_state_and_scratch() {
    if (hybrid_ctl_) {
        hybrid_ctl_->stop();
        delete hybrid_ctl_;
        hybrid_ctl_ = nullptr;
    }
    if (h_lat_cpu_)     { cudaFreeHost(h_lat_cpu_);     h_lat_cpu_ = nullptr; }
    if (h_y2_cpu_)      { cudaFreeHost(h_y2_cpu_);      h_y2_cpu_ = nullptr; }
    if (h_lat_layer_)   { cudaFreeHost(h_lat_layer_);   h_lat_layer_ = nullptr; }
    if (h_y2_layer_)    { cudaFreeHost(h_y2_layer_);    h_y2_layer_ = nullptr; }
    if (h_flags_data_)  { cudaFreeHost(h_flags_data_);  h_flags_data_ = nullptr; }
    if (h_flags_done_)  { cudaFreeHost(h_flags_done_);  h_flags_done_ = nullptr; }
    if (h_flag_abort_)  { cudaFreeHost(h_flag_abort_);  h_flag_abort_ = nullptr; }
    if (ctrl_)          { cudaStreamDestroy(ctrl_);     ctrl_ = nullptr; }
    hybrid_layer_seq_.clear();
    free_drafter();
    for (int slot = 0; slot < std::max(slots(), 1); ++slot) {
        if (slot < slots()) use_slot(slot);
        for (auto*& p : gdp_state_)  cu_free(p);
        for (auto*& p : gdp_q_hist_) cu_free(p);
        for (auto*& p : gdp_k_hist_) cu_free(p);
        for (auto*& p : gdp_v_hist_) cu_free(p);
        gdp_state_.clear(); gdp_q_hist_.clear(); gdp_k_hist_.clear(); gdp_v_hist_.clear();

        for (auto*& p : dsa_k_cache_)     cu_free(p);
        for (auto*& p : dsa_v_cache_)     cu_free(p);
        for (auto*& p : dsa_idx_k_cache_) cu_free(p);
        dsa_k_cache_.clear(); dsa_v_cache_.clear(); dsa_idx_k_cache_.clear();
    }
    parked_.clear();
    slot_ = 0;

    cu_free(d_idx_scores_);
    if (h_idx_scores_) { cudaFreeHost(h_idx_scores_); h_idx_scores_ = nullptr; }
    cu_free(d_topk_idx_);

    if (h_emb_bf16_) { cudaFreeHost(h_emb_bf16_); h_emb_bf16_ = nullptr; }
    cu_free(d_emb_); cu_free(d_streams_); cu_free(d_in_); cu_free(d_sc_);
    cu_free(d_upd_); cu_free(d_sh_out_);
    // d_ffn_h_, d_gq/k/v/gate/y, d_dq/k/v/a/iq_in/iq/ik/iw are aliased inside d_mixer_ffn_pool_
    cu_free(d_mixer_ffn_pool_);
    mixer_ffn_pool_bytes_ = 0;
    d_ffn_h_ = nullptr;
    d_gq_ = d_gk_ = d_gv_ = d_gq2_ = d_gk2_ = d_gv2_ = d_ggate_ = d_gy_ = nullptr;
    d_dq_ = d_dk_ = d_dv_ = d_da_ = d_iq_in_ = d_iq_ = nullptr;
    d_ik_ = d_iw_ = nullptr;
    cu_free(d_gdecay_); cu_free(d_gbeta_);
    cu_free(d_wy_ws_);

    cu_free(d_rlogits_); cu_free(d_rids_); cu_free(d_rw_);
    if (h_rids_) { cudaFreeHost(h_rids_); h_rids_ = nullptr; }
    cu_free(d_lat_in_); cu_free(d_lat_i8_); cu_free(d_lat_sc_);
    if (h_desc1_) { cudaFreeHost(h_desc1_); h_desc1_ = nullptr; }
    if (h_desc2_) { cudaFreeHost(h_desc2_); h_desc2_ = nullptr; }
    cu_free(d_desc1_); cu_free(d_desc2_);
    if (h_v2_desc1_) { cudaFreeHost(h_v2_desc1_); h_v2_desc1_ = nullptr; }
    if (h_v2_desc2_) { cudaFreeHost(h_v2_desc2_); h_v2_desc2_ = nullptr; }
    cu_free(d_v2_desc1_); cu_free(d_v2_desc2_);
    if (h_runs_) { cudaFreeHost(h_runs_); h_runs_ = nullptr; }
    cu_free(d_runs_);
    cu_free(d_v2_xi8_); cu_free(d_v2_xsc_); cu_free(d_v2_hsc_);
    cu_free(d_dense_xi8_); cu_free(d_dense_xsc_);
    if (h_jtok_) { cudaFreeHost(h_jtok_); h_jtok_ = nullptr; }
    if (h_jslot_) { cudaFreeHost(h_jslot_); h_jslot_ = nullptr; }
    cu_free(d_jtok_); cu_free(d_jslot_); cu_free(d_moe_acc_);
    cu_free(d_u_rot_); cu_free(d_v_i8_); cu_free(d_v_sc64_); cu_free(d_y2_); cu_free(d_lat_out_);

    cu_free(d_logits_);
    if (h_logits_) { cudaFreeHost(h_logits_); h_logits_ = nullptr; }
    cu_free(d_am_val_); cu_free(d_am_idx_);
    if (h_argmax_) { cudaFreeHost(h_argmax_); h_argmax_ = nullptr; }

    if (router_ev_) { cudaEventDestroy(router_ev_); router_ev_ = nullptr; }
    if (dma_ev_)    { cudaEventDestroy(dma_ev_);    dma_ev_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (stage_ev_[i])      { cudaEventDestroy(stage_ev_[i]);      stage_ev_[i] = nullptr; }
        if (stage_done_ev_[i]) { cudaEventDestroy(stage_done_ev_[i]); stage_done_ev_[i] = nullptr; }
    }
    if (compute_)   { cudaStreamDestroy(compute_);  compute_ = nullptr; }
    if (dma_)       { cudaStreamDestroy(dma_);      dma_ = nullptr; }
    state_vram_bytes_ = 0;
}

void TrexEngine::unload() {
    if (loaded_ && !opts_.profile_path.empty()) {
        cache_.save_profile(opts_.profile_path);
    }
    cache_.destroy();
    free_state_and_scratch();
    data_.release();
    loaded_ = false;
    pos_ = 0;
}

bool TrexEngine::alloc_state_and_scratch() {
    state_vram_bytes_ = 0;
    const auto& p = data_.params();
    max_ctx_ = opts_.max_ctx;

    TREX_CU(cudaStreamCreateWithFlags(&compute_, cudaStreamNonBlocking));
    TREX_CU(cudaStreamCreateWithFlags(&dma_,     cudaStreamNonBlocking));
    TREX_CU(cudaEventCreateWithFlags(&router_ev_, cudaEventDisableTiming));
    TREX_CU(cudaEventCreateWithFlags(&dma_ev_,    cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        TREX_CU(cudaEventCreateWithFlags(&stage_ev_[i],      cudaEventDisableTiming));
        TREX_CU(cudaEventCreateWithFlags(&stage_done_ev_[i], cudaEventDisableTiming));
    }
    bool has_v1 = false, has_v2 = false;
    for (const auto& ml : data_.moe_layers()) {
        if (ml.is_v2) has_v2 = true; else has_v1 = true;
    }
    has_all_v2_ = has_v2 && !has_v1 && !data_.moe_layers().empty();

    // CPU / hybrid MoE host state (pinned; allocated for every model so
    // --verify-cpu-moe can switch modes after load without reallocating).
    {
        const int n_moe_layers = static_cast<int>(data_.moe_layers().size());
        const int topk = p.topk_experts;
        TREX_CU(cudaStreamCreateWithFlags(&ctrl_, cudaStreamNonBlocking));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_lat_cpu_),
            size_t(CPU_PF_MAX_T) * p.expert_latent * sizeof(uint16_t), cudaHostAllocDefault));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_y2_cpu_),
            size_t(CPU_PF_MAX_T * topk) * p.expert_latent * sizeof(float), cudaHostAllocDefault));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_lat_layer_),
            size_t(n_moe_layers) * p.expert_latent * sizeof(uint16_t), cudaHostAllocDefault));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_y2_layer_),
            size_t(n_moe_layers) * topk * p.expert_latent * sizeof(float), cudaHostAllocDefault));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_flags_data_),
            size_t(n_moe_layers) * 16 * sizeof(uint32_t), cudaHostAllocMapped));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_flags_done_),
            size_t(n_moe_layers) * 16 * sizeof(uint32_t), cudaHostAllocMapped));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_flag_abort_),
            16 * sizeof(uint32_t), cudaHostAllocMapped));
        std::memset(h_flags_data_, 0, size_t(n_moe_layers) * 16 * sizeof(uint32_t));
        std::memset(h_flags_done_, 0, size_t(n_moe_layers) * 16 * sizeof(uint32_t));
        std::memset(h_flag_abort_, 0, 16 * sizeof(uint32_t));
        hybrid_layer_seq_.assign(n_moe_layers, 0);
    }

    int n_gdp = 0, n_dsa = 0;
    for (const auto& b : data_.blocks()) {
        if (b.is_dsa) n_dsa++;
        else          n_gdp++;
    }

    parked_.assign(std::max(opts_.slots, 1), SlotState{});
    slot_ = 0;
    for (int slot = 0; slot < slots(); ++slot) {
        use_slot(slot);
        gdp_state_.resize(n_gdp, nullptr);
        gdp_q_hist_.resize(n_gdp, nullptr);
        gdp_k_hist_.resize(n_gdp, nullptr);
        gdp_v_hist_.resize(n_gdp, nullptr);
        for (int i = 0; i < n_gdp; ++i) {
            if (!cu_alloc(&gdp_state_[i],  24 * 128 * 64, state_vram_bytes_)) return false;
            if (!cu_alloc(&gdp_q_hist_[i], 3072 * 3,      state_vram_bytes_)) return false;
            if (!cu_alloc(&gdp_k_hist_[i], 9216 * 3,      state_vram_bytes_)) return false;
            if (!cu_alloc(&gdp_v_hist_[i], 4608 * 3,      state_vram_bytes_)) return false;
        }

        dsa_k_cache_.resize(n_dsa, nullptr);
        dsa_v_cache_.resize(n_dsa, nullptr);
        dsa_idx_k_cache_.resize(n_dsa, nullptr);
        for (int i = 0; i < n_dsa; ++i) {
            if (!cu_alloc(&dsa_k_cache_[i],     size_t(max_ctx_) * 256, state_vram_bytes_)) return false;
            if (!cu_alloc(&dsa_v_cache_[i],     size_t(max_ctx_) * 256, state_vram_bytes_)) return false;
            if (!cu_alloc(&dsa_idx_k_cache_[i], size_t(max_ctx_) * 128, state_vram_bytes_)) return false;
        }
    }
    use_slot(0);

    if (!cu_alloc(&d_idx_scores_, size_t(DSA_SUB_T) * max_ctx_, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_topk_idx_,   size_t(DSA_SUB_T) * p.dsa_topk, state_vram_bytes_)) return false;
    h_topk_idx_.resize(p.dsa_topk);

    TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_emb_bf16_), size_t(MAX_PF_T) * p.dim * 2, cudaHostAllocDefault));
    if (!cu_alloc(&d_emb_,     size_t(MAX_PF_T) * p.dim,     state_vram_bytes_)) return false;
    if (!cu_alloc(&d_streams_, size_t(MAX_PF_T) * 3 * p.dim, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_in_,      size_t(MAX_PF_T) * p.dim,     state_vram_bytes_)) return false;
    if (!cu_alloc(&d_sc_,      size_t(MAX_PF_T) * p.dim,     state_vram_bytes_)) return false;
    if (!cu_alloc(&d_upd_,     size_t(MAX_PF_T) * p.dim,     state_vram_bytes_)) return false;
    if (!cu_alloc(&d_sh_out_,  size_t(MAX_PF_T) * p.dim,     state_vram_bytes_)) return false;

    // Aliased mixer/FFN pool: GDP (in-place conv1d) = 39 MiB, DSA = 18 MiB, FFN = 24 MiB -> 40 MiB total.
    mixer_ffn_pool_bytes_ = size_t(MAX_PF_T) * (3072 + 9216 + 4608 + 1536 + 1536) * 2;
    if (!cu_alloc(&d_mixer_ffn_pool_, mixer_ffn_pool_bytes_, state_vram_bytes_)) return false;
    auto carve_bf16 = [](uint8_t* base, size_t& off, size_t count) -> __nv_bfloat16* {
        off = (off + 255u) & ~size_t(255u);
        auto* ptr = reinterpret_cast<__nv_bfloat16*>(base + off);
        off += count * sizeof(__nv_bfloat16);
        return ptr;
    };
    auto carve_f32 = [](uint8_t* base, size_t& off, size_t count) -> float* {
        off = (off + 255u) & ~size_t(255u);
        auto* ptr = reinterpret_cast<float*>(base + off);
        off += count * sizeof(float);
        return ptr;
    };
    {
        size_t o = 0;
        d_gq_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 3072);
        d_gk_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 9216);
        d_gv_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 4608);
        d_ggate_ = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 1536);
        d_gy_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 1536);
        d_gq2_   = d_gq_; // conv1d runs in-place!
        d_gk2_   = d_gk_;
        d_gv2_   = d_gv_;
    }
    {
        size_t o = 0;
        d_dq_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 4096);
        d_da_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 4096);
        d_dk_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 256);
        d_dv_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 256);
        d_iq_in_ = carve_bf16(d_mixer_ffn_pool_, o, size_t(DSA_SUB_T) * p.dim);
        d_iq_    = carve_bf16(d_mixer_ffn_pool_, o, size_t(DSA_SUB_T) * 512);
        d_ik_    = carve_f32 (d_mixer_ffn_pool_, o, size_t(MAX_PF_T) * 128);
        d_iw_    = carve_f32 (d_mixer_ffn_pool_, o, size_t(DSA_SUB_T) * 4);
    }
    d_ffn_h_ = reinterpret_cast<__nv_bfloat16*>(d_mixer_ffn_pool_);

    if (!cu_alloc(&d_gdecay_, size_t(MAX_PF_T) * 24,   state_vram_bytes_)) return false;
    if (!cu_alloc(&d_gbeta_,  size_t(MAX_PF_T) * 72,   state_vram_bytes_)) return false;
    if (use_wy_gdp_) {
        if (!cu_alloc(&d_wy_ws_, size_t(8) * 24 * GDP_WY_STRIDE_F32, state_vram_bytes_)) return false;
    }

    if (!cu_alloc(&d_rlogits_, size_t(MAX_PF_T) * p.num_experts, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_rids_,    MAX_PF_JOBS, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_rw_,      MAX_PF_JOBS, state_vram_bytes_)) return false;
    TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_rids_), size_t(MAX_PF_JOBS) * sizeof(int32_t), cudaHostAllocMapped));
    if (!cu_alloc(&d_lat_in_,  size_t(MAX_PF_T) * p.expert_latent, state_vram_bytes_)) return false;
    if (has_v1) {
        if (!cu_alloc(&d_lat_i8_,  size_t(CPU_PF_MAX_T) * p.expert_latent, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_lat_sc_,  CPU_PF_MAX_T, state_vram_bytes_)) return false;
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_desc1_), size_t(V1_MAX_JOBS) * sizeof(ExpertDescW1), cudaHostAllocDefault));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_desc2_), size_t(V1_MAX_JOBS) * sizeof(ExpertDescW2), cudaHostAllocDefault));
        if (!cu_alloc(&d_desc1_,   V1_MAX_JOBS, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_desc2_,   V1_MAX_JOBS, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_u_rot_,   size_t(V1_MAX_JOBS) * p.expert_hidden, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_v_sc64_,  size_t(V1_MAX_JOBS) * (p.expert_hidden / 64), state_vram_bytes_)) return false;
    }
    if (has_v2) {
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_v2_desc1_), size_t(MAX_PF_JOBS) * sizeof(ExpertDescV2W1), cudaHostAllocDefault));
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_v2_desc2_), size_t(MAX_PF_JOBS) * sizeof(ExpertDescV2W2), cudaHostAllocDefault));
        if (!cu_alloc(&d_v2_desc1_, MAX_PF_JOBS, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_v2_desc2_, MAX_PF_JOBS, state_vram_bytes_)) return false;
        TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_runs_), size_t(MAX_PF_JOBS) * sizeof(RunV2), cudaHostAllocDefault));
        if (!cu_alloc(&d_runs_,    MAX_PF_JOBS, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_v2_xi8_,  size_t(WAVE_MAX_JOBS) * p.expert_latent, state_vram_bytes_)) return false;
        if (!cu_alloc(&d_v2_xsc_,  size_t(WAVE_MAX_JOBS) * (p.expert_latent / 64), state_vram_bytes_)) return false;
        if (!cu_alloc(&d_v2_hsc_,  size_t(WAVE_MAX_JOBS) * (p.expert_hidden / 64), state_vram_bytes_)) return false;
    }
    TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_jtok_),  size_t(MAX_PF_JOBS) * sizeof(int32_t), cudaHostAllocDefault));
    TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_jslot_), size_t(MAX_PF_JOBS) * sizeof(int32_t), cudaHostAllocDefault));
    if (!cu_alloc(&d_jtok_,    MAX_PF_JOBS, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_jslot_,   MAX_PF_JOBS, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_moe_acc_, size_t(MAX_PF_T) * p.expert_latent, state_vram_bytes_)) return false;
    const size_t wave_jobs = has_v1 ? size_t(V1_MAX_JOBS) : size_t(WAVE_MAX_JOBS);
    if (!cu_alloc(&d_v_i8_,    wave_jobs * p.expert_hidden, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_y2_,      wave_jobs * p.expert_latent, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_lat_out_, size_t(MAX_PF_T) * p.expert_latent, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_dense_xi8_, size_t(64) * 12288, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_dense_xsc_, size_t(64) * 192,   state_vram_bytes_)) return false;

    if (!cu_alloc(&d_logits_, p.vocab_size, state_vram_bytes_)) return false;
    TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_logits_), size_t(p.vocab_size) * sizeof(float), cudaHostAllocDefault));
    if (!cu_alloc(&d_am_val_, 256, state_vram_bytes_)) return false;
    if (!cu_alloc(&d_am_idx_, 256, state_vram_bytes_)) return false;
    TREX_CU(cudaHostAlloc(reinterpret_cast<void**>(&h_argmax_), sizeof(int32_t), cudaHostAllocMapped));

    return true;
}

// Pick the device and fail early, with a reason, on hardware the kernels cannot run on.
static bool select_gpu(int device) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0) {
        std::fprintf(stderr, "[t-rex] No usable NVIDIA GPU: %s. Install a current NVIDIA driver.\n",
            e != cudaSuccess ? cudaGetErrorString(e) : "none found");
        return false;
    }
    if (device < 0 || device >= count) {
        std::fprintf(stderr, "[t-rex] --device %d does not exist (%d GPU(s) found)\n", device, count);
        return false;
    }
    cudaDeviceProp prop{};
    if ((e = cudaSetDevice(device)) != cudaSuccess || (e = cudaGetDeviceProperties(&prop, device)) != cudaSuccess) {
        std::fprintf(stderr, "[t-rex] Cannot use GPU %d: %s\n", device, cudaGetErrorString(e));
        return false;
    }
    std::printf("[t-rex] GPU %d: %s (compute capability %d.%d, %.1f GiB)\n",
        device, prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1073741824.0);
    if (prop.major < 8) {
        std::fprintf(stderr, "[t-rex] This GPU is too old: an RTX 30 series card or newer is needed\n");
        return false;
    }
    return true;
}

bool TrexEngine::load(const std::string& model_dir, const EngineOptions& opts) {
    unload();
    opts_ = opts;
    if (!select_gpu(opts_.device)) return false;
    mkcp_init_tables();
    gdp_dsa_init_tables();
    if (cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        std::fprintf(stderr, "[t-rex] GPU setup failed: %s. Update the NVIDIA driver.\n", cudaGetErrorString(ce));
        return false;
    }

    // Plan VRAM before loading: core, then state and scratch, then the expert cache.
    size_t free0 = 0, total_b = 0;
    gpu_mem_info(&free0, &total_b);
    const size_t limit_b = size_t(std::max(opts_.vram_limit_mb, 0)) << 20;
    if (limit_b) total_b = std::min(total_b, limit_b);
    const int reserve_mb = opts_.vram_reserve_mb >= 0 ? opts_.vram_reserve_mb
                         : (total_b <= (size_t(6656) << 20) ? 256 : 384);
    const size_t reserve_b = size_t(reserve_mb) << 20;
    auto avail = [&](size_t free_now) {
        if (!limit_b) return free_now;
        const size_t used = free0 > free_now ? free0 - free_now : 0;
        return std::min(free_now, limit_b > used ? limit_b - used : 0);
    };
    // Fixed state and scratch (~121 MiB measured), 16 staging slots (~43 MiB) and the attention
    // cache, which grows with the context (8 DSA layers).
    const size_t state_b = (size_t(128 + 48) << 20) + size_t(opts_.max_ctx) * (8 * 1280 + 256) +
        size_t(std::max(opts_.slots, 1) - 1) * ((size_t(24) << 20) + size_t(opts_.max_ctx) * 8 * 768) +
        (opts_.draft_path.empty() ? 0 : (size_t(400) << 20) + size_t(std::max(opts_.slots, 1)) * (size_t(80) << 20));
    LoadOptions lo;
    lo.host_mode = opts_.host_mode;
    lo.vram_core_budget = avail(free0) > reserve_b + state_b ? avail(free0) - reserve_b - state_b : 0;

    std::string params_path, tekken_path;
    if (!data_.load(model_dir, params_path, tekken_path, lo)) return false;
    if (!data_.embedded_tekken_json().empty()) {
        const auto& tj = data_.embedded_tekken_json();
        bool ok = tok_.load_from_memory(tj.data(), tj.size());
        data_.clear_embedded_tekken_json();
        if (!ok) return false;
    } else {
        if (!tok_.load(tekken_path)) return false;
    }
    if (!alloc_state_and_scratch()) {
        std::fprintf(stderr, "[t-rex] Not enough VRAM for the working buffers: close other GPU programs or lower --ctx\n");
        return false;
    }
    // Before the expert cache, which takes whatever VRAM is left.
    if (!opts_.draft_path.empty() && !load_drafter()) return false;

    size_t free_b = 0, total_now = 0;
    gpu_mem_info(&free_b, &total_now);
    free_b = avail(free_b);
    size_t cache_budget = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    if (!cache_.init(data_.moe_layers(), cache_budget, data_.max_expert_slab_bytes(),
                     data_.params().topk_experts, dma_, opts_.profile_path)) {
        return false;
    }

    if (opts_.cpu_moe != 0 && !has_all_v2_) {
        std::fprintf(stderr, "[t-rex] --cpu-moe/--hybrid-moe requires NCQ-v2-CPTC16 layers; disabling CPU MoE\n");
        opts_.cpu_moe = 0;
    }
    set_cpu_moe_mode(opts_.cpu_moe);

    for (int slot = slots() - 1; slot >= 0; --slot) {
        use_slot(slot);
        reset();
    }
    perf_.reset();
    loaded_ = true;
    print_memory_summary();
    return true;
}

void TrexEngine::set_cpu_moe_mode(int mode) {
    if (mode < 0 || mode > 2) mode = 0;
    if (mode != 0 && !has_all_v2_) {
        std::fprintf(stderr, "[t-rex] CPU/hybrid MoE unavailable for this model (needs NCQ-v2-CPTC16)\n");
        mode = 0;
    }
    opts_.cpu_moe = mode;
    cpu::cpu_moe_set_threads(opts_.cpu_threads);
    cpu::cpu_moe_set_wide(opts_.cpu_wide);
    handoff::set_memops_enabled(opts_.moe_memops);
    if (mode != 0) cpu::pool_init(opts_.cpu_threads);
    if (mode == 2) {
        if (!hybrid_ctl_) hybrid_ctl_ = new HybridMoeController();
        hybrid_ctl_->start(opts_.cpu_threads);
    } else if (hybrid_ctl_) {
        hybrid_ctl_->stop();
        delete hybrid_ctl_;
        hybrid_ctl_ = nullptr;
    }
}

void TrexEngine::swap_state(SlotState& s) {
    gdp_state_.swap(s.gdp);
    gdp_q_hist_.swap(s.q_hist);
    gdp_k_hist_.swap(s.k_hist);
    gdp_v_hist_.swap(s.v_hist);
    dsa_k_cache_.swap(s.dsa_k);
    dsa_v_cache_.swap(s.dsa_v);
    dsa_idx_k_cache_.swap(s.dsa_idx);
    std::swap(pos_, s.pos);
}

void TrexEngine::use_slot(int slot) {
    if (slot == slot_ || slot < 0 || slot >= slots()) return;
    swap_state(parked_[slot_]);
    swap_state(parked_[slot]);
    slot_ = slot;
}

void TrexEngine::reset() {
    for (size_t i = 0; i < gdp_state_.size(); ++i) {
        cudaMemsetAsync(gdp_state_[i],  0, size_t(24 * 128 * 64) * sizeof(float), compute_);
        cudaMemsetAsync(gdp_q_hist_[i], 0, size_t(3072 * 3) * sizeof(float), compute_);
        cudaMemsetAsync(gdp_k_hist_[i], 0, size_t(9216 * 3) * sizeof(float), compute_);
        cudaMemsetAsync(gdp_v_hist_[i], 0, size_t(4608 * 3) * sizeof(float), compute_);
    }
    cudaStreamSynchronize(compute_);
    pos_ = 0;
    if (slot_ < static_cast<int>(spec_.size())) {
        spec_[slot_].ran.clear();
        spec_[slot_].used = 0;
    }
    cache_.reset_stats();
}

void TrexEngine::print_memory_summary() const {
    size_t free_b = 0, total_b = 0;
    gpu_mem_info(&free_b, &total_b);
    std::printf("[t-rex] Ready | VRAM total=%.2f GiB free=%.2f GiB | core=%.3f GB state=%.1f MiB cache=%.1f MiB (%d hot) | RAM emb=%.3f GB MoE=%.3f GB | max_ctx=%d\n",
        total_b / 1073741824.0, free_b / 1073741824.0,
        data_.vram_non_expert_bytes() / 1e9,
        state_vram_bytes_ / 1048576.0,
        (cache_.cache_bytes() + cache_.stage_bytes()) / 1048576.0,
        cache_.cached_experts(),
        data_.ram_tok_emb_bytes() / 1e9,
        data_.ram_moe_bytes() / 1e9,
        max_ctx_);
    if (data_.host_non_expert_bytes() || data_.mapped_moe_layers()) {
        std::printf("[t-rex] Low-memory mode: core in system RAM=%.3f GB, file-mapped expert layers=%d\n",
            data_.host_non_expert_bytes() / 1e9, data_.mapped_moe_layers());
    }
    std::fflush(stdout);
}

int32_t TrexEngine::add_embeddings(std::vector<uint16_t> rows) {
    const int32_t n = static_cast<int32_t>(rows.size() / size_t(data_.params().dim));
    std::lock_guard<std::mutex> lock(added_->lock);
    const int32_t first = added_->next_id;
    added_->next_id -= n;
    added_->rows[first] = std::move(rows);
    return first;
}

bool TrexEngine::has_embeddings(int32_t first_id) const {
    std::lock_guard<std::mutex> lock(added_->lock);
    return added_->rows.count(first_id) != 0;
}

void TrexEngine::remove_embeddings(int32_t first_id) {
    std::lock_guard<std::mutex> lock(added_->lock);
    added_->rows.erase(first_id);
}

void TrexEngine::input_row(int32_t id, uint16_t* out) const {
    if (id >= 0) { data_.decode_embedding_row(id, out); return; }
    const size_t dim = size_t(data_.params().dim);
    std::lock_guard<std::mutex> lock(added_->lock);
    // Blocks of ids run downwards, so the block holding `id` has the smallest key >= id.
    auto it = added_->rows.lower_bound(id);
    if (it != added_->rows.end()) {
        const size_t row = size_t(it->first - id);
        if ((row + 1) * dim <= it->second.size()) {
            std::memcpy(out, it->second.data() + row * dim, dim * sizeof(uint16_t));
            return;
        }
    }
    std::memset(out, 0, dim * sizeof(uint16_t));
}
const float* TrexEngine::forward_token_impl(int32_t tok_id, int logits_mode, StepStats* stats, int32_t* out_greedy) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t h0 = cache_.hits(), m0 = cache_.misses(), e0 = cache_.evicts();
    const bool prof = opts_.profile_perf;
    auto pmark = [&]() {
        if (prof) cudaStreamSynchronize(compute_);
        return std::chrono::steady_clock::now();
    };
    auto pstop = [&](double& acc, std::chrono::steady_clock::time_point tp_start) {
        if (prof) {
            cudaStreamSynchronize(compute_);
            acc += ms_since(tp_start);
        }
    };

    const auto& p = data_.params();
    const auto& blocks = data_.blocks();
    const auto& bws = data_.block_weights();
    const auto& moe_layers = data_.moe_layers();

    if (pos_ >= max_ctx_) {
        std::fprintf(stderr, "[t-rex] Context limit %d reached!\n", max_ctx_);
        return nullptr;
    }

    auto tp = pmark();
    input_row(tok_id, h_emb_bf16_);
    cudaMemcpyAsync(d_emb_, h_emb_bf16_, size_t(p.dim) * 2, cudaMemcpyHostToDevice, compute_);
    launch_wide_init(d_streams_, d_emb_, p.dim, 1, compute_);
    pstop(perf_.embed_ms, tp);

    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const auto& b = blocks[bi];
        const auto& w = bws[bi];

        launch_wide_read_rmsnorm(
            d_streams_,
            static_cast<const __nv_bfloat16*>(w.attn_read_logit.ptr),
            static_cast<const __nv_bfloat16*>(w.attn_norm.ptr),
            d_in_, p.dim, p.norm_eps, 1, compute_);

        bool moe_dma_active = false;
        bool moe_is_v2 = (b.ffn_type == 2) ? moe_layers[b.moe_idx].is_v2 : false;
        int  moe_lbits = 12;
        const bool overlap_deferred_sync = (!prof) && (!b.is_dsa || (pos_ + 1 <= p.dsa_topk));
        auto dispatch_moe_dma = [&]() {
            cudaEventSynchronize(router_ev_);
            const int topk = p.topk_experts;
            if (moe_is_v2 && opts_.cpu_moe == 1) {
                // All routed experts on the CPU (RC1 CPU-only MoE fallback).
                const auto& ml = moe_layers[b.moe_idx];
                const int mi = b.moe_idx;
                const size_t lat_stride = static_cast<size_t>(p.expert_latent);
                uint16_t* h_lat = h_lat_layer_ + static_cast<size_t>(mi) * lat_stride;
                float* h_y2 = h_y2_layer_ + static_cast<size_t>(mi) * topk * lat_stride;
                if (cudaMemcpy(h_lat, d_lat_in_, lat_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    std::fprintf(stderr, "[t-rex] CPU-MoE lat_in D2H failed\n");
                    return;
                }
                cpu::CpuMoEExpert experts[16];
                cpu::CpuMoEJob jobs[16];
                for (int s = 0; s < topk; ++s) {
                    const int e = h_rids_[s];
                    experts[s] = make_cpu_expert(ml, ml.experts[e]);
                    jobs[s].expert = &experts[s];
                    jobs[s].tok_idx = 0;
                }
                cpu::cpu_moe_forward(jobs, topk, h_lat, static_cast<int>(lat_stride),
                                     h_y2, opts_.cpu_threads);
                cudaMemcpyAsync(d_y2_, h_y2, size_t(topk) * lat_stride * sizeof(float),
                                cudaMemcpyHostToDevice, compute_);
                moe_n_hits_ = topk;
                moe_n_misses_ = 0;
                moe_dma_active = false;
                return;
            }
            if (moe_is_v2 && opts_.cpu_moe == 2) {
                // Hybrid decode: GPU cache hits run normally; cold misses are
                // computed concurrently by the persistent CPU controller and
                // handed off through pinned flags (stream wait/write memops).
                const auto& ml = moe_layers[b.moe_idx];
                const int mi = b.moe_idx;
                bool hit_flags[16] = {};
                int miss_ids[16];
                int miss_orig[16];
                const int n_miss = cache_.plan_experts_v2(
                    mi, h_rids_, topk, hit_flags, h_v2_desc1_, h_v2_desc2_, miss_ids);
                const int n_hit = topk - n_miss;
                int hc = 0, mc = 0;
                for (int i = 0; i < topk; ++i) {
                    if (hit_flags[i]) {
                        moe_job_map_[hc] = i;
                        moe_meta_hit_.d1[hc] = h_v2_desc1_[hc];
                        moe_meta_hit_.d2[hc] = h_v2_desc2_[hc];
                        hc++;
                    } else {
                        miss_orig[mc++] = i;
                    }
                }
                for (int j = 0; j < n_miss; ++j) moe_job_map_[n_hit + j] = miss_orig[j];
                moe_n_hits_ = n_hit;
                moe_n_misses_ = n_miss;
                moe_dma_active = false;
                hybrid_cpu_jobs_ += static_cast<uint64_t>(n_miss);
                if (n_miss > 0 && hybrid_ctl_) {
                    const size_t lat_stride = static_cast<size_t>(p.expert_latent);
                    uint16_t* h_lat = h_lat_layer_ + static_cast<size_t>(mi) * lat_stride;
                    float* h_y2 = h_y2_layer_ + static_cast<size_t>(mi) * topk * lat_stride;
                    if (cudaMemcpy(h_lat, d_lat_in_, lat_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        std::fprintf(stderr, "[t-rex] hybrid-MoE lat_in D2H failed\n");
                        return;
                    }
                    uint32_t seq = ++hybrid_seq_;
                    if (seq == 0) seq = ++hybrid_seq_;
                    hybrid_layer_seq_[mi] = seq;
                    uint32_t* data_flag = h_flags_data_ + static_cast<size_t>(mi) * 16;
                    uint32_t* done_flag = h_flags_done_ + static_cast<size_t>(mi) * 16;
                    HybridMoeRequest req;
                    req.seq = seq;
                    req.n_jobs = n_miss;
                    req.lat = h_lat;
                    req.lat_stride = static_cast<int>(lat_stride);
                    req.y2_out = h_y2;
                    req.data_flag = data_flag;
                    req.done_flag = done_flag;
                    req.experts.resize(n_miss);
                    req.jobs.resize(n_miss);
                    for (int j = 0; j < n_miss; ++j) {
                        req.experts[j] = make_cpu_expert(ml, ml.experts[miss_ids[j]]);
                        req.jobs[j].expert = &req.experts[j];
                        req.jobs[j].tok_idx = 0;
                    }
                    hybrid_ctl_->enqueue(std::move(req));
                    // GPU front-end publishes that the staged input is ready.
                    handoff::flag_write(reinterpret_cast<uintptr_t>(data_flag), seq, ctrl_);
                }
                return;
            }
            if (moe_is_v2) {
                bool hit_flags[16] = {};
                int miss_ids[16];
                int miss_orig[16];
                const int n_miss = cache_.plan_experts_v2(
                    b.moe_idx, h_rids_, topk, hit_flags, h_v2_desc1_, h_v2_desc2_, miss_ids);
                const int n_hit = topk - n_miss;
                int hc = 0, mc = 0;
                for (int i = 0; i < topk; ++i) {
                    if (hit_flags[i]) {
                        moe_job_map_[hc] = i;
                        moe_meta_hit_.d1[hc] = h_v2_desc1_[hc];
                        moe_meta_hit_.d2[hc] = h_v2_desc2_[hc];
                        hc++;
                    } else {
                        miss_orig[mc++] = i;
                    }
                }
                if (n_miss > 0) {
                    cache_.stage_miss_experts_v2(b.moe_idx, h_rids_, topk, miss_ids, n_miss,
                        h_v2_desc1_ + n_hit, h_v2_desc2_ + n_hit, dma_, dma_ev_);
                    for (int j = 0; j < n_miss; ++j) {
                        moe_job_map_[n_hit + j] = miss_orig[j];
                        moe_meta_miss_.d1[j] = h_v2_desc1_[n_hit + j];
                        moe_meta_miss_.d2[j] = h_v2_desc2_[n_hit + j];
                    }
                } else {
                    cache_.stage_miss_experts_v2(b.moe_idx, h_rids_, topk, miss_ids, 0,
                        nullptr, nullptr, dma_, dma_ev_);
                }
                moe_n_hits_ = n_hit;
                moe_n_misses_ = n_miss;
            } else {
                cache_.prepare_experts_async(b.moe_idx, h_rids_, topk, h_desc1_, h_desc2_, dma_, dma_ev_);
                cudaMemcpyAsync(d_desc1_, h_desc1_, size_t(topk) * sizeof(ExpertDescW1), cudaMemcpyHostToDevice, dma_);
                cudaMemcpyAsync(d_desc2_, h_desc2_, size_t(topk) * sizeof(ExpertDescW2), cudaMemcpyHostToDevice, dma_);
                cudaEventRecord(dma_ev_, dma_);
                moe_n_hits_ = topk;
                moe_n_misses_ = 0;
            }
            (void)cudaStreamQuery(dma_);
            moe_lbits = moe_layers[b.moe_idx].experts[h_rids_[0]].w1_lbits;
            moe_dma_active = true;
        };
        if (b.ffn_type == 2) {
            tp = prof ? pmark() : tp;
            launch_wide_read_rmsnorm(
                d_streams_,
                static_cast<const __nv_bfloat16*>(w.shortcut_read_logit.ptr),
                static_cast<const __nv_bfloat16*>(w.shortcut_pre_norm.ptr),
                d_sc_, p.dim, p.norm_eps, 1, compute_);
            if (w.routed_down.is_cptc()) {
                launch_df11_gemv_f32(w.router_gate, d_sc_, d_rlogits_, compute_);
                launch_cptc16_dense_gemv_bf16(w.routed_down.cptc, d_sc_, d_lat_in_, d_dense_xi8_, d_dense_xsc_, compute_);
            } else {
                // Fused gate + down_proj in ONE launch!
                launch_df11_gemv_gate_down(w.router_gate, d_rlogits_, w.routed_down.df11, d_lat_in_, d_sc_, compute_);
            }
            launch_router_topk10_batch(
                d_rlogits_, static_cast<const float*>(w.router_biases.ptr),
                d_rids_, d_rw_, h_rids_, p.routed_scale, 1, compute_);
            cudaEventRecord(router_ev_, compute_);
            if (!moe_is_v2) launch_quantize_x_i8_768(d_lat_in_, d_lat_i8_, d_lat_sc_, 1, compute_);

            if (overlap_deferred_sync) {
                (void)cudaStreamQuery(compute_);
            } else {
                dispatch_moe_dma();
            }
            pstop(perf_.moe_router_down_ms, tp);
        }

        // Mixer (runs IN PARALLEL with MoE PCIe DMA!)
        tp = prof ? pmark() : tp;
        if (!b.is_dsa) {
            int gi = b.gdp_idx;
            if (w.gdp_wq.is_cptc()) {
                launch_cptc16_dense_gemv_multi4_bf16(
                    w.gdp_wq.cptc, d_gq_, w.gdp_wk.cptc, d_gk_,
                    w.gdp_wv.cptc, d_gv_, w.gdp_wo_gate.cptc, d_ggate_,
                    d_in_, compute_);
                launch_df11_gemv_multi2_bf16(
                    w.gdp_w_decay, d_gdecay_, w.gdp_w_beta, d_gbeta_,
                    d_in_, compute_);
            } else {
                // Fused 6-output GDP input projection in ONE launch!
                launch_df11_gemv_multi6_bf16(
                    w.gdp_wq.df11, d_gq_, w.gdp_wk.df11, d_gk_, w.gdp_wv.df11, d_gv_,
                    w.gdp_wo_gate.df11, d_ggate_, w.gdp_w_decay, d_gdecay_, w.gdp_w_beta, d_gbeta_,
                    d_in_, compute_);
            }
            launch_gdp_conv1d_silu_multi3(
                d_gq_, static_cast<const __nv_bfloat16*>(w.gdp_q_conv.ptr), gdp_q_hist_[gi], d_gq2_, 3072,
                d_gk_, static_cast<const __nv_bfloat16*>(w.gdp_k_conv.ptr), gdp_k_hist_[gi], d_gk2_, 9216,
                d_gv_, static_cast<const __nv_bfloat16*>(w.gdp_v_conv.ptr), gdp_v_hist_[gi], d_gv2_, 4608,
                1, compute_);
            launch_gdp_recurrent_onorm_batch(
                d_gq2_, d_gk2_, d_gv2_, d_ggate_, d_gdecay_, d_gbeta_,
                static_cast<const __nv_bfloat16*>(w.gdp_A_log.ptr),
                static_cast<const __nv_bfloat16*>(w.gdp_dt_bias.ptr),
                static_cast<const __nv_bfloat16*>(w.gdp_o_norm.ptr),
                gdp_state_[gi], d_gy_, p.norm_eps, 1, compute_);
            if (w.gdp_wo.is_cptc())
                launch_cptc16_dense_gemv_bf16(w.gdp_wo.cptc, d_gy_, d_upd_, d_dense_xi8_, d_dense_xsc_, compute_);
            else
                launch_df11_gemv_bf16(w.gdp_wo.df11, d_gy_, d_upd_, compute_);
            pstop(perf_.gdp_ms, tp);
        } else {
            int di = b.dsa_idx;
            if (w.dsa_wq.is_cptc()) {
                launch_cptc16_dense_gemv_multi3_bf16(
                    w.dsa_wq.cptc, d_dq_, w.dsa_wk.cptc, d_dk_, w.dsa_wv.cptc, d_dv_,
                    d_in_, compute_);
            } else {
                // Fused 3-output DSA QKV projection in ONE launch!
                launch_int8_gemv_multi3_bf16(w.dsa_wq.i8, d_dq_, w.dsa_wk.i8, d_dk_, w.dsa_wv.i8, d_dv_, d_in_, compute_);
            }
            launch_dsa_kv_append_batch(dsa_k_cache_[di], dsa_v_cache_[di], d_dk_, d_dv_, pos_, 1, compute_);
            launch_bf16_gemv_f32(static_cast<const __nv_bfloat16*>(w.dsa_idx_wk.ptr), 128, p.dim, d_in_, d_ik_, compute_);
            launch_dsa_idx_k_norm_append_batch(
                d_ik_,
                static_cast<const __nv_bfloat16*>(w.dsa_idx_k_norm_w.ptr),
                static_cast<const __nv_bfloat16*>(w.dsa_idx_k_norm_b.ptr),
                dsa_idx_k_cache_[di], pos_, 1, p.dsa_norm_eps, compute_);

            const int seq_len = pos_ + 1;
            if (seq_len <= p.dsa_topk) {
                launch_dsa_mqa_dense_batch(d_dq_, dsa_k_cache_[di], dsa_v_cache_[di], d_da_, pos_, 1, compute_);
            } else {
                launch_layernorm_f32_to_bf16(
                    d_in_,
                    static_cast<const __nv_bfloat16*>(w.dsa_idx_q_in_norm_w.ptr),
                    static_cast<const __nv_bfloat16*>(w.dsa_idx_q_in_norm_b.ptr),
                    d_iq_in_, p.dim, p.dsa_norm_eps, compute_);
                launch_int8_gemv_bf16(w.dsa_idx_wq_b, d_iq_in_, d_iq_, compute_);
                launch_bf16_gemv_f32(static_cast<const __nv_bfloat16*>(w.dsa_idx_weights_proj.ptr), 4, p.dim, d_in_, d_iw_, compute_);
                launch_dsa_idx_score(d_iq_, d_iw_, dsa_idx_k_cache_[di], d_idx_scores_, seq_len, compute_);
                launch_dsa_topk2048_batch(d_idx_scores_, d_topk_idx_, pos_, 1, seq_len, p.dsa_topk, compute_);
                launch_dsa_mqa_sparse(d_dq_, dsa_k_cache_[di], dsa_v_cache_[di], d_topk_idx_, d_da_, p.dsa_topk, compute_);
            }
            if (w.dsa_wo.is_cptc())
                launch_cptc16_dense_gemv_bf16(w.dsa_wo.cptc, d_da_, d_upd_, d_dense_xi8_, d_dense_xsc_, compute_);
            else
                launch_int8_gemv_bf16(w.dsa_wo.i8, d_da_, d_upd_, compute_);
            pstop(perf_.dsa_ms, tp);
        }

        launch_wide_write(
            d_streams_, d_upd_,
            static_cast<const __nv_bfloat16*>(w.attn_write_logit.ptr),
            static_cast<const __nv_bfloat16*>(w.attn_ret_logit.ptr),
            p.dim, p.max_forget, 1, compute_);

        if (b.ffn_type != 0) {
            launch_wide_read_rmsnorm(
                d_streams_,
                static_cast<const __nv_bfloat16*>(w.ffn_read_logit.ptr),
                static_cast<const __nv_bfloat16*>(w.ffn_norm.ptr),
                d_in_, p.dim, p.norm_eps, 1, compute_);

            if (b.ffn_type == 1) {
                tp = prof ? pmark() : tp;
                if (w.dense_w1.is_cptc())
                    launch_cptc16_dense_gemv_bf16_relu2(w.dense_w1.cptc, d_in_, d_ffn_h_, p.clamp_scale, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemv_bf16_relu2(w.dense_w1.i8, d_in_, d_ffn_h_, p.clamp_scale, compute_);
                if (w.dense_w2.is_cptc())
                    launch_cptc16_dense_gemv_bf16(w.dense_w2.cptc, d_ffn_h_, d_upd_, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemv_bf16(w.dense_w2.i8, d_ffn_h_, d_upd_, compute_);
                pstop(perf_.dense_shared_ms, tp);
            } else {
                tp = prof ? pmark() : tp;
                if (w.sh_w1.is_cptc())
                    launch_cptc16_dense_gemv_bf16_relu2(w.sh_w1.cptc, d_in_, d_ffn_h_, p.clamp_scale, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemv_bf16_relu2(w.sh_w1.i8, d_in_, d_ffn_h_, p.clamp_scale, compute_);
                if (w.sh_w2.is_cptc())
                    launch_cptc16_dense_gemv_bf16(w.sh_w2.cptc, d_ffn_h_, d_sh_out_, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemv_bf16(w.sh_w2.i8, d_ffn_h_, d_sh_out_, compute_);
                pstop(perf_.dense_shared_ms, tp);

                if (overlap_deferred_sync) {
                    (void)cudaStreamQuery(compute_);
                    dispatch_moe_dma();
                }

                bool waited = false;
                if (moe_dma_active && (prof || !moe_is_v2)) {
                    tp = prof ? pmark() : tp;
                    cudaStreamWaitEvent(compute_, dma_ev_, 0);
                    if (prof) pstop(perf_.moe_dma_wait_ms, tp);
                    waited = true;
                }
                tp = prof ? pmark() : tp;
                const int topk = p.topk_experts;
                if (moe_is_v2 && opts_.cpu_moe == 1) {
                    // d_y2_ was already filled in slot order by dispatch_moe_dma.
                } else if (moe_is_v2 && opts_.cpu_moe == 2) {
                    const int H = moe_n_hits_;
                    const int M = moe_n_misses_;
                    if (H > 0) {
                        launch_cptc16_prep_x_meta(d_lat_in_, moe_meta_hit_, d_v2_xi8_, d_v2_xsc_, H, compute_);
                        launch_cptc16_fused_w1_g1_meta(moe_meta_hit_, H,
                            d_v2_xi8_, d_v2_xsc_, d_v_i8_, d_v2_hsc_, compute_);
                        launch_cptc16_w2_gemv_meta(moe_meta_hit_, d_v_i8_, d_v2_hsc_, d_y2_, H, compute_);
                        launch_cptc16_w2_epilogue_meta(d_y2_, moe_meta_hit_, H, compute_);
                    }
                    if (M > 0) {
                        const uint32_t seq = hybrid_layer_seq_[b.moe_idx];
                        uint32_t* done_flag = h_flags_done_ + static_cast<size_t>(b.moe_idx) * 16;
                        handoff::flag_wait(reinterpret_cast<uintptr_t>(done_flag), seq,
                                           reinterpret_cast<uintptr_t>(h_flag_abort_), compute_);
                        cudaMemcpyAsync(d_y2_ + size_t(H) * p.expert_latent,
                                        h_y2_layer_ + size_t(b.moe_idx) * topk * p.expert_latent,
                                        size_t(M) * p.expert_latent * sizeof(float),
                                        cudaMemcpyHostToDevice, compute_);
                    }
                } else if (moe_is_v2) {
                    const int H = moe_n_hits_;
                    const int M = moe_n_misses_;
                    if (H > 0) {
                        launch_cptc16_prep_x_meta(d_lat_in_, moe_meta_hit_, d_v2_xi8_, d_v2_xsc_, H, compute_);
                        launch_cptc16_fused_w1_g1_meta(moe_meta_hit_, H,
                            d_v2_xi8_, d_v2_xsc_, d_v_i8_, d_v2_hsc_, compute_);
                        launch_cptc16_w2_gemv_meta(moe_meta_hit_, d_v_i8_, d_v2_hsc_, d_y2_, H, compute_);
                    }
                    if (!waited && M > 0)
                        cudaStreamWaitEvent(compute_, dma_ev_, 0);
                    if (M > 0) {
                        const size_t xoff = size_t(H) * p.expert_latent;
                        int8_t* xi_m = d_v2_xi8_ + xoff;
                        float* xs_m = d_v2_xsc_ + size_t(H) * (p.expert_latent / 64);
                        int8_t* hi_m = d_v_i8_ + size_t(H) * p.expert_hidden;
                        float* hs_m = d_v2_hsc_ + size_t(H) * (p.expert_hidden / 64);
                        float* y2_m = d_y2_ + size_t(H) * p.expert_latent;
                        launch_cptc16_prep_x_meta(d_lat_in_, moe_meta_miss_, xi_m, xs_m, M, compute_);
                        launch_cptc16_fused_w1_g1_meta(moe_meta_miss_, M,
                            xi_m, xs_m, hi_m, hs_m, compute_);
                        launch_cptc16_w2_gemv_meta(moe_meta_miss_, hi_m, hs_m, y2_m, M, compute_);
                    }
                    if (H > 0)
                        launch_cptc16_w2_epilogue_meta(d_y2_, moe_meta_hit_, H, compute_);
                    if (M > 0)
                        launch_cptc16_w2_epilogue_meta(d_y2_ + size_t(H) * p.expert_latent,
                            moe_meta_miss_, M, compute_);
                } else {
                    launch_mkcp_w1_gemv(d_desc1_, d_lat_i8_, d_lat_sc_, d_u_rot_, topk, moe_lbits, compute_);
                    launch_fused_invh256_sqrelu_per64_quant(d_u_rot_, d_desc1_, d_v_i8_, d_v_sc64_, topk, compute_);
                    launch_mkcp_w2_per64_gemv(d_desc2_, d_v_i8_, d_v_sc64_, d_y2_, topk, moe_lbits, compute_);
                }
                launch_moe_weighted_reduce_norm(
                    d_y2_, d_rw_,
                    static_cast<const __nv_bfloat16*>(w.routed_norm.ptr),
                    d_lat_out_, p.norm_eps, compute_,
                    (moe_is_v2 && opts_.cpu_moe != 1) ? moe_job_map_ : nullptr);
                if (w.routed_up.is_cptc())
                    launch_cptc16_dense_gemv_bf16_add(w.routed_up.cptc, d_lat_out_, d_sh_out_, d_upd_, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_df11_gemv_bf16_add(w.routed_up.df11, d_lat_out_, d_sh_out_, d_upd_, compute_);
                pstop(perf_.moe_mkcp_up_ms, tp);
            }

            launch_wide_write(
                d_streams_, d_upd_,
                static_cast<const __nv_bfloat16*>(w.ffn_write_logit.ptr),
                static_cast<const __nv_bfloat16*>(w.ffn_ret_logit.ptr),
                p.dim, p.max_forget, 1, compute_);
        }
    }

    cache_.step_decay();
    pos_++;
    after_forward(1);

    const float* ret = nullptr;
    if (logits_mode != 0) {
        tp = prof ? pmark() : tp;
        launch_wide_read_rmsnorm(
            d_streams_,
            static_cast<const __nv_bfloat16*>(data_.readout_logit().ptr),
            static_cast<const __nv_bfloat16*>(data_.final_norm().ptr),
            d_in_, p.dim, p.norm_eps, 1, compute_);
        if (data_.output_weight().is_cptc())
            launch_cptc16_dense_gemv_f32(data_.output_weight().cptc, d_in_, d_logits_, d_dense_xi8_, d_dense_xsc_, compute_);
        else
            launch_df11_gemv_f32(data_.output_weight().df11, d_in_, d_logits_, compute_);
        if (logits_mode == 1) {
            cudaMemcpyAsync(h_logits_, d_logits_, size_t(p.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, compute_);
            cudaStreamSynchronize(compute_);
            ret = h_logits_;
        } else {
            launch_argmax_f32_2stage(d_logits_, p.vocab_size, d_am_val_, d_am_idx_, h_argmax_, compute_);
            cudaStreamSynchronize(compute_);
            if (out_greedy) *out_greedy = *h_argmax_;
        }
        if (prof) { perf_.lm_head_ms += ms_since(tp); perf_.tokens++; }
    } else {
        cudaStreamSynchronize(compute_);
    }
    if (cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        std::fprintf(stderr, "[t-rex][CUDA ERROR token] %s (pos=%d)\n", cudaGetErrorString(ce), pos_);
        std::fflush(stderr);
    }

    if (stats) {
        stats->tokens += 1;
        stats->elapsed_ms += ms_since(t0);
        stats->hits += (cache_.hits() - h0);
        stats->misses += (cache_.misses() - m0);
        stats->evicts += (cache_.evicts() - e0);
    }
    return ret;
}

const float* TrexEngine::forward_token(int32_t tok_id, bool compute_logits, StepStats* stats) {
    return forward_token_impl(tok_id, compute_logits ? 1 : 0, stats, nullptr);
}

int32_t TrexEngine::forward_token_greedy(int32_t tok_id, StepStats* stats) {
    if (pos_ >= max_ctx_) return -1; // context full
    int32_t tok = 0;
    forward_token_impl(tok_id, 2, stats, &tok);
    return tok;
}

const float* TrexEngine::forward_prefill_chunk(const int32_t* tokens, int T, bool compute_logits, StepStats* stats) {
    if (T <= 0) return nullptr;
    if (T == 1) return forward_token(tokens[0], compute_logits, stats);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t h0 = cache_.hits(), m0 = cache_.misses(), e0 = cache_.evicts();
    const bool prof = opts_.profile_perf;
    const auto& p = data_.params();
    const auto& blocks = data_.blocks();
    const auto& bws = data_.block_weights();
    const auto& moe_layers = data_.moe_layers();
    const int pos0 = pos_;

    enum PfEv { PF_EMBED, PF_GDP, PF_DSA, PF_WIDE, PF_DENSE, PF_MOE_ROUTER, PF_MOE_HITS, PF_MOE_MISS, PF_MOE_UP, PF_LM };
    struct PEv { cudaEvent_t a, b; int ph; };
    std::vector<PEv> pevs;
    auto ev_start_on = [](cudaStream_t st) -> cudaEvent_t {
        cudaEvent_t e = nullptr;
        if (cudaEventCreateWithFlags(&e, cudaEventDefault) != cudaSuccess) return nullptr;
        cudaEventRecord(e, st);
        return e;
    };
    auto ev_stop = [&](cudaEvent_t a, int ph) {
        if (!a) return;
        cudaEvent_t b = nullptr;
        if (cudaEventCreateWithFlags(&b, cudaEventDefault) != cudaSuccess) return;
        cudaEventRecord(b, compute_);
        pevs.push_back({ a, b, ph });
    };
    auto ev_start = [&]() -> cudaEvent_t { return prof ? ev_start_on(compute_) : nullptr; };

    // 1. Decode T embeddings on CPU + H2D + wide_init
    cudaEvent_t ev = ev_start();
    for (int t = 0; t < T; ++t) {
        input_row(tokens[t], h_emb_bf16_ + size_t(t) * p.dim);
    }
    cudaMemcpyAsync(d_emb_, h_emb_bf16_, size_t(T) * p.dim * 2, cudaMemcpyHostToDevice, compute_);
    launch_wide_init(d_streams_, d_emb_, p.dim, T, compute_);
    ev_stop(ev, PF_EMBED);

    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const auto& b = blocks[bi];
        const auto& w = bws[bi];

        ev = ev_start();
        launch_wide_read_rmsnorm(
            d_streams_,
            static_cast<const __nv_bfloat16*>(w.attn_read_logit.ptr),
            static_cast<const __nv_bfloat16*>(w.attn_norm.ptr),
            d_in_, p.dim, p.norm_eps, T, compute_);
        ev_stop(ev, PF_WIDE);

        const bool has_moe = (b.ffn_type == 2);
        const bool moe_is_v2 = has_moe ? moe_layers[b.moe_idx].is_v2 : false;

        // Shortcut-MoE router runs BEFORE the mixer so misses can be staged during mixer/shared compute.
        if (has_moe) {
            ev = ev_start();
            launch_wide_read_rmsnorm(
                d_streams_,
                static_cast<const __nv_bfloat16*>(w.shortcut_read_logit.ptr),
                static_cast<const __nv_bfloat16*>(w.shortcut_pre_norm.ptr),
                d_sc_, p.dim, p.norm_eps, T, compute_);
            launch_df11_gemm_batch_f32(w.router_gate, d_sc_, d_rlogits_, T, compute_);
            launch_router_topk10_batch(
                d_rlogits_, static_cast<const float*>(w.router_biases.ptr),
                d_rids_, d_rw_, h_rids_, p.routed_scale, T, compute_);
            cudaEventRecord(router_ev_, compute_);
            if (w.routed_down.is_cptc())
                launch_cptc16_dense_gemm_bf16(w.routed_down.cptc, d_sc_, d_lat_in_, T, d_dense_xi8_, d_dense_xsc_, compute_);
            else
                launch_df11_gemm_batch_bf16(w.routed_down.df11, d_sc_, d_lat_in_, T, compute_);
            if (!moe_is_v2) launch_quantize_x_i8_768(d_lat_in_, d_lat_i8_, d_lat_sc_, T, compute_);
            ev_stop(ev, PF_MOE_ROUTER);
        }

        // Mixer (attention)
        ev = ev_start();
        if (!b.is_dsa) {
            int gi = b.gdp_idx;
            if (w.gdp_wq.is_cptc()) {
                launch_cptc16_dense_gemm_bf16(w.gdp_wq.cptc,      d_in_, d_gq_,    T, d_dense_xi8_, d_dense_xsc_, compute_);
                launch_cptc16_dense_gemm_bf16(w.gdp_wk.cptc,      d_in_, d_gk_,    T, d_dense_xi8_, d_dense_xsc_, compute_);
                launch_cptc16_dense_gemm_bf16(w.gdp_wv.cptc,      d_in_, d_gv_,    T, d_dense_xi8_, d_dense_xsc_, compute_);
                launch_cptc16_dense_gemm_bf16(w.gdp_wo_gate.cptc, d_in_, d_ggate_, T, d_dense_xi8_, d_dense_xsc_, compute_);
            } else {
                launch_df11_gemm_batch_bf16(w.gdp_wq.df11,      d_in_, d_gq_,    T, compute_);
                launch_df11_gemm_batch_bf16(w.gdp_wk.df11,      d_in_, d_gk_,    T, compute_);
                launch_df11_gemm_batch_bf16(w.gdp_wv.df11,      d_in_, d_gv_,    T, compute_);
                launch_df11_gemm_batch_bf16(w.gdp_wo_gate.df11, d_in_, d_ggate_, T, compute_);
            }
            launch_df11_gemm_batch_bf16(w.gdp_w_decay, d_in_, d_gdecay_, T, compute_);
            launch_df11_gemm_batch_bf16(w.gdp_w_beta,  d_in_, d_gbeta_,  T, compute_);

            // A speculation goes one position at a time, keeping the state after each so that
            // rejected guesses can be taken back.
            const int step = recording_ ? 1 : T;
            for (int t = 0; t < T; t += step) {
                const size_t at = size_t(t);
                launch_gdp_conv1d_silu_multi3(
                    d_gq_ + at * 3072, static_cast<const __nv_bfloat16*>(w.gdp_q_conv.ptr), gdp_q_hist_[gi], d_gq2_ + at * 3072, 3072,
                    d_gk_ + at * 9216, static_cast<const __nv_bfloat16*>(w.gdp_k_conv.ptr), gdp_k_hist_[gi], d_gk2_ + at * 9216, 9216,
                    d_gv_ + at * 4608, static_cast<const __nv_bfloat16*>(w.gdp_v_conv.ptr), gdp_v_hist_[gi], d_gv2_ + at * 4608, 4608,
                    step, compute_);

                launch_gdp_recurrent_onorm_batch(
                    d_gq2_ + at * 3072, d_gk2_ + at * 9216, d_gv2_ + at * 4608,
                    d_ggate_ + at * 1536, d_gdecay_ + at * 24, d_gbeta_ + at * 72,
                    static_cast<const __nv_bfloat16*>(w.gdp_A_log.ptr),
                    static_cast<const __nv_bfloat16*>(w.gdp_dt_bias.ptr),
                    static_cast<const __nv_bfloat16*>(w.gdp_o_norm.ptr),
                    gdp_state_[gi], d_gy_ + at * 1536, p.norm_eps, step, compute_);
                if (recording_ && t + 1 < T) copy_layer(spec_[slot_].snapshots[t], gi, false);
            }
            if (w.gdp_wo.is_cptc())
                launch_cptc16_dense_gemm_bf16(w.gdp_wo.cptc, d_gy_, d_upd_, T, d_dense_xi8_, d_dense_xsc_, compute_);
            else
                launch_df11_gemm_batch_bf16(w.gdp_wo.df11, d_gy_, d_upd_, T, compute_);
            ev_stop(ev, PF_GDP);
        } else {
            int di = b.dsa_idx;
            if (w.dsa_wq.is_cptc()) {
                launch_cptc16_dense_gemm_bf16(w.dsa_wq.cptc, d_in_, d_dq_, T, d_dense_xi8_, d_dense_xsc_, compute_);
                launch_cptc16_dense_gemm_bf16(w.dsa_wk.cptc, d_in_, d_dk_, T, d_dense_xi8_, d_dense_xsc_, compute_);
                launch_cptc16_dense_gemm_bf16(w.dsa_wv.cptc, d_in_, d_dv_, T, d_dense_xi8_, d_dense_xsc_, compute_);
            } else {
                launch_int8_gemm_batch_bf16(w.dsa_wq.i8, d_in_, d_dq_, T, compute_);
                launch_int8_gemm_batch_bf16(w.dsa_wk.i8, d_in_, d_dk_, T, compute_);
                launch_int8_gemm_batch_bf16(w.dsa_wv.i8, d_in_, d_dv_, T, compute_);
            }
            launch_dsa_kv_append_batch(dsa_k_cache_[di], dsa_v_cache_[di], d_dk_, d_dv_, pos0, T, compute_);
            const int seq_len = pos0 + T;
            launch_bf16_gemm_batch_f32(
                static_cast<const __nv_bfloat16*>(w.dsa_idx_wk.ptr), d_in_,
                d_ik_, 128, p.dim, T, compute_);
            launch_dsa_idx_k_norm_append_batch(
                d_ik_,
                static_cast<const __nv_bfloat16*>(w.dsa_idx_k_norm_w.ptr),
                static_cast<const __nv_bfloat16*>(w.dsa_idx_k_norm_b.ptr),
                dsa_idx_k_cache_[di], pos0, T, p.dsa_norm_eps, compute_);
            if (seq_len <= p.dsa_topk) {
                launch_dsa_mqa_dense_batch(d_dq_, dsa_k_cache_[di], dsa_v_cache_[di], d_da_, pos0, T, compute_);
            } else {
                const int seq_len = pos0 + T;
                for (int ts = 0; ts < T; ts += DSA_SUB_T) {
                    const int nt = std::min(DSA_SUB_T, T - ts);
                    const __nv_bfloat16* x_sub = d_in_ + size_t(ts) * p.dim;
                    launch_layernorm_f32_to_bf16_batch(
                        x_sub,
                        static_cast<const __nv_bfloat16*>(w.dsa_idx_q_in_norm_w.ptr),
                        static_cast<const __nv_bfloat16*>(w.dsa_idx_q_in_norm_b.ptr),
                        d_iq_in_, p.dim, p.dsa_norm_eps, nt, compute_);
                    launch_tc_int8_gemm_bf16(w.dsa_idx_wq_b, d_iq_in_, d_iq_, nt, compute_);
                    launch_bf16_gemm_batch_f32(
                        static_cast<const __nv_bfloat16*>(w.dsa_idx_weights_proj.ptr), x_sub,
                        d_iw_, 4, p.dim, nt, compute_);
                    launch_dsa_idx_score_batch(d_iq_, d_iw_, dsa_idx_k_cache_[di], d_idx_scores_,
                        pos0 + ts, nt, seq_len, compute_);
                    launch_dsa_topk2048_batch(d_idx_scores_, d_topk_idx_,
                        pos0 + ts, nt, seq_len, p.dsa_topk, compute_);
                    launch_dsa_mqa_sparse_prefill(
                        d_dq_ + size_t(ts) * 4096, dsa_k_cache_[di], dsa_v_cache_[di],
                        d_topk_idx_, d_da_ + size_t(ts) * 4096, pos0 + ts, nt, p.dsa_topk, compute_);
                }
            }
            if (w.dsa_wo.is_cptc())
                launch_cptc16_dense_gemm_bf16(w.dsa_wo.cptc, d_da_, d_upd_, T, d_dense_xi8_, d_dense_xsc_, compute_);
            else
                launch_int8_gemm_batch_bf16(w.dsa_wo.i8, d_da_, d_upd_, T, compute_);
            ev_stop(ev, PF_DSA);
        }

        ev = ev_start();
        launch_wide_write(
            d_streams_, d_upd_,
            static_cast<const __nv_bfloat16*>(w.attn_write_logit.ptr),
            static_cast<const __nv_bfloat16*>(w.attn_ret_logit.ptr),
            p.dim, p.max_forget, T, compute_);
        ev_stop(ev, PF_WIDE);

        if (b.ffn_type != 0) {
            ev = ev_start();
            launch_wide_read_rmsnorm(
                d_streams_,
                static_cast<const __nv_bfloat16*>(w.ffn_read_logit.ptr),
                static_cast<const __nv_bfloat16*>(w.ffn_norm.ptr),
                d_in_, p.dim, p.norm_eps, T, compute_);

            if (b.ffn_type == 1) {
                if (w.dense_w1.is_cptc())
                    launch_cptc16_dense_gemm_bf16_relu2(w.dense_w1.cptc, d_in_, d_ffn_h_, T, p.clamp_scale, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemm_batch_bf16_relu2(w.dense_w1.i8, d_in_, d_ffn_h_, T, p.clamp_scale, compute_);
                if (w.dense_w2.is_cptc())
                    launch_cptc16_dense_gemm_bf16(w.dense_w2.cptc, d_ffn_h_, d_upd_, T, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemm_batch_bf16(w.dense_w2.i8, d_ffn_h_, d_upd_, T, compute_);
                ev_stop(ev, PF_DENSE);
            } else {
                // Shared expert runs batched across all T tokens
                if (w.sh_w1.is_cptc())
                    launch_cptc16_dense_gemm_bf16_relu2(w.sh_w1.cptc, d_in_, d_ffn_h_, T, p.clamp_scale, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemm_batch_bf16_relu2(w.sh_w1.i8, d_in_, d_ffn_h_, T, p.clamp_scale, compute_);
                if (w.sh_w2.is_cptc())
                    launch_cptc16_dense_gemm_bf16(w.sh_w2.cptc, d_ffn_h_, d_sh_out_, T, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_int8_gemm_batch_bf16(w.sh_w2.i8, d_ffn_h_, d_sh_out_, T, compute_);
                ev_stop(ev, PF_DENSE);

                // Wait for router (GPU keeps running mixer/shared while host groups)
                cudaEventSynchronize(router_ev_);
                cudaMemsetAsync(d_moe_acc_, 0, size_t(T) * p.expert_latent * sizeof(*d_moe_acc_), compute_);

                const auto& ml = moe_layers[b.moe_idx];
                const int topk = p.topk_experts;

                if (ml.is_v2 && opts_.cpu_moe >= 1) {
                    // CPU-all prefill (also used for --hybrid-moe prefill chunks).
                    // routed_down (d_lat_in_) is enqueued after router_ev_, so wait
                    // for the compute stream before the host copy.
                    cudaStreamSynchronize(compute_);
                    const int n_jobs = T * topk;
                    cudaMemcpy(h_lat_cpu_, d_lat_in_,
                               size_t(T) * p.expert_latent * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    std::vector<cpu::CpuMoEExpert> experts(static_cast<size_t>(p.num_experts));
                    for (int e = 0; e < p.num_experts; ++e) experts[e] = make_cpu_expert(ml, ml.experts[e]);
                    std::vector<cpu::CpuMoEJob> cjobs(static_cast<size_t>(n_jobs));
                    for (int t = 0; t < T; ++t) {
                        for (int s = 0; s < topk; ++s) {
                            const int idx = t * topk + s;
                            const int e = h_rids_[idx];
                            cjobs[idx].expert = &experts[e];
                            cjobs[idx].tok_idx = t;
                            h_jtok_[idx] = t;
                            h_jslot_[idx] = s;
                        }
                    }
                    cpu::cpu_moe_forward(cjobs.data(), n_jobs, h_lat_cpu_, p.expert_latent,
                                         h_y2_cpu_, opts_.cpu_threads);
                    cudaMemcpyAsync(d_y2_, h_y2_cpu_,
                                    size_t(n_jobs) * p.expert_latent * sizeof(float),
                                    cudaMemcpyHostToDevice, compute_);
                    cudaMemcpyAsync(d_jtok_, h_jtok_, size_t(n_jobs) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, compute_);
                    cudaMemcpyAsync(d_jslot_, h_jslot_, size_t(n_jobs) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, compute_);
                    launch_moe_accum_add(d_moe_acc_, d_y2_, d_rw_, d_jtok_, d_jslot_, n_jobs, compute_);
                } else if (ml.is_v2) {
                    auto h_t0 = std::chrono::steady_clock::now();
                    constexpr int MAX_E = 512;
                    constexpr int WAVE = MoECache::STAGE_SLOTS / 2; // 8
                    int32_t exp_map[MAX_E];
                    int32_t uniq_e[MAX_E];
                    int32_t uniq_cnt[MAX_E];
                    int32_t uniq_start[MAX_E];
                    const uint8_t* hit_ptr[MAX_E];
                    int32_t miss_e[MAX_E];
                    int32_t miss_start[MAX_E];
                    int32_t miss_cnt[MAX_E];
                    for (int i = 0; i < p.num_experts; ++i) exp_map[i] = -1;
                    int n_uniq = 0;
                    for (int t = 0; t < T; ++t) {
                        const int32_t* row = h_rids_ + t * topk;
                        for (int sl = 0; sl < topk; ++sl) {
                            int e = row[sl];
                            int idx = exp_map[e];
                            if (idx < 0) {
                                idx = n_uniq++;
                                exp_map[e] = idx;
                                uniq_e[idx] = e;
                                uniq_cnt[idx] = 0;
                            }
                            uniq_cnt[idx]++;
                        }
                    }
                    for (int idx = 0; idx < n_uniq; ++idx) {
                        const uint8_t* dp = cache_.lookup_and_touch(b.moe_idx, uniq_e[idx], true);
                        hit_ptr[idx] = dp;
                    }
                    int n_miss_experts = 0;
                    for (int idx = 0; idx < n_uniq; ++idx) if (!hit_ptr[idx]) {
                        miss_e[n_miss_experts] = uniq_e[idx];
                        miss_cnt[n_miss_experts] = uniq_cnt[idx];
                        n_miss_experts++;
                    }
                    // Sort misses heaviest-first so fattest Tensor-Core runs execute first and bury DMA.
                    int32_t m_order[MAX_E];
                    for (int i = 0; i < n_miss_experts; ++i) m_order[i] = i;
                    std::sort(m_order, m_order + n_miss_experts, [&](int a, int b) {
                        return miss_cnt[a] > miss_cnt[b];
                    });
                    int32_t miss_e_s[MAX_E], miss_cnt_s[MAX_E];
                    for (int i = 0; i < n_miss_experts; ++i) {
                        miss_e_s[i] = miss_e[m_order[i]];
                        miss_cnt_s[i] = miss_cnt[m_order[i]];
                    }
                    for (int i = 0; i < n_miss_experts; ++i) {
                        miss_e[i] = miss_e_s[i];
                        miss_cnt[i] = miss_cnt_s[i];
                    }

                    int job_cursor = 0;
                    for (int idx = 0; idx < n_uniq; ++idx) if (hit_ptr[idx]) {
                        uniq_start[idx] = job_cursor; job_cursor += uniq_cnt[idx];
                    }
                    const int n_hit_jobs = job_cursor;
                    for (int i = 0; i < n_miss_experts; ++i) {
                        int idx = exp_map[miss_e[i]];
                        uniq_start[idx] = job_cursor;
                        miss_start[i] = job_cursor;
                        job_cursor += miss_cnt[i];
                    }
                    const int total_jobs = job_cursor;
                    int32_t protect_hits[MAX_E];
                    int n_protect_hits = 0;
                    for (int idx = 0; idx < n_uniq; ++idx) if (hit_ptr[idx]) protect_hits[n_protect_hits++] = uniq_e[idx];

                    int32_t jcursor[MAX_E];
                    for (int idx = 0; idx < n_uniq; ++idx) jcursor[idx] = uniq_start[idx];
                    for (int t = 0; t < T; ++t) {
                        const int32_t* row = h_rids_ + t * topk;
                        for (int sl = 0; sl < topk; ++sl) {
                            int idx = exp_map[row[sl]];
                            int pos_j = jcursor[idx]++;
                            h_jtok_[pos_j] = t;
                            h_jslot_[pos_j] = sl;
                        }
                    }
                    int run_cursor = 0;
                    for (int idx = 0; idx < n_uniq; ++idx) if (hit_ptr[idx]) {
                        int e = uniq_e[idx];
                        int st = uniq_start[idx], cnt = uniq_cnt[idx];
                        for (int off = 0; off < cnt; off += 32)
                            h_runs_[run_cursor++] = { st + off, std::min(32, cnt - off) };
                        for (int j = st; j < st + cnt; ++j)
                            cache_.fill_descs_v2(hit_ptr[idx], ml.experts[e], h_jtok_[j], h_v2_desc1_[j], h_v2_desc2_[j]);
                    }
                    const int n_hit_runs = run_cursor;
                    if (prof) perf_.pf_moe_host_ms += ms_since(h_t0);

                    auto dispatch_v2_slice = [&](int job_off, int n_jobs, int run_off, int n_runs) {
                        if (n_jobs <= 0 || n_runs <= 0) return;
                        // Wave-local scratch always starts at 0 (bounded by WAVE_MAX_JOBS = 1024).
                        launch_cptc16_prep_x_rht_q64(d_lat_in_, d_v2_desc1_ + job_off, d_v2_xi8_, d_v2_xsc_, n_jobs, compute_);
                        launch_cptc16_fused_w1_grouped(d_v2_desc1_ + job_off, d_v2_desc2_ + job_off,
                            d_runs_ + run_off, n_runs, d_v2_xi8_, d_v2_xsc_, d_v_i8_, d_v2_hsc_, compute_);
                        launch_cptc16_fused_w2_grouped(d_v2_desc2_ + job_off, d_runs_ + run_off, n_runs,
                            d_v_i8_, d_v2_hsc_, d_y2_, compute_);
                        launch_moe_accum_add(d_moe_acc_, d_y2_, d_rw_,
                            d_jtok_ + job_off, d_jslot_ + job_off, n_jobs, compute_);
                    };

                    // Build dynamic waves (<= WAVE experts AND <= WAVE_MAX_JOBS jobs, at least 1 expert).
                    int wave_s0[MAX_E], wave_nm[MAX_E];
                    int n_waves = 0;
                    for (int s0 = 0; s0 < n_miss_experts; ) {
                        int nm = 0, wjobs = 0;
                        while (s0 + nm < n_miss_experts && nm < WAVE) {
                            int c = miss_cnt[s0 + nm];
                            if (nm > 0 && wjobs + c > WAVE_MAX_JOBS) break;
                            wjobs += c;
                            nm++;
                        }
                        wave_s0[n_waves] = s0;
                        wave_nm[n_waves] = nm;
                        n_waves++;
                        s0 += nm;
                    }

                    // Kick wave 0 DMA IMMEDIATELY so it overlaps with hit compute!
                    // Always wait on stage_done_ev_[bslot] on dma_ so we never overwrite a staging half-ring
                    // that the previous layer or wave is still reading (safe no-op if never recorded).
                    const bool allow_admit = (T < 32);
                    const uint8_t* w0_ptrs[WAVE];
                    if (n_waves > 0) {
                        cudaStreamWaitEvent(dma_, stage_done_ev_[0], 0);
                        cudaEvent_t pd0 = prof ? ev_start_on(dma_) : nullptr;
                        cache_.stage_misses_async(b.moe_idx, miss_e + wave_s0[0], wave_nm[0],
                            uniq_e, n_uniq, w0_ptrs, dma_, stage_ev_[0], 0, allow_admit);
                        if (prof) {
                            cudaEvent_t pd1 = nullptr;
                            cudaEventCreateWithFlags(&pd1, cudaEventDefault);
                            cudaEventRecord(pd1, dma_);
                            pevs.push_back({ pd0, pd1, PF_MOE_MISS + 100 });
                        }
                    }

                    if (n_hit_jobs > 0) {
                        cudaMemcpyAsync(d_jtok_, h_jtok_, size_t(n_hit_jobs) * sizeof(int32_t), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_jslot_, h_jslot_, size_t(n_hit_jobs) * sizeof(int32_t), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_v2_desc1_, h_v2_desc1_, size_t(n_hit_jobs) * sizeof(ExpertDescV2W1), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_v2_desc2_, h_v2_desc2_, size_t(n_hit_jobs) * sizeof(ExpertDescV2W2), cudaMemcpyHostToDevice, compute_);
                        cudaEvent_t hev = ev_start();
                        // Sub-chunk hit runs so every slice fits inside WAVE_MAX_JOBS.
                        int r_cur = 0;
                        while (r_cur < n_hit_runs) {
                            const int j_base = h_runs_[r_cur].job_start;
                            int r_end = r_cur;
                            int j_end = j_base;
                            while (r_end < n_hit_runs) {
                                int nxt_end = h_runs_[r_end].job_start + h_runs_[r_end].job_count;
                                if (r_end > r_cur && (nxt_end - j_base) > WAVE_MAX_JOBS) break;
                                h_runs_[r_end].job_start -= j_base;
                                j_end = nxt_end;
                                r_end++;
                            }
                            const int n_r = r_end - r_cur;
                            cudaMemcpyAsync(d_runs_ + r_cur, h_runs_ + r_cur, size_t(n_r) * sizeof(RunV2), cudaMemcpyHostToDevice, compute_);
                            dispatch_v2_slice(j_base, j_end - j_base, r_cur, n_r);
                            r_cur = r_end;
                        }
                        ev_stop(hev, PF_MOE_HITS);
                    }

                    for (int wi = 0; wi < n_waves; ++wi) {
                        const int s0 = wave_s0[wi];
                        const int n_m = wave_nm[wi];
                        const int bslot = wi & 1;
                        const uint8_t* ptrs[WAVE];
                        if (wi == 0) {
                            for (int jj = 0; jj < n_m; ++jj) ptrs[jj] = w0_ptrs[jj];
                        } else {
                            cudaStreamWaitEvent(dma_, stage_done_ev_[bslot], 0);
                            cudaEvent_t pd0 = prof ? ev_start_on(dma_) : nullptr;
                            cache_.stage_misses_async(b.moe_idx, miss_e + s0, n_m, uniq_e, n_uniq,
                                ptrs, dma_, stage_ev_[bslot], bslot * WAVE, allow_admit);
                            if (prof) {
                                cudaEvent_t pd1 = nullptr;
                                cudaEventCreateWithFlags(&pd1, cudaEventDefault);
                                cudaEventRecord(pd1, dma_);
                                pevs.push_back({ pd0, pd1, PF_MOE_MISS + 100 });
                            }
                        }
                        const int job_off = miss_start[s0];
                        const int job_end = (s0 + n_m < n_miss_experts) ? miss_start[s0 + n_m] : total_jobs;
                        const int n_jobs = job_end - job_off;
                        const int r0 = run_cursor;
                        for (int jj = 0; jj < n_m; ++jj) {
                            const int ip = s0 + jj;
                            int e = miss_e[ip];
                            int st = miss_start[ip], cnt = miss_cnt[ip];
                            for (int j = st; j < st + cnt; ++j)
                                cache_.fill_descs_v2(ptrs[jj], ml.experts[e], h_jtok_[j], h_v2_desc1_[j], h_v2_desc2_[j]);
                            for (int off = 0; off < cnt; off += 32)
                                h_runs_[run_cursor++] = { st + off - job_off, std::min(32, cnt - off) };
                        }
                        const int n_runs = run_cursor - r0;
                        cudaMemcpyAsync(d_jtok_ + job_off, h_jtok_ + job_off, size_t(n_jobs) * sizeof(int32_t), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_jslot_ + job_off, h_jslot_ + job_off, size_t(n_jobs) * sizeof(int32_t), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_v2_desc1_ + job_off, h_v2_desc1_ + job_off, size_t(n_jobs) * sizeof(ExpertDescV2W1), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_v2_desc2_ + job_off, h_v2_desc2_ + job_off, size_t(n_jobs) * sizeof(ExpertDescV2W2), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_runs_ + r0, h_runs_ + r0, size_t(n_runs) * sizeof(RunV2), cudaMemcpyHostToDevice, compute_);
                        cudaStreamWaitEvent(compute_, stage_ev_[bslot], 0);
                        cudaEvent_t mev = ev_start();
                        dispatch_v2_slice(job_off, n_jobs, r0, n_runs);
                        ev_stop(mev, PF_MOE_MISS);
                        cudaEventRecord(stage_done_ev_[bslot], compute_);
                    }
                    (void)protect_hits; (void)n_protect_hits;
                    (void)total_jobs;
                } else {
                    // Legacy NCQ-v1 path
                    const int moe_lbits = ml.experts[h_rids_[0]].w1_lbits;
                    std::unordered_map<int32_t, std::vector<std::pair<int32_t, int32_t>>> groups;
                    std::vector<int32_t> protect_all;
                    protect_all.reserve(128);
                    for (int t = 0; t < T; ++t) {
                        for (int sl = 0; sl < topk; ++sl) {
                            int32_t e = h_rids_[t * topk + sl];
                            if (groups.find(e) == groups.end()) protect_all.push_back(e);
                            groups[e].push_back({ t, sl });
                        }
                    }
                    int n_hit_jobs = 0;
                    std::vector<int32_t> miss_list;
                    miss_list.reserve(groups.size());
                    for (const auto& kv : groups) {
                        int32_t e = kv.first;
                        const uint8_t* dp = cache_.lookup_and_touch(b.moe_idx, e, true);
                        if (dp) {
                            for (const auto& ts : kv.second) {
                                cache_.fill_descs(dp, ml.experts[e], ts.first, h_desc1_[n_hit_jobs], h_desc2_[n_hit_jobs]);
                                h_jtok_[n_hit_jobs] = ts.first;
                                h_jslot_[n_hit_jobs] = ts.second;
                                n_hit_jobs++;
                            }
                        } else {
                            miss_list.push_back(e);
                        }
                    }
                    auto dispatch_jobs = [&](int n_jobs) {
                        if (n_jobs <= 0) return;
                        cudaMemcpyAsync(d_jtok_, h_jtok_, size_t(n_jobs) * sizeof(int32_t), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_jslot_, h_jslot_, size_t(n_jobs) * sizeof(int32_t), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_desc1_, h_desc1_, size_t(n_jobs) * sizeof(ExpertDescW1), cudaMemcpyHostToDevice, compute_);
                        cudaMemcpyAsync(d_desc2_, h_desc2_, size_t(n_jobs) * sizeof(ExpertDescW2), cudaMemcpyHostToDevice, compute_);
                        launch_mkcp_w1_gemv(d_desc1_, d_lat_i8_, d_lat_sc_, d_u_rot_, n_jobs, moe_lbits, compute_);
                        launch_fused_invh256_sqrelu_per64_quant(d_u_rot_, d_desc1_, d_v_i8_, d_v_sc64_, n_jobs, compute_);
                        launch_mkcp_w2_per64_gemv(d_desc2_, d_v_i8_, d_v_sc64_, d_y2_, n_jobs, moe_lbits, compute_);
                        launch_moe_accum_add(d_moe_acc_, d_y2_, d_rw_, d_jtok_, d_jslot_, n_jobs, compute_);
                    };
                    if (n_hit_jobs > 0) dispatch_jobs(n_hit_jobs);
                    const uint8_t* miss_ptrs[MoECache::STAGE_SLOTS];
                    for (size_t s0 = 0; s0 < miss_list.size(); s0 += MoECache::STAGE_SLOTS) {
                        int n_m = static_cast<int>(std::min<size_t>(MoECache::STAGE_SLOTS, miss_list.size() - s0));
                        cudaStreamSynchronize(compute_);
                        cache_.stage_misses_async(b.moe_idx, miss_list.data() + s0, n_m,
                            protect_all.data(), static_cast<int>(protect_all.size()),
                            miss_ptrs, dma_, dma_ev_);
                        cudaStreamWaitEvent(compute_, dma_ev_, 0);
                        int n_jobs = 0;
                        for (int j = 0; j < n_m; ++j) {
                            int32_t e = miss_list[s0 + j];
                            for (const auto& ts : groups[e]) {
                                cache_.fill_descs(miss_ptrs[j], ml.experts[e], ts.first, h_desc1_[n_jobs], h_desc2_[n_jobs]);
                                h_jtok_[n_jobs] = ts.first;
                                h_jslot_[n_jobs] = ts.second;
                                n_jobs++;
                            }
                        }
                        dispatch_jobs(n_jobs);
                    }
                }

                ev = ev_start();
                launch_rmsnorm_f32_to_bf16_batch(
                    d_moe_acc_, static_cast<const __nv_bfloat16*>(w.routed_norm.ptr),
                    d_lat_out_, p.norm_eps, T, compute_);
                if (w.routed_up.is_cptc())
                    launch_cptc16_dense_gemm_bf16(w.routed_up.cptc, d_lat_out_, d_upd_, T, d_dense_xi8_, d_dense_xsc_, compute_);
                else
                    launch_df11_gemm_batch_bf16(w.routed_up.df11, d_lat_out_, d_upd_, T, compute_);
                launch_vec_add_bf16(d_upd_, d_sh_out_, T * p.dim, compute_);
                ev_stop(ev, PF_MOE_UP);
            }

            ev = ev_start();
            launch_wide_write(
                d_streams_, d_upd_,
                static_cast<const __nv_bfloat16*>(w.ffn_write_logit.ptr),
                static_cast<const __nv_bfloat16*>(w.ffn_ret_logit.ptr),
                p.dim, p.max_forget, T, compute_);
            ev_stop(ev, PF_WIDE);
        }
    }

    cache_.step_decay(std::pow(0.86f, static_cast<float>(T)));
    pos_ += T;
    after_forward(T);

    const float* ret = nullptr;
    if (compute_logits) {
        ev = ev_start();
        const __nv_bfloat16* last_st = d_streams_ + size_t(T - 1) * (3 * p.dim);
        launch_wide_read_rmsnorm(
            last_st,
            static_cast<const __nv_bfloat16*>(data_.readout_logit().ptr),
            static_cast<const __nv_bfloat16*>(data_.final_norm().ptr),
            d_in_, p.dim, p.norm_eps, 1, compute_);
        if (data_.output_weight().is_cptc())
            launch_cptc16_dense_gemv_f32(data_.output_weight().cptc, d_in_, d_logits_, d_dense_xi8_, d_dense_xsc_, compute_);
        else
            launch_df11_gemv_f32(data_.output_weight().df11, d_in_, d_logits_, compute_);
        cudaMemcpyAsync(h_logits_, d_logits_, size_t(p.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, compute_);
        ev_stop(ev, PF_LM);
        cudaStreamSynchronize(compute_);
        ret = h_logits_;
    } else {
        cudaStreamSynchronize(compute_);
    }
    if (cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        std::fprintf(stderr, "[t-rex][CUDA ERROR prefill] %s (pos0=%d T=%d)\n", cudaGetErrorString(ce), pos0, T);
        std::fflush(stderr);
    }

    if (stats) {
        stats->tokens += T;
        stats->elapsed_ms += ms_since(t0);
        stats->hits += (cache_.hits() - h0);
        stats->misses += (cache_.misses() - m0);
        stats->evicts += (cache_.evicts() - e0);
    }
    if (prof && !pevs.empty()) {
        cudaStreamSynchronize(compute_);
        cudaStreamSynchronize(dma_);
        for (const auto& e : pevs) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, e.a, e.b) == cudaSuccess) {
                double d = (double)ms;
                if (e.ph == PF_MOE_MISS + 100) perf_.pf_moe_dma_ms += d;
                else if (e.ph == PF_EMBED)     perf_.pf_embed_ms += d;
                else if (e.ph == PF_GDP)       perf_.pf_gdp_ms += d;
                else if (e.ph == PF_DSA)       perf_.pf_dsa_ms += d;
                else if (e.ph == PF_WIDE)      perf_.pf_wide_ms += d;
                else if (e.ph == PF_DENSE)     perf_.pf_dense_shared_ms += d;
                else if (e.ph == PF_MOE_ROUTER)perf_.pf_moe_router_ms += d;
                else if (e.ph == PF_MOE_HITS)  perf_.pf_moe_hits_ms += d;
                else if (e.ph == PF_MOE_MISS)  perf_.pf_moe_miss_ms += d;
                else if (e.ph == PF_MOE_UP)    perf_.pf_moe_up_ms += d;
                else if (e.ph == PF_LM)        perf_.pf_lm_head_ms += d;
            }
            cudaEventDestroy(e.a);
            cudaEventDestroy(e.b);
        }
        perf_.pf_tokens += T;
    }
    return ret;
}

const float* TrexEngine::forward(const int32_t* tokens, int n, bool compute_logits, StepStats* stats) {
    if (n <= 0) return nullptr;
    if (n > max_ctx_ - pos_) {
        std::fprintf(stderr, "[t-rex] %d tokens do not fit: %d of %d context positions are used (see --ctx)\n",
            n, pos_, max_ctx_);
        return nullptr;
    }
    const float* lg = nullptr;
    int i = 0;
    const bool has_v2 = has_all_v2_;
    const int pf_cap = (opts_.cpu_moe >= 1) ? CPU_PF_MAX_T : (has_v2 ? MAX_PF_T : CPU_PF_MAX_T);
    const int dsa_topk = data_.params().dsa_topk;
    while (i < n) {
        int rem = n - i;
        bool want = false;
        const bool can_batch = opts_.batch_prefill && rem >= 2 && (has_v2 || (pos_ + 2) <= dsa_topk);
        if (can_batch) {
            int T = has_v2 ? std::min(rem, pf_cap) : std::min({ rem, pf_cap, dsa_topk - pos_ });
            want = compute_logits && (i + T == n);
            lg = forward_prefill_chunk(tokens + i, T, want, stats);
            i += T;
        } else {
            want = compute_logits && (i + 1 == n);
            lg = forward_token(tokens[i], want, stats);
            i += 1;
        }
        if (want && !lg) return nullptr;
    }
    return lg;
}

int32_t TrexEngine::argmax(const float* logits) const {
    if (!logits) return 0;
    const int V = data_.params().vocab_size;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > bv) { bv = logits[i]; bi = i; }
    }
    return bi;
}

int32_t TrexEngine::sample(const float* logits, float temp, int top_k, float top_p, uint64_t& rng) const {
    if (!logits) return 0;
    if (temp <= 1e-6f) return argmax(logits);
    const int V = data_.params().vocab_size;

    int k = (top_k > 0 && top_k < V) ? top_k : std::min(64, V);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
        [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    float max_l = logits[idx[0]] / temp;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        float pr = std::exp(logits[idx[i]] / temp - max_l);
        probs[i] = pr;
        sum += pr;
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum;

    int keep = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
    }
    float re_sum = 0.0f;
    for (int i = 0; i < keep; ++i) re_sum += probs[i];

    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    double u = static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i] / re_sum;
        if (u <= acc) return idx[i];
    }
    return idx[keep - 1];
}

} // namespace trex
