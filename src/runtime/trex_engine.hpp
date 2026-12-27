#pragma once
#include "core/ncq_loader.hpp"
#include "core/tekken.hpp"
#include "runtime/moe_cache.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trex {

class HybridMoeController;
class Drafter;

struct EngineOptions {
    int  max_ctx = 16384;
    int  slots = 1;             // conversations whose state is kept on the GPU at once
    int  vram_reserve_mb = -1;  // VRAM left free for the driver and other apps; -1 = by card size
    int  vram_limit_mb = 0;     // plan as if only this much VRAM were free (0 = no limit)
    int  host_mode = 0;         // expert layers: 0 = auto, 1 = map the file, 2 = copy into locked RAM
    int  device = 0;            // CUDA device index
    bool batch_prefill = true;  // T <= 16 grouped prefill when pos + T <= 2048
    bool profile_perf = false;  // Per-phase synced micro-profile (decode)
    std::string profile_path;   // Optional MoE cache heat profile load/save
    std::string draft_path;     // drafter file (tools/pack_mtp.py) for speculative decoding; empty = off
    int  draft_cache_mb = 0;    // VRAM for the drafter's experts (0 = choose from what is free)
    float draft_min_p = 0.5f;   // stop guessing once the drafter is less sure than this
    // Optional RC1 CPU/hybrid routed-MoE path (CPTC16 host slabs):
    //   0 = off (GPU cache/DMA), 1 = all routed experts on CPU,
    //   2 = hybrid decode (GPU cache hits + CPU cold misses via flag handoff;
    //       prefill chunks use the all-CPU path).
    int  cpu_moe = 0;
    int  cpu_threads = 0;       // 0 = pool auto (physical cores / TREX_CPU_THREADS)
    bool cpu_wide = true;       // 15-bit high/low int8 row split
    bool moe_memops = true;     // stream memop handoff; false forces fallback kernels
};

struct PerfProfile {
    int    tokens = 0;
    double embed_ms = 0.0;
    double gdp_ms = 0.0;
    double dsa_ms = 0.0;
    double dense_shared_ms = 0.0;
    double moe_router_down_ms = 0.0;
    double moe_dma_wait_ms = 0.0;
    double moe_mkcp_up_ms = 0.0;
    double lm_head_ms = 0.0;
    // Batched prefill breakdown (T > 1)
    int    pf_tokens = 0;
    double pf_embed_ms = 0.0;
    double pf_gdp_ms = 0.0;
    double pf_dsa_ms = 0.0;
    double pf_wide_ms = 0.0;
    double pf_dense_shared_ms = 0.0;
    double pf_moe_router_ms = 0.0;
    double pf_moe_host_ms = 0.0;
    double pf_moe_hits_ms = 0.0;
    double pf_moe_dma_ms = 0.0;
    double pf_moe_miss_ms = 0.0;
    double pf_moe_up_ms = 0.0;
    double pf_lm_head_ms = 0.0;
    void reset() { *this = PerfProfile{}; }
    void print() const;
    void print_prefill() const;
};

struct StepStats {
    int tokens = 0;
    double elapsed_ms = 0.0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evicts = 0;
    int drafted = 0;  // tokens the drafter guessed
    int accepted = 0; // guesses the model agreed with
};

class TrexEngine {
public:
    static constexpr int MAX_PF_T = 1024;
    static constexpr int MAX_PF_JOBS = MAX_PF_T * 10; // 10240
    static constexpr int WAVE_MAX_JOBS = 1024;        // wave-local MoE scratch cap (~8 MiB)
    static constexpr int DSA_SUB_T = 64;              // sparse DSA indexer sub-slice
    static constexpr int CPU_PF_MAX_T = 128;          // CPU/hybrid prefill slice cap
    static constexpr int V1_MAX_JOBS = 1280;          // legacy NCQ-v1 scratch cap

    TrexEngine();
    ~TrexEngine();

    bool load(const std::string& model_dir, const EngineOptions& opts = {});
    void unload();
    void reset();                 // forget the conversation in the current slot

    // Each slot is one conversation's state; forward calls continue the current one.
    int  slots() const { return static_cast<int>(parked_.size()); }
    void use_slot(int slot);

    const TekkenTokenizer& tokenizer() const { return tok_; }
    const ModelParams& params() const { return data_.params(); }
    const NCQModelData& model_data() const { return data_; }
    const EngineOptions& options() const { return opts_; }
    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }

    // Feeds 1 token, returns pinned host FP32 logits [262144] if compute_logits.
    const float* forward_token(int32_t tok_id, bool compute_logits = true, StepStats* stats = nullptr);

    // Fast greedy decode: runs 2-stage GPU argmax (zero 1.05 MiB D2H logits copy!).
    int32_t forward_token_greedy(int32_t tok_id, StepStats* stats = nullptr);

    // Feeds `n` prompt tokens (automatically uses T <= 16 batched prefill when enabled and pos+T <= 2048).
    const float* forward(const int32_t* tokens, int n, bool compute_logits = true, StepStats* stats = nullptr);

    // Explicit batched chunk forward (1 <= T <= MAX_PF_T, requires pos_ + T <= dsa_topk).
    const float* forward_prefill_chunk(const int32_t* tokens, int T, bool compute_logits = true, StepStats* stats = nullptr);

    // Speculative decoding (needs EngineOptions::draft_path). draft_forward() answers like
    // forward_token() - the logits after `current` - but runs up to `max_drafts` guessed tokens
    // along with it, and hands their logits back without more work if the caller's next tokens
    // turn out to be the guessed ones. pos() then counts guesses not yet confirmed; call
    // draft_settle() before using the slot in any other way.
    bool can_draft() const { return drafter_ != nullptr; }
    const float* draft_forward(int32_t current, int max_drafts, StepStats* stats = nullptr);
    void draft_settle();

    int32_t sample(const float* logits, float temp, int top_k, float top_p, uint64_t& rng) const;
    int32_t argmax(const float* logits) const;

    const MoECache& moe_cache() const { return cache_; }
    MoECache& moe_cache_mut() { return cache_; }
    PerfProfile& perf() { return perf_; }
    const PerfProfile& perf() const { return perf_; }
    void set_batch_prefill(bool on) { opts_.batch_prefill = on; }
    void set_profile_perf(bool on) { opts_.profile_perf = on; }
    void set_cpu_moe_mode(int mode);
    int  cpu_moe_mode() const { return opts_.cpu_moe; }
    bool cpu_moe_available() const { return has_all_v2_; }
    uint64_t hybrid_cpu_jobs() const { return hybrid_cpu_jobs_; }
    void print_memory_summary() const;

    // Scratch VRAM for work done between tokens (the image encoder), taken from the expert
    // cache; nullptr if the cache is too small.
    uint8_t* borrow_scratch(size_t bytes) { return cache_.borrow(bytes); }

    // Input vectors that are not token embeddings (image tokens). Stores `n` rows of [dim] bf16
    // and returns the first of n negative ids standing for them: id, id - 1, ... Ids are never
    // reused, so equal prompts mean equal inputs.
    int32_t add_embeddings(std::vector<uint16_t> rows);
    bool has_embeddings(int32_t first_id) const;
    void remove_embeddings(int32_t first_id);
    // Engines on other GPUs use the same added embeddings (and so understand the same ids).
    void share_embeddings(const TrexEngine& other) { added_ = other.added_; }

private:
    void input_row(int32_t id, uint16_t* out) const; // token or added embedding
    struct AddedEmbeddings {
        std::mutex lock;
        std::map<int32_t, std::vector<uint16_t>> rows; // key: first id (negative)
        int32_t next_id = -1;
    };
    std::shared_ptr<AddedEmbeddings> added_ = std::make_shared<AddedEmbeddings>();
    // logits_mode: 0 = None, 1 = FullHost, 2 = GreedyArgmax
    const float* forward_token_impl(int32_t tok_id, int logits_mode, StepStats* stats, int32_t* out_greedy);
    bool alloc_state_and_scratch();
    void free_state_and_scratch();

    NCQModelData data_;
    TekkenTokenizer tok_;
    MoECache cache_;
    struct SlotState {
        std::vector<float*> gdp, q_hist, k_hist, v_hist;
        std::vector<uint8_t*> dsa_k, dsa_v;
        std::vector<__nv_bfloat16*> dsa_idx;
        int pos = 0;
    };
    void swap_state(SlotState& s);

    // What a speculation needs to be partly taken back: the recurrent state after each position
    // but the last (everything else is indexed by position), and each position's final state.
    static constexpr int MAX_SPEC = 8;
    struct Speculation {
        std::vector<int32_t> ran; // the last pass: a confirmed token, then guesses
        int used = 0;             // how many of them the caller has confirmed
        int pos0 = 0;
        std::vector<float*> snapshots; // one per position that can be rolled back to
        __nv_bfloat16* hidden = nullptr; // [MAX_SPEC, dim]
    };
    std::vector<Speculation> spec_; // per slot
    bool recording_ = false;        // the chunk being run is a speculation
    int draft_depth_ = 0;
    std::unique_ptr<Drafter> drafter_;
    __nv_bfloat16* d_hidden_ = nullptr; // [MAX_PF_T, dim] final state of the last forward
    bool load_drafter();
    void free_drafter();
    void after_forward(int T); // records the positions just run for the drafter
    bool speculate(int32_t current, int max_drafts, StepStats* stats);
    void copy_layer(float* snapshot, int gdp_layer, bool restore);
    const float* logits_from(const __nv_bfloat16* state_row);
    // parked_[i] holds slot i's state while another slot is current (empty for the current one).
    std::vector<SlotState> parked_;
    int slot_ = 0;
    EngineOptions opts_;
    PerfProfile perf_;
    int max_ctx_ = 4096;
    int pos_ = 0;
    bool loaded_ = false;
    int  moe_n_hits_ = 0;
    int  moe_n_misses_ = 0;
    DecodeV2Meta moe_meta_hit_;
    DecodeV2Meta moe_meta_miss_;
    int32_t moe_job_map_[16] = {};

    cudaStream_t compute_ = nullptr;
    cudaStream_t dma_ = nullptr;
    cudaEvent_t  router_ev_ = nullptr;
    cudaEvent_t  dma_ev_ = nullptr;
    cudaEvent_t  stage_ev_[2] = { nullptr, nullptr };
    cudaEvent_t  stage_done_ev_[2] = { nullptr, nullptr };

    // Recurrent GDP state (32 layers)
    std::vector<float*> gdp_state_;
    std::vector<float*> gdp_q_hist_;
    std::vector<float*> gdp_k_hist_;
    std::vector<float*> gdp_v_hist_;

    // DSA FP8 E4M3FN KV + BF16 lightning indexer K cache (8 layers)
    std::vector<uint8_t*> dsa_k_cache_;
    std::vector<uint8_t*> dsa_v_cache_;
    std::vector<__nv_bfloat16*> dsa_idx_k_cache_;
    float* d_idx_scores_ = nullptr; // [DSA_SUB_T, max_ctx]
    float* h_idx_scores_ = nullptr; // unused legacy (kept null)
    int32_t* d_topk_idx_ = nullptr; // [DSA_SUB_T, dsa_topk]
    std::vector<int32_t> h_topk_idx_;

    // Aliased mixer/FFN scratch pool (GDP / DSA / FFN do not overlap)
    uint8_t* d_mixer_ffn_pool_ = nullptr;
    size_t   mixer_ffn_pool_bytes_ = 0;

    // Optional GDP WY-representation workspace (128-token slice)
    float*   d_wy_ws_ = nullptr;
    bool     use_wy_gdp_ = false;

    // Activation scratch (sized for MAX_PF_T = 16)
    uint16_t*      h_emb_bf16_ = nullptr; // pinned [MAX_PF_T, 3072]
    __nv_bfloat16* d_emb_ = nullptr;      // [MAX_PF_T, 3072]
    __nv_bfloat16* d_streams_ = nullptr;  // [MAX_PF_T, 3, 3072]
    __nv_bfloat16* d_in_ = nullptr;       // [MAX_PF_T, 3072]
    __nv_bfloat16* d_sc_ = nullptr;       // [MAX_PF_T, 3072]
    __nv_bfloat16* d_upd_ = nullptr;      // [MAX_PF_T, 3072]
    __nv_bfloat16* d_sh_out_ = nullptr;   // [MAX_PF_T, 3072]
    __nv_bfloat16* d_ffn_h_ = nullptr;    // [MAX_PF_T, 12288]

    // GDP scratch (MAX_PF_T)
    __nv_bfloat16* d_gq_ = nullptr;
    __nv_bfloat16* d_gk_ = nullptr;
    __nv_bfloat16* d_gv_ = nullptr;
    __nv_bfloat16* d_gq2_ = nullptr;
    __nv_bfloat16* d_gk2_ = nullptr;
    __nv_bfloat16* d_gv2_ = nullptr;
    __nv_bfloat16* d_ggate_ = nullptr;
    __nv_bfloat16* d_gdecay_ = nullptr;
    __nv_bfloat16* d_gbeta_ = nullptr;
    __nv_bfloat16* d_gy_ = nullptr;

    // DSA scratch (MAX_PF_T)
    __nv_bfloat16* d_dq_ = nullptr;
    __nv_bfloat16* d_dk_ = nullptr;
    __nv_bfloat16* d_dv_ = nullptr;
    __nv_bfloat16* d_da_ = nullptr;
    __nv_bfloat16* d_iq_in_ = nullptr;
    __nv_bfloat16* d_iq_ = nullptr;
    float*         d_ik_ = nullptr;
    float*         d_iw_ = nullptr;

    // MoE scratch (MAX_PF_JOBS = 160)
    float*         d_rlogits_ = nullptr;  // [MAX_PF_T, 512]
    int32_t*       d_rids_ = nullptr;     // [MAX_PF_JOBS]
    float*         d_rw_ = nullptr;       // [MAX_PF_JOBS]
    int32_t*       h_rids_ = nullptr;     // pinned mapped [MAX_PF_JOBS]
    __nv_bfloat16* d_lat_in_ = nullptr;   // [MAX_PF_T, 768]
    int8_t*        d_lat_i8_ = nullptr;   // [MAX_PF_T, 768]
    float*         d_lat_sc_ = nullptr;   // [MAX_PF_T]
    ExpertDescW1*  h_desc1_ = nullptr;    // pinned [MAX_PF_JOBS]
    ExpertDescW2*  h_desc2_ = nullptr;    // pinned [MAX_PF_JOBS]
    ExpertDescW1*  d_desc1_ = nullptr;    // [MAX_PF_JOBS]
    ExpertDescW2*  d_desc2_ = nullptr;    // [MAX_PF_JOBS]
    ExpertDescV2W1* h_v2_desc1_ = nullptr;// pinned [MAX_PF_JOBS]
    ExpertDescV2W2* h_v2_desc2_ = nullptr;// pinned [MAX_PF_JOBS]
    ExpertDescV2W1* d_v2_desc1_ = nullptr;// [MAX_PF_JOBS]
    ExpertDescV2W2* d_v2_desc2_ = nullptr;// [MAX_PF_JOBS]
    RunV2*          h_runs_ = nullptr;    // pinned [MAX_PF_JOBS]
    RunV2*          d_runs_ = nullptr;    // [MAX_PF_JOBS]
    int8_t*        d_v2_xi8_ = nullptr;   // [MAX_PF_JOBS, 768]
    float*         d_v2_xsc_ = nullptr;   // [MAX_PF_JOBS, 12]
    float*         d_v2_hsc_ = nullptr;   // [MAX_PF_JOBS, 64]
    int8_t*        d_dense_xi8_ = nullptr; // [64, 12288] CPTC16 dense scratch
    float*         d_dense_xsc_ = nullptr; // [64, 192]   CPTC16 dense scratch
    int32_t*       h_jtok_ = nullptr;     // pinned [MAX_PF_JOBS]
    int32_t*       h_jslot_ = nullptr;    // pinned [MAX_PF_JOBS]
    int32_t*       d_jtok_ = nullptr;     // [MAX_PF_JOBS]
    int32_t*       d_jslot_ = nullptr;    // [MAX_PF_JOBS]
    long long*     d_moe_acc_ = nullptr;  // [MAX_PF_T, 768], 32.32 fixed point
    float*         d_u_rot_ = nullptr;    // [MAX_PF_JOBS, 4096]
    int8_t*        d_v_i8_ = nullptr;     // [MAX_PF_JOBS, 4096]
    __half*        d_v_sc64_ = nullptr;   // [MAX_PF_JOBS, 64]
    float*         d_y2_ = nullptr;       // [MAX_PF_JOBS, 768]
    __nv_bfloat16* d_lat_out_ = nullptr;  // [MAX_PF_T, 768]

    // Logits & 2-stage GPU argmax
    float*         d_logits_ = nullptr;
    float*         h_logits_ = nullptr;
    float*         d_am_val_ = nullptr;   // [256]
    int32_t*       d_am_idx_ = nullptr;   // [256]
    int32_t*       h_argmax_ = nullptr;   // pinned mapped [1]

    size_t state_vram_bytes_ = 0;

    // ---- CPU / hybrid routed-MoE state (host pinned, allocated on load) ----
    HybridMoeController* hybrid_ctl_ = nullptr;
    uint16_t* h_lat_cpu_ = nullptr;    // pinned [MAX_PF_T * 768] BF16
    float*    h_y2_cpu_ = nullptr;     // pinned [MAX_PF_JOBS * 768] FP32
    uint16_t* h_lat_layer_ = nullptr;  // pinned [n_moe_layers * 768] BF16
    float*    h_y2_layer_ = nullptr;   // pinned [n_moe_layers * 10 * 768] FP32
    uint32_t* h_flags_data_ = nullptr; // mapped pinned [n_moe_layers * 16] u32 (64B stride)
    uint32_t* h_flags_done_ = nullptr; // mapped pinned [n_moe_layers * 16] u32
    uint32_t* h_flag_abort_ = nullptr; // mapped pinned [16] u32
    uint32_t  hybrid_seq_ = 0;
    uint64_t  hybrid_cpu_jobs_ = 0;
    std::vector<uint32_t> hybrid_layer_seq_;
    bool      has_all_v2_ = false;
    cudaStream_t ctrl_ = nullptr;
};

} // namespace trex
