#pragma once
#include "core/ncq_loader.hpp"
#include "kernels/ncq_ops.cuh"
#include "runtime/copy_threads.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trex {

// Heat-gated LFU-LRU variable-size coalesced byte-arena VRAM expert cache (v2).
// - Prevents cold misses from thrashing hot experts via exponential-decay heat + hysteresis!
// - Supports warm startup preload from saved heat profile or knapsack bitrate priority.
// - Supports 16-slot staging ring for both T=1 decode misses and grouped T<=16 prefill batches.
class MoECache {
public:
    static constexpr int STAGE_SLOTS = 16;
    static constexpr int BOUNCE_REGIONS = 4; // pinned ring for layers that are not pinned

    ~MoECache();

    bool init(
        const std::vector<MoELayerHost>& layers,
        size_t total_budget_bytes,
        size_t max_slab_bytes,
        int topk = 10,
        cudaStream_t dma_stream = nullptr,
        const std::string& profile_path = "");
    void destroy();

    // Decay all expert heat scores (call once per token/step).
    void step_decay(float decay = 0.86f);

    // Prepare device descriptors for `n` active experts of MoE layer `mi` (decode T=1).
    // Launches async H2D copies for misses on `dma_stream` and records `dma_done`.
    bool prepare_experts_async(
        int mi,
        const int32_t* h_ids,
        int n,
        ExpertDescW1* h_out_w1,
        ExpertDescW2* h_out_w2,
        cudaStream_t dma_stream,
        cudaEvent_t dma_done);

    bool prepare_experts_v2_async(
        int mi,
        const int32_t* h_ids,
        int n,
        ExpertDescV2W1* h_out_w1,
        ExpertDescV2W2* h_out_w2,
        cudaStream_t dma_stream,
        cudaEvent_t dma_done,
        bool* hit_flags = nullptr);

    // Decode split path: classify hits (fills compact hit descriptors) before
    // submitting miss DMA copies; misses are staged afterwards.
    int plan_experts_v2(
        int mi, const int32_t* h_ids, int n, bool* hit_flags,
        ExpertDescV2W1* h_hit_w1, ExpertDescV2W2* h_hit_w2,
        int32_t* miss_ids);
    bool stage_miss_experts_v2(
        int mi, const int32_t* protect_ids, int n_protect,
        const int32_t* miss_ids, int n_miss,
        ExpertDescV2W1* h_miss_w1, ExpertDescV2W2* h_miss_w2,
        cudaStream_t dma_stream, cudaEvent_t dma_done);

    // Prefill helper: return device slab ptr if cached (touching LRU & heat), else nullptr.
    // Does NOT increment heat when touch=false.
    const uint8_t* lookup_and_touch(int mi, int e, bool add_heat = true);

    // Prefill helper: stage up to STAGE_SLOTS unique misses into VRAM staging (or cache if free/hot!)
    // and return device slab pointers in `out_ptrs[0..n-1]`.
    bool stage_misses_async(
        int mi,
        const int32_t* miss_ids,
        int n,
        const int32_t* protect_ids,
        int n_protect,
        const uint8_t** out_ptrs,
        cudaStream_t dma_stream,
        cudaEvent_t dma_done,
        int slot_base = 0,
        bool allow_admit = true);

    void fill_descs(const uint8_t* d_slab, const ExpertHostMeta& em, int tok_idx, ExpertDescW1& d1, ExpertDescW2& d2) const;
    void fill_descs_v2(const uint8_t* d_slab, const ExpertHostMeta& em, int tok_idx, ExpertDescV2W1& d1, ExpertDescV2W2& d2) const;

    bool save_profile(const std::string& path) const;
    bool load_profile(const std::string& path);

    // Lends the whole cache as scratch memory for other work between tokens: every cached expert
    // is forgotten and reloads on demand. Returns nullptr if the cache is smaller than ytes.
    uint8_t* borrow(size_t bytes);

    void reset_stats() { hits_ = 0; misses_ = 0; evicts_ = 0; staged_bypass_ = 0; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evicts() const { return evicts_; }
    uint64_t staged_bypass() const { return staged_bypass_; }
    double hit_rate() const {
        uint64_t tot = hits_ + misses_;
        return tot ? (100.0 * static_cast<double>(hits_) / static_cast<double>(tot)) : 0.0;
    }
    size_t cache_bytes() const { return cache_bytes_; }
    size_t stage_bytes() const { return stage_bytes_; }
    int    cached_experts() const { return cached_count_; }

private:
    struct Gap { uint32_t off, size; };

    void lru_unlink(int mi, int e);
    void lru_push_head(int mi, int e);
    void lru_touch(int mi, int e);
    void free_gap(int mi, uint32_t off, uint32_t size);
    int32_t alloc_gap(int mi, uint32_t need);
    void evict_one(int mi, int e);
    void warm_preload(cudaStream_t dma_stream, bool loaded_profile);

    // Heat-gated victim selection: returns true if admitted into cache at `out_off`
    bool try_admit_heat_gated(int mi, int e, uint32_t need, const int32_t* protect_ids, int n_protect, int32_t& out_off);

    const std::vector<MoELayerHost>* layers_ = nullptr;
    int n_layers_ = 0;
    int E_ = 512;
    int topk_ = 10;
    size_t max_slab_bytes_ = 0;

    uint8_t* d_cache_ = nullptr;
    size_t   cache_bytes_ = 0;
    std::vector<uint8_t*> layer_base_;
    std::vector<uint32_t> layer_cap_;
    std::vector<std::vector<int32_t>> e2off_;
    std::vector<std::vector<int16_t>> prev_, next_;
    std::vector<int16_t> head_, tail_;
    std::vector<std::vector<Gap>> free_;
    std::vector<std::vector<float>> heat_;
    int cached_count_ = 0;

    // 16-slot PCIe staging buffer (shared between decode bypass & prefill miss batches)
    uint8_t* d_stage_ = nullptr;
    size_t   stage_bytes_ = 0;

    // Pinned host bounce ring for unpinned (file-mapped) layers: a region is only
    // rewritten after the DMA that read it has finished.
    uint8_t*    h_bounce_ = nullptr;
    size_t      bounce_cap_ = 0; // bytes per region
    cudaEvent_t bounce_ev_[BOUNCE_REGIONS] = {};
    int         bounce_next_ = 0;
    std::unique_ptr<CopyThreads> copier_; // fills the bounce ring

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evicts_ = 0;
    uint64_t staged_bypass_ = 0;
};

} // namespace trex
