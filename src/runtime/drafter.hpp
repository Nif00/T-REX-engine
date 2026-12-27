#pragma once
// The model's MTP drafter: one extra layer that guesses the next few tokens so the main model can
// check them together. It reads (token, the main model's state before that token) pairs; this
// class keeps its attention cache over them and runs it. Its weights come from a side file made by
// tools/pack_mtp.py. A guess is only ever a proposal, so nothing here changes what the model says.
#include "core/ncq_loader.hpp"
#include "core/os_file.hpp"
#include "kernels/ncq_ops.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <string>
#include <vector>

namespace trex {

class Drafter {
public:
    static constexpr int MAX_T = 1024; // most positions recorded in one call

    ~Drafter() { unload(); }

    // cache_mb: VRAM for the drafter's experts (0 = choose from what is free).
    bool load(const std::string& path, const ModelParams& params, int max_ctx, int slots, int cache_mb,
              cudaStream_t stream);
    void unload();

    // Records positions [pos0, pos0 + T) of a conversation: emb[t] is the token's input vector and
    // hidden[t] the main model's final state after that token (both [T, dim], on the GPU).
    void observe(int slot, const __nv_bfloat16* emb, const __nv_bfloat16* hidden, int pos0, int T);

    // The state the drafter pairs with the next token of a conversation.
    void set_carry(int slot, const __nv_bfloat16* state_row);
    const __nv_bfloat16* carry(int slot) const { return carry_[slot]; }

    // Runs the drafter for one position: `emb` is the token there and `state` the state before it
    // (the main model's, or the drafter's own from the step before). Returns its new state, from
    // which the main model's output layer gives the guess for the following token.
    const __nv_bfloat16* step(int slot, const __nv_bfloat16* emb, const __nv_bfloat16* state, int pos);

    size_t vram_bytes() const { return vram_bytes_; }
    int cached_experts() const { return static_cast<int>(expert_in_.size()); }

private:
    void encode(int slot, const __nv_bfloat16* emb, const __nv_bfloat16* state, int pos0, int T);
    const uint8_t* expert(int id, const int32_t* needed);
    template <typename T> bool alloc(T** ptr, size_t count);

    ModelParams p_;
    cudaStream_t stream_ = nullptr;
    int max_ctx_ = 0;
    size_t vram_bytes_ = 0;
    std::vector<void*> owned_;

    os::File file_ = os::NO_FILE;
    void* view_ = nullptr;
    size_t view_len_ = 0;
    const uint8_t* experts_ = nullptr; // in the mapped file
    size_t expert_bytes_ = 0;

    // Weights
    Int8RowWeight fc_, q_, k_, v_, o_, idx_wq_, shared_w1_, shared_w2_, down_, up_;
    const __nv_bfloat16 *norm_hidden_ = nullptr, *norm_embed_ = nullptr, *attn_norm_ = nullptr,
        *ffn_norm_ = nullptr, *moe_norm_ = nullptr, *latent_norm_ = nullptr, *final_norm_ = nullptr,
        *iq_norm_w_ = nullptr, *iq_norm_b_ = nullptr, *ik_norm_w_ = nullptr, *ik_norm_b_ = nullptr,
        *idx_wk_ = nullptr, *idx_weights_ = nullptr, *gate_ = nullptr;
    const float* biases_ = nullptr;

    // Expert cache: which expert each VRAM slot holds, and where each expert is.
    uint8_t* d_experts_ = nullptr;
    std::vector<int> expert_in_, slot_of_;
    std::vector<uint64_t> used_;
    uint64_t clock_ = 0;

    // Per conversation
    std::vector<uint8_t*> kv_k_, kv_v_;
    std::vector<__nv_bfloat16*> idx_cache_, carry_;

    // Scratch
    __nv_bfloat16 *d_cat_ = nullptr, *d_x_ = nullptr, *d_n_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr,
        *d_q_ = nullptr, *d_da_ = nullptr, *d_o_ = nullptr, *d_resid_ = nullptr, *d_m_ = nullptr,
        *d_h_ = nullptr, *d_sh_ = nullptr, *d_sc_ = nullptr, *d_lat_ = nullptr, *d_ye_ = nullptr,
        *d_latn_ = nullptr, *d_up_ = nullptr, *d_out_ = nullptr, *d_iqin_ = nullptr, *d_iq_ = nullptr;
    float *d_ik_ = nullptr, *d_iw_ = nullptr, *d_scores_ = nullptr, *d_rl_ = nullptr, *d_rw_ = nullptr,
        *d_acc_ = nullptr;
    int32_t *d_topk_ = nullptr, *d_ids_ = nullptr, *h_ids_ = nullptr;
};

} // namespace trex
