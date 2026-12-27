#pragma once
#include "kernels/ncq_ops.cuh"
#include <cstdint>
#include <string>
#include <vector>

namespace trex {

struct ModelParams {
    int   dim = 3072;
    int   n_sublayers = 72;
    int   head_dim = 256;
    int   hidden_dim = 12288;
    int   n_heads = 16;
    int   n_kv_heads = 1;
    float norm_eps = 1e-5f;
    int   vocab_size = 262144;
    int   dsa_topk = 2048;
    int   dsa_idx_heads = 4;
    int   dsa_idx_dim = 128;
    float dsa_norm_eps = 1e-6f;
    int   num_experts = 512;
    int   topk_experts = 10;
    float routed_scale = 3.16f;
    int   expert_hidden = 4096;
    int   expert_latent = 768;
    float clamp_scale = 16.0f;
    int   num_residuals = 3;
    float max_forget = 0.1f;
    int   gdp_n_heads = 24;
    int   gdp_qk_dim = 128;
    int   gdp_v_dim = 64;
    int   gdp_conv_k = 4;
    int   gdp_householder = 3;
    std::string pattern;
};

struct BlockSpec {
    int block_idx = 0;
    int mixer_sublayer = 0;
    int ffn_sublayer = -1;
    bool is_dsa = false;       // false = GDP, true = DSA
    int ffn_type = 0;          // 0 = none, 1 = dense, 2 = moe
    int gdp_idx = -1;          // 0..31
    int dsa_idx = -1;          // 0..7
    int moe_idx = -1;          // 0..27
};

struct BlockWeights {
    // Mixer connection + norm
    RawWeight attn_read_logit;
    RawWeight attn_norm;
    RawWeight attn_write_logit;
    RawWeight attn_ret_logit;

    // GDP weights
    LinearWeight gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate, gdp_wo;
    Df11Weight   gdp_w_decay, gdp_w_beta;
    RawWeight    gdp_q_conv, gdp_k_conv, gdp_v_conv;
    RawWeight    gdp_A_log, gdp_dt_bias, gdp_o_norm;

    // DSA weights
    LinearWeight  dsa_wq, dsa_wk, dsa_wv, dsa_wo;
    RawWeight     dsa_idx_q_in_norm_w, dsa_idx_q_in_norm_b;
    Int8RowWeight dsa_idx_wq_b;
    RawWeight     dsa_idx_wk, dsa_idx_weights_proj;
    RawWeight     dsa_idx_k_norm_w, dsa_idx_k_norm_b;

    // FFN connection + norm
    RawWeight ffn_read_logit;
    RawWeight ffn_norm;
    RawWeight ffn_write_logit;
    RawWeight ffn_ret_logit;

    // Dense FFN
    LinearWeight dense_w1, dense_w2;

    // Shortcut MoE
    RawWeight    shortcut_read_logit;
    RawWeight    shortcut_pre_norm;
    LinearWeight sh_w1, sh_w2;
    Df11Weight   router_gate;
    RawWeight    router_biases;
    LinearWeight routed_down;
    RawWeight    routed_norm;
    LinearWeight routed_up;
};

struct ExpertHostMeta {
    uint64_t slab_off = 0;
    uint32_t slab_bytes = 0;
    uint32_t off_w1_soa = 0;
    uint32_t off_w1_alpha = 0;
    uint32_t off_w1_sv = 0;       // NCQ-v2-CPTC16 only
    uint32_t off_w2_soa = 0;
    uint32_t off_w2_shifts = 0;
    uint32_t off_w2_alpha = 0;
    uint8_t  w1_rid = 0;
    uint8_t  w1_lbits = 12;
    uint8_t  w2_rid = 0;
    uint8_t  w2_lbits = 12;
    uint32_t w1_seed = 0;
    float    init_priority = 0.0f;
};

struct MoELayerHost {
    int sublayer = -1;
    bool is_v2 = false;
    uint8_t* data = nullptr; // contiguous slab buffer for all 512 experts
    void*    view_base = nullptr; // set when `data` points into a read-only file mapping
    size_t   view_len = 0;        // bytes of that mapping
    size_t   total_bytes = 0;
    bool     pinned = false;
    size_t   max_slab_bytes = 0;
    std::vector<ExpertHostMeta> experts; // [512]
};

struct LoadOptions {
    // Most VRAM the non-expert core may use; weights past it stay in pinned system RAM.
    size_t vram_core_budget = SIZE_MAX;
    // Expert layers: 0 = auto, 1 = map from the model file, 2 = copy into locked RAM.
    int host_mode = 0;
};

class NCQModelData {
public:
    ~NCQModelData();

    bool load(const std::string& model_path, std::string& out_params_path, std::string& out_tekken_path,
              const LoadOptions& lo = {});
    void release();

    // Non-empty when loaded from a single-file .trex container with embedded tekken.json
    const std::string& embedded_tekken_json() const { return embedded_tekken_json_; }
    void clear_embedded_tekken_json() { std::string().swap(embedded_tekken_json_); }

    // Decode single DF11 g128 tok_embeddings row on CPU into BF16 [3072]
    void decode_embedding_row(int32_t tok_id, uint16_t* out_bf16) const;

    const ModelParams& params() const { return params_; }
    const std::vector<BlockSpec>& blocks() const { return blocks_; }
    const std::vector<BlockWeights>& block_weights() const { return bw_; }
    const std::vector<MoELayerHost>& moe_layers() const { return moe_layers_; }
    const RawWeight& readout_logit() const { return readout_logit_; }
    const RawWeight& final_norm() const { return final_norm_; }
    const LinearWeight& output_weight() const { return output_weight_; }

    size_t vram_non_expert_bytes() const { return vram_arena_bytes_; }
    size_t host_non_expert_bytes() const { return host_arena_bytes_; }
    int    mapped_moe_layers() const { return mapped_moe_layers_; }
    size_t ram_tok_emb_bytes() const { return emb_pa_.size() + emb_pe_.size() * 4 + emb_em_.size(); }
    size_t ram_moe_bytes() const { return ram_moe_bytes_; }
    int    pinned_moe_layers() const { return pinned_moe_layers_; }
    size_t max_expert_slab_bytes() const { return max_slab_bytes_; }

    // Image encoder section of a .trex file: its JSON header (empty if the model has none),
    // where the weights start, and the file.
    const std::string& vision_json() const { return vision_json_; }
    uint64_t vision_offset() const { return vision_offset_; }
    const std::string& container_path() const { return container_path_; }

private:
    ModelParams params_;
    std::vector<BlockSpec> blocks_;
    std::vector<BlockWeights> bw_;

    // VRAM arena holding all non-expert resident=="vram" tensors
    uint8_t* d_non_experts_ = nullptr;
    size_t   vram_arena_bytes_ = 0;
    // Core weights that did not fit in VRAM (GPU reads them over PCIe)
    uint8_t* h_non_experts_ = nullptr;
    size_t   host_arena_bytes_ = 0;
    int      mapped_moe_layers_ = 0;

    RawWeight    readout_logit_;
    RawWeight    final_norm_;
    LinearWeight output_weight_;

    // Host RAM tok_embeddings.weight (DF11 g128)
    int emb_rows_ = 0;
    int emb_cols_ = 0;
    std::vector<uint8_t>  emb_pa_;
    std::vector<uint32_t> emb_pe_;
    std::vector<uint8_t>  emb_em_;

    // Host RAM routed MoE layers [28]
    std::vector<MoELayerHost> moe_layers_;
    size_t ram_moe_bytes_ = 0;
    size_t max_slab_bytes_ = 0;
    int    pinned_moe_layers_ = 0;
    std::string embedded_tekken_json_;
    std::string vision_json_, container_path_;
    uint64_t vision_offset_ = 0;
};

} // namespace trex
