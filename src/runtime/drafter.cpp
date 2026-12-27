#include "runtime/drafter.hpp"
#include "core/gpu_mem_info.hpp"
#include "kernels/drafter_ops.cuh"
#include "third_party/json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace trex {
namespace {

constexpr int TOPK = 10;
constexpr size_t EXPERT_Q = 4096 * 768; // bytes of each of an expert's two int8 matrices

} // namespace

template <typename T>
bool Drafter::alloc(T** ptr, size_t count) {
    const size_t bytes = count * sizeof(T);
    void* p = nullptr;
    if (const cudaError_t e = cudaMalloc(&p, bytes); e != cudaSuccess) {
        std::fprintf(stderr, "[drafter] not enough VRAM (%zu bytes): %s\n", bytes, cudaGetErrorString(e));
        return false;
    }
    owned_.push_back(p);
    vram_bytes_ += bytes;
    *ptr = static_cast<T*>(p);
    return true;
}

bool Drafter::load(const std::string& path, const ModelParams& params, int max_ctx, int slots, int cache_mb,
                   cudaStream_t stream) {
    unload();
    p_ = params;
    stream_ = stream;
    max_ctx_ = max_ctx;

    file_ = os::open_read(path);
    uint64_t size = 0;
    if (file_ == os::NO_FILE || !os::file_size(file_, size) || size < 16) {
        std::fprintf(stderr, "[drafter] cannot open %s\n", path.c_str());
        return false;
    }
    const uint8_t* base = os::map_region(file_, 0, size, &view_, &view_len_);
    uint64_t header_len = 0;
    if (base) std::memcpy(&header_len, base + 8, 8);
    if (!base || std::memcmp(base, "TRXMTP01", 8) != 0 || header_len > size - 16) {
        std::fprintf(stderr, "[drafter] %s is not a drafter file made by tools/pack_mtp.py\n", path.c_str());
        return false;
    }
    const auto head = nlohmann::json::parse(base + 16, base + 16 + header_len, nullptr, false);
    const size_t data_at = (16 + header_len + 4095) / 4096 * 4096;
    if (head.is_discarded() || head.value("experts", 0) != p_.num_experts ||
        head.value("latent", 0) != p_.expert_latent || head.value("hidden", 0) != 4096 ||
        head.value("expert_bytes", size_t(0)) != 2 * EXPERT_Q + 4096 * 4 + 768 * 4 || p_.dim != 3072) {
        std::fprintf(stderr, "[drafter] %s was made for a different model\n", path.c_str());
        return false;
    }
    expert_bytes_ = head["expert_bytes"];

    bool ok = true;
    auto find = [&](const std::string& name, const char* type, std::vector<size_t>& shape) -> const uint8_t* {
        const auto& tensors = head["tensors"];
        if (!tensors.contains(name) || tensors[name].value("type", "") != type) { ok = false; return nullptr; }
        shape = tensors[name]["shape"].get<std::vector<size_t>>();
        size_t bytes = type == std::string("f32") ? 4 : type == std::string("bf16") ? 2 : 1;
        for (size_t d : shape) bytes *= d;
        const size_t off = data_at + tensors[name].value("offset", size_t(0));
        if (off + bytes > size) { ok = false; return nullptr; }
        return base + off;
    };
    auto upload = [&](const uint8_t* src, size_t bytes) -> uint8_t* {
        uint8_t* dst = nullptr;
        if (!src || !alloc(&dst, bytes) || cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return dst;
    };
    auto vec = [&](const char* name, size_t n) {
        std::vector<size_t> shape;
        const uint8_t* src = find(name, "bf16", shape);
        size_t count = 1;
        for (size_t d : shape) count *= d;
        if (count != n) ok = false;
        return reinterpret_cast<const __nv_bfloat16*>(ok ? upload(src, n * 2) : nullptr);
    };
    auto mat = [&](const std::string& name, int rows, int cols) {
        std::vector<size_t> shape, scale_shape;
        const uint8_t* q = find(name, "i8", shape);
        const uint8_t* scale = find(name + ".scale", "f32", scale_shape);
        Int8RowWeight w;
        if (!ok || shape != std::vector<size_t>{ size_t(rows), size_t(cols) } ||
            scale_shape != std::vector<size_t>{ size_t(rows) }) {
            ok = false;
            return w;
        }
        w.q = reinterpret_cast<const int8_t*>(upload(q, size_t(rows) * cols));
        w.scale = reinterpret_cast<const float*>(upload(scale, size_t(rows) * 4));
        w.rows = rows;
        w.cols = cols;
        return w;
    };

    const int dim = p_.dim, latent = p_.expert_latent;
    norm_hidden_ = vec("norm_hidden", dim);
    norm_embed_ = vec("norm_embed", dim);
    attn_norm_ = vec("attn_norm", dim);
    ffn_norm_ = vec("ffn_norm", dim);
    moe_norm_ = vec("moe_norm", dim);
    latent_norm_ = vec("latent_norm", latent);
    final_norm_ = vec("final_norm", dim);
    iq_norm_w_ = vec("idx_q_norm_w", dim);
    iq_norm_b_ = vec("idx_q_norm_b", dim);
    ik_norm_w_ = vec("idx_k_norm_w", 128);
    ik_norm_b_ = vec("idx_k_norm_b", 128);
    idx_wk_ = vec("idx_wk", size_t(128) * dim);
    idx_weights_ = vec("idx_weights", size_t(4) * dim);
    gate_ = vec("gate", size_t(p_.num_experts) * dim);
    {
        std::vector<size_t> shape;
        const uint8_t* src = find("router_biases", "f32", shape);
        biases_ = reinterpret_cast<const float*>(ok ? upload(src, size_t(p_.num_experts) * 4) : nullptr);
    }
    fc_ = mat("fc", dim, 2 * dim);
    q_ = mat("q", 4096, dim);
    k_ = mat("k", 256, dim);
    v_ = mat("v", 256, dim);
    o_ = mat("o", dim, 4096);
    idx_wq_ = mat("idx_wq", 512, dim);
    shared_w1_ = mat("shared_w1", 4096, dim);
    shared_w2_ = mat("shared_w2", dim, 4096);
    down_ = mat("down", latent, dim);
    up_ = mat("up", dim, latent);
    {
        std::vector<size_t> shape;
        const auto& tensors = head["tensors"];
        const size_t off = data_at + (tensors.contains("experts") ? tensors["experts"].value("offset", size_t(0)) : size);
        if (off + expert_bytes_ * p_.num_experts > size) ok = false;
        else experts_ = base + off;
    }
    if (!ok) {
        std::fprintf(stderr, "[drafter] %s is damaged or incomplete\n", path.c_str());
        return false;
    }

    // Scratch
    ok = alloc(&d_cat_, size_t(MAX_T) * 2 * dim) && alloc(&d_x_, size_t(MAX_T) * dim) &&
         alloc(&d_n_, size_t(MAX_T) * dim) && alloc(&d_k_, size_t(MAX_T) * 256) &&
         alloc(&d_v_, size_t(MAX_T) * 256) && alloc(&d_ik_, size_t(MAX_T) * 128) &&
         alloc(&d_q_, 4096) && alloc(&d_da_, 4096) && alloc(&d_o_, dim) && alloc(&d_resid_, dim) &&
         alloc(&d_m_, dim) && alloc(&d_h_, 4096) && alloc(&d_sh_, dim) && alloc(&d_sc_, dim) &&
         alloc(&d_lat_, latent) && alloc(&d_ye_, latent) && alloc(&d_latn_, latent) && alloc(&d_up_, dim) &&
         alloc(&d_out_, dim) && alloc(&d_iqin_, dim) && alloc(&d_iq_, 512) && alloc(&d_iw_, 4) &&
         alloc(&d_scores_, size_t(max_ctx)) && alloc(&d_rl_, size_t(p_.num_experts)) && alloc(&d_rw_, TOPK) &&
         alloc(&d_acc_, latent) && alloc(&d_topk_, size_t(p_.dsa_topk)) && alloc(&d_ids_, TOPK);
    if (!ok || cudaHostAlloc(&h_ids_, TOPK * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) return false;

    kv_k_.resize(slots);
    kv_v_.resize(slots);
    idx_cache_.resize(slots);
    carry_.resize(slots);
    for (int s = 0; s < slots; ++s) {
        if (!alloc(&kv_k_[s], size_t(max_ctx) * 256) || !alloc(&kv_v_[s], size_t(max_ctx) * 256) ||
            !alloc(&idx_cache_[s], size_t(max_ctx) * 128) || !alloc(&carry_[s], dim)) return false;
        cudaMemset(carry_[s], 0, size_t(dim) * 2);
    }

    // The experts: all of them if the card has plenty of room, else a slice of what is free.
    size_t free_b = 0, total_b = 0;
    gpu_mem_info(&free_b, &total_b);
    size_t budget = cache_mb > 0 ? size_t(cache_mb) << 20 : free_b * 15 / 100;
    const size_t count = std::clamp<size_t>(budget / expert_bytes_, 4 * TOPK, size_t(p_.num_experts));
    if (!alloc(&d_experts_, count * expert_bytes_)) return false;
    expert_in_.assign(count, -1);
    used_.assign(count, 0);
    slot_of_.assign(p_.num_experts, -1);
    // Read the file once now, in order, so that first uses do not seek around a slow disk.
    os::prefetch(const_cast<uint8_t*>(experts_), expert_bytes_ * p_.num_experts);
    std::printf("[drafter] loaded: %.0f MiB of VRAM, %zu of %d experts kept on the GPU\n",
                vram_bytes_ / 1048576.0, count, p_.num_experts);
    return true;
}

void Drafter::unload() {
    for (void* p : owned_) cudaFree(p);
    owned_.clear();
    if (h_ids_) cudaFreeHost(h_ids_);
    h_ids_ = nullptr;
    if (view_) os::unmap_region(view_, view_len_);
    view_ = nullptr;
    if (file_ != os::NO_FILE) os::close_file(file_);
    file_ = os::NO_FILE;
    kv_k_.clear();
    kv_v_.clear();
    idx_cache_.clear();
    carry_.clear();
    expert_in_.clear();
    slot_of_.clear();
    used_.clear();
    vram_bytes_ = 0;
}

void Drafter::set_carry(int slot, const __nv_bfloat16* state_row) {
    cudaMemcpyAsync(carry_[slot], state_row, size_t(p_.dim) * 2, cudaMemcpyDeviceToDevice, stream_);
}

// The input layer and the parts of attention that later positions read back: keys, values and the
// indexer's keys. Leaves x in d_x_ and its normalised form in d_n_.
void Drafter::encode(int slot, const __nv_bfloat16* emb, const __nv_bfloat16* state, int pos0, int T) {
    const int dim = p_.dim;
    launch_rmsnorm_rows_bf16(emb, dim, norm_embed_, d_cat_, 2 * dim, dim, p_.norm_eps, T, stream_);
    launch_rmsnorm_rows_bf16(state, dim, norm_hidden_, d_cat_ + dim, 2 * dim, dim, p_.norm_eps, T, stream_);
    launch_int8_gemm_batch_bf16(fc_, d_cat_, d_x_, T, stream_);
    launch_rmsnorm_rows_bf16(d_x_, dim, attn_norm_, d_n_, dim, dim, p_.norm_eps, T, stream_);
    launch_int8_gemm_batch_bf16(k_, d_n_, d_k_, T, stream_);
    launch_int8_gemm_batch_bf16(v_, d_n_, d_v_, T, stream_);
    launch_dsa_kv_append_batch(kv_k_[slot], kv_v_[slot], d_k_, d_v_, pos0, T, stream_);
    launch_bf16_gemm_batch_f32(idx_wk_, d_n_, d_ik_, 128, dim, T, stream_);
    launch_dsa_idx_k_norm_append_batch(d_ik_, ik_norm_w_, ik_norm_b_, idx_cache_[slot], pos0, T,
                                       p_.dsa_norm_eps, stream_);
}

void Drafter::observe(int slot, const __nv_bfloat16* emb, const __nv_bfloat16* hidden, int pos0, int T) {
    if (T <= 0 || T > MAX_T || pos0 + T > max_ctx_) return;
    const int dim = p_.dim;
    // Each token is paired with the main model's state before it: the carried one for the first,
    // nothing at the very start of a conversation.
    if (pos0 == 0) cudaMemsetAsync(carry_[slot], 0, size_t(dim) * 2, stream_);
    const __nv_bfloat16* state = carry_[slot];
    if (T > 1) {
        // [carry, hidden[0 .. T-2]], assembled in d_x_: encode() reads it before it writes d_x_
        cudaMemcpyAsync(d_x_, carry_[slot], size_t(dim) * 2, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(d_x_ + dim, hidden, size_t(T - 1) * dim * 2, cudaMemcpyDeviceToDevice, stream_);
        state = d_x_;
    }
    encode(slot, emb, state, pos0, T);
    set_carry(slot, hidden + size_t(T - 1) * dim);
}

const uint8_t* Drafter::expert(int id, const int32_t* needed) {
    int at = slot_of_[id];
    if (at < 0) {
        // Take the slot unused longest among those this step does not need.
        uint64_t oldest = UINT64_MAX;
        for (int s = 0; s < static_cast<int>(expert_in_.size()); ++s) {
            const int held = expert_in_[s];
            if (held >= 0 && std::find(needed, needed + TOPK, held) != needed + TOPK) continue;
            if (used_[s] < oldest) { oldest = used_[s]; at = s; }
        }
        if (expert_in_[at] >= 0) slot_of_[expert_in_[at]] = -1;
        expert_in_[at] = id;
        slot_of_[id] = at;
        cudaMemcpyAsync(d_experts_ + size_t(at) * expert_bytes_, experts_ + size_t(id) * expert_bytes_,
                        expert_bytes_, cudaMemcpyHostToDevice, stream_);
    }
    used_[at] = ++clock_;
    return d_experts_ + size_t(at) * expert_bytes_;
}

const __nv_bfloat16* Drafter::step(int slot, const __nv_bfloat16* emb, const __nv_bfloat16* state, int pos) {
    const int dim = p_.dim, latent = p_.expert_latent, seq = pos + 1;
    encode(slot, emb, state, pos, 1);

    // Attention over the drafter's own cache
    launch_int8_gemm_batch_bf16(q_, d_n_, d_q_, 1, stream_);
    if (seq <= p_.dsa_topk) {
        launch_dsa_mqa_dense_batch(d_q_, kv_k_[slot], kv_v_[slot], d_da_, pos, 1, stream_);
    } else {
        launch_layernorm_f32_to_bf16_batch(d_n_, iq_norm_w_, iq_norm_b_, d_iqin_, dim, p_.dsa_norm_eps, 1, stream_);
        launch_tc_int8_gemm_bf16(idx_wq_, d_iqin_, d_iq_, 1, stream_);
        launch_bf16_gemm_batch_f32(idx_weights_, d_n_, d_iw_, 4, dim, 1, stream_);
        launch_dsa_idx_score_batch(d_iq_, d_iw_, idx_cache_[slot], d_scores_, pos, 1, seq, stream_);
        launch_dsa_topk2048_batch(d_scores_, d_topk_, pos, 1, seq, p_.dsa_topk, stream_);
        launch_dsa_mqa_sparse_prefill(d_q_, kv_k_[slot], kv_v_[slot], d_topk_, d_da_, pos, 1, p_.dsa_topk, stream_);
    }
    launch_int8_gemm_batch_bf16(o_, d_da_, d_o_, 1, stream_);
    cudaMemcpyAsync(d_resid_, d_x_, size_t(dim) * 2, cudaMemcpyDeviceToDevice, stream_);
    launch_vec_add_bf16(d_resid_, d_o_, dim, stream_);

    // Shared expert on the state after attention, routed experts on the state before it
    launch_rmsnorm_rows_bf16(d_resid_, dim, ffn_norm_, d_m_, dim, dim, p_.norm_eps, 1, stream_);
    launch_int8_gemm_batch_bf16_relu2(shared_w1_, d_m_, d_h_, 1, p_.clamp_scale, stream_);
    launch_int8_gemm_batch_bf16(shared_w2_, d_h_, d_sh_, 1, stream_);
    launch_rmsnorm_rows_bf16(d_x_, dim, moe_norm_, d_sc_, dim, dim, p_.norm_eps, 1, stream_);
    launch_bf16_gemm_batch_f32(gate_, d_sc_, d_rl_, p_.num_experts, dim, 1, stream_);
    launch_router_topk10_batch(d_rl_, biases_, d_ids_, d_rw_, h_ids_, p_.routed_scale, 1, stream_);
    launch_int8_gemm_batch_bf16(down_, d_sc_, d_lat_, 1, stream_);
    cudaStreamSynchronize(stream_); // the chosen experts must be known before they can be fetched

    cudaMemsetAsync(d_acc_, 0, size_t(latent) * sizeof(float), stream_);
    for (int k = 0; k < TOPK; ++k) {
        const uint8_t* e = expert(h_ids_[k], h_ids_);
        const float* scales = reinterpret_cast<const float*>(e + 2 * EXPERT_Q);
        const Int8RowWeight w1{ reinterpret_cast<const int8_t*>(e), scales, 4096, latent };
        const Int8RowWeight w2{ reinterpret_cast<const int8_t*>(e + EXPERT_Q), scales + 4096, latent, 4096 };
        launch_int8_gemm_batch_bf16_relu2(w1, d_lat_, d_h_, 1, p_.clamp_scale, stream_);
        launch_int8_gemm_batch_bf16(w2, d_h_, d_ye_, 1, stream_);
        launch_weighted_add_f32(d_acc_, d_ye_, d_rw_ + k, latent, stream_);
    }
    launch_rmsnorm_f32_to_bf16_batch(d_acc_, latent_norm_, d_latn_, p_.norm_eps, 1, stream_);
    launch_int8_gemm_batch_bf16(up_, d_latn_, d_up_, 1, stream_);

    launch_vec_add_bf16(d_resid_, d_sh_, dim, stream_);
    launch_vec_add_bf16(d_resid_, d_up_, dim, stream_);
    launch_rmsnorm_rows_bf16(d_resid_, dim, final_norm_, d_out_, dim, dim, p_.norm_eps, 1, stream_);
    return d_out_;
}

} // namespace trex
