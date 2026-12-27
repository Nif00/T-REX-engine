// Speculative decoding: the drafter guesses a few tokens, the model checks them in one pass, and
// whatever it would not have said is rolled back. Tokens are still picked from the model's own
// logits one by one, so replies are distributed exactly as without a drafter.
#include "runtime/trex_engine.hpp"
#include "runtime/drafter.hpp"
#include "kernels/ncq_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace trex {
namespace {

constexpr int GDP_STATE = 24 * 128 * 64, Q_HIST = 3072 * 3, K_HIST = 9216 * 3, V_HIST = 4608 * 3;
constexpr size_t LAYER_STATE = size_t(GDP_STATE) + Q_HIST + K_HIST + V_HIST; // floats

} // namespace

bool TrexEngine::load_drafter() {
    if (!has_all_v2_) {
        std::fprintf(stderr, "[drafter] speculative decoding needs a T-REX (NCQ-v2) model\n");
        return false;
    }
    const int dim = data_.params().dim;
    drafter_ = std::make_unique<Drafter>();
    if (!drafter_->load(opts_.draft_path, data_.params(), max_ctx_, slots(), opts_.draft_cache_mb, compute_)) {
        return false;
    }
    draft_depth_ = 3; // what the model's drafter was trained for
    if (cudaMalloc(reinterpret_cast<void**>(&d_hidden_), size_t(MAX_PF_T) * dim * 2) != cudaSuccess) return false;
    spec_.assign(slots(), Speculation{});
    for (Speculation& sp : spec_) {
        if (cudaMalloc(reinterpret_cast<void**>(&sp.hidden), size_t(MAX_SPEC) * dim * 2) != cudaSuccess) return false;
        sp.snapshots.assign(draft_depth_, nullptr); // a run of 1 + depth tokens can be cut in depth places
        for (float*& snapshot : sp.snapshots) {
            if (cudaMalloc(reinterpret_cast<void**>(&snapshot), gdp_state_.size() * LAYER_STATE * sizeof(float)) != cudaSuccess) {
                std::fprintf(stderr, "[drafter] not enough VRAM for the rollback buffers\n");
                return false;
            }
        }
    }
    return true;
}

void TrexEngine::free_drafter() {
    for (Speculation& sp : spec_) {
        for (float* snapshot : sp.snapshots) if (snapshot) cudaFree(snapshot);
        if (sp.hidden) cudaFree(sp.hidden);
    }
    spec_.clear();
    if (d_hidden_) cudaFree(d_hidden_);
    d_hidden_ = nullptr;
    drafter_.reset();
}

void TrexEngine::copy_layer(float* snapshot, int gi, bool restore) {
    float* at = snapshot + size_t(gi) * LAYER_STATE;
    const std::pair<float*, size_t> parts[4] = {
        { gdp_state_[gi], GDP_STATE }, { gdp_q_hist_[gi], Q_HIST }, { gdp_k_hist_[gi], K_HIST }, { gdp_v_hist_[gi], V_HIST } };
    for (const auto& [live, count] : parts) {
        cudaMemcpyAsync(restore ? live : at, restore ? at : live, count * sizeof(float), cudaMemcpyDeviceToDevice, compute_);
        at += count;
    }
}

// The last forward's final-norm state for each of its T positions, handed to the drafter.
void TrexEngine::after_forward(int T) {
    if (!drafter_) return;
    const auto& p = data_.params();
    launch_wide_read_rmsnorm(
        d_streams_,
        static_cast<const __nv_bfloat16*>(data_.readout_logit().ptr),
        static_cast<const __nv_bfloat16*>(data_.final_norm().ptr),
        d_hidden_, p.dim, p.norm_eps, T, compute_);
    drafter_->observe(slot_, d_emb_, d_hidden_, pos_ - T, T);
    if (T <= MAX_SPEC) {
        cudaMemcpyAsync(spec_[slot_].hidden, d_hidden_, size_t(T) * p.dim * 2, cudaMemcpyDeviceToDevice, compute_);
    }
}

const float* TrexEngine::logits_from(const __nv_bfloat16* state_row) {
    const auto& w = data_.output_weight();
    if (w.is_cptc()) launch_cptc16_dense_gemv_f32(w.cptc, state_row, d_logits_, d_dense_xi8_, d_dense_xsc_, compute_);
    else launch_df11_gemv_f32(w.df11, state_row, d_logits_, compute_);
    cudaMemcpyAsync(h_logits_, d_logits_, size_t(data_.params().vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, compute_);
    if (cudaStreamSynchronize(compute_) != cudaSuccess) return nullptr;
    return h_logits_;
}

const float* TrexEngine::draft_forward(int32_t current, int max_drafts, StepStats* stats) {
    if (!drafter_) return forward_token(current, true, stats);
    Speculation& sp = spec_[slot_];
    const bool guessed = sp.used > 0 && sp.used < static_cast<int>(sp.ran.size()) && sp.ran[sp.used] == current;
    if (guessed) {
        if (stats) stats->accepted++;
    } else {
        draft_settle();
        if (!speculate(current, max_drafts, stats)) return nullptr;
    }
    // The last pass holds the logits after each of its tokens.
    return logits_from(sp.hidden + size_t(sp.used++) * data_.params().dim);
}

// Runs `current` and the drafter's guesses after it through the model in one pass.
bool TrexEngine::speculate(int32_t current, int max_drafts, StepStats* stats) {
    if (pos_ >= max_ctx_) return false;
    Speculation& sp = spec_[slot_];
    sp.ran.assign(1, current);
    sp.used = 0;
    sp.pos0 = pos_;

    const int dim = data_.params().dim, vocab = data_.params().vocab_size;
    // Nothing comes before the first position, so there is nothing to draft from there.
    const int depth = pos_ == 0 ? 0 : std::min({ max_drafts, draft_depth_, max_ctx_ - pos_ - 1 });
    const __nv_bfloat16* state = drafter_->carry(slot_);
    float probability = 1.0f;
    for (int i = 0; i < depth; ++i) {
        input_row(sp.ran.back(), h_emb_bf16_);
        cudaMemcpyAsync(d_emb_, h_emb_bf16_, size_t(dim) * 2, cudaMemcpyHostToDevice, compute_);
        state = drafter_->step(slot_, d_emb_, state, pos_ + i);
        const float* logits = logits_from(state);
        if (!logits) break;
        const int best = static_cast<int>(std::max_element(logits, logits + vocab) - logits);
        // How sure the drafter is of it: a guess costs a pass through the model, so poor ones are not made.
        float sum = 0.0f;
        for (int v = 0; v < vocab; ++v) {
            const float d = logits[v] - logits[best];
            if (d > -16.0f) sum += std::exp(d);
        }
        probability /= std::max(sum, 1.0f);
        if (probability < opts_.draft_min_p) break;
        sp.ran.push_back(best);
        if (tok_.is_stop(best)) break;
    }

    const int T = static_cast<int>(sp.ran.size());
    if (T == 1) {
        forward_token(current, false, stats);
    } else {
        recording_ = true;
        forward_prefill_chunk(sp.ran.data(), T, false, stats);
        recording_ = false;
    }
    if (pos_ != sp.pos0 + T) {
        sp.ran.clear();
        return false;
    }
    if (stats) stats->drafted += T - 1;
    return true;
}

// Keeps the confirmed tokens of the last pass and forgets the rest.
void TrexEngine::draft_settle() {
    if (!drafter_) return;
    Speculation& sp = spec_[slot_];
    const int T = static_cast<int>(sp.ran.size());
    if (T == 0) return;
    const int used = std::clamp(sp.used, 1, T);
    if (used < T) {
        for (int gi = 0; gi < static_cast<int>(gdp_state_.size()); ++gi) copy_layer(sp.snapshots[used - 1], gi, true);
        pos_ = sp.pos0 + used;
    }
    drafter_->set_carry(slot_, sp.hidden + size_t(used - 1) * data_.params().dim);
    cudaStreamSynchronize(compute_);
    sp.ran.clear();
    sp.used = 0;
}

} // namespace trex
