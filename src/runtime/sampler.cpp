#include "runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace trex {

Sampler::Sampler(const SampleParams& params, int vocab_size) : params_(params), vocab_(vocab_size) {
    if (params_.has_seed) {
        rng_ = params_.seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL;
    } else {
        std::random_device rd;
        rng_ = (uint64_t(rd()) << 32) | rd();
    }
    if (rng_ == 0) rng_ = 1;
}

bool Sampler::greedy_only() const {
    return params_.temperature <= 1e-6f && params_.repetition_penalty == 1.0f &&
           params_.frequency_penalty == 0.0f && params_.presence_penalty == 0.0f && params_.logit_bias.empty();
}

float Sampler::adjusted(const float* logits, int32_t id) const {
    float v = logits[id];
    const auto bias = params_.logit_bias.find(id);
    if (bias != params_.logit_bias.end()) v += bias->second;
    const auto seen = counts_.find(id);
    if (seen != counts_.end()) {
        if (params_.repetition_penalty != 1.0f) {
            v = v > 0 ? v / params_.repetition_penalty : v * params_.repetition_penalty;
        }
        v -= params_.frequency_penalty * static_cast<float>(seen->second) + params_.presence_penalty;
    }
    return v;
}

double Sampler::random() {
    rng_ ^= rng_ >> 12; rng_ ^= rng_ << 25; rng_ ^= rng_ >> 27;
    return static_cast<double>((rng_ * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

int32_t Sampler::pick(const float* logits, const std::function<bool(int32_t)>& allowed) {
    scratch_.assign(logits, logits + vocab_);
    if (!greedy_only()) {
        for (const auto& [id, b] : params_.logit_bias) {
            if (id >= 0 && id < vocab_) scratch_[id] = adjusted(logits, id);
        }
        for (const auto& [id, n] : counts_) {
            if (id >= 0 && id < vocab_) scratch_[id] = adjusted(logits, id);
        }
    }

    const bool greedy = params_.temperature <= 1e-6f;
    const int want = greedy ? 1 : (params_.top_k > 0 ? std::min(params_.top_k, vocab_) : 256);

    order_.resize(vocab_);
    std::iota(order_.begin(), order_.end(), 0);
    auto better = [&](int32_t a, int32_t b) { return scratch_[a] > scratch_[b] || (scratch_[a] == scratch_[b] && a < b); };

    // Take the best `want` tokens the filter allows, sorting more of the vocabulary as needed.
    std::vector<int32_t> picked;
    picked.reserve(want);
    int sorted = 0, at = 0;
    while (static_cast<int>(picked.size()) < want && at < vocab_) {
        if (at == sorted) {
            const int next = std::min(vocab_, sorted == 0 ? std::max(want, 64) : sorted * 8);
            std::partial_sort(order_.begin() + sorted, order_.begin() + next, order_.end(), better);
            sorted = next;
        }
        const int32_t id = order_[at++];
        if (!std::isfinite(scratch_[id])) continue;
        if (!allowed || allowed(id)) picked.push_back(id);
        // A filtered pick does not hunt the whole vocabulary for more candidates.
        if (allowed && !picked.empty() && at > 4096) break;
    }
    if (picked.empty()) return -1;
    if (greedy || picked.size() == 1) return picked[0];

    const float top = scratch_[picked[0]] / params_.temperature;
    std::vector<double> probs(picked.size());
    double sum = 0.0;
    for (size_t i = 0; i < picked.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(scratch_[picked[i]] / params_.temperature - top));
        sum += probs[i];
    }
    size_t keep = picked.size();
    double cumulative = 0.0;
    for (size_t i = 0; i < picked.size(); ++i) {
        // probs[0] is 1 before normalizing, so min_p compares against it directly.
        if (i > 0 && params_.min_p > 0.0f && probs[i] < params_.min_p) { keep = i; break; }
        cumulative += probs[i] / sum;
        if (params_.top_p > 0.0f && params_.top_p < 1.0f && cumulative >= params_.top_p) { keep = i + 1; break; }
    }
    double total = 0.0;
    for (size_t i = 0; i < keep; ++i) total += probs[i];
    const double u = random() * total;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) return picked[i];
    }
    return picked[keep - 1];
}

} // namespace trex
