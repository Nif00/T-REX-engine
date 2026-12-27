#pragma once
// Picks the next token from the logits: temperature, top-k, top-p, min-p, the OpenAI and
// llama.cpp penalties, logit_bias, a seed, and an optional filter (the JSON grammar).
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

namespace trex {

struct SampleParams {
    float temperature = 0.0f;       // 0 = greedy
    int   top_k = 40;               // 0 = no limit
    float top_p = 0.95f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    std::map<int32_t, float> logit_bias;
    bool     has_seed = false;
    uint64_t seed = 0;
};

class Sampler {
public:
    Sampler(const SampleParams& params, int vocab_size);

    // True when the engine's on-GPU argmax gives the same answer as pick().
    bool greedy_only() const;

    // The next token, or -1 if `allowed` refuses every one. `allowed` may be empty.
    int32_t pick(const float* logits, const std::function<bool(int32_t)>& allowed = {});

    void note(int32_t token) { counts_[token]++; }

private:
    float adjusted(const float* logits, int32_t id) const;
    double random();

    SampleParams params_;
    int vocab_;
    uint64_t rng_;
    std::unordered_map<int32_t, int> counts_; // tokens generated so far
    std::vector<float> scratch_;
    std::vector<int32_t> order_;
};

} // namespace trex
