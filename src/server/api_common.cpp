#include "server/api.hpp"

#include <chrono>
#include <cstdlib>

namespace trex {

int64_t unix_time() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

SampleParams read_sampling(const ojson& body, float default_temperature) {
    SampleParams p;
    p.temperature = field(body, "temperature", default_temperature);
    p.top_k = field(body, "top_k", 40);
    p.top_p = field(body, "top_p", 0.95f);
    p.min_p = field(body, "min_p", 0.0f);
    p.repetition_penalty = field(body, "repetition_penalty", field(body, "repeat_penalty", 1.0f));
    p.frequency_penalty = field(body, "frequency_penalty", 0.0f);
    p.presence_penalty = field(body, "presence_penalty", 0.0f);
    if (!(p.temperature >= 0.0f)) throw chat::RequestError("\"temperature\" must be 0 or more");
    if (!(p.repetition_penalty > 0.0f)) throw chat::RequestError("\"repetition_penalty\" must be above 0");
    if (!(p.min_p >= 0.0f && p.min_p <= 1.0f)) throw chat::RequestError("\"min_p\" must be between 0 and 1");
    const auto bias = body.find("logit_bias");
    if (bias != body.end() && !bias->is_null()) {
        if (!bias->is_object()) throw chat::RequestError("\"logit_bias\" must map token ids to numbers");
        for (auto it = bias->begin(); it != bias->end(); ++it) {
            char* end = nullptr;
            const long id = std::strtol(it.key().c_str(), &end, 10);
            if (!end || *end || it.key().empty() || !it.value().is_number()) {
                throw chat::RequestError("\"logit_bias\" must map token ids to numbers");
            }
            p.logit_bias[static_cast<int32_t>(id)] = it.value().get<float>();
        }
    }
    const auto seed = body.find("seed");
    if (seed != body.end() && !seed->is_null()) {
        if (!seed->is_number_integer()) throw chat::RequestError("\"seed\" must be a whole number");
        p.has_seed = true;
        p.seed = static_cast<uint64_t>(seed->get<int64_t>());
    }
    return p;
}

void apply_tool_choice(const TekkenTokenizer& tok, const std::string& choice, GenRequest& request) {
    if (choice.empty() || choice == "auto" || choice == "none") return; // "none" never got the tools
    if (request.tools.empty()) throw chat::RequestError("\"tool_choice\" needs \"tools\"");
    const int32_t open = tok.special_id("[TOOL_CALLS]");
    if (choice == "required" || choice == "any") {
        request.prompt.push_back(open);
        request.forced_any_call = true;
        return;
    }
    for (const auto& t : request.tools) {
        if (t["function"]["name"] != choice) continue;
        request.prompt.push_back(open);
        tok.encode_text(choice, request.prompt);
        request.prompt.push_back(tok.special_id("[ARGS]"));
        request.forced_call = choice;
        request.call_schema = chat::Schema::compile(t["function"]["parameters"]);
        return;
    }
    throw chat::RequestError("\"tool_choice\" names a tool that is not in \"tools\": " + choice);
}

} // namespace trex
