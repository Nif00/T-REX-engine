#pragma once
// What the HTTP layer hands to each API (OpenAI, Anthropic, Responses).
#include "chat/chat_format.hpp"
#include "server/generation.hpp"
#include "server/http_server.hpp"

#include <cstdint>
#include <string>

namespace trex {

using chat::ojson;

// One client connection.
class Conn {
public:
    virtual ~Conn() = default;
    virtual void reply(int code, const ojson& body) = 0;
    virtual void start_events() = 0;                                   // begin an SSE stream
    virtual bool event(const char* name, const std::string& data) = 0; // name may be null
    bool headers_sent = false;
    bool gone = false;
};

struct ApiContext {
    TrexEngine& engine;
    const ServerConfig& cfg;
    Scheduler& scheduler;
    chat::ImageHandler* images = nullptr;
};

inline std::string dump_json(const ojson& j) {
    // Text from the model can hold bytes that are not valid UTF-8; never let dump() throw on it.
    return j.dump(-1, ' ', false, ojson::error_handler_t::replace);
}

int64_t unix_time();

// A request field, or `fallback` when it is missing or null. Throws RequestError on a wrong type.
template <class T>
T field(const ojson& j, const char* key, T fallback) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return fallback;
    try {
        return it->get<T>();
    } catch (const std::exception&) {
        throw chat::RequestError(std::string("\"") + key + "\" has the wrong type");
    }
}

// temperature, top_k, top_p, min_p, penalties, logit_bias and seed.
SampleParams read_sampling(const ojson& body, float default_temperature);

// "auto", "none", "required"/"any" or a tool's name, applied to the prompt and the request.
void apply_tool_choice(const TekkenTokenizer& tok, const std::string& choice, GenRequest& request);

void handle_openai(ApiContext& ctx, Conn& conn, const ojson& body, bool is_chat);
void handle_anthropic(ApiContext& ctx, Conn& conn, const ojson& body);
void handle_anthropic_count(ApiContext& ctx, Conn& conn, const ojson& body);
void handle_responses(ApiContext& ctx, Conn& conn, const ojson& body);

} // namespace trex
