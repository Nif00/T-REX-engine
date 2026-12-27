#pragma once
// Builds the model's prompt (Mistral v15) from chat messages, token for token like
// mistral_common, which tools/template_parity.py checks.
#include "core/tekken.hpp"
#include "third_party/json.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace trex::chat {

using ojson = nlohmann::ordered_json; // key order is part of the prompt

// A mistake in the request, reported to the client as HTTP 400.
struct RequestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Part {
    bool        image = false;
    std::string text;           // text part
    std::string image_data;     // image part: the file's bytes (PNG, JPEG, ...)
};

struct ToolCall {
    std::string id, name, arguments;
};

struct Message {
    std::string           role;      // system, user, assistant, tool
    std::vector<Part>     parts;
    std::string           reasoning; // an earlier reply's thinking
    std::vector<ToolCall> tool_calls;
    std::string           tool_call_id;
};

struct Options {
    ojson       tools = ojson::array();   // normalized by normalize_tools()
    std::string effort = "high";          // low, high, max
    ojson       json_schema;              // null = free text
    bool        empty_think = false;      // open the reply with [THINK][/THINK]
};

// What an image turns into: its placeholder tokens (and, for the engine, its features).
struct ImageHandler {
    virtual ~ImageHandler() = default;
    virtual void append(const std::string& image_data, std::vector<int32_t>& ids) = 0;
    virtual void trim() {} // drop old images; only safe while no prompt is being served
};

// Python's json.dumps(value, ensure_ascii=False).
std::string py_dumps(const ojson& value);

// OpenAI "messages" -> messages. Throws RequestError.
std::vector<Message> parse_messages(const ojson& messages);

// OpenAI "tools" -> the form the prompt uses. Throws RequestError.
ojson normalize_tools(const ojson& tools);

// Any OpenAI / Anthropic effort name -> low, high or max; "none" keeps "low" and sets empty_think.
void apply_effort(const std::string& name, Options& opts);

std::vector<int32_t> encode_chat(const TekkenTokenizer& tok, const std::vector<Message>& messages,
                                 const Options& opts, ImageHandler* images = nullptr);

} // namespace trex::chat
