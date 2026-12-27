#pragma once
// One reply: read the prompt, produce tokens, and sort them into thinking, answer text
// and tool calls. Every API of the server is a thin layer over this.
#include "chat/chat_format.hpp"
#include "chat/json_grammar.hpp"
#include "runtime/sampler.hpp"
#include "runtime/trex_engine.hpp"
#include "server/scheduler.hpp"

#include <memory>
#include <string>
#include <vector>

namespace trex {

struct GenRequest {
    std::vector<int32_t> prompt;
    SampleParams sampling;
    int  max_tokens = 256;
    std::vector<std::string> stops;
    bool chat = true;                  // split thinking and tool calls out of the text
    chat::ojson tools = chat::ojson::array(); // tools the model may call
    std::string forced_call;           // name the prompt already opened a call to
    bool forced_any_call = false;      // the prompt ends with [TOOL_CALLS]
    std::shared_ptr<const chat::Schema> answer_schema; // constrains the answer text
    std::shared_ptr<const chat::Schema> call_schema;   // constrains a forced call's arguments
};

struct GenResult {
    std::string finish = "length";     // stop, length, tool_calls
    std::string stop_sequence;         // the stop string that ended it
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int completion_tokens = 0;
};

struct GenSink {
    virtual ~GenSink() = default;
    virtual void begin() {}            // the prompt has been read
    virtual void reasoning(const std::string& text) = 0;
    virtual void content(const std::string& text) = 0;
    virtual void tool_call(int index, const std::string& id, const std::string& name, const std::string& arguments) = 0;
    virtual bool alive() = 0;          // false once the client has gone
};

// Throws chat::RequestError for requests that cannot run.
GenResult generate(Scheduler& scheduler, const GenRequest& request, GenSink& sink);

std::string random_id(const char* prefix, int length);

} // namespace trex
