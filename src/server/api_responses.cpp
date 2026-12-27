// /v1/responses (OpenAI Responses API)
#include "server/api.hpp"

#include <deque>
#include <mutex>

namespace trex {
namespace {

// Recent conversations, for "previous_response_id". Kept in memory only.
struct Stored {
    std::string id;
    ojson messages;
};
std::deque<Stored> g_stored;
std::mutex g_stored_lock;
constexpr size_t MAX_STORED = 64;

ojson find_stored(const std::string& id) {
    std::lock_guard<std::mutex> lock(g_stored_lock);
    for (const Stored& s : g_stored) if (s.id == id) return s.messages;
    throw chat::RequestError("previous_response_id \"" + id + "\" is not known (the server keeps the last " +
        std::to_string(MAX_STORED) + " responses until it restarts)");
}

void store(const std::string& id, ojson messages) {
    std::lock_guard<std::mutex> lock(g_stored_lock);
    g_stored.push_back({ id, std::move(messages) });
    while (g_stored.size() > MAX_STORED) g_stored.pop_front();
}

std::string item_text(const ojson& list) {
    std::string out;
    if (list.is_array()) for (const ojson& p : list) out += field<std::string>(p, "text", "");
    return out;
}

// "input" items -> OpenAI chat messages.
void add_input(const ojson& input, ojson& out) {
    if (input.is_string()) {
        out.push_back(ojson{ {"role", "user"}, {"content", input} });
        return;
    }
    if (!input.is_array()) throw chat::RequestError("\"input\" must be a string or a list");
    std::string thinking; // goes with the assistant turn that follows it
    auto assistant = [&]() -> ojson& {
        if (out.empty() || out.back()["role"] != "assistant") out.push_back(ojson{ {"role", "assistant"}, {"content", ""} });
        if (!thinking.empty()) {
            out.back()["reasoning_content"] = thinking;
            thinking.clear();
        }
        return out.back();
    };
    for (const ojson& item : input) {
        const std::string type = field<std::string>(item, "type", "message");
        if (type == "message") {
            const std::string role = field<std::string>(item, "role", "user");
            if (role == "assistant") {
                ojson& turn = assistant();
                const auto c = item.find("content");
                const std::string text = c == item.end() ? "" : c->is_string() ? c->get<std::string>() : item_text(*c);
                turn["content"] = turn["content"].get<std::string>() + text;
            } else {
                out.push_back(item);
            }
        } else if (type == "function_call") {
            ojson& turn = assistant();
            turn["tool_calls"].push_back(ojson{ {"id", field<std::string>(item, "call_id", "")}, {"type", "function"},
                {"function", ojson{ {"name", field<std::string>(item, "name", "")},
                                    {"arguments", field<std::string>(item, "arguments", "{}")} }} });
        } else if (type == "function_call_output") {
            const auto o = item.find("output");
            ojson content = o == item.end() ? ojson("") : *o;
            if (!content.is_string() && !content.is_array()) content = chat::py_dumps(content);
            out.push_back(ojson{ {"role", "tool"}, {"tool_call_id", field<std::string>(item, "call_id", "")}, {"content", content} });
        } else if (type == "reasoning") {
            const auto c = item.find("content");
            if (c != item.end()) thinking += item_text(*c);
        } else {
            throw chat::RequestError("input items of type \"" + type + "\" are not supported");
        }
    }
}

// Builds the output items and streams their events.
class Sink : public GenSink {
public:
    Sink(Conn& conn, ojson response, bool stream) : conn_(conn), response(std::move(response)), stream_(stream) {}

    void event(const std::string& type, ojson data) {
        if (!stream_) return;
        data["type"] = type;
        data["sequence_number"] = sequence_++;
        if (!conn_.event(type.c_str(), dump_json(data))) conn_.gone = true;
    }
    void begin() override {
        if (!stream_) return;
        conn_.start_events();
        event("response.created", ojson{ {"response", response} });
        event("response.in_progress", ojson{ {"response", response} });
    }
    void reasoning(const std::string& text) override { grow(true, text); }
    void content(const std::string& text) override { grow(false, text); }

    void tool_call(int, const std::string& id, const std::string& name, const std::string& arguments) override {
        close();
        ojson item{ {"type", "function_call"}, {"id", "fc_" + id}, {"call_id", "call_" + id}, {"name", name},
                    {"arguments", ""}, {"status", "in_progress"} };
        const size_t index = items.size();
        event("response.output_item.added", ojson{ {"output_index", index}, {"item", item} });
        event("response.function_call_arguments.delta", ojson{ {"item_id", item["id"]}, {"output_index", index}, {"delta", arguments} });
        event("response.function_call_arguments.done", ojson{ {"item_id", item["id"]}, {"output_index", index},
            {"name", name}, {"arguments", arguments} });
        item["arguments"] = arguments;
        item["status"] = "completed";
        event("response.output_item.done", ojson{ {"output_index", index}, {"item", item} });
        items.push_back(std::move(item));
    }
    bool alive() override { return !conn_.gone; }

    void close() {
        if (!open_) return;
        ojson& item = items.back();
        const size_t index = items.size() - 1;
        const ojson part{ {"type", thinking_ ? "reasoning_text" : "output_text"}, {"text", text_}, {"annotations", ojson::array()} };
        const std::string kind = thinking_ ? "response.reasoning_text" : "response.output_text";
        event(kind + ".done", ojson{ {"item_id", item["id"]}, {"output_index", index}, {"content_index", 0}, {"text", text_} });
        event("response.content_part.done", ojson{ {"item_id", item["id"]}, {"output_index", index}, {"content_index", 0}, {"part", part} });
        item["content"] = ojson::array({ part });
        if (!thinking_) item["status"] = "completed";
        event("response.output_item.done", ojson{ {"output_index", index}, {"item", item} });
        open_ = false;
    }

    ojson items = ojson::array();

private:
    void grow(bool thinking, const std::string& text) {
        if (!open_ || thinking_ != thinking) {
            close();
            open_ = true;
            thinking_ = thinking;
            text_.clear();
            ojson item = thinking
                ? ojson{ {"type", "reasoning"}, {"id", random_id("rs_", 24)}, {"summary", ojson::array()}, {"content", ojson::array()} }
                : ojson{ {"type", "message"}, {"id", random_id("msg_", 24)}, {"role", "assistant"}, {"status", "in_progress"}, {"content", ojson::array()} };
            const size_t index = items.size();
            event("response.output_item.added", ojson{ {"output_index", index}, {"item", item} });
            event("response.content_part.added", ojson{ {"item_id", item["id"]}, {"output_index", index}, {"content_index", 0},
                {"part", ojson{ {"type", thinking ? "reasoning_text" : "output_text"}, {"text", ""}, {"annotations", ojson::array()} }} });
            items.push_back(std::move(item));
        }
        text_ += text;
        event(thinking ? "response.reasoning_text.delta" : "response.output_text.delta",
            ojson{ {"item_id", items.back()["id"]}, {"output_index", items.size() - 1}, {"content_index", 0}, {"delta", text} });
    }

    Conn& conn_;

public:
    ojson response;

private:
    bool stream_;
    bool open_ = false, thinking_ = false;
    std::string text_;
    int sequence_ = 0;
};

} // namespace

void handle_responses(ApiContext& ctx, Conn& conn, const ojson& body) {
    const TekkenTokenizer& tok = ctx.engine.tokenizer();
    GenRequest request;
    request.sampling = read_sampling(body, 1.0f);
    request.max_tokens = field(body, "max_output_tokens", 1024);
    const bool stream = field(body, "stream", false);

    // Earlier turns, then this request's input. "instructions" are not carried over.
    ojson history = ojson::array();
    const std::string previous = field<std::string>(body, "previous_response_id", "");
    if (!previous.empty()) history = find_stored(previous);
    const auto input = body.find("input");
    if (input == body.end()) throw chat::RequestError("\"input\" is required");
    add_input(*input, history);

    ojson messages = ojson::array();
    const std::string instructions = field<std::string>(body, "instructions", "");
    if (!instructions.empty()) messages.push_back(ojson{ {"role", "system"}, {"content", instructions} });
    for (const ojson& m : history) messages.push_back(m);

    std::string choice;
    if (const auto tc = body.find("tool_choice"); tc != body.end() && !tc->is_null()) {
        choice = tc->is_string() ? tc->get<std::string>() : field<std::string>(*tc, "name", "");
    }
    chat::Options options;
    if (const auto t = body.find("tools"); t != body.end() && choice != "none") options.tools = chat::normalize_tools(*t);
    if (const auto r = body.find("reasoning"); r != body.end() && r->is_object()) {
        chat::apply_effort(field<std::string>(*r, "effort", ""), options);
    }
    if (const auto t = body.find("text"); t != body.end() && t->is_object()) {
        if (const auto f = t->find("format"); f != t->end() && f->is_object()) {
            const std::string type = field<std::string>(*f, "type", "text");
            if (type == "json_object") options.json_schema = ojson::parse(R"({"anyOf": [{"type": "object"}, {"type": "array"}]})");
            else if (type == "json_schema" && f->contains("schema")) options.json_schema = (*f)["schema"];
            else if (type != "text") throw chat::RequestError("unknown text.format \"" + type + "\"");
        }
    }
    request.tools = options.tools;
    if (!options.json_schema.is_null()) request.answer_schema = chat::Schema::compile(options.json_schema);
    request.prompt = chat::encode_chat(tok, chat::parse_messages(messages), options, ctx.images);
    apply_tool_choice(tok, choice, request);

    const std::string id = random_id("resp_", 24);
    Sink sink(conn, ojson{ {"id", id}, {"object", "response"}, {"created_at", unix_time()}, {"status", "in_progress"},
                           {"model", ctx.cfg.model_id}, {"output", ojson::array()}, {"error", nullptr},
                           {"incomplete_details", nullptr} }, stream);
    const GenResult result = generate(ctx.scheduler, request, sink);
    sink.close();

    ojson& response = sink.response;
    const bool cut = result.finish == "length";
    response["status"] = cut ? "incomplete" : "completed";
    if (cut) response["incomplete_details"] = ojson{ {"reason", "max_output_tokens"} };
    response["output"] = sink.items;
    response["usage"] = ojson{
        {"input_tokens", result.prompt_tokens},
        {"input_tokens_details", ojson{ {"cached_tokens", result.reused_tokens} }},
        {"output_tokens", result.completion_tokens},
        {"total_tokens", result.prompt_tokens + result.completion_tokens}
    };

    if (field(body, "store", true)) {
        add_input(sink.items.empty() ? ojson::array() : sink.items, history);
        store(id, std::move(history));
    }

    if (stream) sink.event(cut ? "response.incomplete" : "response.completed", ojson{ {"response", response} });
    else conn.reply(200, response);
}

} // namespace trex
