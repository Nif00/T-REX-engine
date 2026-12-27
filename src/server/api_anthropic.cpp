// /v1/messages (Anthropic Messages API) and /v1/messages/count_tokens
#include "server/api.hpp"

namespace trex {
namespace {

struct Parsed {
    GenRequest request;
    bool stream = false;
};

std::string block_text(const ojson& content) {
    if (content.is_string()) return content.get<std::string>();
    std::string out;
    if (content.is_array()) {
        for (const ojson& b : content) {
            if (field<std::string>(b, "type", "text") == "text") out += field<std::string>(b, "text", "");
        }
    }
    return out;
}

// Anthropic blocks -> the OpenAI-shaped messages the prompt builder reads. Tool results,
// which Anthropic puts inside a user turn, become messages of their own.
ojson to_openai_messages(const ojson& body) {
    ojson out = ojson::array();
    if (const auto sys = body.find("system"); sys != body.end() && !sys->is_null()) {
        out.push_back(ojson{ {"role", "system"}, {"content", block_text(*sys)} });
    }
    const auto messages = body.find("messages");
    if (messages == body.end() || !messages->is_array() || messages->empty()) {
        throw chat::RequestError("\"messages\" must be a non-empty list");
    }
    for (const ojson& m : *messages) {
        const std::string role = field<std::string>(m, "role", "user");
        const auto content = m.find("content");
        if (content == m.end() || !content->is_array()) {
            out.push_back(m);
            continue;
        }
        ojson rest = ojson::array();
        ojson calls = ojson::array();
        std::string thinking;
        for (const ojson& b : *content) {
            const std::string type = field<std::string>(b, "type", "text");
            if (type == "tool_result") {
                ojson result = ojson::array();
                const auto c = b.find("content");
                if (c != b.end() && c->is_array()) result = *c;
                else result.push_back(ojson{ {"type", "text"}, {"text", c != b.end() && c->is_string() ? c->get<std::string>() : ""} });
                out.push_back(ojson{ {"role", "tool"}, {"tool_call_id", field<std::string>(b, "tool_use_id", "")}, {"content", result} });
            } else if (type == "tool_use") {
                const auto input = b.find("input");
                calls.push_back(ojson{ {"id", field<std::string>(b, "id", "")}, {"type", "function"},
                    {"function", ojson{ {"name", field<std::string>(b, "name", "")},
                                        {"arguments", chat::py_dumps(input != b.end() ? *input : ojson::object())} }} });
            } else if (type == "thinking") {
                thinking += field<std::string>(b, "thinking", "");
            } else if (type != "redacted_thinking") {
                rest.push_back(b);
            }
        }
        if (rest.empty() && calls.empty() && thinking.empty()) continue;
        ojson turn{ {"role", role}, {"content", rest} };
        if (!thinking.empty()) turn["reasoning_content"] = thinking;
        if (!calls.empty()) turn["tool_calls"] = calls;
        out.push_back(std::move(turn));
    }
    return out;
}

Parsed parse(ApiContext& ctx, const ojson& body) {
    const TekkenTokenizer& tok = ctx.engine.tokenizer();
    Parsed p;
    p.stream = field(body, "stream", false);
    p.request.sampling = read_sampling(body, 1.0f);
    p.request.max_tokens = field(body, "max_tokens", 1024);
    if (const auto s = body.find("stop_sequences"); s != body.end() && s->is_array()) {
        for (const ojson& v : *s) {
            if (v.is_string() && !v.get<std::string>().empty()) p.request.stops.push_back(v.get<std::string>());
        }
    }

    std::string choice;
    if (const auto tc = body.find("tool_choice"); tc != body.end() && tc->is_object()) {
        choice = field<std::string>(*tc, "type", "auto");
        if (choice == "tool") choice = field<std::string>(*tc, "name", "");
    }

    chat::Options options;
    if (const auto t = body.find("tools"); t != body.end() && choice != "none") options.tools = chat::normalize_tools(*t);
    if (const auto o = body.find("output_config"); o != body.end() && o->is_object()) {
        chat::apply_effort(field<std::string>(*o, "effort", ""), options);
        if (const auto f = o->find("format"); f != o->end() && f->is_object() && f->contains("schema")) {
            options.json_schema = (*f)["schema"];
        }
    }
    if (const auto th = body.find("thinking"); th != body.end() && th->is_object()) {
        if (field<std::string>(*th, "type", "enabled") == "disabled") chat::apply_effort("none", options);
    }

    p.request.tools = options.tools;
    if (!options.json_schema.is_null()) p.request.answer_schema = chat::Schema::compile(options.json_schema);
    p.request.prompt = chat::encode_chat(tok, chat::parse_messages(to_openai_messages(body)), options, ctx.images);
    apply_tool_choice(tok, choice, p.request);
    return p;
}

// Collects content blocks, and streams them as they grow.
class Sink : public GenSink {
public:
    Sink(Conn& conn, const std::string& model, bool stream, int input_tokens)
        : conn_(conn), model_(model), stream_(stream), input_tokens_(input_tokens), id_(random_id("msg_", 24)) {}

    ojson message(const ojson& content, const ojson& stop_reason, const ojson& stop_sequence, int output_tokens) const {
        return ojson{ {"id", id_}, {"type", "message"}, {"role", "assistant"}, {"model", model_}, {"content", content},
                      {"stop_reason", stop_reason}, {"stop_sequence", stop_sequence},
                      {"usage", ojson{ {"input_tokens", input_tokens_}, {"output_tokens", output_tokens} }} };
    }
    void event(const char* type, ojson data) {
        data["type"] = type;
        if (!conn_.event(type, dump_json(data))) conn_.gone = true;
    }

    void begin() override {
        if (!stream_) return;
        conn_.start_events();
        event("message_start", ojson{ {"message", message(ojson::array(), nullptr, nullptr, 0)} });
    }
    void reasoning(const std::string& text) override { grow("thinking", text); }
    void content(const std::string& text) override { grow("text", text); }
    void tool_call(int, const std::string& id, const std::string& name, const std::string& arguments) override {
        close();
        const ojson input = ojson::parse(arguments, nullptr, false);
        ojson block{ {"type", "tool_use"}, {"id", "toolu_" + id}, {"name", name}, {"input", ojson::object()} };
        if (stream_) {
            const int index = static_cast<int>(blocks.size());
            event("content_block_start", ojson{ {"index", index}, {"content_block", block} });
            event("content_block_delta", ojson{ {"index", index},
                {"delta", ojson{ {"type", "input_json_delta"}, {"partial_json", arguments} }} });
            event("content_block_stop", ojson{ {"index", index} });
        }
        block["input"] = input;
        blocks.push_back(std::move(block));
    }
    bool alive() override { return !conn_.gone; }

    void close() {
        if (open_.empty()) return;
        if (stream_) {
            const int index = static_cast<int>(blocks.size()) - 1;
            if (open_ == "thinking") {
                event("content_block_delta", ojson{ {"index", index},
                    {"delta", ojson{ {"type", "signature_delta"}, {"signature", ""} }} });
            }
            event("content_block_stop", ojson{ {"index", index} });
        }
        open_.clear();
    }

    ojson blocks = ojson::array();

private:
    void grow(const std::string& type, const std::string& text) {
        const char* key = type == "text" ? "text" : "thinking";
        if (open_ != type) {
            close();
            ojson block{ {"type", type}, {key, ""} };
            if (type == "thinking") block["signature"] = "";
            if (stream_) event("content_block_start", ojson{ {"index", blocks.size()}, {"content_block", block} });
            blocks.push_back(std::move(block));
            open_ = type;
        }
        ojson& block = blocks.back();
        block[key] = block[key].get<std::string>() + text;
        if (stream_) {
            event("content_block_delta", ojson{ {"index", blocks.size() - 1},
                {"delta", ojson{ {"type", type + "_delta"}, {key, text} }} });
        }
    }

    Conn& conn_;
    std::string model_;
    bool stream_;
    int input_tokens_;
    std::string id_, open_;
};

} // namespace

void handle_anthropic(ApiContext& ctx, Conn& conn, const ojson& body) {
    const Parsed p = parse(ctx, body);
    Sink sink(conn, ctx.cfg.model_id, p.stream, static_cast<int>(p.request.prompt.size()));
    const GenResult result = generate(ctx.scheduler, p.request, sink);
    sink.close();

    ojson reason = "end_turn", sequence = nullptr;
    if (result.finish == "length") reason = "max_tokens";
    else if (result.finish == "tool_calls") reason = "tool_use";
    else if (!result.stop_sequence.empty()) { reason = "stop_sequence"; sequence = result.stop_sequence; }

    if (p.stream) {
        sink.event("message_delta", ojson{
            {"delta", ojson{ {"stop_reason", reason}, {"stop_sequence", sequence} }},
            {"usage", ojson{ {"output_tokens", result.completion_tokens} }} });
        sink.event("message_stop", ojson::object());
        return;
    }
    conn.reply(200, sink.message(sink.blocks, reason, sequence, result.completion_tokens));
}

void handle_anthropic_count(ApiContext& ctx, Conn& conn, const ojson& body) {
    conn.reply(200, ojson{ {"input_tokens", parse(ctx, body).request.prompt.size()} });
}

} // namespace trex
