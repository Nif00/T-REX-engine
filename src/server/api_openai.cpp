// /v1/chat/completions and /v1/completions
#include "server/api.hpp"

namespace trex {
namespace {

const char* const ANY_JSON = R"({"anyOf": [{"type": "object"}, {"type": "array"}]})";

std::vector<std::string> read_stops(const ojson& body) {
    std::vector<std::string> out;
    const auto it = body.find("stop");
    if (it == body.end() || it->is_null()) return out;
    if (it->is_string()) out.push_back(it->get<std::string>());
    else if (it->is_array()) {
        for (const ojson& s : *it) {
            if (!s.is_string()) throw chat::RequestError("\"stop\" must be text or a list of texts");
            out.push_back(s.get<std::string>());
        }
    } else {
        throw chat::RequestError("\"stop\" must be text or a list of texts");
    }
    std::erase(out, std::string());
    return out;
}

// response_format -> the schema written into the prompt and enforced on the answer.
ojson read_response_format(const ojson& body) {
    const auto it = body.find("response_format");
    if (it == body.end() || it->is_null()) return nullptr;
    const std::string type = field<std::string>(*it, "type", "text");
    if (type == "text") return nullptr;
    if (type == "json_object") return ojson::parse(ANY_JSON);
    if (type == "json_schema") {
        const auto js = it->find("json_schema");
        if (js != it->end() && js->is_object()) {
            const auto schema = js->find("schema");
            if (schema != js->end() && schema->is_object()) return *schema;
        }
        throw chat::RequestError("\"response_format\" needs \"json_schema\": {\"schema\": ...}");
    }
    throw chat::RequestError("unknown response_format \"" + type + "\"");
}

class Sink : public GenSink {
public:
    Sink(Conn& conn, const ServerConfig& cfg, bool is_chat, bool stream)
        : conn_(conn), cfg_(cfg), is_chat_(is_chat), stream_(stream),
          id_(random_id(is_chat ? "chatcmpl-" : "cmpl-", 24)), created_(unix_time()) {}

    ojson envelope(ojson choices, const char* object) const {
        return ojson{ {"id", id_}, {"object", object}, {"created", created_}, {"model", cfg_.model_id}, {"choices", std::move(choices)} };
    }
    void send(ojson delta, ojson finish) {
        ojson choice = is_chat_
            ? ojson{ {"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)} }
            : ojson{ {"index", 0}, {"text", delta.is_string() ? delta : ojson("")}, {"finish_reason", std::move(finish)} };
        const ojson chunk = envelope(ojson::array({ std::move(choice) }), is_chat_ ? "chat.completion.chunk" : "text_completion");
        if (!conn_.event(nullptr, dump_json(chunk))) conn_.gone = true;
    }

    void begin() override {
        if (!stream_) return;
        conn_.start_events();
        if (is_chat_) send(ojson{ {"role", "assistant"} }, nullptr);
    }
    void reasoning(const std::string& text) override {
        if (stream_) send(ojson{ {"reasoning_content", text} }, nullptr);
        else reasoning_text += text;
    }
    void content(const std::string& text) override {
        if (stream_) send(is_chat_ ? ojson{ {"content", text} } : ojson(text), nullptr);
        else content_text += text;
    }
    void tool_call(int index, const std::string& id, const std::string& name, const std::string& arguments) override {
        ojson call{ {"index", index}, {"id", id}, {"type", "function"},
                    {"function", ojson{ {"name", name}, {"arguments", arguments} }} };
        if (stream_) {
            send(ojson{ {"tool_calls", ojson::array({ call })} }, nullptr);
        } else {
            call.erase("index");
            calls.push_back(std::move(call));
        }
    }
    bool alive() override { return !conn_.gone; }

    std::string content_text, reasoning_text;
    ojson calls = ojson::array();

private:
    Conn& conn_;
    const ServerConfig& cfg_;
    bool is_chat_, stream_;
    std::string id_;
    int64_t created_;
};

} // namespace

void handle_openai(ApiContext& ctx, Conn& conn, const ojson& body, bool is_chat) {
    const TekkenTokenizer& tok = ctx.engine.tokenizer();
    if (field(body, "n", 1) != 1) throw chat::RequestError("only \"n\": 1 is supported");
    const auto logprobs = body.find("logprobs");
    if (logprobs != body.end() && !logprobs->is_null() && *logprobs != false && *logprobs != 0) {
        throw chat::RequestError("\"logprobs\" is not supported");
    }

    GenRequest request;
    request.chat = is_chat;
    request.sampling = read_sampling(body, 0.0f);
    request.stops = read_stops(body);
    request.max_tokens = field(body, "max_completion_tokens", field(body, "max_tokens", 256));
    const bool stream = field(body, "stream", false);

    if (is_chat) {
        const auto it = body.find("messages");
        if (it == body.end()) throw chat::RequestError("\"messages\" must be a non-empty list");
        const std::vector<chat::Message> messages = chat::parse_messages(*it);

        std::string choice;
        const auto tc = body.find("tool_choice");
        if (tc != body.end() && !tc->is_null()) {
            if (tc->is_string()) choice = tc->get<std::string>();
            else if (tc->is_object() && tc->contains("function")) choice = field<std::string>((*tc)["function"], "name", "");
            else throw chat::RequestError("\"tool_choice\" is not understood");
        }

        chat::Options options;
        if (const auto t = body.find("tools"); t != body.end() && choice != "none") options.tools = chat::normalize_tools(*t);
        options.json_schema = read_response_format(body);
        std::string effort = field<std::string>(body, "reasoning_effort", "");
        bool think = field(body, "enable_thinking", true);
        if (const auto k = body.find("chat_template_kwargs"); k != body.end() && k->is_object()) {
            think = field(*k, "enable_thinking", think);
        }
        if (!think) effort = "none";
        chat::apply_effort(effort, options);

        request.tools = options.tools;
        if (!options.json_schema.is_null()) request.answer_schema = chat::Schema::compile(options.json_schema);
        request.prompt = chat::encode_chat(tok, messages, options, ctx.images);
        apply_tool_choice(tok, choice, request);
    } else {
        request.prompt = tok.encode(field<std::string>(body, "prompt", ""), true, false);
        const ojson schema = read_response_format(body);
        if (!schema.is_null()) request.answer_schema = chat::Schema::compile(schema);
    }

    Sink sink(conn, ctx.cfg, is_chat, stream);
    const GenResult result = generate(ctx.scheduler, request, sink);
    const ojson usage{
        {"prompt_tokens", result.prompt_tokens},
        {"completion_tokens", result.completion_tokens},
        {"total_tokens", result.prompt_tokens + result.completion_tokens},
        {"prompt_tokens_details", ojson{ {"cached_tokens", result.reused_tokens} }}
    };

    if (stream) {
        sink.send(is_chat ? ojson::object() : ojson(""), result.finish);
        bool want_usage = false;
        if (const auto so = body.find("stream_options"); so != body.end() && so->is_object()) {
            want_usage = field(*so, "include_usage", false);
        }
        if (want_usage) {
            ojson chunk = sink.envelope(ojson::array(), is_chat ? "chat.completion.chunk" : "text_completion");
            chunk["usage"] = usage;
            conn.event(nullptr, dump_json(chunk));
        }
        conn.event(nullptr, "[DONE]");
        return;
    }

    ojson choice{ {"index", 0}, {"finish_reason", result.finish} };
    if (is_chat) {
        ojson message{ {"role", "assistant"} };
        message["content"] = (sink.content_text.empty() && !sink.calls.empty()) ? ojson(nullptr) : ojson(sink.content_text);
        if (!sink.reasoning_text.empty()) message["reasoning_content"] = sink.reasoning_text;
        if (!sink.calls.empty()) message["tool_calls"] = sink.calls;
        choice["message"] = std::move(message);
    } else {
        choice["text"] = sink.content_text;
    }
    ojson response = sink.envelope(ojson::array({ std::move(choice) }), is_chat ? "chat.completion" : "text_completion");
    response["usage"] = usage;
    conn.reply(200, response);
}

} // namespace trex
