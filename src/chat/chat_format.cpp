#include "chat/chat_format.hpp"

#include <algorithm>
#include <cstring>

namespace trex::chat {
namespace {

std::string quoted(const std::string& s) {
    return ojson(s).dump(-1, ' ', false, ojson::error_handler_t::replace);
}

void dump_to(const ojson& v, std::string& out) {
    if (v.is_object()) {
        out += '{';
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += quoted(it.key());
            out += ": ";
            dump_to(it.value(), out);
        }
        out += '}';
    } else if (v.is_array()) {
        out += '[';
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) out += ", ";
            dump_to(v[i], out);
        }
        out += ']';
    } else {
        out += v.dump(-1, ' ', false, ojson::error_handler_t::replace);
    }
}

std::string string_field(const ojson& obj, const char* key) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return {};
    if (!it->is_string()) throw RequestError(std::string("\"") + key + "\" must be a string");
    return it->get<std::string>();
}

std::string base64_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (const char c : in) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break;
        else if (c == '\r' || c == '\n' || c == ' ') continue;
        else throw RequestError("the image is not valid base64");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>((acc >> bits) & 0xFF);
        }
    }
    return out;
}

// Only data: URLs: the engine does not fetch addresses a request names.
std::string image_from_url(const std::string& url) {
    const size_t comma = url.find(',');
    if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.find(";base64") > comma) {
        throw RequestError("images must be sent as base64 data: URLs");
    }
    return base64_decode(url.substr(comma + 1));
}

Part parse_part(const ojson& p) {
    if (!p.is_object()) throw RequestError("each content part must be an object");
    std::string type = string_field(p, "type");
    if (type.empty()) type = "text";
    Part part;
    if (type == "text" || type == "input_text" || type == "output_text") {
        part.text = string_field(p, "text");
    } else if (type == "image_url" || type == "input_image") {
        const auto it = p.find("image_url");
        if (it == p.end()) throw RequestError("an image part needs \"image_url\"");
        part.image = true;
        part.image_data = image_from_url(it->is_object() ? string_field(*it, "url") : it->get<std::string>());
    } else if (type == "image") { // Anthropic
        const auto it = p.find("source");
        if (it == p.end() || string_field(*it, "type") != "base64") {
            throw RequestError("images must be sent as base64 data");
        }
        part.image = true;
        part.image_data = base64_decode(string_field(*it, "data"));
    } else {
        throw RequestError("content parts of type \"" + type + "\" are not supported");
    }
    return part;
}

// Text of consecutive messages is joined with "\n\n", parts of one message with nothing.
void append_parts(std::vector<Part>& into, const std::vector<Part>& from) {
    bool separate = !into.empty() && !into.back().image;
    for (const Part& p : from) {
        if (p.image) {
            into.push_back(p);
            separate = false;
            continue;
        }
        if (p.text.empty()) continue;
        if (!into.empty() && !into.back().image) {
            if (separate) into.back().text += "\n\n";
            into.back().text += p.text;
        } else {
            into.push_back(p);
        }
        separate = false;
    }
}

std::string text_of(const std::vector<Part>& parts) {
    std::string s;
    for (const Part& p : parts) {
        if (!p.image) s += p.text;
    }
    return s;
}

// Consecutive user messages make one turn, consecutive assistant messages one reply.
std::vector<Message> merge_turns(const std::vector<Message>& in) {
    std::vector<Message> out;
    for (const Message& m : in) {
        const bool same = !out.empty() && out.back().role == m.role && (m.role == "user" || m.role == "assistant");
        if (!same) {
            out.push_back(m);
            if (m.role == "user" || m.role == "assistant") {
                out.back().parts.clear();
                append_parts(out.back().parts, m.parts);
            }
            continue;
        }
        Message& last = out.back();
        append_parts(last.parts, m.parts);
        if (!m.reasoning.empty()) {
            if (!last.reasoning.empty()) last.reasoning += "\n\n";
            last.reasoning += m.reasoning;
        }
        last.tool_calls.insert(last.tool_calls.end(), m.tool_calls.begin(), m.tool_calls.end());
    }

    // Results go back in the order of the calls they answer.
    std::vector<std::string> ids;
    for (size_t i = 0; i < out.size();) {
        if (out[i].role == "assistant") {
            for (const ToolCall& c : out[i].tool_calls) ids.push_back(c.id);
            ++i;
        } else if (out[i].role == "tool") {
            size_t j = i;
            while (j < out.size() && out[j].role == "tool") ++j;
            auto rank = [&](const Message& m) {
                return std::find(ids.begin(), ids.end(), m.tool_call_id) - ids.begin();
            };
            std::stable_sort(out.begin() + i, out.begin() + j,
                [&](const Message& a, const Message& b) { return rank(a) < rank(b); });
            ids.clear();
            i = j;
        } else {
            ++i;
        }
    }
    return out;
}

struct Writer {
    const TekkenTokenizer& tok;
    ImageHandler* images;
    std::vector<int32_t> out;

    void special(const char* name) {
        const int32_t id = tok.special_id(name);
        if (id < 0) throw std::runtime_error(std::string("the tokenizer has no ") + name + " token");
        out.push_back(id);
    }
    void text(const std::string& s) { tok.encode_text(s, out); }
    void block(const char* open, const std::string& body, const char* close) {
        special(open);
        text(body);
        special(close);
    }
    void parts(const std::vector<Part>& list) {
        // As in the reference tokenizer: a single image that follows only text goes first.
        if (list.size() >= 2 && list.back().image &&
            std::none_of(list.begin(), list.end() - 1, [](const Part& p) { return p.image; })) {
            std::vector<Part> moved = { list.back() };
            moved.insert(moved.end(), list.begin(), list.end() - 1);
            for (const Part& p : moved) one(p);
            return;
        }
        for (const Part& p : list) one(p);
    }
    void one(const Part& p) {
        if (!p.image) {
            text(p.text);
        } else {
            if (!images) throw RequestError("this model was loaded without image support");
            images->append(p.image_data, out);
        }
    }
};

} // namespace

std::string py_dumps(const ojson& value) {
    std::string out;
    dump_to(value, out);
    return out;
}

std::vector<Message> parse_messages(const ojson& messages) {
    if (!messages.is_array() || messages.empty()) throw RequestError("\"messages\" must be a non-empty list");
    std::vector<Message> out;
    for (const ojson& j : messages) {
        if (!j.is_object()) throw RequestError("each message must be an object");
        Message m;
        m.role = string_field(j, "role");
        if (m.role.empty()) m.role = "user";
        if (m.role == "developer") m.role = "system";
        if (m.role == "function") m.role = "tool";
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool") {
            throw RequestError("unknown message role \"" + m.role + "\"");
        }

        const auto content = j.find("content");
        if (content != j.end() && !content->is_null()) {
            if (content->is_string()) {
                m.parts.push_back(Part{ false, content->get<std::string>(), {} });
            } else if (content->is_array()) {
                for (const ojson& p : *content) {
                    if (p.is_object() && p.value("type", "") == std::string("thinking")) {
                        const auto th = p.find("thinking");
                        if (th != p.end() && th->is_string()) m.reasoning += th->get<std::string>();
                        continue;
                    }
                    m.parts.push_back(parse_part(p));
                }
            } else {
                throw RequestError("\"content\" must be a string or a list");
            }
        }
        if (m.role != "user") {
            for (const Part& p : m.parts) {
                if (p.image && m.role != "tool") throw RequestError("only user and tool messages can hold images");
            }
        }
        m.reasoning += string_field(j, "reasoning_content");
        m.tool_call_id = string_field(j, "tool_call_id");

        const auto calls = j.find("tool_calls");
        if (calls != j.end() && !calls->is_null()) {
            if (!calls->is_array()) throw RequestError("\"tool_calls\" must be a list");
            for (const ojson& c : *calls) {
                const auto fn = c.find("function");
                if (fn == c.end() || !fn->is_object()) throw RequestError("each tool call needs \"function\"");
                ToolCall call;
                call.id = string_field(c, "id");
                call.name = string_field(*fn, "name");
                const auto args = fn->find("arguments");
                if (args != fn->end()) call.arguments = args->is_string() ? args->get<std::string>() : py_dumps(*args);
                if (call.name.empty()) throw RequestError("a tool call has no function name");
                m.tool_calls.push_back(std::move(call));
            }
        }
        out.push_back(std::move(m));
    }
    return out;
}

ojson normalize_tools(const ojson& tools) {
    ojson out = ojson::array();
    if (tools.is_null()) return out;
    if (!tools.is_array()) throw RequestError("\"tools\" must be a list");
    for (const ojson& t : tools) {
        if (!t.is_object()) throw RequestError("each tool must be an object");
        const std::string type = string_field(t, "type");
        const auto fn = t.find("function");
        // Chat Completions nests the function; Responses and Anthropic do not.
        const ojson& f = (fn != t.end() && fn->is_object()) ? *fn : t;
        if (!type.empty() && type != "function" && type != "custom") {
            throw RequestError("only function tools are supported, not \"" + type + "\"");
        }
        const std::string name = string_field(f, "name");
        if (name.empty()) throw RequestError("a tool has no name");
        ojson params = ojson::object();
        const auto p = f.find("parameters");
        const auto s = f.find("input_schema");
        if (p != f.end() && p->is_object()) params = *p;
        else if (s != f.end() && s->is_object()) params = *s;
        ojson function = ojson::object();
        function["name"] = name;
        function["description"] = string_field(f, "description");
        function["parameters"] = params;
        ojson tool = ojson::object();
        tool["type"] = "function";
        tool["function"] = function;
        out.push_back(std::move(tool));
    }
    return out;
}

void apply_effort(const std::string& name, Options& opts) {
    if (name.empty()) return;
    if (name == "none") { opts.effort = "low"; opts.empty_think = true; }
    else if (name == "minimal" || name == "low") opts.effort = "low";
    else if (name == "medium" || name == "high") opts.effort = "high";
    else if (name == "xhigh" || name == "max") opts.effort = "max";
    else throw RequestError("unknown reasoning effort \"" + name + "\" (use none, low, high or max)");
}

std::vector<int32_t> encode_chat(const TekkenTokenizer& tok, const std::vector<Message>& messages,
                                 const Options& opts, ImageHandler* images) {
    const std::vector<Message> turns = merge_turns(messages);
    if (std::none_of(turns.begin(), turns.end(), [](const Message& m) { return m.role == "user"; })) {
        throw RequestError("the conversation needs a user message");
    }

    ojson settings = ojson::object();
    if (!opts.json_schema.is_null()) settings["json_schema"] = opts.json_schema;
    settings["reasoning_effort"] = opts.effort;

    Writer w{ tok, images, {} };
    w.out.push_back(tok.bos_id());
    bool first_user = true;
    for (const Message& m : turns) {
        if (m.role == "system") {
            w.special("[SYSTEM_PROMPT]");
            w.parts(m.parts);
            w.special("[/SYSTEM_PROMPT]");
        } else if (m.role == "user") {
            if (first_user) {
                if (!opts.tools.empty()) w.block("[AVAILABLE_TOOLS]", py_dumps(opts.tools), "[/AVAILABLE_TOOLS]");
                w.block("[MODEL_SETTINGS]", py_dumps(settings), "[/MODEL_SETTINGS]");
                first_user = false;
            }
            w.special("[INST]");
            w.parts(m.parts);
            w.special("[/INST]");
        } else if (m.role == "tool") {
            w.special("[TOOL_RESULTS]");
            w.parts(m.parts);
            w.special("[/TOOL_RESULTS]");
        } else {
            if (!m.reasoning.empty()) w.block("[THINK]", m.reasoning, "[/THINK]");
            std::string body = text_of(m.parts);
            while (!body.empty() && body.back() == ' ') body.pop_back();
            w.text(body);
            for (const ToolCall& c : m.tool_calls) {
                // Arguments are re-spaced the way Python prints them; anything that is not JSON
                // goes in as a JSON string, as mistral_common does.
                ojson args = ojson::parse(c.arguments.empty() ? std::string("{}") : c.arguments, nullptr, false);
                if (args.is_discarded()) args = c.arguments;
                w.special("[TOOL_CALLS]");
                w.text(c.name);
                w.special("[ARGS]");
                w.text(py_dumps(args));
            }
            w.out.push_back(tok.eos_id());
        }
    }
    if (opts.empty_think) {
        w.special("[THINK]");
        w.special("[/THINK]");
    }
    return std::move(w.out);
}

} // namespace trex::chat
