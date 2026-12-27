#include "chat/json_grammar.hpp"

#include <algorithm>
#include <map>

namespace trex::chat {

enum : unsigned { T_OBJECT = 1, T_ARRAY = 2, T_STRING = 4, T_NUMBER = 8, T_INTEGER = 16, T_BOOL = 32, T_NULL = 64, T_ANY = 127 };

struct SchemaNode {
    unsigned types = T_ANY;
    std::vector<std::pair<std::string, const SchemaNode*>> properties; // name as it appears inside quotes
    std::vector<std::string> required;
    const SchemaNode* additional = nullptr; // nullptr = no other keys
    const SchemaNode* items = nullptr;
    int min_items = 0;
    int max_items = -1;
    std::vector<std::string> literals;      // enum / const, as JSON text
    std::vector<const SchemaNode*> choices; // anyOf / oneOf / $ref
};

namespace {

constexpr int MAX_DEPTH = 64;
constexpr int MAX_SPACES = 24;   // in one gap, so a model cannot pad forever
constexpr size_t MAX_STATES = 64;

enum : uint8_t { K_VALUE, K_OBJECT, K_ARRAY, K_STRING, K_NUMBER, K_LITERAL, K_KEY };

// Object phases
enum : uint8_t { O_FIRST, O_NEXT_KEY, O_COLON, O_AFTER_VALUE };
// Array phases
enum : uint8_t { A_FIRST, A_NEXT, A_AFTER_VALUE };
// Number phases
enum : uint8_t { N_SIGN, N_ZERO, N_INT, N_DOT, N_FRAC, N_EXP, N_EXP_SIGN, N_EXP_DIGIT };

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

bool number_complete(const JsonMatcher::Frame& f) {
    return f.phase == N_ZERO || f.phase == N_INT || f.phase == N_FRAC || f.phase == N_EXP_DIGIT;
}

// String phases: 0 = plain, 1 = after a backslash, 2..5 = inside \uXXXX.
bool step_string_char(uint8_t& phase, unsigned char c, bool& closed) {
    closed = false;
    if (phase == 0) {
        if (c == '"') closed = true;
        else if (c == '\\') phase = 1;
        else if (c < 0x20) return false;
        return true;
    }
    if (phase == 1) {
        if (c == 'u') phase = 2;
        else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') phase = 0;
        else return false;
        return true;
    }
    if (!(is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    phase = phase == 5 ? 0 : phase + 1;
    return true;
}

void value_done(JsonMatcher::Stack& s) {
    if (s.empty()) return;
    JsonMatcher::Frame& top = s.back();
    if (top.kind == K_OBJECT) top.phase = O_AFTER_VALUE;
    else if (top.kind == K_ARRAY) { top.phase = A_AFTER_VALUE; top.count++; }
}

JsonMatcher::Frame frame(uint8_t kind, const SchemaNode* node) {
    JsonMatcher::Frame f;
    f.kind = kind;
    f.node = node;
    return f;
}

// Starts a value of `node` with character `c`, adding every possible reading to `out`.
void start_value(JsonMatcher::Stack s, const SchemaNode* node, char c, int depth, std::vector<JsonMatcher::Stack>& out) {
    if (depth > 8 || out.size() >= MAX_STATES || s.size() >= MAX_DEPTH) return;
    if (!node->choices.empty()) {
        for (const SchemaNode* choice : node->choices) start_value(s, choice, c, depth + 1, out);
        return;
    }
    if (!node->literals.empty()) {
        for (const std::string& lit : node->literals) {
            if (lit.empty() || lit[0] != c) continue;
            JsonMatcher::Stack t = s;
            if (lit.size() == 1) {
                value_done(t);
            } else {
                JsonMatcher::Frame f = frame(K_LITERAL, node);
                f.text = lit;
                f.count = 1;
                t.push_back(std::move(f));
            }
            out.push_back(std::move(t));
        }
        return;
    }
    const unsigned types = node->types;
    if (c == '{' && (types & T_OBJECT)) {
        s.push_back(frame(K_OBJECT, node));
    } else if (c == '[' && (types & T_ARRAY)) {
        s.push_back(frame(K_ARRAY, node));
    } else if (c == '"' && (types & T_STRING)) {
        s.push_back(frame(K_STRING, node));
    } else if ((c == '-' || is_digit(c)) && (types & (T_NUMBER | T_INTEGER))) {
        JsonMatcher::Frame f = frame(K_NUMBER, node);
        f.phase = c == '-' ? N_SIGN : c == '0' ? N_ZERO : N_INT;
        s.push_back(std::move(f));
    } else {
        const char* word = (c == 't' && (types & T_BOOL)) ? "true"
                         : (c == 'f' && (types & T_BOOL)) ? "false"
                         : (c == 'n' && (types & T_NULL)) ? "null" : nullptr;
        if (!word) return;
        JsonMatcher::Frame f = frame(K_LITERAL, node);
        f.text = word;
        f.count = 1;
        s.push_back(std::move(f));
    }
    out.push_back(std::move(s));
}

bool key_allowed_prefix(const JsonMatcher::Frame& object, const std::string& key) {
    const SchemaNode* n = object.node;
    if (n->additional) return true;
    for (const auto& p : n->properties) {
        if (p.first.compare(0, key.size(), key) != 0) continue;
        if (std::find(object.seen.begin(), object.seen.end(), p.first) == object.seen.end()) return true;
    }
    return false;
}

bool has_all_required(const JsonMatcher::Frame& object) {
    for (const std::string& r : object.node->required) {
        if (std::find(object.seen.begin(), object.seen.end(), r) == object.seen.end()) return false;
    }
    return true;
}

bool may_add_key(const JsonMatcher::Frame& object) {
    const SchemaNode* n = object.node;
    if (n->additional) return true;
    for (const auto& p : n->properties) {
        if (std::find(object.seen.begin(), object.seen.end(), p.first) == object.seen.end()) return true;
    }
    return false;
}

bool space(JsonMatcher::Frame& f) {
    return ++f.spaces <= MAX_SPACES;
}

// Feeds one character to one reading; the readings that survive go to `out`.
void step_one(const JsonMatcher::Stack& in, char c, std::vector<JsonMatcher::Stack>& out) {
    if (in.empty()) { // the value is complete
        if (is_space(c)) out.push_back(in);
        return;
    }
    JsonMatcher::Stack s = in;
    JsonMatcher::Frame& f = s.back();
    const unsigned char u = static_cast<unsigned char>(c);
    switch (f.kind) {
    case K_VALUE: {
        if (is_space(c)) { if (space(f)) out.push_back(std::move(s)); return; }
        const SchemaNode* node = f.node;
        s.pop_back();
        start_value(std::move(s), node, c, 0, out);
        return;
    }
    case K_STRING: {
        bool closed = false;
        if (!step_string_char(f.phase, u, closed)) return;
        if (closed) { s.pop_back(); value_done(s); }
        break;
    }
    case K_KEY: {
        bool closed = false;
        if (!step_string_char(f.phase, u, closed)) return;
        JsonMatcher::Frame& object = s[s.size() - 2];
        if (!closed) {
            f.text += c;
            if (!key_allowed_prefix(object, f.text)) return;
            break;
        }
        const std::string key = f.text;
        if (std::find(object.seen.begin(), object.seen.end(), key) != object.seen.end()) return;
        const SchemaNode* child = object.node->additional;
        for (const auto& p : object.node->properties) {
            if (p.first == key) child = p.second;
        }
        if (!child) return;
        s.pop_back();
        s.back().seen.push_back(key);
        s.back().child = child;
        s.back().phase = O_COLON;
        s.back().spaces = 0;
        break;
    }
    case K_OBJECT: {
        if (is_space(c)) { if (space(f)) out.push_back(std::move(s)); return; }
        f.spaces = 0;
        if (f.phase == O_FIRST || f.phase == O_NEXT_KEY) {
            if (c == '"' && may_add_key(f)) s.push_back(frame(K_KEY, f.node));
            else if (c == '}' && f.phase == O_FIRST && has_all_required(f)) { s.pop_back(); value_done(s); }
            else return;
        } else if (f.phase == O_COLON) {
            if (c != ':') return;
            s.push_back(frame(K_VALUE, f.child));
        } else {
            if (c == ',' && may_add_key(f)) f.phase = O_NEXT_KEY;
            else if (c == '}' && has_all_required(f)) { s.pop_back(); value_done(s); }
            else return;
        }
        break;
    }
    case K_ARRAY: {
        if (is_space(c)) { if (space(f)) out.push_back(std::move(s)); return; }
        f.spaces = 0;
        const SchemaNode* node = f.node;
        const bool room = node->max_items < 0 || f.count < node->max_items;
        if (f.phase == A_AFTER_VALUE) {
            if (c == ',' && room) f.phase = A_NEXT;
            else if (c == ']' && f.count >= node->min_items) { s.pop_back(); value_done(s); }
            else return;
            break;
        }
        if (c == ']') {
            if (f.phase != A_FIRST || node->min_items > 0) return;
            s.pop_back();
            value_done(s);
            break;
        }
        if (!room) return;
        start_value(std::move(s), node->items, c, 0, out);
        return;
    }
    case K_LITERAL: {
        if (c != f.text[static_cast<size_t>(f.count)]) return;
        if (++f.count == static_cast<int32_t>(f.text.size())) { s.pop_back(); value_done(s); }
        break;
    }
    case K_NUMBER: {
        const bool whole = (f.node->types & T_NUMBER) == 0;
        uint8_t next = 255;
        switch (f.phase) {
        case N_SIGN:      if (c == '0') next = N_ZERO; else if (is_digit(c)) next = N_INT; break;
        case N_ZERO:      if (c == '.' && !whole) next = N_DOT; else if ((c == 'e' || c == 'E') && !whole) next = N_EXP; break;
        case N_INT:       if (is_digit(c)) next = N_INT; else if (c == '.' && !whole) next = N_DOT;
                          else if ((c == 'e' || c == 'E') && !whole) next = N_EXP; break;
        case N_DOT:       if (is_digit(c)) next = N_FRAC; break;
        case N_FRAC:      if (is_digit(c)) next = N_FRAC; else if (c == 'e' || c == 'E') next = N_EXP; break;
        case N_EXP:       if (c == '+' || c == '-') next = N_EXP_SIGN; else if (is_digit(c)) next = N_EXP_DIGIT; break;
        case N_EXP_SIGN:  if (is_digit(c)) next = N_EXP_DIGIT; break;
        default:          if (is_digit(c)) next = N_EXP_DIGIT; break;
        }
        if (next != 255) { f.phase = next; break; }
        if (!number_complete(f)) return;
        s.pop_back(); // the number ended before this character
        value_done(s);
        step_one(s, c, out);
        return;
    }
    default:
        return;
    }
    out.push_back(std::move(s));
}

} // namespace

struct SchemaBuilder {
    Schema& schema;
    const ojson& document;
    std::map<std::string, SchemaNode*> refs;
    SchemaNode* any = nullptr;

    SchemaNode* make() {
        schema.nodes_.push_back(std::make_unique<SchemaNode>());
        return schema.nodes_.back().get();
    }
    SchemaNode* anything() {
        if (!any) {
            any = make();
            any->additional = any;
            any->items = any;
        }
        return any;
    }

    static unsigned type_bit(const std::string& t) {
        if (t == "object") return T_OBJECT;
        if (t == "array") return T_ARRAY;
        if (t == "string") return T_STRING;
        if (t == "number") return T_NUMBER;
        if (t == "integer") return T_INTEGER;
        if (t == "boolean") return T_BOOL;
        if (t == "null") return T_NULL;
        throw RequestError("unknown JSON schema type \"" + t + "\"");
    }

    const SchemaNode* build(const ojson& j, int depth) {
        if (depth > 32) throw RequestError("the JSON schema is nested too deeply");
        if (j.is_boolean() && j.get<bool>()) return anything();
        if (!j.is_object()) throw RequestError("each JSON schema must be an object");

        const auto ref = j.find("$ref");
        if (ref != j.end() && ref->is_string()) {
            const std::string path = ref->get<std::string>();
            const auto known = refs.find(path);
            if (known != refs.end()) return known->second;
            const ojson::json_pointer ptr(path.rfind("#", 0) == 0 ? path.substr(1) : "/?");
            if (path.rfind("#", 0) != 0 || !document.contains(ptr)) throw RequestError("unresolved $ref \"" + path + "\"");
            SchemaNode* node = make();
            refs[path] = node; // before building, so a schema may contain itself
            node->choices.push_back(build(document.at(ptr), depth + 1));
            if (node->choices[0] == node) throw RequestError("$ref \"" + path + "\" only refers to itself");
            return node;
        }

        SchemaNode* n = make();
        for (const char* key : { "anyOf", "oneOf" }) {
            const auto it = j.find(key);
            if (it != j.end() && it->is_array()) {
                for (const ojson& c : *it) n->choices.push_back(build(c, depth + 1));
                if (!n->choices.empty()) return n;
            }
        }
        if (const auto it = j.find("const"); it != j.end()) {
            n->literals.push_back(py_dumps(*it));
            return n;
        }
        if (const auto it = j.find("enum"); it != j.end() && it->is_array()) {
            for (const ojson& v : *it) n->literals.push_back(py_dumps(v));
            if (n->literals.empty()) throw RequestError("an empty \"enum\" allows nothing");
            return n;
        }

        const auto props = j.find("properties");
        const bool has_props = props != j.end() && props->is_object();
        if (const auto it = j.find("type"); it != j.end()) {
            n->types = 0;
            if (it->is_string()) n->types = type_bit(it->get<std::string>());
            else if (it->is_array()) for (const ojson& t : *it) n->types |= type_bit(t.get<std::string>());
        } else if (has_props) {
            n->types = T_OBJECT;
        } else if (j.contains("items")) {
            n->types = T_ARRAY;
        }

        if (has_props) {
            for (auto it = props->begin(); it != props->end(); ++it) {
                const std::string quoted = py_dumps(ojson(it.key()));
                n->properties.emplace_back(quoted.substr(1, quoted.size() - 2), build(it.value(), depth + 1));
            }
        }
        if (const auto it = j.find("required"); it != j.end() && it->is_array()) {
            for (const ojson& r : *it) {
                const std::string quoted = py_dumps(r);
                if (r.is_string()) n->required.push_back(quoted.substr(1, quoted.size() - 2));
            }
        }
        const auto extra = j.find("additionalProperties");
        if (extra != j.end() && extra->is_object()) n->additional = build(*extra, depth + 1);
        else if (extra != j.end() && extra->is_boolean()) n->additional = extra->get<bool>() ? anything() : nullptr;
        else n->additional = has_props ? nullptr : anything(); // listed properties are taken as the whole object

        const auto items = j.find("items");
        n->items = (items != j.end() && items->is_object()) ? build(*items, depth + 1) : anything();
        n->min_items = j.value("minItems", 0);
        n->max_items = j.value("maxItems", -1);
        return n;
    }
};

Schema::~Schema() = default;

std::shared_ptr<const Schema> Schema::compile(const ojson& schema) {
    auto out = std::make_shared<Schema>();
    SchemaBuilder builder{ *out, schema, {}, nullptr };
    out->root_ = builder.build(schema, 0);
    return out;
}

JsonMatcher::JsonMatcher(std::shared_ptr<const Schema> schema) : schema_(std::move(schema)) {
    states_.push_back({ frame(K_VALUE, schema_->root()) });
}

bool JsonMatcher::step(std::vector<Stack>& states, const std::string& bytes) const {
    std::vector<Stack> next;
    for (const char c : bytes) {
        next.clear();
        for (const Stack& s : states) step_one(s, c, next);
        if (next.empty()) return false;
        states.swap(next);
    }
    return true;
}

bool JsonMatcher::can_accept(const std::string& bytes) const {
    if (bytes.empty()) return false;
    std::vector<Stack> states = states_;
    return step(states, bytes);
}

bool JsonMatcher::accept(const std::string& bytes) {
    std::vector<Stack> states = states_;
    if (bytes.empty() || !step(states, bytes)) return false;
    states_ = std::move(states);
    for (const char c : bytes) started_ = started_ || !is_space(c);
    return true;
}

bool JsonMatcher::complete() const {
    for (const Stack& s : states_) {
        if (s.empty()) return true;
        if (s.size() == 1 && s[0].kind == K_NUMBER && number_complete(s[0])) return true;
    }
    return false;
}

} // namespace trex::chat
