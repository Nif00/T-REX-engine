#include "server/generation.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

namespace trex {
namespace {

// Length of the leading part of `s` that does not end inside a UTF-8 character.
size_t utf8_complete(const std::string& s, size_t n) {
    for (size_t back = 1; back <= std::min<size_t>(3, n); ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte, keep looking for the lead
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

// Passes text on as whole characters and watches the answer for stop strings.
struct TextStream {
    GenSink& sink;
    const std::vector<std::string>& stops;
    std::string held;
    bool thinking = false;
    bool stopped = false;
    std::string stop_hit;

    void emit(size_t n) {
        if (n == 0) return;
        const std::string text = held.substr(0, n);
        held.erase(0, n);
        if (thinking) sink.reasoning(text); else sink.content(text);
    }
    void add(const std::string& text) {
        if (stopped) return;
        held += text;
        size_t keep = 0; // bytes that may turn out to be the start of a stop string
        if (!thinking) {
            size_t first = std::string::npos;
            for (const std::string& stop : stops) {
                const size_t at = held.find(stop);
                if (at < first) { first = at; stop_hit = stop; }
            }
            if (first != std::string::npos) {
                held.resize(first);
                emit(held.size());
                stopped = true;
                return;
            }
            for (const std::string& stop : stops) {
                for (size_t n = std::min(stop.size() - 1, held.size()); n > keep; --n) {
                    if (held.compare(held.size() - n, n, stop, 0, n) == 0) { keep = n; break; }
                }
            }
        }
        emit(utf8_complete(held, held.size() - keep));
    }
    void flush() { emit(held.size()); }
};

} // namespace

std::string random_id(const char* prefix, int length) {
    static const char chars[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    static thread_local std::mt19937_64 rng{ std::random_device{}() };
    std::string s = prefix;
    for (int i = 0; i < length; ++i) s += chars[rng() % 62];
    return s;
}

GenResult generate(Scheduler& scheduler, const GenRequest& request, GenSink& sink) {
    const TekkenTokenizer& tok = scheduler.engine().tokenizer();
    const std::vector<int32_t>& prompt = request.prompt;
    GenResult result;
    result.prompt_tokens = static_cast<int>(prompt.size());
    const int max_ctx = scheduler.engine().max_ctx();
    if (prompt.empty() || result.prompt_tokens >= max_ctx) {
        throw chat::RequestError("The prompt is " + std::to_string(result.prompt_tokens) +
            " tokens but the context holds " + std::to_string(max_ctx) + " (see --ctx)");
    }

    Scheduler::Lease lease(scheduler, prompt);
    Session& session = lease.session();
    TrexEngine& engine = lease.engine();
    Sampler sampler(request.sampling, engine.params().vocab_size);
    StepStats prefill, decode;

    // Reuse the slot's state when the new prompt extends what it has already read.
    size_t reuse = session.fed.size();
    {
        Scheduler::Turn turn(scheduler, lease.slot());
        if (reuse == 0 || reuse >= prompt.size() || engine.pos() != static_cast<int>(reuse) ||
            !std::equal(session.fed.begin(), session.fed.end(), prompt.begin())) {
            reuse = 0;
            engine.reset();
        } else {
            std::printf("[server] reusing %zu of %d prompt tokens\n", reuse, result.prompt_tokens);
        }
    }
    session.fed.clear(); // stays empty if anything below fails
    result.reused_tokens = static_cast<int>(reuse);

    const int32_t think_open = tok.think_start_id();
    const int32_t think_close = tok.think_end_id();
    const int32_t call_open = tok.special_id("[TOOL_CALLS]");
    const int32_t args_open = tok.special_id("[ARGS]");

    TextStream text{ sink, request.stops };

    enum class Mode { Answer, Think, CallName, CallArgs };
    Mode mode = Mode::Answer;
    std::string name, args;
    int calls = 0;
    std::unique_ptr<chat::JsonMatcher> answer, call_args;
    if (request.answer_schema) answer = std::make_unique<chat::JsonMatcher>(request.answer_schema);
    auto new_call_args = [&] {
        if (request.call_schema) call_args = std::make_unique<chat::JsonMatcher>(request.call_schema);
    };
    if (!request.forced_call.empty()) { mode = Mode::CallArgs; name = request.forced_call; new_call_args(); }
    else if (request.forced_any_call) mode = Mode::CallName;

    const bool offered_tools = !request.tools.empty();
    auto known_tool = [&](const std::string& n) {
        for (const auto& t : request.tools) if (t["function"]["name"] == n) return true;
        return false;
    };
    auto finish_call = [&] {
        if (mode != Mode::CallName && mode != Mode::CallArgs) return;
        const chat::ojson parsed = chat::ojson::parse(args, nullptr, false);
        if (mode == Mode::CallArgs && known_tool(name) && !parsed.is_discarded() && parsed.is_object()) {
            sink.tool_call(calls++, random_id("", 9), name, args);
        } else {
            sink.content(name + args); // not a call the client can run: show it as text
        }
        name.clear();
        args.clear();
        mode = Mode::Answer;
    };

    // Which tokens the grammar allows right now (empty = any).
    auto filter = [&]() -> std::function<bool(int32_t)> {
        if (mode == Mode::CallArgs && call_args) {
            return [&](int32_t id) {
                if (id == tok.eos_id() || id == call_open) return call_args->complete();
                return call_args->can_accept(tok.decode_token(id));
            };
        }
        if (mode == Mode::Answer && answer) {
            return [&](int32_t id) {
                if (id == tok.eos_id()) return answer->complete();
                if (id == think_open) return !answer->started();
                if (id == call_open) return offered_tools && !answer->started();
                return answer->can_accept(tok.decode_token(id));
            };
        }
        return {};
    };

    // A long prompt is read in pieces so that other replies keep moving meanwhile.
    constexpr int PIECE = 256;
    int32_t next = -1;
    for (int at = static_cast<int>(reuse); at < result.prompt_tokens && sink.alive(); at += PIECE) {
        const int n = std::min(PIECE, result.prompt_tokens - at);
        const bool last = at + n == result.prompt_tokens;
        Scheduler::Turn turn(scheduler, lease.slot());
        const float* logits = engine.forward(prompt.data() + at, n, last, &prefill);
        if (engine.pos() != at + n) throw std::runtime_error("The model failed to process the prompt");
        if (last) next = sampler.pick(logits, filter());
    }
    if (next < 0 && sink.alive()) throw std::runtime_error("The model failed to process the prompt");
    std::vector<int32_t> fed = prompt;
    const bool drafting = engine.can_draft();
    sink.begin();

    for (int i = 0; i < request.max_tokens && sink.alive(); ++i) {
        if (next < 0) break;
        if (tok.is_stop(next)) { result.finish = "stop"; break; }
        result.completion_tokens++;
        sampler.note(next);

        if (request.chat && mode == Mode::Think) {
            if (next == think_close) { text.flush(); text.thinking = false; mode = Mode::Answer; }
            else text.add(tok.decode_token(next));
        } else if (request.chat && next == think_open && mode == Mode::Answer) {
            text.flush();
            text.thinking = true;
            mode = Mode::Think;
        } else if (request.chat && next == think_close) {
            // a stray closing tag
        } else if (request.chat && next == call_open && offered_tools) {
            text.flush();
            finish_call();
            mode = Mode::CallName;
        } else if (request.chat && next == args_open && mode == Mode::CallName) {
            mode = Mode::CallArgs;
            new_call_args();
        } else if (mode == Mode::CallName) {
            name += tok.decode_token(next);
        } else if (mode == Mode::CallArgs) {
            const std::string piece = tok.decode_token(next);
            args += piece;
            if (call_args) call_args->accept(piece);
        } else {
            // Raw completions show control tokens' text; chat hides them.
            const std::string piece = tok.decode_token(next);
            if (answer) answer->accept(piece);
            text.add(piece);
            if (text.stopped) {
                result.finish = "stop";
                result.stop_sequence = text.stop_hit;
                break;
            }
        }

        if (i + 1 >= request.max_tokens) break;
        const int32_t current = next;
        const std::function<bool(int32_t)> allowed = filter();
        {
            Scheduler::Turn turn(scheduler, lease.slot());
            if (static_cast<int>(fed.size()) >= engine.max_ctx()) break;
            if (drafting) {
                // Never guess past the reply's token limit.
                const float* logits = engine.draft_forward(current, request.max_tokens - i - 2, &decode);
                next = logits ? sampler.pick(logits, allowed) : -1;
            } else if (!allowed && sampler.greedy_only()) {
                next = engine.forward_token_greedy(current, &decode);
            } else {
                const float* logits = engine.forward_token(current, true, &decode);
                next = logits ? sampler.pick(logits, allowed) : -1;
            }
        }
        if (next >= 0) fed.push_back(current);
    }
    if (drafting) {
        Scheduler::Turn turn(scheduler, lease.slot());
        engine.draft_settle(); // the slot now holds exactly `fed`
        if (decode.drafted) {
            std::printf("[server] drafter: %d of %d guesses accepted\n", decode.accepted, decode.drafted);
        }
    }

    if (!text.stopped) text.flush();
    // A call cut off by the token limit is dropped; a finished one is sent.
    if (result.finish == "stop") finish_call();
    if (calls > 0 && result.finish == "stop") result.finish = "tool_calls";
    session.fed = std::move(fed);
    return result;
}

} // namespace trex
