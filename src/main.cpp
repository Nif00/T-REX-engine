#include "chat/chat_format.hpp"
#include "core/tekken.hpp"
#include "runtime/doctor.hpp"
#include "runtime/trex_engine.hpp"
#include "server/http_server.hpp"
#include "vision/image_encoder.hpp"
#include "cpu/moe_cpu.hpp"

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <memory>
#include <string>
#include <vector>

using namespace trex;

// The name the API reports: the model's file name without .trex, or its folder's name. UTF-8, as JSON needs.
static std::string model_name(const std::string& model_path) {
    std::filesystem::path p = std::filesystem::absolute(model_path).lexically_normal();
    if (!p.has_filename()) p = p.parent_path(); // "folder/" or "."
    const auto name = (p.extension() == ".trex" ? p.stem() : p.filename()).u8string();
    return std::string(name.begin(), name.end());
}

static void print_usage() {
    std::printf(
        "Usage: t-rex-engine [options]\n"
        "  -m <path>             Single .trex model file or model dir (default: auto)\n"
        "  -p <prompt>           Prompt text\n"
        "  -n <tokens>           Max tokens to generate (default: 48)\n"
        "  --ctx <N>             Max context length (default: 16384)\n"
        "  --slots <N>           Server: conversations that can run side by side (default: 1, max 8)\n"
        "  --temp <f>            Sampling temperature (0 = greedy fast-path, default: 0.0)\n"
        "  --top-k <k>           Top-K sampling (default: 40)\n"
        "  --top-p <p>           Top-P sampling (default: 0.95)\n"
        "  --raw                 Do not wrap prompt in Mistral chat template\n"
        "  --no-think            Disable [THINK] block in chat template\n"
        "  --no-batch-prefill    Force sequential T=1 prefill\n"
        "  --cpu-moe             Run all routed MoE experts on the CPU pool (T-REX / NCQ-v2)\n"
        "  --hybrid-moe          Decode: GPU cache hits + CPU cold misses via flag handoff\n"
        "  --cpu-threads <N>     CPU MoE pool threads (default: physical cores / TREX_CPU_THREADS)\n"
        "  --cpu-no-wide         Disable 15-bit wide high/low int8 activation rows\n"
        "  --moe-no-memops       Force fallback flag kernels (disable cuStreamWait/WriteValue32)\n"
        "  --verify-cpu-moe      Load once, compare GPU vs CPU/hybrid logits and top-1\n"
        "  --logits-out <file>   Write the prompt's final logits as raw float32\n"
        "  --dump-logits         Print top-5 next-token probabilities after prompt\n"
        "  --device <N[,M...]>   GPU to use (default: 0); the server takes several, one request each\n"
        "  --vram-reserve <MiB>  VRAM to leave free (default: 256 up to 6 GB cards, else 384)\n"
        "  --vram-limit <MiB>    Plan as if only this much VRAM were free\n"
        "  --mmap                Read expert layers from the model file (low RAM; auto by default)\n"
        "  --no-mmap             Copy expert layers into locked RAM\n"
        "  --profile <path>      Load/save MoE heat profile\n"
        "  --profile-perf        Print per-phase decode ms/tok breakdown\n"
        "  --draft <file>        Speculative decoding with the drafter made by tools/pack_mtp.py\n"
        "  --draft-cache <MiB>   VRAM for the drafter's experts (default: from what is free)\n"
        "  --draft-p <p>         Stop guessing once the drafter is less sure than this (default: 0.5)\n"
        "  --test-tekken         Run exact Tekken v15 parity test (no GPU needed)\n"
        "  --self-test           Load once, verify parity (T=1 vs batch), prefill & decode speed\n"
        "  --tekken <path>       Override tekken.json path\n"
        "  --serve               Start the server: chat page, OpenAI, Anthropic and Responses APIs\n"
        "  --cors-origin <url>   Also let this web origin call the server (* = any; default: this PC only)\n"
        "  --port <P>            Server port (default: 8080)\n"
        "  --host <ip>           Address to listen on (default: 127.0.0.1; 0.0.0.0 = the network)\n"
        "  --api-key <key>       Require this key on /v1 requests (or set TREX_API_KEY)\n"
        "  --doctor              Check GPU, driver, CPU, RAM and model file, then exit\n"
        "  --image <file>        Attach an image to the -p prompt (repeatable)\n"
        "  --render-chat <file>  Print the prompt tokens of a chat request (no GPU needed)\n"
    );
}

static int run_tekken_test(const std::string& tekken_path) {
    TekkenTokenizer tok;
    if (!tok.load(tekken_path)) return 1;

    struct Case {
        const char* text;
        std::vector<int32_t> expected;
    };
    const std::vector<Case> cases = {
        { "The capital of France is", {1, 2599, 9056, 1398, 10188, 1460} },
        { "In mathematics, the derivative of sin(x) with respect to x is",
          {1, 1779, 61732, 1044, 1327, 61700, 1398, 3760, 3978, 1041, 1724, 6279, 1376, 1875, 1460} },
        { "The chemical symbol for gold is", {1, 2599, 26286, 13825, 1476, 23577, 1460} },
        { "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) +",
          {1, 2884, 17973, 83009, 4444, 3620, 1284, 1784, 1309, 9076, 1032, 1049, 1708, 1358, 1919, 1309, 1010, 1284, 1919, 17973, 83009, 4444, 1389, 1032, 1049, 1041, 1677} },
        { "Hello, world! 1234567890 caf\xC3\xA9 \xF0\x9F\x9A\x80",
          {1, 21424, 1044, 7451, 1033, 1032, 1049, 16557, 28299, 22756, 37862, 14809, 1154, 1128} },
    };

    int fails = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        auto got = tok.encode(cases[i].text, true, false);
        bool ok = (got == cases[i].expected);
        std::printf("[tekken] case %zu: %s (len=%zu vs exp=%zu)\n",
            i, ok ? "PASS" : "FAIL", got.size(), cases[i].expected.size());
        if (!ok) {
            fails++;
            std::printf("  got: ");
            for (int32_t id : got) std::printf("%d ", id);
            std::printf("\n  exp: ");
            for (int32_t id : cases[i].expected) std::printf("%d ", id);
            std::printf("\n");
        }
    }
    std::printf("[tekken] %s (%zu/%zu passed)\n", fails == 0 ? "ALL PASS" : "FAILED", cases.size() - fails, cases.size());
    return fails == 0 ? 0 : 1;
}

// "--render-chat": the token ids a chat request turns into, for checking the prompt format.
static int run_render_chat(const std::string& tekken_path, const std::string& request_path) {
    TekkenTokenizer tok;
    if (!tok.load(tekken_path)) return 1;
    std::ifstream f(request_path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", request_path.c_str()); return 1; }
    try {
        const chat::ojson cases = chat::ojson::parse(f);
        chat::ojson out = chat::ojson::array();
        for (const chat::ojson& body : cases.is_array() ? cases : chat::ojson::array({ cases })) {
            try {
                chat::Options o;
                if (body.contains("tools")) o.tools = chat::normalize_tools(body["tools"]);
                if (body.contains("json_schema")) o.json_schema = body["json_schema"];
                chat::apply_effort(body.value("reasoning_effort", std::string()), o);
                out.push_back(chat::encode_chat(tok, chat::parse_messages(body.at("messages")), o));
            } catch (const std::exception& e) {
                out.push_back(e.what());
            }
        }
        std::printf("%s\n", out.dump().c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}

static void dump_top5(const TekkenTokenizer& tok, const float* logits, int V) {
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
        [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    float mx = logits[idx[0]];
    double sum = 0.0;
    for (int i = 0; i < V; ++i) sum += std::exp(static_cast<double>(logits[i] - mx));
    std::printf("[logits] Top-5:\n");
    for (int i = 0; i < 5; ++i) {
        int32_t id = idx[i];
        double prob = 100.0 * std::exp(static_cast<double>(logits[id] - mx)) / sum;
        std::string pc = tok.decode_token(id, false);
        std::printf("  #%d id=%6d logit=%8.4f prob=%6.2f%%  \"%s\"\n", i + 1, id, logits[id], prob, pc.c_str());
    }
    std::fflush(stdout);
}

static void print_token_cli(const TekkenTokenizer& tok, int32_t id) {
    if (id == tok.think_start_id()) std::printf("[THINK]");
    else if (id == tok.think_end_id()) std::printf("[/THINK]");
    else {
        std::string pc = tok.decode_token(id);
        std::fwrite(pc.data(), 1, pc.size(), stdout);
    }
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string tekken_path;
    std::string prompt;
    int max_tokens = 48;
    EngineOptions opts;
    std::vector<int> devices{ 0 };
    float temp = 0.0f;
    int top_k = 40;
    float top_p = 0.95f;
    bool raw = false;
    bool enable_thinking = true;
    bool dump_logits = false;
    std::string logits_out;
    bool test_tekken = false;
    bool self_test = false;
    bool bench_prefill = false;
    bool serve = false;
    bool verify_cpu_moe = false;
    int port = 8080;
    std::string cors_origin;
    std::string host = "127.0.0.1";
    std::string api_key;
    std::string render_chat;
    bool doctor = false;
    std::vector<std::string> image_files;
    std::vector<std::pair<std::string, std::string>> embed_jobs; // image file, output file
    if (const char* k = std::getenv("TREX_API_KEY")) api_key = k;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "-m" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-n" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) opts.slots = std::max(1, std::min(8, std::atoi(argv[++i])));
        else if (a == "--temp" && i + 1 < argc) temp = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--vram-reserve" && i + 1 < argc) opts.vram_reserve_mb = std::atoi(argv[++i]);
        else if (a == "--vram-limit" && i + 1 < argc) opts.vram_limit_mb = std::atoi(argv[++i]);
        else if (a == "--device" && i + 1 < argc) {
            devices.clear();
            for (const char* at = argv[++i]; at; at = std::strchr(at, ',')) {
                if (*at == ',') ++at;
                devices.push_back(std::atoi(at));
            }
            opts.device = devices.front();
        }
        else if (a == "--mmap") opts.host_mode = 1;
        else if (a == "--no-mmap") opts.host_mode = 2;
        else if (a == "--profile" && i + 1 < argc) opts.profile_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) opts.draft_path = argv[++i];
        else if (a == "--draft-cache" && i + 1 < argc) opts.draft_cache_mb = std::atoi(argv[++i]);
        else if (a == "--draft-p" && i + 1 < argc) opts.draft_min_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--profile-perf") opts.profile_perf = true;
        else if (a == "--raw") raw = true;
        else if (a == "--no-think") enable_thinking = false;
        else if (a == "--no-batch-prefill") opts.batch_prefill = false;
        else if (a == "--cpu-moe") opts.cpu_moe = 1;
        else if (a == "--hybrid-moe") opts.cpu_moe = 2;
        else if (a == "--cpu-threads" && i + 1 < argc) opts.cpu_threads = std::atoi(argv[++i]);
        else if (a == "--cpu-no-wide") opts.cpu_wide = false;
        else if (a == "--moe-no-memops") opts.moe_memops = false;
        else if (a == "--verify-cpu-moe") verify_cpu_moe = true;
        else if (a == "--dump-logits") dump_logits = true;
        else if (a == "--logits-out" && i + 1 < argc) logits_out = argv[++i];
        else if (a == "--test-tekken") test_tekken = true;
        else if (a == "--self-test") self_test = true;
        else if (a == "--bench-prefill") bench_prefill = true;
        else if (a == "--tekken" && i + 1 < argc) tekken_path = argv[++i];
        else if (a == "--serve") serve = true;
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--cors-origin" && i + 1 < argc) cors_origin = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--doctor") doctor = true;
        else if (a == "--image" && i + 1 < argc) image_files.push_back(argv[++i]);
        else if (a == "--embed-image" && i + 2 < argc) { embed_jobs.emplace_back(argv[i + 1], argv[i + 2]); i += 2; }
        else if (a == "--render-chat" && i + 1 < argc) render_chat = argv[++i];
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); print_usage(); return 1; }
    }

    if (model_dir.empty()) {
        namespace fs = std::filesystem;
        auto find_trex = [](const fs::path& d) -> std::string {
            std::error_code ec;
            if (!fs::is_directory(d, ec)) return {};
            std::vector<std::string> found;
            for (const auto& e : fs::directory_iterator(d, ec)) {
                if (!e.is_regular_file(ec) || e.path().extension() != ".trex") continue;
                FILE* f = std::fopen(e.path().string().c_str(), "rb");
                if (!f) continue;
                char magic[8] = {};
                size_t got = std::fread(magic, 1, 8, f);
                std::fclose(f);
                if (got == 8 && std::memcmp(magic, "TREX\0\0\0\0", 8) == 0) {
                    found.push_back(e.path().string());
                }
            }
            return found.size() == 1 ? found[0] : std::string{};
        };
        std::string t;
        if (!(t = find_trex(".")).empty()) model_dir = t;
        else if (!(t = find_trex("..")).empty()) model_dir = t;
        else if (fs::exists("non_experts.trex") || fs::exists("non_experts.ncq")) model_dir = ".";
        else if (fs::exists("../non_experts.trex") || fs::exists("../non_experts.ncq")) model_dir = "..";
        else model_dir = ".";
    }

    if (doctor) return run_doctor(model_dir, opts.device);

    if (test_tekken || !render_chat.empty()) {
        if (tekken_path.empty()) {
            namespace fs = std::filesystem;
            if (fs::exists(fs::path(model_dir) / "tekken.json")) tekken_path = (fs::path(model_dir) / "tekken.json").string();
            else if (fs::exists(fs::path(model_dir).parent_path() / "tekken.json")) tekken_path = (fs::path(model_dir).parent_path() / "tekken.json").string();
            else if (fs::exists("tekken.json")) tekken_path = "tekken.json";
            else tekken_path = "../tekken.json";
        }
        return test_tekken ? run_tekken_test(tekken_path) : run_render_chat(tekken_path, render_chat);
    }

    auto chat_prompt = [](const TekkenTokenizer& tok, const std::string& text, bool think) {
        chat::Options o;
        if (!think) chat::apply_effort("none", o);
        return chat::encode_chat(tok, { chat::Message{ "user", { chat::Part{ false, text, {} } }, {}, {}, {} } }, o);
    };

    if (devices.size() > 1) {
        if (!serve || opts.cpu_moe != 0) {
            std::fprintf(stderr, "[t-rex] Several GPUs work with --serve only, and not with --cpu-moe or --hybrid-moe\n");
            return 1;
        }
        if (opts.host_mode == 0) opts.host_mode = 1; // the engines then share the experts' RAM
    }

    TrexEngine engine;
    if (!engine.load(model_dir, opts)) return 1;

    vision::ImageEncoder images(engine);
    auto read_file = [](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("could not open " + path);
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    };
    if (!embed_jobs.empty()) { // the encoder alone, for comparing with a reference
        try {
            if (!images.available()) throw std::runtime_error("this model has no vision weights");
            for (const auto& [source, target] : embed_jobs) {
                const auto rows = images.encode(vision::prepare_image(read_file(source)));
                std::ofstream f(target, std::ios::binary);
                f.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(uint16_t)));
                if (!f) throw std::runtime_error("could not write " + target);
            }
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[vision] %s\n", e.what());
            return 1;
        }
    }

    if (serve) {
        ServerConfig sc;
        sc.host = host;
        sc.port = port;
        sc.api_key = api_key;
        sc.cors_origin = cors_origin;
        if (const std::string name = model_name(model_dir); !name.empty()) sc.model_id = name;
        std::vector<TrexEngine*> engines{ &engine };
        std::vector<std::unique_ptr<TrexEngine>> others;
        for (size_t i = 1; i < devices.size(); ++i) {
            EngineOptions other = opts;
            other.device = devices[i];
            other.profile_path.clear();
            others.push_back(std::make_unique<TrexEngine>());
            if (!others.back()->load(model_dir, other)) return 1;
            others.back()->share_embeddings(engine);
            engines.push_back(others.back().get());
        }
        return run_http_server(engines, sc, images.available() ? &images : nullptr);
    }

    if (verify_cpu_moe) {
        if (!engine.cpu_moe_available()) {
            std::printf("[verify-cpu-moe] model has no NCQ-v2-CPTC16 MoE layers\n");
            return 1;
        }
        const int V = engine.params().vocab_size;
        const char* vprompt = "The capital of France is";
        auto pids = engine.tokenizer().encode(vprompt, true, false);
        struct RunOut {
            std::vector<float> logits[4];
            int32_t next[4] = {};
            StepStats st;
            uint64_t d_jobs = 0, d_wide_x = 0, d_wide_h = 0, d_hybrid = 0;
        };
        auto run_mode = [&](int mode, bool wide, RunOut& out) -> bool {
            engine.set_cpu_moe_mode(mode);
            cpu::cpu_moe_set_wide(wide);
            uint64_t j0, wx0, wh0;
            cpu::cpu_moe_get_counts(j0, wx0, wh0);
            uint64_t hy0 = engine.hybrid_cpu_jobs();
            engine.reset();
            engine.set_batch_prefill(false);
            const float* lg = engine.forward(pids.data(), static_cast<int>(pids.size()), true, &out.st);
            if (!lg) return false;
            out.logits[0].assign(lg, lg + V);
            int32_t nxt = engine.argmax(lg);
            for (int st_i = 0; st_i < 3; ++st_i) {
                out.next[st_i] = nxt;
                lg = engine.forward_token(nxt, true, &out.st);
                if (!lg) return false;
                out.logits[st_i + 1].assign(lg, lg + V);
                nxt = engine.argmax(lg);
            }
            out.next[3] = nxt;
            uint64_t j1, wx1, wh1;
            cpu::cpu_moe_get_counts(j1, wx1, wh1);
            out.d_jobs = j1 - j0;
            out.d_wide_x = wx1 - wx0;
            out.d_wide_h = wh1 - wh0;
            out.d_hybrid = engine.hybrid_cpu_jobs() - hy0;
            return true;
        };
        // Run hybrid first (coldest cache -> real CPU misses), then GPU and CPU modes.
        RunOut r0, r1, r2, r3;
        if (!run_mode(2, true, r2) || !run_mode(0, true, r0) ||
            !run_mode(1, true, r1) || !run_mode(1, false, r3)) {
            std::printf("[verify-cpu-moe] forward failed\n");
            return 1;
        }
        bool ok = true;
        auto cmp = [&](const char* name, const RunOut& r) {
            int first_div = 4;
            for (int st_i = 0; st_i < 4; ++st_i) {
                if (r.next[st_i] != r0.next[st_i]) { first_div = st_i; break; }
            }
            bool tok_ok = (first_div == 4);
            double mx = 0.0;
            const int comparable = (first_div == 4) ? 4 : (first_div + 1); // logits[0..first_div]
            for (int st_i = 0; st_i < comparable; ++st_i) {
                double smx = 0.0;
                for (int i = 0; i < V; ++i) {
                    double d = std::fabs((double)r.logits[st_i][i] - (double)r0.logits[st_i][i]);
                    if (d > smx) smx = d;
                }
                mx = std::max(mx, smx);
                std::printf("[verify-cpu-moe] %-7s logits[%d]: max_diff=%.5f next gpu=%d %s=%d %s\n",
                            name, st_i, smx, r0.next[st_i], name, r.next[st_i],
                            (r.next[st_i] == r0.next[st_i]) ? "MATCH" : "MISMATCH");
            }
            // A top-1 flip is only meaningful if the CPU candidate was not an
            // effective tie under the GPU logits (numerically different backends).
            double tie_gap = 0.0;
            bool near_tie = false;
            if (!tok_ok) {
                const int d = first_div;
                tie_gap = (double)r0.logits[d][r0.next[d]] - (double)r0.logits[d][r.next[d]];
                near_tie = (tie_gap <= 0.5);
            }
            std::printf("[verify-cpu-moe] %-7s comparable_max_diff=%.5f | cpu_jobs=%llu wide_x=%llu wide_h=%llu hybrid_jobs=%llu | top1 %s%s\n",
                        name, mx,
                        (unsigned long long)r.d_jobs, (unsigned long long)r.d_wide_x,
                        (unsigned long long)r.d_wide_h, (unsigned long long)r.d_hybrid,
                        tok_ok ? "MATCH" : (near_tie ? "NEAR-TIE" : "MISMATCH"),
                        near_tie ? "" : "");
            if (!tok_ok && near_tie) {
                std::printf("[verify-cpu-moe] %-7s tie gap=%.5f at step %d (below 0.5 -> accepted)\n",
                            name, tie_gap, first_div);
            }
            if ((!tok_ok && !near_tie) || mx > 5.0) ok = false;
        };
        cmp("hybrid", r2);
        cmp("cpu", r1);
        cmp("cpu-now", r3);
        // Also verify CPU batch-prefill parity on the same prompt.
        {
            engine.set_cpu_moe_mode(0);
            cpu::cpu_moe_set_wide(true);
            engine.reset();
            engine.set_batch_prefill(true);
            StepStats sb0;
            const float* lg0 = engine.forward(pids.data(), static_cast<int>(pids.size()), true, &sb0);
            std::vector<float> l0(lg0, lg0 + V);
            engine.set_cpu_moe_mode(1);
            cpu::cpu_moe_set_wide(true);
            engine.reset();
            StepStats sb1;
            const float* lg1 = engine.forward(pids.data(), static_cast<int>(pids.size()), true, &sb1);
            double mx = 0.0;
            for (int i = 0; i < V; ++i) mx = std::max(mx, std::fabs((double)lg1[i] - (double)l0[i]));
            const int g_top = engine.argmax(l0.data());
            const int c_top = engine.argmax(lg1);
            const bool mm = (g_top == c_top);
            double gap = mm ? 0.0 : (double)l0[g_top] - (double)l0[c_top];
            std::printf("[verify-cpu-moe] prefill cpu vs gpu: max_logit_diff=%.5f top1 %s (tie_gap=%.5f)\n",
                        mx, mm ? "MATCH" : (gap <= 0.5 ? "NEAR-TIE" : "MISMATCH"), gap);
            if ((!mm && gap > 0.5) || mx > 5.0) ok = false;
        }
        engine.set_cpu_moe_mode(0);
        cpu::cpu_moe_set_wide(true);
        std::printf("[verify-cpu-moe] %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (bench_prefill) {
        // Non-repetitive diverse token sequence built from distinct vocab IDs
        const int max_n = std::min(opts.max_ctx, 3200);
        std::vector<int32_t> seq(static_cast<size_t>(max_n));
        seq[0] = 1;
        uint32_t s = 0x12345678u;
        for (int i = 1; i < max_n; ++i) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            seq[i] = 1000 + static_cast<int32_t>(s % 60000u);
        }
        for (int len : {128, 512, 1024}) {
            if (len > max_n) continue;
            engine.reset();
            StepStats st;
            engine.forward(seq.data(), len, true, &st);
            std::printf("[BENCH PREFILL nonrep T=%4d] %.1f ms (%.2f tok/s | hit %.1f%% | ev %llu | bypass %llu)\n",
                len, st.elapsed_ms,
                st.elapsed_ms > 0 ? 1000.0 * st.tokens / st.elapsed_ms : 0.0,
                (st.hits + st.misses) ? 100.0 * st.hits / (st.hits + st.misses) : 0.0,
                static_cast<unsigned long long>(st.evicts),
                static_cast<unsigned long long>(engine.moe_cache().staged_bypass()));
        }
        if (opts.max_ctx >= 3200) {
            // Prefill to pos=3072, then compare batched sparse (T=64) vs sequential T=1 (64 steps)
            const int base_pos = 3072;
            const int tail_n = 64;
            const int V = engine.params().vocab_size;
            engine.reset();
            StepStats st_fill;
            engine.forward(seq.data(), base_pos, false, &st_fill);
            std::printf("[BENCH PREFILL pos=0->%d] %.1f ms (%.2f tok/s | hit %.1f%%)\n",
                base_pos, st_fill.elapsed_ms,
                st_fill.elapsed_ms > 0 ? 1000.0 * st_fill.tokens / st_fill.elapsed_ms : 0.0,
                (st_fill.hits + st_fill.misses) ? 100.0 * st_fill.hits / (st_fill.hits + st_fill.misses) : 0.0);
            StepStats st_sp;
            const float* lg_b = engine.forward(seq.data() + base_pos, tail_n, true, &st_sp);
            std::vector<float> lb(lg_b, lg_b + V);
            std::printf("[BENCH SPARSE PREFILL pos=%d->%d (T=%d)] %.1f ms (%.2f tok/s)\n",
                base_pos, base_pos + tail_n, tail_n, st_sp.elapsed_ms,
                st_sp.elapsed_ms > 0 ? 1000.0 * st_sp.tokens / st_sp.elapsed_ms : 0.0);
            // Cross-check top-1 vs sequential T=1 on last 64 tokens from fresh pos=3072 fill
            engine.reset();
            engine.forward(seq.data(), base_pos, false, nullptr);
            engine.set_batch_prefill(false);
            const float* lg_1 = engine.forward(seq.data() + base_pos, tail_n, true, nullptr);
            double max_d = 0.0;
            for (int i = 0; i < V; ++i) max_d = std::max(max_d, std::fabs((double)lg_1[i] - (double)lb[i]));
            int t_b = engine.argmax(lb.data()), t_1 = engine.argmax(lg_1);
            std::printf("[CHECK SPARSE pos=%d] top1 %d vs %d (%s), max_logit_diff=%.5f\n",
                base_pos + tail_n, t_b, t_1, (t_b == t_1 ? "MATCH" : "MISMATCH"), max_d);
            engine.set_batch_prefill(true);
        }
        return 0;
    }

    if (self_test) {
        const char* parity_prompts[4] = {
            "The capital of France is",
            "In mathematics, the derivative of sin(x) with respect to x is",
            "The chemical symbol for gold is",
            "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) +",
        };
        const int V = engine.params().vocab_size;

        // 1. Batched prefill parity across all 4 prompts vs eval_report.json
        engine.set_profile_perf(false);
        engine.set_batch_prefill(true);
        std::vector<float> pf_sinx_logits;
        for (int pi = 0; pi < 4; ++pi) {
            engine.reset();
            auto pids = engine.tokenizer().encode(parity_prompts[pi], true, false);
            StepStats st;
            const float* lg = engine.forward(pids.data(), static_cast<int>(pids.size()), true, &st);
            std::printf("\n=== PARITY %d (batch): %s (%zu toks, %.1f ms, %.2f tok/s, hit %.1f%%, ev %llu) ===\n",
                pi + 1, parity_prompts[pi], pids.size(), st.elapsed_ms,
                st.elapsed_ms > 0 ? 1000.0 * st.tokens / st.elapsed_ms : 0.0,
                (st.hits + st.misses) ? 100.0 * st.hits / (st.hits + st.misses) : 0.0,
                static_cast<unsigned long long>(st.evicts));
            dump_top5(engine.tokenizer(), lg, V);
            if (pi == 1) pf_sinx_logits.assign(lg, lg + V);
        }

        // 2. Cross-check batched prefill vs sequential T=1 on sin(x)
        {
            engine.reset();
            engine.set_batch_prefill(false);
            auto pids = engine.tokenizer().encode(parity_prompts[1], true, false);
            const float* lg1 = engine.forward(pids.data(), static_cast<int>(pids.size()), true, nullptr);
            float max_diff = 0.0f;
            for (int i = 0; i < V; ++i) max_diff = std::max(max_diff, std::fabs(lg1[i] - pf_sinx_logits[i]));
            int t1_a = engine.argmax(lg1);
            int t1_b = engine.argmax(pf_sinx_logits.data());
            std::printf("\n[CHECK] Batch vs T=1 on sin(x): top1 %d vs %d (%s), max_logit_diff=%.5f\n",
                t1_b, t1_a, (t1_a == t1_b ? "MATCH" : "MISMATCH"), max_diff);
            engine.set_batch_prefill(true);
        }

        // 3. 128-token batched prefill benchmark
        {
            std::string long_txt;
            for (int k = 0; k < 10; ++k) {
                long_txt += "In computer science, a hash table implements an associative array using a hash function to compute an index into buckets. ";
            }
            auto pids = engine.tokenizer().encode(long_txt, true, false);
            if (pids.size() > 128) pids.resize(128);
            engine.reset();
            if (opts.profile_perf) { engine.perf().reset(); engine.set_profile_perf(true); }
            StepStats st;
            engine.forward(pids.data(), static_cast<int>(pids.size()), true, &st);
            std::printf("\n[PREFILL 128] %d toks in %.1f ms (%.2f tok/s | hit %.1f%% | ev %llu | bypass %llu)\n",
                st.tokens, st.elapsed_ms,
                st.elapsed_ms > 0 ? 1000.0 * st.tokens / st.elapsed_ms : 0.0,
                (st.hits + st.misses) ? 100.0 * st.hits / (st.hits + st.misses) : 0.0,
                static_cast<unsigned long long>(st.evicts),
                static_cast<unsigned long long>(engine.moe_cache().staged_bypass()));
            if (opts.profile_perf) { engine.perf().print_prefill(); engine.set_profile_perf(false); }
        }

        // 4. Greedy fast-path live generation: fibonacci (64 toks)
        {
            engine.reset();
            std::string fp = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) +";
            auto pids = engine.tokenizer().encode(fp, true, false);
            const float* lg = engine.forward(pids.data(), static_cast<int>(pids.size()), true, nullptr);
            int32_t nxt = engine.argmax(lg);
            std::printf("\n=== GEN 1 (greedy fast-path, 64 toks): fibonacci ===\n%s", fp.c_str());
            std::fflush(stdout);
            StepStats gst;
            for (int i = 0; i < 64; ++i) {
                if (nxt < 0) break;
                if (engine.tokenizer().is_stop(nxt)) { std::printf("</s>"); break; }
                print_token_cli(engine.tokenizer(), nxt);
                if (i + 1 < 64) nxt = engine.forward_token_greedy(nxt, &gst);
            }
            std::printf("\n[GEN 1] %d decode toks in %.1f ms (%.2f tok/s | %.1f ms/tok | hit %.1f%% | cached %d | ev %llu)\n",
                gst.tokens, gst.elapsed_ms,
                gst.elapsed_ms > 0 ? 1000.0 * gst.tokens / gst.elapsed_ms : 0.0,
                gst.tokens > 0 ? gst.elapsed_ms / gst.tokens : 0.0,
                (gst.hits + gst.misses) ? 100.0 * gst.hits / (gst.hits + gst.misses) : 0.0,
                engine.moe_cache().cached_experts(),
                static_cast<unsigned long long>(gst.evicts));
        }

        // 5. Greedy fast-path live generation: hash table (chat, --no-think, 64 toks)
        {
            engine.reset();
            std::string qp = "Explain how a hash table resolves collisions in two sentences.";
            auto pids = chat_prompt(engine.tokenizer(), qp, false);
            const float* lg = engine.forward(pids.data(), static_cast<int>(pids.size()), true, nullptr);
            int32_t nxt = engine.argmax(lg);
            std::printf("\n=== GEN 2 (chat --no-think, greedy fast-path, 64 toks): hash table ===\n");
            std::fflush(stdout);
            StepStats gst;
            for (int i = 0; i < 64; ++i) {
                if (nxt < 0) break;
                if (engine.tokenizer().is_stop(nxt)) { std::printf("</s>"); break; }
                print_token_cli(engine.tokenizer(), nxt);
                if (i + 1 < 64) nxt = engine.forward_token_greedy(nxt, &gst);
            }
            std::printf("\n[GEN 2] %d decode toks in %.1f ms (%.2f tok/s | %.1f ms/tok | hit %.1f%% | cached %d | ev %llu)\n",
                gst.tokens, gst.elapsed_ms,
                gst.elapsed_ms > 0 ? 1000.0 * gst.tokens / gst.elapsed_ms : 0.0,
                gst.tokens > 0 ? gst.elapsed_ms / gst.tokens : 0.0,
                (gst.hits + gst.misses) ? 100.0 * gst.hits / (gst.hits + gst.misses) : 0.0,
                engine.moe_cache().cached_experts(),
                static_cast<unsigned long long>(gst.evicts));
        }

        // With --draft, on one fixed reply:
        // - a second plain run must give bit-identical logits;
        // - drafted passes round a little differently (they are batched), but must agree on the tokens;
        // - drafting 1 or 3 tokens ahead must give bit-identical logits, which shows that rolling back
        //   rejected guesses leaves nothing of them behind.
        if (engine.can_draft()) {
            auto pids = chat_prompt(engine.tokenizer(), "Explain to a child why the sky is blue.", false);
            constexpr size_t STEPS = 96;
            std::vector<int32_t> fed;
            using Run = std::vector<std::vector<float>>;
            auto run = [&](int ahead, StepStats& st) {
                Run out;
                engine.reset();
                const float* lg = engine.forward(pids.data(), static_cast<int>(pids.size()), true, nullptr);
                int32_t next = engine.argmax(lg);
                const bool first = fed.empty();
                for (size_t i = 0; i < STEPS; ++i) {
                    if (first) fed.push_back(next);
                    lg = ahead ? engine.draft_forward(fed[i], ahead, &st) : engine.forward_token(fed[i], true, &st);
                    if (!lg) break;
                    next = engine.argmax(lg);
                    out.emplace_back(lg, lg + V);
                }
                engine.draft_settle();
                return out;
            };
            auto compare = [&](const char* name, const Run& a, const Run& b, const StepStats* st) {
                float worst = 0.0f;
                size_t agree = 0;
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    for (int v = 0; v < V; ++v) worst = std::max(worst, std::fabs(a[i][v] - b[i][v]));
                    agree += engine.argmax(a[i].data()) == engine.argmax(b[i].data());
                }
                std::printf("[CHECK] %s: top-1 agrees %zu/%zu, max logit diff %.4f", name, agree, STEPS, worst);
                if (st) std::printf(", %d of %d guesses accepted", st->accepted, st->drafted);
                std::printf("\n");
            };
            std::printf("\n");
            StepStats plain_st, again_st, one_st, three_st;
            const Run plain = run(0, plain_st);
            compare("plain run again", plain, run(0, again_st), nullptr);
            const Run three = run(3, three_st);
            compare("with the drafter", plain, three, &three_st);
            const Run one = run(1, one_st);
            compare("drafting 1 ahead against 3 ahead", three, one, &one_st);
        }

        // 6. Optional per-phase micro-profile (16 greedy toks)
        if (opts.profile_perf) {
            engine.reset();
            engine.perf().reset();
            engine.set_profile_perf(true);
            auto pids = engine.tokenizer().encode("The capital of France is", true, false);
            const float* lg = engine.forward(pids.data(), static_cast<int>(pids.size()), true, nullptr);
            int32_t nxt = engine.argmax(lg);
            for (int i = 0; i < 16; ++i) nxt = engine.forward_token_greedy(nxt, nullptr);
            engine.perf().print();
        }
        return 0;
    }

    if (prompt.empty()) {
        std::printf("No prompt given; use -p <prompt>, --self-test, or --serve.\n");
        return 0;
    }

    std::vector<int32_t> ids;
    if (raw) {
        ids = engine.tokenizer().encode(prompt, true, false);
    } else if (image_files.empty()) {
        ids = chat_prompt(engine.tokenizer(), prompt, enable_thinking);
    } else {
        try {
            chat::Message user{ "user", {}, {}, {}, {} };
            for (const std::string& path : image_files) user.parts.push_back(chat::Part{ true, {}, read_file(path) });
            user.parts.push_back(chat::Part{ false, prompt, {} });
            chat::Options o;
            if (!enable_thinking) chat::apply_effort("none", o);
            ids = chat::encode_chat(engine.tokenizer(), { user }, o, images.available() ? &images : nullptr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[vision] %s\n", e.what());
            return 1;
        }
    }

    std::printf("[prompt] %zu tokens\n", ids.size());
    StepStats pf_st;
    const float* logits = engine.forward(ids.data(), static_cast<int>(ids.size()), true, &pf_st);
    if (!logits) return 1;
    std::printf("[prefill] %d toks in %.1f ms (%.2f tok/s | cache hit %.1f%%)\n",
        pf_st.tokens, pf_st.elapsed_ms,
        pf_st.elapsed_ms > 0 ? (1000.0 * pf_st.tokens / pf_st.elapsed_ms) : 0.0,
        (pf_st.hits + pf_st.misses) ? (100.0 * pf_st.hits / (pf_st.hits + pf_st.misses)) : 0.0);

    if (!logits_out.empty()) {
        std::ofstream f(logits_out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits), std::streamsize(engine.params().vocab_size) * sizeof(float));
        if (!f) std::fprintf(stderr, "Could not write %s\n", logits_out.c_str());
    }

    if (dump_logits) {
        dump_top5(engine.tokenizer(), logits, engine.params().vocab_size);
    }

    if (max_tokens > 0) {
        std::printf("\n--- Generation ---\n");
        std::fflush(stdout);
        StepStats gen_st;
        uint64_t rng = 0x123456789ABCDEF0ULL;
        const bool greedy = (temp <= 1e-6f);
        const bool drafting = engine.can_draft();
        int32_t nxt = engine.sample(logits, temp, top_k, top_p, rng);
        const auto gen_t0 = std::chrono::steady_clock::now();
        int produced = 0;
        for (int i = 0; i < max_tokens; ++i) {
            if (nxt < 0) break;
            if (engine.tokenizer().is_stop(nxt)) {
                std::printf("</s>");
                break;
            }
            produced++;
            print_token_cli(engine.tokenizer(), nxt);
            if (i + 1 < max_tokens) {
                if (greedy && !drafting) {
                    nxt = engine.forward_token_greedy(nxt, &gen_st);
                } else {
                    logits = drafting ? engine.draft_forward(nxt, max_tokens - i - 2, &gen_st)
                                      : engine.forward_token(nxt, true, &gen_st);
                    if (!logits) break;
                    nxt = engine.sample(logits, temp, top_k, top_p, rng);
                }
            }
        }
        const double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_t0).count();
        engine.draft_settle();
        std::printf("\n--- Stats ---\n");
        std::printf("[reply] %d tokens in %.1f ms (%.2f tok/s)\n", produced, gen_ms,
            gen_ms > 0 ? 1000.0 * produced / gen_ms : 0.0);
        if (drafting) std::printf("[drafter] %d of %d guesses accepted\n", gen_st.accepted, gen_st.drafted);
        std::printf("[decode] %d toks in %.1f ms (%.2f tok/s | %.1f ms/tok | cache hit %.1f%% | cached %d | evicts %llu)\n",
            gen_st.tokens, gen_st.elapsed_ms,
            gen_st.elapsed_ms > 0 ? (1000.0 * gen_st.tokens / gen_st.elapsed_ms) : 0.0,
            gen_st.tokens > 0 ? (gen_st.elapsed_ms / gen_st.tokens) : 0.0,
            (gen_st.hits + gen_st.misses) ? (100.0 * gen_st.hits / (gen_st.hits + gen_st.misses)) : 0.0,
            engine.moe_cache().cached_experts(),
            static_cast<unsigned long long>(gen_st.evicts));
        if (opts.profile_perf) engine.perf().print();
    }

    return 0;
}
