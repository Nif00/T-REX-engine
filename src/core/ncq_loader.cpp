#include "core/ncq_loader.hpp"
#include "core/os_file.hpp"
#include "third_party/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unordered_map>

namespace trex {
namespace {

namespace fs = std::filesystem;

static inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

static std::string find_file_near(const std::string& model_dir, const std::string& fname) {
    fs::path p1 = fs::path(model_dir) / fname;
    if (fs::exists(p1)) return p1.string();
    fs::path p2 = fs::path(model_dir).parent_path() / fname;
    if (fs::exists(p2)) return p2.string();
    return {};
}

static bool parse_hybrid_pattern(const std::string& pat, std::vector<BlockSpec>& blocks) {
    blocks.clear();
    int gdp_c = 0, dsa_c = 0, moe_c = 0;
    size_t i = 0;
    while (i < pat.size()) {
        char ch = pat[i];
        if (ch != 'M' && ch != '*') {
            std::fprintf(stderr, "[ncq] Unexpected pattern char '%c' at %zu\n", ch, i);
            return false;
        }
        BlockSpec b;
        b.block_idx = static_cast<int>(blocks.size());
        b.mixer_sublayer = static_cast<int>(i);
        b.is_dsa = (ch == '*');
        if (b.is_dsa) b.dsa_idx = dsa_c++;
        else          b.gdp_idx = gdp_c++;

        if (i + 1 < pat.size() && (pat[i + 1] == '-' || pat[i + 1] == 'E')) {
            if (pat[i + 1] == '-') {
                b.ffn_type = 1;
                b.ffn_sublayer = static_cast<int>(i + 1);
            } else {
                b.ffn_type = 2;
                b.ffn_sublayer = static_cast<int>(i); // Shortcut MoE lives under mixer sublayer!
                b.moe_idx = moe_c++;
            }
            i += 2;
        } else {
            i += 1;
        }
        blocks.push_back(b);
    }
    return true;
}

struct TensorLoc {
    std::string fmt;
    std::string dtype;
    int rows = 0, cols = 0;
    int rate_id = 0, l_bits = 12;
    // Device pointers once uploaded
    const uint8_t* p0 = nullptr;
    const uint8_t* p1 = nullptr;
    const uint8_t* p2 = nullptr;
};

static LinearWeight as_linear(const std::unordered_map<std::string, TensorLoc>& m, const std::string& k) {
    LinearWeight lw;
    auto it = m.find(k);
    if (it == m.end()) return lw;
    const auto& tl = it->second;
    if (tl.fmt == "df11_g128") {
        lw.df11 = {
            reinterpret_cast<const uint32_t*>(tl.p0),
            reinterpret_cast<const uint32_t*>(tl.p1),
            tl.p2, tl.rows, tl.cols
        };
    } else if (tl.fmt == "int8_row") {
        lw.i8 = {
            reinterpret_cast<const int8_t*>(tl.p0),
            reinterpret_cast<const float*>(tl.p1),
            tl.rows, tl.cols
        };
    } else if (tl.fmt == "cptc16_dense") {
        lw.cptc = {
            tl.p0,
            reinterpret_cast<const __half*>(tl.p1),
            reinterpret_cast<const __half*>(tl.p2),
            tl.rows, tl.cols, tl.rate_id, tl.l_bits
        };
    }
    return lw;
}

static Df11Weight as_df11(const std::unordered_map<std::string, TensorLoc>& m, const std::string& k) {
    auto it = m.find(k);
    if (it == m.end() || it->second.fmt != "df11_g128") return {};
    return {
        reinterpret_cast<const uint32_t*>(it->second.p0),
        reinterpret_cast<const uint32_t*>(it->second.p1),
        it->second.p2,
        it->second.rows,
        it->second.cols
    };
}

static Int8RowWeight as_i8(const std::unordered_map<std::string, TensorLoc>& m, const std::string& k) {
    auto it = m.find(k);
    if (it == m.end() || it->second.fmt != "int8_row") return {};
    return {
        reinterpret_cast<const int8_t*>(it->second.p0),
        reinterpret_cast<const float*>(it->second.p1),
        it->second.rows,
        it->second.cols
    };
}

static RawWeight as_raw(const std::unordered_map<std::string, TensorLoc>& m, const std::string& k) {
    auto it = m.find(k);
    if (it == m.end() || it->second.fmt != "raw") return {};
    return {
        it->second.p0,
        it->second.rows,
        it->second.cols,
        it->second.dtype == "float32"
    };
}

} // namespace

NCQModelData::~NCQModelData() {
    release();
}

void NCQModelData::release() {
    for (auto& ml : moe_layers_) {
        if (ml.data) {
            if (ml.pinned) cudaHostUnregister(ml.data);
            if (ml.view_base) os::unmap_region(ml.view_base, ml.view_len);
            else os::free_pages(ml.data, ml.total_bytes);
            ml.data = nullptr;
            ml.view_base = nullptr;
        }
    }
    moe_layers_.clear();
    if (d_non_experts_) {
        cudaFree(d_non_experts_);
        d_non_experts_ = nullptr;
    }
    if (h_non_experts_) {
        cudaFreeHost(h_non_experts_);
        h_non_experts_ = nullptr;
    }
    vram_arena_bytes_ = 0;
    host_arena_bytes_ = 0;
    mapped_moe_layers_ = 0;
    ram_moe_bytes_ = 0;
    pinned_moe_layers_ = 0;
    emb_pa_.clear();
    emb_pe_.clear();
    emb_em_.clear();
    clear_embedded_tekken_json();
    vision_json_.clear();
    container_path_.clear();
    vision_offset_ = 0;
}

void NCQModelData::decode_embedding_row(int32_t tok_id, uint16_t* out_bf16) const {
    if (tok_id < 0 || tok_id >= emb_rows_) tok_id = 0;
    const int K = emb_cols_;
    const int G = K / 128;
    const uint8_t*  pa = emb_pa_.data() + static_cast<size_t>(tok_id) * K;
    const uint32_t* pe = emb_pe_.data() + static_cast<size_t>(tok_id) * G * 12;
    const uint8_t*  em = emb_em_.data() + static_cast<size_t>(tok_id) * G;

    for (int g = 0; g < G; ++g) {
        const uint32_t emax = em[g];
        const uint32_t* ge = pe + g * 12;
        const uint8_t*  ga = pa + g * 128;
        uint16_t* dst = out_bf16 + g * 128;
        for (int i = 0; i < 128; ++i) {
            const int bpos = 3 * i;
            const int wi = bpos >> 5;
            const int bo = bpos & 31;
            uint32_t e3 = (ge[wi] >> bo) & 7u;
            if (bo > 29) e3 |= ((ge[wi + 1] << (32 - bo)) & 7u);
            dst[i] = df11_decode_u16(ga[i], e3, emax);
        }
    }
}

static bool is_trex_container(const std::string& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    f.read(magic, 8);
    return f.gcount() == 8 && std::memcmp(magic, "TREX\0\0\0\0", 8) == 0;
}

static std::string find_single_trex_in_dir(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<std::string> matches;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto p = entry.path();
        if (p.extension() == ".trex" && is_trex_container(p.string())) {
            matches.push_back(p.string());
        }
    }
    if (matches.size() == 1) return matches[0];
    return {};
}

static void parse_params_json(const nlohmann::json& jp, ModelParams& params) {
    params.dim = jp.at("dim");
    params.n_sublayers = jp.at("n_layers");
    params.head_dim = jp.at("head_dim");
    params.hidden_dim = jp.at("hidden_dim");
    params.n_heads = jp.at("n_heads");
    params.n_kv_heads = jp.at("n_kv_heads");
    params.norm_eps = jp.at("norm_eps");
    params.vocab_size = jp.at("vocab_size");
    params.clamp_scale = jp.value("squared_relu_tanh_clamp_scale", 16.0f);
    params.pattern = jp.at("hybrid_layer_pattern");
    const auto& jd = jp.at("dsa");
    params.dsa_topk = jd.at("topk");
    params.dsa_idx_heads = jd.at("n_heads");
    params.dsa_idx_dim = jd.at("head_dim");
    params.dsa_norm_eps = jd.at("norm_eps");
    const auto& jm = jp.at("moe");
    params.num_experts = jm.at("num_experts");
    params.topk_experts = jm.at("num_experts_per_tok");
    params.routed_scale = jm.at("routed_scale");
    params.expert_hidden = jm.at("expert_hidden_dim");
    params.expert_latent = jm.at("expert_latent_dim");
    const auto& jr = jp.at("residual").at("wide_residual");
    params.num_residuals = jr.at("num_residuals");
    params.max_forget = jr.at("retention").at("max_forget");
    const auto& jg = jp.at("gdp");
    params.gdp_n_heads = jg.at("n_qk_heads");
    params.gdp_qk_dim = jg.at("qk_head_dim");
    params.gdp_v_dim = jg.at("v_head_dim");
    params.gdp_conv_k = jg.at("conv_kernel_size");
    params.gdp_householder = jg.at("num_householder");
}

bool NCQModelData::load(const std::string& model_path, std::string& out_params_path, std::string& out_tekken_path,
                        const LoadOptions& lo) {
    release();
    auto t0 = std::chrono::steady_clock::now();

    std::string trex_path;
    if (is_trex_container(model_path)) {
        trex_path = model_path;
    } else {
        trex_path = find_single_trex_in_dir(model_path);
    }
    const bool single_trex = !trex_path.empty();

    os::File h_trex = os::NO_FILE;
    uint64_t ne_base = 0;
    nlohmann::json jidx;
    struct TrexMoeEntry {
        uint64_t offset = 0;
        uint64_t length = 0;
        nlohmann::json header;
    };
    std::unordered_map<int, TrexMoeEntry> trex_moe_map;

    if (single_trex) {
        out_params_path = trex_path;
        out_tekken_path = trex_path;
        std::printf("[t-rex] Opening single-file container: %s\n", trex_path.c_str());
        std::fflush(stdout);

        h_trex = os::open_read(trex_path);
        if (h_trex == os::NO_FILE) {
            std::fprintf(stderr, "[t-rex] Failed to open %s\n", trex_path.c_str());
            return false;
        }

        uint8_t preamble[24] = {};
        if (!os::read_at(h_trex, 0, preamble, sizeof(preamble)) || std::memcmp(preamble, "TREX\0\0\0\0", 8) != 0) {
            std::fprintf(stderr, "[t-rex] Invalid container header in %s\n", trex_path.c_str());
            os::close_file(h_trex);
            return false;
        }
        uint32_t ver = 0;
        uint64_t hdr_len = 0;
        std::memcpy(&ver, preamble + 8, 4);
        std::memcpy(&hdr_len, preamble + 16, 8);
        if (ver != 1 || hdr_len == 0 || hdr_len > (256ull << 20)) {
            std::fprintf(stderr, "[t-rex] Unsupported container version=%u hdr_len=%llu\n", ver, static_cast<unsigned long long>(hdr_len));
            os::close_file(h_trex);
            return false;
        }

        std::string hdr_str(hdr_len, '\0');
        if (!os::read_at(h_trex, 24, reinterpret_cast<uint8_t*>(hdr_str.data()), hdr_len)) {
            std::fprintf(stderr, "[t-rex] Failed reading header JSON\n");
            os::close_file(h_trex);
            return false;
        }
        nlohmann::json jcont;
        try {
            jcont = nlohmann::json::parse(hdr_str);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[t-rex] Header JSON parse error: %s\n", e.what());
            os::close_file(h_trex);
            return false;
        }

        parse_params_json(jcont.at("params"), params_);
        if (jcont.contains("vision")) {
            const auto& jv = jcont.at("vision");
            vision_offset_ = jv.at("offset").get<uint64_t>();
            vision_json_ = jv.dump();
            container_path_ = trex_path;
        }

        const auto& jtok = jcont.at("tekken");
        const uint64_t tok_off = jtok.at("offset").get<uint64_t>();
        const uint64_t tok_len = jtok.at("length").get<uint64_t>();
        embedded_tekken_json_.resize(static_cast<size_t>(tok_len));
        if (!os::read_at(h_trex, tok_off, reinterpret_cast<uint8_t*>(embedded_tekken_json_.data()), static_cast<size_t>(tok_len))) {
            std::fprintf(stderr, "[t-rex] Failed reading embedded tekken.json (%llu bytes)\n", static_cast<unsigned long long>(tok_len));
            os::close_file(h_trex);
            return false;
        }

        ne_base = jcont.at("non_experts").at("offset").get<uint64_t>();
        jidx = jcont.at("non_experts_index");

        for (const auto& jm : jcont.at("moe_layers")) {
            TrexMoeEntry te;
            const int sl = jm.at("sublayer").get<int>();
            te.offset = jm.at("offset").get<uint64_t>();
            te.length = jm.at("length").get<uint64_t>();
            te.header = jm.at("header");
            trex_moe_map.emplace(sl, std::move(te));
        }
    } else {
        out_params_path = find_file_near(model_path, "params.json");
        out_tekken_path = find_file_near(model_path, "tekken.json");
        if (out_params_path.empty() || out_tekken_path.empty()) {
            std::fprintf(stderr, "[ncq] Could not locate .trex container or params.json/tekken.json near %s\n", model_path.c_str());
            return false;
        }
        std::ifstream pf(out_params_path);
        nlohmann::json jp;
        pf >> jp;
        parse_params_json(jp, params_);
    }

    if (!parse_hybrid_pattern(params_.pattern, blocks_)) {
        if (h_trex != os::NO_FILE) os::close_file(h_trex);
        return false;
    }

    // 2. Load non_experts_index.json + non_experts.trex (fallback: non_experts.ncq)
    std::string ne_path;
    os::File h_ne = os::NO_FILE;
    if (single_trex) {
        ne_path = trex_path;
        h_ne = h_trex;
    } else {
        const std::string idx_path = (fs::path(model_path) / "non_experts_index.json").string();
        ne_path = (fs::path(model_path) / "non_experts.trex").string();
        if (!fs::exists(ne_path)) {
            ne_path = (fs::path(model_path) / "non_experts.ncq").string();
        }
        {
            std::ifstream f(idx_path);
            if (!f) { std::fprintf(stderr, "[ncq] Missing %s\n", idx_path.c_str()); return false; }
            f >> jidx;
        }
        h_ne = os::open_read(ne_path);
        if (h_ne == os::NO_FILE) {
            std::fprintf(stderr, "[ncq] Failed to open %s\n", ne_path.c_str());
            return false;
        }
    }
    auto close_ne = [&]() {
        if (!single_trex && h_ne != os::NO_FILE) {
            os::close_file(h_ne);
            h_ne = os::NO_FILE;
        }
    };
    auto close_trex = [&]() {
        if (h_trex != os::NO_FILE) {
            os::close_file(h_trex);
            h_trex = os::NO_FILE;
        }
    };

    // Plan single VRAM arena + collect copy items
    struct CopyItem {
        uint64_t file_off;
        size_t   len;
        size_t   arena_off;       // key into the unsplit layout
        size_t   dst_off = 0;     // offset inside the arena it was placed in
        bool     in_vram = true;
    };
    std::vector<CopyItem> copies;
    std::unordered_map<std::string, TensorLoc> locs;
    size_t arena_cursor = 0;

    for (auto it = jidx.begin(); it != jidx.end(); ++it) {
        const std::string name = it.key();
        const auto& info = it.value();
        // Skip vision adapter for text-only engine
        if (name.rfind("vision_language_adapter.", 0) == 0) continue;

        const std::string fmt = info.at("fmt");
        const auto& sh = info.at("shape");
        int rows = (sh.size() >= 1) ? sh[0].get<int>() : 1;
        int cols = (sh.size() >= 2) ? sh[1].get<int>() : 1;

        if (name == "tok_embeddings.weight") {
            emb_rows_ = rows;
            emb_cols_ = cols;
            auto pa = info.at("plane_a");
            auto pe = info.at("plane_e");
            auto em = info.at("emax");
            emb_pa_.resize(pa[1].get<size_t>());
            emb_pe_.resize(pe[1].get<size_t>() / 4);
            emb_em_.resize(em[1].get<size_t>());
            if (!os::read_at(h_ne, ne_base + pa[0].get<uint64_t>(), emb_pa_.data(), emb_pa_.size()) ||
                !os::read_at(h_ne, ne_base + pe[0].get<uint64_t>(), reinterpret_cast<uint8_t*>(emb_pe_.data()), pe[1].get<size_t>()) ||
                !os::read_at(h_ne, ne_base + em[0].get<uint64_t>(), emb_em_.data(), emb_em_.size())) {
                std::fprintf(stderr, "[ncq] Failed reading tok_embeddings DF11 planes\n");
                close_ne();
                close_trex();
                return false;
            }
            continue;
        }

        TensorLoc tl;
        tl.fmt = fmt;
        tl.rows = rows;
        tl.cols = cols;
        tl.dtype = info.value("dtype", "");

        auto schedule = [&](const std::string& fld) -> size_t {
            auto p = info.at(fld);
            size_t len = p[1].get<size_t>();
            size_t off = arena_cursor;
            arena_cursor = align256(arena_cursor + len);
            copies.push_back({ p[0].get<uint64_t>(), len, off });
            return off;
        };

        if (fmt == "df11_g128") {
            tl.p0 = reinterpret_cast<const uint8_t*>(schedule("plane_a"));
            tl.p1 = reinterpret_cast<const uint8_t*>(schedule("plane_e"));
            tl.p2 = reinterpret_cast<const uint8_t*>(schedule("emax"));
        } else if (fmt == "int8_row") {
            tl.p0 = reinterpret_cast<const uint8_t*>(schedule("q"));
            tl.p1 = reinterpret_cast<const uint8_t*>(schedule("scale"));
        } else if (fmt == "cptc16_dense") {
            tl.rate_id = info.at("rate_id").get<int>();
            tl.l_bits  = info.value("l_bits", 12);
            tl.p0 = reinterpret_cast<const uint8_t*>(schedule("tiles"));
            tl.p1 = reinterpret_cast<const uint8_t*>(schedule("su"));
            tl.p2 = reinterpret_cast<const uint8_t*>(schedule("sv"));
        } else {
            tl.p0 = reinterpret_cast<const uint8_t*>(schedule("data"));
        }
        locs.emplace(name, tl);
    }

    // Place each tensor in VRAM while it fits the budget, the rest in pinned RAM.
    std::sort(copies.begin(), copies.end(), [](const CopyItem& x, const CopyItem& y) {
        return x.arena_off < y.arena_off;
    });
    size_t vram_cursor = 0, host_cursor = 0;
    for (auto& c : copies) {
        c.in_vram = align256(vram_cursor + c.len) <= lo.vram_core_budget;
        size_t& cur = c.in_vram ? vram_cursor : host_cursor;
        c.dst_off = cur;
        cur = align256(cur + c.len);
    }
    vram_arena_bytes_ = vram_cursor;
    host_arena_bytes_ = host_cursor;
    if (vram_arena_bytes_) {
        cudaError_t ce = cudaMalloc(&d_non_experts_, vram_arena_bytes_);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[ncq] cudaMalloc(%.2f GiB) for non-experts failed: %s\n",
                vram_arena_bytes_ / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(ce));
            close_ne();
            close_trex();
            return false;
        }
    }
    if (host_arena_bytes_) {
        cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&h_non_experts_), host_arena_bytes_,
                                       cudaHostAllocMapped | cudaHostAllocPortable);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[ncq] Could not lock %.2f GB of system RAM for weights that do not fit in VRAM: %s\n",
                host_arena_bytes_ / 1e9, cudaGetErrorString(ce));
            close_ne();
            close_trex();
            return false;
        }
        std::printf("[ncq] VRAM is short: %.3f GB of the core stays in system RAM (slower)\n", host_arena_bytes_ / 1e9);
    }

    // Sort copies by file offset for optimal sequential HDD read
    std::sort(copies.begin(), copies.end(), [](const CopyItem& a, const CopyItem& b) {
        return a.file_off < b.file_off;
    });

    constexpr size_t STAGE_CAP = 64u << 20;
    uint8_t* h_stage = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_stage), STAGE_CAP, cudaHostAllocDefault) != cudaSuccess) {
        std::fprintf(stderr, "[ncq] cudaHostAlloc(64 MiB) staging failed\n");
        close_ne();
        close_trex();
        return false;
    }

    std::printf("[ncq] Loading non-expert core (%.3f GB VRAM + %.3f GB RAM tok_embeddings)...\n",
        vram_arena_bytes_ / 1e9, ram_tok_emb_bytes() / 1e9);
    std::fflush(stdout);

    for (const auto& c : copies) {
        size_t done = 0;
        while (done < c.len) {
            size_t chunk = std::min(c.len - done, STAGE_CAP);
            if (!os::read_at(h_ne, ne_base + c.file_off + done, h_stage, chunk)) {
                std::fprintf(stderr, "[ncq] Short read in %s at %llu\n",
                    ne_path.c_str(),
                    static_cast<unsigned long long>(ne_base + c.file_off + done));
                cudaFreeHost(h_stage);
                close_ne();
                close_trex();
                return false;
            }
            if (c.in_vram) {
                cudaMemcpy(d_non_experts_ + c.dst_off + done, h_stage, chunk, cudaMemcpyHostToDevice);
            } else {
                std::memcpy(h_non_experts_ + c.dst_off + done, h_stage, chunk);
            }
            done += chunk;
        }
    }
    cudaFreeHost(h_stage);
    close_ne();

    // Fix relative arena offsets -> real device pointers (pinned RAM is device-addressable)
    std::unordered_map<size_t, const uint8_t*> placed;
    for (const auto& c : copies) {
        placed[c.arena_off] = (c.in_vram ? d_non_experts_ : h_non_experts_) + c.dst_off;
    }
    auto resolve = [&](const uint8_t*& p) { p = placed.at(reinterpret_cast<size_t>(p)); };
    for (auto& kv : locs) {
        auto& tl = kv.second;
        resolve(tl.p0);
        if (tl.fmt == "df11_g128" || tl.fmt == "cptc16_dense") {
            resolve(tl.p1);
            resolve(tl.p2);
        } else if (tl.fmt == "int8_row") {
            resolve(tl.p1);
        }
    }

    // Bind structured block weights
    bw_.resize(blocks_.size());
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const auto& b = blocks_[bi];
        auto& w = bw_[bi];
        std::string mp = "layers." + std::to_string(b.mixer_sublayer);
        w.attn_read_logit  = as_raw(locs, mp + ".attention_connection.reader.read_logit");
        w.attn_norm        = as_raw(locs, mp + ".attention_norm.weight");
        w.attn_write_logit = as_raw(locs, mp + ".attention_connection.writer.write_logit");
        w.attn_ret_logit   = as_raw(locs, mp + ".attention_connection.writer.discount.retention_logit");

        std::string ap = mp + ".attention";
        if (!b.is_dsa) {
            w.gdp_wq      = as_linear(locs, ap + ".wq.weight");
            w.gdp_wk      = as_linear(locs, ap + ".wk.weight");
            w.gdp_wv      = as_linear(locs, ap + ".wv.weight");
            w.gdp_wo_gate = as_linear(locs, ap + ".wo_gate.weight");
            w.gdp_w_decay = as_df11(locs, ap + ".w_decay.weight");
            w.gdp_w_beta  = as_df11(locs, ap + ".w_beta.weight");
            w.gdp_wo      = as_linear(locs, ap + ".wo.weight");
            w.gdp_q_conv  = as_raw(locs, ap + ".q_conv1d.weight");
            w.gdp_k_conv  = as_raw(locs, ap + ".k_conv1d.weight");
            w.gdp_v_conv  = as_raw(locs, ap + ".v_conv1d.weight");
            w.gdp_A_log   = as_raw(locs, ap + ".decay.A_log");
            w.gdp_dt_bias = as_raw(locs, ap + ".decay.dt_bias");
            w.gdp_o_norm  = as_raw(locs, ap + ".o_norm.weight");
            if (!w.gdp_wq.valid() || !w.gdp_wo.valid() || !w.gdp_q_conv.valid()) {
                std::fprintf(stderr, "[ncq] Missing GDP weights at sl=%d\n", b.mixer_sublayer);
                return false;
            }
        } else {
            w.dsa_wq = as_linear(locs, ap + ".wq.weight");
            w.dsa_wk = as_linear(locs, ap + ".wk.weight");
            w.dsa_wv = as_linear(locs, ap + ".wv.weight");
            w.dsa_wo = as_linear(locs, ap + ".wo.weight");
            std::string ip = ap + ".indexer";
            w.dsa_idx_q_in_norm_w  = as_raw(locs, ip + ".q_input_norm.weight");
            w.dsa_idx_q_in_norm_b  = as_raw(locs, ip + ".q_input_norm.bias");
            w.dsa_idx_wq_b         = as_i8(locs, ip + ".wq_b.weight");
            w.dsa_idx_wk           = as_raw(locs, ip + ".wk.weight");
            w.dsa_idx_weights_proj = as_raw(locs, ip + ".weights_proj.weight");
            w.dsa_idx_k_norm_w     = as_raw(locs, ip + ".k_norm.weight");
            w.dsa_idx_k_norm_b     = as_raw(locs, ip + ".k_norm.bias");
            if (!w.dsa_wq.valid() || !w.dsa_wo.valid() || !w.dsa_idx_wq_b.valid()) {
                std::fprintf(stderr, "[ncq] Missing DSA weights at sl=%d\n", b.mixer_sublayer);
                return false;
            }
        }

        if (b.ffn_type != 0) {
            std::string fp = "layers." + std::to_string(b.ffn_sublayer);
            w.ffn_read_logit  = as_raw(locs, fp + ".ffn_connection.reader.read_logit");
            w.ffn_norm        = as_raw(locs, fp + ".ffn_norm.weight");
            w.ffn_write_logit = as_raw(locs, fp + ".ffn_connection.writer.write_logit");
            w.ffn_ret_logit   = as_raw(locs, fp + ".ffn_connection.writer.discount.retention_logit");
            if (b.ffn_type == 1) {
                w.dense_w1 = as_linear(locs, fp + ".ffn.ffn.w1.weight");
                w.dense_w2 = as_linear(locs, fp + ".ffn.ffn.w2.weight");
                if (!w.dense_w1.valid() || !w.dense_w2.valid()) {
                    std::fprintf(stderr, "[ncq] Missing dense FFN at sl=%d\n", b.ffn_sublayer);
                    return false;
                }
            } else {
                w.shortcut_read_logit = as_raw(locs, fp + ".shortcut_moe_reader.read_logit");
                w.shortcut_pre_norm   = as_raw(locs, fp + ".shortcut_moe_pre_norm.weight");
                w.sh_w1               = as_linear(locs, fp + ".shared_experts.w1.weight");
                w.sh_w2               = as_linear(locs, fp + ".shared_experts.w2.weight");
                w.router_gate         = as_df11(locs, fp + ".gate.weight");
                w.router_biases       = as_raw(locs, fp + ".router_biases");
                w.routed_down         = as_linear(locs, fp + ".routed_expert_down_proj.weight");
                w.routed_norm         = as_raw(locs, fp + ".routed_expert_norm.weight");
                w.routed_up           = as_linear(locs, fp + ".routed_expert_up_proj.weight");
                if (!w.sh_w1.valid() || !w.router_gate.valid() || !w.routed_down.valid() || !w.routed_up.valid()) {
                    std::fprintf(stderr, "[ncq] Missing MoE glue weights at sl=%d\n", b.ffn_sublayer);
                    return false;
                }
            }
        }
    }

    readout_logit_ = as_raw(locs, "wide_residual_readout.read_logit");
    final_norm_    = as_raw(locs, "norm.weight");
    output_weight_ = as_linear(locs, "output.weight");
    if (!readout_logit_.valid() || !final_norm_.valid() || !output_weight_.valid()) {
        std::fprintf(stderr, "[ncq] Missing readout/output.weight tensors\n");
        return false;
    }

    // 3. Load all 28 MoE layers sequentially from HDD into contiguous host buffers
    //    (sequential read beats parallel seeks on mechanical HDD!)
    std::vector<int> moe_sls;
    for (const auto& b : blocks_) {
        if (b.ffn_type == 2) moe_sls.push_back(b.ffn_sublayer);
    }
    moe_layers_.resize(moe_sls.size());
    ram_moe_bytes_ = 0;
    max_slab_bytes_ = 0;
    pinned_moe_layers_ = 0;

    // Copying the experts into locked RAM is fastest, but needs that much free RAM
    // and commit. Otherwise map them from the model file and let Windows page them.
    uint64_t expert_total = 0;
    for (int sl : moe_sls) {
        if (single_trex) {
            auto it_m = trex_moe_map.find(sl);
            if (it_m != trex_moe_map.end()) expert_total += it_m->second.length;
        } else {
            char n[64];
            std::snprintf(n, sizeof(n), "moe_layer_%02d.trex", sl);
            std::error_code ec;
            auto sz = fs::file_size(fs::path(model_path) / n, ec);
            if (ec) {
                std::snprintf(n, sizeof(n), "moe_layer_%02d.ncq", sl);
                sz = fs::file_size(fs::path(model_path) / n, ec);
            }
            if (!ec) expert_total += sz;
        }
    }
    const os::MemoryStatus ms = os::memory_status();
    constexpr uint64_t GIB = 1ull << 30;
    bool map_experts = lo.host_mode == 1;
    if (lo.host_mode == 0) {
        map_experts = ms.available_ram < expert_total + 4 * GIB || ms.available_commit < expert_total + 6 * GIB;
    }
    mapped_moe_layers_ = 0;
    if (map_experts) {
        std::printf("[ncq] Mapping %zu MoE layers (%.1f GB) from the model file; free RAM %.1f GB, free commit %.1f GB\n",
            moe_sls.size(), expert_total / 1e9, ms.available_ram / 1e9, ms.available_commit / 1e9);
        if (ms.available_ram < expert_total) {
            std::printf("[ncq] Experts do not all fit in free RAM: tokens will wait on disk reads "
                        "(keep the model on an SSD, or free some RAM)\n");
        }
    } else {
        std::printf("[ncq] Loading %zu MoE layers into host RAM...\n", moe_sls.size());
    }
    std::fflush(stdout);

    auto t_moe = std::chrono::steady_clock::now();
    std::thread pin_thread;
    auto join_pin = [&]() {
        if (pin_thread.joinable()) pin_thread.join();
    };
    std::atomic<int> pinned_atomic{0};

    for (size_t mi = 0; mi < moe_sls.size(); ++mi) {
        int sl = moe_sls[mi];
        char fname[64];
        os::File hf = os::NO_FILE;
        uint64_t data_base = 0;
        size_t payload_bytes = 0;
        nlohmann::json jh;

        if (single_trex) {
            std::snprintf(fname, sizeof(fname), "moe_layer_%02d (in .trex)", sl);
            auto it_m = trex_moe_map.find(sl);
            if (it_m == trex_moe_map.end()) {
                join_pin();
                close_trex();
                std::fprintf(stderr, "[t-rex] Missing MoE layer sl=%d in container\n", sl);
                return false;
            }
            hf = h_trex;
            data_base = it_m->second.offset;
            payload_bytes = static_cast<size_t>(it_m->second.length);
            jh = it_m->second.header;
        } else {
            std::snprintf(fname, sizeof(fname), "moe_layer_%02d.trex", sl);
            std::string path = (fs::path(model_path) / fname).string();
            if (!fs::exists(path)) {
                std::snprintf(fname, sizeof(fname), "moe_layer_%02d.ncq", sl);
                path = (fs::path(model_path) / fname).string();
            }

            hf = os::open_read(path);
            if (hf == os::NO_FILE) {
                join_pin();
                std::fprintf(stderr, "[ncq] Failed to open %s\n", path.c_str());
                return false;
            }
            uint64_t file_size = 0;
            if (!os::file_size(hf, file_size)) {
                join_pin();
                os::close_file(hf);
                return false;
            }

            uint64_t hlen = 0;
            if (!os::read_at(hf, 0, reinterpret_cast<uint8_t*>(&hlen), 8)) {
                join_pin();
                os::close_file(hf);
                return false;
            }
            std::string hdr_str(hlen, '\0');
            if (!os::read_at(hf, 8, reinterpret_cast<uint8_t*>(hdr_str.data()), hlen)) {
                join_pin();
                os::close_file(hf);
                return false;
            }
            data_base = 8 + hlen;
            payload_bytes = static_cast<size_t>(file_size - data_base);
            jh = nlohmann::json::parse(hdr_str);
        }
        auto close_mf = [&]() {
            if (!single_trex && hf != os::NO_FILE) {
                os::close_file(hf);
                hf = os::NO_FILE;
            }
        };

        auto& ml = moe_layers_[mi];
        ml.sublayer = sl;
        const std::string fmt = jh.value("format", "");
        ml.is_v2 = (fmt == "NCQ-v2-CPTC16" || fmt == "T-REX-CPTC16" || fmt == "TREX-v2-CPTC16" || fmt == "t-rex" || fmt == "t-rex-cptc16");
        ml.experts.resize(params_.num_experts);

        // Verify contiguous on-disk layout directly inside payload_bytes (ZERO per-blob copies!)
        size_t layer_max_slab = 0;
        const auto& je = jh.at("experts");
        for (int e = 0; e < params_.num_experts; ++e) {
            auto& em = ml.experts[e];
            if (ml.is_v2) {
                const auto& ei = je.at(e);
                em.w1_rid   = static_cast<uint8_t>(ei.at("w1_rid").get<int>());
                em.w2_rid   = static_cast<uint8_t>(ei.at("w2_rid").get<int>());
                uint8_t lb  = static_cast<uint8_t>(ei.at("l_bits").get<int>());
                em.w1_lbits = lb;
                em.w2_lbits = lb;
                em.w1_seed  = 0u;
                em.init_priority = 0.5f * static_cast<float>(em.w1_rid + em.w2_rid) + (lb == 14 ? 0.25f : 0.0f);

                em.slab_off      = ei.at("slab_off").get<uint64_t>();
                em.slab_bytes    = ei.at("slab_bytes").get<uint32_t>();
                em.off_w1_soa    = ei.at("w1_tiles").at(0).get<uint32_t>();
                em.off_w1_alpha  = ei.at("w1_su").at(0).get<uint32_t>();
                em.off_w1_sv     = ei.at("w1_sv").at(0).get<uint32_t>();
                em.off_w2_soa    = ei.at("w2_tiles").at(0).get<uint32_t>();
                em.off_w2_shifts = ei.at("w2_su").at(0).get<uint32_t>();
                em.off_w2_alpha  = ei.at("w2_sv").at(0).get<uint32_t>();
                if (em.slab_off + em.slab_bytes > payload_bytes || (em.slab_off & 15u) != 0) {
                    join_pin();
                    std::fprintf(stderr, "[ncq] Unexpected v2 layout in %s e=%d\n", fname, e);
                    close_mf();
                    close_trex();
                    return false;
                }
            } else {
                const auto& ei = je.at(std::to_string(e));
                em.w1_rid   = static_cast<uint8_t>(ei.at("w1_rid").get<int>());
                em.w1_lbits = static_cast<uint8_t>(ei.at("w1_lbits").get<int>());
                em.w2_rid   = static_cast<uint8_t>(ei.at("w2_rid").get<int>());
                em.w2_lbits = static_cast<uint8_t>(ei.at("w2_lbits").get<int>());
                em.w1_seed  = ei.at("w1_seed").get<uint32_t>();
                em.init_priority = 0.5f * static_cast<float>(em.w1_rid + em.w2_rid);

                const auto& p_w1s = ei.at("w1_soa");
                const auto& p_w1a = ei.at("w1_alpha");
                const auto& p_w2s = ei.at("w2_soa");
                const auto& p_w2h = ei.at("w2_shifts");
                const auto& p_w2a = ei.at("w2_alpha");

                const uint64_t s_off = p_w1s[0].get<uint64_t>();
                const uint64_t e_end = p_w2a[0].get<uint64_t>() + p_w2a[1].get<uint64_t>();
                em.slab_off      = s_off;
                em.off_w1_soa    = 0u;
                em.off_w1_alpha  = static_cast<uint32_t>(p_w1a[0].get<uint64_t>() - s_off);
                em.off_w2_soa    = static_cast<uint32_t>(p_w2s[0].get<uint64_t>() - s_off);
                em.off_w2_shifts = static_cast<uint32_t>(p_w2h[0].get<uint64_t>() - s_off);
                em.off_w2_alpha  = static_cast<uint32_t>(p_w2a[0].get<uint64_t>() - s_off);
                em.slab_bytes    = static_cast<uint32_t>(e_end - s_off);
                if (em.slab_off + em.slab_bytes > payload_bytes ||
                    (em.slab_off & 7u) != 0 || (em.off_w1_alpha & 7u) != 0 || (em.off_w2_alpha & 7u) != 0) {
                    join_pin();
                    std::fprintf(stderr, "[ncq] Unexpected non-contiguous layout in %s e=%d\n", fname, e);
                    close_mf();
                    close_trex();
                    return false;
                }
            }
            layer_max_slab = std::max(layer_max_slab, static_cast<size_t>(em.slab_bytes));
        }

        ml.total_bytes = payload_bytes;
        ml.max_slab_bytes = layer_max_slab;
        if (!map_experts) {
            ml.data = os::alloc_pages(payload_bytes);
            if (!ml.data) {
                std::printf("[ncq] Ran out of memory at layer sl=%d; mapping the remaining layers from the file\n", sl);
                map_experts = true;
            }
        }
        if (map_experts) {
            ml.data = os::map_region(hf, data_base, payload_bytes, &ml.view_base, &ml.view_len);
            close_mf();
            if (!ml.data) {
                join_pin();
                std::fprintf(stderr, "[ncq] Could not map %s (%zu bytes, system error %lu)\n",
                    fname, payload_bytes, os::last_error());
                close_trex();
                return false;
            }
            mapped_moe_layers_++;
            // Read ahead sequentially while everything still fits in free RAM.
            if (ms.available_ram > expert_total + 4 * GIB) {
                os::prefetch(ml.data, payload_bytes);
            }
        } else {
            // ONE single bulk sequential read per MoE layer!
            if (!os::read_at(hf, data_base, ml.data, payload_bytes)) {
                join_pin();
                std::fprintf(stderr, "[ncq] Bulk read failed on %s (%zu bytes)\n", fname, payload_bytes);
                close_mf();
                close_trex();
                return false;
            }
            close_mf();

            // Overlap cudaHostRegister on background thread while main thread reads next layer!
            join_pin();
            pin_thread = std::thread([&ml, &pinned_atomic]() {
                if (cudaHostRegister(ml.data, ml.total_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    ml.pinned = true;
                    pinned_atomic.fetch_add(1, std::memory_order_relaxed);
                } else {
                    (void)cudaGetLastError();
                    ml.pinned = false;
                }
            });
        }

        ram_moe_bytes_ += ml.total_bytes;
        max_slab_bytes_ = std::max(max_slab_bytes_, layer_max_slab);

        if ((mi + 1) % 7 == 0 || mi + 1 == moe_sls.size()) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_moe).count();
            std::printf("[ncq]   loaded %zu/%zu MoE layers (%.2f GB RAM, %d pinned, %.1fs)\n",
                mi + 1, moe_sls.size(), ram_moe_bytes_ / 1e9, pinned_atomic.load(std::memory_order_relaxed), dt);
            std::fflush(stdout);
        }
    }
    join_pin();
    close_trex();
    pinned_moe_layers_ = pinned_atomic.load(std::memory_order_relaxed);

    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ncq] Model loaded in %.1fs | VRAM core=%.3f GB | RAM emb=%.3f GB | RAM MoE=%.3f GB (%d/%zu pinned) | max_slab=%.2f MiB\n",
        tot_s, vram_arena_bytes_ / 1e9, ram_tok_emb_bytes() / 1e9, ram_moe_bytes_ / 1e9,
        pinned_moe_layers_, moe_layers_.size(), max_slab_bytes_ / (1024.0 * 1024.0));
    return true;
}

} // namespace trex
