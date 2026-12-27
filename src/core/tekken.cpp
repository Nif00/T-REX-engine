#include "core/tekken.hpp"
#include "third_party/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <limits>

namespace trex {
namespace {

static std::string base64_decode(const std::string& in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = T[c];
        if (d < 0) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

struct Utf8Cp {
    uint32_t cp;
    size_t   pos;
    size_t   len;
};

static inline std::vector<Utf8Cp> decode_utf8(const std::string& s) {
    std::vector<Utf8Cp> out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07u) << 18) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            cp = c;
            len = 1;
        }
        out.push_back({ cp, i, len });
        i += len;
    }
    return out;
}

static inline bool is_space_cp(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

static inline bool is_nl_cp(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

static inline bool is_digit_cp(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    // Common Unicode decimal digits
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

static inline bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) ||
           (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) ||
           (cp >= 0x20D0 && cp <= 0x20FF) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}

static inline bool is_upper_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return true;
    if (cp >= 0x0100 && cp <= 0x017E && (cp & 1) == 0) return true;
    if (cp >= 0x0391 && cp <= 0x03AB && cp != 0x03A2) return true;
    if (cp >= 0x0400 && cp <= 0x042F) return true;
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;
    return false;
}

static inline bool is_lower_cp(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if ((cp >= 0x00DF && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return true;
    if (cp >= 0x0101 && cp <= 0x017F && (cp & 1) == 1) return true;
    if (cp >= 0x03B1 && cp <= 0x03CE) return true;
    if (cp >= 0x0430 && cp <= 0x045F) return true;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    return false;
}

static inline bool is_other_letter_cp(uint32_t cp) {
    return (cp >= 0x0180 && cp <= 0x024F) ||
           (cp >= 0x05D0 && cp <= 0x05EA) ||
           (cp >= 0x0620 && cp <= 0x064A) ||
           (cp >= 0x0904 && cp <= 0x0939) ||
           (cp >= 0x0E01 && cp <= 0x0E30) ||
           (cp >= 0x3041 && cp <= 0x30FA) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0xAC00 && cp <= 0xD7AF);
}

static inline bool is_letter_cp(uint32_t cp) {
    return is_upper_cp(cp) || is_lower_cp(cp) || is_other_letter_cp(cp);
}

static inline bool is_word_lower_or_other(uint32_t cp) {
    return is_lower_cp(cp) || is_other_letter_cp(cp) || is_mark_cp(cp);
}

static inline bool is_word_upper_or_other(uint32_t cp) {
    return is_upper_cp(cp) || is_other_letter_cp(cp) || is_mark_cp(cp);
}

static inline bool is_punct_body_cp(uint32_t cp) {
    return !is_space_cp(cp) && !is_letter_cp(cp) && !is_digit_cp(cp);
}

} // namespace

bool TekkenTokenizer::load(const std::string& tekken_json_path) {
    std::ifstream f(tekken_json_path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[tekken] Failed to open %s\n", tekken_json_path.c_str());
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        std::fprintf(stderr, "[tekken] Empty file %s\n", tekken_json_path.c_str());
        return false;
    }
    std::string buf(static_cast<size_t>(sz), '\0');
    f.seekg(0, std::ios::beg);
    if (!f.read(buf.data(), sz)) {
        std::fprintf(stderr, "[tekken] Failed reading %s\n", tekken_json_path.c_str());
        return false;
    }
    return load_from_memory(buf.data(), buf.size());
}

bool TekkenTokenizer::load_from_memory(const char* data, size_t len) {
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(data, data + len);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tekken] JSON parse error: %s\n", e.what());
        return false;
    }

    const auto& cfg = j.at("config");
    vocab_size_ = cfg.value("num_vocab_tokens", cfg.value("default_vocab_size", 262144));
    num_special_ = cfg.value("default_num_special_tokens", 1000);

    id_to_bytes_.assign(vocab_size_, std::string());
    special_tokens_.clear();

    if (j.contains("special_tokens") && j["special_tokens"].is_array()) {
        for (const auto& st : j["special_tokens"]) {
            int32_t rank = st.at("rank").get<int32_t>();
            std::string str = st.at("token_str").get<std::string>();
            if (rank >= 0 && rank < vocab_size_) {
                id_to_bytes_[rank] = str;
            }
            if (str == "<s>") bos_id_ = rank;
            else if (str == "</s>") eos_id_ = rank;
            else if (str == "[INST]") inst_start_id_ = rank;
            else if (str == "[/INST]") inst_end_id_ = rank;
            else if (str == "[SYSTEM_PROMPT]") sys_start_id_ = rank;
            else if (str == "[/SYSTEM_PROMPT]") sys_end_id_ = rank;
            else if (str == "[THINK]") think_start_id_ = rank;
            else if (str == "[/THINK]") think_end_id_ = rank;

            if (!str.empty() && str.rfind("<SPECIAL_", 0) != 0) {
                special_tokens_.emplace_back(str, rank);
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    const auto& vocab = j.at("vocab");
    bytes_to_rank_.clear();
    bytes_to_rank_.reserve(vocab.size() * 2);
    for (const auto& entry : vocab) {
        int32_t rank = entry.at("rank").get<int32_t>();
        int32_t id = num_special_ + rank;
        if (id >= vocab_size_) continue;
        std::string raw = base64_decode(entry.at("token_bytes").get<std::string>());
        id_to_bytes_[id] = raw;
        if (bytes_to_rank_.find(raw) == bytes_to_rank_.end()) {
            bytes_to_rank_.emplace(std::move(raw), rank);
        }
    }

    return true;
}

void TekkenTokenizer::encode_piece_bpe(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    // Fast path: whole piece is in vocab
    auto it_all = bytes_to_rank_.find(piece);
    if (it_all != bytes_to_rank_.end()) {
        out.push_back(num_special_ + it_all->second);
        return;
    }

    // Standard tiktoken byte-BPE merges: parts holds boundary offsets [0, ..., piece.size()]
    std::vector<size_t> parts;
    parts.reserve(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) parts.push_back(i);

    auto get_rank = [&](size_t i, size_t span_end) -> int32_t {
        std::string_view sv(piece.data() + parts[i], parts[span_end] - parts[i]);
        auto it = bytes_to_rank_.find(std::string(sv));
        return (it != bytes_to_rank_.end()) ? it->second : std::numeric_limits<int32_t>::max();
    };

    while (parts.size() > 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            int32_t r = get_rank(i, i + 2);
            if (r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) break;
        parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        std::string sub = piece.substr(parts[i], parts[i + 1] - parts[i]);
        auto it = bytes_to_rank_.find(sub);
        if (it != bytes_to_rank_.end()) {
            out.push_back(num_special_ + it->second);
        } else {
            // Fallback single-byte ranks (bytes 0..255 are always rank == byte in Tekken)
            for (unsigned char b : sub) {
                std::string sb(1, static_cast<char>(b));
                auto itb = bytes_to_rank_.find(sb);
                out.push_back(itb != bytes_to_rank_.end() ? (num_special_ + itb->second) : static_cast<int32_t>(b));
            }
        }
    }
}

void TekkenTokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    const auto cps = decode_utf8(text);
    const size_t n = cps.size();
    size_t i = 0;

    auto emit = [&](size_t a, size_t b) {
        if (b <= a) return;
        size_t ba = cps[a].pos;
        size_t bb = (b < n) ? cps[b].pos : text.size();
        encode_piece_bpe(text.substr(ba, bb - ba), out);
    };

    while (i < n) {
        // Branch 1 & 2: [^\r\n\p{L}\p{N}]? (upper/other)* (lower/other)+  OR  (upper/other)+ (lower/other)*
        auto match_word = [&](size_t start) -> size_t {
            size_t j = start;
            bool has_prefix = false;
            if (j < n && !is_nl_cp(cps[j].cp) && !is_letter_cp(cps[j].cp) && !is_digit_cp(cps[j].cp)) {
                has_prefix = true;
                j++;
            }
            // Note: In Python regex alternation, branch 1 tries first:
            //   [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
            // To match greedily with backtracking for U* L+, scan maximal U*L* first:
            size_t k = j;
            while (k < n && (is_word_upper_or_other(cps[k].cp) || is_word_lower_or_other(cps[k].cp))) k++;
            if (k == j) return 0; // no letters matched

            // Check branch 1: must end in L+ preceded by U*
            size_t b1 = 0;
            {
                // Find longest run of U from j
                size_t u_end = j;
                while (u_end < k && is_word_upper_or_other(cps[u_end].cp)) u_end++;
                // Check if we can split at some p in [j..u_end] such that [p..k) are all L+
                size_t l_start = k;
                while (l_start > j && is_word_lower_or_other(cps[l_start - 1].cp)) l_start--;
                if (l_start < k && l_start <= u_end) {
                    b1 = k;
                } else {
                    // Find longest prefix matching U* L+
                    for (size_t e = k; e > j; --e) {
                        if (!is_word_lower_or_other(cps[e - 1].cp)) continue;
                        size_t ls = e;
                        while (ls > j && is_word_lower_or_other(cps[ls - 1].cp)) ls--;
                        bool u_ok = true;
                        for (size_t t = j; t < ls; ++t) {
                            if (!is_word_upper_or_other(cps[t].cp)) { u_ok = false; break; }
                        }
                        if (u_ok) { b1 = e; break; }
                    }
                }
            }
            if (b1 > j) return b1;

            // Check branch 2: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
            size_t u_end = j;
            while (u_end < n && is_word_upper_or_other(cps[u_end].cp)) u_end++;
            if (u_end > j) {
                size_t l_end = u_end;
                while (l_end < n && is_word_lower_or_other(cps[l_end].cp)) l_end++;
                return l_end;
            }
            return has_prefix ? 0 : 0;
        };

        size_t w_end = match_word(i);
        if (w_end > i) {
            emit(i, w_end);
            i = w_end;
            continue;
        }

        // Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        if (is_digit_cp(cps[i].cp)) {
            size_t d_end = i;
            while (d_end < n && is_digit_cp(cps[d_end].cp)) d_end++;
            size_t d_len = d_end - i;
            size_t rem = d_len % 3;
            size_t step = (rem == 0) ? 3 : rem;
            emit(i, i + step);
            i += step;
            continue;
        }

        // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t j = i;
            if (j < n && cps[j].cp == ' ') j++;
            if (j < n && is_punct_body_cp(cps[j].cp)) {
                while (j < n && is_punct_body_cp(cps[j].cp)) j++;
                while (j < n && (is_nl_cp(cps[j].cp) || cps[j].cp == '/')) j++;
                emit(i, j);
                i = j;
                continue;
            }
        }

        // Branch 6: \s*[\r\n]+
        if (is_space_cp(cps[i].cp)) {
            size_t j = i;
            size_t last_nl = std::numeric_limits<size_t>::max();
            while (j < n && is_space_cp(cps[j].cp)) {
                if (is_nl_cp(cps[j].cp)) last_nl = j;
                j++;
            }
            if (last_nl != std::numeric_limits<size_t>::max()) {
                emit(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            // Branch 7: \s+(?!\S)  (all spaces except the last one before a non-space)
            if (j < n && j - i > 1) {
                emit(i, j - 1);
                i = j - 1;
                continue;
            }
            // Branch 8: \s+
            emit(i, j);
            i = j;
            continue;
        }

        // Safety fallback: emit single codepoint
        emit(i, i + 1);
        i++;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);

    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& sp : special_tokens_) {
            size_t found = text.find(sp.first, pos);
            if (found != std::string::npos) {
                if (found < best_pos || (found == best_pos && sp.first.size() > best_len)) {
                    best_pos = found;
                    best_len = sp.first.size();
                    best_id = sp.second;
                }
            }
        }
        if (best_pos == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }

    if (add_eos) out.push_back(eos_id_);
    return out;
}

std::string TekkenTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || id >= vocab_size_) return {};
    if (skip_special && id < num_special_) return {};
    return id_to_bytes_[id];
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id, skip_special);
    }
    return out;
}

} // namespace trex
