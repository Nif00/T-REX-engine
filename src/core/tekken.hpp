#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trex {

class TekkenTokenizer {
public:
    bool load(const std::string& tekken_json_path);
    bool load_from_memory(const char* data, size_t len);

    int32_t vocab_size() const { return vocab_size_; }
    int32_t num_special() const { return num_special_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t inst_start_id() const { return inst_start_id_; }
    int32_t inst_end_id() const { return inst_end_id_; }
    int32_t sys_start_id() const { return sys_start_id_; }
    int32_t sys_end_id() const { return sys_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }

    bool is_special(int32_t id) const { return id >= 0 && id < num_special_; }
    bool is_stop(int32_t id) const { return id == eos_id_; }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = true, bool add_eos = false) const;
    // Appends `text` as ordinary text: "[INST]" typed by a user stays characters.
    void encode_text(const std::string& text, std::vector<int32_t>& out) const { encode_ordinary(text, out); }
    // Id of a control token such as "[INST]", or -1.
    int32_t special_id(const char* name) const {
        for (const auto& sp : special_tokens_) if (sp.first == name) return sp.second;
        return -1;
    }

    std::string decode_token(int32_t id, bool skip_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

private:
    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;
    void encode_piece_bpe(const std::string& piece, std::vector<int32_t>& out) const;

    int32_t vocab_size_ = 262144;
    int32_t num_special_ = 1000;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    int32_t inst_start_id_ = 3;
    int32_t inst_end_id_ = 4;
    int32_t sys_start_id_ = 17;
    int32_t sys_end_id_ = 18;
    int32_t think_start_id_ = 34;
    int32_t think_end_id_ = 35;

    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> bytes_to_rank_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first
};

} // namespace trex
