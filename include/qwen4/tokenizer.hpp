#pragma once

#include "qwen4/gguf.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4 {

class Tokenizer {
public:
    static Tokenizer from_gguf(const GgufArchive& archive);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    size_t vocab_size() const { return tokens_.size(); }
    int32_t bos_token_id() const { return bos_id_; }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t pad_token_id() const { return pad_id_; }
    const std::string& pre_type() const { return pre_; }
    bool ignore_merges() const { return ignore_merges_; }

private:
    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
            const size_t h1 = std::hash<std::string>{}(p.first);
            const size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 * 0x9e3779b97f4a7c15ull + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
        }
    };

    std::vector<std::string> tokens_;
    std::vector<int64_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merges_;

    struct SpecialEntry {
        std::string text;
        int32_t id = -1;
        int32_t type = 0; // 3 = control, 4 = user_defined
    };
    std::vector<SpecialEntry> specials_sorted_; // longest first

    std::string pre_ = "qwen4";
    bool ignore_merges_ = true;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;

    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    std::vector<std::string> pretokenize_qwen35(const std::string& text) const;
    void encode_plain(const std::string& text, std::vector<int32_t>& out) const;
    std::vector<std::string> bpe(const std::string& piece_utf8) const;
};

} // namespace qwen4
