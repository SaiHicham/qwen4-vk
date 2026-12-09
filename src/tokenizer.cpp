#include "qwen4/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace qwen4 {
namespace {

void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct Utf8Cp {
    uint32_t cp = 0;
    size_t next = 0;
};

Utf8Cp decode_utf8_at(const std::string& s, size_t i) {
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    if (b0 < 0x80u) return {b0, i + 1};
    if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
        return {cp, i + 2};
    }
    if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
        return {cp, i + 3};
    }
    if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
        return {cp, i + 4};
    }
    return {b0, i + 1};
}

bool is_whitespace(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return false;
}

bool is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
    if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u)) return true;
    if ((cp >= 0x2070u && cp <= 0x2079u) || (cp >= 0x2080u && cp <= 0x2089u)) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
    return false;
}

bool is_mark(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

bool is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    if (is_whitespace(cp) || is_number(cp) || is_mark(cp)) return false;
    if ((cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u) ||
        (cp >= 0x0250u && cp <= 0x02FFu) ||
        (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x0530u && cp <= 0x08FFu) ||
        (cp >= 0x0900u && cp <= 0x1CFFu) ||
        (cp >= 0x1E00u && cp <= 0x1FFFu) ||
        (cp >= 0x2C00u && cp <= 0x2DFFu) ||
        (cp >= 0x3040u && cp <= 0x30FFu) ||
        (cp >= 0x3400u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0x20000u && cp <= 0x2FA1Fu)) {
        return true;
    }
    return false;
}

bool is_letter_or_mark(uint32_t cp) {
    return is_letter(cp) || is_mark(cp);
}

bool match_contraction(const std::string& s, size_t i, size_t& end_out) {
    if (i >= s.size() || s[i] != '\'') return false;
    if (i + 1 >= s.size()) return false;
    const char c1 = s[i + 1];
    if (c1 == 's' || c1 == 'S' || c1 == 't' || c1 == 'T' || c1 == 'm' || c1 == 'M' || c1 == 'd' || c1 == 'D') {
        end_out = i + 2;
        return true;
    }
    if (i + 2 < s.size()) {
        const char c2 = s[i + 2];
        if ((c1 == 'r' || c1 == 'R') && (c2 == 'e' || c2 == 'E')) { end_out = i + 3; return true; }
        if ((c1 == 'v' || c1 == 'V') && (c2 == 'e' || c2 == 'E')) { end_out = i + 3; return true; }
        if ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L')) { end_out = i + 3; return true; }
    }
    return false;
}

} // namespace

Tokenizer Tokenizer::from_gguf(const GgufArchive& archive) {
    const auto* tokens_ptr = archive.get_str_array("tokenizer.ggml.tokens");
    const auto* merges_ptr = archive.get_str_array("tokenizer.ggml.merges");
    if (!tokens_ptr || !merges_ptr) {
        throw std::runtime_error("GGUF is missing tokenizer.ggml.tokens or tokenizer.ggml.merges");
    }

    Tokenizer tk;
    tk.tokens_ = *tokens_ptr;
    if (auto tt = archive.get_i64_list("tokenizer.ggml.token_type")) {
        tk.token_types_ = std::move(*tt);
    }
    tk.pre_ = archive.get_str("tokenizer.ggml.pre").value_or("qwen4");
    tk.ignore_merges_ = (tk.pre_ == "qwen4" || tk.pre_ == "o200k" || tk.pre_ == "o200k_base" || tk.pre_ == "gpt-4o");

    if (auto bos = archive.get_i64("tokenizer.ggml.bos_token_id")) tk.bos_id_ = static_cast<int32_t>(*bos);
    if (auto eos = archive.get_i64("tokenizer.ggml.eos_token_id")) tk.eos_id_ = static_cast<int32_t>(*eos);
    if (auto pad = archive.get_i64("tokenizer.ggml.padding_token_id")) tk.pad_id_ = static_cast<int32_t>(*pad);

    // Build GPT-2 byte <-> unicode bijection
    bool direct[256] = {};
    for (int b = 0x21; b <= 0x7E; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    uint32_t shift_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : shift_cp++;
        std::string u8;
        append_utf8(cp, u8);
        tk.byte_to_utf8_[b] = std::move(u8);
        tk.unicode_to_byte_[cp] = static_cast<uint8_t>(b);
    }

    tk.token_to_id_.reserve(tk.tokens_.size());
    for (size_t i = 0; i < tk.tokens_.size(); ++i) {
        tk.token_to_id_.emplace(tk.tokens_[i], static_cast<int32_t>(i));
    }

    tk.merges_.reserve(merges_ptr->size());
    for (size_t rank = 0; rank < merges_ptr->size(); ++rank) {
        const std::string& m = (*merges_ptr)[rank];
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        tk.merges_.emplace(std::make_pair(m.substr(0, sp), m.substr(sp + 1)), static_cast<int32_t>(rank));
    }

    if (tk.token_types_.size() == tk.tokens_.size()) {
        for (size_t i = 0; i < tk.tokens_.size(); ++i) {
            const int64_t ty = tk.token_types_[i];
            if ((ty == 3 || ty == 4) && !tk.tokens_[i].empty()) {
                tk.specials_sorted_.push_back(
                    SpecialEntry{tk.tokens_[i], static_cast<int32_t>(i), static_cast<int32_t>(ty)});
            }
        }
        std::sort(tk.specials_sorted_.begin(), tk.specials_sorted_.end(),
                  [](const SpecialEntry& a, const SpecialEntry& b) {
                      if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                      return a.id < b.id;
                  });
    }

    return tk;
}

std::vector<std::string> Tokenizer::pretokenize_qwen35(const std::string& text) const {
    // Implements QWEN35_PATTERN:
    //   1) (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    //   2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    //   3) \p{N}
    //   4)  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    //   5) \s*[\r\n]+
    //   6) \s+(?!\S)
    //   7) \s+
    std::vector<std::string> pieces;
    size_t i = 0;
    const size_t n = text.size();

    while (i < n) {
        // Branch 1: English contractions
        size_t c_end = 0;
        if (match_contraction(text, i, c_end)) {
            pieces.push_back(text.substr(i, c_end - i));
            i = c_end;
            continue;
        }

        const Utf8Cp c0 = decode_utf8_at(text, i);

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark(c0.cp)) {
            size_t j = c0.next;
            while (j < n) {
                const Utf8Cp cj = decode_utf8_at(text, j);
                if (!is_letter_or_mark(cj.cp)) break;
                j = cj.next;
            }
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (!is_newline(c0.cp) && !is_letter(c0.cp) && !is_number(c0.cp) && c0.next < n) {
            const Utf8Cp c1 = decode_utf8_at(text, c0.next);
            if (is_letter_or_mark(c1.cp)) {
                size_t j = c1.next;
                while (j < n) {
                    const Utf8Cp cj = decode_utf8_at(text, j);
                    if (!is_letter_or_mark(cj.cp)) break;
                    j = cj.next;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // Branch 3: \p{N}
        if (is_number(c0.cp)) {
            pieces.push_back(text.substr(i, c0.next - i));
            i = c0.next;
            continue;
        }

        // Branch 4: " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        auto is_punct_or_sym = [](uint32_t cp) {
            return !is_whitespace(cp) && !is_letter_or_mark(cp) && !is_number(cp);
        };
        if (is_punct_or_sym(c0.cp)) {
            size_t j = c0.next;
            while (j < n) {
                const Utf8Cp cj = decode_utf8_at(text, j);
                if (!is_punct_or_sym(cj.cp)) break;
                j = cj.next;
            }
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (c0.cp == ' ' && c0.next < n) {
            const Utf8Cp c1 = decode_utf8_at(text, c0.next);
            if (is_punct_or_sym(c1.cp)) {
                size_t j = c1.next;
                while (j < n) {
                    const Utf8Cp cj = decode_utf8_at(text, j);
                    if (!is_punct_or_sym(cj.cp)) break;
                    j = cj.next;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (is_whitespace(c0.cp)) {
            size_t j = i;
            size_t last_nl_end = std::string::npos;
            size_t prev_end = i;
            while (j < n) {
                const Utf8Cp cj = decode_utf8_at(text, j);
                if (!is_whitespace(cj.cp)) break;
                if (is_newline(cj.cp)) last_nl_end = cj.next;
                prev_end = j;
                j = cj.next;
            }
            if (last_nl_end != std::string::npos) {
                pieces.push_back(text.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }
            // Branch 6 & 7: \s+(?!\S) or \s+
            if (j == n) {
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (prev_end > i) {
                pieces.push_back(text.substr(i, prev_end - i));
                i = prev_end;
            } else {
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
            continue;
        }

        // Fallback single codepoint
        pieces.push_back(text.substr(i, c0.next - i));
        i = c0.next;
    }

    return pieces;
}

std::vector<std::string> Tokenizer::bpe(const std::string& piece_utf8) const {
    std::vector<std::string> parts;
    parts.reserve(piece_utf8.size());
    for (size_t i = 0; i < piece_utf8.size();) {
        const Utf8Cp c = decode_utf8_at(piece_utf8, i);
        parts.push_back(piece_utf8.substr(i, c.next - i));
        i = c.next;
    }

    while (parts.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = std::string::npos;

        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            auto it = merges_.find({parts[i], parts[i + 1]});
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) break;
        parts[best_idx] += parts[best_idx + 1];
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }
    return parts;
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int32_t>& out) const {
    const auto pieces = pretokenize_qwen35(text);
    for (const auto& piece : pieces) {
        std::string mapped;
        mapped.reserve(piece.size() * 2);
        for (uint8_t b : piece) mapped += byte_to_utf8_[b];

        if (ignore_merges_) {
            auto it = token_to_id_.find(mapped);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
                continue;
            }
        }

        const auto merged = bpe(mapped);
        for (const auto& tok : merged) {
            auto it = token_to_id_.find(tok);
            if (it == token_to_id_.end()) {
                throw std::runtime_error("BPE produced unknown token: '" + tok + "'");
            }
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        size_t best_pos = std::string::npos;
        const SpecialEntry* best_entry = nullptr;

        // Scan earliest special token occurrence (ties broken by longest first via specials_sorted_).
        for (const auto& sp : specials_sorted_) {
            if (!parse_special && sp.type == 3) continue;
            const size_t found = text.find(sp.text, pos);
            if (found != std::string::npos) {
                if (found < best_pos || (found == best_pos && sp.text.size() > best_entry->text.size())) {
                    best_pos = found;
                    best_entry = &sp;
                }
            }
        }

        if (!best_entry) {
            encode_plain(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_plain(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_entry->id);
        pos = best_pos + best_entry->text.size();
    }

    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return "<unk>";
    const std::string& tok = tokens_[static_cast<size_t>(id)];
    if (id < static_cast<int32_t>(token_types_.size())) {
        const int64_t ty = token_types_[static_cast<size_t>(id)];
        if (ty == 3 || ty == 4) return tok;
    }

    std::string raw;
    raw.reserve(tok.size());
    for (size_t i = 0; i < tok.size();) {
        const Utf8Cp c = decode_utf8_at(tok, i);
        auto it = unicode_to_byte_.find(c.cp);
        if (it != unicode_to_byte_.end()) {
            raw.push_back(static_cast<char>(it->second));
        } else {
            raw.append(tok, i, c.next - i);
        }
        i = c.next;
    }
    return raw;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

} // namespace qwen4
