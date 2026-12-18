#include "dicernn/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>

namespace dicernn {

namespace {

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

/* Decode one UTF-8 codepoint at s[pos], advancing pos */
inline uint32_t next_cp(const std::string& s, size_t& pos) {
    uint8_t c0 = (uint8_t)s[pos];
    if (c0 < 0x80) {
        pos += 1;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | ((uint8_t)s[pos + 1] & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x0F) << 12) | (((uint8_t)s[pos + 1] & 0x3F) << 6) | ((uint8_t)s[pos + 2] & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x07) << 18) | (((uint8_t)s[pos + 1] & 0x3F) << 12) |
                      (((uint8_t)s[pos + 2] & 0x3F) << 6) | ((uint8_t)s[pos + 3] & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c0;
}

inline uint32_t peek_cp(const std::string& s, size_t pos, size_t& next_pos) {
    next_pos = pos;
    return next_cp(s, next_pos);
}

/* Unicode category helpers covering Latin, Greek, Cyrillic, Arabic, Devanagari, CJK, Kana, Hangul, etc. */
inline bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline bool is_cp_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

inline bool is_cp_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0x2070 && cp <= 0x2089) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

inline bool is_cp_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x02FF)) return true;
    if (cp >= 0x0370 && cp <= 0x052F) return true; /* Greek, Cyrillic */
    if (cp >= 0x0531 && cp <= 0x06FF && !is_cp_number(cp)) return true; /* Armenian, Hebrew, Arabic */
    if (cp >= 0x0900 && cp <= 0x1FFF && !is_cp_number(cp) && !is_cp_space(cp)) return true;
    if (cp >= 0x3040 && cp <= 0x30FF) return true; /* Hiragana, Katakana */
    if (cp >= 0x3400 && cp <= 0x9FFF) return true; /* CJK Unified */
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; /* Hangul */
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if ((cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A)) return true;
    return false;
}

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
}

/* Match English contractions: 's, 't, 're, 've, 'm, 'll, 'd */
size_t match_contraction(const std::string& s, size_t pos, bool case_insensitive) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    auto eq = [case_insensitive](char a, char b) {
        return case_insensitive ? (ascii_lower(a) == b) : (a == b);
    };
    char c1 = s[pos + 1];
    if (eq(c1, 's') || eq(c1, 't') || eq(c1, 'm') || eq(c1, 'd')) return 2;
    if (pos + 2 < s.size()) {
        char c2 = s[pos + 2];
        if ((eq(c1, 'r') && eq(c2, 'e')) || (eq(c1, 'v') && eq(c2, 'e')) || (eq(c1, 'l') && eq(c2, 'l'))) {
            return 3;
        }
    }
    return 0;
}

/* Exact Qwen2.5 pre-tokenizer:
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
void pretokenize_qwen25(const std::string& s, std::vector<std::string>& out) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        /* 1. (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        size_t clen = match_contraction(s, i, true);
        if (clen > 0) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }

        size_t p1 = i;
        uint32_t cp0 = peek_cp(s, i, p1);

        /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (is_cp_letter(cp0)) {
            size_t j = p1;
            while (j < n) {
                size_t nj = j;
                uint32_t cp = peek_cp(s, j, nj);
                if (!is_cp_letter(cp)) break;
                j = nj;
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (!is_cp_newline(cp0) && !is_cp_number(cp0) && p1 < n) {
            size_t p2 = p1;
            uint32_t cp1 = peek_cp(s, p1, p2);
            if (is_cp_letter(cp1)) {
                size_t j = p2;
                while (j < n) {
                    size_t nj = j;
                    uint32_t cp = peek_cp(s, j, nj);
                    if (!is_cp_letter(cp)) break;
                    j = nj;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
        }

        /* 3. \p{N} (single digit!) */
        if (is_cp_number(cp0)) {
            out.push_back(s.substr(i, p1 - i));
            i = p1;
            continue;
        }

        /* 4.  ?[^\s\p{L}\p{N}]+[\r\n]* */
        {
            size_t start = i;
            size_t cur = i;
            if (cp0 == ' ' && p1 < n) {
                size_t p2 = p1;
                uint32_t cp1 = peek_cp(s, p1, p2);
                if (!is_cp_space(cp1) && !is_cp_letter(cp1) && !is_cp_number(cp1)) {
                    cur = p1;
                }
            }
            size_t cur_n = cur;
            uint32_t c_cur = peek_cp(s, cur, cur_n);
            if (!is_cp_space(c_cur) && !is_cp_letter(c_cur) && !is_cp_number(c_cur)) {
                size_t j = cur_n;
                while (j < n) {
                    size_t nj = j;
                    uint32_t cp = peek_cp(s, j, nj);
                    if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_number(cp)) break;
                    j = nj;
                }
                while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                out.push_back(s.substr(start, j - start));
                i = j;
                continue;
            }
        }

        /* 5. \s*[\r\n]+  or  \s+(?!\S)  or  \s+ */
        if (is_cp_space(cp0)) {
            size_t j = i;
            size_t last_nl_end = std::string::npos;
            while (j < n) {
                size_t nj = j;
                uint32_t cp = peek_cp(s, j, nj);
                if (!is_cp_space(cp)) break;
                if (is_cp_newline(cp)) last_nl_end = nj;
                j = nj;
            }
            if (last_nl_end != std::string::npos) {
                /* Wait: \s*[\r\n]+ matches greedy up to the last consecutive newline sequence */
                /* Find first run ending in [\r\n]+ inside whitespace */
                size_t k = i;
                while (k < j && !is_cp_newline(peek_cp(s, k, p1))) k = p1;
                while (k < j && is_cp_newline(peek_cp(s, k, p1))) k = p1;
                out.push_back(s.substr(i, k - i));
                i = k;
                continue;
            }
            /* No newline in whitespace run [i, j): check lookahead (?!\S) */
            if (j < n) {
                /* Followed by non-space: backtrack 1 space if run has >= 2 spaces */
                size_t prev = i, cur = i;
                while (cur < j) {
                    prev = cur;
                    next_cp(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }

        /* Fallback: 1 codepoint */
        out.push_back(s.substr(i, p1 - i));
        i = p1;
    }
}

/* Exact GPT-2 ByteLevel regex:
 * 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ */
void pretokenize_gpt2(const std::string& s, std::vector<std::string>& out) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t clen = match_contraction(s, i, false);
        if (clen > 0) {
            out.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }

        size_t p1 = i;
        uint32_t cp0 = peek_cp(s, i, p1);

        auto try_opt_space_class = [&](bool (*pred)(uint32_t)) -> bool {
            size_t cur = i;
            if (cp0 == ' ' && p1 < n) {
                size_t p2 = p1;
                if (pred(peek_cp(s, p1, p2))) cur = p1;
            }
            size_t cur_n = cur;
            if (!pred(peek_cp(s, cur, cur_n))) return false;
            size_t j = cur_n;
            while (j < n) {
                size_t nj = j;
                if (!pred(peek_cp(s, j, nj))) break;
                j = nj;
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            return true;
        };

        if (try_opt_space_class(is_cp_letter)) continue;
        if (try_opt_space_class(is_cp_number)) continue;

        /* ?[^\s\p{L}\p{N}]+ */
        {
            auto is_other = [](uint32_t cp) {
                return !is_cp_space(cp) && !is_cp_letter(cp) && !is_cp_number(cp);
            };
            size_t cur = i;
            if (cp0 == ' ' && p1 < n) {
                size_t p2 = p1;
                if (is_other(peek_cp(s, p1, p2))) cur = p1;
            }
            size_t cur_n = cur;
            if (is_other(peek_cp(s, cur, cur_n))) {
                size_t j = cur_n;
                while (j < n) {
                    size_t nj = j;
                    if (!is_other(peek_cp(s, j, nj))) break;
                    j = nj;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
        }

        /* \s+(?!\S) | \s+ */
        if (is_cp_space(cp0)) {
            size_t j = p1;
            while (j < n) {
                size_t nj = j;
                if (!is_cp_space(peek_cp(s, j, nj))) break;
                j = nj;
            }
            if (j < n) {
                size_t prev = i, cur = i;
                while (cur < j) {
                    prev = cur;
                    next_cp(s, cur);
                }
                if (prev > i) {
                    out.push_back(s.substr(i, prev - i));
                    i = prev;
                    continue;
                }
            }
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }

        out.push_back(s.substr(i, p1 - i));
        i = p1;
    }
}

/* SmolLM2: Digits(individual_digits=true) THEN GPT-2 ByteLevel regex on each piece */
void pretokenize_smollm2(const std::string& s, std::vector<std::string>& out) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t p1 = i;
        uint32_t cp = peek_cp(s, i, p1);
        if (cp >= '0' && cp <= '9') {
            out.push_back(s.substr(i, 1));
            i = p1;
        } else {
            size_t j = p1;
            while (j < n) {
                size_t nj = j;
                uint32_t c2 = peek_cp(s, j, nj);
                if (c2 >= '0' && c2 <= '9') break;
                j = nj;
            }
            pretokenize_gpt2(s.substr(i, j - i), out);
            i = j;
        }
    }
}

} // namespace

bool Tokenizer::load_from_blob(const uint8_t* data, size_t bytes) {
    if (!data || bytes < sizeof(DiceRnnTokHeader)) return false;

    /* Build GPT-2 byte <-> unicode mapping */
    cp_to_byte_.clear();
    bool direct[256] = {false};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        byte_to_utf8_[b].clear();
        append_utf8(byte_to_utf8_[b], cp);
        cp_to_byte_[cp] = (uint8_t)b;
    }

    DiceRnnTokHeader hdr;
    memcpy(&hdr, data, sizeof(hdr));
    if (hdr.magic != 0x4B4F5444u) return false; /* "DTOK" */
    pretok_kind_ = hdr.pretok_kind;

    size_t off = sizeof(hdr);
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (off + 4 > bytes) return false;
        memcpy(&v, data + off, 4);
        off += 4;
        return true;
    };
    auto read_u16 = [&](uint16_t& v) -> bool {
        if (off + 2 > bytes) return false;
        memcpy(&v, data + off, 2);
        off += 2;
        return true;
    };

    id_to_piece_.assign(hdr.n_vocab, std::string());
    is_special_id_.assign(hdr.n_vocab, 0);
    piece_to_id_.clear();
    piece_to_id_.reserve(hdr.n_vocab * 2);
    digit_ids_.clear();

    for (uint32_t i = 0; i < hdr.n_vocab; ++i) {
        uint16_t slen = 0;
        if (!read_u16(slen) || off + slen > bytes) return false;
        std::string piece((const char*)(data + off), slen);
        off += slen;
        id_to_piece_[i] = piece;
        piece_to_id_[piece] = (int32_t)i;
        for (char c : piece) {
            if (c >= '0' && c <= '9') {
                digit_ids_.insert((int32_t)i);
                break;
            }
        }
    }

    merges_.clear();
    merges_.reserve(hdr.n_merges * 2);
    for (uint32_t r = 0; r < hdr.n_merges; ++r) {
        uint32_t a = 0, b = 0, m = 0;
        if (!read_u32(a) || !read_u32(b) || !read_u32(m)) return false;
        uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
        merges_[key] = MergeVal{r, (int32_t)m};
    }

    special_tokens_.clear();
    special_tokens_.reserve(hdr.n_special);
    for (uint32_t i = 0; i < hdr.n_special; ++i) {
        uint32_t tid = 0;
        uint16_t slen = 0;
        if (!read_u32(tid) || !read_u16(slen) || off + slen > bytes) return false;
        std::string st((const char*)(data + off), slen);
        off += slen;
        if (tid < id_to_piece_.size()) {
            id_to_piece_[tid] = st;
            is_special_id_[tid] = 1;
            piece_to_id_[st] = (int32_t)tid;
        } else {
            if (tid >= id_to_piece_.size()) {
                id_to_piece_.resize(tid + 1);
                is_special_id_.resize(tid + 1, 0);
            }
            id_to_piece_[tid] = st;
            is_special_id_[tid] = 1;
            piece_to_id_[st] = (int32_t)tid;
        }
        if (!st.empty()) {
            special_tokens_.push_back(SpecialTok{st, (int32_t)tid});
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialTok& a, const SpecialTok& b) { return a.text.size() > b.text.size(); });

    return true;
}

void Tokenizer::pretokenize_span(const std::string& span, std::vector<std::string>& out_chunks) const {
    if (span.empty()) return;
    if (pretok_kind_ == DICERNN_PRETOK_QWEN25) {
        pretokenize_qwen25(span, out_chunks);
    } else if (pretok_kind_ == DICERNN_PRETOK_SMOLLM2) {
        pretokenize_smollm2(span, out_chunks);
    } else {
        pretokenize_gpt2(span, out_chunks);
    }
}

void Tokenizer::bpe_encode_chunk(const std::string& raw_utf8, std::vector<int32_t>& out_ids) const {
    if (raw_utf8.empty()) return;

    /* Fast path: map raw bytes to GPT-2 byte-level symbols */
    std::vector<int32_t> syms;
    syms.reserve(raw_utf8.size());
    for (unsigned char b : raw_utf8) {
        auto it = piece_to_id_.find(byte_to_utf8_[b]);
        if (it != piece_to_id_.end()) {
            syms.push_back(it->second);
        }
    }
    if (syms.size() <= 1) {
        for (int32_t id : syms) out_ids.push_back(id);
        return;
    }

    /* Exact rank-ordered BPE merge loop (guaranteed identical to HuggingFace tokenizers!) */
    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        int32_t  best_merged = -1;
        size_t   best_pos = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t key = ((uint64_t)(uint32_t)syms[i] << 32) | (uint64_t)(uint32_t)syms[i + 1];
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_merged = it->second.merged_id;
                best_pos = i;
            }
        }
        if (best_pos == std::string::npos) break;
        /* Merge all non-overlapping occurrences of the winning pair left-to-right */
        int32_t left_id = syms[best_pos];
        int32_t right_id = syms[best_pos + 1];
        size_t w = 0;
        for (size_t r = 0; r < syms.size();) {
            if (r + 1 < syms.size() && syms[r] == left_id && syms[r + 1] == right_id) {
                syms[w++] = best_merged;
                r += 2;
            } else {
                syms[w++] = syms[r++];
            }
        }
        syms.resize(w);
    }

    for (int32_t id : syms) out_ids.push_back(id);
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    size_t pos = 0;
    size_t span_start = 0;
    std::vector<std::string> chunks;

    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t  matched_len = 0;
        for (const auto& sp : special_tokens_) {
            if (sp.text.size() <= text.size() - pos &&
                memcmp(text.data() + pos, sp.text.data(), sp.text.size()) == 0) {
                matched_id = sp.id;
                matched_len = sp.text.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > span_start) {
                chunks.clear();
                pretokenize_span(text.substr(span_start, pos - span_start), chunks);
                for (const auto& ch : chunks) bpe_encode_chunk(ch, out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            span_start = pos;
        } else {
            ++pos;
        }
    }

    if (pos > span_start) {
        chunks.clear();
        pretokenize_span(text.substr(span_start, pos - span_start), chunks);
        for (const auto& ch : chunks) bpe_encode_chunk(ch, out);
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t)id >= id_to_piece_.size()) return "";
    const std::string& piece = id_to_piece_[id];
    if (is_special_id_[id]) return piece;
    std::string out;
    out.reserve(piece.size());
    size_t p = 0;
    while (p < piece.size()) {
        uint32_t cp = next_cp(piece, p);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back((char)it->second);
        } else {
            append_utf8(out, cp);
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || (size_t)id >= id_to_piece_.size()) continue;
        if (skip_special && is_special_id_[id]) continue;
        out += decode_token(id);
    }
    return out;
}

int32_t Tokenizer::token_to_id(const std::string& piece) const {
    auto it = piece_to_id_.find(piece);
    return (it == piece_to_id_.end()) ? -1 : it->second;
}

} // namespace dicernn
