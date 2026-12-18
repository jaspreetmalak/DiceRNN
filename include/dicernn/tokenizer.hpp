#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dicernn/format.h"

namespace dicernn {

class Tokenizer {
public:
    bool load_from_blob(const uint8_t* data, size_t bytes);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string decode_token(int32_t id) const;

    int32_t token_to_id(const std::string& piece) const;
    uint32_t vocab_size() const { return (uint32_t)id_to_piece_.size(); }
    uint32_t pretok_kind() const { return pretok_kind_; }

    /* Token IDs whose decoded text contains ASCII '0'..'9' (used by fact-safe adaptive sampler) */
    const std::unordered_set<int32_t>& digit_token_ids() const { return digit_ids_; }

private:
    struct SpecialTok {
        std::string text;
        int32_t     id;
    };

    void pretokenize_span(const std::string& span, std::vector<std::string>& out_chunks) const;
    void bpe_encode_chunk(const std::string& raw_utf8, std::vector<int32_t>& out_ids) const;

    uint32_t pretok_kind_ = DICERNN_PRETOK_GPT2;
    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t>     is_special_id_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    /* Merge table: key = (uint64_t(left_id) << 32) | uint32_t(right_id) -> {rank, merged_id} */
    struct MergeVal {
        uint32_t rank;
        int32_t  merged_id;
    };
    std::unordered_map<uint64_t, MergeVal> merges_;
    std::vector<SpecialTok> special_tokens_; /* Sorted longest-first for greedy matching */
    std::unordered_set<int32_t> digit_ids_;

    /* GPT-2 byte <-> unicode tables */
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

} // namespace dicernn
