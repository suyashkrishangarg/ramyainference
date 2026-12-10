#pragma once

#include "core/types.hpp"
#include "core/gguf.hpp"
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace winfer {

class Tokenizer {
public:
    Result<void> load_from_gguf(const GGUFFile& gf);

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    bool    add_bos_token() const { return add_bos_token_; }
    size_t  vocab_size() const { return id_to_token_.size(); }
    bool    is_special(int32_t id) const {
        return id >= 0 && size_t(id) < token_types_.size() && (token_types_[id] == 3 || token_types_[id] == 4);
    }
    // Per-token bytes (decode_token for every id) and the special-token mask, built once on first use; used
    // by grammar-constrained sampling.
    const std::vector<std::string>& token_bytes() const;
    const std::vector<uint8_t>& special_mask() const;

private:
    enum class PreFlavor { Qwen2, Gpt4o };

    std::vector<std::string> id_to_token_;
    std::vector<uint8_t>     token_types_; // 1=normal, 3=control, 4=user_defined
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest first
    std::unordered_map<std::string, uint32_t> bpe_ranks_; // "tokA\x01tokB" -> rank

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t   eos_id_ = 151645;
    int32_t   bos_id_ = 151643;
    int32_t   pad_id_ = 151643;
    int32_t   im_start_id_ = 151644;
    int32_t   im_end_id_ = 151645;
    PreFlavor pre_flavor_ = PreFlavor::Qwen2;
    bool      ignore_merges_ = false;
    bool      add_bos_token_ = false;
    // SentencePiece (tokenizer.ggml.model = "llama"): score-driven merges over "\xE2\x96\x81"-escaped text with
    // <0xXX> byte fallback, as llama.cpp's SPM tokenizer.
    bool      spm_ = false;
    bool      spm_add_space_prefix_ = true;
    bool      spm_prepend_first_ = false; // metaspace prepend_scheme "first": only the text's first fragment
    std::vector<float> scores_;
    int32_t   spm_byte_ids_[256];
    void spm_encode_fragment(std::string_view text, std::vector<int32_t>& out) const;

    mutable std::once_flag tables_once_;
    mutable std::vector<std::string> token_bytes_;
    mutable std::vector<uint8_t> special_mask_;
    void build_tables() const;

    void init_byte_tables();
    std::vector<std::string> pretokenize(std::string_view text) const;
    void bpe_encode_chunk(std::string_view piece, std::vector<int32_t>& out) const;
};

} // namespace winfer
