#pragma once
// Quantized KV cache: rows of head_dim values stored as blocks of 32 (a float scale + 32 int8 values for Q8_0,
// a float scale + 16 bytes of 4-bit values for Q4_0, as in GGML's Q8_0 / Q4_0 but with an FP32 scale).
// Same [kv_head][position] row layout as the BF16 cache, so only the row size differs.
#include <cstddef>
#include <cstdint>
#include <string>

namespace winfer {

class ComputePool;

enum class KvCacheType : uint8_t { BF16 = 0, Q8_0 = 1, Q4_0 = 2 };

// "bf16" / "f16" (both mean the default 16-bit cache), "q8_0" / "q8", "q4_0" / "q4".
bool parse_kv_cache_type(const std::string& s, KvCacheType& out);
const char* kv_cache_type_name(KvCacheType t);

// Bytes of one cached row of head_dim values (head_dim must be a multiple of 32 for the quantized types).
size_t kv_row_bytes(KvCacheType t, size_t head_dim);

// Quantizes one row (head_dim floats) into dst; kv_load_row reads it back.
void kv_store_row(KvCacheType t, const float* x, uint8_t* dst, size_t head_dim);
void kv_load_row(KvCacheType t, const uint8_t* src, float* out, size_t head_dim);

// Rows [0, n) of each KV head (stride max_seq rows) -> BF16 [kv_head][n][head_dim], for the prefill kernel.
void kv_dequant_bf16(ComputePool& pool, KvCacheType t, const uint8_t* cache, size_t n_kv_heads, size_t head_dim,
                     size_t max_seq, size_t n, uint16_t* out);

// Causal GQA attention for a few query tokens (decode and speculative verification) straight from the quantized
// cache: query t sees positions [0, pos0 + t]. q: [n_tokens][n_q_heads][head_dim]; out has the same shape.
void attn_quant_small(ComputePool& pool, KvCacheType t, const float* q, const uint8_t* k_cache, const uint8_t* v_cache,
                      float* out, size_t n_tokens, size_t pos0, size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                      size_t max_seq, float scale);

// Sparse attention (Qwen4 QSA): token i attends to the cached positions cells[i][0 .. n_cells[i]) (ascending) of its
// own cache (k_cache[i] / v_cache[i]: one layer, [kv_head][max_seq] rows). q[i] / out[i]: [n_q_heads][head_dim].
// Works for every cache type, BF16 included.
void attn_cells(ComputePool& pool, KvCacheType t, size_t n_tok, const float* const* q, const uint8_t* const* k_cache,
                const uint8_t* const* v_cache, const int32_t* const* cells, const uint32_t* n_cells, float* const* out,
                size_t n_q_heads, size_t n_kv_heads, size_t head_dim, size_t max_seq, float scale);

} // namespace winfer
