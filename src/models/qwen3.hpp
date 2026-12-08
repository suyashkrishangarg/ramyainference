#pragma once

#include "core/types.hpp"
#include "core/packed_format.hpp"
#include "core/thread_pool.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "memory_gov/memory_gov.hpp"
#include "win32_io/io_engine.hpp"
#include "tokenizer/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace winfer::cuda {
class CudaDenseDecoder;
}

namespace winfer {

struct Qwen3GenStats {
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    size_t spec_drafted = 0;
    size_t spec_accepted = 0;
    double pp_ms = 0.0;
    double tg_ms = 0.0;
    std::vector<int32_t> tokens;
};

struct Qwen3Config {
    uint32_t vocab_size = 151936;
    uint32_t n_layer = 28;
    uint32_t n_embd = 1024;
    uint32_t n_ff = 3072;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 8;
    uint32_t head_dim = 128;
    uint32_t max_seq_model = 40960;
    float    rope_freq_base = 1000000.0f;
    float    rms_eps = 1e-6f;
    bool     tied_embeddings = true;
};

struct Qwen3RunConfig {
    uint32_t     max_context = 4096;
    uint32_t     threads = 0; // 0 = auto P-cores
    PowerProfile power_profile = PowerProfile::Performance;
    bool         pin_pcores = true;
    bool         enable_timing = false;
    IsaTier      max_isa = IsaTier::AVX10_2;
    vk::GpuMode  gpu_mode = vk::GpuMode::Auto;
};

struct Qwen3LoadStats {
    double   load_ms = 0.0;
    double   io_ms = 0.0;
    double   repack_ms = 0.0;
    uint64_t bytes_read = 0;
    uint64_t arena_bytes = 0;
    bool     used_packed = false;
    bool     used_ioring = false;
    std::string gpu_info = "off";
};

struct Qwen3Timing {
    double embd_ms = 0.0;
    double qkv_ms = 0.0;
    double qk_norm_rope_kv_ms = 0.0;
    double attn_ms = 0.0;
    double o_proj_ms = 0.0;
    double ffn_ms = 0.0;
    double lm_head_ms = 0.0;
    uint64_t total_tokens = 0;
};

class Qwen3Model {
public:
    Qwen3Model();
    ~Qwen3Model();
    Qwen3Model(const Qwen3Model&) = delete;
    Qwen3Model& operator=(const Qwen3Model&) = delete;

    Result<void> load(const std::wstring& model_path, const Qwen3RunConfig& cfg = {});
    void shutdown();

    void reset_kv();
    void reset_timing() { timing_ = Qwen3Timing{}; }

    // Evaluates [n_tokens] starting at KV position pos0.
    // Populates logits() for the final token in the batch if compute_logits == true.
    Result<void> eval_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0, bool compute_logits = true);

    // Lossless verify helper for speculative decoding (n_tokens <= 8):
    // computes greedy argmax token IDs for EVERY token 0..n_tokens-1 in one unified LM head pass
    // (bit-identical to n_tokens consecutive single-token eval_tokens calls).
    Result<void> eval_verify_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                    std::vector<int32_t>& out_argmax);

    // End-to-end greedy generation (with optional lossless draftless SuffixDecoding speculation).
    // Output tokens are 100% bit-identical whether speculate is false or true.
    Result<Qwen3GenStats> generate_greedy(const std::vector<int32_t>& prompt_ids,
                                          size_t max_new_tokens,
                                          bool speculate = false,
                                          const std::function<void(int32_t)>& on_token = nullptr);

    const float* logits() const;
    uint32_t sample_greedy() const;

    const Qwen3Config&    config() const { return cfg_; }
    const Qwen3RunConfig& run_config() const { return run_cfg_; }
    const Qwen3LoadStats& load_stats() const { return load_stats_; }
    const Qwen3Timing&    timing() const { return timing_; }
    const Tokenizer&      tokenizer() const { return tokenizer_; }
    ComputePool&          pool() { return pool_; }
    const JitKernels&     jit() const { return jit_; }
    const MemoryGovernor& governor() const { return gov_; }

private:
    struct LayerWeights {
        const float*   attn_norm = nullptr;
        const uint8_t* attn_q = nullptr;
        const uint8_t* attn_k = nullptr;
        const uint8_t* attn_v = nullptr;
        const float*   attn_q_norm = nullptr;
        const float*   attn_k_norm = nullptr;
        const uint8_t* attn_output = nullptr;
        const float*   ffn_norm = nullptr;
        const uint8_t* ffn_gate = nullptr;
        const uint8_t* ffn_up = nullptr;
        const uint8_t* ffn_down = nullptr;
    };

    Qwen3Config    cfg_{};
    Qwen3RunConfig run_cfg_{};
    Qwen3LoadStats load_stats_{};
    Qwen3Timing    timing_{};
    bool           loaded_ = false;

    CpuFeatures    cpu_{};
    MemoryGovernor gov_{};
    IoEngine       io_{};
    ComputePool    pool_{};
    JitCodeArena   jit_arena_{};
    JitKernels     jit_{};
    Tokenizer      tokenizer_{};
    std::unique_ptr<vk::GpuVkBackend> gpu_;
    bool           gpu_init_attempted_ = false;
    // Whole-model CUDA decode (weights + KV in VRAM). KV validity: positions [0, host_kv_valid_) are current in the
    // CPU cache and [0, dev_kv_valid_) in VRAM; ranges are copied across lazily when the other side needs them.
    std::unique_ptr<cuda::CudaDenseDecoder> cuda_dec_;
    bool           cuda_dec_tried_ = false;
    uint32_t       host_kv_valid_ = 0;
    uint32_t       dev_kv_valid_ = 0;
    mutable bool   cuda_logits_stale_ = false;
    uint32_t       cuda_argmax_ = 0;
    bool           cuda_argmax_valid_ = false;

    Arena          weights_arena_{};
    Arena          kv_arena_{};
    const uint8_t* token_embd_ptr_ = nullptr;
    bool           token_embd_packed_ = false;
    const uint8_t* lm_head_ptr_ = nullptr;
    const float*   output_norm_ = nullptr;
    std::vector<LayerWeights> layers_;
    std::vector<float>        extra_norms_; // fallback if any norm isn't native F32

    // Precomputed RoPE inv_freq [head_dim / 2] + reusable per-batch cos/sin tables
    std::vector<float> rope_inv_freq_;
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // KV Cache in kv_arena_: [n_layer][n_head_kv][max_context][head_dim] of BF16
    uint16_t* k_cache_ = nullptr;
    uint16_t* v_cache_ = nullptr;
    size_t    kv_layer_elems_ = 0;

    // Pre-allocated inference scratch buffers (grow only up to max batch)
    size_t             scratch_cap_tokens_ = 0;
    std::vector<float> hidden_buf_;      // [M, n_embd]
    std::vector<float> norm_buf_;        // [M, n_embd]
    std::vector<float> q_buf_;           // [M, n_head * head_dim]
    std::vector<float> k_buf_;           // [M, n_head_kv * head_dim]
    std::vector<float> v_buf_;           // [M, n_head_kv * head_dim]
    std::vector<float> attn_out_buf_;    // [M, n_head * head_dim]
    std::vector<float> proj_buf_;        // [M, n_embd]
    std::vector<float> ffn_mid_buf_;     // [M, n_ff]
    std::vector<float> ffn_scratch_buf_; // [2 * M * n_ff]
    std::vector<float> logits_buf_;      // [vocab_size]
    std::vector<float> verify_logits_buf_; // [8 * vocab_size]
    Q8ActBatch         act_h_;
    Q8ActBatch         act_q_;
    Q8ActBatch         act_ff_;

    Result<void> eval_tokens_impl(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                  bool compute_logits, bool all_token_logits);
    void ensure_scratch(size_t n_tokens);
    bool cuda_decode_ready();
    void embed_token(int32_t token_id, float* dst) const;
    void apply_rope_cached(float* qk, size_t n_heads, uint32_t pos) const;
};

} // namespace winfer
