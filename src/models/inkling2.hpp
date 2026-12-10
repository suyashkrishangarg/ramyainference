#pragma once

#include "core/moe_cache.hpp"
#include <atomic>
#include "core/packed_format.hpp"
#include "core/sampling.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "jit_x86/kv_quant.hpp"
#include "memory_gov/memory_gov.hpp"
#include "tokenizer/tokenizer.hpp"
#include "win32_io/io_engine.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace winfer {

struct Inkling2Config {
    std::string arch;
    uint32_t n_phys = 0;            // physical blocks in GGUF (24)
    uint32_t n_layer_all = 0;       // virtual layers incl. loop passes (48)
    uint32_t n_embd = 0;            // 2304
    uint32_t n_head = 0;            // 24
    uint32_t n_head_kv = 0;         // 8
    uint32_t head_dim = 0;          // 128
    uint32_t n_ff_exp = 0;          // 1152
    uint32_t n_expert = 0;          // 128
    uint32_t n_expert_used = 0;     // 8
    uint32_t n_relative = 0;        // 16
    uint32_t n_relative_extent = 0; // 1024
    uint32_t n_swa = 0;             // 1024
    uint32_t n_shortconv = 4;       // 4
    uint32_t attn_res_block = 6;    // 6
    uint32_t log_scale_floor = 8192;
    uint32_t vocab_size = 0;        // padded (201024)
    uint32_t vocab_unpadded = 0;    // 200058
    uint32_t max_pos = 1048576;

    // Loop metadata (inkling2_loop)
    bool     is_loop = false;
    uint32_t loop_start = 0;        // 6
    uint32_t loop_end = 0;          // 18
    uint32_t loop_count = 1;        // 3
    uint32_t loop_gate_rank = 0;    // 64

    float    rms_eps = 1e-6f;
    float    qk_clip = 22.6274166f;
    float    rel_clip = 8.0f;
    float    log_scale_alpha = 0.1f;
    float    situ_beta = 4.0f;
    float    situ_linear_beta = 25.0f;
    float    expert_weights_scale = 8.0f;
    float    final_logit_softcap = 30.0f;

    std::vector<uint8_t> is_swa;    // size n_phys
};

struct Inkling2RunConfig {
    uint32_t     max_context = 4096;
    uint32_t     threads = 0;
    IsaTier      max_isa = IsaTier::AVX_VNNI;
    PowerProfile power_profile = PowerProfile::Performance;
    bool         enable_timing = false;
    uint32_t     moe_cache_mb = 0;
    uint32_t     moe_cache_slots = 0;
    bool         moe_spec_prefetch = false; // opt-in (--moe-spec): mispredicted reads cost more than hits save
    bool         moe_buffered_io = true;    // expert misses through the OS file cache (--moe-unbuffered to disable)
    std::wstring packed_override;
    vk::GpuMode  gpu_mode = vk::GpuMode::Auto;
    KvCacheType  kv_cache_type = KvCacheType::BF16; // BF16 = the default F16 cache; q8_0 / q4_0 shrink it
};

struct Inkling2LoadStats {
    double       load_ms = 0.0;
    double       io_ms = 0.0;
    uint64_t     file_bytes = 0;
    uint64_t     hot_bytes = 0;
    uint64_t     kv_bytes = 0;
    uint64_t     moe_cache_bytes = 0;
    uint32_t     moe_cache_slots = 0;
    uint32_t     n_phys_pinned = 0;
    bool         used_ioring = false;
    bool         packed_exists = false;
    std::string  active_mem_mode = "INIT";
    std::string  gpu_info = "off";
};

struct Inkling2Timing {
    double   embd_ms = 0.0;
    double   attn_ms = 0.0;
    double   ffn_ms = 0.0;
    double   lm_head_ms = 0.0;
    double   moe_io_ms = 0.0;
    double   moe_compute_ms = 0.0;
    uint64_t moe_hits = 0;
    uint64_t moe_misses = 0;
    uint64_t moe_spec_hits = 0;
    uint64_t moe_spec_issued = 0;
};

struct Inkling2GenStats {
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_ms = 0.0;
    double decode_tps = 0.0;
    size_t reused_prompt_tokens = 0; // prompt prefix already in the KV cache
};

struct InkTensorRef {
    const uint8_t* ptr = nullptr;
    GGMLType type = GGMLType::F32;
    uint16_t pack_type = P_IDENTITY;
    uint64_t packed_off = 0;
    uint64_t packed_bytes = 0;
    uint64_t cols = 0;
    uint64_t rows = 0;
    uint64_t expert_stride = 0;
};

class Inkling2Model {
public:
    Inkling2Model() = default;
    ~Inkling2Model();

    Inkling2Model(const Inkling2Model&) = delete;
    Inkling2Model& operator=(const Inkling2Model&) = delete;

    Result<void> load(const std::wstring& model_path, const Inkling2RunConfig& cfg = {});
    void shutdown();

    void reset_kv();
    void reset_timing();
    // Saves / restores the conversation state (processed tokens, KV cache, short-convolution history) to a file;
    // a restored state continues a prompt that starts with state_tokens() without recomputing it.
    Result<size_t> save_state(const std::wstring& path) const;
    Result<size_t> load_state(const std::wstring& path);
    const std::vector<int32_t>& state_tokens() const { return state_tokens_; }
    void request_stop() { stop_requested_ = true; }

    Result<void> eval_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0, bool compute_logits = true);
    uint32_t sample_greedy() const;

    Result<Inkling2GenStats> generate(
        const std::vector<int32_t>& prompt_tokens,
        size_t max_new_tokens,
        const SamplerParams& sampling = {},
        const std::function<void(int32_t)>& on_token = nullptr);

    const float*             logits() const { return logits_buf_.data(); }
    const Tokenizer&         tokenizer() const { return tokenizer_; }
    const Inkling2Config&    config() const { return cfg_; }
    const Inkling2LoadStats& load_stats() const { return load_stats_; }
    const Inkling2Timing&    timing() const { return timing_; }
    const ComputePool&       pool() const { return pool_; }
    const JitKernels&        jit() const { return jit_; }

private:
    struct PhysLayer {
        bool is_swa = true;
        InkTensorRef attn_q, attn_k, attn_v, attn_output, attn_gate;
        InkTensorRef attn_q_clip, attn_sink_proj;
        InkTensorRef attn_rel, attn_rel_bias, attn_rel_clip;
        InkTensorRef attn_k_conv, attn_v_conv, attn_post_conv, ffn_post_conv;
        InkTensorRef attn_norm;
        InkTensorRef attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm;
        InkTensorRef attn_k_conv_proj, attn_v_conv_proj;
        InkTensorRef attn_res_query, ffn_res_query;
        InkTensorRef ffn_norm, ffn_gate_inp, exp_probs_b;
        InkTensorRef ffn_gate_up_exps, ffn_down_exps;
        InkTensorRef ffn_gate_up_scale, ffn_down_scale;
        // Decontiguous unpacked small tables for fast SIMD conv/clip/rel_bias
        std::vector<float> u_k_conv, u_v_conv, u_attn_post_conv, u_ffn_post_conv;
        std::vector<float> u_q_clip, u_rel_clip, u_rel_bias;
    };

    struct LoopWeights {
        InkTensorRef msg_query;
        InkTensorRef ctrl_down[4];
        InkTensorRef ctrl_gain[4];
        InkTensorRef ctrl_forget[4];
    };

    struct KvSlotState {
        uint16_t* k = nullptr;  // F16 cache: [cap][kv_dim]
        uint16_t* v = nullptr;
        uint8_t*  kq = nullptr; // q8_0 / q4_0 cache: [cap][n_head_kv] rows of kv_row_bytes(type, head_dim)
        uint8_t*  vq = nullptr;
        uint32_t  cap = 0;      // max_context for full, n_swa for SWA
        uint32_t  write_pos = 0;
        uint32_t  valid_len = 0;
    };

    Inkling2Config    cfg_{};
    Inkling2RunConfig run_cfg_{};
    Inkling2LoadStats load_stats_{};
    Inkling2Timing    timing_{};
    uint64_t          qpf_ = 10000000ull;

    MemoryGovernor gov_;
    IoEngine       io_;
    ComputePool    pool_;
    JitCodeArena   jit_arena_;
    JitKernels     jit_;
    Tokenizer      tokenizer_;
    PackedFile     packed_;

    void* file_h_ = nullptr;
    void* map_h_ = nullptr;
    const uint8_t* map_base_ = nullptr;
    int   io_fd_ = -1;
    int   moe_fd_ = -1; // expert-miss reads (buffered by default, see moe_buffered_io)

    Arena dense_arena_;
    Arena kv_arena_;
    Arena conv_arena_;
    Arena moe_cache_arena_;

    InkTensorRef token_embd_, token_embd_norm_;
    InkTensorRef output_, output_norm_, output_res_query_;
    uint64_t     output_eval_rows_ = 0;
    std::vector<PhysLayer>   phys_layers_;
    std::vector<LoopWeights> loop_weights_;
    bool all_exps_pinned_ = false;

    // Recurrent ShortConv history [n_layer_all][n_conv - 1][sconv_channels]
    uint32_t sconv_channels_ = 0;
    std::vector<float*> conv_slots_;

    // Hybrid ISWA KV cache
    uint32_t full_kv_cap_ = 0;
    uint32_t swa_kv_cap_ = 0;
    std::vector<KvSlotState> kv_slots_;
    KvCacheType kv_type_ = KvCacheType::BF16;
    size_t kv_pos_bytes_ = 0; // bytes per cached position (K or V) of one layer
    std::vector<uint8_t> batch_kq_, batch_vq_;
    std::vector<uint32_t> slot_seq_pos_; // not needed if ring uses logical pos0..pos0+valid_len

    MoEExpertCache moe_cache_;
    // Elastic expert cache: between tokens, if Windows is low on available RAM, give cache memory back.
    void maybe_shrink_moe_cache();
    uint64_t moe_shrink_last_qpc_ = 0;
    uint64_t moe_released_bytes_ = 0;


    // Working buffers
    std::vector<float> cur_, residual_, inp_sa_;
    std::vector<float> in_buf_[3];
    std::vector<float> q_buf_, k_buf_, v_buf_, r_buf_, sinks_buf_, attn_gate_buf_, attn_out_buf_;
    std::vector<float> dyn_k_buf_, dyn_v_buf_, rel_table_buf_;
    std::vector<float> ctrl_gate_buf_, ctrl_h_buf_, ctrl_gain_buf_, ctrl_forget_buf_;
    std::vector<float> cur_norm_buf_, mixed_buf_, msg_slice_buf_, kv_conv_buf_;
    std::vector<uint16_t> batch_k16_, batch_v16_;
    std::vector<float> o_proj_buf_, ffn_inp_buf_, ffn_in_buf_, msgs_buf_, raw_logits_buf_;
    std::vector<float> prelude_buf_;
    std::vector<std::vector<float>> block_norms_buf_, prelude_blocks_buf_, bank_norms_buf_, last_bn_buf_;
    std::vector<float> bank_out_buf_;
    std::vector<float> blocks_norm_; // contiguous cached normalized states [n_blocks][M * E]
    std::vector<float> logits_buf_, last_h_;
    std::vector<float> moe_logits_, moe_w_, moe_gu_, moe_h_, moe_y_, moe_x_, moe_sub_h_, moe_spec_norm_;
    std::vector<int32_t> moe_sel_, moe_tok_;
    Q8ActBatch q8_act_, moe_act_, moe_norm_q8_, moe_h_q8_;
    std::vector<Q8ActBatch> moe_in_acts_, moe_down_acts_;

    std::vector<int32_t> state_tokens_;
    uint64_t model_bytes_ = 0; // model file size (identifies saved states)
    Sampler* active_sampler_ = nullptr;
    bool loaded_ = false;
    std::atomic<bool> stop_requested_{false}; // set from other threads (Ctrl+C, server stop)
    bool in_generate_ = false;
    std::unique_ptr<vk::GpuVkBackend> gpu_;
    bool gpu_init_attempted_ = false;

    Result<void> lookup_embeddings(const int32_t* tokens, size_t M, float* out);
    void convolve_apply(const float* in, const std::vector<float>& w_static, const float* dyn,
                        size_t M, size_t C, size_t n_heads_dyn, float* hist, float* out);
    void mix_blocks(const std::vector<std::vector<float>>& block_norms, const float* cur, size_t M,
                    const float* cur_norm_in, const float* query_w, size_t n_q, float* out);
    void apply_control(float* cur, const float* msg, size_t M, const LoopWeights& lw, int ctrl);
    void clip_heads(float* x, const float* opt_scale, size_t M, size_t n_heads, size_t dim, float thresh);
    Result<void> run_virtual_layer(uint32_t il, uint32_t ip, uint32_t phys_il, size_t M, uint32_t pos0,
                                   std::vector<std::vector<float>>& block_norms,
                                   const float* messages, const LoopWeights* lw);
    Result<void> run_moe_ffn(uint32_t phys_il, size_t M, const float* norm_in);
    void moe_spec_prefetch_next(uint32_t next_phys_il);
    void matmul_fp_weight(const InkTensorRef& w, const float* x, float* out, size_t M);
    void matmul_quant_weight(const InkTensorRef& w, const Q8ActBatch& act, float* out);
};

} // namespace winfer
