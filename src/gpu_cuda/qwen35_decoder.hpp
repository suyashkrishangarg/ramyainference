#pragma once

// Device-resident decode & chunked prefill for hybrid Qwen3.5 transformers
// (Gated DeltaNet linear attention layers + output-gated partial-RoPE FullAttn layers + SwiGLU FFN).
// Supports Q8_0, Q4_K, Q5_K, Q6_K, F16 weights, mixed per-tensor quantization (e.g. Q8_0 alpha/beta + K-quant trunk),
// whole-model or prefix offload in VRAM, and CUDA graph capture for decode / small batches (M <= kMaxBatch).

#include "core/types.hpp"
#include "gpu_cuda/cuda_backend.hpp"

#include <cstdint>
#include <vector>

namespace winfer::cuda {

struct Qwen35DecoderDesc {
    struct Layer {
        bool is_recr = false;
        bool conv1d_panel8 = false;
        bool gated_q = false;

        const float* attn_norm = nullptr;
        const float* ffn_norm = nullptr;

        // Gated DeltaNet weights (when is_recr == true)
        const uint8_t* attn_qkv = nullptr;   // [C, E]
        const uint8_t* attn_gate = nullptr;  // [Di, E]
        const uint8_t* ssm_alpha = nullptr;  // [Hv, E]
        const uint8_t* ssm_beta = nullptr;   // [Hv, E]
        const uint8_t* ssm_out = nullptr;    // [E, Di]
        const float* ssm_a = nullptr;        // [Hv]
        const float* ssm_dt_bias = nullptr;  // [Hv]
        const float* ssm_conv1d = nullptr;   // [C/8 * 4 * 8] P_ROWPANEL8
        const float* ssm_norm = nullptr;     // [S]

        GGMLType qkv_type = GGMLType::Q8_0, z_type = GGMLType::Q8_0;
        GGMLType alpha_type = GGMLType::Q8_0, beta_type = GGMLType::Q8_0;
        GGMLType ssm_out_type = GGMLType::Q8_0;
        bool alpha_panel8 = false, beta_panel8 = false;
        bool qkv_hadamard = false, ssm_out_hadamard = false, ssm_out_gdn_v_perm = false;

        // Full Attention weights (when is_recr == false)
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const uint8_t* q = nullptr;
        const uint8_t* k = nullptr;
        const uint8_t* v = nullptr;
        const uint8_t* o = nullptr;
        GGMLType q_type = GGMLType::Q8_0, k_type = GGMLType::Q8_0, v_type = GGMLType::Q8_0, o_type = GGMLType::Q8_0;
        bool q_hadamard = false, o_hadamard = false;

        // SwiGLU FFN weights (or Shared Expert when d.moe && has_shexp)
        bool has_shexp = false;
        const void* shexp_gate_inp = nullptr; // optional [n_embd] F32/BF16/F16 sigmoid gate
        GGMLType shexp_gate_inp_type = GGMLType::F32;
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
        GGMLType gate_type = GGMLType::Q8_0, up_type = GGMLType::Q8_0, down_type = GGMLType::Q8_0;
        GGMLType exp_gate_type = GGMLType::Q4_K, exp_up_type = GGMLType::Q4_K, exp_down_type = GGMLType::Q4_K;
        bool gate_hadamard = false, down_hadamard = false;
    };

    uint32_t n_layer = 0, n_embd = 0, n_ff = 0, n_ff_shexp = 0, n_ff_exp = 0, n_expert = 0, n_expert_used = 0;
    bool moe = false;
    uint32_t n_head = 0, n_kv = 0, head_dim = 0, rotary_dim = 0;
    uint32_t ssm_conv_kernel = 4, ssm_d_state = 128, ssm_n_group = 0, ssm_dt_rank = 0, ssm_d_inner = 0, ssm_conv_channels = 0;
    uint32_t vocab = 0, max_ctx = 0;
    float rms_eps = 1e-6f;
    const float* rope_inv_freq = nullptr; // [rotary_dim / 2]
    const float* output_norm = nullptr;
    const uint8_t* lm_head = nullptr;     // [vocab, n_embd]
    GGMLType lm_head_type = GGMLType::Q8_0;
    bool allow_prefix = false;
    bool has_hadamard = false, lm_head_hadamard = false;
    uint32_t hdmd_block_size = 0;
    const float* signs_embd = nullptr;
    const float* signs_ff = nullptr;
    const float* signs_di = nullptr;
    const float* signs_qdim = nullptr;
    uint32_t max_prefill_batch = 8;
    uint64_t vram_budget_cap = 0;
    std::vector<Layer> layers;
};

class CudaQwen35Decoder {
public:
    static constexpr uint32_t kMaxBatch = 8;
    static constexpr uint32_t kArgmaxBlocks = 128;
    static constexpr uint32_t kAttnSplits = 5;
    static constexpr uint32_t kLongCtxThresh = 1024;

    CudaQwen35Decoder() = default;
    ~CudaQwen35Decoder();
    CudaQwen35Decoder(const CudaQwen35Decoder&) = delete;
    CudaQwen35Decoder& operator=(const CudaQwen35Decoder&) = delete;

    static Result<void> supports(const Qwen35DecoderDesc& d);
    static uint64_t vram_bytes(const Qwen35DecoderDesc& d);
    static uint32_t plan_prefix(CudaBackend& be, const Qwen35DecoderDesc& d);

    Result<void> init(CudaBackend& be, const Qwen35DecoderDesc& d);
    void shutdown();
    Result<void> reset_state();

    bool ready() const { return ready_; }
    uint32_t gpu_layers() const { return n_gpu_; }
    uint32_t gpu_kv_layers() const { return n_gpu_kv_; }
    uint32_t gpu_recr_layers() const { return n_gpu_recr_; }
    uint32_t max_prefill_batch() const { return max_batch_; }
    bool is_whole_model() const { return ready_ && n_gpu_ == d_.n_layer && !d_.moe; }
    bool is_moe() const { return ready_ && d_.moe && n_gpu_ == d_.n_layer; }

    Result<void> step_batch(const float* x, uint32_t n_tokens, uint32_t pos0, float* logits,
                            bool all_token_logits = false, uint32_t* out_argmax = nullptr);
    Result<void> step_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden);
    Result<void> step_head(const float* hidden, uint32_t n_tokens, float* logits,
                           bool all_token_logits = false, uint32_t* out_argmax = nullptr);
    Result<void> prefill_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden);

    struct MoeGpuGroup {
        uint32_t exp_idx = 0;
        uint32_t off = 0;
        uint32_t m = 0;
    };
    size_t moe_vram_slots() const { return moe_slots_.size(); }
    uint64_t moe_vram_bytes() const { return moe_vram_bytes_; }
    bool moe_expert_resident(uint32_t l, uint32_t e) const;
    bool moe_expert_should_promote(uint32_t l, uint32_t e);
    Result<void> moe_promote_expert(uint32_t l, uint32_t e, const uint8_t* gate, const uint8_t* up, const uint8_t* down);
    Result<void> moe_launch_gpu_experts(uint32_t l, uint32_t m, const MoeGpuGroup* grps, size_t n_grps,
                                        uint32_t r_gpu, const int32_t* tok_idx, const float* wts,
                                        const int32_t* tok_slots, uint32_t K);

    Result<void> moe_begin_eval(const float* x, uint32_t n_tokens, uint32_t pos0);
    Result<void> moe_attn_step(uint32_t l, uint32_t m, uint32_t pos0, float* out_norm_host);
    Result<void> moe_ffn_commit(uint32_t l, uint32_t m, const float* cpu_residual, bool has_gpu_acc, bool compute_logits);
    Result<void> moe_finish_head(uint32_t m, float* logits, bool all_token_logits = false, uint32_t* out_argmax = nullptr);

    Result<void> download_logits(float* dst, uint32_t row = 0) const;

    // GDN recurrent state snapshot / restore on host (used for lossless speculative rollback if invoked).
    struct GdnSnapshot {
        std::vector<float> conv;
        std::vector<float> s;
    };
    Result<void> download_gdn_state(GdnSnapshot& out) const;
    Result<void> upload_gdn_state(const GdnSnapshot& snap);

    bool using_graph() const { return graph_ok_; }
    uint64_t allocated_bytes() const { return alloc_bytes_; }
    uint64_t dispatches() const { return dispatches_; }

private:
    struct DevMat {
        CUdeviceptr ptr = 0;
        GGMLType type = GGMLType::Q8_0;
    };
    struct DevLayer {
        bool is_recr = false;
        bool gated_q = false;
        CUdeviceptr attn_norm = 0, ffn_norm = 0;

        // GDN layout:
        // qkvz_ab_fused == true: qkvz_ab = [attn_qkv | attn_gate | ssm_alpha | ssm_beta] (Q8_0)
        // qkvz_ab_fused == false:
        //   qkv_2kq = (attn_qkv, attn_gate) both K-quant, or unfused qkv + attn_gate;
        //   ab_fused = [ssm_alpha | ssm_beta] (when alpha_type == beta_type && (Q8_0 || KQ))
        bool gdn_all_fused = false;
        bool qkv_z_fused = false;
        bool ab_fused = false;
        bool alpha_panel8 = false, beta_panel8 = false;
        bool qkv_hadamard = false, ssm_out_hadamard = false, ssm_out_gdn_v_perm = false;
        bool q_hadamard = false, o_hadamard = false;
        bool gate_hadamard = false, down_hadamard = false;
        DevMat gdn_proj_all, qkv_z;
        DevMat qkv, z, ab, alpha, beta, ssm_out;
        CUdeviceptr ssm_a = 0, ssm_dt = 0, ssm_conv = 0, ssm_norm = 0;

        // FullAttn layout:
        CUdeviceptr q_norm = 0, k_norm = 0;
        bool qkv_fused = false;
        DevMat qkv_attn, q, k, v, o;

        // FFN / Shared-Expert layout:
        bool has_shexp = false;
        bool gu_fused = false;
        CUdeviceptr shexp_gate_inp = 0;
        DevMat gate_up, gate, up, down;
    };

    Result<CUdeviceptr> alloc(size_t bytes);
    Result<CUdeviceptr> upload(const void* host, size_t bytes);
    Result<void> launch(CUfunction f, unsigned grid_x, unsigned grid_y, unsigned block, void** args,
                        unsigned grid_z = 1, unsigned shared_bytes = 0);
    Result<void> prepare_pq2_act(CUdeviceptr x, uint32_t m, uint32_t k, bool hadamard, CUdeviceptr signs,
                                 uint32_t perm_hd = 0, uint32_t perm_nk = 0, uint32_t perm_rep = 0);
    Result<void> gemv_q8(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k);
    Result<void> gemv_mat(CUdeviceptr x, const DevMat& w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k,
                          bool act_ready = false, bool panel8 = true);
    Result<void> gemv_mat_act(CUdeviceptr x, const DevMat& w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k,
                              CUdeviceptr qx, CUdeviceptr qd, bool act_ready = false, bool panel8 = true);
    void layer_in_needs(uint32_t l, bool& need_q8k, bool& need_f32) const;
    bool layer_gu_need_q8k(uint32_t l) const;
    bool layer_gu_need_f32(uint32_t l) const;
    void mark_prof(bool prof_now, size_t& pool_idx, int cat);
    Result<void> enqueue_layer_attn(uint32_t l, uint32_t m, bool long_ctx, bool x_q8k_ready, bool x_pq2_ready,
                                    bool prof_now = false, size_t* pool_idx = nullptr);
    Result<void> enqueue_ffn_proj(uint32_t l, uint32_t m, uint32_t F, bool gu_q8k_ready, CUdeviceptr out_y,
                                  bool prof_now = false, size_t* pool_idx = nullptr);
    Result<void> enqueue_step(uint32_t m, uint32_t logits_mode, bool long_ctx, uint32_t phase);
    Result<void> check(CUresult r, const char* what) const;
    void destroy_graphs();

    CudaBackend* be_ = nullptr;
    const DriverApi* api_ = nullptr;
    Qwen35DecoderDesc d_{};
    uint32_t n_gpu_ = 0;
    uint32_t n_gpu_kv_ = 0;
    uint32_t n_gpu_recr_ = 0;
    uint32_t max_batch_ = kMaxBatch;
    bool ready_ = false;
    bool any_kq_ = false;
    bool any_pq2_ = false;
    std::vector<CUdeviceptr> allocs_;
    uint64_t alloc_bytes_ = 0;
    uint64_t dispatches_ = 0;

    std::vector<DevLayer> layers_;
    std::vector<int32_t> layer_kv_idx_;
    std::vector<int32_t> layer_recr_idx_;

    CUdeviceptr out_norm_ = 0, inv_freq_ = 0;
    CUdeviceptr signs_embd_ = 0, signs_ff_ = 0, signs_di_ = 0, signs_qdim_ = 0;
    DevMat lm_head_{};
    CUdeviceptr k_cache_ = 0, v_cache_ = 0;
    CUdeviceptr recr_conv_ = 0, recr_s_ = 0;
    size_t kv_layer_elems_ = 0;
    size_t recr_conv_layer_elems_ = 0;
    size_t recr_s_layer_elems_ = 0;

    CUdeviceptr hidden_ = 0, xn_ = 0, proj_ = 0;
    CUdeviceptr buf_a_ = 0, buf_b_ = 0, buf_c_ = 0, buf_d_ = 0;
    CUdeviceptr attn_split_ = 0, logits_ = 0, pos_ = 0;
    CUdeviceptr q8k_x_ = 0, q8k_d_ = 0;
    CUdeviceptr argmax_val_ = 0, argmax_idx_ = 0, argmax_out_ = 0;

    void* host_ = nullptr;
    uint32_t* host_pos_ = nullptr;
    uint32_t* host_argmax_ = nullptr;
    float* host_x_ = nullptr;
    float* host_logits_ = nullptr;

    CUfunction f_gemv_ = nullptr, f_gemv_coop1_ = nullptr, f_gemv_coop4_ = nullptr, f_gemm_ = nullptr, f_gemm_tc_ = nullptr;
    CUfunction f_kq_[3]{}, f_kq_coop1_[3]{}, f_kq_coop8_[3]{}, f_kq_gemm_[3]{}, f_kq_gemm_tc_[3]{};
    CUfunction f_kq_qkv_coop1_ = nullptr, f_kq_moe_gu_m1_ = nullptr, f_kq_moe_dn_m1_ = nullptr;
    CUfunction f_q8k_quant_ = nullptr, f_f16_gemv_ = nullptr, f_f16_gemm_ = nullptr;
    CUfunction f_pq2_m1_ = nullptr, f_pq2_mb_ = nullptr, f_pq2_gemm_tc_ = nullptr;
    CUfunction f_q8_0_quant_ = nullptr, f_fwht1024_ = nullptr, f_f32_p8_gemv_ = nullptr;
    CUfunction f_rms_ = nullptr, f_add_rms_ = nullptr, f_rms_q8k_ = nullptr, f_add_rms_q8k_ = nullptr, f_add_ = nullptr;
    CUfunction f_attn_ = nullptr, f_attn_prefill_ = nullptr, f_attn_split_ = nullptr, f_attn_comb_ = nullptr;
    CUfunction f_swiglu_ = nullptr, f_swiglu_q8k_ = nullptr, f_swiglu_split_ = nullptr, f_pack_qkv_ = nullptr;
    CUfunction f_argmax1_ = nullptr, f_argmax2_ = nullptr;
    CUfunction f_conv_silu_ = nullptr, f_gdn_step_ = nullptr, f_gdn_norm_ = nullptr, f_gdn_norm_q8k_ = nullptr;
    CUfunction f_qk_partial_ = nullptr, f_mul_sig_ = nullptr, f_mul_sig_q8k_ = nullptr;
    CUfunction f_moe_shexp_add_ = nullptr, f_moe_gather_ = nullptr, f_moe_accum_ = nullptr;
    CUevent ev_norm_ = nullptr;
    bool moe_q8k_ready_ = false, moe_pq2_ready_ = false;

    struct DevMoeLayer {
        GGMLType gate_type = GGMLType::Q4_K, up_type = GGMLType::Q4_K, down_type = GGMLType::Q4_K;
        bool gu_fused = false;
        size_t gate_b = 0, up_b = 0, down_b = 0;
        size_t off_up = 0, off_down = 0;
    };
    struct DevMoeSlot {
        uint32_t eid = UINT32_MAX;
        CUdeviceptr base = 0;
        int32_t prev = -1, next = -1;
        uint8_t tier = 0;
        uint8_t freq = 0;
    };
    std::vector<DevMoeLayer> moe_layers_;
    std::vector<DevMoeSlot> moe_slots_;
    std::vector<int32_t> moe_exp_to_slot_;
    std::vector<uint8_t> moe_exp_freq_;
    uint64_t moe_vram_bytes_ = 0, moe_slot_bytes_ = 0;
    CUdeviceptr moe_exp_arena_ = 0;
    size_t moe_free_cursor_ = 0, moe_cap_prob_ = 0, moe_cap_prot_ = 0, moe_size_prob_ = 0, moe_size_prot_ = 0;
    int32_t moe_prob_head_ = -1, moe_prob_tail_ = -1, moe_prot_head_ = -1, moe_prot_tail_ = -1;
    uint64_t moe_access_cnt_ = 0;
    uint32_t moe_max_r_ = 0;
    CUdeviceptr moe_in_ = 0, moe_gu_ = 0, moe_h_ = 0, moe_y_ = 0, moe_acc_ = 0;
    CUdeviceptr moe_q8k_x_ = 0, moe_q8k_d_ = 0;
    CUdeviceptr moe_tok_idx_ = 0, moe_wts_ = 0, moe_tok_slots_ = 0, moe_m1_meta_d_ = 0;
    size_t moe_m1_off_slots_ = 0, moe_m1_off_bases_ = 0;
    uint8_t* host_moe_m1_meta_ = nullptr;
    int32_t* host_moe_idx_ = nullptr;
    float* host_moe_wts_ = nullptr;
    int32_t* host_moe_slots_ = nullptr;
    uint8_t* host_moe_stage_ = nullptr;
    CUevent ev_moe_stage_[2]{};
    bool moe_stage_armed_[2]{};
    uint32_t moe_stage_cur_ = 0;
    void moe_unlink_slot(int32_t idx);
    void moe_push_front(int32_t idx, uint8_t tier);
    void moe_trim_prot();
    void moe_touch_slot(int32_t idx);

    bool has_gqa_split_ = false;
    bool graph_ok_ = false;
    static constexpr uint32_t kGraphSlots = kMaxBatch * 16;
    bool graph_tried_[kGraphSlots]{};
    CUgraph graph_[kGraphSlots]{};
    CUgraphExec exec_[kGraphSlots]{};

    bool prof_enabled_ = false;
    struct ProfAccum {
        uint32_t steps = 0;
        double qkv = 0, conv = 0, gdn = 0, gnorm = 0, ssm_out = 0;
        double qk_rope = 0, attn = 0, mul_sig = 0, attn_o = 0;
        double rms = 0, gu = 0, swiglu = 0, down = 0, lm = 0;
    } prof_dec_{}, prof_pre_{};
    std::vector<std::pair<int, CUevent>> prof_marks_;
    std::vector<CUevent> prof_pool_;
    void flush_prof(ProfAccum& acc);
    void print_profile() const;
};

} // namespace winfer::cuda
