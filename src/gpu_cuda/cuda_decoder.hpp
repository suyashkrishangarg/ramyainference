#pragma once

// Device-resident decode & chunked prefill for dense Qwen3-style transformers (Q8_0, Q4_K, Q5_K, Q6_K, F16).
//
// Weights, BF16 KV cache and activations live in VRAM; single-token / small-batch (M <= kMaxBatch) decode
// steps capture into CUDA graphs (reading token position from device memory). When a large model (e.g. 8B Q4_K_M)
// exceeds free VRAM for all layers + KV, allow_prefix = true holds the longest contiguous prefix [0..n_gpu) and
// lm_head/output_norm in VRAM with CUDA graphs for prefix and head, leaving only [n_gpu..n_layer) on CPU.
#include "core/types.hpp"
#include "gpu_cuda/cuda_backend.hpp"

#include <cstdint>
#include <vector>

namespace winfer::cuda {

struct DenseDecoderDesc {
    struct Layer {
        const float* attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* ffn_norm = nullptr;
        const uint8_t* q = nullptr;
        const uint8_t* k = nullptr;
        const uint8_t* v = nullptr;
        const uint8_t* o = nullptr;
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
        GGMLType q_type = GGMLType::Q8_0, k_type = GGMLType::Q8_0, v_type = GGMLType::Q8_0, o_type = GGMLType::Q8_0;
        GGMLType gate_type = GGMLType::Q8_0, up_type = GGMLType::Q8_0, down_type = GGMLType::Q8_0;
    };
    uint32_t n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_kv = 0, head_dim = 0, vocab = 0, max_ctx = 0;
    float rms_eps = 1e-6f;
    const float* rope_inv_freq = nullptr; // [head_dim / 2]
    const float* output_norm = nullptr;
    const uint8_t* lm_head = nullptr;     // [vocab, n_embd]
    GGMLType lm_head_type = GGMLType::Q8_0;
    bool allow_prefix = false;            // allow partial prefix [0..n_gpu) + lm_head in VRAM when whole model doesn't fit
    uint32_t max_prefill_batch = 8;       // > kMaxBatch enables GPU prefill_prefix up to this chunk size
    uint64_t vram_budget_cap = 0;         // optional WDDM/DXGI ceiling (0 = derive from cuMemGetInfo only)
    std::vector<Layer> layers;
};

class CudaDenseDecoder {
public:
    static constexpr uint32_t kMaxBatch = 8;
    static constexpr uint32_t kArgmaxBlocks = 128;
    static constexpr uint32_t kAttnSplits = 5;
    static constexpr uint32_t kLongCtxThresh = 1024;
    CudaDenseDecoder() = default;
    ~CudaDenseDecoder();
    CudaDenseDecoder(const CudaDenseDecoder&) = delete;
    CudaDenseDecoder& operator=(const CudaDenseDecoder&) = delete;

    static Result<void> supports(const DenseDecoderDesc& d);
    static uint64_t vram_bytes(const DenseDecoderDesc& d);
    // Returns how many prefix layers [0..n_layer] + output head + KV fit in available VRAM.
    static uint32_t plan_prefix(CudaBackend& be, const DenseDecoderDesc& d);

    Result<void> init(CudaBackend& be, const DenseDecoderDesc& d);
    void shutdown();
    bool ready() const { return ready_; }
    uint32_t gpu_layers() const { return n_gpu_; }
    uint32_t max_prefill_batch() const { return max_batch_; }
    bool is_whole_model() const { return ready_ && n_gpu_ == d_.n_layer; }

    // Whole-model step (valid when gpu_layers() == n_layer).
    Result<void> step(const float* x, uint32_t pos, float* logits);
    Result<void> step_batch(const float* x, uint32_t n_tokens, uint32_t pos0, float* logits,
                            bool all_token_logits = false, uint32_t* out_argmax = nullptr);

    // Hybrid prefix+head steps (valid for any 0 < gpu_layers() <= n_layer; M <= kMaxBatch uses CUDA graphs).
    Result<void> step_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden);
    Result<void> step_head(const float* hidden, uint32_t n_tokens, float* logits,
                           bool all_token_logits = false, uint32_t* out_argmax = nullptr);

    // Chunked prefill across GPU prefix layers [0..n_gpu) for 1 <= n_tokens <= max_prefill_batch().
    Result<void> prefill_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden);

    Result<void> download_logits(float* dst, uint32_t row = 0) const;

    // Copy KV cache positions [p0, p1) between host and device (for the n_gpu GPU prefix layers).
    Result<void> upload_kv(const uint16_t* k_host, const uint16_t* v_host, uint32_t p0, uint32_t p1);
    Result<void> download_kv(uint16_t* k_host, uint16_t* v_host, uint32_t p0, uint32_t p1);

    bool using_graph() const { return graph_ok_; }
    uint64_t allocated_bytes() const { return alloc_bytes_; }
    uint64_t dispatches() const { return dispatches_; }

private:
    struct DevMat {
        CUdeviceptr ptr = 0;
        GGMLType type = GGMLType::Q8_0;
    };
    struct DevLayer {
        CUdeviceptr attn_norm = 0, q_norm = 0, k_norm = 0, ffn_norm = 0;
        bool qkv_fused = false, gu_fused = false;
        DevMat qkv, q, k, v, o, gate_up, gate, up, down;
    };

    Result<CUdeviceptr> alloc(size_t bytes);
    Result<CUdeviceptr> upload(const void* host, size_t bytes);
    Result<void> launch(CUfunction f, unsigned grid_x, unsigned grid_y, unsigned block, void** args,
                        unsigned grid_z = 1);
    Result<void> gemv_q8(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k);
    Result<void> gemv_mat(CUdeviceptr x, const DevMat& w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k,
                          bool q8k_ready = false);
    Result<void> enqueue_step(uint32_t m, uint32_t logits_mode, bool long_ctx, uint32_t phase);
    Result<void> check(CUresult r, const char* what) const;
    void destroy_graphs();

    CudaBackend* be_ = nullptr;
    const DriverApi* api_ = nullptr;
    DenseDecoderDesc d_{};
    uint32_t n_gpu_ = 0;
    uint32_t max_batch_ = kMaxBatch;
    bool ready_ = false;
    bool any_kq_ = false;
    std::vector<CUdeviceptr> allocs_;
    uint64_t alloc_bytes_ = 0;
    uint64_t dispatches_ = 0;

    std::vector<DevLayer> layers_;
    CUdeviceptr out_norm_ = 0, inv_freq_ = 0;
    DevMat lm_head_{};
    CUdeviceptr k_cache_ = 0, v_cache_ = 0;
    CUdeviceptr hidden_ = 0, xn_ = 0, qkv_ = 0, qkv_tmp_ = 0, attn_ = 0, attn_split_ = 0, proj_ = 0, gu_ = 0, mid_ = 0, logits_ = 0, pos_ = 0;
    CUdeviceptr q8k_x_ = 0, q8k_d_ = 0;
    CUdeviceptr argmax_val_ = 0, argmax_idx_ = 0, argmax_out_ = 0;
    size_t kv_layer_elems_ = 0;

    void* host_ = nullptr;
    uint32_t* host_pos_ = nullptr;
    uint32_t* host_argmax_ = nullptr;
    float* host_x_ = nullptr;
    float* host_logits_ = nullptr;

    CUfunction f_gemv_ = nullptr, f_gemv_coop1_ = nullptr, f_gemv_coop4_ = nullptr, f_gemm_ = nullptr, f_gemm_tc_ = nullptr;
    CUfunction f_kq_[3]{}, f_kq_coop1_[3]{}, f_kq_coop8_[3]{}, f_kq_gemm_[3]{}, f_kq_gemm_tc_[3]{};
    CUfunction f_kq_qkv_coop1_ = nullptr;
    CUfunction f_q8k_quant_ = nullptr, f_f16_gemv_ = nullptr, f_f16_gemm_ = nullptr;
    CUfunction f_rms_ = nullptr, f_add_rms_ = nullptr, f_rms_q8k_ = nullptr, f_add_rms_q8k_ = nullptr, f_add_ = nullptr, f_qk_ = nullptr;
    CUfunction f_attn_ = nullptr, f_attn_prefill_ = nullptr, f_attn_split_ = nullptr, f_attn_comb_ = nullptr;
    CUfunction f_swiglu_ = nullptr, f_swiglu_q8k_ = nullptr, f_swiglu_split_ = nullptr, f_pack_qkv_ = nullptr, f_argmax1_ = nullptr, f_argmax2_ = nullptr;

    bool has_gqa_split_ = false;
    bool graph_ok_ = false;
    static constexpr uint32_t kGraphSlots = kMaxBatch * 16; // 0..79 full, 80..95 prefix, 96..127 head
    bool graph_tried_[kGraphSlots]{};
    CUgraph graph_[kGraphSlots]{};
    CUgraphExec exec_[kGraphSlots]{};

    bool prof_enabled_ = false;
    uint32_t prof_steps_ = 0;
    struct ProfAccum {
        double h2d_ms = 0, rms_ms = 0, qkv_ms = 0, qk_rope_ms = 0, attn_ms = 0;
        double o_ms = 0, gu_ms = 0, swiglu_ms = 0, down_ms = 0, lm_ms = 0, d2h_ms = 0, wall_ms = 0;
    } prof_{};
    std::vector<CUevent> prof_evs_;
    void print_profile() const;
};

} // namespace winfer::cuda
