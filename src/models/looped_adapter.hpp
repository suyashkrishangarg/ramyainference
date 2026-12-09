#pragma once

// Looped-depth adapter for frozen hybrid Qwen3.5/3.8-architecture 27B models ("Looped Qwen3.8-27B",
// huggingface.co/sliderforthewin/Looped-Qwen3.8-27B, reference code github.com/jasontitus/loopedqwen, MIT).
//
// The base model stays frozen. Layers [core_start, core_end) run T times:
//   pass 0      : the stock layers (bit-identical to the base model when T = 1),
//   pass p >= 1 : x = WorkspaceEntry(anchor, out_{p-1}); before every core layer a CrossPassMixer adds a
//                 low-rank message from out_{p-1}; the layer's projections get pass-gated rank-16 LoRAs.
// Each pass keeps its own KV / DeltaNet state. The first `coda_lora_layers` layers after the core get plain
// LoRAs (only when T > 1). Optional LoopCD-Hidden (arXiv:2610.02185) extrapolates the last two passes.
#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace winfer {

class ComputePool;

enum class LoopLoraTarget : uint8_t {
    Qkv = 0, Alpha, Beta, SsmOut, // DeltaNet (linear attention) layers
    Q, K, V, O,                   // full-attention layers
    Up, Down,                     // MLP
    Gate, Z,                      // MLP gate, linear-attention output gate (user LoRAs only)
    Count
};

struct LoopLora {
    uint32_t in = 0, out = 0, rank = 0;
    std::vector<float> A;          // [rank, in]
    std::vector<float> B;          // [out, rank]
    std::vector<float> pass_delta; // [slots, rank] (core layers only)
    std::vector<float> rem_delta;  // [slots, rank]
    bool present() const { return rank > 0; }
};

struct LoopLayerAdapter {
    LoopLora lora[static_cast<size_t>(LoopLoraTarget::Count)];
    // CrossPassMixer (core layers only)
    bool has_mixer = false;
    uint32_t mix_rank = 0;
    std::vector<float> mix_norm, mix_a, mix_b; // [E], [r, E], [E, r]
    std::vector<float> gamma, dkappa;          // [E]
    std::vector<float> gamma_pass, gamma_rem, dkappa_pass, dkappa_rem; // [slots, E]
};

struct LoopAdapterConfig {
    uint32_t core_start = 24, core_end = 40;
    uint32_t lora_rank = 16;
    float lora_alpha = 32.0f;
    uint32_t coda_lora_layers = 12;
    uint32_t max_passes = 8;   // pass-gate tables hold max_passes - 1 slots
    int32_t t_max = -1;        // trained depth (ckpt "T_max"); clamps pass slots to t_max - 2 when set
};

class LoopAdapter {
public:
    // Loads <path>.safetensors (+ the sibling <stem>.json LoopConfig if present). n_hk / v_rep / head_dim describe
    // the DeltaNet value-head layout so HF grouped-order LoRA factors can be permuted to the engine's tiled order.
    Result<void> load(const std::wstring& path, uint32_t n_embd, uint32_t n_layer, uint32_t full_attn_interval,
                      uint32_t n_hk, uint32_t v_rep, uint32_t head_dim);

    const LoopAdapterConfig& config() const { return cfg_; }
    uint32_t core_count() const { return cfg_.core_end - cfg_.core_start; }
    bool is_core(uint32_t il) const { return il >= cfg_.core_start && il < cfg_.core_end; }
    bool is_coda_lora(uint32_t il) const { return il >= cfg_.core_end && il < cfg_.core_end + coda_count_; }
    const LoopLayerAdapter& core_layer(uint32_t il) const { return core_[il - cfg_.core_start]; }
    const LoopLayerAdapter& coda_layer(uint32_t il) const { return coda_[il - cfg_.core_end]; }
    uint64_t param_count() const { return params_; }

    // Clamped pass-gate slot for a (pass index, remaining) pair.
    uint32_t slot(int32_t idx) const;

    // out[M, E] = anchor + tanh(g_state) * (rms_match(norm_s(prev), anchor) - anchor) + g_mix * B A [norm_s(prev), norm_a(anchor)]
    void workspace_entry(ComputePool& pool, const float* anchor, const float* prev, float* out, size_t M,
                         uint32_t p_idx, uint32_t rem_idx) const;
    // x[M, E] <- x + dkappa * x + gamma * B A norm(prev)
    void mixer(ComputePool& pool, const LoopLayerAdapter& L, float* x, const float* prev, size_t M, uint32_t p_idx,
               uint32_t rem_idx) const;
    // y[M, out] += scale * B (gate * (A x)),  gate = 1 + pass_delta[p] + rem_delta[r] when `gated`
    void lora_add(ComputePool& pool, const LoopLora& l, const float* x, size_t x_stride, float* y, size_t y_stride,
                  size_t M, bool gated, uint32_t p_idx, uint32_t rem_idx) const;
    // out = rms_match(final + omega * (final - prev), final)
    static void loop_cd(const float* final_h, const float* prev_h, float* out, size_t M, size_t E, float omega);

private:
    LoopAdapterConfig cfg_;
    uint32_t E_ = 0;
    uint32_t slots_ = 0;
    uint32_t coda_count_ = 0;
    float lora_scale_ = 2.0f;
    uint64_t params_ = 0;
    std::vector<LoopLayerAdapter> core_, coda_;
    // WorkspaceEntry
    uint32_t entry_rank_ = 0;
    std::vector<float> norm_s_, norm_a_, entry_a_, entry_b_; // [E], [E], [r, 2E], [E, r]
    std::vector<float> gs_base_, gm_base_, gs_pass_, gs_rem_, gm_pass_, gm_rem_;
};

} // namespace winfer
