#pragma once

// LoRA adapters for the Qwen3.5 family, applied at run time: y = W x + scale * B (A x) on every adapted projection.
// Reads Hugging Face PEFT adapters (a folder with adapter_model.safetensors + adapter_config.json, or the
// .safetensors file itself) and llama.cpp GGUF LoRA files. Several adapters can be stacked, each with its own scale.

#include "core/types.hpp"
#include "models/looped_adapter.hpp" // LoopLoraTarget: the projections an adapter can change

#include <string>
#include <vector>

namespace winfer {

class ComputePool;

struct LoraSpec {
    std::wstring path;
    float scale = 1.0f;
};

struct LoraWeights {
    uint32_t in = 0, out = 0, rank = 0; // rank: summed over the stacked adapters
    std::vector<float> A;               // [rank, in]
    std::vector<float> Bt;              // [rank, out], B transposed with the scale folded in
    bool present() const { return rank > 0; }
};

struct LoraLayer {
    LoraWeights w[static_cast<size_t>(LoopLoraTarget::Count)];
    bool any() const {
        for (const LoraWeights& x : w) if (x.present()) return true;
        return false;
    }
};

// What the loader needs to know about the model. Linear-attention value heads: n_hk key heads, v_rep value
// heads per key head, head_dim each (Hugging Face stores them grouped, the engine tiled).
struct LoraModelDims {
    uint32_t n_layer = 0, full_attn_interval = 4, n_hk = 0, v_rep = 1, head_dim = 0;
};

struct LoraSet {
    std::vector<LoraLayer> layers; // [n_layer]
    uint64_t params = 0;
    std::string summary;           // one line per adapter, for the log
};

// Parses "file", "file:scale" or "file=scale" (the scale defaults to 1).
LoraSpec parse_lora_arg(const std::string& arg);

Result<LoraSet> load_loras(const std::vector<LoraSpec>& specs, const LoraModelDims& dims);

// y[M, out] (row stride ys) += Bt^T (A x) for x[M, in] (row stride xs).
void lora_apply(ComputePool& pool, const LoraWeights& l, const float* x, size_t xs, float* y, size_t ys, size_t M);

} // namespace winfer
