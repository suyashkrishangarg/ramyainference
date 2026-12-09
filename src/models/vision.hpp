#pragma once
// Image input for Qwen3.5-family models: the Qwen3-VL vision tower shipped as an "mmproj" GGUF
// (clip.projector_type = qwen3vl_merger). A ViT turns 16x16-pixel patches into features, and the merger joins each
// 2x2 block of patches into one embedding of the language model's width. Runs on the CPU in FP32 with the FP16
// weights converted on the fly.
#include "core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace winfer {

class ComputePool;

// One encoded image: gh rows x gw columns of embeddings (one per 2x2 patch block), row-major.
struct VisionImage {
    std::vector<float> embd; // gh * gw * out_dim
    uint32_t gw = 0, gh = 0;
    uint64_t hash = 0;       // of the image file bytes
    double   encode_ms = 0.0;
    size_t n_tokens() const { return static_cast<size_t>(gw) * gh; }
};

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    Result<void> load(const std::wstring& mmproj_path);
    bool loaded() const { return !blocks_.empty(); }
    uint32_t out_dim() const { return out_dim_; }
    const std::wstring& path() const { return path_; }

    // Largest image area fed to the encoder (pixels); bigger images are scaled down keeping their shape.
    void set_max_pixels(uint32_t px) { max_pixels_ = px; }

    // Decodes PNG / JPEG / BMP / GIF (first frame) / TGA and encodes it.
    Result<VisionImage> encode_file(const uint8_t* data, size_t n, ComputePool& pool) const;
    // Encodes 8-bit RGB pixels (w x h, row-major).
    Result<VisionImage> encode_rgb(const uint8_t* rgb, int w, int h, ComputePool& pool) const;

private:
    struct Block {
        std::vector<uint16_t> qkv_w, out_w, up_w, down_w; // F16, [out][in]
        std::vector<float> qkv_b, out_b, up_b, down_b, ln1_w, ln1_b, ln2_w, ln2_b;
    };
    std::wstring path_;
    uint32_t hidden_ = 0, ffn_ = 0, heads_ = 0, patch_ = 16, merge_ = 2, out_dim_ = 0, grid_ = 0;
    float eps_ = 1e-6f;
    float mean_[3]{0.5f, 0.5f, 0.5f}, std_[3]{0.5f, 0.5f, 0.5f};
    uint32_t max_pixels_ = 768 * 768;
    std::vector<uint16_t> patch_w_;     // [hidden][3 * patch * patch], both temporal frames summed
    std::vector<float> patch_b_, pos_embd_, post_ln_w_, post_ln_b_;
    std::vector<uint16_t> mm0_w_, mm2_w_;
    std::vector<float> mm0_b_, mm2_b_;
    std::vector<Block> blocks_;
};

} // namespace winfer
