#pragma once
// The llama.cpp web UI (third_party/llama-ui), compiled in by cmake/embed_llama_ui.cmake.

#include <cstddef>

namespace winfer {

struct UiAsset {
    const char* path;          // "/index.html", "/_app/immutable/..."
    const unsigned char* gz;   // gzip-compressed file contents
    size_t gz_size;
    const char* mime;
    const char* etag;          // quoted
};

extern const UiAsset kUiAssets[];
extern const size_t kUiAssetCount;

} // namespace winfer
