#pragma once

#include "core/types.hpp"
#include "core/gguf.hpp"
#include "core/sha256.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace winfer {

enum WpkFlags : uint32_t {
    WPK_FLAG_INPLACE        = 1u << 0,
    WPK_FLAG_HAS_EXP4_CODEC = 1u << 1,
    WPK_FLAG_HADAMARD_MODEL = 1u << 2,
};

enum WpkTensorKind : uint16_t {
    WPK_KIND_WEIGHT        = 1,
    WPK_KIND_EXPERT_BUNDLE = 2,
    WPK_KIND_NORM          = 3,
    WPK_KIND_BIAS          = 4,
    WPK_KIND_EMBEDDING     = 5,
    WPK_KIND_HADAMARD_SIGN = 6,
};

enum WpkPackType : uint16_t {
    P_IDENTITY      = 0,
    P_ROWPANEL8     = 1,
    P_EXPERT_BUNDLE = 2,
    P_BF16_EXP4     = 3,
    P_ROWPANEL8_PQ2PL = 4, // PQ2_0 RowPanel8 with bit-plane row-lane full panels (see packed_format.cpp)
    P_ROWPANEL8_KQ    = 5, // Q4_K/Q5_K/Q6_K row-lane panel superblocks (see kernels/kquant.hpp)
    P_ROWPANEL8_NVRL  = 6, // NVFP4 RowPanel8 with direct row-lane panels ([32B d][4*(V0[32], V1[32])]; tail AoS)
};

enum WpkTensorFlags : uint32_t {
    WPK_TF_HADAMARD_FOLDED          = 1u << 0,
    WPK_TF_NEEDS_INV_HADAMARD_EMBED = 1u << 1,
};

#pragma pack(push, 1)
struct WpkFooter { // fixed 4096 bytes at end of .packed file
    char     magic[8];          // "WPK1FOOT"
    uint16_t ver_major;         // 1
    uint16_t ver_minor;         // 0
    uint32_t flags;             // WpkFlags
    uint64_t file_bytes;
    uint64_t dir_off;
    uint64_t dir_bytes;
    uint64_t str_off;
    uint64_t str_bytes;
    uint64_t meta_off;
    uint64_t meta_bytes;
    uint64_t group_off;
    uint32_t n_groups;
    uint32_t n_tensors;
    uint8_t  source_sha256[32];
    uint8_t  pack_profile[16];
    uint32_t page_align;        // 4096 or 2 MiB
    uint64_t src_file_bytes;    // exact original source file length
    uint64_t src_data_offset;   // GGUF data offset
    uint64_t hdr_copy_off;      // sidecar copy of original GGUF [0..src_data_offset)
    uint64_t hdr_copy_bytes;
    uint8_t  reserved[3916];
    uint64_t footer_xxh3;       // XXH3-64 of bytes [0, 4088)
};

struct WpkTensor { // fixed 128 bytes
    uint32_t name_off;
    uint32_t name_len;
    uint16_t kind;
    uint16_t src_type;
    uint16_t pack_type;
    uint16_t ndim;
    uint64_t shape[4];
    uint32_t layer;
    uint32_t expert;            // 0xFFFFFFFF for dense
    uint32_t group_id;
    uint32_t tier_hint;
    uint64_t off;               // byte offset in .packed file
    uint64_t bytes;             // payload bytes in .packed file
    uint64_t src_off;           // original byte offset in source file
    uint64_t src_bytes;         // original byte length in source file
    uint64_t xxh3_lo;
    uint64_t xxh3_hi;
    uint32_t panel_rows;
    uint32_t kblock;
    uint32_t flags;
    uint32_t reserved;
};

struct WpkGroup {
    uint32_t group_id;
    uint32_t layer;
    uint64_t off;
    uint64_t bytes;
    uint64_t src_off;
    uint64_t src_bytes;
};
#pragma pack(pop)

static_assert(sizeof(WpkFooter) == 4096, "WpkFooter must be exactly 4096 bytes");
static_assert(offsetof(WpkFooter, footer_xxh3) == 4088, "footer_xxh3 must be at offset 4088");
static_assert(sizeof(WpkTensor) == 128, "WpkTensor must be exactly 128 bytes");

// Bijective 8-row panel pack / unpack (exact byte-preserving: packed size == src_bytes)
void pack_rowpanel8(const uint8_t* src, uint8_t* dst, uint64_t cols, uint64_t rows, GGMLType type);
// legacy_pq2: decode PQ2_0 full panels from the pre-bit-plane P_ROWPANEL8 layout.
void unpack_rowpanel8(const uint8_t* src, uint8_t* dst, uint64_t cols, uint64_t rows, GGMLType type,
                      bool legacy_pq2 = false);
// Pack type recorded for a RowPanel8-packed tensor of this GGML type.
uint16_t rowpanel8_pack_type(GGMLType type);
// Packed payload size of a RowPanel8 tensor (PTQ1_0 grows 28 -> 34 B per block when repacked).
uint64_t rowpanel8_packed_bytes(GGMLType type, uint64_t cols, uint64_t rows);

struct PackedFile {
    std::wstring path;
    WpkFooter footer{};
    std::vector<WpkGroup> groups;
    std::vector<WpkTensor> tensors;
    std::string str_table;
    std::string meta_json;

    static Result<PackedFile> open(const std::wstring& path);
    std::string_view tensor_name(const WpkTensor& t) const;
    const WpkTensor* find_tensor(std::string_view name) const;
};

struct PackStats {
    uint64_t src_bytes = 0;
    uint64_t packed_bytes = 0;
    uint64_t bytes_written = 0;
    uint32_t n_tensors = 0;
    uint32_t n_groups = 0;
    Sha256Digest source_sha256{};
    bool verified = false;
};

// Group id of per_layer_token_embd.weight (never pinned; see parse_block_layer).
constexpr uint32_t kWpkGroupPerLayerEmbd = 0x7FFF0000u;

// Split GGUFs ("<prefix>-00001-of-00003.gguf"): parses the name; false if it is not one.
bool split_gguf_name(const std::wstring& path, std::wstring& prefix, uint32_t& idx, uint32_t& count);
// The .packed path for a GGUF: same name with .packed (a split model drops its -00001-of-0000N part).
std::wstring default_packed_path(const std::wstring& gguf);
// The .packed file a GGUF opens as: an existing one next to it or in the cache folder (%LOCALAPPDATA%\ramyainfer\
// packed, ~/.cache/ramyainfer/packed), else a new one packed next to it, or in the cache folder when that folder cannot
// be written (another app's model folder, a read-only drive). The GGUF itself is never changed.
Result<std::wstring> packed_for_gguf(const std::wstring& gguf);
// Joins the parts of a split GGUF (given its first part) into one regular GGUF.
Result<void> merge_split_gguf(const std::wstring& first_part, const std::wstring& out_gguf);

// Sidecar conversion: writes out_packed next to src_gguf, verifies unpack(pack(x)) == source_sha256.
// A split GGUF (first part) is joined into a temporary single file first.
Result<PackStats> pack_gguf_sidecar(const std::wstring& src_gguf, const std::wstring& out_packed);

// Fault-injection hook for Slice 1 crash-recovery verification:
// invoked with stage_id; returning false aborts immediately to simulate a crash/kill.
using PackFaultHook = std::function<bool(uint32_t step_id)>;

// Atomic, chunked, crash-safe in-place conversion (src_gguf -> out_packed).
Result<PackStats> pack_gguf_inplace(const std::wstring& src_gguf,
                                    const std::wstring& out_packed,
                                    const PackFaultHook& fault_hook = nullptr);

// Recovers/rolls back an interrupted in-place conversion using src_gguf + ".wpkj" journal.
Result<bool> recover_inplace_journal(const std::wstring& src_gguf, const std::wstring& out_packed);

// Restores a byte-identical original GGUF from a .packed file and checks source_sha256.
Result<PackStats> unpack_to_gguf(const std::wstring& packed_path, const std::wstring& out_gguf);

} // namespace winfer
