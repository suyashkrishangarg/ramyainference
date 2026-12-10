#include "core/packed_format.hpp"
#include "kernels/kquant.hpp"

#include "platform/os.hpp"
#include <xxhash.h>
#include <cstdlib>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <map>

namespace winfer {

namespace {

// 3-D expert tensors [cols, rows, n_expert] (sidecar only) pack as n_expert stacked matrices: with
// rows % 8 == 0 no panel straddles two experts, so expert e's panels start at e * packed_bytes(cols, rows).
bool is_rowpanel8_candidate(const GGUFTensorInfo& t, bool allow_3d = false) {
    if (t.ndims == 3) {
        if (!allow_3d || (t.dims[1] % 8) != 0) return false;
    } else if (t.ndims != 2 || t.dims[1] < 8) {
        return false;
    }
    if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") return false; // row gathers
    const auto tr = ggml_type_traits(t.type);
    if (t.type == GGMLType::PTQ1_0 && (t.dims[1] % 8) != 0) return false; // repack needs whole panels
    if (is_kquant(t.type) && (t.dims[1] % 8) != 0) return false;
    return tr.block_bytes > 0 && (t.dims[0] % tr.block_elems == 0);
}

uint64_t panel_rows_of(const uint64_t* dims, uint32_t ndims) {
    return dims[1] * (ndims >= 3 ? dims[2] : 1);
}

uint32_t parse_block_layer(std::string_view name, uint32_t& group_layer) {
    if (name.rfind("blk.", 0) == 0) {
        size_t p = 4;
        uint32_t l = 0;
        while (p < name.size() && name[p] >= '0' && name[p] <= '9') {
            l = l * 10 + static_cast<uint32_t>(name[p] - '0');
            ++p;
        }
        if (p > 4 && p < name.size() && name[p] == '.') {
            group_layer = l;
            return l + 1; // group 0 reserved for global/head tensors
        }
    }
    group_layer = 0xFFFFFFFFu;
    // The n-gram embedding table (Qwen4 PLE, ~11 GB) gets a group of its own so group 0 (pinned head tensors)
    // stays small; rows are read on demand.
    if (name == "per_layer_token_embd.weight") return kWpkGroupPerLayerEmbd;
    return 0;
}

Result<void> write_all(HANDLE h, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (bytes > 0) {
        DWORD chunk = static_cast<DWORD>((std::min)(bytes, size_t(64 * 1024 * 1024)));
        DWORD written = 0;
        if (!WriteFile(h, p, chunk, &written, nullptr) || written != chunk) {
            return fail("WriteFile failed (error " + std::to_string(GetLastError()) + ")");
        }
        p += chunk;
        bytes -= chunk;
    }
    return {};
}

Result<void> read_at(HANDLE h, uint64_t offset, void* dst, size_t bytes) {
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        return fail("SetFilePointerEx failed");
    }
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (bytes > 0) {
        DWORD chunk = static_cast<DWORD>((std::min)(bytes, size_t(64 * 1024 * 1024)));
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, nullptr) || got != chunk) {
            return fail("ReadFile failed at offset " + std::to_string(offset));
        }
        p += chunk;
        bytes -= chunk;
        offset += chunk;
    }
    return {};
}

Result<void> write_at(HANDLE h, uint64_t offset, const void* src, size_t bytes) {
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        return fail("SetFilePointerEx failed for write_at");
    }
    return write_all(h, src, bytes);
}

Result<void> posix_replace_rename(const std::wstring& src, const std::wstring& dst) {
#ifndef _WIN32
    if (!MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return fail("Failed to rename " + std::string("source -> packed"));
    }
    return {};
#else
    HANDLE h = CreateFileW(src.c_str(), DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        const size_t bytes_len = dst.size() * sizeof(wchar_t);
        std::vector<uint8_t> buf(sizeof(FILE_RENAME_INFO) + bytes_len + sizeof(wchar_t), 0);
        auto* info = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
        info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
        info->RootDirectory = nullptr;
        info->FileNameLength = static_cast<DWORD>(bytes_len);
        std::memcpy(info->FileName, dst.data(), bytes_len);
        BOOL ok = SetFileInformationByHandle(h, FileRenameInfoEx, info, static_cast<DWORD>(buf.size()));
        CloseHandle(h);
        if (ok) return {};
    }
    if (!MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return fail("Failed to rename " + std::string("source -> packed"));
    }
    return {};
#endif
}

uint64_t compute_footer_xxh3(const WpkFooter& f) {
    return XXH3_64bits(&f, offsetof(WpkFooter, footer_xxh3));
}

Result<void> verify_packed_hash(const PackedFile& pf, const Sha256Digest& expected) {
    HANDLE h = CreateFileW(pf.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return fail("Cannot reopen .packed for SHA-256 verify");

    Sha256Hasher hasher;
    if (auto r = hasher.init(); !r) { CloseHandle(h); return r.error(); }

    const uint64_t data_off = pf.footer.src_data_offset;
    const uint64_t src_size = pf.footer.src_file_bytes;
    const bool inplace = (pf.footer.flags & WPK_FLAG_INPLACE) != 0;

    // 1. Hash original GGUF header [0 .. data_off)
    std::vector<uint8_t> hdr(static_cast<size_t>(data_off));
    const uint64_t hdr_read_off = inplace ? 0ull : pf.footer.hdr_copy_off;
    if (auto r = read_at(h, hdr_read_off, hdr.data(), hdr.size()); !r) {
        CloseHandle(h);
        return r.error();
    }
    if (auto r = hasher.update(hdr.data(), hdr.size()); !r) {
        CloseHandle(h);
        return r.error();
    }

    // 2. Stream tensors in ascending src_off order, hashing inter-tensor alignment zero-pads if any.
    std::vector<const WpkTensor*> ordered;
    ordered.reserve(pf.tensors.size());
    for (const auto& t : pf.tensors) ordered.push_back(&t);
    std::sort(ordered.begin(), ordered.end(), [](const WpkTensor* a, const WpkTensor* b) {
        return a->src_off < b->src_off;
    });

    uint64_t cursor = data_off;
    std::vector<uint8_t> packed_buf;
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> zero_pad(4096, 0);

    for (const WpkTensor* t : ordered) {
        if (t->src_off > cursor) {
            uint64_t gap = t->src_off - cursor;
            while (gap > 0) {
                size_t chunk = static_cast<size_t>((std::min)(gap, static_cast<uint64_t>(zero_pad.size())));
                if (inplace) {
                    if (auto r = read_at(h, cursor, zero_pad.data(), chunk); !r) { CloseHandle(h); return r.error(); }
                    if (auto r = hasher.update(zero_pad.data(), chunk); !r) { CloseHandle(h); return r.error(); }
                } else {
                    std::fill(zero_pad.begin(), zero_pad.begin() + chunk, 0);
                    if (auto r = hasher.update(zero_pad.data(), chunk); !r) { CloseHandle(h); return r.error(); }
                }
                cursor += chunk;
                gap -= chunk;
            }
        }
        packed_buf.resize(static_cast<size_t>(t->bytes));
        if (auto r = read_at(h, t->off, packed_buf.data(), packed_buf.size()); !r) {
            CloseHandle(h);
            return r.error();
        }
        const XXH128_hash_t xh = XXH3_128bits(packed_buf.data(), packed_buf.size());
        if (xh.low64 != t->xxh3_lo || xh.high64 != t->xxh3_hi) {
            CloseHandle(h);
            return fail("XXH3-128 checksum mismatch on packed tensor");
        }
        if (t->pack_type == P_ROWPANEL8 || t->pack_type == P_ROWPANEL8_PQ2PL || t->pack_type == P_ROWPANEL8_KQ || t->pack_type == P_ROWPANEL8_NVRL) {
            raw_buf.resize(static_cast<size_t>(t->src_bytes));
            unpack_rowpanel8(packed_buf.data(), raw_buf.data(), t->shape[0], panel_rows_of(t->shape, t->ndim),
                             static_cast<GGMLType>(t->src_type),
                             t->pack_type == P_ROWPANEL8);
            if (auto r = hasher.update(raw_buf.data(), raw_buf.size()); !r) {
                CloseHandle(h);
                return r.error();
            }
        } else {
            if (auto r = hasher.update(packed_buf.data(), packed_buf.size()); !r) {
                CloseHandle(h);
                return r.error();
            }
        }
        cursor = t->src_off + t->src_bytes;
    }

    if (src_size > cursor) {
        uint64_t tail = src_size - cursor;
        while (tail > 0) {
            size_t chunk = static_cast<size_t>((std::min)(tail, static_cast<uint64_t>(zero_pad.size())));
            if (inplace) {
                if (auto r = read_at(h, cursor, zero_pad.data(), chunk); !r) { CloseHandle(h); return r.error(); }
            } else {
                std::fill(zero_pad.begin(), zero_pad.begin() + chunk, 0);
            }
            if (auto r = hasher.update(zero_pad.data(), chunk); !r) { CloseHandle(h); return r.error(); }
            cursor += chunk;
            tail -= chunk;
        }
    }
    CloseHandle(h);

    auto digest = hasher.finish();
    if (!digest) return digest.error();
    if (*digest != expected) {
        return fail("Packed stream-unpack SHA-256 verification failed: " + sha256_hex(*digest) +
                    " != " + sha256_hex(expected));
    }
    return {};
}

// Journal binary structures for crash-safe --pack-inplace
#pragma pack(push, 1)
struct WpkJournalHeader {
    char     magic[8];        // "WPKJRNL1"
    uint64_t src_file_bytes;
    uint64_t src_data_offset;
    uint32_t n_groups;
    uint32_t pad;
    uint8_t  source_sha256[32];
};

enum WpkJournalGroupState : uint32_t {
    JGRP_PENDING   = 0,
    JGRP_JOURNALED = 1,
    JGRP_COMMITTED = 2,
};

struct WpkJournalGroupEntry {
    uint32_t group_id;
    uint32_t state;
    uint64_t src_off;
    uint64_t src_bytes;
    uint64_t j_backup_off;
};
#pragma pack(pop)

} // namespace

namespace {


// PTQ1_0 (28 B / 128 weights): qs[0..15] hold weights n*16+m (5 base-3 trits per byte, most significant
// first), qs[16..23] weights 80+n*8+m, qh[0..1] weights 120+n*2+m (4 trits + a zero trit), fp16 d last.
// Bytes store ceil(t * 256 / 243) so that trit n = ((uint8_t)(b * 3^n) * 3) >> 8 (TQ1_0 scheme).
constexpr uint8_t kPow3[6] = {1, 3, 9, 27, 81, 243};

void ptq1_decode_codes(const uint8_t* blk, uint8_t* u /*128 codes 0..2*/) {
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 16; ++m)
            u[n * 16 + m] = static_cast<uint8_t>((static_cast<uint16_t>(static_cast<uint8_t>(blk[m] * kPow3[n])) * 3) >> 8);
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 8; ++m)
            u[80 + n * 8 + m] = static_cast<uint8_t>((static_cast<uint16_t>(static_cast<uint8_t>(blk[16 + m] * kPow3[n])) * 3) >> 8);
    for (int n = 0; n < 4; ++n)
        for (int m = 0; m < 2; ++m)
            u[120 + n * 2 + m] = static_cast<uint8_t>((static_cast<uint16_t>(static_cast<uint8_t>(blk[24 + m] * kPow3[n])) * 3) >> 8);
}

void ptq1_encode_codes(const uint8_t* u, uint8_t* blk) {
    auto enc = [](uint16_t q) { return static_cast<uint8_t>((q * 256 + 242) / 243); };
    for (int m = 0; m < 16; ++m) {
        uint16_t q = 0;
        for (int n = 0; n < 5; ++n) q = static_cast<uint16_t>(q * 3 + u[n * 16 + m]);
        blk[m] = enc(q);
    }
    for (int m = 0; m < 8; ++m) {
        uint16_t q = 0;
        for (int n = 0; n < 5; ++n) q = static_cast<uint16_t>(q * 3 + u[80 + n * 8 + m]);
        blk[16 + m] = enc(q);
    }
    for (int m = 0; m < 2; ++m) {
        uint16_t q = 0;
        for (int n = 0; n < 4; ++n) q = static_cast<uint16_t>(q * 3 + u[120 + n * 2 + m]);
        blk[24 + m] = enc(static_cast<uint16_t>(q * 3));
    }
}

template <bool kPack>
void rowpanel8_group_xform(uint8_t* raw_base, size_t raw_row_bytes,
                           uint8_t* packed_ptr, size_t base_r, size_t lanes,
                           size_t n_kb, size_t kb_bytes, GGMLType type, bool legacy_pq2) {
    if (type == GGMLType::Q8_0) {
        // SoA per 32-col K-block: [uint16_t d[lanes]] followed by [int8_t qs[lanes][32] ^ 0x80].
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const size_t kb_off = kb * 34;
            uint8_t* kp = packed_ptr + kb * lanes * 34;
            uint16_t* p_d = reinterpret_cast<uint16_t*>(kp);
            uint8_t*  p_q = kp + lanes * 2;
            for (size_t lane = 0; lane < lanes; ++lane) {
                uint8_t* blk = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
                if constexpr (kPack) {
                    std::memcpy(&p_d[lane], blk, 2);
                    for (size_t i = 0; i < 32; ++i) p_q[lane * 32 + i] = static_cast<uint8_t>(blk[2 + i] ^ 0x80u);
                } else {
                    std::memcpy(blk, &p_d[lane], 2);
                    for (size_t i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(p_q[lane * 32 + i] ^ 0x80u);
                }
            }
        }
        return;
    }
    if (type == GGMLType::Q4_0) {
        // SoA per 32-col K-block: [uint16_t d[lanes]] followed by [uint8_t qs[lanes][16]].
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const size_t kb_off = kb * 18;
            uint8_t* kp = packed_ptr + kb * lanes * 18;
            uint16_t* p_d = reinterpret_cast<uint16_t*>(kp);
            uint8_t*  p_q = kp + lanes * 2;
            for (size_t lane = 0; lane < lanes; ++lane) {
                uint8_t* blk = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
                if constexpr (kPack) {
                    std::memcpy(&p_d[lane], blk, 2);
                    std::memcpy(p_q + lane * 16, blk + 2, 16);
                } else {
                    std::memcpy(blk, &p_d[lane], 2);
                    std::memcpy(blk + 2, p_q + lane * 16, 16);
                }
            }
        }
        return;
    }
    if (type == GGMLType::PTQ1_0 && lanes == 8) {
        // Lossless repack into the PQ2_0 bit-plane panel layout (34 B per row-block instead of 28 B).
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const size_t kb_off = kb * 28;
            uint8_t* kp = packed_ptr + kb * 8 * 34;
            uint16_t* p_d = reinterpret_cast<uint16_t*>(kp);
            uint8_t*  p_v = kp + 16;
            if constexpr (kPack) std::memset(p_v, 0, 256);
            for (size_t lane = 0; lane < 8; ++lane) {
                uint8_t* blk = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
                uint8_t u[128];
                if constexpr (kPack) {
                    std::memcpy(&p_d[lane], blk + 26, 2);
                    ptq1_decode_codes(blk, u);
                }
                for (size_t c = 0; c < 128; ++c) {
                    const size_t idx = (c >> 5) * 8 + ((c >> 2) & 7);
                    uint8_t& vb = p_v[(idx >> 2) * 32 + lane * 4 + (c & 3)];
                    const unsigned vsh = static_cast<unsigned>(2 * (idx & 3));
                    if constexpr (kPack) vb = static_cast<uint8_t>(vb | (u[c] << vsh));
                    else u[c] = static_cast<uint8_t>((vb >> vsh) & 3u);
                }
                if constexpr (!kPack) {
                    ptq1_encode_codes(u, blk);
                    std::memcpy(blk + 26, &p_d[lane], 2);
                }
            }
        }
        return;
    }
    if (type == GGMLType::PQ2_0 && lanes == 8 && !legacy_pq2) {
        // Bit-plane layout (P_ROWPANEL8_PQ2PL) per 128-col K-block: [uint16_t d[8]] then 8 vectors V[m][32].
        // Code of (row, col) lives in byte (row*4 + p) of V[m], bits 2j..2j+1, where
        //   s = col/32, b = (col%32)/4, p = col%4, idx = s*8 + b, m = idx/4, j = idx%4.
        // So (V[m] >> 2j) & 3 is the row-lane u8 tile for (s, b) = (m/2, 4*(m&1) + j).
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const size_t kb_off = kb * 34;
            uint8_t* kp = packed_ptr + kb * 8 * 34;
            uint16_t* p_d = reinterpret_cast<uint16_t*>(kp);
            uint8_t*  p_v = kp + 16;
            if constexpr (kPack) std::memset(p_v, 0, 256);
            for (size_t lane = 0; lane < 8; ++lane) {
                uint8_t* blk = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
                if constexpr (kPack) std::memcpy(&p_d[lane], blk, 2);
                else { std::memcpy(blk, &p_d[lane], 2); std::memset(blk + 2, 0, 32); }
                for (size_t c = 0; c < 128; ++c) {
                    const size_t idx = (c >> 5) * 8 + ((c >> 2) & 7);
                    uint8_t& vb = p_v[(idx >> 2) * 32 + lane * 4 + (c & 3)];
                    const unsigned vsh = static_cast<unsigned>(2 * (idx & 3));
                    const unsigned rsh = static_cast<unsigned>(2 * (c & 3));
                    if constexpr (kPack) vb = static_cast<uint8_t>(vb | (((blk[2 + (c >> 2)] >> rsh) & 3u) << vsh));
                    else blk[2 + (c >> 2)] = static_cast<uint8_t>(blk[2 + (c >> 2)] | (((vb >> vsh) & 3u) << rsh));
                }
            }
        }
        return;
    }
    if (type == GGMLType::NVFP4 && lanes == 8 && !legacy_pq2) {
        // Direct row-lane layout (P_ROWPANEL8_NVRL) per 64-col K-block (288 B):
        //   [32 B]: d[s=0..3][lane=0..7] UE4M3 scales
        //   [4 x 64 B]: for s=0..3, V0[32] then V1[32], where:
        //     V0[lane*4 + p] = raw blk.qs[s*8 + 0 + p] (low nibble = col s*16+p,   high nibble = col s*16+8+p)
        //     V1[lane*4 + p] = raw blk.qs[s*8 + 4 + p] (low nibble = col s*16+4+p, high nibble = col s*16+12+p)
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const size_t kb_off = kb * 36;
            uint8_t* kp  = packed_ptr + kb * 8 * 36;
            uint8_t* p_d = kp;
            uint8_t* p_v = kp + 32;
            for (size_t lane = 0; lane < 8; ++lane) {
                uint8_t* blk = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
                for (size_t s = 0; s < 4; ++s) {
                    uint8_t* vs = p_v + s * 64;
                    if constexpr (kPack) {
                        p_d[s * 8 + lane] = blk[s];
                        std::memcpy(vs + 0  + lane * 4, blk + 4 + s * 8 + 0, 4);
                        std::memcpy(vs + 32 + lane * 4, blk + 4 + s * 8 + 4, 4);
                    } else {
                        blk[s] = p_d[s * 8 + lane];
                        std::memcpy(blk + 4 + s * 8 + 0, vs + 0  + lane * 4, 4);
                        std::memcpy(blk + 4 + s * 8 + 4, vs + 32 + lane * 4, 4);
                    }
                }
            }
        }
        return;
    }
    if (type == GGMLType::PQ2_0) {
        // Legacy SoA per 128-col K-block (tail panels, and P_ROWPANEL8 files written before the bit-plane
        // layout): [uint16_t d[lanes]], then 4 sub-blocks s=0..3 of [uint8_t qs[lanes][8]].
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const size_t kb_off = kb * 34;
            uint8_t* kp = packed_ptr + kb * lanes * 34;
            uint16_t* p_d = reinterpret_cast<uint16_t*>(kp);
            uint8_t*  p_q = kp + lanes * 2;
            for (size_t lane = 0; lane < lanes; ++lane) {
                uint8_t* blk = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
                if constexpr (kPack) {
                    std::memcpy(&p_d[lane], blk, 2);
                    for (size_t s = 0; s < 4; ++s) {
                        std::memcpy(p_q + s * (lanes * 8) + lane * 8, blk + 2 + s * 8, 8);
                    }
                } else {
                    std::memcpy(blk, &p_d[lane], 2);
                    for (size_t s = 0; s < 4; ++s) {
                        std::memcpy(blk + 2 + s * 8, p_q + s * (lanes * 8) + lane * 8, 8);
                    }
                }
            }
        }
        return;
    }
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const size_t kb_off = kb * kb_bytes;
        uint8_t* kp = packed_ptr + kb * lanes * kb_bytes;
        for (size_t lane = 0; lane < lanes; ++lane) {
            uint8_t* raw = raw_base + (base_r + lane) * raw_row_bytes + kb_off;
            if constexpr (kPack) std::memcpy(kp + lane * kb_bytes, raw, kb_bytes);
            else                std::memcpy(raw, kp + lane * kb_bytes, kb_bytes);
        }
    }
}

template <bool kPack>
void rowpanel8_run(uint8_t* raw_base, uint8_t* packed_base, uint64_t cols, uint64_t rows, GGMLType type,
                   bool legacy_pq2) {
    const auto tr = ggml_type_traits(type);
    const size_t kb_bytes = tr.block_bytes;
    const size_t n_kb = static_cast<size_t>(cols / tr.block_elems);
    const size_t row_bytes = n_kb * kb_bytes;
    const size_t full_panels = static_cast<size_t>(rows / 8);
    const size_t tail_rows = static_cast<size_t>(rows % 8);

    size_t packed_off = 0;
    for (size_t p = 0; p < full_panels; ++p) {
        rowpanel8_group_xform<kPack>(raw_base, row_bytes, packed_base + packed_off, p * 8, 8, n_kb, kb_bytes, type, legacy_pq2);
        packed_off += n_kb * 8 * ((type == GGMLType::PTQ1_0) ? size_t(34) : kb_bytes);
    }
    if (tail_rows > 0) {
        rowpanel8_group_xform<kPack>(raw_base, row_bytes, packed_base + packed_off, full_panels * 8, tail_rows, n_kb, kb_bytes, type, legacy_pq2);
    }
}

} // namespace

void pack_rowpanel8(const uint8_t* src, uint8_t* dst, uint64_t cols, uint64_t rows, GGMLType type) {
    if (is_kquant(type)) {
        const size_t n_sb = static_cast<size_t>(cols / 256);
        const size_t row_bytes = ggml_row_bytes(type, cols);
        const size_t pb = n_sb * kq_panel_sb_bytes(type);
        for (uint64_t p = 0; p < rows / 8; ++p) kq_pack_panel(src + p * 8 * row_bytes, row_bytes, dst + p * pb, n_sb, type);
        return;
    }
    rowpanel8_run<true>(const_cast<uint8_t*>(src), dst, cols, rows, type, false);
}

void unpack_rowpanel8(const uint8_t* src, uint8_t* dst, uint64_t cols, uint64_t rows, GGMLType type,
                      bool legacy_pq2) {
    if (is_kquant(type)) {
        const size_t n_sb = static_cast<size_t>(cols / 256);
        const size_t row_bytes = ggml_row_bytes(type, cols);
        const size_t pb = n_sb * kq_panel_sb_bytes(type);
        for (uint64_t p = 0; p < rows / 8; ++p) kq_unpack_panel(src + p * pb, dst + p * 8 * row_bytes, row_bytes, n_sb, type);
        return;
    }
    rowpanel8_run<false>(dst, const_cast<uint8_t*>(src), cols, rows, type, legacy_pq2);
}

uint16_t rowpanel8_pack_type(GGMLType type) {
    if (is_kquant(type)) return P_ROWPANEL8_KQ;
    if (type == GGMLType::PQ2_0 || type == GGMLType::PTQ1_0) return P_ROWPANEL8_PQ2PL;
    if (type == GGMLType::NVFP4) return P_ROWPANEL8_NVRL;
    return P_ROWPANEL8;
}

uint64_t rowpanel8_packed_bytes(GGMLType type, uint64_t cols, uint64_t rows) {
    if (is_kquant(type)) return (rows / 8) * (cols / 256) * kq_panel_sb_bytes(type);
    const auto tr = ggml_type_traits(type);
    const uint64_t n_kb = cols / tr.block_elems;
    return rows * n_kb * ((type == GGMLType::PTQ1_0) ? 34u : tr.block_bytes);
}

Result<PackedFile> PackedFile::open(const std::wstring& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return fail("Cannot open .packed file");
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || static_cast<uint64_t>(fsz.QuadPart) < sizeof(WpkFooter)) {
        CloseHandle(h);
        return fail(".packed file too small");
    }
    const uint64_t total_bytes = static_cast<uint64_t>(fsz.QuadPart);
    PackedFile pf;
    pf.path = path;

    if (auto r = read_at(h, total_bytes - sizeof(WpkFooter), &pf.footer, sizeof(WpkFooter)); !r) {
        CloseHandle(h);
        return r.error();
    }
    if (std::memcmp(pf.footer.magic, "WPK1FOOT", 8) != 0) {
        CloseHandle(h);
        return fail("Bad .packed footer magic");
    }
    if (pf.footer.file_bytes != total_bytes) {
        CloseHandle(h);
        return fail(".packed file size mismatch");
    }
    if (compute_footer_xxh3(pf.footer) != pf.footer.footer_xxh3) {
        CloseHandle(h);
        return fail(".packed footer XXH3 checksum mismatch");
    }

    pf.groups.resize(pf.footer.n_groups);
    if (pf.footer.n_groups > 0) {
        if (auto r = read_at(h, pf.footer.group_off, pf.groups.data(), pf.groups.size() * sizeof(WpkGroup)); !r) {
            CloseHandle(h); return r.error();
        }
    }
    pf.tensors.resize(pf.footer.n_tensors);
    if (pf.footer.n_tensors > 0) {
        if (auto r = read_at(h, pf.footer.dir_off, pf.tensors.data(), pf.footer.dir_bytes); !r) {
            CloseHandle(h); return r.error();
        }
    }
    pf.str_table.resize(static_cast<size_t>(pf.footer.str_bytes));
    if (pf.footer.str_bytes > 0) {
        if (auto r = read_at(h, pf.footer.str_off, pf.str_table.data(), pf.str_table.size()); !r) {
            CloseHandle(h); return r.error();
        }
    }
    pf.meta_json.resize(static_cast<size_t>(pf.footer.meta_bytes));
    if (pf.footer.meta_bytes > 0) {
        if (auto r = read_at(h, pf.footer.meta_off, pf.meta_json.data(), pf.meta_json.size()); !r) {
            CloseHandle(h); return r.error();
        }
    }
    CloseHandle(h);
    return pf;
}

std::string_view PackedFile::tensor_name(const WpkTensor& t) const {
    if (static_cast<size_t>(t.name_off) + t.name_len > str_table.size()) return {};
    return std::string_view(str_table.data() + t.name_off, t.name_len);
}

const WpkTensor* PackedFile::find_tensor(std::string_view name) const {
    for (const auto& t : tensors) {
        if (tensor_name(t) == name) return &t;
    }
    return nullptr;
}

bool split_gguf_name(const std::wstring& path, std::wstring& prefix, uint32_t& idx, uint32_t& count) {
    // "<prefix>-00001-of-00003.gguf"
    static const std::wstring kTail = L".gguf";
    constexpr size_t kLen = 20; // "-NNNNN-of-MMMMM.gguf"
    if (path.size() <= kLen || !path.ends_with(kTail)) return false;
    const std::wstring s = path.substr(path.size() - kLen);
    if (s[0] != L'-' || s.compare(6, 4, L"-of-") != 0) return false;
    uint32_t a = 0, b = 0;
    for (size_t i = 1; i < 6; ++i) { if (s[i] < L'0' || s[i] > L'9') return false; a = a * 10 + uint32_t(s[i] - L'0'); }
    for (size_t i = 10; i < 15; ++i) { if (s[i] < L'0' || s[i] > L'9') return false; b = b * 10 + uint32_t(s[i] - L'0'); }
    if (a == 0 || b == 0 || a > b) return false;
    prefix = path.substr(0, path.size() - kLen);
    idx = a;
    count = b;
    return true;
}

std::wstring default_packed_path(const std::wstring& gguf) {
    std::wstring prefix;
    uint32_t idx = 0, cnt = 0;
    if (split_gguf_name(gguf, prefix, idx, cnt) && cnt > 1) return prefix + L".packed";
    std::filesystem::path p(gguf);
    p.replace_extension(L".packed");
    return p.wstring();
}

namespace {
std::filesystem::path packed_cache_dir() {
#ifdef _WIN32
    if (const wchar_t* la = _wgetenv(L"LOCALAPPDATA"); la && *la) return std::filesystem::path(la) / L"ramyainfer" / L"packed";
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return std::filesystem::path(x) / "ramyainfer" / "packed";
    if (const char* h = std::getenv("HOME"); h && *h) return std::filesystem::path(h) / ".cache" / "ramyainfer" / "packed";
#endif
    return {};
}

// Cache name: the model's name plus a hash of its full path and size, so two files with the same name differ.
std::filesystem::path cached_packed_path(const std::wstring& gguf) {
    const std::filesystem::path dir = packed_cache_dir();
    if (dir.empty()) return {};
    std::error_code ec;
    const std::filesystem::path abs = std::filesystem::absolute(gguf, ec);
    const std::wstring key = (ec ? std::filesystem::path(gguf) : abs).wstring() + L"|" +
                             std::to_wstring(std::filesystem::file_size(gguf, ec));
    const uint64_t h = XXH3_64bits(key.data(), key.size() * sizeof(wchar_t));
    wchar_t hex[17];
    std::swprintf(hex, 17, L"%016llx", static_cast<unsigned long long>(h));
    return dir / (std::filesystem::path(default_packed_path(gguf)).stem().wstring() + L"-" + std::wstring(hex, 8) + L".packed");
}
} // namespace

Result<std::wstring> packed_for_gguf(const std::wstring& gguf) {
    std::error_code ec;
    const std::wstring sib = default_packed_path(gguf);
    if (std::filesystem::exists(sib, ec)) return sib;
    const std::filesystem::path alt = cached_packed_path(gguf);
    if (!alt.empty() && std::filesystem::exists(alt, ec)) return alt.wstring();
    auto r = pack_gguf_sidecar(gguf, sib);
    if (r) return sib;
    if (alt.empty()) return r.error();
    std::filesystem::create_directories(alt.parent_path(), ec);
    std::fprintf(stderr, "Cannot write next to the model (%s); packing into %s instead.\n", r.error().message.c_str(),
                 alt.parent_path().string().c_str());
    if (auto r2 = pack_gguf_sidecar(gguf, alt.wstring()); !r2) return r2.error();
    return alt.wstring();
}

namespace {
// Skips one GGUF metadata value of type t at p (bounds-checked against end). Returns false on malformed input.
bool skip_gguf_value(const uint8_t*& p, const uint8_t* end, uint32_t t) {
    auto need = [&](size_t n) { return size_t(end - p) >= n; };
    static const uint8_t kSize[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12) return false;
    if (t == 8) {
        if (!need(8)) return false;
        uint64_t n; std::memcpy(&n, p, 8); p += 8;
        if (!need(n)) return false;
        p += n;
        return true;
    }
    if (t == 9) {
        if (!need(12)) return false;
        uint32_t et; uint64_t n;
        std::memcpy(&et, p, 4); std::memcpy(&n, p + 4, 8); p += 12;
        if (et == 8 || et == 9) {
            for (uint64_t i = 0; i < n; ++i) if (!skip_gguf_value(p, end, et)) return false;
            return true;
        }
        if (et > 12) return false;
        const uint64_t bytes = n * kSize[et];
        if (!need(bytes)) return false;
        p += bytes;
        return true;
    }
    if (!need(kSize[t])) return false;
    p += kSize[t];
    return true;
}
} // namespace

Result<void> merge_split_gguf(const std::wstring& first_part, const std::wstring& out_gguf) {
    std::wstring prefix;
    uint32_t idx = 0, cnt = 0;
    if (!split_gguf_name(first_part, prefix, idx, cnt) || cnt < 2) return fail("Not a split GGUF name (-00001-of-0000N.gguf)");
    if (idx != 1) return fail("Pass the first part of a split GGUF (-00001-of-...)");
    auto part_path = [&](uint32_t i) {
        wchar_t buf[32];
        std::swprintf(buf, 32, L"-%05u-of-%05u.gguf", i, cnt);
        return prefix + buf;
    };
    std::vector<GGUFFile> parts;
    for (uint32_t i = 1; i <= cnt; ++i) {
        auto g = GGUFFile::open(part_path(i));
        if (!g) return fail("Cannot open split part " + std::to_string(i) + " of " + std::to_string(cnt) + ": " + g.error().message);
        parts.push_back(std::move(*g));
    }
    const uint64_t align = parts[0].alignment ? parts[0].alignment : 32;

    // Part 1's metadata minus the split.* keys, copied byte for byte.
    HANDLE h1 = CreateFileW(parts[0].path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h1 == INVALID_HANDLE_VALUE) return fail("Cannot open split part 1");
    std::vector<uint8_t> hdr(static_cast<size_t>(parts[0].data_offset));
    auto rr = read_at(h1, 0, hdr.data(), hdr.size());
    CloseHandle(h1);
    if (!rr) return rr.error();
    if (hdr.size() < 24 || std::memcmp(hdr.data(), "GGUF", 4) != 0) return fail("Split part 1 is not a GGUF file");
    uint32_t version; uint64_t n_kv;
    std::memcpy(&version, hdr.data() + 4, 4);
    std::memcpy(&n_kv, hdr.data() + 16, 8);
    const uint8_t* p = hdr.data() + 24;
    const uint8_t* end = hdr.data() + hdr.size();
    std::vector<uint8_t> kv_out;
    uint64_t kv_kept = 0;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const uint8_t* rec = p;
        if (size_t(end - p) < 8) return fail("Malformed split GGUF metadata");
        uint64_t klen; std::memcpy(&klen, p, 8);
        if (size_t(end - p) < 12 + klen) return fail("Malformed split GGUF metadata");
        const std::string key(reinterpret_cast<const char*>(p + 8), static_cast<size_t>(klen));
        p += 8 + klen;
        uint32_t t; std::memcpy(&t, p, 4); p += 4;
        if (!skip_gguf_value(p, end, t)) return fail("Malformed split GGUF metadata value: " + key);
        if (key.rfind("split.", 0) == 0) continue;
        kv_out.insert(kv_out.end(), rec, p);
        ++kv_kept;
    }

    // Tensor directory over all parts, data laid out in part order.
    std::vector<uint8_t> dir;
    auto put = [&](const void* d, size_t n) { const uint8_t* b = static_cast<const uint8_t*>(d); dir.insert(dir.end(), b, b + n); };
    uint64_t n_tensors = 0, cursor = 0;
    for (const GGUFFile& g : parts) {
        for (const GGUFTensorInfo& t : g.tensors) {
            const uint64_t nl = t.name.size();
            put(&nl, 8); put(t.name.data(), t.name.size());
            put(&t.ndims, 4);
            for (uint32_t d = 0; d < t.ndims; ++d) put(&t.dims[d], 8);
            const uint32_t ty = static_cast<uint32_t>(t.type);
            put(&ty, 4);
            cursor = align_up(cursor, align);
            put(&cursor, 8);
            cursor += t.byte_size;
            ++n_tensors;
        }
    }
    std::vector<uint8_t> head;
    head.insert(head.end(), hdr.data(), hdr.data() + 8); // magic + version
    head.insert(head.end(), reinterpret_cast<const uint8_t*>(&n_tensors), reinterpret_cast<const uint8_t*>(&n_tensors) + 8);
    head.insert(head.end(), reinterpret_cast<const uint8_t*>(&kv_kept), reinterpret_cast<const uint8_t*>(&kv_kept) + 8);
    head.insert(head.end(), kv_out.begin(), kv_out.end());
    head.insert(head.end(), dir.begin(), dir.end());
    head.resize(static_cast<size_t>(align_up(head.size(), align)), 0);

    const std::wstring tmp = out_gguf + L".tmp";
    HANDLE hd = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hd == INVALID_HANDLE_VALUE) return fail("Cannot create merged GGUF");
    auto bail = [&](const Error& e) -> Result<void> { CloseHandle(hd); DeleteFileW(tmp.c_str()); return e; };
    if (auto r = write_all(hd, head.data(), head.size()); !r) return bail(r.error());
    std::vector<uint8_t> buf(size_t(64) << 20);
    uint64_t written = 0;
    for (const GGUFFile& g : parts) {
        HANDLE hs = CreateFileW(g.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hs == INVALID_HANDLE_VALUE) return bail(Error{"Cannot open split part for reading"});
        for (const GGUFTensorInfo& t : g.tensors) {
            const uint64_t pad = align_up(written, align) - written;
            if (pad) {
                std::memset(buf.data(), 0, static_cast<size_t>(pad));
                if (auto r = write_all(hd, buf.data(), static_cast<size_t>(pad)); !r) { CloseHandle(hs); return bail(r.error()); }
                written += pad;
            }
            for (uint64_t d = 0; d < t.byte_size;) {
                const size_t n = static_cast<size_t>((std::min<uint64_t>)(buf.size(), t.byte_size - d));
                if (auto r = read_at(hs, t.file_offset + d, buf.data(), n); !r) { CloseHandle(hs); return bail(r.error()); }
                if (auto r = write_all(hd, buf.data(), n); !r) { CloseHandle(hs); return bail(r.error()); }
                d += n;
            }
            written += t.byte_size;
        }
        CloseHandle(hs);
    }
    FlushFileBuffers(hd);
    CloseHandle(hd);
    if (auto r = posix_replace_rename(tmp, out_gguf); !r) { DeleteFileW(tmp.c_str()); return r.error(); }
    return {};
}

Result<PackStats> pack_gguf_sidecar(const std::wstring& src_gguf, const std::wstring& out_packed) {
    {
        std::wstring prefix;
        uint32_t idx = 0, cnt = 0;
        if (split_gguf_name(src_gguf, prefix, idx, cnt) && cnt > 1) {
            // Split model: join the parts into one temporary GGUF next to the output, pack that, then delete it.
            const std::wstring merged = out_packed + L".merged.gguf";
            std::fprintf(stderr, "Joining %u split parts into one file first (temporary, deleted afterwards)...\n", cnt);
            if (auto r = merge_split_gguf(src_gguf, merged); !r) return r.error();
            auto st = pack_gguf_sidecar(merged, out_packed);
            DeleteFileW(merged.c_str());
            return st;
        }
    }
    auto gf_r = GGUFFile::open(src_gguf);
    if (!gf_r) return gf_r.error();
    const auto& gf = *gf_r;

    auto sha_r = sha256_file(src_gguf);
    if (!sha_r) return sha_r.error();

    HANDLE hs = CreateFileW(src_gguf.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hs == INVALID_HANDLE_VALUE) return fail("Cannot open source GGUF");

    std::wstring tmp_path = out_packed + L".tmp";
    HANDLE hd = CreateFileW(tmp_path.c_str(), GENERIC_WRITE | GENERIC_READ, 0, nullptr, CREATE_ALWAYS,
                            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hd == INVALID_HANDLE_VALUE) { CloseHandle(hs); return fail("Cannot create sidecar output"); }

    uint64_t bytes_written = 0;
    // 1. 4 KiB "WPKS" prologue
    std::vector<uint8_t> prologue(4096, 0);
    std::memcpy(prologue.data(), "WPKS", 4);
    if (auto r = write_all(hd, prologue.data(), prologue.size()); !r) {
        CloseHandle(hs); CloseHandle(hd); DeleteFileW(tmp_path.c_str()); return r.error();
    }
    bytes_written += 4096;

    // 2. Copy original GGUF header [0 .. data_offset) padded to 4 KiB
    const uint64_t hdr_copy_off = bytes_written;
    std::vector<uint8_t> hdr_bytes(static_cast<size_t>(gf.data_offset));
    if (auto r = read_at(hs, 0, hdr_bytes.data(), hdr_bytes.size()); !r) {
        CloseHandle(hs); CloseHandle(hd); DeleteFileW(tmp_path.c_str()); return r.error();
    }
    if (auto r = write_all(hd, hdr_bytes.data(), hdr_bytes.size()); !r) {
        CloseHandle(hs); CloseHandle(hd); DeleteFileW(tmp_path.c_str()); return r.error();
    }
    bytes_written += hdr_bytes.size();
    const uint64_t pad_after_hdr = align_up(bytes_written, 4096) - bytes_written;
    if (pad_after_hdr > 0) {
        std::vector<uint8_t> zeros(pad_after_hdr, 0);
        write_all(hd, zeros.data(), zeros.size());
        bytes_written += pad_after_hdr;
    }

    // 3. Bucket tensors by layer group
    std::map<uint32_t, std::vector<const GGUFTensorInfo*>> by_group;
    for (const auto& t : gf.tensors) {
        uint32_t dummy_layer = 0;
        uint32_t gid = parse_block_layer(t.name, dummy_layer);
        by_group[gid].push_back(&t);
    }

    std::vector<WpkGroup> groups;
    std::vector<WpkTensor> wpk_tensors;
    wpk_tensors.reserve(gf.tensors.size());
    std::string str_table;
    std::vector<uint8_t> raw_buf, pack_buf;

    for (const auto& [gid, list] : by_group) {
        const uint64_t grp_off = bytes_written;
        uint32_t grp_layer = 0xFFFFFFFFu;
        uint64_t src_min = UINT64_MAX;
        uint64_t src_max = 0;

        for (const GGUFTensorInfo* gt : list) {
            uint32_t t_layer = 0xFFFFFFFFu;
            parse_block_layer(gt->name, t_layer);
            if (grp_layer == 0xFFFFFFFFu) grp_layer = t_layer;
            src_min = (std::min)(src_min, gt->file_offset);
            src_max = (std::max)(src_max, gt->file_offset + gt->byte_size);

            raw_buf.resize(static_cast<size_t>(gt->byte_size));
            if (auto r = read_at(hs, gt->file_offset, raw_buf.data(), raw_buf.size()); !r) {
                CloseHandle(hs); CloseHandle(hd); DeleteFileW(tmp_path.c_str()); return r.error();
            }

            WpkTensor wt{};
            wt.name_off = static_cast<uint32_t>(str_table.size());
            wt.name_len = static_cast<uint32_t>(gt->name.size());
            str_table.append(gt->name);
            wt.kind = (gt->name == "token_embd.weight") ? WPK_KIND_EMBEDDING :
                      (gt->ndims == 1 ? WPK_KIND_NORM : WPK_KIND_WEIGHT);
            wt.src_type = static_cast<uint16_t>(gt->type);
            wt.ndim = static_cast<uint16_t>(gt->ndims);
            for (uint32_t d = 0; d < 4; ++d) wt.shape[d] = gt->dims[d];
            wt.layer = t_layer;
            wt.expert = 0xFFFFFFFFu;
            wt.group_id = gid;
            wt.tier_hint = (gt->name == "token_embd.weight") ? 3 : 2;
            wt.off = bytes_written;
            wt.bytes = gt->byte_size;
            wt.src_off = gt->file_offset;
            wt.src_bytes = gt->byte_size;
            wt.kblock = ggml_type_traits(gt->type).block_elems;

            const uint8_t* payload_ptr = raw_buf.data();
            if (is_rowpanel8_candidate(*gt, true)) {
                const uint64_t prow = panel_rows_of(gt->dims.data(), gt->ndims);
                pack_buf.resize(static_cast<size_t>(rowpanel8_packed_bytes(gt->type, gt->dims[0], prow)));
                pack_rowpanel8(raw_buf.data(), pack_buf.data(), gt->dims[0], prow, gt->type);
                payload_ptr = pack_buf.data();
                wt.bytes = pack_buf.size();
                wt.pack_type = rowpanel8_pack_type(gt->type);
                wt.panel_rows = 8;
            } else {
                wt.pack_type = P_IDENTITY;
                wt.panel_rows = 1;
            }
            const XXH128_hash_t xh = XXH3_128bits(payload_ptr, static_cast<size_t>(wt.bytes));
            wt.xxh3_lo = xh.low64;
            wt.xxh3_hi = xh.high64;

            if (auto r = write_all(hd, payload_ptr, static_cast<size_t>(wt.bytes)); !r) {
                CloseHandle(hs); CloseHandle(hd); DeleteFileW(tmp_path.c_str()); return r.error();
            }
            bytes_written += wt.bytes;
            // 32-byte pad inside group
            const uint64_t tpad = align_up(bytes_written, 32) - bytes_written;
            if (tpad > 0) {
                uint8_t z[32]{};
                write_all(hd, z, tpad);
                bytes_written += tpad;
            }
            wpk_tensors.push_back(wt);
        }

        // Pad group end to 4 KiB
        const uint64_t gpad = align_up(bytes_written, 4096) - bytes_written;
        if (gpad > 0) {
            std::vector<uint8_t> zeros(gpad, 0);
            write_all(hd, zeros.data(), zeros.size());
            bytes_written += gpad;
        }
        groups.push_back(WpkGroup{gid, grp_layer, grp_off, bytes_written - grp_off, src_min, src_max - src_min});
    }
    CloseHandle(hs);

    const std::string meta_json = dump_json(gf.metadata_as_json());

    const uint64_t group_off = bytes_written;
    if (!groups.empty()) {
        write_all(hd, groups.data(), groups.size() * sizeof(WpkGroup));
        bytes_written += groups.size() * sizeof(WpkGroup);
    }
    const uint64_t dir_off = bytes_written;
    const uint64_t dir_bytes = wpk_tensors.size() * sizeof(WpkTensor);
    if (!wpk_tensors.empty()) {
        write_all(hd, wpk_tensors.data(), dir_bytes);
        bytes_written += dir_bytes;
    }
    const uint64_t str_off = bytes_written;
    if (!str_table.empty()) {
        write_all(hd, str_table.data(), str_table.size());
        bytes_written += str_table.size();
    }
    const uint64_t meta_off = bytes_written;
    if (!meta_json.empty()) {
        write_all(hd, meta_json.data(), meta_json.size());
        bytes_written += meta_json.size();
    }

    const uint64_t foot_pad = align_up(bytes_written, 4096) - bytes_written;
    if (foot_pad > 0) {
        std::vector<uint8_t> zeros(foot_pad, 0);
        write_all(hd, zeros.data(), zeros.size());
        bytes_written += foot_pad;
    }

    WpkFooter foot{};
    std::memcpy(foot.magic, "WPK1FOOT", 8);
    foot.ver_major = 1;
    foot.ver_minor = 0;
    foot.flags = gf.find_kv("prism.hadamard.version") ? WPK_FLAG_HADAMARD_MODEL : 0u;
    foot.file_bytes = bytes_written + sizeof(WpkFooter);
    foot.dir_off = dir_off;
    foot.dir_bytes = dir_bytes;
    foot.str_off = str_off;
    foot.str_bytes = str_table.size();
    foot.meta_off = meta_off;
    foot.meta_bytes = meta_json.size();
    foot.group_off = group_off;
    foot.n_groups = static_cast<uint32_t>(groups.size());
    foot.n_tensors = static_cast<uint32_t>(wpk_tensors.size());
    std::memcpy(foot.source_sha256, sha_r->data(), 32);
    std::memcpy(foot.pack_profile, "ROW8_GGUF_V1", 12);
    foot.page_align = 4096;
    foot.src_file_bytes = gf.file_bytes;
    foot.src_data_offset = gf.data_offset;
    foot.hdr_copy_off = hdr_copy_off;
    foot.hdr_copy_bytes = gf.data_offset;
    foot.footer_xxh3 = compute_footer_xxh3(foot);

    if (auto r = write_all(hd, &foot, sizeof(foot)); !r) {
        CloseHandle(hd); DeleteFileW(tmp_path.c_str()); return r.error();
    }
    bytes_written += sizeof(foot);
    FlushFileBuffers(hd);
    CloseHandle(hd);

    auto pf = PackedFile::open(tmp_path);
    if (!pf) { DeleteFileW(tmp_path.c_str()); return pf.error(); }
    if (auto vr = verify_packed_hash(*pf, *sha_r); !vr) {
        DeleteFileW(tmp_path.c_str());
        return vr.error();
    }
    if (auto rr = posix_replace_rename(tmp_path, out_packed); !rr) {
        DeleteFileW(tmp_path.c_str());
        return rr.error();
    }

    PackStats st{};
    st.src_bytes = gf.file_bytes;
    st.packed_bytes = foot.file_bytes;
    st.bytes_written = bytes_written;
    st.n_tensors = foot.n_tensors;
    st.n_groups = foot.n_groups;
    st.source_sha256 = *sha_r;
    st.verified = true;
    return st;
}

Result<PackStats> pack_gguf_inplace(const std::wstring& src_gguf,
                                    const std::wstring& out_packed,
                                    const PackFaultHook& fault_hook) {
    auto gf_r = GGUFFile::open(src_gguf);
    if (!gf_r) return gf_r.error();
    const auto& gf = *gf_r;

    auto sha_r = sha256_file(src_gguf);
    if (!sha_r) return sha_r.error();

    // Build contiguous layer-ordered tensor spans over [data_offset, file_bytes)
    std::map<uint32_t, std::vector<const GGUFTensorInfo*>> by_group;
    for (const auto& t : gf.tensors) {
        uint32_t dummy = 0;
        uint32_t gid = parse_block_layer(t.name, dummy);
        by_group[gid].push_back(&t);
    }

    struct InplaceGroupPlan {
        uint32_t gid = 0;
        uint32_t layer = 0xFFFFFFFFu;
        uint64_t min_off = UINT64_MAX;
        uint64_t max_end = 0;
        std::vector<const GGUFTensorInfo*> tensors;
    };
    std::vector<InplaceGroupPlan> plans;
    for (const auto& [gid, list] : by_group) {
        InplaceGroupPlan p;
        p.gid = gid;
        p.tensors = list;
        for (const auto* t : list) {
            if (p.layer == 0xFFFFFFFFu) parse_block_layer(t->name, p.layer);
            p.min_off = (std::min)(p.min_off, t->file_offset);
            p.max_end = (std::max)(p.max_end, t->file_offset + t->byte_size);
        }
        plans.push_back(std::move(p));
    }

    const std::wstring journal_path = src_gguf + L".wpkj";
    HANDLE hj = CreateFileW(journal_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                            FILE_FLAG_WRITE_THROUGH, nullptr);
    if (hj == INVALID_HANDLE_VALUE) return fail("Cannot create .wpkj journal");

    WpkJournalHeader jh{};
    std::memcpy(jh.magic, "WPKJRNL1", 8);
    jh.src_file_bytes = gf.file_bytes;
    jh.src_data_offset = gf.data_offset;
    jh.n_groups = static_cast<uint32_t>(plans.size());
    std::memcpy(jh.source_sha256, sha_r->data(), 32);

    const uint64_t jentries_off = sizeof(WpkJournalHeader);
    std::vector<WpkJournalGroupEntry> jentries(plans.size());
    uint64_t j_cursor = jentries_off + plans.size() * sizeof(WpkJournalGroupEntry);
    for (size_t i = 0; i < plans.size(); ++i) {
        jentries[i].group_id = plans[i].gid;
        jentries[i].state = JGRP_PENDING;
        jentries[i].src_off = plans[i].min_off;
        jentries[i].src_bytes = plans[i].max_end - plans[i].min_off;
        jentries[i].j_backup_off = j_cursor;
        j_cursor += jentries[i].src_bytes;
    }

    if (auto r = write_at(hj, 0, &jh, sizeof(jh)); !r) { CloseHandle(hj); return r.error(); }
    if (!jentries.empty()) {
        if (auto r = write_at(hj, jentries_off, jentries.data(), jentries.size() * sizeof(WpkJournalGroupEntry)); !r) {
            CloseHandle(hj); return r.error();
        }
    }
    FlushFileBuffers(hj);

    HANDLE hs = CreateFileW(src_gguf.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                            FILE_FLAG_WRITE_THROUGH, nullptr);
    if (hs == INVALID_HANDLE_VALUE) { CloseHandle(hj); return fail("Cannot open source GGUF RW"); }

    uint64_t bytes_written = 0;
    std::vector<WpkGroup> groups;
    std::vector<WpkTensor> wpk_tensors;
    wpk_tensors.reserve(gf.tensors.size());
    std::string str_table;
    std::vector<uint8_t> grp_orig, grp_new;
    uint32_t step = 0;

    auto abort_sim = [&](uint32_t s) -> bool {
        return fault_hook && !fault_hook(s);
    };

    for (size_t gi = 0; gi < plans.size(); ++gi) {
        const auto& pl = plans[gi];
        const uint64_t span = pl.max_end - pl.min_off;
        grp_orig.resize(static_cast<size_t>(span));
        if (auto r = read_at(hs, pl.min_off, grp_orig.data(), grp_orig.size()); !r) {
            CloseHandle(hs); CloseHandle(hj); return r.error();
        }

        // Write original group bytes to journal + flush
        if (auto r = write_at(hj, jentries[gi].j_backup_off, grp_orig.data(), grp_orig.size()); !r) {
            CloseHandle(hs); CloseHandle(hj); return r.error();
        }
        FlushFileBuffers(hj);
        if (abort_sim(++step)) { CloseHandle(hs); CloseHandle(hj); return fail("Simulated crash during journal backup"); }

        jentries[gi].state = JGRP_JOURNALED;
        if (auto r = write_at(hj, jentries_off + gi * sizeof(WpkJournalGroupEntry),
                              &jentries[gi], sizeof(WpkJournalGroupEntry)); !r) {
            CloseHandle(hs); CloseHandle(hj); return r.error();
        }
        FlushFileBuffers(hj);
        if (abort_sim(++step)) { CloseHandle(hs); CloseHandle(hj); return fail("Simulated crash before group overwrite"); }

        // Transform in memory
        grp_new = grp_orig;
        for (const GGUFTensorInfo* gt : pl.tensors) {
            uint32_t t_layer = 0xFFFFFFFFu;
            parse_block_layer(gt->name, t_layer);
            const size_t rel = static_cast<size_t>(gt->file_offset - pl.min_off);

            WpkTensor wt{};
            wt.name_off = static_cast<uint32_t>(str_table.size());
            wt.name_len = static_cast<uint32_t>(gt->name.size());
            str_table.append(gt->name);
            wt.kind = (gt->name == "token_embd.weight") ? WPK_KIND_EMBEDDING :
                      (gt->ndims == 1 ? WPK_KIND_NORM : WPK_KIND_WEIGHT);
            wt.src_type = static_cast<uint16_t>(gt->type);
            wt.ndim = static_cast<uint16_t>(gt->ndims);
            for (uint32_t d = 0; d < 4; ++d) wt.shape[d] = gt->dims[d];
            wt.layer = t_layer;
            wt.expert = 0xFFFFFFFFu;
            wt.group_id = pl.gid;
            wt.tier_hint = (gt->name == "token_embd.weight") ? 3 : 2;
            wt.off = gt->file_offset;
            wt.bytes = gt->byte_size;
            wt.src_off = gt->file_offset;
            wt.src_bytes = gt->byte_size;
            wt.kblock = ggml_type_traits(gt->type).block_elems;

            if (is_rowpanel8_candidate(*gt) && gt->type != GGMLType::PTQ1_0 && !is_kquant(gt->type)) {
                pack_rowpanel8(grp_orig.data() + rel, grp_new.data() + rel, gt->dims[0], gt->dims[1], gt->type);
                wt.pack_type = rowpanel8_pack_type(gt->type);
                wt.panel_rows = 8;
            } else {
                wt.pack_type = P_IDENTITY;
                wt.panel_rows = 1;
            }
            const XXH128_hash_t xh = XXH3_128bits(grp_new.data() + rel, static_cast<size_t>(wt.bytes));
            wt.xxh3_lo = xh.low64;
            wt.xxh3_hi = xh.high64;
            wpk_tensors.push_back(wt);
        }

        // Overwrite exact byte range in source
        if (auto r = write_at(hs, pl.min_off, grp_new.data(), grp_new.size()); !r) {
            CloseHandle(hs); CloseHandle(hj); return r.error();
        }
        FlushFileBuffers(hs);
        bytes_written += grp_new.size();
        if (abort_sim(++step)) { CloseHandle(hs); CloseHandle(hj); return fail("Simulated crash after group overwrite"); }

        jentries[gi].state = JGRP_COMMITTED;
        if (auto r = write_at(hj, jentries_off + gi * sizeof(WpkJournalGroupEntry),
                              &jentries[gi], sizeof(WpkJournalGroupEntry)); !r) {
            CloseHandle(hs); CloseHandle(hj); return r.error();
        }
        FlushFileBuffers(hj);
        groups.push_back(WpkGroup{pl.gid, pl.layer, pl.min_off, span, pl.min_off, span});
    }

    if (abort_sim(++step)) { CloseHandle(hs); CloseHandle(hj); return fail("Simulated crash before trailer append"); }

    uint64_t tail_off = gf.file_bytes;
    const uint64_t tail_pad = align_up(tail_off, 4096) - tail_off;
    if (tail_pad > 0) {
        std::vector<uint8_t> zeros(tail_pad, 0);
        write_at(hs, tail_off, zeros.data(), zeros.size());
        tail_off += tail_pad;
        bytes_written += tail_pad;
    }

    const std::string meta_json = dump_json(gf.metadata_as_json());
    const uint64_t group_off = tail_off;
    if (!groups.empty()) {
        write_at(hs, tail_off, groups.data(), groups.size() * sizeof(WpkGroup));
        tail_off += groups.size() * sizeof(WpkGroup);
        bytes_written += groups.size() * sizeof(WpkGroup);
    }
    const uint64_t dir_off = tail_off;
    const uint64_t dir_bytes = wpk_tensors.size() * sizeof(WpkTensor);
    if (!wpk_tensors.empty()) {
        write_at(hs, tail_off, wpk_tensors.data(), dir_bytes);
        tail_off += dir_bytes;
        bytes_written += dir_bytes;
    }
    const uint64_t str_off = tail_off;
    if (!str_table.empty()) {
        write_at(hs, tail_off, str_table.data(), str_table.size());
        tail_off += str_table.size();
        bytes_written += str_table.size();
    }
    const uint64_t meta_off = tail_off;
    if (!meta_json.empty()) {
        write_at(hs, tail_off, meta_json.data(), meta_json.size());
        tail_off += meta_json.size();
        bytes_written += meta_json.size();
    }

    const uint64_t foot_pad = align_up(tail_off, 4096) - tail_off;
    if (foot_pad > 0) {
        std::vector<uint8_t> zeros(foot_pad, 0);
        write_at(hs, tail_off, zeros.data(), zeros.size());
        tail_off += foot_pad;
        bytes_written += foot_pad;
    }

    WpkFooter foot{};
    std::memcpy(foot.magic, "WPK1FOOT", 8);
    foot.ver_major = 1;
    foot.ver_minor = 0;
    foot.flags = WPK_FLAG_INPLACE | (gf.find_kv("prism.hadamard.version") ? WPK_FLAG_HADAMARD_MODEL : 0u);
    foot.file_bytes = tail_off + sizeof(WpkFooter);
    foot.dir_off = dir_off;
    foot.dir_bytes = dir_bytes;
    foot.str_off = str_off;
    foot.str_bytes = str_table.size();
    foot.meta_off = meta_off;
    foot.meta_bytes = meta_json.size();
    foot.group_off = group_off;
    foot.n_groups = static_cast<uint32_t>(groups.size());
    foot.n_tensors = static_cast<uint32_t>(wpk_tensors.size());
    std::memcpy(foot.source_sha256, sha_r->data(), 32);
    std::memcpy(foot.pack_profile, "ROW8_INPLACE_V1", 15);
    foot.page_align = 4096;
    foot.src_file_bytes = gf.file_bytes;
    foot.src_data_offset = gf.data_offset;
    foot.hdr_copy_off = 0;
    foot.hdr_copy_bytes = gf.data_offset;
    foot.footer_xxh3 = compute_footer_xxh3(foot);

    if (auto r = write_at(hs, tail_off, &foot, sizeof(foot)); !r) {
        CloseHandle(hs); CloseHandle(hj); return r.error();
    }
    FlushFileBuffers(hs);
    bytes_written += sizeof(foot);
    CloseHandle(hs);
    CloseHandle(hj);

    if (abort_sim(++step)) { return fail("Simulated crash before final verification/rename"); }

    auto pf = PackedFile::open(src_gguf);
    if (!pf) return pf.error();
    if (auto vr = verify_packed_hash(*pf, *sha_r); !vr) {
        recover_inplace_journal(src_gguf, out_packed);
        return vr.error();
    }

    if (abort_sim(++step)) { return fail("Simulated crash before POSIX rename"); }

    if (src_gguf != out_packed) {
        if (auto rr = posix_replace_rename(src_gguf, out_packed); !rr) return rr.error();
    }
    DeleteFileW(journal_path.c_str());

    PackStats st{};
    st.src_bytes = gf.file_bytes;
    st.packed_bytes = foot.file_bytes;
    st.bytes_written = bytes_written;
    st.n_tensors = foot.n_tensors;
    st.n_groups = foot.n_groups;
    st.source_sha256 = *sha_r;
    st.verified = true;
    return st;
}

Result<bool> recover_inplace_journal(const std::wstring& src_gguf, const std::wstring& out_packed) {
    const std::wstring journal_path = src_gguf + L".wpkj";
    DWORD attr = GetFileAttributesW(journal_path.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        // Check if out_packed already exists cleanly
        if (GetFileAttributesW(out_packed.c_str()) != INVALID_FILE_ATTRIBUTES) {
            auto pf = PackedFile::open(out_packed);
            if (pf) return true;
        }
        return false;
    }

    HANDLE hj = CreateFileW(journal_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hj == INVALID_HANDLE_VALUE) return fail("Cannot open journal for recovery");

    WpkJournalHeader jh{};
    if (auto r = read_at(hj, 0, &jh, sizeof(jh)); !r) { CloseHandle(hj); return r.error(); }
    if (std::memcmp(jh.magic, "WPKJRNL1", 8) != 0) { CloseHandle(hj); return fail("Bad journal magic"); }

    std::vector<WpkJournalGroupEntry> jentries(jh.n_groups);
    if (jh.n_groups > 0) {
        if (auto r = read_at(hj, sizeof(WpkJournalHeader), jentries.data(),
                             jentries.size() * sizeof(WpkJournalGroupEntry)); !r) {
            CloseHandle(hj); return r.error();
        }
    }

    // If footer was already written and passes full SHA-256 verification, complete the rename!
    if (auto pf = PackedFile::open(src_gguf)) {
        Sha256Digest exp{};
        std::memcpy(exp.data(), jh.source_sha256, 32);
        if (verify_packed_hash(*pf, exp)) {
            CloseHandle(hj);
            if (src_gguf != out_packed) {
                if (auto rr = posix_replace_rename(src_gguf, out_packed); !rr) return rr.error();
            }
            DeleteFileW(journal_path.c_str());
            return true;
        }
    }

    // Otherwise roll back every group that reached JOURNALED or COMMITTED from the journal backup
    HANDLE hs = CreateFileW(src_gguf.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                            FILE_FLAG_WRITE_THROUGH, nullptr);
    if (hs == INVALID_HANDLE_VALUE) { CloseHandle(hj); return fail("Cannot open source for rollback"); }

    std::vector<uint8_t> orig;
    for (const auto& je : jentries) {
        if (je.state == JGRP_JOURNALED || je.state == JGRP_COMMITTED) {
            orig.resize(static_cast<size_t>(je.src_bytes));
            if (auto r = read_at(hj, je.j_backup_off, orig.data(), orig.size()); !r) {
                CloseHandle(hs); CloseHandle(hj); return r.error();
            }
            if (auto r = write_at(hs, je.src_off, orig.data(), orig.size()); !r) {
                CloseHandle(hs); CloseHandle(hj); return r.error();
            }
        }
    }
    LARGE_INTEGER trunc{};
    trunc.QuadPart = static_cast<LONGLONG>(jh.src_file_bytes);
    SetFilePointerEx(hs, trunc, nullptr, FILE_BEGIN);
    SetEndOfFile(hs);
    FlushFileBuffers(hs);
    CloseHandle(hs);
    CloseHandle(hj);

    auto cur_sha = sha256_file(src_gguf);
    if (!cur_sha) return cur_sha.error();
    Sha256Digest exp{};
    std::memcpy(exp.data(), jh.source_sha256, 32);
    if (*cur_sha != exp) {
        return fail("Rollback SHA-256 mismatch after crash recovery");
    }
    DeleteFileW(journal_path.c_str());
    return false; // rolled back cleanly to intact source
}

Result<PackStats> unpack_to_gguf(const std::wstring& packed_path, const std::wstring& out_gguf) {
    auto pf_r = PackedFile::open(packed_path);
    if (!pf_r) return pf_r.error();
    const auto& pf = *pf_r;

    HANDLE hp = CreateFileW(packed_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hp == INVALID_HANDLE_VALUE) return fail("Cannot open .packed for unpack");

    std::wstring tmp_out = out_gguf + L".tmp";
    HANDLE ho = CreateFileW(tmp_out.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (ho == INVALID_HANDLE_VALUE) { CloseHandle(hp); return fail("Cannot create unpacked output"); }

    const bool inplace = (pf.footer.flags & WPK_FLAG_INPLACE) != 0;
    const uint64_t data_off = pf.footer.src_data_offset;
    const uint64_t src_size = pf.footer.src_file_bytes;

    // 1. Restore header [0 .. data_off)
    std::vector<uint8_t> hdr(static_cast<size_t>(data_off));
    if (auto r = read_at(hp, inplace ? 0ull : pf.footer.hdr_copy_off, hdr.data(), hdr.size()); !r) {
        CloseHandle(hp); CloseHandle(ho); DeleteFileW(tmp_out.c_str()); return r.error();
    }
    if (auto r = write_all(ho, hdr.data(), hdr.size()); !r) {
        CloseHandle(hp); CloseHandle(ho); DeleteFileW(tmp_out.c_str()); return r.error();
    }

    // 2. Restore tensors in ascending src_off order
    std::vector<const WpkTensor*> ordered;
    ordered.reserve(pf.tensors.size());
    for (const auto& t : pf.tensors) ordered.push_back(&t);
    std::sort(ordered.begin(), ordered.end(), [](const WpkTensor* a, const WpkTensor* b) {
        return a->src_off < b->src_off;
    });

    uint64_t cursor = data_off;
    std::vector<uint8_t> pbuf, ubuf;
    std::vector<uint8_t> pad_buf(4096, 0);

    for (const WpkTensor* t : ordered) {
        if (t->src_off > cursor) {
            uint64_t gap = t->src_off - cursor;
            while (gap > 0) {
                size_t chunk = static_cast<size_t>((std::min)(gap, static_cast<uint64_t>(pad_buf.size())));
                if (inplace) {
                    if (auto r = read_at(hp, cursor, pad_buf.data(), chunk); !r) {
                        CloseHandle(hp); CloseHandle(ho); DeleteFileW(tmp_out.c_str()); return r.error();
                    }
                } else {
                    std::fill(pad_buf.begin(), pad_buf.begin() + chunk, 0);
                }
                write_all(ho, pad_buf.data(), chunk);
                cursor += chunk;
                gap -= chunk;
            }
        }
        pbuf.resize(static_cast<size_t>(t->bytes));
        if (auto r = read_at(hp, t->off, pbuf.data(), pbuf.size()); !r) {
            CloseHandle(hp); CloseHandle(ho); DeleteFileW(tmp_out.c_str()); return r.error();
        }
        if (t->pack_type == P_ROWPANEL8 || t->pack_type == P_ROWPANEL8_PQ2PL || t->pack_type == P_ROWPANEL8_KQ || t->pack_type == P_ROWPANEL8_NVRL) {
            ubuf.resize(static_cast<size_t>(t->src_bytes));
            unpack_rowpanel8(pbuf.data(), ubuf.data(), t->shape[0], panel_rows_of(t->shape, t->ndim),
                             static_cast<GGMLType>(t->src_type),
                             t->pack_type == P_ROWPANEL8);
            write_all(ho, ubuf.data(), ubuf.size());
        } else {
            write_all(ho, pbuf.data(), pbuf.size());
        }
        cursor = t->src_off + t->src_bytes;
    }

    if (src_size > cursor) {
        uint64_t tail = src_size - cursor;
        while (tail > 0) {
            size_t chunk = static_cast<size_t>((std::min)(tail, static_cast<uint64_t>(pad_buf.size())));
            if (inplace) {
                read_at(hp, cursor, pad_buf.data(), chunk);
            } else {
                std::fill(pad_buf.begin(), pad_buf.begin() + chunk, 0);
            }
            write_all(ho, pad_buf.data(), chunk);
            cursor += chunk;
            tail -= chunk;
        }
    }
    CloseHandle(hp);
    FlushFileBuffers(ho);
    CloseHandle(ho);

    auto out_sha = sha256_file(tmp_out);
    if (!out_sha) { DeleteFileW(tmp_out.c_str()); return out_sha.error(); }
    Sha256Digest exp{};
    std::memcpy(exp.data(), pf.footer.source_sha256, 32);
    if (*out_sha != exp) {
        DeleteFileW(tmp_out.c_str());
        return fail("Unpack SHA-256 mismatch vs source_sha256");
    }
    if (auto rr = posix_replace_rename(tmp_out, out_gguf); !rr) {
        DeleteFileW(tmp_out.c_str());
        return rr.error();
    }

    PackStats st{};
    st.src_bytes = src_size;
    st.packed_bytes = pf.footer.file_bytes;
    st.bytes_written = src_size;
    st.n_tensors = pf.footer.n_tensors;
    st.n_groups = pf.footer.n_groups;
    st.source_sha256 = exp;
    st.verified = true;
    return st;
}

} // namespace winfer
