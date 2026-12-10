#include "kernels/kquant.hpp"
#include "kernels/iq4.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace winfer {

namespace {

constexpr size_t QK = 256;

// ---- raw GGUF block field access ------------------------------------------------------------------

void q4k_get_scale_min(const uint8_t* q /*scales[12]*/, int j, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void q4k_put_scales(uint8_t* q /*scales[12]*/, const uint8_t* sc, const uint8_t* m) {
    for (int i = 0; i < 4; ++i) {
        q[i]     = static_cast<uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
        q[i + 4] = static_cast<uint8_t>(m[i]  | ((m[i + 4]  >> 4) << 6));
        q[i + 8] = static_cast<uint8_t>((sc[i + 4] & 0xF) | ((m[i + 4] & 0xF) << 4));
    }
}

// Decoded superblock: codes (Q4_K 0..15, Q5_K 0..31, Q6_K 0..63), integer scales, fp16 d/dmin.
struct KqSb {
    uint8_t  code[QK];
    uint8_t  sc[16];   // Q4/5_K: 8 sub-block scales; Q6_K: 16 group scales (int8 bit pattern)
    uint8_t  m[8];     // Q4/5_K mins
    uint16_t d, dmin;
};

void decode_raw(const uint8_t* b, GGMLType t, KqSb& o) {
    if (t == GGMLType::Q4_K || t == GGMLType::Q5_K) {
        std::memcpy(&o.d, b, 2);
        std::memcpy(&o.dmin, b + 2, 2);
        const uint8_t* scales = b + 4;
        for (int j = 0; j < 8; ++j) q4k_get_scale_min(scales, j, o.sc[j], o.m[j]);
        const uint8_t* qh = (t == GGMLType::Q5_K) ? b + 16 : nullptr;
        const uint8_t* qs = b + ((t == GGMLType::Q5_K) ? 48 : 16);
        for (int e = 0; e < 256; ++e) {
            const int c = e / 64, l = e % 64;
            const uint8_t byte = qs[32 * c + (l % 32)];
            uint8_t code = (l < 32) ? (byte & 0xF) : (byte >> 4);
            if (qh) code = static_cast<uint8_t>(code | (((qh[l % 32] >> (2 * c + (l >= 32 ? 1 : 0))) & 1) << 4));
            o.code[e] = code;
        }
    } else { // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        std::memcpy(o.sc, b + 192, 16);
        std::memcpy(&o.d, b + 208, 2);
        o.dmin = 0;
        for (int e = 0; e < 256; ++e) {
            const int n = e / 128, r = e % 128, quarter = r / 32, l = r % 32;
            const uint8_t lq = ql[64 * n + l + ((quarter & 1) ? 32 : 0)];
            const uint8_t lo = (quarter < 2) ? (lq & 0xF) : (lq >> 4);
            const uint8_t hi = (qh[32 * n + l] >> (2 * quarter)) & 3;
            o.code[e] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

void encode_raw(const KqSb& o, GGMLType t, uint8_t* b) {
    if (t == GGMLType::Q4_K || t == GGMLType::Q5_K) {
        std::memcpy(b, &o.d, 2);
        std::memcpy(b + 2, &o.dmin, 2);
        q4k_put_scales(b + 4, o.sc, o.m);
        uint8_t* qh = (t == GGMLType::Q5_K) ? b + 16 : nullptr;
        uint8_t* qs = b + ((t == GGMLType::Q5_K) ? 48 : 16);
        std::memset(qs, 0, 128);
        if (qh) std::memset(qh, 0, 32);
        for (int e = 0; e < 256; ++e) {
            const int c = e / 64, l = e % 64;
            uint8_t& byte = qs[32 * c + (l % 32)];
            const uint8_t lo = o.code[e] & 0xF;
            byte = static_cast<uint8_t>(byte | ((l < 32) ? lo : (lo << 4)));
            if (qh) qh[l % 32] = static_cast<uint8_t>(qh[l % 32] | (((o.code[e] >> 4) & 1) << (2 * c + (l >= 32 ? 1 : 0))));
        }
    } else {
        uint8_t* ql = b;
        uint8_t* qh = b + 128;
        std::memset(ql, 0, 128);
        std::memset(qh, 0, 64);
        for (int e = 0; e < 256; ++e) {
            const int n = e / 128, r = e % 128, quarter = r / 32, l = r % 32;
            uint8_t& lq = ql[64 * n + l + ((quarter & 1) ? 32 : 0)];
            const uint8_t lo = o.code[e] & 0xF;
            lq = static_cast<uint8_t>(lq | ((quarter < 2) ? lo : (lo << 4)));
            qh[32 * n + l] = static_cast<uint8_t>(qh[32 * n + l] | (((o.code[e] >> 4) & 3) << (2 * quarter)));
        }
        std::memcpy(b + 192, o.sc, 16);
        std::memcpy(b + 208, &o.d, 2);
    }
}

// ---- packed panel superblock field offsets --------------------------------------------------------

struct KqLayout {
    size_t d = 0, dmin = 16, sc, m, nib, hi, bytes;
};

KqLayout kq_layout(GGMLType t) {
    KqLayout L;
    if (t == GGMLType::Q6_K) {
        L.d = 0; L.dmin = 0; L.sc = 16; L.m = 0; L.nib = 144; L.hi = 1168; L.bytes = 1680;
    } else {
        L.sc = 32; L.m = 96; L.nib = 160; L.hi = 1184;
        L.bytes = (t == GGMLType::Q5_K) ? 1440 : 1184;
    }
    return L;
}

size_t raw_block_bytes(GGMLType t) { return ggml_type_traits(t).block_bytes; }

inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

void quantize_token_q8k(const float* x, size_t k, int8_t* qs, float* d, int32_t* bs16) {
    for (size_t i = 0; i < k / QK; ++i) {
        const float* xb = x + i * QK;
        float amax = 0.0f, mx = 0.0f;
        for (size_t j = 0; j < QK; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) { amax = ax; mx = xb[j]; }
        }
        int8_t* q = qs + i * QK;
        if (amax == 0.0f) {
            d[i] = 0.0f;
            std::memset(q, 0, QK);
            for (int g = 0; g < 16; ++g) bs16[i * 16 + g] = 0;
            continue;
        }
        const float iscale = -127.f / mx;
        for (size_t j = 0; j < QK; ++j) {
            const int v = nearest_int(iscale * xb[j]);
            q[j] = static_cast<int8_t>((std::min)(127, v));
        }
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int l = 0; l < 16; ++l) s += q[g * 16 + l];
            bs16[i * 16 + g] = s;
        }
        d[i] = 1.0f / iscale;
    }
}

// Scalar version of the same per-lane sequence (used for --isa scalar and as the test reference).
void kq_panel_scalar(const uint8_t* wp, size_t n_sb, GGMLType t, const Q8ActBatch& act, size_t tok,
                     float* o /* 8 lanes */) {
    const KqLayout L = kq_layout(t);
    const size_t K = act.k;
    for (int r = 0; r < 8; ++r) {
        float sum = 0.0f;
        for (size_t sb = 0; sb < n_sb; ++sb) {
            const uint8_t* bp = wp + sb * L.bytes;
            const int8_t* xq = act.kqs.data() + tok * K + sb * QK;
            const int32_t* bs = act.kbs16.data() + tok * (K / 16) + sb * 16;
            const float dK = act.kd[tok * (K / QK) + sb];
            auto code = [&](int col) -> int {
                const int g = col / 4, p = col % 4;
                const uint8_t nb = bp[L.nib + (g / 2) * 32 + r * 4 + p];
                int c = (g & 1) ? (nb >> 4) : (nb & 0xF);
                if (t == GGMLType::Q5_K) c |= ((bp[L.hi + (g / 8) * 32 + r * 4 + p] >> (g % 8)) & 1) << 4;
                if (t == GGMLType::Q6_K) c |= ((bp[L.hi + (g / 4) * 32 + r * 4 + p] >> (2 * (g % 4))) & 3) << 4;
                return c;
            };
            uint16_t dh;
            std::memcpy(&dh, bp + L.d + 2 * r, 2);
            const float dd = fp16_to_fp32(dh) * dK;
            if (t == GGMLType::Q6_K) {
                int32_t S = 0;
                for (int G = 0; G < 16; ++G) {
                    int32_t is = -32 * bs[G];
                    for (int c = 16 * G; c < 16 * G + 16; ++c) is += code(c) * xq[c];
                    S += is * static_cast<int8_t>(bp[L.sc + 8 * G + r]);
                }
                sum = std::fmaf(dd, static_cast<float>(S), sum);
            } else {
                int32_t S = 0, M = 0;
                for (int j = 0; j < 8; ++j) {
                    int32_t is = 0;
                    for (int c = 32 * j; c < 32 * j + 32; ++c) is += code(c) * xq[c];
                    S += is * bp[L.sc + 8 * j + r];
                    M += bp[L.m + 8 * j + r] * (bs[2 * j] + bs[2 * j + 1]);
                }
                std::memcpy(&dh, bp + L.dmin + 2 * r, 2);
                const float dm = fp16_to_fp32(dh) * dK;
                sum = std::fmaf(dd, static_cast<float>(S), sum);
                sum = std::fmaf(-dm, static_cast<float>(M), sum);
            }
        }
        o[r] = sum;
    }
}

} // namespace

size_t kq_panel_sb_bytes(GGMLType t) { return kq_layout(t).bytes; }

void kq_pack_panel(const uint8_t* raw_rows, size_t raw_row_bytes, uint8_t* panel, size_t n_sb, GGMLType t) {
    const KqLayout L = kq_layout(t);
    const size_t bb = raw_block_bytes(t);
    KqSb sbd;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = panel + sb * L.bytes;
        std::memset(bp, 0, L.bytes);
        for (int r = 0; r < 8; ++r) {
            decode_raw(raw_rows + r * raw_row_bytes + sb * bb, t, sbd);
            std::memcpy(bp + L.d + 2 * r, &sbd.d, 2);
            if (t == GGMLType::Q6_K) {
                for (int G = 0; G < 16; ++G) bp[L.sc + 8 * G + r] = sbd.sc[G];
            } else {
                std::memcpy(bp + L.dmin + 2 * r, &sbd.dmin, 2);
                for (int j = 0; j < 8; ++j) { bp[L.sc + 8 * j + r] = sbd.sc[j]; bp[L.m + 8 * j + r] = sbd.m[j]; }
            }
            for (int col = 0; col < 256; ++col) {
                const int g = col / 4, p = col % 4;
                const uint8_t c = sbd.code[col];
                uint8_t& nb = bp[L.nib + (g / 2) * 32 + r * 4 + p];
                nb = static_cast<uint8_t>(nb | ((g & 1) ? ((c & 0xF) << 4) : (c & 0xF)));
                if (t == GGMLType::Q5_K) bp[L.hi + (g / 8) * 32 + r * 4 + p] |= static_cast<uint8_t>(((c >> 4) & 1) << (g % 8));
                if (t == GGMLType::Q6_K) bp[L.hi + (g / 4) * 32 + r * 4 + p] |= static_cast<uint8_t>(((c >> 4) & 3) << (2 * (g % 4)));
            }
        }
    }
}

void kq_unpack_panel(const uint8_t* panel, uint8_t* raw_rows, size_t raw_row_bytes, size_t n_sb, GGMLType t) {
    const KqLayout L = kq_layout(t);
    const size_t bb = raw_block_bytes(t);
    KqSb sbd;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = panel + sb * L.bytes;
        for (int r = 0; r < 8; ++r) {
            std::memcpy(&sbd.d, bp + L.d + 2 * r, 2);
            if (t == GGMLType::Q6_K) {
                sbd.dmin = 0;
                for (int G = 0; G < 16; ++G) sbd.sc[G] = bp[L.sc + 8 * G + r];
            } else {
                std::memcpy(&sbd.dmin, bp + L.dmin + 2 * r, 2);
                for (int j = 0; j < 8; ++j) { sbd.sc[j] = bp[L.sc + 8 * j + r]; sbd.m[j] = bp[L.m + 8 * j + r]; }
            }
            for (int col = 0; col < 256; ++col) {
                const int g = col / 4, p = col % 4;
                const uint8_t nb = bp[L.nib + (g / 2) * 32 + r * 4 + p];
                uint8_t c = static_cast<uint8_t>((g & 1) ? (nb >> 4) : (nb & 0xF));
                if (t == GGMLType::Q5_K) c = static_cast<uint8_t>(c | (((bp[L.hi + (g / 8) * 32 + r * 4 + p] >> (g % 8)) & 1) << 4));
                if (t == GGMLType::Q6_K) c = static_cast<uint8_t>(c | (((bp[L.hi + (g / 4) * 32 + r * 4 + p] >> (2 * (g % 4))) & 3) << 4));
                sbd.code[col] = c;
            }
            encode_raw(sbd, t, raw_rows + r * raw_row_bytes + sb * bb);
        }
    }
}

void dequantize_row_kq_ref(const uint8_t* raw_row, float* y, size_t k, GGMLType t) {
    const size_t bb = raw_block_bytes(t);
    KqSb s;
    for (size_t sb = 0; sb < k / QK; ++sb) {
        decode_raw(raw_row + sb * bb, t, s);
        const float d = fp16_to_fp32(s.d);
        float* o = y + sb * QK;
        if (t == GGMLType::Q6_K) {
            for (int e = 0; e < 256; ++e) o[e] = d * static_cast<float>(static_cast<int8_t>(s.sc[e / 16])) * static_cast<float>(s.code[e] - 32);
        } else {
            const float dmin = fp16_to_fp32(s.dmin);
            for (int e = 0; e < 256; ++e) {
                const float d1 = d * s.sc[e / 32];
                const float m1 = dmin * s.m[e / 32];
                o[e] = d1 * static_cast<float>(s.code[e]) - m1;
            }
        }
    }
}

void prepare_q8k_activations(const float* x, size_t n_tokens, size_t k, Q8ActBatch& act, ComputePool* pool) {
    act.k_tokens = n_tokens;
    act.k = k; // ensure_kq_rl / gathers size their tiles from it
    act.kq_rl_valid = false;
    act.kqs.resize(n_tokens * k);
    act.kd.resize(n_tokens * (k / QK));
    act.kbs16.resize(n_tokens * (k / 16));
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            quantize_token_q8k(x + t * k, k, act.kqs.data() + t * k, act.kd.data() + t * (k / QK),
                               act.kbs16.data() + t * (k / 16));
        }
    };
    if (pool && n_tokens >= 4 && pool->num_threads() > 1) pool->parallel_for_range(n_tokens, 1, work);
    else work(0, n_tokens, 0);
}

void gemv_kq_rowpanel8_ref(const uint8_t* packed_w, const Q8ActBatch& act, size_t token,
                           float* out, size_t cols, size_t rows, GGMLType t) {
    const size_t n_sb = cols / QK;
    const size_t pb = n_sb * kq_layout(t).bytes;
    for (size_t p = 0; p < rows / 8; ++p) kq_panel_scalar(packed_w + p * pb, n_sb, t, act, token, out + p * 8);
}

namespace {

// Interleave one tile [t0 .. t0+n) of Q8_K tokens into dst's row-lane buffers.
void pack_q8k_tile(const Q8ActBatch& src, const int32_t* tok_idx, size_t src_off,
                   size_t K, size_t nsb, size_t t0, size_t n, const Q8ActBatch& dst) {
    for (size_t sb = 0; sb < nsb; ++sb) {
        for (size_t t = 0; t < n; ++t) {
            const size_t src_t = tok_idx ? static_cast<size_t>(tok_idx[t0 + t]) : (src_off + t0 + t);
            const size_t rec = t0 * nsb + sb * n + t; // record index within this tile's region
            std::memcpy(dst.kqs_rl.data() + t0 * K + (sb * n + t) * QK,
                        src.kqs.data() + src_t * K + sb * QK, QK);
            dst.kd_rl[rec] = src.kd[src_t * nsb + sb];
            const int32_t* bs = src.kbs16.data() + src_t * (K / 16) + sb * 16;
            for (int j = 0; j < 8; ++j) dst.kb32_rl[rec * 8 + j] = bs[2 * j] + bs[2 * j + 1];
            for (int g = 0; g < 16; ++g) dst.kn16_rl[rec * 16 + g] = -32 * bs[g];
        }
    }
}

} // namespace

// Interleave Q8_K activations into tiles of nt tokens (see Q8ActBatch::kqs_rl).
void ensure_kq_rl(ComputePool& pool, const Q8ActBatch& act, size_t nt) {
    if (act.kq_rl_valid && act.kq_rl_nt == nt) return;
    const size_t M = act.k_tokens, K = act.k, nsb = K / QK;
    act.kqs_rl.resize(M * K);
    act.kd_rl.resize(M * nsb);
    act.kb32_rl.resize(M * nsb * 8);
    act.kn16_rl.resize(M * nsb * 16);
    const size_t n_tiles = (M + nt - 1) / nt;
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t T = b; T < e; ++T) {
            const size_t t0 = static_cast<size_t>(T) * nt;
            const size_t n = (std::min)(nt, M - t0);
            pack_q8k_tile(act, nullptr, 0, K, nsb, t0, n, act);
        }
    };
    if (n_tiles >= 4 && pool.num_threads() > 1) pool.parallel_for_range(n_tiles, 1, work);
    else work(0, n_tiles, 0);
    act.kq_rl_nt = nt;
    act.kq_rl_valid = true;
}

void gather_q8k_groups_rl(ComputePool& pool, const Q8ActBatch& src, size_t nt,
                          const KqGatherGroup* groups, size_t n_groups) {
    if (n_groups == 0) return;
    const size_t K = src.k, nsb = K / QK, n16 = K / 16;
    if (nt == 0) {
        for (size_t gi = 0; gi < n_groups; ++gi) {
            const KqGatherGroup& g = groups[gi];
            Q8ActBatch& dst = *g.dst;
            dst.n_tokens = g.n_tokens;
            dst.k_tokens = g.n_tokens;
            dst.k = K;
            dst.n_kb = K / 32;
            dst.kqs.resize(g.n_tokens * K);
            dst.kd.resize(g.n_tokens * nsb);
            dst.kbs16.resize(g.n_tokens * n16);
            for (size_t t = 0; t < g.n_tokens; ++t) {
                const size_t src_t = g.tok_idx ? static_cast<size_t>(g.tok_idx[t]) : (g.src_off + t);
                std::memcpy(dst.kqs.data() + t * K, src.kqs.data() + src_t * K, K);
                std::memcpy(dst.kd.data() + t * nsb, src.kd.data() + src_t * nsb, nsb * sizeof(float));
                std::memcpy(dst.kbs16.data() + t * n16, src.kbs16.data() + src_t * n16, n16 * sizeof(int32_t));
            }
            dst.kq_rl_nt = 0;
            dst.kq_rl_valid = false;
        }
        return;
    }

    std::vector<uint64_t> prefix(n_groups + 1, 0);
    for (size_t gi = 0; gi < n_groups; ++gi) {
        const KqGatherGroup& g = groups[gi];
        Q8ActBatch& dst = *g.dst;
        const size_t M = g.n_tokens;
        dst.n_tokens = M;
        dst.k_tokens = M;
        dst.k = K;
        dst.n_kb = K / 32;
        dst.kqs_rl.resize(M * K);
        dst.kd_rl.resize(M * nsb);
        dst.kb32_rl.resize(M * nsb * 8);
        dst.kn16_rl.resize(M * nsb * 16);
        dst.kq_rl_nt = nt;
        dst.kq_rl_valid = true;
        prefix[gi + 1] = prefix[gi] + (M + nt - 1) / nt;
    }
    const uint64_t total_tiles = prefix[n_groups];
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        size_t gi = static_cast<size_t>(std::upper_bound(prefix.begin(), prefix.end(), b) - prefix.begin()) - 1;
        for (uint64_t tile = b; tile < e; ++tile) {
            while (tile >= prefix[gi + 1]) ++gi;
            const KqGatherGroup& g = groups[gi];
            const size_t local_T = static_cast<size_t>(tile - prefix[gi]);
            const size_t t0 = local_T * nt;
            const size_t n = (std::min)(nt, g.n_tokens - t0);
            pack_q8k_tile(src, g.tok_idx, g.src_off, K, nsb, t0, n, *g.dst);
        }
    };
    if (total_tiles >= 4 && pool.num_threads() > 1) pool.parallel_for_range(total_tiles, 1, work);
    else work(0, total_tiles, 0);
}

void matmul_kq_packed(ComputePool& pool, const JitKernels& jk, const uint8_t* packed_w, const Q8ActBatch& act,
                      float* out, size_t cols, size_t rows, GGMLType t) {
    const size_t n_sb = cols / QK;
    const size_t panels = rows / 8;
    const size_t pb = n_sb * kq_layout(t).bytes;
    const size_t M = act.k_tokens;
    const size_t nt = jk.kq_nt_max;
    const int ti = (t == GGMLType::Q4_K) ? 0 : (t == GGMLType::Q5_K ? 1 : 2);
    if (nt > 0) ensure_kq_rl(pool, act, nt);
    auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
        for (uint64_t p = gb; p < ge; ++p) {
            const uint8_t* wp = packed_w + p * pb;
            float* op = out + p * 8;
            if (nt == 0) {
                for (size_t tok = 0; tok < M; ++tok) kq_panel_scalar(wp, n_sb, t, act, tok, op + tok * rows);
                continue;
            }
            for (size_t t0 = 0; t0 < M; t0 += nt) {
                const size_t n = (std::min)(nt, M - t0);
                KqArgs a{wp, n_sb,
                         act.kqs_rl.data() + t0 * act.k,
                         act.kd_rl.data() + t0 * n_sb,
                         act.kb32_rl.data() + t0 * n_sb * 8,
                         act.kn16_rl.data() + t0 * n_sb * 16,
                         op + t0 * rows, rows * sizeof(float)};
                jk.kq_tile[ti][n](&a);
            }
        }
    };
    if (panels >= 64 && pool.num_threads() > 1) pool.parallel_for_dynamic(panels, 8, work, M >= 16 || pool.decode_ecores(), 2, 32);
    else pool.parallel_for_range(panels, 1, work);
}


void matmul_kq_multi(ComputePool& pool, const JitKernels& jk, const KqTarget* tg, size_t n_targets) {
    if (n_targets == 0) return;
    const size_t nt = jk.kq_nt_max;
    std::vector<uint64_t> prefix(n_targets + 1, 0); size_t max_M = 0;
    for (size_t i = 0; i < n_targets; ++i) {
        if (nt > 0) ensure_kq_rl(pool, *tg[i].act, nt); max_M = (std::max)(max_M, tg[i].act->k_tokens);
        prefix[i + 1] = prefix[i] + tg[i].rows / 8;
    }
    auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
        size_t i = static_cast<size_t>(std::upper_bound(prefix.begin(), prefix.end(), gb) - prefix.begin()) - 1;
        for (uint64_t g = gb; g < ge; ++g) {
            while (g >= prefix[i + 1]) ++i;
            const KqTarget& T = tg[i];
            const uint64_t p = g - prefix[i];
            const size_t n_sb = T.cols / QK;
            const Q8ActBatch& act = *T.act;
            const size_t M = act.k_tokens;
            float* op = T.out + p * 8;
            if (T.type == GGMLType::IQ4_XS) {
                const uint8_t* wp = T.w + p * n_sb * 8 * 136;
                if (nt == 0) {
                    for (size_t tok = 0; tok < M; ++tok)
                        iq4_xs_panel8_tile(wp, n_sb, act.kqs.data() + tok * act.k, act.kd.data() + tok * n_sb, 1,
                                           op + tok * T.rows, T.rows);
                } else {
                    for (size_t t0 = 0; t0 < M; t0 += nt) {
                        const size_t n = (std::min)(nt, M - t0);
                        iq4_xs_panel8_tile(wp, n_sb, act.kqs_rl.data() + t0 * act.k, act.kd_rl.data() + t0 * n_sb, n,
                                           op + t0 * T.rows, T.rows);
                    }
                }
                continue;
            }
            const size_t pb = n_sb * kq_layout(T.type).bytes;
            const uint8_t* wp = T.w + p * pb;
            if (nt == 0) {
                for (size_t tok = 0; tok < M; ++tok) kq_panel_scalar(wp, n_sb, T.type, act, tok, op + tok * T.rows);
                continue;
            }
            const int ti = (T.type == GGMLType::Q4_K) ? 0 : (T.type == GGMLType::Q5_K ? 1 : 2);
            for (size_t t0 = 0; t0 < M; t0 += nt) {
                const size_t n = (std::min)(nt, M - t0);
                KqArgs a{wp, n_sb,
                         act.kqs_rl.data() + t0 * act.k,
                         act.kd_rl.data() + t0 * n_sb,
                         act.kb32_rl.data() + t0 * n_sb * 8,
                         act.kn16_rl.data() + t0 * n_sb * 16,
                         op + t0 * T.rows, T.rows * sizeof(float)};
                jk.kq_tile[ti][n](&a);
            }
        }
    };
    const uint64_t total = prefix[n_targets];
    if (total >= 64 && pool.num_threads() > 1) pool.parallel_for_dynamic(total, 4, work, max_M >= 16 || pool.decode_ecores(), 2, 32);
    else pool.parallel_for_range(total, 1, work);
}

} // namespace winfer
