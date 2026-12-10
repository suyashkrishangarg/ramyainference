#include "kernels/ref_kernels.hpp"
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace winfer {

void quantize_row_q8_0_ref(const float* x, BlockQ8_0* y, size_t k) {
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = x + kb * 32;
        float amax = 0.0f;
        for (size_t j = 0; j < 32; ++j) {
            float v = std::fabs(xb[j]);
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[kb].d = fp32_to_fp16(d);
        for (size_t j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::roundf(xb[j] * id));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[kb].qs[j] = static_cast<int8_t>(q);
        }
    }
}

void dequantize_row_q8_0_ref(const BlockQ8_0* x, float* y, size_t k) {
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float d = fp16_to_fp32(x[kb].d);
        for (size_t j = 0; j < 32; ++j) {
            y[kb * 32 + j] = static_cast<float>(x[kb].qs[j]) * d;
        }
    }
}

void dequantize_row_q8_0_panel_lane(const uint8_t* panel_ptr, size_t lanes_in_panel, size_t lane,
                                    size_t n_kb, float* out) {
    const size_t kb_stride = lanes_in_panel * 34;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const uint8_t* kp = panel_ptr + kb * kb_stride;
        const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
        const float d = fp16_to_fp32(ds[lane]);
        const uint8_t* q = kp + lanes_in_panel * 2 + lane * 32;
        for (size_t j = 0; j < 32; ++j) {
            int8_t w = static_cast<int8_t>(q[j] ^ 0x80u);
            out[kb * 32 + j] = static_cast<float>(w) * d;
        }
    }
}

void gemv_q8_0_rowpanel8_ref(const uint8_t* packed_w, const BlockQ8_0* x_q8,
                             float* out, size_t cols, size_t rows) {
    const size_t n_kb = cols / 32;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;

    auto run_group = [&](const uint8_t* base, size_t base_r, size_t lanes) {
        const size_t kb_stride = lanes * 34;
        for (size_t lane = 0; lane < lanes; ++lane) {
            float sum = 0.0f;
            for (size_t kb = 0; kb < n_kb; ++kb) {
                const uint8_t* kp = base + kb * kb_stride;
                const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
                const float dw = fp16_to_fp32(ds[lane]);
                const float dx = fp16_to_fp32(x_q8[kb].d);
                const uint8_t* wq = kp + lanes * 2 + lane * 32;
                int32_t idot = 0;
                for (size_t j = 0; j < 32; ++j) {
                    int32_t w = static_cast<int8_t>(wq[j] ^ 0x80u);
                    idot += w * static_cast<int32_t>(x_q8[kb].qs[j]);
                }
                sum = std::fmaf(static_cast<float>(idot), dw * dx, sum);
            }
            out[base_r + lane] = sum;
        }
    };

    size_t offset = 0;
    for (size_t p = 0; p < full_panels; ++p) {
        run_group(packed_w + offset, p * 8, 8);
        offset += n_kb * 8 * 34;
    }
    if (tail_rows > 0) {
        run_group(packed_w + offset, full_panels * 8, tail_rows);
    }
}

namespace {

template <typename GroupFn>
void run_rowpanel8_ref_loop(const uint8_t* packed_w, size_t n_kb, size_t rows,
                            size_t lane_kb_bytes, GroupFn&& group_fn) {
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    size_t offset = 0;
    for (size_t p = 0; p < full_panels; ++p) {
        group_fn(packed_w + offset, p * 8, 8);
        offset += n_kb * 8 * lane_kb_bytes;
    }
    if (tail_rows > 0) {
        group_fn(packed_w + offset, full_panels * 8, tail_rows);
    }
}

} // namespace

void dequantize_row_q4_0_ref(const BlockQ4_0* x, float* y, size_t k) {
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float d = fp16_to_fp32(x[kb].d);
        for (size_t j = 0; j < 16; ++j) {
            const int x0 = static_cast<int>(x[kb].qs[j] & 0x0Fu);
            const int x1 = static_cast<int>(x[kb].qs[j] >> 4);
            y[kb * 32 + j]      = static_cast<float>(x0 - 8) * d;
            y[kb * 32 + j + 16] = static_cast<float>(x1 - 8) * d;
        }
    }
}

void dequantize_row_q4_0_panel_lane(const uint8_t* panel_ptr, size_t lanes_in_panel, size_t lane,
                                    size_t n_kb, float* out) {
    const size_t kb_stride = lanes_in_panel * 18;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const uint8_t* kp = panel_ptr + kb * kb_stride;
        const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
        const float d = fp16_to_fp32(ds[lane]);
        const uint8_t* q = kp + lanes_in_panel * 2 + lane * 16;
        for (size_t j = 0; j < 16; ++j) {
            out[kb * 32 + j]      = static_cast<float>(static_cast<int>(q[j] & 0x0Fu) - 8) * d;
            out[kb * 32 + j + 16] = static_cast<float>(static_cast<int>(q[j] >> 4) - 8) * d;
        }
    }
}

void gemv_q4_0_rowpanel8_ref(const uint8_t* packed_w, const BlockQ8_0* x_q8,
                             float* out, size_t cols, size_t rows) {
    const size_t n_kb = cols / 32;
    run_rowpanel8_ref_loop(packed_w, n_kb, rows, 18, [&](const uint8_t* base, size_t base_r, size_t lanes) {
        const size_t kb_stride = lanes * 18;
        for (size_t lane = 0; lane < lanes; ++lane) {
            float sum = 0.0f;
            for (size_t kb = 0; kb < n_kb; ++kb) {
                const uint8_t* kp = base + kb * kb_stride;
                const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
                const float dw = fp16_to_fp32(ds[lane]);
                const float dx = fp16_to_fp32(x_q8[kb].d);
                const uint8_t* wq = kp + lanes * 2 + lane * 16;
                int32_t idot = 0;
                int32_t xsum = 0;
                for (size_t j = 0; j < 16; ++j) {
                    const int32_t x0 = static_cast<int32_t>(x_q8[kb].qs[j]);
                    const int32_t x1 = static_cast<int32_t>(x_q8[kb].qs[j + 16]);
                    idot += static_cast<int32_t>(wq[j] & 0x0Fu) * x0 + static_cast<int32_t>(wq[j] >> 4) * x1;
                    xsum += x0 + x1;
                }
                sum = std::fmaf(static_cast<float>(idot - 8 * xsum), dw * dx, sum);
            }
            out[base_r + lane] = sum;
        }
    });
}

uint32_t pq2_panel_code(const uint8_t* q_base, size_t lanes, size_t lane, size_t c) {
    if (lanes == 8) {
        // Bit-plane row-lane layout (P_ROWPANEL8_PQ2PL full panels).
        const size_t idx = (c >> 5) * 8 + ((c >> 2) & 7);
        return (q_base[(idx >> 2) * 32 + lane * 4 + (c & 3)] >> (2 * (idx & 3))) & 0x03u;
    }
    // Tail panels keep the SoA layout: 4 sub-blocks of [qs[lanes][8]].
    const uint8_t* qs = q_base + (c >> 5) * (lanes * 8) + lane * 8;
    const size_t j = c & 31;
    return (qs[j >> 2] >> (2 * (j & 3))) & 0x03u;
}

void dequantize_row_ptq1_0_ref(const BlockPTQ1_0* x, float* y, size_t k) {
    static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    auto trit = [](uint8_t b, int n) {
        return static_cast<int>((static_cast<uint16_t>(static_cast<uint8_t>(b * pow3[n])) * 3) >> 8);
    };
    for (size_t kb = 0; kb < k / 128; ++kb) {
        const BlockPTQ1_0& b = x[kb];
        const float d = fp16_to_fp32(b.d);
        float* o = y + kb * 128;
        for (int n = 0; n < 5; ++n) for (int m = 0; m < 16; ++m) o[n * 16 + m] = static_cast<float>(trit(b.qs[m], n) - 1) * d;
        for (int n = 0; n < 5; ++n) for (int m = 0; m < 8; ++m) o[80 + n * 8 + m] = static_cast<float>(trit(b.qs[16 + m], n) - 1) * d;
        for (int n = 0; n < 4; ++n) for (int m = 0; m < 2; ++m) o[120 + n * 2 + m] = static_cast<float>(trit(b.qh[m], n) - 1) * d;
    }
}

void dequantize_row_pq2_0_ref(const BlockPQ2_0* x, float* y, size_t k) {
    const size_t n_kb = k / 128;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float d = fp16_to_fp32(x[kb].d);
        for (size_t j = 0; j < 128; ++j) {
            const int u = static_cast<int>((x[kb].qs[j >> 2] >> (2 * (j & 3))) & 0x03u);
            y[kb * 128 + j] = static_cast<float>(u - 1) * d;
        }
    }
}

void dequantize_row_pq2_0_panel_lane(const uint8_t* panel_ptr, size_t lanes_in_panel, size_t lane,
                                     size_t n_kb, float* out) {
    const size_t kb_stride = lanes_in_panel * 34;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const uint8_t* kp = panel_ptr + kb * kb_stride;
        const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
        const float d = fp16_to_fp32(ds[lane]);
        const uint8_t* q_base = kp + lanes_in_panel * 2;
        for (size_t c = 0; c < 128; ++c) {
            const int u = static_cast<int>(pq2_panel_code(q_base, lanes_in_panel, lane, c));
            out[kb * 128 + c] = static_cast<float>(u - 1) * d;
        }
    }
}

void gemv_pq2_0_rowpanel8_ref(const uint8_t* packed_w, const BlockQ8_0* x_q8,
                              float* out, size_t cols, size_t rows) {
    const size_t n_kb = cols / 128;
    run_rowpanel8_ref_loop(packed_w, n_kb, rows, 34, [&](const uint8_t* base, size_t base_r, size_t lanes) {
        const size_t kb_stride = lanes * 34;
        for (size_t lane = 0; lane < lanes; ++lane) {
            float sum = 0.0f;
            for (size_t kb = 0; kb < n_kb; ++kb) {
                const uint8_t* kp = base + kb * kb_stride;
                const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
                const float dw = fp16_to_fp32(ds[lane]);
                const uint8_t* q_base = kp + lanes * 2;
                float kb_acc = 0.0f;
                for (size_t s = 0; s < 4; ++s) {
                    const BlockQ8_0& xb = x_q8[kb * 4 + s];
                    const float dx = fp16_to_fp32(xb.d);
                    int32_t idot = 0;
                    int32_t xsum = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        const int32_t u = static_cast<int32_t>(pq2_panel_code(q_base, lanes, lane, s * 32 + j));
                        const int32_t xv = static_cast<int32_t>(xb.qs[j]);
                        idot += u * xv;
                        xsum += xv;
                    }
                    kb_acc = std::fmaf(static_cast<float>(idot - xsum), dx, kb_acc);
                }
                sum = std::fmaf(kb_acc, dw, sum);
            }
            out[base_r + lane] = sum;
        }
    });
}

void gdn_v_perm_ref(const float* in, float* out, size_t hd, size_t nk, size_t rep) {
    for (size_t k = 0; k < nk; ++k) {
        for (size_t r = 0; r < rep; ++r) {
            const float* src = in + (r * nk + k) * hd;
            float* dst = out + (k * rep + r) * hd;
            std::memcpy(dst, src, hd * sizeof(float));
        }
    }
}

void fwht_block_ref(const float* in, float* out, size_t n, size_t block_size) {
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_size));
    std::vector<float> buf(block_size);
    for (size_t off = 0; off < n; off += block_size) {
        std::memcpy(buf.data(), in + off, block_size * sizeof(float));
        for (size_t half = block_size >> 1; half >= 1; half >>= 1) {
            const size_t step = half << 1;
            for (size_t base = 0; base < block_size; base += step) {
                for (size_t j = 0; j < half; ++j) {
                    const float a = buf[base + j];
                    const float b = buf[base + j + half];
                    buf[base + j]        = a + b;
                    buf[base + j + half] = a - b;
                }
            }
        }
        for (size_t j = 0; j < block_size; ++j) {
            out[off + j] = buf[j] * inv_sqrt;
        }
    }
}

void hadamard_forward_ref(const float* in, float* out, size_t n, size_t block_size,
                          const float* signs, size_t perm_hd, size_t perm_nk, size_t perm_rep) {
    std::vector<float> tmp(n);
    const float* src = in;
    if (perm_rep > 1 && perm_hd > 0 && perm_nk > 0) {
        gdn_v_perm_ref(in, tmp.data(), perm_hd, perm_nk, perm_rep);
        src = tmp.data();
    }
    if (signs) {
        for (size_t i = 0; i < n; ++i) tmp[i] = src[i] * signs[i];
        src = tmp.data();
    }
    fwht_block_ref(src, out, n, block_size);
}

void hadamard_inverse_ref(const float* in, float* out, size_t n, size_t block_size,
                          const float* signs) {
    fwht_block_ref(in, out, n, block_size);
    if (signs) {
        for (size_t i = 0; i < n; ++i) out[i] *= signs[i];
    }
}

void rmsnorm_f32_ref(const float* x, const float* w, float* y, size_t n, float eps, bool zero_centered) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    if (zero_centered) {
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * (1.0f + w[i]);
    } else {
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }
}

namespace {
// cos / sin of pos * base^(-2i / rotary_dim) for i < rotary_dim / 2, computed once per call (shared by every head).
struct RopeTable {
    float c[512], s[512];
    RopeTable(size_t half, size_t rotary_dim, uint32_t pos, float freq_base) {
        for (size_t i = 0; i < half; ++i) {
            const double inv_freq = std::pow(static_cast<double>(freq_base),
                                             -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
            const double angle = static_cast<double>(pos) * inv_freq;
            c[i] = static_cast<float>(std::cos(angle));
            s[i] = static_cast<float>(std::sin(angle));
        }
    }
};
} // namespace

void rope_neox_f32_ref(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim, uint32_t pos, float freq_base) {
    const size_t half = rotary_dim / 2;
    if (half > 512) return;
    const RopeTable t(half, rotary_dim, pos, freq_base);
    for (size_t h = 0; h < n_heads; ++h) {
        float* vec = qk + h * head_dim;
        for (size_t i = 0; i < half; ++i) {
            const float x0 = vec[i];
            const float x1 = vec[i + half];
            vec[i]        = x0 * t.c[i] - x1 * t.s[i];
            vec[i + half] = x0 * t.s[i] + x1 * t.c[i];
        }
    }
}

void rope_norm_f32_ref(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim, uint32_t pos, float freq_base) {
    const size_t half = rotary_dim / 2;
    if (half > 512) return;
    const RopeTable t(half, rotary_dim, pos, freq_base);
    for (size_t h = 0; h < n_heads; ++h) {
        float* vec = qk + h * head_dim;
        for (size_t i = 0; i < half; ++i) {
            const float x0 = vec[2 * i];
            const float x1 = vec[2 * i + 1];
            vec[2 * i]     = x0 * t.c[i] - x1 * t.s[i];
            vec[2 * i + 1] = x0 * t.s[i] + x1 * t.c[i];
        }
    }
}

void swiglu_f32_ref(const float* gate, const float* up, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        out[i] = (g * sig) * up[i];
    }
}

void attn_decode_chunked_ref(const float* q, const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                             float* out, size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                             size_t max_seq, size_t seq_len, float scale) {
    constexpr size_t kChunk = 256;
    const size_t gqa = n_q_heads / n_kv_heads;
    const size_t n_chunks = (seq_len + kChunk - 1) / kChunk;

    std::vector<float> chunk_o(head_dim, 0.0f);
    for (size_t qh = 0; qh < n_q_heads; ++qh) {
        const size_t kvh = qh / gqa;
        const float* qv = q + qh * head_dim;
        const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
        const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;

        float acc_m = -INFINITY;
        float acc_d = 0.0f;
        std::vector<float> acc_o(head_dim, 0.0f);

        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t t0 = c * kChunk;
            const size_t t1 = (std::min)(seq_len, t0 + kChunk);
            float cm = -INFINITY;
            float cd = 0.0f;
            std::fill(chunk_o.begin(), chunk_o.end(), 0.0f);

            for (size_t t = t0; t < t1; ++t) {
                const uint16_t* kt = kc + t * head_dim;
                const uint16_t* vt = vc + t * head_dim;
                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += qv[d] * bf16_to_fp32(kt[d]);
                }
                const float s = dot * scale;
                if (s > cm) {
                    const float corr = std::exp(cm - s);
                    cd = cd * corr + 1.0f;
                    for (size_t d = 0; d < head_dim; ++d) {
                        chunk_o[d] = chunk_o[d] * corr + bf16_to_fp32(vt[d]);
                    }
                    cm = s;
                } else {
                    const float w = std::exp(s - cm);
                    cd += w;
                    for (size_t d = 0; d < head_dim; ++d) {
                        chunk_o[d] += w * bf16_to_fp32(vt[d]);
                    }
                }
            }

            if (c == 0) {
                acc_m = cm;
                acc_d = cd;
                acc_o = chunk_o;
            } else {
                const float new_m = (std::max)(acc_m, cm);
                const float alpha = std::exp(acc_m - new_m);
                const float beta  = std::exp(cm - new_m);
                acc_d = acc_d * alpha + cd * beta;
                for (size_t d = 0; d < head_dim; ++d) {
                    acc_o[d] = acc_o[d] * alpha + chunk_o[d] * beta;
                }
                acc_m = new_m;
            }
        }
        const float inv_d = acc_d > 0.0f ? (1.0f / acc_d) : 0.0f;
        float* qo = out + qh * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            qo[d] = acc_o[d] * inv_d;
        }
    }
}

void softmax_f32_ref(float* x, size_t n) {
    float mx = -INFINITY;
    for (size_t i = 0; i < n; ++i) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

uint32_t sample_argmax_f32(const float* logits, size_t vocab) {
    if (vocab == 0) return 0;
#if defined(__AVX2__) || defined(_MSC_VER)
    if (vocab >= 16) {
        __m256 vmax = _mm256_loadu_ps(logits);
        __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i vcur = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
        const __m256i vinc = _mm256_set1_epi32(8);
        size_t i = 8;
        for (; i + 8 <= vocab; i += 8) {
            __m256 vx = _mm256_loadu_ps(logits + i);
            __m256 cmp = _mm256_cmp_ps(vx, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, vx, cmp);
            vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(cmp));
            vcur = _mm256_add_epi32(vcur, vinc);
        }
        alignas(32) float vals[8];
        alignas(32) uint32_t idxs[8];
        _mm256_store_ps(vals, vmax);
        _mm256_store_si256(reinterpret_cast<__m256i*>(idxs), vidx);
        float best_v = vals[0];
        uint32_t best_i = idxs[0];
        for (int k = 1; k < 8; ++k) {
            if (vals[k] > best_v || (vals[k] == best_v && idxs[k] < best_i)) {
                best_v = vals[k];
                best_i = idxs[k];
            }
        }
        for (; i < vocab; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_i = static_cast<uint32_t>(i);
            }
        }
        return best_i;
    }
#endif
    uint32_t best_i = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = static_cast<uint32_t>(i);
        }
    }
    return best_i;
}

float philox4x32_uniform(uint64_t seed, uint64_t pos) {
    uint32_t c0 = static_cast<uint32_t>(pos & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(pos >> 32);
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    for (int round = 0; round < 10; ++round) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t nc0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = static_cast<uint32_t>(p1);
        uint32_t nc2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = static_cast<uint32_t>(p0);
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

} // namespace winfer
