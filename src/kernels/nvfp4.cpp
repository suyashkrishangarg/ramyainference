#include "kernels/nvfp4.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace winfer {

namespace {

constexpr int8_t kFp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

struct Ue4m3LutInit {
    float lut[256]{};
    Ue4m3LutInit() {
        for (int i = 0; i < 256; ++i) lut[i] = ue4m3_to_fp32_half(static_cast<uint8_t>(i));
    }
};

float dot_nvfp4_blocks_scalar(const uint8_t* blk_ptr, size_t row_blk_stride,
                                const int8_t* x_qs, const float* x_dx,
                                const float* lut, size_t n_kb) {
    float sumf = 0.0f;
    for (size_t ib = 0; ib < n_kb; ++ib) {
        const uint8_t* b = blk_ptr + ib * row_blk_stride;
        const int8_t* yq0 = x_qs + ib * 64;
        const int8_t* yq1 = yq0 + 32;
        const float dy0 = x_dx[2 * ib + 0];
        const float dy1 = x_dx[2 * ib + 1];
        for (int s = 0; s < 4; ++s) {
            const float scale = lut[b[s]] * ((s < 2) ? dy0 : dy1);
            const int8_t* yq = (s < 2) ? (yq0 + s * 16) : (yq1 + (s - 2) * 16);
            int32_t sumi = 0;
            const uint8_t* qsub = b + 4 + s * 8;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = qsub[j];
                sumi += static_cast<int32_t>(kFp4Values[byte & 0x0F]) * static_cast<int32_t>(yq[j + 0]);
                sumi += static_cast<int32_t>(kFp4Values[byte >> 4])   * static_cast<int32_t>(yq[j + 8]);
            }
            sumf = std::fmaf(scale, static_cast<float>(sumi), sumf);
        }
    }
    return sumf;
}

void eval_nvfp4_rl_panel_scalar(const uint8_t* wp, size_t n_kb, const Q8ActBatch& act,
                                size_t M, size_t out_row, float* out, size_t out_stride,
                                const float* lut) {
    const size_t x_n_kb = act.n_kb;
    for (size_t t = 0; t < M; ++t) {
        const int8_t* xq = act.qs.data() + t * act.k;
        const float* xd = act.dx.data() + t * x_n_kb;
        for (size_t lane = 0; lane < 8; ++lane) {
            float sum = 0.0f;
            for (size_t kb = 0; kb < n_kb; ++kb) {
                const uint8_t* kp = wp + kb * 288;
                const uint8_t* pd = kp;
                const uint8_t* pv = kp + 32;
                for (int s = 0; s < 4; ++s) {
                    const float scale = lut[pd[s * 8 + lane]] * xd[kb * 2 + (s >> 1)];
                    const int8_t* yq = xq + kb * 64 + s * 16;
                    const uint8_t* vs = pv + s * 64;
                    int32_t idot = 0;
                    for (int p = 0; p < 4; ++p) {
                        const uint8_t b0 = vs[0  + lane * 4 + p];
                        const uint8_t b1 = vs[32 + lane * 4 + p];
                        idot += static_cast<int32_t>(kFp4Values[b0 & 0x0F]) * static_cast<int32_t>(yq[0  + p]);
                        idot += static_cast<int32_t>(kFp4Values[b0 >> 4])   * static_cast<int32_t>(yq[8  + p]);
                        idot += static_cast<int32_t>(kFp4Values[b1 & 0x0F]) * static_cast<int32_t>(yq[4  + p]);
                        idot += static_cast<int32_t>(kFp4Values[b1 >> 4])   * static_cast<int32_t>(yq[12 + p]);
                    }
                    sum = std::fmaf(scale, static_cast<float>(idot), sum);
                }
            }
            out[t * out_stride + out_row + lane] = sum;
        }
    }
}

void nvfp4_eval_panel_range(const JitKernels& jk, const uint8_t* packed_w, const Q8ActBatch& act,
                            float* out, size_t cols, size_t rows, uint64_t pb_idx_start, uint64_t pb_idx_end,
                            bool direct_rl) {
    const size_t n_kb = cols / 64;
    const size_t x_n_kb = act.n_kb;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t panel_bytes = n_kb * 8 * sizeof(BlockNVFP4);
    const size_t M = act.n_tokens;
    const float* lut = nvfp4_ue4m3_half_lut();
    const size_t t_blk = (std::min)(size_t(63), (std::max)(size_t(3), ((640 * 1024) / cols / 3) * 3));

    if (direct_rl && pb_idx_start < full_panels) {
        const uint64_t full_end = (std::min)(pb_idx_end, static_cast<uint64_t>(full_panels));
        if (jk.nvfp4_rl_nt_max > 0 && jk.nvfp4_rl_tile[1] != nullptr && act.nv_rl_valid) {
            if (M == 1) {
                Nvfp4RlArgs args{
                    packed_w + pb_idx_start * panel_bytes, n_kb, lut,
                    act.nv_qs_rl.data(), act.nv_dx_rl.data(), act.nv_xs_rl.data(),
                    out + pb_idx_start * 8, rows * sizeof(float),
                    static_cast<size_t>(full_end - pb_idx_start)
                };
                jk.nvfp4_rl_tile[1](&args);
            } else {
                const size_t nt = static_cast<size_t>(jk.nvfp4_rl_nt_max);
                const size_t n_sub_all = n_kb * 4;
                for (uint64_t g = pb_idx_start; g < full_end; ++g) {
                    const uint8_t* wp = packed_w + g * panel_bytes;
                    for (size_t tb = 0; tb < M; tb += nt) {
                        const size_t n = (std::min)(nt, M - tb);
                        const int8_t*  xq_t = act.nv_qs_rl.data() + tb * cols;
                        const float*   xd_t = act.nv_dx_rl.data() + tb * n_sub_all;
                        const int32_t* xs_t = act.nv_xs_rl.data() + tb * n_sub_all;
                        Nvfp4RlArgs args{
                            wp, n_kb, lut, xq_t, xd_t, xs_t,
                            out + tb * rows + g * 8, rows * sizeof(float), 1
                        };
                        jk.nvfp4_rl_tile[n](&args);
                    }
                }
            }
        } else {
            for (uint64_t g = pb_idx_start; g < full_end; ++g) {
                eval_nvfp4_rl_panel_scalar(packed_w + g * panel_bytes, n_kb, act, M, static_cast<size_t>(g * 8), out, rows, lut);
            }
        }
        pb_idx_start = full_end;
    }

    if (M == 1 && pb_idx_start < full_panels && jk.gemv_nvfp4_panel8_multi) {
        const uint64_t full_end = (std::min)(pb_idx_end, static_cast<uint64_t>(full_panels));
        jk.gemv_nvfp4_panel8_multi(packed_w + pb_idx_start * panel_bytes, act.qs.data(), act.dx.data(),
                                    lut, out + pb_idx_start * 8, n_kb, static_cast<size_t>(full_end - pb_idx_start));
        pb_idx_start = full_end;
    }

    for (uint64_t g = pb_idx_start; g < pb_idx_end; ++g) {
        const uint8_t* wp = packed_w + g * panel_bytes;
        const size_t lanes = (g < full_panels) ? 8 : tail_rows;
        if (lanes < 8) {
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = act.qs.data() + t * cols;
                const float* xd = act.dx.data() + t * x_n_kb;
                for (size_t l = 0; l < lanes; ++l) {
                    out[t * rows + g * 8 + l] = dot_nvfp4_blocks_scalar(
                        wp + l * sizeof(BlockNVFP4), lanes * sizeof(BlockNVFP4), xq, xd, lut, n_kb);
                }
            }
            continue;
        }
        if (!jk.gemv_nvfp4_panel8) {
            for (size_t t = 0; t < M; ++t) {
                const int8_t* xq = act.qs.data() + t * cols;
                const float* xd = act.dx.data() + t * x_n_kb;
                for (size_t l = 0; l < 8; ++l) {
                    out[t * rows + g * 8 + l] = dot_nvfp4_blocks_scalar(
                        wp + l * sizeof(BlockNVFP4), 8 * sizeof(BlockNVFP4), xq, xd, lut, n_kb);
                }
            }
            continue;
        }
        for (size_t tb = 0; tb < M; tb += t_blk) {
            const size_t te = (std::min)(M, tb + t_blk);
            const size_t tn = te - tb;
            const size_t n_tri = tn / 3;
            const size_t t_rem = tb + n_tri * 3;
            if (jk.gemm_nvfp4_tile4x3 && n_tri > 0) {
                for (size_t half = 0; half < 2; ++half) {
                    Nvfp4TileArgs a{
                        wp,
                        act.qs.data() + tb * cols,
                        act.dx.data() + tb * x_n_kb,
                        lut,
                        out + tb * rows + g * 8,
                        n_kb,
                        half,
                        n_tri,
                        cols,
                        x_n_kb * sizeof(float),
                        rows * sizeof(float)
                    };
                    jk.gemm_nvfp4_tile4x3(&a);
                }
            } else {
                for (size_t t = tb; t < t_rem; ++t) {
                    jk.gemv_nvfp4_panel8(wp, act.qs.data() + t * cols, act.dx.data() + t * x_n_kb,
                                         lut, out + t * rows + g * 8, n_kb);
                }
            }
            for (size_t t = t_rem; t < te; ++t) {
                if (n_tri == 0) { // no triplets in this block (decode, M <= 2): the JIT GEMV, as before
                    jk.gemv_nvfp4_panel8(wp, act.qs.data() + t * cols, act.dx.data() + t * x_n_kb,
                                         lut, out + t * rows + g * 8, n_kb);
                    continue;
                }
                // Legacy GEMV sums even/odd subblocks separately. Keep tails after triplets in
                // the reference FMA order, matching the triplet GEMM above.
                for (size_t l = 0; l < 8; ++l) {
                    out[t * rows + g * 8 + l] = dot_nvfp4_blocks_scalar(
                        wp + l * sizeof(BlockNVFP4), 8 * sizeof(BlockNVFP4),
                        act.qs.data() + t * cols, act.dx.data() + t * x_n_kb, lut, n_kb);
                }
            }
        }
    }
}

} // namespace

const float* nvfp4_ue4m3_half_lut() {
    static const Ue4m3LutInit s_lut;
    return s_lut.lut;
}

void dequantize_row_nvfp4_ref(const uint8_t* raw_row, float* y, size_t k) {
    const size_t nb = k / 64;
    const float* lut = nvfp4_ue4m3_half_lut();
    for (size_t i = 0; i < nb; ++i) {
        const auto* blk = reinterpret_cast<const BlockNVFP4*>(raw_row + i * sizeof(BlockNVFP4));
        for (int s = 0; s < 4; ++s) {
            const float d = lut[blk->d[s]];
            float* yb = y + i * 64 + s * 16;
            const uint8_t* qs = blk->qs + s * 8;
            for (int j = 0; j < 8; ++j) {
                yb[j + 0] = static_cast<float>(kFp4Values[qs[j] & 0x0F]) * d;
                yb[j + 8] = static_cast<float>(kFp4Values[qs[j] >> 4])   * d;
            }
        }
    }
}

void gemv_nvfp4_rowpanel8_ref(const uint8_t* packed_w, const Q8ActBatch& act, size_t token,
                              float* out, size_t cols, size_t rows) {
    const size_t n_kb = cols / 64;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t panel_bytes = n_kb * 8 * sizeof(BlockNVFP4);
    const int8_t* xq = act.qs.data() + token * cols;
    const float* xd = act.dx.data() + token * act.n_kb;
    const float* lut = nvfp4_ue4m3_half_lut();

    for (size_t p = 0; p < full_panels; ++p) {
        const uint8_t* wp = packed_w + p * panel_bytes;
        for (size_t l = 0; l < 8; ++l) {
            out[p * 8 + l] = dot_nvfp4_blocks_scalar(wp + l * sizeof(BlockNVFP4), 8 * sizeof(BlockNVFP4), xq, xd, lut, n_kb);
        }
    }
    if (tail_rows > 0) {
        const uint8_t* wp = packed_w + full_panels * panel_bytes;
        for (size_t l = 0; l < tail_rows; ++l) {
            out[full_panels * 8 + l] = dot_nvfp4_blocks_scalar(wp + l * sizeof(BlockNVFP4), tail_rows * sizeof(BlockNVFP4), xq, xd, lut, n_kb);
        }
    }
}

void matmul_nvfp4_packed(ComputePool& pool, const JitKernels& jk, const uint8_t* packed_w,
                         const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                         bool direct_rl) {
    if (direct_rl && jk.nvfp4_rl_nt_max > 0) {
        ensure_nvfp4_rl_layout(pool, act, jk.nvfp4_rl_nt_max);
    }
    const size_t total_panels = (rows + 7) / 8;
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        nvfp4_eval_panel_range(jk, packed_w, act, out, cols, rows, b, e, direct_rl);
    };
    if (total_panels >= 64 && pool.num_threads() > 1) pool.parallel_for_dynamic(total_panels, 4, work, true, 2, 32);
    else pool.parallel_for_range(total_panels, 1, work);
}

void matmul_nvfp4_multi(ComputePool& pool, const JitKernels& jk, const Nvfp4Target* tg, size_t n_targets) {
    if (n_targets == 0) return;
    if (jk.nvfp4_rl_nt_max > 0) {
        for (size_t i = 0; i < n_targets; ++i) {
            if (tg[i].direct_rl && tg[i].act && !tg[i].act->nv_rl_valid) {
                ensure_nvfp4_rl_layout(pool, *tg[i].act, jk.nvfp4_rl_nt_max);
            }
        }
    }
    std::vector<uint64_t> prefix(n_targets + 1, 0);
    for (size_t i = 0; i < n_targets; ++i) prefix[i + 1] = prefix[i] + (tg[i].rows + 7) / 8;
    const uint64_t total = prefix[n_targets];
    auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
        size_t i = static_cast<size_t>(std::upper_bound(prefix.begin(), prefix.end(), gb) - prefix.begin()) - 1;
        uint64_t g = gb;
        while (g < ge) {
            while (g >= prefix[i + 1]) ++i;
            const uint64_t b_loc = g - prefix[i];
            const uint64_t rem_target = prefix[i + 1] - prefix[i] - b_loc;
            const uint64_t take = (std::min)(rem_target, ge - g);
            const Nvfp4Target& T = tg[i];
            nvfp4_eval_panel_range(jk, T.w, *T.act, T.out, T.cols, T.rows, b_loc, b_loc + take, T.direct_rl);
            g += take;
        }
    };
    if (total >= 64 && pool.num_threads() > 1) pool.parallel_for_dynamic(total, 4, work, true, 2, 32);
    else pool.parallel_for_range(total, 1, work);
}

} // namespace winfer
