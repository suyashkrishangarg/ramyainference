#include "jit_x86/jit_kernels.hpp"
#include "kernels/ref_kernels.hpp"

#include <xbyak.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace winfer {

void Q8ActBatch::resize(size_t tokens, size_t cols) {
    n_tokens = tokens;
    k = cols;
    n_kb = cols / 32;
    qs.resize(tokens * cols);
    dx.resize(tokens * n_kb);
    xsum128.resize(tokens * n_kb);
    pq2_valid = false;
    rl_valid = false;
    nv_rl_valid = false;
}

namespace {

// K1: Xbyak AVX-VNNI 8-row panel x 1 token GEMV
// Windows x64:
//   rcx = w_panel ([n_kb][uint16 d[8], uint8 qs[8][32] ^ 0x80], stride 272 B)
//   rdx = x_qs (32 B/kb)
//   r8  = x_dx (4 B/kb)
//   r9  = x_sum128 (4 B/kb)
//   [rsp+40] = float* out8
//   [rsp+48] = size_t n_kb
// Parameterized K1 / K1_multi generator for P_ROWPANEL8 weights:
// - use_vnni=true:  VEX vpdpbusd + x_sum128 subtraction
// - use_vnni=false: pure AVX2+FMA+F16C (vpxor 0x80 -> vpabsb + vpsignb -> vpmaddubsw + vpmaddwd)
// - multi=true:     loops n_panels consecutive panels in 1 call (zero per-panel XMM spills)
struct GenGemvPanel8Gen : Xbyak::CodeGenerator {
    GenGemvPanel8Gen(bool use_vnni, bool multi) : Xbyak::CodeGenerator(12288) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        mov(r10, ptr[rsp + 40]); // out
        mov(r11, ptr[rsp + 48]); // n_kb
        if (multi) mov(rax, ptr[rsp + 56]); // n_panels

        if (multi) {
            push(rbx);
            push(rsi);
            push(rdi);
            push(r12);
            push(r13);
        }
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
        }

        test(r11, r11);
        jz("done_all", T_NEAR);
        if (multi) {
            test(rax, rax);
            jz("done_all", T_NEAR);
            mov(rbx, rdx); // x_qs base
            mov(rsi, r8);  // x_dx base
            mov(rdi, r9);  // x_sum128 base
            mov(r12, r11); // n_kb
            mov(r13, rax); // n_panels
        } else {
            vxorps(ymm15, ymm15, ymm15);
        }

        if (!use_vnni) {
            mov(eax, 0x80808080);
            vmovd(xmm13, eax);
            vpbroadcastd(ymm13, xmm13);
            mov(eax, 0x00010001);
            vmovd(xmm14, eax);
            vpbroadcastd(ymm14, xmm14);
        }

        if (multi) {
            L("panel_loop");
            mov(rdx, rbx);
            mov(r8,  rsi);
            mov(r9,  rdi);
            mov(r11, r12);
            vxorps(ymm15, ymm15, ymm15);
        }

        L("kb_loop");
        prefetcht0(ptr[rcx + 1088]);

        if (use_vnni) {
            vmovdqu(ymm8, ptr[rdx]);
            for (int lane = 0; lane < 8; ++lane) {
                vxorps(Ymm(lane), Ymm(lane), Ymm(lane));
            }
            for (int lane = 0; lane < 8; lane += 2) {
                vmovdqu(ymm9,  ptr[rcx + 16 + (lane + 0) * 32]);
                vmovdqu(ymm10, ptr[rcx + 16 + (lane + 1) * 32]);
                vpdpbusd(Ymm(lane + 0), ymm9,  ymm8);
                vpdpbusd(Ymm(lane + 1), ymm10, ymm8);
            }
        } else {
            vmovdqu(ymm12, ptr[rdx]);
            for (int lane = 0; lane < 8; ++lane) {
                vpxor(ymm9, ymm13, ptr[rcx + 16 + lane * 32]);
                vpabsb(ymm10, ymm9);
                vpsignb(ymm11, ymm12, ymm9);
                vpmaddubsw(ymm10, ymm10, ymm11);
                vpmaddwd(Ymm(lane), ymm10, ymm14);
            }
        }

        vphaddd(ymm0, ymm0, ymm1);
        vphaddd(ymm2, ymm2, ymm3);
        vphaddd(ymm4, ymm4, ymm5);
        vphaddd(ymm6, ymm6, ymm7);
        vphaddd(ymm0, ymm0, ymm2);
        vphaddd(ymm4, ymm4, ymm6);
        vperm2i128(ymm1, ymm0, ymm4, 0x20);
        vperm2i128(ymm2, ymm0, ymm4, 0x31);
        vpaddd(ymm0, ymm1, ymm2);

        if (use_vnni) {
            vpbroadcastd(ymm1, ptr[r9]);
            vpsubd(ymm0, ymm0, ymm1);
        }
        vcvtdq2ps(ymm0, ymm0);
        vcvtph2ps(ymm1, ptr[rcx]);
        vbroadcastss(ymm2, ptr[r8]);
        vmulps(ymm1, ymm1, ymm2);
        vfmadd231ps(ymm15, ymm0, ymm1);

        add(rcx, 272);
        add(rdx, 32);
        add(r8, 4);
        if (use_vnni) add(r9, 4);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        vmovups(ptr[r10], ymm15);
        if (multi) {
            add(r10, 32);
            dec(r13);
            jnz("panel_loop", T_NEAR);
        }

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        }
        add(rsp, 168);
        if (multi) {
            pop(r13);
            pop(r12);
            pop(rdi);
            pop(rsi);
            pop(rbx);
        }
        ret();
    }
};

// K2/K3: Xbyak AVX-VNNI 4 rows (half of 8-row panel) x 3 tokens micro-kernel.
// Exact same kb=0..n_kb-1 float accumulation order as K1 (bit-identical).
// Signature:
//   rcx = w_panel_base
//   rdx = const int8_t* const* x_qs3   (3 pointers)
//   r8  = const float*  const* x_dx3   (3 pointers)
//   r9  = const int32_t* const* x_sum3 (3 pointers)
//   [rsp+40] = float* const* out4_3    (3 pointers, each holds 4 floats)
//   [rsp+48] = size_t n_kb
//   [rsp+56] = size_t half_idx (0 for lanes 0..3, 1 for lanes 4..7)
struct GenGemmPanel4x3Vnni : Xbyak::CodeGenerator {
    GenGemmPanel4x3Vnni() : Xbyak::CodeGenerator(12288) {
        using namespace Xbyak;
        setDefaultEncoding(VexEncoding);

        // Read 5th..7th args before stack adjustments
        mov(r10, ptr[rsp + 40]); // out4_3
        mov(r11, ptr[rsp + 48]); // n_kb
        mov(rax, ptr[rsp + 56]); // half_idx

        push(rbx);
        push(rsi);
        push(rdi);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, 168); // 7*8 + 168 = 224 + 8 ret = 232 (8 mod 16 fine since no stack calls)
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
        }

        // Load 3 token pointers into callee-saved GPRs:
        // x_qs pointers -> rbx, rsi, rdi
        mov(rbx, ptr[rdx + 0]);
        mov(rsi, ptr[rdx + 8]);
        mov(rdi, ptr[rdx + 16]);
        // x_dx pointers -> r12, r13, r14
        mov(r12, ptr[r8 + 0]);
        mov(r13, ptr[r8 + 8]);
        mov(r14, ptr[r8 + 16]);
        // Save x_sum3 and out4_3 pointers on stack slots [rsp+160] (free 8 bytes? Wait: 10*16=160, [rsp+160..167])
        // Better: compute scale_off in rdx, data_off in r8, keep r9 = x_sum3, r10 = out4_3, r15 = kb_idx!
        xor_(r15, r15); // kb byte offset for 4-byte arrays (x_dx, x_sum128) = kb * 4
        // rdx = scale offset in w_panel (0 or 8), r8 = q offset in w_panel (16 or 144)
        test(rax, rax);
        jz("half0");
        mov(rdx, 8);
        mov(r8, 16 + 128);
        jmp("init_acc");
        L("half0");
        xor_(rdx, rdx);
        mov(r8, 16);

        L("init_acc");
        vxorps(xmm12, xmm12, xmm12); // token 0 float[4]
        vxorps(xmm13, xmm13, xmm13); // token 1 float[4]
        vxorps(xmm14, xmm14, xmm14); // token 2 float[4]

        test(r11, r11);
        jz("done", T_NEAR);

        L("kb_loop");
        prefetchnta(ptr[rcx + 544]);

        // Zero 12 int32 accumulators:
        // token 0: ymm0..3, token 1: ymm4..7, token 2: ymm8..11
        for (int i = 0; i < 12; ++i) {
            vxorps(Ymm(i), Ymm(i), Ymm(i));
        }

        // Load each of the 4 weight rows once and reuse across all 3 tokens (memory operands!)
        for (int r = 0; r < 4; ++r) {
            vmovdqu(ymm15, ptr[rcx + r8 + r * 32]);
            vpdpbusd(Ymm(0 + r), ymm15, ptr[rbx]);
            vpdpbusd(Ymm(4 + r), ymm15, ptr[rsi]);
            vpdpbusd(Ymm(8 + r), ymm15, ptr[rdi]);
        }

        // Load 4 fp16 weight scales for these 4 rows into xmm15
        vmovq(xmm15, ptr[rcx + rdx]);
        vcvtph2ps(xmm15, xmm15); // [dw0, dw1, dw2, dw3]

        // Token 0 horizontal 4x8 -> xmm0
        vphaddd(ymm0, ymm0, ymm1);
        vphaddd(ymm2, ymm2, ymm3);
        vphaddd(ymm0, ymm0, ymm2);
        vextracti128(xmm1, ymm0, 1);
        vpaddd(xmm0, xmm0, xmm1);
        mov(rax, ptr[r9 + 0]);
        vpbroadcastd(xmm1, ptr[rax + r15]);
        vpsubd(xmm0, xmm0, xmm1);
        vcvtdq2ps(xmm0, xmm0);
        vbroadcastss(xmm1, ptr[r12 + r15]);
        vmulps(xmm1, xmm1, xmm15);
        vfmadd231ps(xmm12, xmm0, xmm1);

        // Token 1 horizontal 4x8 -> xmm4
        vphaddd(ymm4, ymm4, ymm5);
        vphaddd(ymm6, ymm6, ymm7);
        vphaddd(ymm4, ymm4, ymm6);
        vextracti128(xmm5, ymm4, 1);
        vpaddd(xmm4, xmm4, xmm5);
        mov(rax, ptr[r9 + 8]);
        vpbroadcastd(xmm5, ptr[rax + r15]);
        vpsubd(xmm4, xmm4, xmm5);
        vcvtdq2ps(xmm4, xmm4);
        vbroadcastss(xmm5, ptr[r13 + r15]);
        vmulps(xmm5, xmm5, xmm15);
        vfmadd231ps(xmm13, xmm4, xmm5);

        // Token 2 horizontal 4x8 -> xmm8
        vphaddd(ymm8, ymm8, ymm9);
        vphaddd(ymm10, ymm10, ymm11);
        vphaddd(ymm8, ymm8, ymm10);
        vextracti128(xmm9, ymm8, 1);
        vpaddd(xmm8, xmm8, xmm9);
        mov(rax, ptr[r9 + 16]);
        vpbroadcastd(xmm9, ptr[rax + r15]);
        vpsubd(xmm8, xmm8, xmm9);
        vcvtdq2ps(xmm8, xmm8);
        vbroadcastss(xmm9, ptr[r14 + r15]);
        vmulps(xmm9, xmm9, xmm15);
        vfmadd231ps(xmm14, xmm8, xmm9);

        add(rcx, 272);
        add(rbx, 32);
        add(rsi, 32);
        add(rdi, 32);
        add(r15, 4);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        L("done");
        mov(rax, ptr[r10 + 0]);  vmovups(ptr[rax], xmm12);
        mov(rax, ptr[r10 + 8]);  vmovups(ptr[rax], xmm13);
        mov(rax, ptr[r10 + 16]); vmovups(ptr[rax], xmm14);
        vzeroupper();
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        }
        add(rsp, 168);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rdi);
        pop(rsi);
        pop(rbx);
        ret();
    }
};

// High-throughput L1/register-tiled 4x3xN_triplets VNNI kernel:
// 1. Loops all n_triplets inside 1 call (eliminating ~12M prologue/epilogue spills per prefill)
// 2. Loads x0,x1,x2 ONCE per kb into ymm12..14 (7 L1 loads instead of 16)
// 3. Uses 1-uop vpunpckldq/hdq+vpaddd instead of 2-cycle vphaddd
// 4. Preserves bit-exact FMA rounding via vfmadd213ps into [rsp+160..207]
struct GenGemmTile4x3Gen : Xbyak::CodeGenerator {
    explicit GenGemmTile4x3Gen(bool use_vnni) : Xbyak::CodeGenerator(16384) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx);
        push(rsi);
        push(rdi);
        push(rbp);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, 248); // 8*8 + 248 + 8 ret = 320 (16B aligned for [rsp+160..207])
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
        }

        mov(rbp, rcx); // const GemmBatchArgs* args
        mov(rax, ptr[rbp + 40]); // n_kb
        test(rax, rax);
        jz("done_all", T_NEAR);
        mov(rax, ptr[rbp + 56]); // n_triplets
        test(rax, rax);
        jz("done_all", T_NEAR);
        mov(ptr[rsp + 216], rax);

        if (!use_vnni) {
            mov(dword[rsp + 224], 0x80808080);
            mov(dword[rsp + 228], 0x00010001);
        }

        mov(rax, ptr[rbp + 32]); // out base
        mov(ptr[rsp + 208], rax);

        // half_idx -> r8 (data_off = 16 or 144), r9 (scale_off = 0 or 8)
        mov(rax, ptr[rbp + 48]);
        test(rax, rax);
        jz("tile_half0");
        mov(r9, 8);
        mov(r8, 16 + 128);
        jmp("tile_half_ready");
        L("tile_half0");
        xor_(r9, r9);
        mov(r8, 16);
        L("tile_half_ready");

        mov(rbx, ptr[rbp + 8]);  // x_qs base
        mov(r12, ptr[rbp + 16]); // x_dx base
        mov(r10, ptr[rbp + 24]); // x_sum128 base

        L("triplet_loop");
        mov(rcx, ptr[rbp + 0]);  // w_panel
        mov(rax, ptr[rbp + 64]); // qs_tok_bytes
        lea(rsi, ptr[rbx + rax]);
        lea(rdi, ptr[rsi + rax]);
        mov(rax, ptr[rbp + 72]); // dx_tok_bytes
        lea(r13, ptr[r12 + rax]);
        lea(r14, ptr[r13 + rax]);
        lea(r11, ptr[r10 + rax]);
        lea(r15, ptr[r11 + rax]);
        mov(rax, ptr[rbp + 40]); // n_kb

        vxorps(xmm0, xmm0, xmm0);
        vmovaps(ptr[rsp + 160], xmm0);
        vmovaps(ptr[rsp + 176], xmm0);
        vmovaps(ptr[rsp + 192], xmm0);

        L("kb_loop");
        prefetcht0(ptr[rcx + 544]);

        if (use_vnni) {
            for (int i = 0; i < 12; ++i) {
                vxorps(Ymm(i), Ymm(i), Ymm(i));
            }
            vmovdqu(ymm12, ptr[rbx]);
            vmovdqu(ymm13, ptr[rsi]);
            vmovdqu(ymm14, ptr[rdi]);
            for (int r = 0; r < 4; ++r) {
                vmovdqu(ymm15, ptr[rcx + r8 + r * 32]);
                vpdpbusd(Ymm(0 + r), ymm15, ymm12);
                vpdpbusd(Ymm(4 + r), ymm15, ymm13);
                vpdpbusd(Ymm(8 + r), ymm15, ymm14);
            }
        } else {
            vpbroadcastd(ymm13, ptr[rsp + 228]); // 0x00010001
            for (int r = 0; r < 4; ++r) {
                vpbroadcastd(ymm15, ptr[rsp + 224]); // 0x80808080
                vpxor(ymm14, ymm15, ptr[rcx + r8 + r * 32]); // signed w_r
                vpabsb(ymm15, ymm14);                        // |w_r|
                const Reg64 tok_regs[3]{rbx, rsi, rdi};
                for (int t = 0; t < 3; ++t) {
                    vmovdqu(ymm12, ptr[tok_regs[t]]);
                    vpsignb(ymm12, ymm12, ymm14);
                    vpmaddubsw(ymm12, ymm15, ymm12);
                    vpmaddwd(Ymm(t * 4 + r), ymm12, ymm13);
                }
            }
        }

        vmovq(xmm15, ptr[rcx + r9]);
        vcvtph2ps(xmm15, xmm15);

        auto reduce_acc = [&](int ybase, const Reg64& r_sum, const Reg64& r_dx, int stack_off) {
            vpunpckldq(ymm12, Ymm(ybase + 0), Ymm(ybase + 1));
            vpunpckhdq(ymm13, Ymm(ybase + 0), Ymm(ybase + 1));
            vpaddd(Ymm(ybase + 0), ymm12, ymm13);

            vpunpckldq(ymm12, Ymm(ybase + 2), Ymm(ybase + 3));
            vpunpckhdq(ymm13, Ymm(ybase + 2), Ymm(ybase + 3));
            vpaddd(Ymm(ybase + 2), ymm12, ymm13);

            vpunpcklqdq(ymm12, Ymm(ybase + 0), Ymm(ybase + 2));
            vpunpckhqdq(ymm13, Ymm(ybase + 0), Ymm(ybase + 2));
            vpaddd(ymm12, ymm12, ymm13);

            vextracti128(xmm13, ymm12, 1);
            vpaddd(xmm12, xmm12, xmm13);

            if (use_vnni) {
                vpbroadcastd(xmm13, ptr[r_sum]);
                vpsubd(xmm12, xmm12, xmm13);
            }
            vcvtdq2ps(xmm12, xmm12);
            vbroadcastss(xmm13, ptr[r_dx]);
            vmulps(xmm13, xmm13, xmm15);
            vfmadd213ps(xmm12, xmm13, ptr[rsp + stack_off]);
            vmovaps(ptr[rsp + stack_off], xmm12);
        };
        reduce_acc(0, r10, r12, 160);
        reduce_acc(4, r11, r13, 176);
        reduce_acc(8, r15, r14, 192);

        add(rcx, 272);
        add(rbx, 32);
        add(rsi, 32);
        add(rdi, 32);
        add(r12, 4);
        add(r13, 4);
        add(r14, 4);
        add(r10, 4);
        add(r11, 4);
        add(r15, 4);
        dec(rax);
        jnz("kb_loop", T_NEAR);

        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + 80]); // out_tok_bytes
        vmovaps(xmm0, ptr[rsp + 160]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 176]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 192]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        mov(ptr[rsp + 208], rax);

        mov(rbx, rdi);
        mov(r12, r14);
        mov(r10, r15);

        mov(rdx, ptr[rsp + 216]);
        dec(rdx);
        mov(ptr[rsp + 216], rdx);
        jnz("triplet_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        }
        add(rsp, 248);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rbp);
        pop(rdi);
        pop(rsi);
        pop(rbx);
        ret();
    }
};

void gemv_q8_0_tail_lanes(const uint8_t* kp_base, size_t lanes, size_t n_kb,
                          const int8_t* x_qs, const float* x_dx, const int32_t* x_sum128,
                          float* out) {
    const size_t kb_stride = lanes * 34;
    for (size_t lane = 0; lane < lanes; ++lane) {
        float sum = 0.0f;
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const uint8_t* kp = kp_base + kb * kb_stride;
            const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
            const float dw = fp16_to_fp32(ds[lane]);
            const uint8_t* wq = kp + lanes * 2 + lane * 32;
            int32_t idot = 0;
            for (size_t j = 0; j < 32; ++j) {
                int32_t uw = static_cast<int32_t>(wq[j]);
                idot += uw * static_cast<int32_t>(x_qs[kb * 32 + j]);
            }
            idot -= x_sum128[kb];
            sum = std::fmaf(static_cast<float>(idot), dw * x_dx[kb], sum);
        }
        out[lane] = sum;
    }
}

void gemv_q4_0_tail_lanes(const uint8_t* kp_base, size_t lanes, size_t n_kb,
                          const int8_t* x_qs, const float* x_dx, const int32_t* x_sum128,
                          float* out) {
    const size_t kb_stride = lanes * 18;
    for (size_t lane = 0; lane < lanes; ++lane) {
        float sum = 0.0f;
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const uint8_t* kp = kp_base + kb * kb_stride;
            const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
            const float dw = fp16_to_fp32(ds[lane]);
            const uint8_t* wq = kp + lanes * 2 + lane * 16;
            const int8_t* xb = x_qs + kb * 32;
            int32_t idot = 0;
            for (size_t j = 0; j < 16; ++j) {
                idot += static_cast<int32_t>(wq[j] & 0x0Fu) * static_cast<int32_t>(xb[j]);
                idot += static_cast<int32_t>(wq[j] >> 4)    * static_cast<int32_t>(xb[j + 16]);
            }
            idot -= (x_sum128[kb] >> 4);
            sum = std::fmaf(static_cast<float>(idot), dw * x_dx[kb], sum);
        }
        out[lane] = sum;
    }
}

void gemv_pq2_0_tail_lanes(const uint8_t* kp_base, size_t lanes, size_t n_kb,
                           const int8_t* x_qs, const float* x_dx, const int32_t* x_sum128,
                           float* out) {
    const size_t kb_stride = lanes * 34;
    for (size_t lane = 0; lane < lanes; ++lane) {
        float sum = 0.0f;
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const uint8_t* kp = kp_base + kb * kb_stride;
            const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
            const float dw = fp16_to_fp32(ds[lane]);
            const uint8_t* q_base = kp + lanes * 2;
            float kb_acc = 0.0f;
            for (size_t s = 0; s < 4; ++s) {
                const uint8_t* wqs = q_base + s * (lanes * 8) + lane * 8;
                const int8_t* xb = x_qs + (kb * 4 + s) * 32;
                int32_t idot = 0;
                for (size_t j = 0; j < 32; ++j) {
                    const int32_t u = static_cast<int32_t>((wqs[j >> 2] >> (2 * (j & 3))) & 0x03u);
                    idot += u * static_cast<int32_t>(xb[j]);
                }
                idot -= (x_sum128[kb * 4 + s] >> 7);
                kb_acc = std::fmaf(static_cast<float>(idot), x_dx[kb * 4 + s], kb_acc);
            }
            sum = std::fmaf(kb_acc, dw, sum);
        }
        out[lane] = sum;
    }
}

alignas(32) constexpr uint8_t kQ4Consts[64] = {
    0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F,
    0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F, 0x0F,0x0F,0x0F,0x0F,
    0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00,
    0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00,
};

alignas(32) constexpr uint8_t kPq2Consts[160] = {
    // [0..31]: in-lane 4x4 byte transpose [4*b + j] -> [j*4 + b] inside each 128b lane
    0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15,
    0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15,
    // [32..63]: vpermd dword permutation [0, 4, 1, 5, 2, 6, 3, 7] -> qwords hold j=0..3 for b=0..7
    0,0,0,0, 4,0,0,0, 1,0,0,0, 5,0,0,0, 2,0,0,0, 6,0,0,0, 3,0,0,0, 7,0,0,0,
    // [64..95]: uint64_t shifts [0, 2, 4, 6]
    0,0,0,0,0,0,0,0, 2,0,0,0,0,0,0,0, 4,0,0,0,0,0,0,0, 6,0,0,0,0,0,0,0,
    // [96..127]: mask 0x03 x 32
    0x03,0x03,0x03,0x03, 0x03,0x03,0x03,0x03, 0x03,0x03,0x03,0x03, 0x03,0x03,0x03,0x03,
    0x03,0x03,0x03,0x03, 0x03,0x03,0x03,0x03, 0x03,0x03,0x03,0x03, 0x03,0x03,0x03,0x03,
    // [128..159]: ones16 0x0001 x 16
    0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00,
    0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00, 0x01,0x00,
};

inline void emit_hreduce_8lanes_ymm(Xbyak::CodeGenerator& g) {
    using namespace Xbyak::util;
    g.vphaddd(ymm0, ymm0, ymm1);
    g.vphaddd(ymm2, ymm2, ymm3);
    g.vphaddd(ymm4, ymm4, ymm5);
    g.vphaddd(ymm6, ymm6, ymm7);
    g.vphaddd(ymm0, ymm0, ymm2);
    g.vphaddd(ymm4, ymm4, ymm6);
    g.vperm2i128(ymm1, ymm0, ymm4, 0x20);
    g.vperm2i128(ymm2, ymm0, ymm4, 0x31);
    g.vpaddd(ymm0, ymm1, ymm2);
}

enum class Reduce4x3Mode { Direct, FirstS, MidS, LastS };

inline void emit_hreduce_4_to_xmm(Xbyak::CodeGenerator& g, int ybase,
                                  const Xbyak::Ymm& t0, const Xbyak::Ymm& t1) {
    g.vpunpckldq(t0, Xbyak::Ymm(ybase + 0), Xbyak::Ymm(ybase + 1));
    g.vpunpckhdq(t1, Xbyak::Ymm(ybase + 0), Xbyak::Ymm(ybase + 1));
    g.vpaddd(Xbyak::Ymm(ybase + 0), t0, t1);

    g.vpunpckldq(t0, Xbyak::Ymm(ybase + 2), Xbyak::Ymm(ybase + 3));
    g.vpunpckhdq(t1, Xbyak::Ymm(ybase + 2), Xbyak::Ymm(ybase + 3));
    g.vpaddd(Xbyak::Ymm(ybase + 2), t0, t1);

    g.vpunpcklqdq(t0, Xbyak::Ymm(ybase + 0), Xbyak::Ymm(ybase + 2));
    g.vpunpckhqdq(t1, Xbyak::Ymm(ybase + 0), Xbyak::Ymm(ybase + 2));
    g.vpaddd(Xbyak::Ymm(ybase + 0), t0, t1);

    g.vextracti128(Xbyak::Xmm(t0.getIdx()), Xbyak::Ymm(ybase + 0), 1);
    g.vpaddd(Xbyak::Xmm(ybase + 0), Xbyak::Xmm(ybase + 0), Xbyak::Xmm(t0.getIdx()));
}

inline void emit_reduce_4x3_half(Xbyak::CodeGenerator& g, int ybase,
                                 const Xbyak::Reg64& r_sum, const Xbyak::Reg64& r_dx,
                                 int stack_off, int sum_shift, bool mul_dw_xmm15,
                                 int s_off_bytes = 0,
                                 Reduce4x3Mode mode = Reduce4x3Mode::Direct,
                                 int acc_off = 0) {
    using namespace Xbyak::util;
    emit_hreduce_4_to_xmm(g, ybase, ymm12, ymm13);

    g.vpbroadcastd(xmm13, g.ptr[r_sum + s_off_bytes]);
    g.vpsrad(xmm13, xmm13, static_cast<uint8_t>(sum_shift));
    g.vpsubd(xmm12, Xbyak::Xmm(ybase), xmm13);
    g.vcvtdq2ps(xmm12, xmm12);
    g.vbroadcastss(xmm13, g.ptr[r_dx + s_off_bytes]);
    if (mul_dw_xmm15) {
        g.vmulps(xmm13, xmm13, xmm15);
    }
    if (mode == Reduce4x3Mode::FirstS) {
        g.vmulps(xmm12, xmm12, xmm13);
        g.vmovaps(g.ptr[rsp + stack_off], xmm12);
    } else if (mode == Reduce4x3Mode::LastS) {
        g.vfmadd213ps(xmm12, xmm13, g.ptr[rsp + stack_off]);
        g.vfmadd213ps(xmm12, xmm15, g.ptr[rsp + acc_off]);
        g.vmovaps(g.ptr[rsp + acc_off], xmm12);
    } else {
        g.vfmadd213ps(xmm12, xmm13, g.ptr[rsp + stack_off]);
        g.vmovaps(g.ptr[rsp + stack_off], xmm12);
    }
}

struct GenGemvQ4Panel8Gen : Xbyak::CodeGenerator {
    GenGemvQ4Panel8Gen(bool use_vnni, bool multi) : Xbyak::CodeGenerator(12288) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        mov(r10, ptr[rsp + 40]);
        mov(r11, ptr[rsp + 48]);
        if (multi) mov(rax, ptr[rsp + 56]);

        if (multi) {
            push(rbx); push(rsi); push(rdi); push(r12); push(r13);
        }
        push(r14);
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        test(r11, r11);
        jz("done_all", T_NEAR);
        if (multi) {
            test(rax, rax);
            jz("done_all", T_NEAR);
            mov(rbx, rdx); mov(rsi, r8); mov(rdi, r9); mov(r12, r11); mov(r13, rax);
        }
        mov(r14, reinterpret_cast<uintptr_t>(kQ4Consts));
        vmovdqu(ymm13, ptr[r14 + 0]);
        if (!use_vnni) vmovdqu(ymm14, ptr[r14 + 32]);

        if (multi) {
            L("panel_loop");
            mov(rdx, rbx); mov(r8, rsi); mov(r9, rdi); mov(r11, r12);
        }
        vxorps(ymm15, ymm15, ymm15);

        L("kb_loop");
        prefetcht0(ptr[rcx + 576]);
        vmovdqu(ymm8, ptr[rdx]);
        if (use_vnni) {
            for (int lane = 0; lane < 8; ++lane) vxorps(Ymm(lane), Ymm(lane), Ymm(lane));
        }
        for (int lane = 0; lane < 8; ++lane) {
            vmovdqu(xmm9, ptr[rcx + 16 + lane * 16]);
            vpsrlw(xmm10, xmm9, 4);
            vinserti128(ymm9, ymm9, xmm10, 1);
            vpand(ymm9, ymm9, ymm13);
            if (use_vnni) {
                vpdpbusd(Ymm(lane), ymm9, ymm8);
            } else {
                vpmaddubsw(ymm9, ymm9, ymm8);
                vpmaddwd(Ymm(lane), ymm9, ymm14);
            }
        }
        emit_hreduce_8lanes_ymm(*this);
        vpbroadcastd(ymm1, ptr[r9]);
        vpsrad(ymm1, ymm1, 4);
        vpsubd(ymm0, ymm0, ymm1);
        vcvtdq2ps(ymm0, ymm0);
        vcvtph2ps(ymm1, ptr[rcx]);
        vbroadcastss(ymm2, ptr[r8]);
        vmulps(ymm1, ymm1, ymm2);
        vfmadd231ps(ymm15, ymm0, ymm1);

        add(rcx, 144);
        add(rdx, 32);
        add(r8, 4);
        add(r9, 4);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        vmovups(ptr[r10], ymm15);
        if (multi) {
            add(r10, 32);
            dec(r13);
            jnz("panel_loop", T_NEAR);
        }

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 168);
        pop(r14);
        if (multi) {
            pop(r13); pop(r12); pop(rdi); pop(rsi); pop(rbx);
        }
        ret();
    }
};

struct GenGemvPq2Panel8Gen : Xbyak::CodeGenerator {
    GenGemvPq2Panel8Gen(bool use_vnni, bool multi) : Xbyak::CodeGenerator(24576) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        mov(r10, ptr[rsp + 40]);
        mov(r11, ptr[rsp + 48]);
        if (multi) mov(rax, ptr[rsp + 56]);

        if (multi) {
            push(rbx); push(rsi); push(rdi); push(r12); push(r13);
        }
        push(r14);
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        test(r11, r11);
        jz("done_all", T_NEAR);
        if (multi) {
            test(rax, rax);
            jz("done_all", T_NEAR);
            mov(rbx, rdx); mov(rsi, r8); mov(rdi, r9); mov(r12, r11); mov(r13, rax);
        }
        mov(r14, reinterpret_cast<uintptr_t>(kPq2Consts));
        vmovdqu(ymm11, ptr[r14 + 64]); // uint64 shifts [0,2,4,6]
        vmovdqu(ymm12, ptr[r14 + 96]); // mask 0x03 x 32
        if (!use_vnni) {
            vmovdqu(ymm13, ptr[r14 + 128]); // ones16
        }

        if (multi) {
            L("panel_loop");
            mov(rdx, rbx); mov(r8, rsi); mov(r9, rdi); mov(r11, r12);
        }
        vxorps(ymm15, ymm15, ymm15);

        L("kb_loop");
        prefetcht0(ptr[rcx + 1088]);
        vxorps(ymm14, ymm14, ymm14);
        for (int s = 0; s < 4; ++s) {
            vmovdqu(ymm8, ptr[rdx + s * 32]);
            if (use_vnni) {
                for (int lane = 0; lane < 8; ++lane) vxorps(Ymm(lane), Ymm(lane), Ymm(lane));
            }
            for (int lane = 0; lane < 8; ++lane) {
                vpbroadcastq(ymm9, ptr[rcx + 16 + s * 64 + lane * 8]);
                vpsrlvq(ymm9, ymm9, ymm11);
                vpand(ymm9, ymm9, ymm12);
                if (use_vnni) {
                    vpdpbusd(Ymm(lane), ymm9, ymm8);
                } else {
                    vpmaddubsw(ymm9, ymm9, ymm8);
                    vpmaddwd(Ymm(lane), ymm9, ymm13);
                }
            }
            emit_hreduce_8lanes_ymm(*this);
            vpbroadcastd(ymm1, ptr[r9 + s * 4]);
            vpsrad(ymm1, ymm1, 7);
            vpsubd(ymm0, ymm0, ymm1);
            vcvtdq2ps(ymm0, ymm0);
            vbroadcastss(ymm1, ptr[r8 + s * 4]);
            vfmadd231ps(ymm14, ymm0, ymm1);
        }
        vcvtph2ps(ymm1, ptr[rcx]);
        vfmadd231ps(ymm15, ymm14, ymm1);

        add(rcx, 272);
        add(rdx, 128);
        add(r8, 16);
        add(r9, 16);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        vmovups(ptr[r10], ymm15);
        if (multi) {
            add(r10, 32);
            dec(r13);
            jnz("panel_loop", T_NEAR);
        }

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 168);
        pop(r14);
        if (multi) {
            pop(r13); pop(r12); pop(rdi); pop(rsi); pop(rbx);
        }
        ret();
    }
};

struct GenGemmQ4Tile4x3Gen : Xbyak::CodeGenerator {
    explicit GenGemmQ4Tile4x3Gen(bool use_vnni) : Xbyak::CodeGenerator(16384) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx); push(rsi); push(rdi); push(rbp);
        push(r12); push(r13); push(r14); push(r15);
        sub(rsp, 248);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(rbp, rcx);
        mov(rax, ptr[rbp + 40]); test(rax, rax); jz("done_all", T_NEAR);
        mov(rax, ptr[rbp + 56]); test(rax, rax); jz("done_all", T_NEAR);
        mov(ptr[rsp + 216], rax);
        mov(rax, ptr[rbp + 32]); mov(ptr[rsp + 208], rax);

        mov(rax, ptr[rbp + 48]);
        test(rax, rax);
        jz("half0");
        mov(r9, 8); mov(r8, 16 + 64); jmp("half_ready");
        L("half0");
        xor_(r9, r9); mov(r8, 16);
        L("half_ready");

        mov(rbx, ptr[rbp + 8]);
        mov(r12, ptr[rbp + 16]);
        mov(r10, ptr[rbp + 24]);

        L("triplet_loop");
        mov(rcx, ptr[rbp + 0]);
        mov(rax, ptr[rbp + 64]);
        lea(rsi, ptr[rbx + rax]);
        lea(rdi, ptr[rsi + rax]);
        mov(rax, ptr[rbp + 72]);
        lea(r13, ptr[r12 + rax]);
        lea(r14, ptr[r13 + rax]);
        lea(r11, ptr[r10 + rax]);
        lea(r15, ptr[r11 + rax]);
        mov(rax, ptr[rbp + 40]);
        mov(rdx, reinterpret_cast<uintptr_t>(kQ4Consts));

        vxorps(xmm0, xmm0, xmm0);
        vmovaps(ptr[rsp + 160], xmm0);
        vmovaps(ptr[rsp + 176], xmm0);
        vmovaps(ptr[rsp + 192], xmm0);

        L("kb_loop");
        prefetcht0(ptr[rcx + 576]);
        if (use_vnni) {
            for (int i = 0; i < 12; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
        } else {
            vmovdqu(ymm13, ptr[rdx + 32]);
        }
        for (int r = 0; r < 4; ++r) {
            vmovdqu(xmm14, ptr[rcx + r8 + r * 16]);
            vpsrlw(xmm15, xmm14, 4);
            vinserti128(ymm14, ymm14, xmm15, 1);
            vpand(ymm14, ymm14, ptr[rdx + 0]);
            if (use_vnni) {
                vmovdqu(ymm15, ptr[rbx]); vpdpbusd(Ymm(0 + r), ymm14, ymm15);
                vmovdqu(ymm15, ptr[rsi]); vpdpbusd(Ymm(4 + r), ymm14, ymm15);
                vmovdqu(ymm15, ptr[rdi]); vpdpbusd(Ymm(8 + r), ymm14, ymm15);
            } else {
                vpmaddubsw(ymm15, ymm14, ptr[rbx]); vpmaddwd(Ymm(0 + r), ymm15, ymm13);
                vpmaddubsw(ymm15, ymm14, ptr[rsi]); vpmaddwd(Ymm(4 + r), ymm15, ymm13);
                vpmaddubsw(ymm15, ymm14, ptr[rdi]); vpmaddwd(Ymm(8 + r), ymm15, ymm13);
            }
        }
        vmovq(xmm15, ptr[rcx + r9]);
        vcvtph2ps(xmm15, xmm15);
        emit_reduce_4x3_half(*this, 0, r10, r12, 160, 4, true);
        emit_reduce_4x3_half(*this, 4, r11, r13, 176, 4, true);
        emit_reduce_4x3_half(*this, 8, r15, r14, 192, 4, true);

        add(rcx, 144);
        add(rbx, 32); add(rsi, 32); add(rdi, 32);
        add(r12, 4);  add(r13, 4);  add(r14, 4);
        add(r10, 4);  add(r11, 4);  add(r15, 4);
        dec(rax);
        jnz("kb_loop", T_NEAR);

        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + 80]);
        vmovaps(xmm0, ptr[rsp + 160]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 176]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 192]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        mov(ptr[rsp + 208], rax);

        mov(rbx, rdi); mov(r12, r14); mov(r10, r15);
        mov(rdx, ptr[rsp + 216]);
        dec(rdx);
        mov(ptr[rsp + 216], rdx);
        jnz("triplet_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 248);
        pop(r15); pop(r14); pop(r13); pop(r12);
        pop(rbp); pop(rdi); pop(rsi); pop(rbx);
        ret();
    }
};

alignas(32) const int8_t kNvfp4Consts[160] = {
    // +0: kFp4Values x 2 (signed -12..+12)
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    // +32: 0x0F mask (32 bytes)
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    // +64: 16 x int16(1) for AVX2 vpmaddwd
    1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,
    1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,
    // +96: kFp4Unsigned x 2 = kFp4Values + 12 (all unsigned [0..24])
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    // +128: 32 x uint8(12) for 12 * sum(x_s)
    12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,
    12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,
};

// Emit 4-row-grouped NVFP4 M=1 half (32 cols -> two 16-col subblocks) using unsigned w+12 weights:
// Input: Ymm(8)=x_q8[32], Ymm(14)=0x0F mask, Ymm(15)=kFp4Unsigned, Ymm(13)=12*xsum, Ymm(12)=[dx*8],
// r9=ue4m3_lut, r14=kNvfp4Consts, rcx=w_blk. Accumulates rows [r_base..r_base+3] into Ymm(acc_grp).
inline void emit_nvfp4_group4_half(Xbyak::CodeGenerator& g, bool use_vnni, int acc_grp,
                                   int r_base, int d_off, int qs_off) {
    using namespace Xbyak;
    // Dot 4 rows with x_q8 using u = w + 12 (zero vpabsb/vpsignb!)
    for (int k = 0; k < 4; ++k) {
        const int row_off = (r_base + k) * 36;
        g.vmovdqu(g.xmm9, g.ptr[g.rcx + row_off + qs_off]);
        g.vpsrlw(g.xmm10, g.xmm9, 4);
        g.vpand(g.xmm9, g.xmm9, g.xmm14);
        g.vpand(g.xmm10, g.xmm10, g.xmm14);
        g.vpunpcklqdq(g.xmm11, g.xmm9, g.xmm10);
        g.vpunpckhqdq(g.xmm6,  g.xmm9, g.xmm10);
        g.vinserti128(g.ymm9, g.ymm11, g.xmm6, 1);
        g.vpshufb(g.ymm9, g.ymm15, g.ymm9); // [u_s0[16] | u_s1[16]] unsigned [0..24]
        const Ymm dst(2 + k);
        if (use_vnni) {
            g.vxorps(dst, dst, dst);
            g.vpdpbusd(dst, g.ymm9, g.ymm8);
        } else {
            g.vpmaddubsw(g.ymm10, g.ymm9, g.ymm8);
            g.vpmaddwd(dst, g.ymm10, g.ptr[g.r14 + 64]);
        }
    }
    // Reduce 4 rows x 2 subblocks using just 3 vphaddd (vs 8 vphaddd + 4 vextracti128!)
    g.vphaddd(g.ymm2, g.ymm2, g.ymm3); // [r0s0_01, r0s0_23, r1s0_01, r1s0_23 | r0s1.., r1s1..]
    g.vphaddd(g.ymm4, g.ymm4, g.ymm5); // [r2s0_01, r2s0_23, r3s0_01, r3s0_23 | r2s1.., r3s1..]
    g.vphaddd(g.ymm2, g.ymm2, g.ymm4); // [r0_s0, r1_s0, r2_s0, r3_s0 | r0_s1, r1_s1, r2_s1, r3_s1]
    g.vpsubd(g.ymm2, g.ymm2, g.ymm13); // exact int32 subtract 12 * sum(x)
    g.vcvtdq2ps(g.ymm2, g.ymm2);

    // Load 4 scales for subblock even -> xmm9, subblock odd -> xmm10, combine into ymm9
    g.movzx(g.eax,  g.byte[g.rcx + (r_base + 0) * 36 + d_off + 0]); g.vmovss(g.xmm9, g.ptr[g.r9 + g.rax * 4]);
    g.movzx(g.r15d, g.byte[g.rcx + (r_base + 1) * 36 + d_off + 0]); g.vinsertps(g.xmm9, g.xmm9, g.ptr[g.r9 + g.r15 * 4], 0x10);
    g.movzx(g.eax,  g.byte[g.rcx + (r_base + 2) * 36 + d_off + 0]); g.vinsertps(g.xmm9, g.xmm9, g.ptr[g.r9 + g.rax * 4], 0x20);
    g.movzx(g.r15d, g.byte[g.rcx + (r_base + 3) * 36 + d_off + 0]); g.vinsertps(g.xmm9, g.xmm9, g.ptr[g.r9 + g.r15 * 4], 0x30);

    g.movzx(g.eax,  g.byte[g.rcx + (r_base + 0) * 36 + d_off + 1]); g.vmovss(g.xmm10, g.ptr[g.r9 + g.rax * 4]);
    g.movzx(g.r15d, g.byte[g.rcx + (r_base + 1) * 36 + d_off + 1]); g.vinsertps(g.xmm10, g.xmm10, g.ptr[g.r9 + g.r15 * 4], 0x10);
    g.movzx(g.eax,  g.byte[g.rcx + (r_base + 2) * 36 + d_off + 1]); g.vinsertps(g.xmm10, g.xmm10, g.ptr[g.r9 + g.rax * 4], 0x20);
    g.movzx(g.r15d, g.byte[g.rcx + (r_base + 3) * 36 + d_off + 1]); g.vinsertps(g.xmm10, g.xmm10, g.ptr[g.r9 + g.r15 * 4], 0x30);

    g.vinsertf128(g.ymm9, g.ymm9, g.xmm10, 1);
    g.vmulps(g.ymm9, g.ymm9, g.ymm12);
    g.vfmadd231ps(Ymm(acc_grp), g.ymm2, g.ymm9);
}

// K1/K1_multi NVFP4: 8 rows x 1 token over P_ROWPANEL8 (288 B per 64-col K-block).
struct GenGemvNvfp4Panel8Gen : Xbyak::CodeGenerator {
    GenGemvNvfp4Panel8Gen(bool use_vnni, bool multi) : Xbyak::CodeGenerator(16384) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        mov(r10, ptr[rsp + 40]); // out
        mov(r11, ptr[rsp + 48]); // n_kb
        if (multi) mov(rax, ptr[rsp + 56]); // n_panels

        if (multi) {
            push(rbx); push(rsi); push(rdi); push(r12);
        }
        push(r14); push(r15);
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        test(r11, r11); jz("done_all", T_NEAR);
        if (multi) {
            test(rax, rax); jz("done_all", T_NEAR);
            mov(rbx, rdx); mov(rsi, r8); mov(rdi, r11); mov(r12, rax);
        }
        mov(r14, reinterpret_cast<uintptr_t>(kNvfp4Consts));
        vmovdqu(ymm14, ptr[r14 + 32]); // 0x0F mask
        vmovdqu(ymm15, ptr[r14 + 96]); // kFp4Unsigned

        if (multi) {
            L("panel_loop");
            mov(rdx, rbx); mov(r8, rsi); mov(r11, rdi);
        }
        vxorps(ymm0, ymm0, ymm0);
        vxorps(ymm1, ymm1, ymm1);

        L("kb_loop");
        prefetcht0(ptr[rcx + 576]);
        for (int half = 0; half < 2; ++half) {
            vmovdqu(ymm8, ptr[rdx + half * 32]);
            vbroadcastss(xmm12, ptr[r8 + half * 4]);
            vinsertf128(ymm12, ymm12, xmm12, 1); // [dx x 8]
            vmovdqu(ymm13, ptr[r14 + 128]);      // u12 (32 x 12)
            if (use_vnni) {
                vpxor(ymm9, ymm9, ymm9);
                vpdpbusd(ymm9, ymm13, ymm8);
            } else {
                vpmaddubsw(ymm9, ymm13, ymm8);
                vpmaddwd(ymm9, ymm9, ptr[r14 + 64]);
            }
            vphaddd(ymm9, ymm9, ymm9);
            vphaddd(ymm13, ymm9, ymm9); // [12*sum(x_s0) x 4 | 12*sum(x_s1) x 4]

            emit_nvfp4_group4_half(*this, use_vnni, 0, 0, half * 2, 4 + half * 16);
            emit_nvfp4_group4_half(*this, use_vnni, 1, 4, half * 2, 4 + half * 16);
        }

        add(rcx, 288);
        add(rdx, 64);
        add(r8, 8);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        vextractf128(xmm2, ymm0, 1);
        vaddps(xmm0, xmm0, xmm2);
        vmovups(ptr[r10 + 0], xmm0);

        vextractf128(xmm3, ymm1, 1);
        vaddps(xmm1, xmm1, xmm3);
        vmovups(ptr[r10 + 16], xmm1);

        if (multi) {
            add(r10, 32);
            dec(r12);
            jnz("panel_loop", T_NEAR);
        }

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 168);
        pop(r15); pop(r14);
        if (multi) {
            pop(r12); pop(rdi); pop(rsi); pop(rbx);
        }
        ret();
    }
};

// K2 NVFP4: 4 rows (half-panel) x 3 tokens reusing unpacked NVFP4 weights across tokens.
struct GenGemmNvfp4Tile4x3Gen : Xbyak::CodeGenerator {
    explicit GenGemmNvfp4Tile4x3Gen(bool use_vnni) : Xbyak::CodeGenerator(16384) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx); push(rsi); push(rdi); push(rbp);
        push(r12); push(r13); push(r14); push(r15);
        sub(rsp, 248);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(rbp, rcx);
        mov(rax, ptr[rbp + 40]); test(rax, rax); jz("done_all", T_NEAR);
        mov(rax, ptr[rbp + 56]); test(rax, rax); jz("done_all", T_NEAR);
        mov(ptr[rsp + 216], rax); // n_triplets

        mov(rax, ptr[rbp + 32]); // out
        mov(rdx, ptr[rbp + 48]); // half_idx
        test(rdx, rdx);
        jz("half0");
        add(rax, 16);
        mov(qword[rsp + 224], 4 * 36);
        jmp("half_ready");
        L("half0");
        mov(qword[rsp + 224], 0);
        L("half_ready");
        mov(ptr[rsp + 208], rax); // out cursor

        mov(r9,  ptr[rbp + 24]); // ue4m3_lut
        mov(r14, reinterpret_cast<uintptr_t>(kNvfp4Consts));
        mov(rbx, ptr[rbp + 8]);  // x_qs_t0
        mov(r12, ptr[rbp + 16]); // x_dx_t0

        L("triplet_loop");
        mov(rcx, ptr[rbp + 0]);
        add(rcx, ptr[rsp + 224]);
        mov(rax, ptr[rbp + 64]); // qs_tok_stride
        lea(rsi, ptr[rbx + rax]);
        lea(rdi, ptr[rsi + rax]);
        mov(rax, ptr[rbp + 72]); // dx_tok_stride
        lea(r13, ptr[r12 + rax]);
        lea(r15, ptr[r13 + rax]);
        mov(r10, ptr[rbp + 40]); // n_kb

        for (int r = 0; r < 4; ++r) vxorps(Xmm(4 + r), Xmm(4 + r), Xmm(4 + r));

        L("kb_loop");
        prefetcht0(ptr[rcx + 576]);
        for (int half = 0; half < 2; ++half) {
            const int x_off = half * 32;
            const int dx_off = half * 4;
            const int d_off = half * 2;
            const int qs_off = 4 + half * 16;

            vmovdqu(ymm0, ptr[rbx + x_off]);
            vmovdqu(ymm1, ptr[rsi + x_off]);
            vmovdqu(ymm2, ptr[rdi + x_off]);
            vmovss(xmm3, ptr[r12 + dx_off]);
            vinsertps(xmm3, xmm3, ptr[r13 + dx_off], 0x10);
            vinsertps(xmm3, xmm3, ptr[r15 + dx_off], 0x28); // [dy_t0, dy_t1, dy_t2, 0]

            for (int r = 0; r < 4; ++r) {
                vmovdqu(xmm8, ptr[rcx + r * 36 + qs_off]);
                vmovdqu(xmm14, ptr[r14 + 32]);
                vpsrlw(xmm9, xmm8, 4);
                vpand(xmm8, xmm8, xmm14);
                vpand(xmm9, xmm9, xmm14);
                vpunpcklqdq(xmm10, xmm8, xmm9);
                vpunpckhqdq(xmm11, xmm8, xmm9);
                vinserti128(ymm8, ymm10, xmm11, 1);
                vmovdqu(ymm14, ptr[r14 + 0]);
                vpshufb(ymm8, ymm14, ymm8); // signed fp4 weights
                vpabsb(ymm9, ymm8);         // |w| reused 3x

                auto dot_tok = [&](int y_x, int y_dst) {
                    vpsignb(ymm10, Ymm(y_x), ymm8);
                    if (use_vnni) {
                        vxorps(Ymm(y_dst), Ymm(y_dst), Ymm(y_dst));
                        vpdpbusd(Ymm(y_dst), ymm9, ymm10);
                    } else {
                        vpmaddubsw(ymm10, ymm9, ymm10);
                        vmovdqu(ymm14, ptr[r14 + 64]);
                        vpmaddwd(Ymm(y_dst), ymm10, ymm14);
                    }
                    vextracti128(xmm14, Ymm(y_dst), 1);
                    vphaddd(Xmm(y_dst), Xmm(y_dst), xmm14);
                    vphaddd(Xmm(y_dst), Xmm(y_dst), Xmm(y_dst)); // [sub_even, sub_odd, ...]
                };
                dot_tok(0, 11);
                dot_tok(1, 12);
                dot_tok(2, 13);

                vpunpckldq(xmm14, xmm11, xmm12);     // [s0_t0, s0_t1, s1_t0, s1_t1]
                vshufps(xmm11, xmm14, xmm13, 0x44); // [s0_t0, s0_t1, s0_t2, *]
                vshufps(xmm12, xmm14, xmm13, 0xDE); // [s1_t0, s1_t1, s1_t2, *]
                vcvtdq2ps(xmm11, xmm11);
                vcvtdq2ps(xmm12, xmm12);

                movzx(eax, byte[rcx + r * 36 + d_off + 0]);
                movzx(edx, byte[rcx + r * 36 + d_off + 1]);
                vmovss(xmm15, ptr[r9 + rax * 4]);
                vpshufd(xmm15, xmm15, 0xC0); // [u0, u0, u0, 0]
                vmulps(xmm14, xmm3, xmm15);
                vfmadd231ps(Xmm(4 + r), xmm11, xmm14);

                vmovss(xmm15, ptr[r9 + rdx * 4]);
                vpshufd(xmm15, xmm15, 0xC0); // [u1, u1, u1, 0]
                vmulps(xmm14, xmm3, xmm15);
                vfmadd231ps(Xmm(4 + r), xmm12, xmm14);
            }
        }

        add(rcx, 288);
        add(rbx, 64); add(rsi, 64); add(rdi, 64);
        add(r12, 8);  add(r13, 8);  add(r15, 8);
        dec(r10);
        jnz("kb_loop", T_NEAR);

        // Transpose 4 rows (xmm4..7) x 3 tokens -> 3 4-float stores
        vunpcklps(xmm8, xmm4, xmm5);
        vunpcklps(xmm9, xmm6, xmm7);
        vunpckhps(xmm10, xmm4, xmm5);
        vunpckhps(xmm11, xmm6, xmm7);
        vmovlhps(xmm0, xmm8, xmm9);  // tok0 [r0..r3]
        vmovhlps(xmm1, xmm9, xmm8);  // tok1 [r0..r3]
        vmovlhps(xmm2, xmm10, xmm11);// tok2 [r0..r3]

        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + 80]); // out_tok_stride
        vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovups(ptr[rax], xmm1); add(rax, rdx);
        vmovups(ptr[rax], xmm2); add(rax, rdx);
        mov(ptr[rsp + 208], rax);

        mov(rbx, rdi); mov(r12, r15);
        mov(rax, ptr[rsp + 216]);
        dec(rax);
        mov(ptr[rsp + 216], rax);
        jnz("triplet_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 248);
        pop(r15); pop(r14); pop(r13); pop(r12);
        pop(rbp); pop(rdi); pop(rsi); pop(rbx);
        ret();
    }
};

struct GenGemmPq2Tile4x3Gen : Xbyak::CodeGenerator {
    explicit GenGemmPq2Tile4x3Gen(bool use_vnni) : Xbyak::CodeGenerator(32768) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx); push(rsi); push(rdi); push(rbp);
        push(r12); push(r13); push(r14); push(r15);
        sub(rsp, 296); // 8*8 + 296 + 8 ret = 368 (16B aligned)
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(rbp, rcx);
        mov(rax, ptr[rbp + 40]); test(rax, rax); jz("done_all", T_NEAR);
        mov(rax, ptr[rbp + 56]); test(rax, rax); jz("done_all", T_NEAR);
        mov(ptr[rsp + 216], rax);
        mov(rax, ptr[rbp + 32]); mov(ptr[rsp + 208], rax);

        mov(rax, ptr[rbp + 48]);
        test(rax, rax);
        jz("half0");
        mov(r9, 8); mov(r8, 16 + 32); jmp("half_ready");
        L("half0");
        xor_(r9, r9); mov(r8, 16);
        L("half_ready");

        mov(rbx, ptr[rbp + 8]);
        mov(r12, ptr[rbp + 16]);
        mov(r10, ptr[rbp + 24]);

        L("triplet_loop");
        mov(rcx, ptr[rbp + 0]);
        mov(rax, ptr[rbp + 64]);
        lea(rsi, ptr[rbx + rax]);
        lea(rdi, ptr[rsi + rax]);
        mov(rax, ptr[rbp + 72]);
        lea(r13, ptr[r12 + rax]);
        lea(r14, ptr[r13 + rax]);
        lea(r11, ptr[r10 + rax]);
        lea(r15, ptr[r11 + rax]);
        mov(rax, ptr[rbp + 40]);
        mov(rdx, reinterpret_cast<uintptr_t>(kPq2Consts));

        vxorps(xmm0, xmm0, xmm0);
        vmovaps(ptr[rsp + 160], xmm0);
        vmovaps(ptr[rsp + 176], xmm0);
        vmovaps(ptr[rsp + 192], xmm0);

        L("kb_loop");
        prefetcht0(ptr[rcx + 1088]);
        vxorps(xmm0, xmm0, xmm0);
        vmovaps(ptr[rsp + 240], xmm0);
        vmovaps(ptr[rsp + 256], xmm0);
        vmovaps(ptr[rsp + 272], xmm0);

        for (int s = 0; s < 4; ++s) {
            if (use_vnni) {
                vmovdqu(ymm12, ptr[rbx + s * 32]);
                vmovdqu(ymm13, ptr[rsi + s * 32]);
                vmovdqu(ymm14, ptr[rdi + s * 32]);
                for (int i = 0; i < 12; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
            } else {
                vmovdqu(ymm12, ptr[rdx + 96]);  // mask 0x03
                vmovdqu(ymm13, ptr[rdx + 128]); // ones16
            }
            for (int r = 0; r < 4; ++r) {
                vpbroadcastq(ymm15, ptr[rcx + r8 + s * 64 + r * 8]);
                vpsrlvq(ymm15, ymm15, ptr[rdx + 64]);
                if (use_vnni) {
                    vpand(ymm15, ymm15, ptr[rdx + 96]);
                    vpdpbusd(Ymm(0 + r), ymm15, ymm12);
                    vpdpbusd(Ymm(4 + r), ymm15, ymm13);
                    vpdpbusd(Ymm(8 + r), ymm15, ymm14);
                } else {
                    vpand(ymm15, ymm15, ymm12);
                    vpmaddubsw(ymm14, ymm15, ptr[rbx + s * 32]); vpmaddwd(Ymm(0 + r), ymm14, ymm13);
                    vpmaddubsw(ymm14, ymm15, ptr[rsi + s * 32]); vpmaddwd(Ymm(4 + r), ymm14, ymm13);
                    vpmaddubsw(ymm14, ymm15, ptr[rdi + s * 32]); vpmaddwd(Ymm(8 + r), ymm14, ymm13);
                }
            }
            emit_reduce_4x3_half(*this, 0, r10, r12, 240, 7, false, s * 4);
            emit_reduce_4x3_half(*this, 4, r11, r13, 256, 7, false, s * 4);
            emit_reduce_4x3_half(*this, 8, r15, r14, 272, 7, false, s * 4);
        }

        vmovq(xmm15, ptr[rcx + r9]);
        vcvtph2ps(xmm15, xmm15);
        for (int t = 0; t < 3; ++t) {
            vmovaps(xmm12, ptr[rsp + 240 + t * 16]);
            vfmadd213ps(xmm12, xmm15, ptr[rsp + 160 + t * 16]);
            vmovaps(ptr[rsp + 160 + t * 16], xmm12);
        }

        add(rcx, 272);
        add(rbx, 128); add(rsi, 128); add(rdi, 128);
        add(r12, 16);  add(r13, 16);  add(r14, 16);
        add(r10, 16);  add(r11, 16);  add(r15, 16);
        dec(rax);
        jnz("kb_loop", T_NEAR);

        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + 80]);
        vmovaps(xmm0, ptr[rsp + 160]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 176]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 192]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        mov(ptr[rsp + 208], rax);

        mov(rbx, rdi); mov(r12, r14); mov(r10, r15);
        mov(rdx, ptr[rsp + 216]);
        dec(rdx);
        mov(ptr[rsp + 216], rdx);
        jnz("triplet_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 296);
        pop(r15); pop(r14); pop(r13); pop(r12);
        pop(rbp); pop(rdi); pop(rsi); pop(rbx);
        ret();
    }
};

struct GenUnpackPq2KBlk : Xbyak::CodeGenerator {
    explicit GenUnpackPq2KBlk() : Xbyak::CodeGenerator(8192) {
        using namespace Xbyak;
        setDefaultEncoding(VexEncoding);

        // rcx = w_panel, rdx = out_u8_h0, r8 = out_u8_h1, r9 = cnt_kb
        test(r9, r9);
        jz("done_all", T_NEAR);
        mov(rax, reinterpret_cast<uintptr_t>(kPq2Consts));
        vmovdqu(ymm4, ptr[rax + 64]); // uint64 shifts [0, 2, 4, 6]
        vmovdqu(ymm5, ptr[rax + 96]); // mask 0x03 x 32

        L("kb_loop");
        prefetcht0(ptr[rcx + 544]);
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < 4; ++l) vpbroadcastq(Ymm(l), ptr[rcx + 16 + s * 64 + l * 8]);
            for (int l = 0; l < 4; ++l) vpsrlvq(Ymm(l), Ymm(l), ymm4);
            for (int l = 0; l < 4; ++l) vpand(Ymm(l), Ymm(l), ymm5);
            for (int l = 0; l < 4; ++l) vmovdqu(ptr[rdx + s * 128 + l * 32], Ymm(l));

            for (int l = 0; l < 4; ++l) vpbroadcastq(Ymm(l), ptr[rcx + 48 + s * 64 + l * 8]);
            for (int l = 0; l < 4; ++l) vpsrlvq(Ymm(l), Ymm(l), ymm4);
            for (int l = 0; l < 4; ++l) vpand(Ymm(l), Ymm(l), ymm5);
            for (int l = 0; l < 4; ++l) vmovdqu(ptr[r8 + s * 128 + l * 32], Ymm(l));
        }
        add(rcx, 272);
        add(rdx, 512);
        add(r8,  512);
        dec(r9);
        jnz("kb_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        ret();
    }
};

struct GenGemmU8Tile4x3Gen : Xbyak::CodeGenerator {
    explicit GenGemmU8Tile4x3Gen(bool use_vnni) : Xbyak::CodeGenerator(32768) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx); push(rsi); push(rdi); push(rbp);
        push(r12); push(r13); push(r14); push(r15);
        sub(rsp, 328);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(rbp, rcx);
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, cnt_kb)]);
        test(rax, rax); jz("done_all", T_NEAR);
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, n_triplets)]);
        test(rax, rax); jz("done_all", T_NEAR);
        mov(ptr[rsp + 216], rax);

        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, out)]);
        mov(ptr[rsp + 208], rax);
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, load_acc)]);
        mov(ptr[rsp + 224], rax);
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, x_qs)]);
        mov(ptr[rsp + 288], rax);
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, x_dx)]);
        mov(ptr[rsp + 296], rax);
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, x_sum128)]);
        mov(ptr[rsp + 304], rax);

        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, half_idx)]);
        test(rax, rax);
        jz("half0");
        mov(r9, 8); jmp("half_ready");
        L("half0");
        xor_(r9, r9);
        L("half_ready");

        L("triplet_loop");
        mov(rcx, ptr[rbp + offsetof(GemmU8BatchArgs, w_panel)]);
        mov(r8,  ptr[rbp + offsetof(GemmU8BatchArgs, w_u8)]);

        mov(rax, ptr[rsp + 288]);
        mov(rdx, ptr[rbp + offsetof(GemmU8BatchArgs, qs_tok_bytes)]);
        mov(rbx, rax);
        lea(rsi, ptr[rbx + rdx]);
        lea(rdi, ptr[rsi + rdx]);
        lea(rax, ptr[rdi + rdx]);
        mov(ptr[rsp + 288], rax);

        mov(rdx, ptr[rbp + offsetof(GemmU8BatchArgs, dx_tok_bytes)]);
        mov(rax, ptr[rsp + 296]);
        mov(r12, rax);
        lea(r13, ptr[r12 + rdx]);
        lea(r14, ptr[r13 + rdx]);
        lea(rax, ptr[r14 + rdx]);
        mov(ptr[rsp + 296], rax);

        mov(rax, ptr[rsp + 304]);
        mov(r10, rax);
        lea(r11, ptr[r10 + rdx]);
        lea(r15, ptr[r11 + rdx]);
        lea(rax, ptr[r15 + rdx]);
        mov(ptr[rsp + 304], rax);

        mov(rax, ptr[rsp + 224]);
        test(rax, rax);
        jz("zero_acc");
        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + offsetof(GemmU8BatchArgs, out_tok_bytes)]);
        vmovups(xmm0, ptr[rax]);            vmovaps(ptr[rsp + 160], xmm0);
        vmovups(xmm0, ptr[rax + rdx]);      vmovaps(ptr[rsp + 176], xmm0);
        vmovups(xmm0, ptr[rax + rdx * 2]);  vmovaps(ptr[rsp + 192], xmm0);
        jmp("acc_ready");
        L("zero_acc");
        vxorps(xmm0, xmm0, xmm0);
        vmovaps(ptr[rsp + 160], xmm0);
        vmovaps(ptr[rsp + 176], xmm0);
        vmovaps(ptr[rsp + 192], xmm0);
        L("acc_ready");
        if (!use_vnni) {
            mov(rdx, reinterpret_cast<uintptr_t>(kPq2Consts));
        }
        mov(rax, ptr[rbp + offsetof(GemmU8BatchArgs, cnt_kb)]);

        L("kb_loop");
        prefetcht0(ptr[r8 + 1024]);
        for (int s = 0; s < 4; ++s) {
            if (use_vnni) {
                vmovdqu(ymm12, ptr[rbx + s * 32]);
                vmovdqu(ymm13, ptr[rsi + s * 32]);
                vmovdqu(ymm14, ptr[rdi + s * 32]);
                for (int i = 0; i < 12; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
                for (int r = 0; r < 4; ++r) {
                    vmovdqu(ymm15, ptr[r8 + s * 128 + r * 32]);
                    vpdpbusd(Ymm(0 + r), ymm15, ymm12);
                    vpdpbusd(Ymm(4 + r), ymm15, ymm13);
                    vpdpbusd(Ymm(8 + r), ymm15, ymm14);
                }
            } else {
                vmovdqu(ymm13, ptr[rdx + 128]);
                for (int r = 0; r < 4; ++r) {
                    vmovdqu(ymm15, ptr[r8 + s * 128 + r * 32]);
                    vpmaddubsw(ymm14, ymm15, ptr[rbx + s * 32]); vpmaddwd(Ymm(0 + r), ymm14, ymm13);
                    vpmaddubsw(ymm14, ymm15, ptr[rsi + s * 32]); vpmaddwd(Ymm(4 + r), ymm14, ymm13);
                    vpmaddubsw(ymm14, ymm15, ptr[rdi + s * 32]); vpmaddwd(Ymm(8 + r), ymm14, ymm13);
                }
            }
            if (s == 3) {
                vmovq(xmm15, ptr[rcx + r9]);
                vcvtph2ps(xmm15, xmm15);
            }
            const Reduce4x3Mode rmode = (s == 0) ? Reduce4x3Mode::FirstS
                                      : (s == 3 ? Reduce4x3Mode::LastS : Reduce4x3Mode::MidS);
            emit_reduce_4x3_half(*this, 0, r10, r12, 240, 7, false, s * 4, rmode, 160);
            emit_reduce_4x3_half(*this, 4, r11, r13, 256, 7, false, s * 4, rmode, 176);
            emit_reduce_4x3_half(*this, 8, r15, r14, 272, 7, false, s * 4, rmode, 192);
        }

        add(rcx, 272);
        add(r8,  512);
        add(rbx, 128); add(rsi, 128); add(rdi, 128);
        add(r12, 16);  add(r13, 16);  add(r14, 16);
        add(r10, 16);  add(r11, 16);  add(r15, 16);
        dec(rax);
        jnz("kb_loop", T_NEAR);

        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + offsetof(GemmU8BatchArgs, out_tok_bytes)]);
        vmovaps(xmm0, ptr[rsp + 160]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 176]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 192]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        mov(ptr[rsp + 208], rax);

        mov(rdx, ptr[rsp + 216]);
        dec(rdx);
        mov(ptr[rsp + 216], rdx);
        jnz("triplet_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 328);
        pop(r15); pop(r14); pop(r13); pop(r12);
        pop(rbp); pop(rdi); pop(rsi); pop(rbx);
        ret();
    }
};

struct GenGemvPq2Panel8PairGen : Xbyak::CodeGenerator {
    explicit GenGemvPq2Panel8PairGen(bool use_vnni) : Xbyak::CodeGenerator(24576) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx); push(rsi); push(rdi); push(rbp);
        push(r12); push(r13); push(r14); push(r15);
        sub(rsp, 216);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(rbp, rcx);
        mov(rax, ptr[rbp + offsetof(GemvPairArgs, n_kb)]);
        test(rax, rax);
        jz("done_all", T_NEAR);

        mov(rcx, ptr[rbp + offsetof(GemvPairArgs, w_panel)]);
        mov(r8,  ptr[rbp + offsetof(GemvPairArgs, x0_qs)]);
        mov(r9,  ptr[rbp + offsetof(GemvPairArgs, x1_qs)]);
        mov(r10, ptr[rbp + offsetof(GemvPairArgs, x0_dx)]);
        mov(r11, ptr[rbp + offsetof(GemvPairArgs, x1_dx)]);
        mov(r12, ptr[rbp + offsetof(GemvPairArgs, x0_sum128)]);
        mov(r13, ptr[rbp + offsetof(GemvPairArgs, x1_sum128)]);
        mov(rdx, reinterpret_cast<uintptr_t>(kPq2Consts));

        vxorps(ymm14, ymm14, ymm14);
        vxorps(ymm15, ymm15, ymm15);

        L("kb_loop");
        prefetcht0(ptr[rcx + 1088]);
        for (int s = 0; s < 4; ++s) {
            vmovdqu(ymm10, ptr[r8 + s * 32]);
            vmovdqu(ymm11, ptr[r9 + s * 32]);
            for (int half = 0; half < 2; ++half) {
                const int h_off = 16 + half * 32 + s * 64;
                if (use_vnni) {
                    vmovdqu(ymm9, ptr[rdx + 64]);
                    for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
                    for (int l = 0; l < 4; ++l) {
                        vpbroadcastq(ymm8, ptr[rcx + h_off + l * 8]);
                        vpsrlvq(ymm8, ymm8, ymm9);
                        vpand(ymm8, ymm8, ptr[rdx + 96]);
                        vpdpbusd(Ymm(0 + l), ymm8, ymm10);
                        vpdpbusd(Ymm(4 + l), ymm8, ymm11);
                    }
                } else {
                    for (int l = 0; l < 4; ++l) {
                        vpbroadcastq(ymm8, ptr[rcx + h_off + l * 8]);
                        vpsrlvq(ymm8, ymm8, ptr[rdx + 64]);
                        vpand(ymm8, ymm8, ptr[rdx + 96]);
                        vpmaddubsw(ymm9, ymm8, ymm10); vpmaddwd(Ymm(0 + l), ymm9, ptr[rdx + 128]);
                        vpmaddubsw(ymm9, ymm8, ymm11); vpmaddwd(Ymm(4 + l), ymm9, ptr[rdx + 128]);
                    }
                }
                emit_hreduce_4_to_xmm(*this, 0, ymm8, ymm9);
                emit_hreduce_4_to_xmm(*this, 4, ymm8, ymm9);
                if (half == 0) {
                    vmovaps(ptr[rsp + 160], xmm0);
                    vmovaps(ptr[rsp + 176], xmm4);
                } else {
                    vmovaps(xmm8, ptr[rsp + 160]);
                    vinserti128(ymm0, ymm8, xmm0, 1);
                    vmovaps(xmm9, ptr[rsp + 176]);
                    vinserti128(ymm4, ymm9, xmm4, 1);

                    vpbroadcastd(ymm8, ptr[r12 + s * 4]);
                    vpsrad(ymm8, ymm8, 7);
                    vpsubd(ymm0, ymm0, ymm8);
                    vcvtdq2ps(ymm0, ymm0);
                    vbroadcastss(ymm8, ptr[r10 + s * 4]);

                    vpbroadcastd(ymm9, ptr[r13 + s * 4]);
                    vpsrad(ymm9, ymm9, 7);
                    vpsubd(ymm4, ymm4, ymm9);
                    vcvtdq2ps(ymm4, ymm4);
                    vbroadcastss(ymm9, ptr[r11 + s * 4]);

                    if (s == 0) {
                        vmulps(ymm12, ymm0, ymm8);
                        vmulps(ymm13, ymm4, ymm9);
                    } else {
                        vfmadd231ps(ymm12, ymm0, ymm8);
                        vfmadd231ps(ymm13, ymm4, ymm9);
                    }
                }
            }
        }
        vcvtph2ps(ymm0, ptr[rcx]);
        vfmadd231ps(ymm14, ymm12, ymm0);
        vfmadd231ps(ymm15, ymm13, ymm0);

        add(rcx, 272);
        add(r8,  128); add(r9,  128);
        add(r10, 16);  add(r11, 16);
        add(r12, 16);  add(r13, 16);
        dec(rax);
        jnz("kb_loop", T_NEAR);

        mov(r8, ptr[rbp + offsetof(GemvPairArgs, out0)]);
        mov(r9, ptr[rbp + offsetof(GemvPairArgs, out1)]);
        vmovups(ptr[r8], ymm14);
        vmovups(ptr[r9], ymm15);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 216);
        pop(r15); pop(r14); pop(r13); pop(r12);
        pop(rbp); pop(rdi); pop(rsi); pop(rbx);
        ret();
    }
};

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehdup_ps(m));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(m);
}

inline __m256 load_bf16_to_f32(const uint16_t* p) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i i = _mm256_cvtepu16_epi32(b);
    return _mm256_castsi256_ps(_mm256_slli_epi32(i, 16));
}

// Fast Cephes/Cody-Waite AVX2+FMA exp(x), ~1 ULP accuracy, flushes x < -88 (-inf) cleanly to 0.
inline __m256 vexp8_ps(__m256 x) {
    const __m256 exp_hi    = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo    = _mm256_set1_ps(-87.3365447504044f);
    const __m256 log2ef    = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1        = _mm256_set1_ps(0.693359375f);
    const __m256 c2        = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0        = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p1        = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p2        = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p3        = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p4        = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p5        = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_half    = _mm256_set1_ps(0.5f);
    const __m256 v_under   = _mm256_set1_ps(-88.0f);

    __m256 zero_mask = _mm256_cmp_ps(x, v_under, _CMP_LT_OQ);
    __m256 clamped = _mm256_min_ps(_mm256_max_ps(x, exp_lo), exp_hi);
    __m256 fx = _mm256_round_ps(_mm256_fmadd_ps(clamped, log2ef, v_half), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m256 z  = _mm256_fnmadd_ps(fx, c1, clamped);
    z         = _mm256_fnmadd_ps(fx, c2, z);
    __m256 z2 = _mm256_mul_ps(z, z);

    __m256 y = _mm256_fmadd_ps(p0, z, p1);
    y = _mm256_fmadd_ps(y, z, p2);
    y = _mm256_fmadd_ps(y, z, p3);
    y = _mm256_fmadd_ps(y, z, p4);
    y = _mm256_fmadd_ps(y, z, p5);
    y = _mm256_fmadd_ps(y, z2, z);
    y = _mm256_add_ps(y, v_one);

    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);
    return _mm256_andnot_ps(zero_mask, _mm256_mul_ps(y, pow2n));
}

inline void quantize_block32_regs(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                    int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    const __m256 abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 v_half    = _mm256_set1_ps(0.5f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_maxq    = _mm256_set1_ps(127.0f);
    const __m256 v_minq    = _mm256_set1_ps(-127.0f);
    const __m256i v_ones16 = _mm256_set1_epi16(1);

    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
    const float amax = hmax256_ps(_mm256_max_ps(m01, m23));

    const uint16_t d_fp16 = fp32_to_fp16(amax / 127.0f);
    const float d = fp16_to_fp32(d_fp16);
    const float raw_d = amax / 127.0f;
    const float id = (raw_d != 0.0f) ? (1.0f / raw_d) : 0.0f;
    *out_dx = d;

    const __m256 vid = _mm256_set1_ps(id);
    auto q8_vec = [&](__m256 v) {
        __m256 s = _mm256_mul_ps(v, vid);
        __m256 trunc_s = _mm256_round_ps(s, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        __m256 frac = _mm256_and_ps(_mm256_sub_ps(s, trunc_s), abs_mask);
        __m256 cmp = _mm256_cmp_ps(frac, v_half, _CMP_GE_OQ);
        __m256 sgn_one = _mm256_or_ps(_mm256_and_ps(s, sign_mask), v_one);
        __m256 r = _mm256_add_ps(trunc_s, _mm256_and_ps(cmp, sgn_one));
        r = _mm256_min_ps(_mm256_max_ps(r, v_minq), v_maxq);
        return _mm256_cvttps_epi32(r);
    };
    __m256i q0 = q8_vec(v0), q1 = q8_vec(v1), q2 = q8_vec(v2), q3 = q8_vec(v3);

    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    __m256i p   = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_qs), p);

    __m256i s32 = _mm256_madd_epi16(_mm256_add_epi16(p01, p23), v_ones16);
    __m128i tot = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
    tot = _mm_hadd_epi32(tot, tot);
    tot = _mm_hadd_epi32(tot, tot);
    *out_sum128 = _mm_cvtsi128_si32(tot) * 128;
}

void quantize_token_q8(const float* x, size_t k, int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = x + kb * 32;
        quantize_block32_regs(_mm256_loadu_ps(xb + 0), _mm256_loadu_ps(xb + 8),
                              _mm256_loadu_ps(xb + 16), _mm256_loadu_ps(xb + 24),
                              out_qs + kb * 32, out_dx + kb, out_sum128 + kb);
    }
}

void rmsnorm_quantize_token_q8(const float* x, const float* w, size_t k, float eps,
                               int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    double ss = static_cast<double>(hsum256_ps(vss));
    for (; i < k; ++i) {
        double v = x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(k)) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = x + kb * 32;
        const float* wb = w + kb * 32;
        __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vinv), _mm256_loadu_ps(wb + 0));
        __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vinv), _mm256_loadu_ps(wb + 8));
        __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), vinv), _mm256_loadu_ps(wb + 16));
        __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), vinv), _mm256_loadu_ps(wb + 24));
        quantize_block32_regs(v0, v1, v2, v3, out_qs + kb * 32, out_dx + kb, out_sum128 + kb);
    }
}

void add_rmsnorm_quantize_token_q8(float* dst, const float* add_src, const float* w, size_t k, float eps,
                                   int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(add_src + i);
        __m256 nh = _mm256_add_ps(vd, vs);
        _mm256_storeu_ps(dst + i, nh);
        vss = _mm256_fmadd_ps(nh, nh, vss);
    }
    double ss = static_cast<double>(hsum256_ps(vss));
    for (; i < k; ++i) {
        const float nv = dst[i] + add_src[i];
        dst[i] = nv;
        double v = nv;
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(k)) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = dst + kb * 32;
        const float* wb = w + kb * 32;
        __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vinv), _mm256_loadu_ps(wb + 0));
        __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vinv), _mm256_loadu_ps(wb + 8));
        __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), vinv), _mm256_loadu_ps(wb + 16));
        __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), vinv), _mm256_loadu_ps(wb + 24));
        quantize_block32_regs(v0, v1, v2, v3, out_qs + kb * 32, out_dx + kb, out_sum128 + kb);
    }
}

} // namespace

namespace {

template <typename GenFn, typename FnPtr>
Result<void> emit_jit_fn(JitCodeArena& arena, GenFn&& gen, FnPtr& out_ptr) {
    auto r = arena.finalize_code(gen.getCode(), gen.getSize());
    if (!r) return r.error();
    out_ptr = reinterpret_cast<FnPtr>(*r);
    return {};
}

alignas(32) const uint8_t kRlConst[64] = {
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};

// Row-lane PQ2_0 tile: one bit-plane panel x NT interleaved tokens, all K-blocks (see pq2_rowlane_panel).
// Register file: acc[NT][NA] | kacc[NT] | src | w | x | m3 (| ones16 | tmp on AVX2).
struct GenPq2RlTile : Xbyak::CodeGenerator {
    GenPq2RlTile(bool use_vnni, int NT) : Xbyak::CodeGenerator(65536) {
        using namespace Xbyak;
        setDefaultEncoding(VexEncoding);
        const int extra = use_vnni ? 4 : 6;
        int NA = (16 - extra - NT) / NT;
        NA = (std::max)(1, (std::min)(4, NA));
        auto acc  = [&](int t, int a) { return Ymm(t * NA + a); };
        auto kacc = [&](int t) { return Ymm(NT * NA + t); };
        const int base = NT * NA + NT;
        const Ymm r_src(base), r_w(base + 1), r_x(base + 2), r_m3(base + 3);
        const Ymm r_ones(use_vnni ? 0 : base + 4), r_tmp(use_vnni ? 0 : base + 5);

        push(rbx); push(r12);
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(r8,  ptr[rcx + 0]);   // w
        mov(r9,  ptr[rcx + 8]);   // n_kb
        mov(r10, ptr[rcx + 16]);  // xq
        mov(r11, ptr[rcx + 24]);  // xd
        mov(rdx, ptr[rcx + 32]);  // xs
        mov(rax, ptr[rcx + 40]);  // out
        mov(rbx, ptr[rcx + 48]);  // out_stride
        mov(r12, reinterpret_cast<uintptr_t>(kRlConst));
        vmovdqu(r_m3, ptr[r12]);
        if (!use_vnni) vmovdqu(r_ones, ptr[r12 + 32]);

        vxorps(r_x, r_x, r_x);
        mov(r12, rax);
        for (int t = 0; t < NT; ++t) { vmovups(ptr[r12], r_x); add(r12, rbx); }
        test(r9, r9);
        jz("done", T_NEAR);

        L("kb_loop");
        for (int t = 0; t < NT; ++t) vxorps(kacc(t), kacc(t), kacc(t));
        for (int s = 0; s < 4; ++s) {
            for (int t = 0; t < NT; ++t) {
                vpbroadcastd(acc(t, 0), ptr[rdx + t * 4]);
                for (int a = 1; a < NA; ++a) vpxor(acc(t, a), acc(t, a), acc(t, a));
            }
            for (int h = 0; h < 2; ++h) {
                vmovdqu(r_src, ptr[r8 + 16 + (2 * s + h) * 32]);
                for (int j = 0; j < 4; ++j) {
                    if (j == 0) {
                        vpand(r_w, r_src, r_m3);
                    } else {
                        vpsrlw(r_w, r_src, static_cast<uint8_t>(2 * j));
                        vpand(r_w, r_w, r_m3);
                    }
                    const int a = (4 * h + j) % NA;
                    for (int t = 0; t < NT; ++t) {
                        vpbroadcastd(r_x, ptr[r10 + t * 32 + (4 * h + j) * 4]);
                        if (use_vnni) {
                            vpdpbusd(acc(t, a), r_w, r_x);
                        } else {
                            vpmaddubsw(r_tmp, r_w, r_x);
                            vpmaddwd(r_tmp, r_tmp, r_ones);
                            vpaddd(acc(t, a), acc(t, a), r_tmp);
                        }
                    }
                }
            }
            for (int t = 0; t < NT; ++t) {
                for (int a = 1; a < NA; ++a) vpaddd(acc(t, 0), acc(t, 0), acc(t, a));
                vcvtdq2ps(acc(t, 0), acc(t, 0));
                vbroadcastss(r_x, ptr[r11 + t * 4]);
                vfmadd231ps(kacc(t), acc(t, 0), r_x);
            }
            add(r10, NT * 32);
            add(r11, NT * 4);
            add(rdx, NT * 4);
        }
        vcvtph2ps(r_w, ptr[r8]);
        mov(r12, rax);
        for (int t = 0; t < NT; ++t) {
            vmovups(r_x, ptr[r12]);
            vfmadd231ps(r_x, kacc(t), r_w);
            vmovups(ptr[r12], r_x);
            add(r12, rbx);
        }
        add(r8, 272);
        dec(r9);
        jnz("kb_loop", T_NEAR);

        L("done");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 168);
        pop(r12); pop(rbx);
        ret();
    }
};

// Direct row-lane NVFP4 tile over P_ROWPANEL8_NVRL (288 B per 64-col K-block: 32 B scales + 4*(V0[32], V1[32])).
// Zero stack bounce: nibbles are unpacked in YMM registers into u=w+12 and reused across NT tokens.
struct GenNvfp4RlTile : Xbyak::CodeGenerator {
    GenNvfp4RlTile(bool use_vnni, int NT) : Xbyak::CodeGenerator(32768) {
        // YMM13..15 hold constants; six tokens would alias them with temporaries.
        if (NT < 1 || NT > 5) throw Xbyak::Error(Xbyak::ERR_BAD_PARAMETER);
        using namespace Xbyak;
        setDefaultEncoding(VexEncoding);
        auto acc = [&](int t) { return Ymm(t); };
        auto dot = [&](int t) { return Ymm(NT + t); };
        const Ymm r_w(2 * NT + 0);
        const Ymm r_x(2 * NT + 1);
        const Ymm r_tmp(2 * NT + 2);
        const bool has_rv = (NT <= 4) || use_vnni;
        const Ymm r_v((use_vnni && NT == 5) ? 15 : (2 * NT + 3));
        const Ymm r_u12(13);
        const Ymm r_m0f(14);
        const Ymm r_ones(15);
        // Valid for NT = 1..5 only: YMM13/14 (and YMM15 on AVX2) hold constants.

        push(rbx); push(rbp); push(rsi); push(rdi); push(r12); push(r13); push(r14); push(r15);
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(rdi, rcx); // const Nvfp4RlArgs*
        mov(r8,  ptr[rdi + offsetof(Nvfp4RlArgs, w)]);
        mov(r9,  ptr[rdi + offsetof(Nvfp4RlArgs, lut)]);
        mov(r13, ptr[rdi + offsetof(Nvfp4RlArgs, out)]);
        mov(r14, ptr[rdi + offsetof(Nvfp4RlArgs, out_stride)]);
        mov(rbx, ptr[rdi + offsetof(Nvfp4RlArgs, n_panels)]);
        mov(rbp, reinterpret_cast<uintptr_t>(kNvfp4Consts));
        vmovdqu(r_m0f, ptr[rbp + 32]); // 0x0F mask
        vmovdqu(r_u12, ptr[rbp + 96]); // kFp4Unsigned = w + 12
        if (!use_vnni) vmovdqu(r_ones, ptr[rbp + 64]); // 16 x int16(1)

        test(rbx, rbx);
        jz("done_all", T_NEAR);

        auto dot_tokens = [&](int xq_g_off) {
            for (int t = 0; t < NT; ++t) {
                vpbroadcastd(r_x, ptr[r10 + t * 16 + xq_g_off]);
                if (use_vnni) {
                    vpdpbusd(dot(t), r_w, r_x);
                } else {
                    vpmaddubsw(r_tmp, r_w, r_x);
                    vpmaddwd(r_tmp, r_tmp, r_ones);
                    vpaddd(dot(t), dot(t), r_tmp);
                }
            }
        };

        L("panel_loop");
        for (int t = 0; t < NT; ++t) vxorps(acc(t), acc(t), acc(t));
        mov(r15, ptr[rdi + offsetof(Nvfp4RlArgs, n_kb)]);
        mov(r10, ptr[rdi + offsetof(Nvfp4RlArgs, xq)]);
        mov(r11, ptr[rdi + offsetof(Nvfp4RlArgs, xd)]);
        mov(r12, ptr[rdi + offsetof(Nvfp4RlArgs, xs)]);
        test(r15, r15);
        jz("store_panel", T_NEAR);

        L("kb_loop");
        for (int s = 0; s < 4; ++s) {
            for (int t = 0; t < NT; ++t) vpbroadcastd(dot(t), ptr[r12 + t * 4]);
            for (int h = 0; h < 2; ++h) {
                const int v_off = 32 + s * 64 + h * 32;
                const int g_lo = h;
                const int g_hi = h + 2;
                if (has_rv) {
                    vmovdqu(r_v, ptr[r8 + v_off]);
                    vpand(r_w, r_v, r_m0f);
                    vpshufb(r_w, r_u12, r_w);
                    dot_tokens(g_lo * 4);
                    vpsrlw(r_w, r_v, 4);
                    vpand(r_w, r_w, r_m0f);
                    vpshufb(r_w, r_u12, r_w);
                    dot_tokens(g_hi * 4);
                } else {
                    vpand(r_w, r_m0f, ptr[r8 + v_off]);
                    vpshufb(r_w, r_u12, r_w);
                    dot_tokens(g_lo * 4);
                    vmovdqu(r_w, ptr[r8 + v_off]);
                    vpsrlw(r_w, r_w, 4);
                    vpand(r_w, r_w, r_m0f);
                    vpshufb(r_w, r_u12, r_w);
                    dot_tokens(g_hi * 4);
                }
            }
            const Xmm x_w(r_w.getIdx());
            const Xmm x_t(r_tmp.getIdx());
            movzx(eax, byte[r8 + s * 8 + 0]); vmovss(x_w, ptr[r9 + rax * 4]);
            movzx(ecx, byte[r8 + s * 8 + 1]); vinsertps(x_w, x_w, ptr[r9 + rcx * 4], 0x10);
            movzx(edx, byte[r8 + s * 8 + 2]); vinsertps(x_w, x_w, ptr[r9 + rdx * 4], 0x20);
            movzx(esi, byte[r8 + s * 8 + 3]); vinsertps(x_w, x_w, ptr[r9 + rsi * 4], 0x30);
            movzx(eax, byte[r8 + s * 8 + 4]); vmovss(x_t, ptr[r9 + rax * 4]);
            movzx(ecx, byte[r8 + s * 8 + 5]); vinsertps(x_t, x_t, ptr[r9 + rcx * 4], 0x10);
            movzx(edx, byte[r8 + s * 8 + 6]); vinsertps(x_t, x_t, ptr[r9 + rdx * 4], 0x20);
            movzx(esi, byte[r8 + s * 8 + 7]); vinsertps(x_t, x_t, ptr[r9 + rsi * 4], 0x30);
            vinsertf128(r_w, r_w, x_t, 1);

            for (int t = 0; t < NT; ++t) {
                vcvtdq2ps(dot(t), dot(t));
                vbroadcastss(r_x, ptr[r11 + t * 4]);
                vmulps(r_x, r_w, r_x);
                vfmadd231ps(acc(t), dot(t), r_x);
            }
            add(r10, NT * 16);
            add(r11, NT * 4);
            add(r12, NT * 4);
        }
        add(r8, 288);
        dec(r15);
        jnz("kb_loop", T_NEAR);

        L("store_panel");
        if (NT == 1) {
            vmovups(ptr[r13], acc(0));
        } else {
            mov(rax, r13);
            for (int t = 0; t < NT; ++t) {
                vmovups(ptr[rax], acc(t));
                add(rax, r14);
            }
        }
        add(r13, 32);
        dec(rbx);
        jnz("panel_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, 168);
        pop(r15); pop(r14); pop(r13); pop(r12); pop(rdi); pop(rsi); pop(rbp); pop(rbx);
        ret();
    }
};

alignas(32) const uint8_t kKqConst[128] = {
    0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F,
    0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};

// K-quant tile (see kernels/kquant.hpp for the panel layout and numerics): one P_ROWPANEL8_KQ panel x
// NT interleaved Q8_K tokens. Weight tiles are built in registers from nibble (+ high-bit) planes;
// per-sub-block integer sums are scaled with vpmulld and accumulated in a small stack area (S, M per
// token); one fp32 FMA (two for Q4_K/Q5_K) per superblock in the reference order.
struct GenKqTile : Xbyak::CodeGenerator {
    GenKqTile(int kt, bool use_vnni, int NT) : Xbyak::CodeGenerator(1 << 18) {
        using namespace Xbyak;
        setDefaultEncoding(VexEncoding);
        const bool q6 = (kt == 6), q5 = (kt == 5);
        const int sb_bytes = q6 ? 1680 : (q5 ? 1440 : 1184);
        const int OFF_D = 0, OFF_DMIN = 16, OFF_M = 96;
        const int OFF_SC = q6 ? 16 : 32, OFF_NIB = q6 ? 144 : 160, OFF_HI = q6 ? 1168 : 1184;
        const int NA = (NT == 1) ? 4 : (NT == 2 ? 2 : 1); // >= 3 accumulators total: epilogue temps
        auto acc = [&](int t, int a) { return Ymm(t * NA + a); };
        int nx = NT * NA;
        const Ymm r_src(nx++), r_w(nx++), r_x(nx++), r_m0f(nx++);
        Ymm r_hi(0), r_hm(0), r_t(0), r_ones(0), r_tmp(0);
        if (q5 || q6) { r_hi = Ymm(nx++); r_hm = Ymm(nx++); r_t = Ymm(nx++); }
        if (!use_vnni) { r_ones = Ymm(nx++); r_tmp = Ymm(nx++); }
        if (nx > 16) throw Xbyak::Error(Xbyak::ERR_BAD_PARAMETER);

        const int S_OFF = 160, M_OFF = 160 + 32 * NT, FRAME = 160 + 64 * NT + 8;
        auto S = [&](int t) { return ptr[rsp + S_OFF + 32 * t]; };
        auto Mm = [&](int t) { return ptr[rsp + M_OFF + 32 * t]; };
        auto dot = [&](const Ymm& a, const Ymm& w, const Ymm& x) {
            if (use_vnni) { vpdpbusd(a, w, x); }
            else { vpmaddubsw(r_tmp, w, x); vpmaddwd(r_tmp, r_tmp, r_ones); vpaddd(a, a, r_tmp); }
        };

        push(rbx); push(rsi); push(rdi); push(r12); push(r13); push(r14); push(r15);
        sub(rsp, FRAME);
        for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));

        mov(r8,  ptr[rcx + 0]);   // w
        mov(r9,  ptr[rcx + 8]);   // n_sb
        mov(r10, ptr[rcx + 16]);  // xq
        mov(r11, ptr[rcx + 24]);  // xd
        mov(r12, ptr[rcx + 32]);  // xb32
        mov(r13, ptr[rcx + 40]);  // xn16
        mov(rax, ptr[rcx + 48]);  // out
        mov(rbx, ptr[rcx + 56]);  // out_stride
        mov(r14, reinterpret_cast<uintptr_t>(kKqConst));
        vmovdqu(r_m0f, ptr[r14]);
        if (q5) vmovdqu(r_hm, ptr[r14 + 32]);
        if (q6) vmovdqu(r_hm, ptr[r14 + 64]);
        if (!use_vnni) vmovdqu(r_ones, ptr[r14 + 96]);

        vxorps(r_x, r_x, r_x);
        mov(r14, rax);
        for (int t = 0; t < NT; ++t) { vmovups(ptr[r14], r_x); add(r14, rbx); }
        test(r9, r9);
        jz("done", T_NEAR);

        L("sb_loop");
        vpxor(r_x, r_x, r_x);
        for (int t = 0; t < NT; ++t) { vmovdqu(S(t), r_x); if (!q6) vmovdqu(Mm(t), r_x); }
        if (!q6) {
            for (int j = 0; j < 8; ++j) {
                for (int t = 0; t < NT; ++t) for (int a = 0; a < NA; ++a) vpxor(acc(t, a), acc(t, a), acc(t, a));
                if (q5) vmovdqu(r_hi, ptr[r8 + OFF_HI + j * 32]);
                for (int vv = 0; vv < 4; ++vv) {
                    vmovdqu(r_src, ptr[r8 + OFF_NIB + (4 * j + vv) * 32]);
                    for (int half = 0; half < 2; ++half) {
                        const int i = 2 * vv + half; // group 8j + i
                        if (half == 0) vpand(r_w, r_src, r_m0f);
                        else { vpsrlw(r_w, r_src, 4); vpand(r_w, r_w, r_m0f); }
                        if (q5) {
                            if (i == 0) vpand(r_t, r_hi, r_hm);
                            else { vpsrlw(r_t, r_hi, static_cast<uint8_t>(i)); vpand(r_t, r_t, r_hm); }
                            vpsllw(r_t, r_t, 4);
                            vpor(r_w, r_w, r_t);
                        }
                        const int a = i % NA;
                        for (int t = 0; t < NT; ++t) {
                            vpbroadcastd(r_x, ptr[r10 + t * 256 + 32 * j + 4 * i]);
                            dot(acc(t, a), r_w, r_x);
                        }
                    }
                }
                vpmovzxbd(r_w, ptr[r8 + OFF_SC + 8 * j]);
                for (int t = 0; t < NT; ++t) {
                    for (int a = 1; a < NA; ++a) vpaddd(acc(t, 0), acc(t, 0), acc(t, a));
                    vpmulld(acc(t, 0), acc(t, 0), r_w);
                    vpaddd(acc(t, 0), acc(t, 0), S(t));
                    vmovdqu(S(t), acc(t, 0));
                }
                vpmovzxbd(r_w, ptr[r8 + OFF_M + 8 * j]);
                for (int t = 0; t < NT; ++t) {
                    vpbroadcastd(r_x, ptr[r12 + t * 32 + 4 * j]);
                    vpmulld(r_x, r_x, r_w);
                    vpaddd(r_x, r_x, Mm(t));
                    vmovdqu(Mm(t), r_x);
                }
            }
        } else {
            for (int G = 0; G < 16; ++G) {
                for (int t = 0; t < NT; ++t) {
                    vpbroadcastd(acc(t, 0), ptr[r13 + t * 64 + 4 * G]); // -32 * bsum16
                    for (int a = 1; a < NA; ++a) vpxor(acc(t, a), acc(t, a), acc(t, a));
                }
                vmovdqu(r_hi, ptr[r8 + OFF_HI + G * 32]);
                for (int c = 0; c < 4; ++c) {
                    if ((c & 1) == 0) {
                        vmovdqu(r_src, ptr[r8 + OFF_NIB + (2 * G + c / 2) * 32]);
                        vpand(r_w, r_src, r_m0f);
                    } else {
                        vpsrlw(r_w, r_src, 4);
                        vpand(r_w, r_w, r_m0f);
                    }
                    if (c == 0) vpand(r_t, r_hi, r_hm);
                    else { vpsrlw(r_t, r_hi, static_cast<uint8_t>(2 * c)); vpand(r_t, r_t, r_hm); }
                    vpsllw(r_t, r_t, 4);
                    vpor(r_w, r_w, r_t);
                    const int a = c % NA;
                    for (int t = 0; t < NT; ++t) {
                        vpbroadcastd(r_x, ptr[r10 + t * 256 + 16 * G + 4 * c]);
                        dot(acc(t, a), r_w, r_x);
                    }
                }
                vpmovsxbd(r_w, ptr[r8 + OFF_SC + 8 * G]);
                for (int t = 0; t < NT; ++t) {
                    for (int a = 1; a < NA; ++a) vpaddd(acc(t, 0), acc(t, 0), acc(t, a));
                    vpmulld(acc(t, 0), acc(t, 0), r_w);
                    vpaddd(acc(t, 0), acc(t, 0), S(t));
                    vmovdqu(S(t), acc(t, 0));
                }
            }
        }
        // epilogue: sum = fma(d*dK, float(S), sum) [; sum = fma(-(dmin*dK), float(M), sum)]
        vcvtph2ps(r_w, ptr[r8 + OFF_D]);
        if (!q6) vcvtph2ps(r_src, ptr[r8 + OFF_DMIN]);
        mov(r14, rax);
        for (int t = 0; t < NT; ++t) {
            vbroadcastss(r_x, ptr[r11 + t * 4]);
            vmulps(Ymm(0), r_x, r_w);
            vcvtdq2ps(Ymm(1), S(t));
            vmovups(Ymm(2), ptr[r14]);
            vfmadd231ps(Ymm(2), Ymm(0), Ymm(1));
            if (!q6) {
                vmulps(Ymm(0), r_x, r_src);
                vcvtdq2ps(Ymm(1), Mm(t));
                vfnmadd231ps(Ymm(2), Ymm(0), Ymm(1));
            }
            vmovups(ptr[r14], Ymm(2));
            add(r14, rbx);
        }
        add(r8, sb_bytes);
        add(r10, NT * 256);
        add(r11, NT * 4);
        add(r12, NT * 32);
        add(r13, NT * 64);
        dec(r9);
        jnz("sb_loop", T_NEAR);

        L("done");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        add(rsp, FRAME);
        pop(r15); pop(r14); pop(r13); pop(r12); pop(rdi); pop(rsi); pop(rbx);
        ret();
    }
};

} // namespace

Result<void> JitKernels::init(JitCodeArena& arena, const CpuFeatures& cpu, IsaTier max_tier) {
    const int cap = (std::min)(static_cast<int>(cpu.best_tier), static_cast<int>(max_tier));
    const bool use_vnni = (cap >= static_cast<int>(IsaTier::AVX_VNNI)) &&
                          cpu.avx_vnni && cpu.avx2 && cpu.fma && cpu.f16c;
    const bool use_avx2 = (cap >= static_cast<int>(IsaTier::AVX2_FMA_F16C)) &&
                          cpu.avx2 && cpu.fma && cpu.f16c;

    if (use_vnni || use_avx2) {
        tier = use_vnni ? static_cast<IsaTier>(cap) : IsaTier::AVX2_FMA_F16C;

        if (auto r = emit_jit_fn(arena, GenGemvPanel8Gen(use_vnni, false), gemv_panel8); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemvPanel8Gen(use_vnni, true),  gemv_panel8_multi); !r) return r.error();
        if (use_vnni) {
            if (auto r = emit_jit_fn(arena, GenGemmPanel4x3Vnni(), gemm_panel4x3); !r) return r.error();
        } else {
            gemm_panel4x3 = nullptr;
        }
        if (auto r = emit_jit_fn(arena, GenGemmTile4x3Gen(use_vnni), gemm_tile4x3); !r) return r.error();

        if (auto r = emit_jit_fn(arena, GenGemvQ4Panel8Gen(use_vnni, false), gemv_q4_panel8); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemvQ4Panel8Gen(use_vnni, true),  gemv_q4_panel8_multi); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemmQ4Tile4x3Gen(use_vnni),      gemm_q4_tile4x3); !r) return r.error();

        if (auto r = emit_jit_fn(arena, GenGemvNvfp4Panel8Gen(use_vnni, false), gemv_nvfp4_panel8); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemvNvfp4Panel8Gen(use_vnni, true),  gemv_nvfp4_panel8_multi); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemmNvfp4Tile4x3Gen(use_vnni),      gemm_nvfp4_tile4x3); !r) return r.error();

        if (auto r = emit_jit_fn(arena, GenGemvPq2Panel8Gen(use_vnni, false), gemv_pq2_panel8); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemvPq2Panel8Gen(use_vnni, true),  gemv_pq2_panel8_multi); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemmPq2Tile4x3Gen(use_vnni),      gemm_pq2_tile4x3); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenUnpackPq2KBlk(),                   unpack_pq2_kblk); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemmU8Tile4x3Gen(use_vnni),       gemm_u8_tile4x3); !r) return r.error();
        if (auto r = emit_jit_fn(arena, GenGemvPq2Panel8PairGen(use_vnni),   gemv_pq2_panel8_pair); !r) return r.error();
        kq_nt_max = 6;
        for (int ti = 0; ti < 3; ++ti) {
            for (uint32_t nt = 1; nt <= kq_nt_max; ++nt) {
                if (auto r = emit_jit_fn(arena, GenKqTile(4 + ti, use_vnni, static_cast<int>(nt)), kq_tile[ti][nt]); !r) return r.error();
            }
        }
        pq2_rl_nt_max = use_vnni ? 6u : 5u;
        for (uint32_t nt = 1; nt <= pq2_rl_nt_max; ++nt) {
            if (auto r = emit_jit_fn(arena, GenPq2RlTile(use_vnni, static_cast<int>(nt)), pq2_rl_tile[nt]); !r) return r.error();
        }
        // NT <= 5: NT = 6 would need acc 0-5, dot 6-11, w/x/tmp 12-14, which collides with the constants
        // kept in YMM13 (u12 LUT) and YMM14 (0x0F mask) - it silently corrupted any expert with >= 6 tokens.
        nvfp4_rl_nt_max = 5u;
        for (uint32_t nt = 1; nt <= nvfp4_rl_nt_max; ++nt) {
            if (auto r = emit_jit_fn(arena, GenNvfp4RlTile(use_vnni, static_cast<int>(nt)), nvfp4_rl_tile[nt]); !r) return r.error();
        }
    } else {
        tier = IsaTier::Scalar;
        gemv_panel8 = nullptr; gemv_panel8_multi = nullptr;
        gemm_panel4x3 = nullptr; gemm_tile4x3 = nullptr;
        gemv_q4_panel8 = nullptr; gemv_q4_panel8_multi = nullptr; gemm_q4_tile4x3 = nullptr;
        gemv_nvfp4_panel8 = nullptr; gemv_nvfp4_panel8_multi = nullptr; gemm_nvfp4_tile4x3 = nullptr;
        nvfp4_rl_nt_max = 0;
        for (auto& f : nvfp4_rl_tile) f = nullptr;
        gemv_pq2_panel8 = nullptr; gemv_pq2_panel8_multi = nullptr; gemm_pq2_tile4x3 = nullptr;
        unpack_pq2_kblk = nullptr; gemm_u8_tile4x3 = nullptr; gemv_pq2_panel8_pair = nullptr;
        pq2_rl_nt_max = 0;
        for (auto& f : pq2_rl_tile) f = nullptr;
        kq_nt_max = 0;
        for (auto& row : kq_tile) for (auto& f : row) f = nullptr;
    }
    return {};
}

void matmul_f16_rowpanel8(ComputePool& pool, const uint16_t* weights, const float* x,
                         float* out, size_t n_tokens, size_t cols, size_t rows) {
    const size_t panels = (rows + 7) / 8;
    auto work = [&](uint64_t begin, uint64_t end, uint32_t) {
        for (uint64_t p = begin; p < end; ++p) {
            const size_t lanes = (std::min)(size_t(8), rows - size_t(p) * 8);
            const uint16_t* wp = weights + p * cols * 8;
            for (size_t t = 0; t < n_tokens; ++t) {
                const float* xt = x + t * cols;
                float* yt = out + t * rows + p * 8;
                if (lanes == 8) {
                    __m256 sum = _mm256_setzero_ps();
                    for (size_t k = 0; k < cols; ++k) {
                        const __m256 w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + k * 8)));
                        sum = _mm256_fmadd_ps(w, _mm256_set1_ps(xt[k]), sum);
                    }
                    _mm256_storeu_ps(yt, sum);
                } else {
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        float sum = 0.0f;
                        for (size_t k = 0; k < cols; ++k) {
                            sum = std::fmaf(fp16_to_fp32(wp[k * lanes + lane]), xt[k], sum);
                        }
                        yt[lane] = sum;
                    }
                }
            }
        }
    };
    pool.parallel_for_range(panels, 1, work);
}

void prepare_q8_activations(const float* x, size_t n_tokens, size_t k, Q8ActBatch& out, ComputePool* pool) {
    out.resize(n_tokens, k);
    if (n_tokens == 0) return;
    if (n_tokens == 1 || pool == nullptr || pool->num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) {
            quantize_token_q8(x + t * k, k, out.qs.data() + t * k,
                              out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
        return;
    }
    auto quant_range = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            quantize_token_q8(x + t * k, k, out.qs.data() + t * k,
                              out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
    };
    if (n_tokens >= 16) {
        pool->parallel_for_dynamic(n_tokens, 8, quant_range, true);
    } else {
        pool->parallel_for_range(n_tokens, 1, quant_range);
    }
}

namespace {

using TailLanesFn = void(*)(const uint8_t* kp_base, size_t lanes, size_t n_kb,
                            const int8_t* x_qs, const float* x_dx, const int32_t* x_sum128,
                            float* out);

struct RowPanel8Ops {
    size_t elem_per_kb;
    size_t kb_bytes_8;
    GemvPanel8Fn      gemv_panel8 = nullptr;
    GemvPanel8MultiFn gemv_panel8_multi = nullptr;
    GemmPanel4x3Fn    gemm_panel4x3 = nullptr;
    GemmTile4x3Fn     gemm_tile4x3 = nullptr;
    TailLanesFn       tail_fn = nullptr;
    UnpackPq2KBlkFn   unpack_pq2_kblk = nullptr;
    GemmU8Tile4x3Fn   gemm_u8_tile4x3 = nullptr;
    GemvPairPanel8Fn  gemv_panel8_pair = nullptr;
    int               pq2_rowlane = 0; // row-lane kernel ISA: 0 = scalar, 1 = AVX2 maddubs, 2 = AVX-VNNI
    bool              pq2pl = false;   // PQ2_0 bit-plane panels: full panels always go through pq2_rowlane_panel
    const Pq2RlTileFn* rl_tiles = nullptr;
    uint32_t          rl_nt_max = 0;   // 0 => scalar row-lane fallback
};

// ---------------------------------------------------------------------------------------------
// Row-lane PQ2_0 GEMV/GEMM over bit-plane panels (P_ROWPANEL8_PQ2PL), used for every M.
//
// Each ymm lane is one output row. A full 8-row panel K-block (272 B) is [fp16 d[8]] + 8 vectors
// V[m][32]; (V[m] >> 2j) & 3 is directly the u8 tile for sub-block s = m/2, k4-group b = 4*(m&1)+j,
// byte (row*4 + p) = code of column s*32 + 4b + p. So "unpacking" is one shift + one AND per 32 B,
// done in registers, and activations are broadcast 4 bytes at a time into NT-token vpdpbusd tiles.
// No horizontal reductions; every float op is vertical in gemv_pq2_0_rowpanel8_ref order:
//   kb_acc = fma(float(idot_s - xsum_s), dx_s, kb_acc)  for s = 0..3
//   sum    = fma(kb_acc, dw, sum)                       for kb = 0..n_kb-1
// The same per-lane sequence runs for M == 1 and M > 1, so decode and batched verify are
// bit-identical by construction (required for lossless speculation).
// ---------------------------------------------------------------------------------------------
constexpr size_t kPq2PanelKbBytes = 8 * 34; // 16 B fp16 scales + 256 B bit-plane codes

// Scalar fallback with the identical per-lane float sequence (for --isa scalar / no AVX2).
inline void pq2_rl_panel_scalar(const uint8_t* wp, size_t n_kb, const Q8ActBatch& act,
                                size_t t0, size_t t1, float* out0, size_t out_stride) {
    for (size_t t = t0; t < t1; ++t) {
        const int8_t* xq = act.qs.data() + t * act.k;
        const float* xd = act.dx.data() + t * act.n_kb;
        const int32_t* xs = act.xsum128.data() + t * act.n_kb;
        for (size_t lane = 0; lane < 8; ++lane) {
            float sum = 0.0f;
            for (size_t kb = 0; kb < n_kb; ++kb) {
                const uint8_t* kp = wp + kb * kPq2PanelKbBytes;
                float kacc = 0.0f;
                for (size_t s = 0; s < 4; ++s) {
                    const size_t blk = kb * 4 + s;
                    int32_t idot = -(xs[blk] >> 7);
                    for (size_t c = s * 32; c < s * 32 + 32; ++c) {
                        idot += static_cast<int32_t>(pq2_panel_code(kp + 16, 8, lane, c)) * xq[kb * 128 + c];
                    }
                    kacc = std::fmaf(static_cast<float>(idot), xd[blk], kacc);
                }
                sum = std::fmaf(kacc, fp16_to_fp32(reinterpret_cast<const uint16_t*>(kp)[lane]), sum);
            }
            out0[(t - t0) * out_stride + lane] = sum;
        }
    }
}

// Builds Q8ActBatch::{qs,dx,xs}_rl: tokens in tiles of nt, per tile [blk32][t][32] / [blk32][t].
void ensure_rl_layout(ComputePool& pool, const Q8ActBatch& act, size_t nt) {
    if (act.rl_valid && act.rl_nt == nt) return;
    const size_t M = act.n_tokens, K = act.k, NKB = act.n_kb;
    act.qs_rl.resize(M * K);
    act.dx_rl.resize(M * NKB);
    act.xs_rl.resize(M * NKB);
    const size_t n_tiles = (M + nt - 1) / nt;
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t T = b; T < e; ++T) {
            const size_t t0 = static_cast<size_t>(T) * nt;
            const size_t n = (std::min)(nt, M - t0);
            int8_t*  q = act.qs_rl.data() + t0 * K;
            float*   d = act.dx_rl.data() + t0 * NKB;
            int32_t* x = act.xs_rl.data() + t0 * NKB;
            for (size_t blk = 0; blk < NKB; ++blk) {
                for (size_t t = 0; t < n; ++t) {
                    std::memcpy(q + (blk * n + t) * 32, act.qs.data() + (t0 + t) * K + blk * 32, 32);
                    d[blk * n + t] = act.dx[(t0 + t) * NKB + blk];
                    x[blk * n + t] = -(act.xsum128[(t0 + t) * NKB + blk] >> 7);
                }
            }
        }
    };
    if (n_tiles >= 4 && pool.num_threads() > 1) pool.parallel_for_range(n_tiles, 1, work);
    else work(0, n_tiles, 0);
    act.rl_nt = nt;
    act.rl_valid = true;
}

// Full 8-row bit-plane PQ2_0 panel x tokens [t0, t1). t0 must be a multiple of the tile size and
// t1 a tile boundary or n_tokens (callers guarantee it). Caller ran ensure_rl_layout when JIT is used.
inline void pq2_rowlane_panel(const RowPanel8Ops& ops, const uint8_t* wp, size_t n_kb, const Q8ActBatch& act,
                              size_t t0, size_t t1, float* out0, size_t out_stride) {
    if (ops.rl_nt_max == 0) {
        pq2_rl_panel_scalar(wp, n_kb, act, t0, t1, out0, out_stride);
        return;
    }
    const size_t nt = ops.rl_nt_max;
    const size_t M = act.n_tokens;
    for (size_t tt = t0; tt < t1; tt += nt) {
        const size_t n = (std::min)(nt, M - tt);
        Pq2RlArgs a{wp, n_kb,
                    act.qs_rl.data() + tt * act.k,
                    act.dx_rl.data() + tt * act.n_kb,
                    act.xs_rl.data() + tt * act.n_kb,
                    out0 + (tt - t0) * out_stride,
                    out_stride * sizeof(float)};
        ops.rl_tiles[n](&a);
    }
}

inline void ensure_pq2_rl(const RowPanel8Ops& ops, ComputePool& pool, const Q8ActBatch& act) {
    if (ops.pq2pl && ops.rl_nt_max > 0) ensure_rl_layout(pool, act, ops.rl_nt_max);
}

inline RowPanel8Ops ops_q8_0(const JitKernels& jk) {
    return {32, 8 * 34, jk.gemv_panel8, jk.gemv_panel8_multi, jk.gemm_panel4x3, jk.gemm_tile4x3, gemv_q8_0_tail_lanes};
}
inline RowPanel8Ops ops_q4_0(const JitKernels& jk) {
    return {32, 8 * 18, jk.gemv_q4_panel8, jk.gemv_q4_panel8_multi, nullptr, jk.gemm_q4_tile4x3, gemv_q4_0_tail_lanes};
}
inline RowPanel8Ops ops_pq2_0(const JitKernels& jk) {
    const int rl = (jk.tier == IsaTier::Scalar) ? 0
                 : (static_cast<int>(jk.tier) >= static_cast<int>(IsaTier::AVX_VNNI) ? 2 : 1);
    return {128, 8 * 34, jk.gemv_pq2_panel8, jk.gemv_pq2_panel8_multi, nullptr, jk.gemm_pq2_tile4x3,
            gemv_pq2_0_tail_lanes, jk.unpack_pq2_kblk, jk.gemm_u8_tile4x3, jk.gemv_pq2_panel8_pair, rl, true,
            jk.pq2_rl_tile, jk.pq2_rl_nt_max};
}

inline void eval_panel_rem_tokens(const RowPanel8Ops& ops, const uint8_t* wp,
                                  const Q8ActBatch& act, const int8_t* fast_qs,
                                  size_t w_n_kb, size_t cols, size_t t_start, size_t t_end,
                                  float* out_base, size_t out_elem_stride) {
    const size_t x_n_kb = act.n_kb;
    size_t t = t_start;
    if (ops.gemv_panel8_pair && (t_end - t) >= 2) {
        GemvPairArgs pa{
            wp,
            fast_qs + (t + 0) * cols, act.dx.data() + (t + 0) * x_n_kb, act.xsum128.data() + (t + 0) * x_n_kb,
            fast_qs + (t + 1) * cols, act.dx.data() + (t + 1) * x_n_kb, act.xsum128.data() + (t + 1) * x_n_kb,
            out_base + 0 * out_elem_stride, out_base + 1 * out_elem_stride, w_n_kb
        };
        ops.gemv_panel8_pair(&pa);
        t += 2;
    }
    for (; t < t_end; ++t) {
        ops.gemv_panel8(wp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                        act.xsum128.data() + t * x_n_kb,
                        out_base + (t - t_start) * out_elem_stride, w_n_kb);
    }
}

constexpr size_t kPq2U8KBlk = 16;
constexpr size_t kPq2U8TBlk = 66;

inline void eval_pq2_u8_pair(const RowPanel8Ops& ops, const uint8_t* w_sub,
                             const uint8_t* u8_h0, const uint8_t* u8_h1,
                             const Q8ActBatch& act, const int8_t* fast_qs,
                             size_t tb, size_t kb0, size_t cnt_kb,
                             size_t n_tri, size_t cols, float* tile_out) {
    const size_t x_n_kb = act.n_kb;
    GemmU8BatchArgs u0{
        w_sub, u8_h0,
        fast_qs + tb * cols + kb0 * 128,
        act.dx.data() + tb * x_n_kb + kb0 * 4,
        act.xsum128.data() + tb * x_n_kb + kb0 * 4,
        tile_out, cnt_kb, 0, n_tri, cols, x_n_kb * sizeof(float),
        8 * sizeof(float), (kb0 > 0) ? 1u : 0u
    };
    ops.gemm_u8_tile4x3(&u0);
    GemmU8BatchArgs u1 = u0;
    u1.w_u8 = u8_h1;
    u1.out += 4;
    u1.half_idx = 1;
    ops.gemm_u8_tile4x3(&u1);
}

void ensure_pq2_perm(ComputePool& pool, const Q8ActBatch& act) {
    if (act.pq2_valid) return;
    const size_t total_bytes = act.n_tokens * act.k;
    act.qs_pq2.resize(total_bytes);
    const size_t n_blk = total_bytes / 32;
    const __m256i shuf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kPq2Consts + 0));
    const __m256i perm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kPq2Consts + 32));
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        const int8_t* src = act.qs.data();
        int8_t* dst = act.qs_pq2.data();
        for (uint64_t i = b; i < e; ++i) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * 32));
            v = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v, shuf), perm);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 32), v);
        }
    };
    if (n_blk >= 1024 && pool.num_threads() > 1) {
        pool.parallel_for_range(n_blk, 8, work);
    } else {
        work(0, n_blk, 0);
    }
    act.pq2_valid = true;
}

void eval_panel_range_batched(const RowPanel8Ops& ops, const uint8_t* packed_w,
                              const Q8ActBatch& act, float* out,
                              size_t cols, size_t rows,
                              uint64_t gb, uint64_t ge) {
    const size_t w_n_kb = cols / ops.elem_per_kb;
    const size_t x_n_kb = act.n_kb;
    const size_t panel_bytes = w_n_kb * ops.kb_bytes_8;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t M = act.n_tokens;
    const bool use_u8_ktile = (ops.unpack_pq2_kblk != nullptr && ops.gemm_u8_tile4x3 != nullptr && M >= 6);
    static constexpr size_t kMaxTBlk = kPq2U8TBlk;
    const size_t t_blk = use_u8_ktile
        ? (std::min)(kMaxTBlk, M)
        : (std::min)(size_t(63), (std::max)(size_t(3), ((640 * 1024) / cols / 3) * 3));
    const size_t qs_stride = cols;
    const size_t dx_stride = x_n_kb * sizeof(float);
    const size_t out_stride = rows * sizeof(float);
    const int8_t* fast_qs = (ops.elem_per_kb == 128) ? act.qs_pq2.data() : act.qs.data();
    alignas(32) uint8_t w_u8[kPq2U8KBlk * 1024];
    alignas(32) float panel_out[kMaxTBlk * 8];

    if (ops.pq2pl) {
        const uint64_t full_end = (std::min)(ge, static_cast<uint64_t>(full_panels));
        for (uint64_t g = gb; g < full_end; ++g) {
            pq2_rowlane_panel(ops, packed_w + g * panel_bytes, w_n_kb, act, 0, M, out + g * 8, rows);
        }
        if (full_end >= ge) return;
        gb = (std::max)(gb, full_end); // only the tail panel remains: fall through to the generic path
    }

    for (uint64_t g = gb; g < ge; ++g) {
        const uint8_t* wp = packed_w + g * panel_bytes;
        const size_t lanes = (g < full_panels) ? 8 : tail_rows;
        for (size_t tb = 0; tb < M; tb += t_blk) {
            const size_t te = (std::min)(M, tb + t_blk);
            const size_t tn = te - tb;
            const size_t n_tri = tn / 3;
            const size_t t_rem_start = tb + n_tri * 3;
            if (g < full_panels && use_u8_ktile && n_tri >= 2) {
                for (size_t kb0 = 0; kb0 < w_n_kb; kb0 += kPq2U8KBlk) {
                    const size_t cnt_kb = (std::min)(kPq2U8KBlk, w_n_kb - kb0);
                    uint8_t* u8_h0 = w_u8;
                    uint8_t* u8_h1 = w_u8 + cnt_kb * 512;
                    const uint8_t* w_sub = wp + kb0 * ops.kb_bytes_8;
                    ops.unpack_pq2_kblk(w_sub, u8_h0, u8_h1, cnt_kb);
                    eval_pq2_u8_pair(ops, w_sub, u8_h0, u8_h1, act, fast_qs, tb, kb0, cnt_kb, n_tri, cols, panel_out);
                }
                for (size_t ti = 0; ti < n_tri * 3; ++ti) {
                    _mm256_storeu_ps(out + (tb + ti) * rows + g * 8, _mm256_load_ps(panel_out + ti * 8));
                }
                for (size_t t = t_rem_start; t < te; ++t) {
                    ops.gemv_panel8(wp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                    act.xsum128.data() + t * x_n_kb, out + t * rows + g * 8, w_n_kb);
                }
            } else if (g < full_panels && ops.gemm_tile4x3 && n_tri > 0) {
                GemmBatchArgs args0{
                    wp,
                    fast_qs + tb * cols,
                    act.dx.data() + tb * x_n_kb,
                    act.xsum128.data() + tb * x_n_kb,
                    out + tb * rows + g * 8,
                    w_n_kb, 0, n_tri, qs_stride, dx_stride, out_stride
                };
                ops.gemm_tile4x3(&args0);
                GemmBatchArgs args1 = args0;
                args1.out += 4;
                args1.half_idx = 1;
                ops.gemm_tile4x3(&args1);
                for (size_t t = t_rem_start; t < te; ++t) {
                    ops.gemv_panel8(wp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                    act.xsum128.data() + t * x_n_kb, out + t * rows + g * 8, w_n_kb);
                }
            } else if (g < full_panels && ops.gemm_panel4x3) {
                size_t t = tb;
                for (; t + 3 <= te; t += 3) {
                    const int8_t*  q3[3]{act.qs.data() + (t + 0) * cols, act.qs.data() + (t + 1) * cols, act.qs.data() + (t + 2) * cols};
                    const float*   d3[3]{act.dx.data() + (t + 0) * x_n_kb, act.dx.data() + (t + 1) * x_n_kb, act.dx.data() + (t + 2) * x_n_kb};
                    const int32_t* s3[3]{act.xsum128.data() + (t + 0) * x_n_kb, act.xsum128.data() + (t + 1) * x_n_kb, act.xsum128.data() + (t + 2) * x_n_kb};
                    float* o0_3[3]{out + (t + 0) * rows + g * 8, out + (t + 1) * rows + g * 8, out + (t + 2) * rows + g * 8};
                    float* o4_3[3]{o0_3[0] + 4, o0_3[1] + 4, o0_3[2] + 4};
                    ops.gemm_panel4x3(wp, q3, d3, s3, o0_3, w_n_kb, 0);
                    ops.gemm_panel4x3(wp, q3, d3, s3, o4_3, w_n_kb, 1);
                }
                for (; t < te; ++t) {
                    ops.gemv_panel8(wp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                    act.xsum128.data() + t * x_n_kb, out + t * rows + g * 8, w_n_kb);
                }
            } else {
                for (size_t t = tb; t < te; ++t) {
                    if (g < full_panels && ops.gemv_panel8) {
                        ops.gemv_panel8(wp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                        act.xsum128.data() + t * x_n_kb, out + t * rows + g * 8, w_n_kb);
                    } else {
                        ops.tail_fn(wp, lanes, w_n_kb, act.qs.data() + t * cols,
                                    act.dx.data() + t * x_n_kb, act.xsum128.data() + t * x_n_kb,
                                    out + t * rows + g * 8);
                    }
                }
            }
        }
    }
}

void eval_panel_range_m1(const RowPanel8Ops& ops, const uint8_t* packed_w,
                         const Q8ActBatch& act, float* out,
                         size_t cols, size_t rows, uint64_t gb, uint64_t ge) {
    const size_t w_n_kb = cols / ops.elem_per_kb;
    const size_t panel_bytes = w_n_kb * ops.kb_bytes_8;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const int8_t*  fast_qs = (ops.elem_per_kb == 128) ? act.qs_pq2.data() : act.qs.data();
    const float*   x_dx = act.dx.data();
    const int32_t* x_s  = act.xsum128.data();
    const uint64_t full_end = (std::min)(ge, static_cast<uint64_t>(full_panels));
    if (gb < full_end && ops.gemv_panel8_multi) {
        ops.gemv_panel8_multi(packed_w + gb * panel_bytes, fast_qs, x_dx, x_s,
                              out + gb * 8, w_n_kb, static_cast<size_t>(full_end - gb));
    } else if (gb < full_end && ops.gemv_panel8) {
        for (uint64_t g = gb; g < full_end; ++g) {
            ops.gemv_panel8(packed_w + g * panel_bytes, fast_qs, x_dx, x_s, out + g * 8, w_n_kb);
        }
    } else {
        for (uint64_t g = gb; g < full_end; ++g) {
            ops.tail_fn(packed_w + g * panel_bytes, 8, w_n_kb, act.qs.data(), x_dx, x_s, out + g * 8);
        }
    }
    if (full_end < ge) {
        ops.tail_fn(packed_w + full_end * panel_bytes, tail_rows, w_n_kb,
                    act.qs.data(), x_dx, x_s, out + full_end * 8);
    }
}

void dispatch_rowpanel8_matmul(const RowPanel8Ops& ops, ComputePool& pool,
                              const uint8_t* packed_w, const Q8ActBatch& act,
                              float* out, size_t cols, size_t rows) {
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t total_groups = full_panels + (tail_rows > 0 ? 1 : 0);
    const size_t M = act.n_tokens;
    if (M == 0 || total_groups == 0) return;
    if (ops.pq2pl) ensure_pq2_rl(ops, pool, act);
    else if (ops.elem_per_kb == 128) ensure_pq2_perm(pool, act);

    if (M == 1 && !ops.pq2pl) {
        auto gemv_work = [&](uint64_t gb, uint64_t ge, uint32_t) {
            if (ops.pq2pl) eval_panel_range_batched(ops, packed_w, act, out, cols, rows, gb, ge);
            else           eval_panel_range_m1(ops, packed_w, act, out, cols, rows, gb, ge);
        };
        if (total_groups >= 256) {
            const uint64_t p_ch = (total_groups >= 4096) ? 32 : 16;
            const uint64_t e_ch = (total_groups >= 4096) ? 16 : 4;
            const uint64_t e_cut = (total_groups >= 4096) ? 128 : 32;
            pool.parallel_for_dynamic(total_groups, p_ch, gemv_work, pool.decode_ecores(), e_ch, e_cut);
        } else {
            pool.parallel_for_range(total_groups, 1, gemv_work);
        }
        return;
    }

    if (M >= 16 || ops.pq2pl) {
        pool.parallel_for_dynamic(total_groups, 8, [&](uint64_t gb, uint64_t ge, uint32_t) {
            eval_panel_range_batched(ops, packed_w, act, out, cols, rows, gb, ge);
        }, M >= 16 || pool.decode_ecores(), 2, 48);
    } else {
        pool.parallel_for_range(total_groups, 1, [&](uint64_t gb, uint64_t ge, uint32_t) {
            eval_panel_range_batched(ops, packed_w, act, out, cols, rows, gb, ge);
        });
    }
}

void dispatch_rowpanel8_multi(const RowPanel8Ops& ops, ComputePool& pool,
                             const Q8MatmulTarget* targets, size_t n_targets,
                             const Q8ActBatch& act, size_t cols) {
    if (n_targets == 0 || act.n_tokens == 0) return;
    if (n_targets == 1) {
        dispatch_rowpanel8_matmul(ops, pool, targets[0].packed_w, act, targets[0].out, cols, targets[0].rows);
        return;
    }
    if (ops.pq2pl) ensure_pq2_rl(ops, pool, act);
    else if (ops.elem_per_kb == 128) ensure_pq2_perm(pool, act);
    uint64_t prefix[16]{};
    uint64_t total_groups = 0;
    for (size_t i = 0; i < n_targets && i < 16; ++i) {
        prefix[i] = total_groups;
        total_groups += (targets[i].rows + 7) / 8;
    }

    auto dispatch = [&](uint64_t gb, uint64_t ge, uint32_t) {
        for (size_t i = 0; i < n_targets && i < 16; ++i) {
            const uint64_t g_cnt = (targets[i].rows + 7) / 8;
            const uint64_t lo = prefix[i];
            const uint64_t hi = lo + g_cnt;
            const uint64_t cb = (std::max)(gb, lo);
            const uint64_t ce = (std::min)(ge, hi);
            if (cb < ce) {
                if (act.n_tokens == 1 && !ops.pq2pl && (ops.gemv_panel8_multi || ops.gemv_panel8)) {
                    eval_panel_range_m1(ops, targets[i].packed_w, act, targets[i].out, cols, targets[i].rows, cb - lo, ce - lo);
                } else {
                    eval_panel_range_batched(ops, targets[i].packed_w, act, targets[i].out, cols, targets[i].rows, cb - lo, ce - lo);
                }
            }
        }
    };

    if (act.n_tokens >= 16 || (ops.pq2pl && act.n_tokens > 1)) {
        pool.parallel_for_dynamic(total_groups, 8, dispatch, act.n_tokens >= 16 || pool.decode_ecores(), 2, 48);
    } else if (act.n_tokens == 1 && total_groups >= 64) {
        pool.parallel_for_dynamic(total_groups, 16, dispatch, pool.decode_ecores(), 4, 32);
    } else {
        pool.parallel_for_range(total_groups, 1, dispatch);
    }
}

void dispatch_ffn_swiglu(const RowPanel8Ops& ops, ComputePool& pool,
                         const uint8_t* packed_gate, const uint8_t* packed_up,
                         const Q8ActBatch& act, float* out, size_t cols, size_t rows) {
    const size_t w_n_kb = cols / ops.elem_per_kb;
    const size_t x_n_kb = act.n_kb;
    const size_t panel_bytes = w_n_kb * ops.kb_bytes_8;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t total_groups = full_panels + (tail_rows > 0 ? 1 : 0);
    const size_t M = act.n_tokens;
    if (M == 0 || total_groups == 0) return;
    if (ops.pq2pl) ensure_pq2_rl(ops, pool, act);
    else if (ops.elem_per_kb == 128) ensure_pq2_perm(pool, act);
    const int8_t* fast_qs = (ops.elem_per_kb == 128) ? act.qs_pq2.data() : act.qs.data();

    if (M == 1 && !ops.pq2pl) {
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one  = _mm256_set1_ps(1.0f);
        auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
            const float*   x_dx = act.dx.data();
            const int32_t* x_s  = act.xsum128.data();
            const uint64_t full_end = (std::min)(ge, static_cast<uint64_t>(full_panels));
            constexpr uint64_t kStrip = 16;
            alignas(32) float gbuf[kStrip * 8]{};
            alignas(32) float ubuf[kStrip * 8]{};
            for (uint64_t g0 = gb; g0 < full_end; g0 += kStrip) {
                const uint64_t cnt = (std::min)(full_end - g0, kStrip);
                if (ops.gemv_panel8_multi) {
                    ops.gemv_panel8_multi(packed_gate + g0 * panel_bytes, fast_qs, x_dx, x_s,
                                          gbuf, w_n_kb, static_cast<size_t>(cnt));
                    ops.gemv_panel8_multi(packed_up   + g0 * panel_bytes, fast_qs, x_dx, x_s,
                                          ubuf, w_n_kb, static_cast<size_t>(cnt));
                } else if (ops.gemv_panel8) {
                    for (uint64_t i = 0; i < cnt; ++i) {
                        ops.gemv_panel8(packed_gate + (g0 + i) * panel_bytes, fast_qs, x_dx, x_s, gbuf + i * 8, w_n_kb);
                        ops.gemv_panel8(packed_up   + (g0 + i) * panel_bytes, fast_qs, x_dx, x_s, ubuf + i * 8, w_n_kb);
                    }
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) {
                        ops.tail_fn(packed_gate + (g0 + i) * panel_bytes, 8, w_n_kb, act.qs.data(), x_dx, x_s, gbuf + i * 8);
                        ops.tail_fn(packed_up   + (g0 + i) * panel_bytes, 8, w_n_kb, act.qs.data(), x_dx, x_s, ubuf + i * 8);
                    }
                }
                for (uint64_t i = 0; i < cnt; ++i) {
                    __m256 vg = _mm256_load_ps(gbuf + i * 8);
                    __m256 vu = _mm256_load_ps(ubuf + i * 8);
                    __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                    _mm256_storeu_ps(out + (g0 + i) * 8, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                }
            }
            if (full_end < ge) {
                ops.tail_fn(packed_gate + full_end * panel_bytes, tail_rows, w_n_kb, act.qs.data(), x_dx, x_s, gbuf);
                ops.tail_fn(packed_up   + full_end * panel_bytes, tail_rows, w_n_kb, act.qs.data(), x_dx, x_s, ubuf);
                for (size_t i = 0; i < tail_rows; ++i) {
                    float gv = gbuf[i];
                    out[full_end * 8 + i] = (gv / (1.0f + std::exp(-gv))) * ubuf[i];
                }
            }
        };
        if (total_groups >= 256) {
            pool.parallel_for_dynamic(total_groups, 16, work, true, 4, 32);
        } else {
            pool.parallel_for_range(total_groups, 1, work);
        }
        return;
    }

    const bool use_u8_ktile = (ops.unpack_pq2_kblk != nullptr && ops.gemm_u8_tile4x3 != nullptr && M >= 6);
    static constexpr size_t kMaxTBlk = kPq2U8TBlk;
    const size_t t_blk = (ops.pq2pl && ops.rl_nt_max > 0)
        ? (std::min)(M, (kMaxTBlk / ops.rl_nt_max) * ops.rl_nt_max)
        : (use_u8_ktile
            ? (std::min)(kMaxTBlk, M)
            : (std::min)(size_t(63), (std::max)(size_t(3), ((640 * 1024) / cols / 3) * 3)));
    const size_t qs_stride = cols;
    const size_t dx_stride = x_n_kb * sizeof(float);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    auto ffn_dispatch = [&](uint64_t gb, uint64_t ge, uint32_t) {
        alignas(32) uint8_t w_u8[kPq2U8KBlk * 1024];
        alignas(32) float g_tile[kMaxTBlk * 8]{};
        alignas(32) float u_tile[kMaxTBlk * 8]{};
        for (uint64_t g = gb; g < ge; ++g) {
            const uint8_t* wgp = packed_gate + g * panel_bytes;
            const uint8_t* wup = packed_up   + g * panel_bytes;
            const size_t lanes = (g < full_panels) ? 8 : tail_rows;
            for (size_t tb = 0; tb < M; tb += t_blk) {
                const size_t te = (std::min)(M, tb + t_blk);
                const size_t tn = te - tb;
                const size_t n_tri = tn / 3;
                const size_t t_rem_start = n_tri * 3;
                if (g < full_panels && ops.pq2pl) {
                    pq2_rowlane_panel(ops, wgp, w_n_kb, act, tb, te, g_tile, 8);
                    pq2_rowlane_panel(ops, wup, w_n_kb, act, tb, te, u_tile, 8);
                    for (size_t i = 0; i < tn; ++i) {
                        __m256 vg = _mm256_load_ps(g_tile + i * 8);
                        __m256 vu = _mm256_load_ps(u_tile + i * 8);
                        __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                        _mm256_storeu_ps(out + (tb + i) * rows + g * 8, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                    }
                } else if (g < full_panels && use_u8_ktile && n_tri >= 2) {
                    for (size_t kb0 = 0; kb0 < w_n_kb; kb0 += kPq2U8KBlk) {
                        const size_t cnt_kb = (std::min)(kPq2U8KBlk, w_n_kb - kb0);
                        uint8_t* u8_h0 = w_u8;
                        uint8_t* u8_h1 = w_u8 + cnt_kb * 512;

                        const uint8_t* wg_sub = wgp + kb0 * ops.kb_bytes_8;
                        ops.unpack_pq2_kblk(wg_sub, u8_h0, u8_h1, cnt_kb);
                        eval_pq2_u8_pair(ops, wg_sub, u8_h0, u8_h1, act, fast_qs, tb, kb0, cnt_kb, n_tri, cols, g_tile);

                        const uint8_t* wu_sub = wup + kb0 * ops.kb_bytes_8;
                        ops.unpack_pq2_kblk(wu_sub, u8_h0, u8_h1, cnt_kb);
                        eval_pq2_u8_pair(ops, wu_sub, u8_h0, u8_h1, act, fast_qs, tb, kb0, cnt_kb, n_tri, cols, u_tile);
                    }
                    for (size_t ti = t_rem_start; ti < tn; ++ti) {
                        const size_t t = tb + ti;
                        ops.gemv_panel8(wgp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                        act.xsum128.data() + t * x_n_kb, g_tile + ti * 8, w_n_kb);
                        ops.gemv_panel8(wup, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                        act.xsum128.data() + t * x_n_kb, u_tile + ti * 8, w_n_kb);
                    }
                    for (size_t i = 0; i < tn; ++i) {
                        __m256 vg = _mm256_load_ps(g_tile + i * 8);
                        __m256 vu = _mm256_load_ps(u_tile + i * 8);
                        __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                        _mm256_storeu_ps(out + (tb + i) * rows + g * 8, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                    }
                } else if (g < full_panels && ops.gemm_tile4x3) {
                    if (n_tri > 0) {
                        GemmBatchArgs ga0{wgp, fast_qs + tb * cols, act.dx.data() + tb * x_n_kb,
                                          act.xsum128.data() + tb * x_n_kb, g_tile,
                                          w_n_kb, 0, n_tri, qs_stride, dx_stride, 8 * sizeof(float)};
                        ops.gemm_tile4x3(&ga0);
                        GemmBatchArgs ga1 = ga0; ga1.out += 4; ga1.half_idx = 1; ops.gemm_tile4x3(&ga1);

                        GemmBatchArgs ua0 = ga0; ua0.w_panel = wup; ua0.out = u_tile; ops.gemm_tile4x3(&ua0);
                        GemmBatchArgs ua1 = ua0; ua1.out += 4; ua1.half_idx = 1; ops.gemm_tile4x3(&ua1);
                    }
                    for (size_t ti = t_rem_start; ti < tn; ++ti) {
                        const size_t t = tb + ti;
                        ops.gemv_panel8(wgp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                        act.xsum128.data() + t * x_n_kb, g_tile + ti * 8, w_n_kb);
                        ops.gemv_panel8(wup, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                        act.xsum128.data() + t * x_n_kb, u_tile + ti * 8, w_n_kb);
                    }
                    for (size_t i = 0; i < tn; ++i) {
                        __m256 vg = _mm256_load_ps(g_tile + i * 8);
                        __m256 vu = _mm256_load_ps(u_tile + i * 8);
                        __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                        _mm256_storeu_ps(out + (tb + i) * rows + g * 8, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                    }
                } else {
                    for (size_t i = 0; i < tn; ++i) {
                        const size_t t = tb + i;
                        if (g < full_panels && ops.gemv_panel8) {
                            ops.gemv_panel8(wgp, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                            act.xsum128.data() + t * x_n_kb, g_tile + i * 8, w_n_kb);
                            ops.gemv_panel8(wup, fast_qs + t * cols, act.dx.data() + t * x_n_kb,
                                            act.xsum128.data() + t * x_n_kb, u_tile + i * 8, w_n_kb);
                        } else {
                            ops.tail_fn(wgp, lanes, w_n_kb, act.qs.data() + t * cols,
                                        act.dx.data() + t * x_n_kb, act.xsum128.data() + t * x_n_kb, g_tile + i * 8);
                            ops.tail_fn(wup, lanes, w_n_kb, act.qs.data() + t * cols,
                                        act.dx.data() + t * x_n_kb, act.xsum128.data() + t * x_n_kb, u_tile + i * 8);
                        }
                        for (size_t l = 0; l < lanes; ++l) {
                            float gv = g_tile[i * 8 + l];
                            out[t * rows + g * 8 + l] = (gv / (1.0f + std::exp(-gv))) * u_tile[i * 8 + l];
                        }
                    }
                }
            }
        }
    };
    if (M >= 16 || ops.pq2pl) {
        pool.parallel_for_dynamic(total_groups, 4, ffn_dispatch, M >= 16 || pool.decode_ecores(), 2, 48);
    } else {
        pool.parallel_for_range(total_groups, 1, ffn_dispatch);
    }
}

} // namespace

void matmul_q8_0_packed(const JitKernels& jk, ComputePool& pool,
                        const uint8_t* packed_w, const Q8ActBatch& act,
                        float* out, size_t cols, size_t rows) {
    dispatch_rowpanel8_matmul(ops_q8_0(jk), pool, packed_w, act, out, cols, rows);
}

void matmul_q8_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                              const Q8MatmulTarget* targets, size_t n_targets,
                              const Q8ActBatch& act, size_t cols) {
    dispatch_rowpanel8_multi(ops_q8_0(jk), pool, targets, n_targets, act, cols);
}

void matmul_q4_0_packed(const JitKernels& jk, ComputePool& pool,
                        const uint8_t* packed_w, const Q8ActBatch& act,
                        float* out, size_t cols, size_t rows) {
    dispatch_rowpanel8_matmul(ops_q4_0(jk), pool, packed_w, act, out, cols, rows);
}

void matmul_q4_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                              const Q8MatmulTarget* targets, size_t n_targets,
                              const Q8ActBatch& act, size_t cols) {
    dispatch_rowpanel8_multi(ops_q4_0(jk), pool, targets, n_targets, act, cols);
}

void matmul_pq2_0_packed(const JitKernels& jk, ComputePool& pool,
                         const uint8_t* packed_w, const Q8ActBatch& act,
                         float* out, size_t cols, size_t rows) {
    dispatch_rowpanel8_matmul(ops_pq2_0(jk), pool, packed_w, act, out, cols, rows);
}

void matmul_pq2_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                               const Q8MatmulTarget* targets, size_t n_targets,
                               const Q8ActBatch& act, size_t cols) {
    dispatch_rowpanel8_multi(ops_pq2_0(jk), pool, targets, n_targets, act, cols);
}

void ensure_nvfp4_rl_layout(ComputePool& pool, const Q8ActBatch& act, size_t nt) {
    if (act.nv_rl_valid && act.nv_rl_nt == nt) return;
    const size_t M = act.n_tokens, K = act.k;
    const size_t n_kb = K / 64;
    const size_t n_sub = n_kb * 4;
    act.nv_qs_rl.resize(M * K);
    act.nv_dx_rl.resize(M * n_sub);
    act.nv_xs_rl.resize(M * n_sub);
    const size_t n_tiles = (M + nt - 1) / nt;
    const __m128i ones16 = _mm_set1_epi16(1);
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t T = b; T < e; ++T) {
            const size_t t0 = static_cast<size_t>(T) * nt;
            const size_t n = (std::min)(nt, M - t0);
            int8_t*  q = act.nv_qs_rl.data() + t0 * K;
            float*   d = act.nv_dx_rl.data() + t0 * n_sub;
            int32_t* x = act.nv_xs_rl.data() + t0 * n_sub;
            for (size_t sb = 0; sb < n_sub; ++sb) {
                const size_t kb32 = sb >> 1;
                const size_t col_off = sb * 16;
                for (size_t t = 0; t < n; ++t) {
                    const int8_t* src = act.qs.data() + (t0 + t) * K + col_off;
                    __m128i vq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(q + (sb * n + t) * 16), vq);
                    __m128i lo = _mm_cvtepi8_epi16(vq);
                    __m128i hi = _mm_cvtepi8_epi16(_mm_srli_si128(vq, 8));
                    __m128i s16 = _mm_add_epi16(lo, hi);
                    __m128i s32 = _mm_madd_epi16(s16, ones16);
                    __m128i s64 = _mm_hadd_epi32(s32, s32);
                    s64 = _mm_hadd_epi32(s64, s64);
                    const int32_t sum = _mm_cvtsi128_si32(s64);
                    x[sb * n + t] = -12 * sum;
                    d[sb * n + t] = act.dx[(t0 + t) * act.n_kb + kb32];
                }
            }
        }
    };
    if (n_tiles >= 4 && pool.num_threads() > 1) pool.parallel_for_range(n_tiles, 1, work);
    else work(0, n_tiles, 0);
    act.nv_rl_nt = nt;
    act.nv_rl_valid = true;
}

void rmsnorm_quantize_q8_f32_avx2(ComputePool& pool, const float* x, const float* w, Q8ActBatch& out,
                                  size_t n_tokens, size_t k, float eps) {
    out.resize(n_tokens, k);
    if (n_tokens == 0) return;
    if (n_tokens == 1 || pool.num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) {
            rmsnorm_quantize_token_q8(x + t * k, w, k, eps,
                                      out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
        return;
    }
    auto rms_fn = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            rmsnorm_quantize_token_q8(x + t * k, w, k, eps,
                                      out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
    };
    if (n_tokens >= 16) {
        pool.parallel_for_dynamic(n_tokens, 8, rms_fn, true);
    } else {
        pool.parallel_for_range(n_tokens, 1, rms_fn);
    }
}

void add_rmsnorm_quantize_q8_f32_avx2(ComputePool& pool, float* dst, const float* add_src, const float* w,
                                      Q8ActBatch& out, size_t n_tokens, size_t k, float eps) {
    out.resize(n_tokens, k);
    if (n_tokens == 0) return;
    if (n_tokens == 1 || pool.num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) {
            add_rmsnorm_quantize_token_q8(dst + t * k, add_src + t * k, w, k, eps,
                                          out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
        return;
    }
    auto fn = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            add_rmsnorm_quantize_token_q8(dst + t * k, add_src + t * k, w, k, eps,
                                          out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
    };
    if (n_tokens >= 16) {
        pool.parallel_for_dynamic(n_tokens, 8, fn, true);
    } else {
        pool.parallel_for_range(n_tokens, 1, fn);
    }
}

void ffn_swiglu_q8_0_packed_to_q8(const JitKernels& jk, ComputePool& pool,
                                  const uint8_t* packed_gate, const uint8_t* packed_up,
                                  const Q8ActBatch& act_in, Q8ActBatch& act_out,
                                  size_t cols, size_t rows) {
    act_out.resize(1, rows);
    const size_t n_kb = cols / 32;
    const size_t panel_bytes = n_kb * 8 * 34;
    const size_t full_panels = rows / 8;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);

    auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
        const int8_t*  x_qs = act_in.qs.data();
        const float*   x_dx = act_in.dx.data();
        const int32_t* x_s  = act_in.xsum128.data();
        constexpr uint64_t kMaxBlkPanels = 128; // 128 * 8 = 1024 floats = 4 KiB stack per array (fits L1!)
        alignas(32) float gbuf[kMaxBlkPanels * 8];
        alignas(32) float ubuf[kMaxBlkPanels * 8];

        for (uint64_t b0 = gb; b0 < ge; b0 += kMaxBlkPanels) {
            const uint64_t cnt = (std::min)(ge - b0, kMaxBlkPanels);
            if (jk.gemv_panel8_multi) {
                jk.gemv_panel8_multi(packed_gate + b0 * panel_bytes, x_qs, x_dx, x_s, gbuf, n_kb, static_cast<size_t>(cnt));
                jk.gemv_panel8_multi(packed_up   + b0 * panel_bytes, x_qs, x_dx, x_s, ubuf, n_kb, static_cast<size_t>(cnt));
            } else {
                for (uint64_t j = 0; j < cnt; ++j) {
                    const uint8_t* wgp = packed_gate + (b0 + j) * panel_bytes;
                    const uint8_t* wup = packed_up   + (b0 + j) * panel_bytes;
                    if (jk.gemv_panel8) {
                        jk.gemv_panel8(wgp, x_qs, x_dx, x_s, gbuf + j * 8, n_kb);
                        jk.gemv_panel8(wup, x_qs, x_dx, x_s, ubuf + j * 8, n_kb);
                    } else {
                        gemv_q8_0_tail_lanes(wgp, 8, n_kb, x_qs, x_dx, x_s, gbuf + j * 8);
                        gemv_q8_0_tail_lanes(wup, 8, n_kb, x_qs, x_dx, x_s, ubuf + j * 8);
                    }
                }
            }
            for (uint64_t j = 0; j < cnt; j += 4) {
                __m256 out_v[4];
                for (size_t k = 0; k < 4; ++k) {
                    __m256 vg = _mm256_load_ps(gbuf + (j + k) * 8);
                    __m256 vu = _mm256_load_ps(ubuf + (j + k) * 8);
                    __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                    out_v[k] = _mm256_mul_ps(_mm256_div_ps(vg, denom), vu);
                }
                const size_t kb = static_cast<size_t>((b0 + j) / 4);
                quantize_block32_regs(out_v[0], out_v[1], out_v[2], out_v[3],
                                      act_out.qs.data() + kb * 32,
                                      act_out.dx.data() + kb,
                                      act_out.xsum128.data() + kb);
            }
        }
    };
    if (full_panels >= 64) {
        pool.parallel_for_dynamic(full_panels, 16, work, pool.decode_ecores(), 4, 32);
    } else {
        pool.parallel_for_range(full_panels, 4, work);
    }
}

void ffn_swiglu_q8_0_packed(const JitKernels& jk, ComputePool& pool,
                            const uint8_t* packed_gate, const uint8_t* packed_up,
                            const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                            float* /*scratch_gate_up*/) {
    dispatch_ffn_swiglu(ops_q8_0(jk), pool, packed_gate, packed_up, act, out, cols, rows);
}

void ffn_swiglu_q4_0_packed(const JitKernels& jk, ComputePool& pool,
                            const uint8_t* packed_gate, const uint8_t* packed_up,
                            const Q8ActBatch& act, float* out, size_t cols, size_t rows) {
    dispatch_ffn_swiglu(ops_q4_0(jk), pool, packed_gate, packed_up, act, out, cols, rows);
}

void ffn_swiglu_pq2_0_packed(const JitKernels& jk, ComputePool& pool,
                             const uint8_t* packed_gate, const uint8_t* packed_up,
                             const Q8ActBatch& act, float* out, size_t cols, size_t rows) {
    dispatch_ffn_swiglu(ops_pq2_0(jk), pool, packed_gate, packed_up, act, out, cols, rows);
}

void rmsnorm_f32_avx2(const float* x, const float* w, float* y, size_t n, float eps) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    double ss = static_cast<double>(hsum256_ps(vss));
    for (; i < n; ++i) {
        double v = x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void rmsnorm_batch_f32(ComputePool& pool, const float* x, const float* w, float* y,
                       size_t n_tokens, size_t n, float eps) {
    if (n_tokens <= 1) {
        if (n_tokens == 1) rmsnorm_f32_avx2(x, w, y, n, eps);
        return;
    }
    pool.parallel_for_range(n_tokens, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            rmsnorm_f32_avx2(x + t * n, w, y + t * n, n, eps);
        }
    });
}

void rope_neox_f32_avx2(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim,
                        uint32_t pos, float freq_base) {
    rope_neox_f32_ref(qk, n_heads, head_dim, rotary_dim, pos, freq_base);
}

// Reduces 4 __m256 vectors horizontally in exact bit-identical order to hsum256_ps.
inline __m128 hsum4_256_exact(__m256 d0, __m256 d1, __m256 d2, __m256 d3) {
    __m128 p0 = _mm_add_ps(_mm256_castps256_ps128(d0), _mm256_extractf128_ps(d0, 1));
    __m128 p1 = _mm_add_ps(_mm256_castps256_ps128(d1), _mm256_extractf128_ps(d1, 1));
    __m128 p2 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));
    __m128 p3 = _mm_add_ps(_mm256_castps256_ps128(d3), _mm256_extractf128_ps(d3, 1));
    __m128 lo01 = _mm_shuffle_ps(p0, p1, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 hi01 = _mm_shuffle_ps(p0, p1, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 s01  = _mm_add_ps(lo01, hi01);
    __m128 lo23 = _mm_shuffle_ps(p2, p3, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 hi23 = _mm_shuffle_ps(p2, p3, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 s23  = _mm_add_ps(lo23, hi23);
    __m128 a = _mm_shuffle_ps(s01, s23, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 b = _mm_shuffle_ps(s01, s23, _MM_SHUFFLE(3, 1, 3, 1));
    return _mm_add_ps(a, b);
}

namespace {

void attn_decode_gqa2_fast(ComputePool& pool, const float* q,
                           const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                           float* out, size_t n_kv_heads, size_t head_dim,
                           size_t max_seq, size_t seq_len, float scale,
                           Q8ActBatch* q8_out) {
    constexpr size_t kChunk = 256;
    const size_t n_chunks = (seq_len + kChunk - 1) / kChunk;
    const bool direct_q8 = (q8_out != nullptr && (head_dim % 32) == 0);
    if (direct_q8) {
        q8_out->pq2_valid = false;
        q8_out->rl_valid = false;
        q8_out->kq_rl_valid = false;
        q8_out->nv_rl_valid = false;
    }

    pool.parallel_for_range(n_kv_heads, 1, [&](uint64_t kb_h, uint64_t ke_h, uint32_t) {
        alignas(32) float scores[2 * kChunk];

        if (n_chunks == 1) {
            for (uint64_t kvh = kb_h; kvh < ke_h; ++kvh) {
                const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
                const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;
                const float* q0 = q + (kvh * 2 + 0) * head_dim;
                const float* q1 = q + (kvh * 2 + 1) * head_dim;
                float* s0 = scores;
                float* s1 = scores + kChunk;
                float m0 = -INFINITY, m1 = -INFINITY;

                for (size_t t = 0; t < seq_len; ++t) {
                    if (t + 4 < seq_len) {
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim + 32), _MM_HINT_T0);
                    }
                    const uint16_t* kt = kc + t * head_dim;
                    __m256 d0 = _mm256_setzero_ps();
                    __m256 d1 = _mm256_setzero_ps();
                    for (size_t d = 0; d < head_dim; d += 8) {
                        __m256 vk = load_bf16_to_f32(kt + d);
                        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                        d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                    }
                    const float v0 = hsum256_ps(d0) * scale;
                    const float v1 = hsum256_ps(d1) * scale;
                    s0[t] = v0;
                    s1[t] = v1;
                    if (v0 > m0) m0 = v0;
                    if (v1 > m1) m1 = v1;
                }

                auto softmax_row = [&](float* srow, float mval) -> float {
                    const __m256 vcm = _mm256_set1_ps(mval);
                    __m256 vsum = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= seq_len; i += 8) {
                        __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                        _mm256_storeu_ps(srow + i, vw);
                        vsum = _mm256_add_ps(vsum, vw);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; i < seq_len; ++i) {
                        const float w = std::exp(srow[i] - mval);
                        srow[i] = w;
                        sum += w;
                    }
                    return sum > 0.0f ? (1.0f / sum) : 0.0f;
                };

                const __m256 vinv0 = _mm256_set1_ps(softmax_row(s0, m0));
                const __m256 vinv1 = _mm256_set1_ps(softmax_row(s1, m1));
                float* qo0 = out + (kvh * 2 + 0) * head_dim;
                float* qo1 = out + (kvh * 2 + 1) * head_dim;

                size_t d = 0;
                for (; d + 32 <= head_dim; d += 32) {
                    __m256 o0_0 = _mm256_setzero_ps(), o0_1 = _mm256_setzero_ps(), o0_2 = _mm256_setzero_ps(), o0_3 = _mm256_setzero_ps();
                    __m256 o1_0 = _mm256_setzero_ps(), o1_1 = _mm256_setzero_ps(), o1_2 = _mm256_setzero_ps(), o1_3 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + d;
                    for (size_t ti = 0; ti < seq_len; ++ti) {
                        if (ti + 4 < seq_len) {
                            _mm_prefetch(reinterpret_cast<const char*>(vp + (ti + 4) * head_dim), _MM_HINT_T0);
                        }
                        const uint16_t* vr = vp + ti * head_dim;
                        const __m256 w0 = _mm256_set1_ps(s0[ti]);
                        const __m256 w1 = _mm256_set1_ps(s1[ti]);
                        __m256 v0 = load_bf16_to_f32(vr + 0);
                        __m256 v1 = load_bf16_to_f32(vr + 8);
                        __m256 v2 = load_bf16_to_f32(vr + 16);
                        __m256 v3 = load_bf16_to_f32(vr + 24);
                        o0_0 = _mm256_fmadd_ps(v0, w0, o0_0); o1_0 = _mm256_fmadd_ps(v0, w1, o1_0);
                        o0_1 = _mm256_fmadd_ps(v1, w0, o0_1); o1_1 = _mm256_fmadd_ps(v1, w1, o1_1);
                        o0_2 = _mm256_fmadd_ps(v2, w0, o0_2); o1_2 = _mm256_fmadd_ps(v2, w1, o1_2);
                        o0_3 = _mm256_fmadd_ps(v3, w0, o0_3); o1_3 = _mm256_fmadd_ps(v3, w1, o1_3);
                    }
                    if (direct_q8) {
                        const size_t kb0 = ((kvh * 2 + 0) * head_dim + d) / 32;
                        const size_t kb1 = ((kvh * 2 + 1) * head_dim + d) / 32;
                        quantize_block32_regs(_mm256_mul_ps(o0_0, vinv0), _mm256_mul_ps(o0_1, vinv0),
                                              _mm256_mul_ps(o0_2, vinv0), _mm256_mul_ps(o0_3, vinv0),
                                              q8_out->qs.data() + kb0 * 32, q8_out->dx.data() + kb0, q8_out->xsum128.data() + kb0);
                        quantize_block32_regs(_mm256_mul_ps(o1_0, vinv1), _mm256_mul_ps(o1_1, vinv1),
                                              _mm256_mul_ps(o1_2, vinv1), _mm256_mul_ps(o1_3, vinv1),
                                              q8_out->qs.data() + kb1 * 32, q8_out->dx.data() + kb1, q8_out->xsum128.data() + kb1);
                    } else {
                        _mm256_storeu_ps(qo0 + d + 0,  _mm256_mul_ps(o0_0, vinv0));
                        _mm256_storeu_ps(qo0 + d + 8,  _mm256_mul_ps(o0_1, vinv0));
                        _mm256_storeu_ps(qo0 + d + 16, _mm256_mul_ps(o0_2, vinv0));
                        _mm256_storeu_ps(qo0 + d + 24, _mm256_mul_ps(o0_3, vinv0));
                        _mm256_storeu_ps(qo1 + d + 0,  _mm256_mul_ps(o1_0, vinv1));
                        _mm256_storeu_ps(qo1 + d + 8,  _mm256_mul_ps(o1_1, vinv1));
                        _mm256_storeu_ps(qo1 + d + 16, _mm256_mul_ps(o1_2, vinv1));
                        _mm256_storeu_ps(qo1 + d + 24, _mm256_mul_ps(o1_3, vinv1));
                    }
                }
                for (; d < head_dim; d += 8) {
                    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + d;
                    for (size_t ti = 0; ti < seq_len; ++ti) {
                        __m256 vv = load_bf16_to_f32(vp + ti * head_dim);
                        o0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s0[ti]), o0);
                        o1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s1[ti]), o1);
                    }
                    _mm256_storeu_ps(qo0 + d, _mm256_mul_ps(o0, vinv0));
                    _mm256_storeu_ps(qo1 + d, _mm256_mul_ps(o1, vinv1));
                }
            }
            return;
        }

        alignas(32) float acc_o[2 * 256];
        for (uint64_t kvh = kb_h; kvh < ke_h; ++kvh) {
            const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
            const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;
            const float* q0 = q + (kvh * 2 + 0) * head_dim;
            const float* q1 = q + (kvh * 2 + 1) * head_dim;
            float am0 = -INFINITY, am1 = -INFINITY, ad0 = 0.0f, ad1 = 0.0f;

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t t0 = c * kChunk;
                const size_t t1 = (std::min)(seq_len, t0 + kChunk);
                const size_t clen = t1 - t0;
                float* s0 = scores;
                float* s1 = scores + kChunk;
                float m0 = -INFINITY, m1 = -INFINITY;

                for (size_t t = t0; t < t1; ++t) {
                    if (t + 4 < t1) {
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim), _MM_HINT_T0);
                    }
                    const uint16_t* kt = kc + t * head_dim;
                    __m256 d0 = _mm256_setzero_ps();
                    __m256 d1 = _mm256_setzero_ps();
                    for (size_t d = 0; d < head_dim; d += 8) {
                        __m256 vk = load_bf16_to_f32(kt + d);
                        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                        d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                    }
                    const float v0 = hsum256_ps(d0) * scale;
                    const float v1 = hsum256_ps(d1) * scale;
                    const size_t ti = t - t0;
                    s0[ti] = v0; s1[ti] = v1;
                    if (v0 > m0) m0 = v0;
                    if (v1 > m1) m1 = v1;
                }

                auto exp_sum = [&](float* srow, float mval) -> float {
                    const __m256 vcm = _mm256_set1_ps(mval);
                    __m256 vsum = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= clen; i += 8) {
                        __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                        _mm256_storeu_ps(srow + i, vw);
                        vsum = _mm256_add_ps(vsum, vw);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; i < clen; ++i) {
                        const float w = std::exp(srow[i] - mval);
                        srow[i] = w;
                        sum += w;
                    }
                    return sum;
                };
                const float cd0 = exp_sum(s0, m0);
                const float cd1 = exp_sum(s1, m1);

                float a0 = 0.0f, b0 = 1.0f, a1 = 0.0f, b1 = 1.0f;
                if (c == 0) {
                    am0 = m0; ad0 = cd0; am1 = m1; ad1 = cd1;
                } else {
                    const float nm0 = (std::max)(am0, m0);
                    a0 = std::exp(am0 - nm0); b0 = std::exp(m0 - nm0);
                    ad0 = ad0 * a0 + cd0 * b0; am0 = nm0;
                    const float nm1 = (std::max)(am1, m1);
                    a1 = std::exp(am1 - nm1); b1 = std::exp(m1 - nm1);
                    ad1 = ad1 * a1 + cd1 * b1; am1 = nm1;
                }
                const __m256 va0 = _mm256_set1_ps(a0), vb0 = _mm256_set1_ps(b0);
                const __m256 va1 = _mm256_set1_ps(a1), vb1 = _mm256_set1_ps(b1);
                float* ao0 = acc_o;
                float* ao1 = acc_o + head_dim;
                size_t d = 0;
                for (; d + 32 <= head_dim; d += 32) {
                    __m256 o0_0 = _mm256_setzero_ps(), o0_1 = _mm256_setzero_ps(), o0_2 = _mm256_setzero_ps(), o0_3 = _mm256_setzero_ps();
                    __m256 o1_0 = _mm256_setzero_ps(), o1_1 = _mm256_setzero_ps(), o1_2 = _mm256_setzero_ps(), o1_3 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + t0 * head_dim + d;
                    for (size_t ti = 0; ti < clen; ++ti) {
                        const uint16_t* vr = vp + ti * head_dim;
                        const __m256 w0 = _mm256_set1_ps(s0[ti]);
                        const __m256 w1 = _mm256_set1_ps(s1[ti]);
                        __m256 v0 = load_bf16_to_f32(vr + 0);
                        __m256 v1 = load_bf16_to_f32(vr + 8);
                        __m256 v2 = load_bf16_to_f32(vr + 16);
                        __m256 v3 = load_bf16_to_f32(vr + 24);
                        o0_0 = _mm256_fmadd_ps(v0, w0, o0_0); o1_0 = _mm256_fmadd_ps(v0, w1, o1_0);
                        o0_1 = _mm256_fmadd_ps(v1, w0, o0_1); o1_1 = _mm256_fmadd_ps(v1, w1, o1_1);
                        o0_2 = _mm256_fmadd_ps(v2, w0, o0_2); o1_2 = _mm256_fmadd_ps(v2, w1, o1_2);
                        o0_3 = _mm256_fmadd_ps(v3, w0, o0_3); o1_3 = _mm256_fmadd_ps(v3, w1, o1_3);
                    }
                    if (c == 0) {
                        _mm256_storeu_ps(ao0 + d + 0,  o0_0); _mm256_storeu_ps(ao0 + d + 8,  o0_1);
                        _mm256_storeu_ps(ao0 + d + 16, o0_2); _mm256_storeu_ps(ao0 + d + 24, o0_3);
                        _mm256_storeu_ps(ao1 + d + 0,  o1_0); _mm256_storeu_ps(ao1 + d + 8,  o1_1);
                        _mm256_storeu_ps(ao1 + d + 16, o1_2); _mm256_storeu_ps(ao1 + d + 24, o1_3);
                    } else {
                        auto mrg = [&](float* dst, __m256 o, __m256 va, __m256 vb, size_t off) {
                            _mm256_storeu_ps(dst + off, _mm256_fmadd_ps(o, vb, _mm256_mul_ps(_mm256_loadu_ps(dst + off), va)));
                        };
                        mrg(ao0, o0_0, va0, vb0, d + 0);  mrg(ao0, o0_1, va0, vb0, d + 8);
                        mrg(ao0, o0_2, va0, vb0, d + 16); mrg(ao0, o0_3, va0, vb0, d + 24);
                        mrg(ao1, o1_0, va1, vb1, d + 0);  mrg(ao1, o1_1, va1, vb1, d + 8);
                        mrg(ao1, o1_2, va1, vb1, d + 16); mrg(ao1, o1_3, va1, vb1, d + 24);
                    }
                }
                for (; d < head_dim; d += 8) {
                    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + t0 * head_dim + d;
                    for (size_t ti = 0; ti < clen; ++ti) {
                        __m256 vv = load_bf16_to_f32(vp + ti * head_dim);
                        o0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s0[ti]), o0);
                        o1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s1[ti]), o1);
                    }
                    if (c == 0) {
                        _mm256_storeu_ps(ao0 + d, o0); _mm256_storeu_ps(ao1 + d, o1);
                    } else {
                        _mm256_storeu_ps(ao0 + d, _mm256_fmadd_ps(o0, vb0, _mm256_mul_ps(_mm256_loadu_ps(ao0 + d), va0)));
                        _mm256_storeu_ps(ao1 + d, _mm256_fmadd_ps(o1, vb1, _mm256_mul_ps(_mm256_loadu_ps(ao1 + d), va1)));
                    }
                }
            }

            const __m256 vinv0 = _mm256_set1_ps(ad0 > 0.0f ? (1.0f / ad0) : 0.0f);
            const __m256 vinv1 = _mm256_set1_ps(ad1 > 0.0f ? (1.0f / ad1) : 0.0f);
            const float* ao0 = acc_o;
            const float* ao1 = acc_o + head_dim;
            float* qo0 = out + (kvh * 2 + 0) * head_dim;
            float* qo1 = out + (kvh * 2 + 1) * head_dim;
            if (direct_q8) {
                for (size_t d = 0; d + 32 <= head_dim; d += 32) {
                    const size_t kb0 = ((kvh * 2 + 0) * head_dim + d) / 32;
                    const size_t kb1 = ((kvh * 2 + 1) * head_dim + d) / 32;
                    quantize_block32_regs(_mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 0),  vinv0),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 8),  vinv0),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 16), vinv0),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 24), vinv0),
                                          q8_out->qs.data() + kb0 * 32, q8_out->dx.data() + kb0, q8_out->xsum128.data() + kb0);
                    quantize_block32_regs(_mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 0),  vinv1),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 8),  vinv1),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 16), vinv1),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 24), vinv1),
                                          q8_out->qs.data() + kb1 * 32, q8_out->dx.data() + kb1, q8_out->xsum128.data() + kb1);
                }
            } else {
                for (size_t d = 0; d < head_dim; d += 8) {
                    _mm256_storeu_ps(qo0 + d, _mm256_mul_ps(_mm256_loadu_ps(ao0 + d), vinv0));
                    _mm256_storeu_ps(qo1 + d, _mm256_mul_ps(_mm256_loadu_ps(ao1 + d), vinv1));
                }
            }
        }
    });
}

} // namespace

void attn_decode_chunked_avx2(ComputePool& pool, const float* q,
                              const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                              float* out, size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                              size_t max_seq, size_t seq_len, float scale,
                              Q8ActBatch* q8_out) {
    constexpr size_t kChunk = 256;
    const size_t gqa = n_q_heads / n_kv_heads;
    const size_t n_chunks = (seq_len + kChunk - 1) / kChunk;

    if (seq_len == 0) {
        std::memset(out, 0, n_q_heads * head_dim * sizeof(float));
        if (q8_out) prepare_q8_activations(out, 1, n_q_heads * head_dim, *q8_out, &pool);
        return;
    }

    if (gqa == 2 && head_dim <= 256) {
        attn_decode_gqa2_fast(pool, q, k_cache_bf16, v_cache_bf16, out, n_kv_heads, head_dim, max_seq, seq_len, scale, q8_out);
        return;
    }
    if (q8_out) {
        q8_out->pq2_valid = false;
        q8_out->rl_valid = false;
        q8_out->kq_rl_valid = false;
        q8_out->nv_rl_valid = false;
    }

    pool.parallel_for_range(n_kv_heads, 1, [&](uint64_t kb_h, uint64_t ke_h, uint32_t) {
        thread_local std::vector<float> tl_buf;
        const size_t n_acc_o = gqa * head_dim;
        const size_t n_scores = gqa * kChunk;
        const size_t need = 2 * n_acc_o + n_scores + 4 * gqa;
        if (tl_buf.size() < need) tl_buf.resize(need);

        float* acc_o   = tl_buf.data();
        float* chunk_o = acc_o + n_acc_o;
        float* scores  = chunk_o + n_acc_o;
        float* cm      = scores + n_scores;
        float* cd      = cm + gqa;
        float* acc_m   = cd + gqa;
        float* acc_d   = acc_m + gqa;

        for (uint64_t kvh = kb_h; kvh < ke_h; ++kvh) {
            const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
            const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;
            const float* q_base = q + kvh * gqa * head_dim;
            std::fill_n(acc_m, gqa, -INFINITY);
            std::fill_n(acc_d, gqa, 0.0f);

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t t0 = c * kChunk;
                const size_t t1 = (std::min)(seq_len, t0 + kChunk);
                const size_t clen = t1 - t0;

                std::fill_n(cm, gqa, -INFINITY);
                for (size_t t = t0; t < t1; ++t) {
                    if (t + 4 < t1) {
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim), _MM_HINT_T0);
                    }
                    const uint16_t* kt = kc + t * head_dim;
                    const size_t ti = t - t0;
                    for (size_t g = 0; g < gqa; ++g) {
                        const float* qv = q_base + g * head_dim;
                        __m256 vdot = _mm256_setzero_ps();
                        for (size_t d = 0; d < head_dim; d += 8) {
                            vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), load_bf16_to_f32(kt + d), vdot);
                        }
                        const float s = hsum256_ps(vdot) * scale;
                        scores[g * kChunk + ti] = s;
                        if (s > cm[g]) cm[g] = s;
                    }
                }

                for (size_t g = 0; g < gqa; ++g) {
                    float* srow = scores + g * kChunk;
                    const __m256 vcm = _mm256_set1_ps(cm[g]);
                    __m256 vsum = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= clen; i += 8) {
                        __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                        _mm256_storeu_ps(srow + i, vw);
                        vsum = _mm256_add_ps(vsum, vw);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; i < clen; ++i) {
                        const float w = std::exp(srow[i] - cm[g]);
                        srow[i] = w;
                        sum += w;
                    }
                    cd[g] = sum;
                }

                std::fill_n(chunk_o, gqa * head_dim, 0.0f);
                for (size_t t = t0; t < t1; ++t) {
                    if (t + 4 < t1) {
                        _mm_prefetch(reinterpret_cast<const char*>(vc + (t + 4) * head_dim), _MM_HINT_T0);
                    }
                    const uint16_t* vt = vc + t * head_dim;
                    const size_t ti = t - t0;
                    for (size_t g = 0; g < gqa; ++g) {
                        const __m256 vw = _mm256_set1_ps(scores[g * kChunk + ti]);
                        float* co = chunk_o + g * head_dim;
                        for (size_t d = 0; d < head_dim; d += 8) {
                            _mm256_storeu_ps(co + d, _mm256_fmadd_ps(load_bf16_to_f32(vt + d), vw, _mm256_loadu_ps(co + d)));
                        }
                    }
                }
                for (size_t g = 0; g < gqa; ++g) {
                    if (c == 0) {
                        acc_m[g] = cm[g]; acc_d[g] = cd[g];
                        std::memcpy(acc_o + g * head_dim, chunk_o + g * head_dim, head_dim * sizeof(float));
                    } else {
                        const float new_m = (std::max)(acc_m[g], cm[g]);
                        const float alpha = std::exp(acc_m[g] - new_m);
                        const float beta  = std::exp(cm[g] - new_m);
                        acc_d[g] = acc_d[g] * alpha + cd[g] * beta;
                        const __m256 va = _mm256_set1_ps(alpha), vb = _mm256_set1_ps(beta);
                        float* ao = acc_o + g * head_dim;
                        const float* co = chunk_o + g * head_dim;
                        for (size_t d = 0; d < head_dim; d += 8) {
                            _mm256_storeu_ps(ao + d, _mm256_fmadd_ps(_mm256_loadu_ps(co + d), vb, _mm256_mul_ps(_mm256_loadu_ps(ao + d), va)));
                        }
                        acc_m[g] = new_m;
                    }
                }
            }

            for (size_t g = 0; g < gqa; ++g) {
                const float inv_d = acc_d[g] > 0.0f ? (1.0f / acc_d[g]) : 0.0f;
                const __m256 vinv = _mm256_set1_ps(inv_d);
                const float* ao = acc_o + g * head_dim;
                float* qo = out + (kvh * gqa + g) * head_dim;
                if (q8_out && (head_dim % 32) == 0) {
                    for (size_t d = 0; d < head_dim; d += 32) {
                        const size_t kb = ((kvh * gqa + g) * head_dim + d) / 32;
                        quantize_block32_regs(_mm256_mul_ps(_mm256_loadu_ps(ao + d + 0),  vinv),
                                              _mm256_mul_ps(_mm256_loadu_ps(ao + d + 8),  vinv),
                                              _mm256_mul_ps(_mm256_loadu_ps(ao + d + 16), vinv),
                                              _mm256_mul_ps(_mm256_loadu_ps(ao + d + 24), vinv),
                                              q8_out->qs.data() + kb * 32, q8_out->dx.data() + kb, q8_out->xsum128.data() + kb);
                    }
                } else {
                    for (size_t d = 0; d < head_dim; d += 8) {
                        _mm256_storeu_ps(qo + d, _mm256_mul_ps(_mm256_loadu_ps(ao + d), vinv));
                    }
                }
            }
        }
    });
    if (q8_out && (head_dim % 32) != 0) {
        prepare_q8_activations(out, 1, n_q_heads * head_dim, *q8_out, &pool);
    }
}

void attn_prefill_avx2(ComputePool& pool, const float* q_all,
                       const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                       float* out_all, size_t n_tokens, size_t pos0,
                       size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                       size_t max_seq, float scale) {
    constexpr size_t kChunk = 256;
    const size_t gqa = n_q_heads / n_kv_heads;
    const size_t kBq = (std::max)(size_t(1), (std::min)(size_t(4), size_t(8) / gqa));
    const size_t q_stride = n_q_heads * head_dim;
    const size_t n_q_blocks = (n_tokens + kBq - 1) / kBq;
    const size_t total_work = n_q_blocks * n_kv_heads;

    struct PrefillScratch {
        std::vector<float> acc_o, chunk_o;
        std::vector<float> acc_m, acc_d, cm, cd;
        std::vector<float> scores;
        std::vector<float> zq; // zero query for the padding heads of the 8-head path
    };

    pool.parallel_for_dynamic(total_work, 1, [&](uint64_t ib, uint64_t ie, uint32_t) {
        const size_t max_heads = (std::max)(kBq * gqa, size_t(8));
        thread_local PrefillScratch sc;
        if (sc.zq.size() < head_dim) sc.zq.assign(head_dim, 0.0f);
        if (sc.acc_o.size() < max_heads * head_dim) {
            sc.acc_o.resize(max_heads * head_dim);
            sc.chunk_o.resize(max_heads * head_dim);
        }
        if (sc.acc_m.size() < max_heads) {
            sc.acc_m.resize(max_heads); sc.acc_d.resize(max_heads);
            sc.cm.resize(max_heads);    sc.cd.resize(max_heads);
        }
        if (sc.scores.size() < max_heads * kChunk) sc.scores.resize(max_heads * kChunk);

        float* const acc_o   = sc.acc_o.data();
        float* const chunk_o = sc.chunk_o.data();
        float* const acc_m   = sc.acc_m.data();
        float* const acc_d   = sc.acc_d.data();
        float* const cm      = sc.cm.data();
        float* const cd      = sc.cd.data();
        float* const scores  = sc.scores.data();
        const __m128 vscale4 = _mm_set1_ps(scale);

        for (uint64_t idx = ib; idx < ie; ++idx) {

            const size_t rev_qb = static_cast<size_t>(idx / n_kv_heads);
            const size_t qb  = (n_q_blocks - 1) - rev_qb;
            const size_t kvh = static_cast<size_t>(idx % n_kv_heads);
            const size_t tok0 = qb * kBq;
            const size_t bn   = (std::min)(kBq, n_tokens - tok0);
            const size_t active_heads = bn * gqa;
            const size_t seq_max = pos0 + tok0 + bn;
            const size_t n_chunks = (seq_max + kChunk - 1) / kChunk;

            const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
            const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;

            const float* qp[8]{};
            for (size_t r = 0; r < bn; ++r) {
                const float* qb_ptr = q_all + (tok0 + r) * q_stride + kvh * gqa * head_dim;
                for (size_t g = 0; g < gqa; ++g) {
                    qp[r * gqa + g] = qb_ptr + g * head_dim;
                }
            }

            std::fill_n(acc_m, active_heads, -INFINITY);
            std::fill_n(acc_d, active_heads, 0.0f);
            std::fill_n(acc_o, active_heads * head_dim, 0.0f);

            // 8 query heads per block (gqa 2 -> 4 tokens, gqa 4 -> 2 tokens, gqa 8 -> 1 token): each K/V row is
            // loaded once and reused across all 8 heads from registers. 5-7 heads (gqa 6, e.g. Nanbeige 48/8, or a
            // short last block) are padded to 8 with zero queries whose results are never written out.
            const bool fast8 = (active_heads >= 5 && active_heads <= 8);
            for (size_t qi = active_heads; fast8 && qi < 8; ++qi) qp[qi] = sc.zq.data();

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t t0 = c * kChunk;
                const size_t t1 = (std::min)(seq_max, t0 + kChunk);
                const size_t clen = t1 - t0;

                std::fill_n(cm, active_heads, -INFINITY);
                std::fill_n(cd, active_heads, 0.0f);

                if (fast8) {
                    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
                    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
                    const float* q0 = qp[0], *q1 = qp[1], *q2 = qp[2], *q3 = qp[3];
                    const float* q4 = qp[4], *q5 = qp[5], *q6 = qp[6], *q7 = qp[7];
                    float* s0 = scores + 0 * kChunk, *s1 = scores + 1 * kChunk;
                    float* s2 = scores + 2 * kChunk, *s3 = scores + 3 * kChunk;
                    float* s4 = scores + 4 * kChunk, *s5 = scores + 5 * kChunk;
                    float* s6 = scores + 6 * kChunk, *s7 = scores + 7 * kChunk;

                    const size_t min_limit = pos0 + tok0 + 1;
                    const size_t full_clen = (min_limit > t0) ? (std::min)(clen, min_limit - t0) : 0;

                    for (size_t ti = 0; ti < clen; ++ti) {
                        const size_t t = t0 + ti;
                        const uint16_t* kt = kc + t * head_dim;
                        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
                        __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
                        __m256 d4 = _mm256_setzero_ps(), d5 = _mm256_setzero_ps();
                        __m256 d6 = _mm256_setzero_ps(), d7 = _mm256_setzero_ps();
                        for (size_t d = 0; d < head_dim; d += 8) {
                            __m256 vk = load_bf16_to_f32(kt + d);
                            d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                            d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                            d2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, d2);
                            d3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, d3);
                            d4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4 + d), vk, d4);
                            d5 = _mm256_fmadd_ps(_mm256_loadu_ps(q5 + d), vk, d5);
                            d6 = _mm256_fmadd_ps(_mm256_loadu_ps(q6 + d), vk, d6);
                            d7 = _mm256_fmadd_ps(_mm256_loadu_ps(q7 + d), vk, d7);
                        }
                        alignas(16) float sc03[4], sc47[4];
                        _mm_store_ps(sc03, _mm_mul_ps(hsum4_256_exact(d0, d1, d2, d3), vscale4));
                        _mm_store_ps(sc47, _mm_mul_ps(hsum4_256_exact(d4, d5, d6, d7), vscale4));

                        if (ti < full_clen) {
                            s0[ti] = sc03[0]; if (sc03[0] > m0) m0 = sc03[0];
                            s1[ti] = sc03[1]; if (sc03[1] > m1) m1 = sc03[1];
                            s2[ti] = sc03[2]; if (sc03[2] > m2) m2 = sc03[2];
                            s3[ti] = sc03[3]; if (sc03[3] > m3) m3 = sc03[3];
                            s4[ti] = sc47[0]; if (sc47[0] > m4) m4 = sc47[0];
                            s5[ti] = sc47[1]; if (sc47[1] > m5) m5 = sc47[1];
                            s6[ti] = sc47[2]; if (sc47[2] > m6) m6 = sc47[2];
                            s7[ti] = sc47[3]; if (sc47[3] > m7) m7 = sc47[3];
                        } else {
                            // Causal edge: query head q belongs to token row q / gqa.
                            const size_t lim = (t >= pos0 + tok0) ? (t - pos0 - tok0) : 0; // first row allowed to see t
                            auto put = [&](float* s, float& m, float v, size_t q) {
                                if (q / gqa >= lim) { s[ti] = v; if (v > m) m = v; }
                            };
                            put(s0, m0, sc03[0], 0); put(s1, m1, sc03[1], 1);
                            put(s2, m2, sc03[2], 2); put(s3, m3, sc03[3], 3);
                            put(s4, m4, sc47[0], 4); put(s5, m5, sc47[1], 5);
                            put(s6, m6, sc47[2], 6); put(s7, m7, sc47[3], 7);
                        }
                    }
                    cm[0] = m0; cm[1] = m1; cm[2] = m2; cm[3] = m3;
                    cm[4] = m4; cm[5] = m5; cm[6] = m6; cm[7] = m7;
                } else {
                    for (size_t t = t0; t < t1; ++t) {
                        const uint16_t* kt = kc + t * head_dim;
                        const size_t ti = t - t0;
                        for (size_t qidx = 0; qidx < active_heads; ++qidx) {
                            const size_t r = qidx / gqa;
                            if (t > pos0 + tok0 + r) continue;
                            const float* qv = qp[qidx];
                            __m256 vdot = _mm256_setzero_ps();
                            for (size_t d = 0; d < head_dim; d += 8) {
                                vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), load_bf16_to_f32(kt + d), vdot);
                            }
                            const float s = hsum256_ps(vdot) * scale;
                            scores[qidx * kChunk + ti] = s;
                            if (s > cm[qidx]) cm[qidx] = s;
                        }
                    }
                }

                for (size_t r = 0; r < bn; ++r) {
                    const size_t limit = pos0 + tok0 + r + 1;
                    const size_t rlen = (limit > t0) ? (std::min)(clen, limit - t0) : 0;
                    for (size_t g = 0; g < gqa; ++g) {
                        const size_t qidx = r * gqa + g;
                        float* srow = scores + qidx * kChunk;
                        if (rlen == 0) {
                            std::fill_n(srow, clen, 0.0f);
                            cd[qidx] = 0.0f;
                            continue;
                        }
                        const __m256 vcm = _mm256_set1_ps(cm[qidx]);
                        __m256 vsum = _mm256_setzero_ps();
                        size_t i = 0;
                        for (; i + 8 <= rlen; i += 8) {
                            __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                            _mm256_storeu_ps(srow + i, vw);
                            vsum = _mm256_add_ps(vsum, vw);
                        }
                        float sum = hsum256_ps(vsum);
                        for (; i < rlen; ++i) {
                            const float w = std::exp(srow[i] - cm[qidx]);
                            srow[i] = w;
                            sum += w;
                        }
                        if (rlen < clen) {
                            std::fill_n(srow + rlen, clen - rlen, 0.0f);
                        }
                        cd[qidx] = sum;
                    }
                }

                if (fast8) {
                    // A row with no visible keys in this chunk keeps its accumulator unchanged (alpha 1, beta 0;
                    // its chunk output is 0 since its scores were zero-filled above).
                    float alpha[8] = {1, 1, 1, 1, 1, 1, 1, 1}, beta[8]{};
                    for (size_t qidx = 0; qidx < 8; ++qidx) {
                        if (c == 0) {
                            acc_m[qidx] = cm[qidx];
                            acc_d[qidx] = cd[qidx];
                            alpha[qidx] = 0.0f;
                            beta[qidx]  = 1.0f;
                        } else {
                            const size_t r = qidx / gqa;
                            if (pos0 + tok0 + r < t0) continue;
                            const float new_m = (std::max)(acc_m[qidx], cm[qidx]);
                            alpha[qidx] = std::exp(acc_m[qidx] - new_m);
                            beta[qidx]  = std::exp(cm[qidx] - new_m);
                            acc_d[qidx] = acc_d[qidx] * alpha[qidx] + cd[qidx] * beta[qidx];
                            acc_m[qidx] = new_m;
                        }
                    }

                    const float* s0 = scores + 0 * kChunk, *s1 = scores + 1 * kChunk;
                    const float* s2 = scores + 2 * kChunk, *s3 = scores + 3 * kChunk;
                    const float* s4 = scores + 4 * kChunk, *s5 = scores + 5 * kChunk;
                    const float* s6 = scores + 6 * kChunk, *s7 = scores + 7 * kChunk;
                    float* ao0 = acc_o + 0 * head_dim, *ao1 = acc_o + 1 * head_dim;
                    float* ao2 = acc_o + 2 * head_dim, *ao3 = acc_o + 3 * head_dim;
                    float* ao4 = acc_o + 4 * head_dim, *ao5 = acc_o + 5 * head_dim;
                    float* ao6 = acc_o + 6 * head_dim, *ao7 = acc_o + 7 * head_dim;

                    for (size_t d = 0; d < head_dim; d += 8) {
                        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                        __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                        __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
                        __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
                        const uint16_t* vp = vc + t0 * head_dim + d;
                        for (size_t ti = 0; ti < clen; ++ti) {
                            __m256 vv = load_bf16_to_f32(vp + ti * head_dim);
                            o0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s0[ti]), o0);
                            o1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s1[ti]), o1);
                            o2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s2[ti]), o2);
                            o3 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s3[ti]), o3);
                            o4 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s4[ti]), o4);
                            o5 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s5[ti]), o5);
                            o6 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s6[ti]), o6);
                            o7 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s7[ti]), o7);
                        }
                        if (c == 0) {
                            _mm256_storeu_ps(ao0 + d, o0); _mm256_storeu_ps(ao1 + d, o1);
                            _mm256_storeu_ps(ao2 + d, o2); _mm256_storeu_ps(ao3 + d, o3);
                            _mm256_storeu_ps(ao4 + d, o4); _mm256_storeu_ps(ao5 + d, o5);
                            _mm256_storeu_ps(ao6 + d, o6); _mm256_storeu_ps(ao7 + d, o7);
                        } else {
                            auto merge = [&](float* dst, __m256 co, size_t qi) {
                                _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(co, _mm256_set1_ps(beta[qi]),
                                                                         _mm256_mul_ps(_mm256_loadu_ps(dst + d), _mm256_set1_ps(alpha[qi]))));
                            };
                            merge(ao0, o0, 0); merge(ao1, o1, 1); merge(ao2, o2, 2); merge(ao3, o3, 3);
                            merge(ao4, o4, 4); merge(ao5, o5, 5); merge(ao6, o6, 6); merge(ao7, o7, 7);
                        }
                    }
                } else {
                    std::fill_n(chunk_o, active_heads * head_dim, 0.0f);
                    for (size_t t = t0; t < t1; ++t) {
                        const uint16_t* vt = vc + t * head_dim;
                        const size_t ti = t - t0;
                        for (size_t qidx = 0; qidx < active_heads; ++qidx) {
                            const float w = scores[qidx * kChunk + ti];
                            if (w == 0.0f) continue;
                            const __m256 vw = _mm256_set1_ps(w);
                            float* co = chunk_o + qidx * head_dim;
                            for (size_t d = 0; d < head_dim; d += 8) {
                                _mm256_storeu_ps(co + d, _mm256_fmadd_ps(load_bf16_to_f32(vt + d), vw, _mm256_loadu_ps(co + d)));
                            }
                        }
                    }
                    for (size_t qidx = 0; qidx < active_heads; ++qidx) {
                        const size_t r = qidx / gqa;
                        if (pos0 + tok0 + r < t0) continue;
                        if (c == 0) {
                            acc_m[qidx] = cm[qidx]; acc_d[qidx] = cd[qidx];
                            std::memcpy(acc_o + qidx * head_dim, chunk_o + qidx * head_dim, head_dim * sizeof(float));
                        } else {
                            const float new_m = (std::max)(acc_m[qidx], cm[qidx]);
                            const float alpha = std::exp(acc_m[qidx] - new_m);
                            const float beta  = std::exp(cm[qidx] - new_m);
                            acc_d[qidx] = acc_d[qidx] * alpha + cd[qidx] * beta;
                            const __m256 va = _mm256_set1_ps(alpha), vb = _mm256_set1_ps(beta);
                            float* ao = acc_o + qidx * head_dim;
                            const float* co = chunk_o + qidx * head_dim;
                            for (size_t d = 0; d < head_dim; d += 8) {
                                _mm256_storeu_ps(ao + d, _mm256_fmadd_ps(_mm256_loadu_ps(co + d), vb, _mm256_mul_ps(_mm256_loadu_ps(ao + d), va)));
                            }
                            acc_m[qidx] = new_m;
                        }
                    }
                }
            }

            for (size_t r = 0; r < bn; ++r) {
                float* out_base = out_all + (tok0 + r) * q_stride + kvh * gqa * head_dim;
                for (size_t g = 0; g < gqa; ++g) {
                    const size_t qidx = r * gqa + g;
                    const float inv_d = acc_d[qidx] > 0.0f ? (1.0f / acc_d[qidx]) : 0.0f;
                    const __m256 vinv = _mm256_set1_ps(inv_d);
                    const float* ao = acc_o + qidx * head_dim;
                    float* qo = out_base + g * head_dim;
                    for (size_t d = 0; d < head_dim; d += 8) {
                        _mm256_storeu_ps(qo + d, _mm256_mul_ps(_mm256_loadu_ps(ao + d), vinv));
                    }
                }
            }
        }
    }, (n_tokens >= 16));
}

namespace {

inline void fwht_bf_pair(__m256& a, __m256& b) {
    const __m256 s = _mm256_add_ps(a, b);
    b = _mm256_sub_ps(a, b);
    a = s;
}

template <typename Store64Fn>
void fwht_1024_core_avx2(const float* in, const float* pre_signs, const float* post_signs,
                         Store64Fn&& store_64) {
    alignas(32) float buf[1024];

    // Pass 1: stages 512 & 256 fused (radix-4), optionally folding pre_signs on load.
    for (size_t i = 0; i < 256; i += 8) {
        __m256 x0 = _mm256_loadu_ps(in + i + 0);
        __m256 x1 = _mm256_loadu_ps(in + i + 256);
        __m256 x2 = _mm256_loadu_ps(in + i + 512);
        __m256 x3 = _mm256_loadu_ps(in + i + 768);
        if (pre_signs) {
            x0 = _mm256_mul_ps(x0, _mm256_loadu_ps(pre_signs + i + 0));
            x1 = _mm256_mul_ps(x1, _mm256_loadu_ps(pre_signs + i + 256));
            x2 = _mm256_mul_ps(x2, _mm256_loadu_ps(pre_signs + i + 512));
            x3 = _mm256_mul_ps(x3, _mm256_loadu_ps(pre_signs + i + 768));
        }
        const __m256 a0 = _mm256_add_ps(x0, x2);
        const __m256 b0 = _mm256_sub_ps(x0, x2);
        const __m256 a1 = _mm256_add_ps(x1, x3);
        const __m256 b1 = _mm256_sub_ps(x1, x3);
        _mm256_store_ps(buf + i +   0, _mm256_add_ps(a0, a1));
        _mm256_store_ps(buf + i + 256, _mm256_sub_ps(a0, a1));
        _mm256_store_ps(buf + i + 512, _mm256_add_ps(b0, b1));
        _mm256_store_ps(buf + i + 768, _mm256_sub_ps(b0, b1));
    }

    // Pass 2: stages 128 & 64 fused (radix-4 inside L1)
    for (size_t q = 0; q < 1024; q += 256) {
        for (size_t i = 0; i < 64; i += 8) {
            float* p = buf + q + i;
            const __m256 x0 = _mm256_load_ps(p +   0);
            const __m256 x1 = _mm256_load_ps(p +  64);
            const __m256 x2 = _mm256_load_ps(p + 128);
            const __m256 x3 = _mm256_load_ps(p + 192);
            const __m256 a0 = _mm256_add_ps(x0, x2);
            const __m256 b0 = _mm256_sub_ps(x0, x2);
            const __m256 a1 = _mm256_add_ps(x1, x3);
            const __m256 b1 = _mm256_sub_ps(x1, x3);
            _mm256_store_ps(p +   0, _mm256_add_ps(a0, a1));
            _mm256_store_ps(p +  64, _mm256_sub_ps(a0, a1));
            _mm256_store_ps(p + 128, _mm256_add_ps(b0, b1));
            _mm256_store_ps(p + 192, _mm256_sub_ps(b0, b1));
        }
    }

    // Pass 3: stages 32, 16, 8, 4, 2, 1 in-register per 64-float slice + scale (+ optional post_signs)
    constexpr int kSgn = static_cast<int>(0x80000000u);
    const __m256 s4 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, 0, 0, kSgn, kSgn, kSgn, kSgn));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, kSgn, kSgn, 0, 0, kSgn, kSgn));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_setr_epi32(0, kSgn, 0, kSgn, 0, kSgn, 0, kSgn));
    const __m256 vinv = _mm256_set1_ps(1.0f / 32.0f);

    for (size_t blk = 0; blk < 1024; blk += 64) {
        __m256 r[8];
        for (int k = 0; k < 8; ++k) r[k] = _mm256_load_ps(buf + blk + k * 8);
        fwht_bf_pair(r[0], r[4]); fwht_bf_pair(r[1], r[5]); fwht_bf_pair(r[2], r[6]); fwht_bf_pair(r[3], r[7]);
        fwht_bf_pair(r[0], r[2]); fwht_bf_pair(r[1], r[3]); fwht_bf_pair(r[4], r[6]); fwht_bf_pair(r[5], r[7]);
        fwht_bf_pair(r[0], r[1]); fwht_bf_pair(r[2], r[3]); fwht_bf_pair(r[4], r[5]); fwht_bf_pair(r[6], r[7]);
        for (int k = 0; k < 8; ++k) {
            r[k] = _mm256_add_ps(_mm256_xor_ps(r[k], s4), _mm256_permute2f128_ps(r[k], r[k], 0x01));
            r[k] = _mm256_add_ps(_mm256_xor_ps(r[k], s2), _mm256_permute_ps(r[k], 0x4E));
            r[k] = _mm256_add_ps(_mm256_xor_ps(r[k], s1), _mm256_permute_ps(r[k], 0xB1));
            r[k] = _mm256_mul_ps(r[k], vinv);
            if (post_signs) r[k] = _mm256_mul_ps(r[k], _mm256_loadu_ps(post_signs + blk + k * 8));
        }
        store_64(blk, r);
    }
}

void gdn_v_perm_avx2(const float* in, float* out, size_t hd, size_t nk, size_t rep) {
    for (size_t k = 0; k < nk; ++k) {
        for (size_t r = 0; r < rep; ++r) {
            const float* src = in + (r * nk + k) * hd;
            float* dst = out + (k * rep + r) * hd;
            std::memcpy(dst, src, hd * sizeof(float));
        }
    }
}

} // namespace

void hadamard_forward_f32_avx2(const float* in, float* out, size_t n, size_t block_size,
                               const float* signs, size_t perm_hd,
                               size_t perm_nk, size_t perm_rep) {
    const float* src = in;
    thread_local std::vector<float> tl_perm;
    if (perm_rep > 1 && perm_hd > 0 && perm_nk > 0) {
        tl_perm.resize(n);
        gdn_v_perm_avx2(in, tl_perm.data(), perm_hd, perm_nk, perm_rep);
        src = tl_perm.data();
    }
    if (block_size == 1024 && (n % 1024 == 0)) {
        for (size_t off = 0; off < n; off += 1024) {
            const float* ps = signs ? (signs + off) : nullptr;
            fwht_1024_core_avx2(src + off, ps, nullptr, [&](size_t blk, const __m256 r[8]) {
                float* dst = out + off + blk;
                for (int k = 0; k < 8; ++k) _mm256_storeu_ps(dst + k * 8, r[k]);
            });
        }
        return;
    }
    hadamard_forward_ref(in, out, n, block_size, signs, perm_hd, perm_nk, perm_rep);
}

void hadamard_prepare_q8_avx2(ComputePool& pool, const float* in, Q8ActBatch& out,
                              size_t n_tokens, size_t n, size_t block_size,
                              const float* signs, size_t perm_hd,
                              size_t perm_nk, size_t perm_rep) {
    out.resize(n_tokens, n);
    if (n_tokens == 0) return;

    auto do_token = [&](size_t t) {
        const float* tok_in = in + t * n;
        int8_t*  out_qs  = out.qs.data() + t * n;
        float*   out_dx  = out.dx.data() + t * out.n_kb;
        int32_t* out_sum = out.xsum128.data() + t * out.n_kb;

        thread_local std::vector<float> tl_perm;
        thread_local std::vector<float> tl_tmp;
        const float* src = tok_in;
        if (perm_rep > 1 && perm_hd > 0 && perm_nk > 0) {
            tl_perm.resize(n);
            gdn_v_perm_avx2(tok_in, tl_perm.data(), perm_hd, perm_nk, perm_rep);
            src = tl_perm.data();
        }
        if (block_size == 1024 && (n % 1024 == 0)) {
            for (size_t off = 0; off < n; off += 1024) {
                const float* ps = signs ? (signs + off) : nullptr;
                fwht_1024_core_avx2(src + off, ps, nullptr, [&](size_t blk, const __m256 r[8]) {
                    const size_t elem = off + blk;
                    const size_t kb = elem / 32;
                    quantize_block32_regs(r[0], r[1], r[2], r[3], out_qs + elem,      out_dx + kb,     out_sum + kb);
                    quantize_block32_regs(r[4], r[5], r[6], r[7], out_qs + elem + 32, out_dx + kb + 1, out_sum + kb + 1);
                });
            }
            return;
        }
        tl_tmp.resize(n);
        hadamard_forward_ref(src, tl_tmp.data(), n, block_size, signs, 0, 0, 0);
        quantize_token_q8(tl_tmp.data(), n, out_qs, out_dx, out_sum);
    };

    if (n_tokens == 1 || pool.num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) do_token(t);
    } else {
        auto work = [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t t = b; t < e; ++t) do_token(static_cast<size_t>(t));
        };
        if (n_tokens >= 16) pool.parallel_for_dynamic(n_tokens, 4, work, true);
        else                pool.parallel_for_range(n_tokens, 1, work);
    }
}

void hadamard_inverse_f32_avx2(const float* in, float* out, size_t n, size_t block_size,
                               const float* signs) {
    if (block_size == 1024 && (n % 1024 == 0)) {
        for (size_t off = 0; off < n; off += 1024) {
            const float* ps = signs ? (signs + off) : nullptr;
            fwht_1024_core_avx2(in + off, nullptr, ps, [&](size_t blk, const __m256 r[8]) {
                float* dst = out + off + blk;
                for (int k = 0; k < 8; ++k) _mm256_storeu_ps(dst + k * 8, r[k]);
            });
        }
        return;
    }
    hadamard_inverse_ref(in, out, n, block_size, signs);
}

void vec_silu_f32_avx2(const float* in, float* out, size_t n) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(in + i);
        const __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vx)));
        _mm256_storeu_ps(out + i, _mm256_div_ps(vx, denom));
    }
    for (; i < n; ++i) {
        const float x = in[i];
        out[i] = x / (1.0f + std::exp(-x));
    }
}

void vec_mul_silu_f32_avx2(float* dst, const float* z, size_t n) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vz = _mm256_loadu_ps(z + i);
        const __m256 vd = _mm256_loadu_ps(dst + i);
        const __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vz)));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(vd, _mm256_div_ps(vz, denom)));
    }
    for (; i < n; ++i) {
        const float zv = z[i];
        dst[i] *= zv / (1.0f + std::exp(-zv));
    }
}

void vec_mul_sigmoid_f32_avx2(float* dst, const float* gate, size_t n) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vg = _mm256_loadu_ps(gate + i);
        const __m256 vd = _mm256_loadu_ps(dst + i);
        const __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
        _mm256_storeu_ps(dst + i, _mm256_div_ps(vd, denom));
    }
    for (; i < n; ++i) {
        dst[i] /= (1.0f + std::exp(-gate[i]));
    }
}

namespace {

inline __m256 vtanh8_ps(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_m2      = _mm256_set1_ps(-2.0f);
    const __m256 v_sgn     = _mm256_and_ps(x, sign_mask);
    const __m256 ax        = _mm256_andnot_ps(sign_mask, x);
    const __m256 e         = vexp8_ps(_mm256_mul_ps(v_m2, ax));
    const __m256 mag       = _mm256_div_ps(_mm256_sub_ps(v_one, e), _mm256_add_ps(v_one, e));
    return _mm256_or_ps(mag, v_sgn);
}

} // namespace

void vec_tanh_f32_avx2(float* x, size_t n, float in_scale, float out_scale) {
    const __m256 v_is = _mm256_set1_ps(in_scale);
    const __m256 v_os = _mm256_set1_ps(out_scale);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(x + i), v_is);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(vtanh8_ps(vx), v_os));
    }
    for (; i < n; ++i) {
        x[i] = std::tanh(x[i] * in_scale) * out_scale;
    }
}

void vec_situ_f32_avx2(const float* gate, const float* up, float* out, size_t n, float beta, float lb) {
    const __m256 v_zero     = _mm256_setzero_ps();
    const __m256 v_one      = _mm256_set1_ps(1.0f);
    const __m256 v_inv_beta = _mm256_set1_ps(1.0f / beta);
    const __m256 v_beta     = _mm256_set1_ps(beta);
    const bool use_lb       = lb > 0.0f;
    const __m256 v_inv_lb   = _mm256_set1_ps(use_lb ? (1.0f / lb) : 1.0f);
    const __m256 v_lb       = _mm256_set1_ps(lb);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vg = _mm256_loadu_ps(gate + i);
        const __m256 vu = _mm256_loadu_ps(up + i);
        const __m256 sig = _mm256_div_ps(v_one, _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg))));
        const __m256 t_g = _mm256_mul_ps(vtanh8_ps(_mm256_mul_ps(vg, v_inv_beta)), v_beta);
        const __m256 act = _mm256_mul_ps(t_g, sig);
        const __m256 lin = use_lb ? _mm256_mul_ps(vtanh8_ps(_mm256_mul_ps(vu, v_inv_lb)), v_lb) : vu;
        _mm256_storeu_ps(out + i, _mm256_mul_ps(act, lin));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        const float u = up[i];
        const float act = (beta * std::tanh(g / beta)) / (1.0f + std::exp(-g));
        const float lin = use_lb ? (lb * std::tanh(u / lb)) : u;
        out[i] = act * lin;
    }
}

} // namespace winfer
