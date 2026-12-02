# ramyainference (`winfer`) — Build & Verification Log

> Ground truth only: every benchmark number, parity test, and slice gate recorded here is measured directly on this machine.

## Test Hardware & Installed Toolchain (Probed 2026-11-30)

- **OS:** Microsoft Windows 11 Home Single Language (Build `26300`)
- **CPU:** 13th Gen Intel Core `i5-13420H` — 8 cores (4 P-cores + 4 E-cores), 12 logical processors (`AVX2`, `FMA`, `F16C`, `AVX-VNNI`; no AVX-512)
- **RAM:** 16 GB (`2 × 8 GB` dual-channel DDR5 configured at `4800 MT/s` → `76.8 GB/s` theoretical peak)
- **iGPU:** Intel UHD Graphics (`UMA`, Vulkan `fp16=1`, `int_dot=1`, driver `32.0.101.7088`)
- **SSD:** WD PC SN5000S `512 GB` NVMe (`C:`, ~249 GB free)
- **Compiler / SDK:** MSVC `19.44.35229` x64 (`VS 2022 BuildTools`), CMake `3.31.6`, Ninja `1.12.1`, Windows SDK `10.0.26100.0`
- **Baseline Engine:** `llama.cpp` `b12669` (`commit 30ec35ae2`, built with Clang 22.1.8, `ggml-cpu-alderlake.dll` + `ggml-vulkan.dll`)
- **Cached Target Models Found:**
  - `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (`7,492,338,944` bytes) + `mmproj-Q8_0.gguf` (`629,246,976` bytes) in HuggingFace hub cache (held for Phase 2/Slice 3+ validation after small Qwen3 succeeds)

---

## Log

### 2026-11-30 — Step 0 & Machine Probe
- **Blueprint cleanup:** Removed duplicate `_claude` drafts, fixed Inkling 2 Mini attention/controller math in `roofline.py`, regenerated clean UTF-8 `roofline_out.txt`, and synced `RESEARCH.md` & `ARCHITECTURE.md`.
- **Machine probe complete:** Confirmed Win11 Build `26300` (full `IoRing` read+write+flush support), `i5-13420H` hybrid P/E topology, dual-channel DDR5-4800, MSVC 19.44 + WinSDK 10.0.26100, and `llama.cpp` b12669.

### 2026-11-30 — Slice 1 Complete & Verified (`test_slice1.exe`)
- **Build:** MSVC 19.44.35229 x64 Release + Ninja + CMake 3.31.6 (`winfer_core.lib`, `ramyainfer.exe`, `test_slice1.exe`) built with **0 warnings, 0 errors**.
- **Downloaded test dependencies & model:** `xbyak v7.46`, `xxHash v0.8.4`, and `models/Qwen3-0.6B-Q8_0.gguf` (`639,446,688` bytes, `sha256=9465e63a22add535...`).
- **Measured on-hardware results:**
  - `ramyainfer.exe probe`: `i5-13420H` (`4` P-cores, `4` E-cores, `12` logical), `AVX-VNNI`, `WAITPKG`, `H_ram=1.57 GiB`, `B_ram=4.50 GiB`, `IoRing v400` (`read+write+flush`).
  - `ramyainfer.exe bench-io`: `128 KiB QD=4: 1.33 GB/s`, `1 MiB QD=1: 3.42 GB/s`, `4 MiB QD=2: 4.72 GB/s` (unbuffered `IoRing`).
  - `ramyainfer.exe inspect` on `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`: `arch=qwen35`, `866` tensors, `7,492,338,944` bytes, `prism.hadamard.block_size=1024`.
  - **Gate 1 (`jit_x86`):** Xbyak W^X `VirtualAlloc RW -> VirtualProtect RX` AVX2+FMA JIT dot-product verified across 10 lengths (`0..1025`).
  - **Gate 2 (`thread_pool`):** P-core `CPU Sets` pinning + `WaitOnAddress` barrier verified; **500 ms idle CPU = `0.000 ms` (`0.000%`)**.
  - **Gate 3 (`win32_io`):** Unbuffered `IoRing` P0–P3 read/write/flush byte-exact verified.
  - **Gate 4 (`memory_gov`):** Hot 4K hard-WS-min arena + offerable `OfferVirtualMemory`/`ReclaimVirtualMemory` cache + state machine (`TIGHT`/`SHED`/`EMERGENCY`/`RECOVER`/`STEADY`) + 256 MB ballast verified.
  - **Gate 5 (`Qwen3-0.6B-Q8_0` `.packed`):** Sidecar pack (`29` groups, `310` tensors) + stream unpack verified **byte-identical** (`sha256=9465e63a22add535...`).
  - **Gate 6 (Crash safety):** **1,000 / 1,000** kill-during-pack `--pack-inplace` fault-injection trials passed (`890` rolled back cleanly, `110` completed cleanly, `0` corruptions).
  - **Re-verification after hybrid standby E-core pool changes (`2026-11-30`):** All 6 Slice 1 gates re-passed (`0.000 ms (0.000%)` idle CPU over 500 ms).

---

## 2026-11-30 — Slice 2 Complete & Verified (`Qwen3-0.6B-Q8_0`)

- **Built & Verified Targets:** `winfer_core.lib`, `ramyainfer.exe`, `test_slice1.exe`, `test_slice2_kernels.exe`, `test_slice2.exe` (MSVC C++20, zero errors).
- **Engineering Milestones Delivered:**
  - **Pure C++20 BPE Tokenizer:** GPT-2 byte-level BPE + Qwen2 regex pretokenizer parsing directly from GGUF or `.packed` `hdr_copy_off` with roundtrip decode.
  - **Custom Xbyak VEX AVX2 + AVX-VNNI JIT Kernels (`src/jit_x86/jit_kernels.cpp`):**
    - `GenGemvPanel8Vnni` (`prefetcht0 [rcx+1088]` -> `51.97 GB/s` isolated vs `54.63 GB/s` 4T DDR5 peak) + `GenGemvPanel8MultiVnni` (eliminates per-panel XMM/vzeroupper spills across `n_panels`).
    - `GenGemmTile4x3Vnni` (4×3 register-blocked VEX `vpdpbusd` tile, preloaded `x0..x2`, 1-uop `vpunpckldq/hdq` transpose, bit-exact `vfmadd213ps` accumulation).
    - Bit-exact AVX2 Q8 activation quantization (`std::roundf` parity), `rmsnorm_quantize_q8_f32_avx2`, L1/L2-tiled fused `ffn_swiglu_q8_0_packed_to_q8`, unified Q+K+V barrier `matmul_q8_0_multi_packed`, stack-local 32-dim cache-line decode attention, and register-tiled `kBq=4` LPT `attn_prefill_avx2`.
  - **Zero-Idle Hybrid Scheduler (`src/core/thread_pool.cpp`):** Wait-free `__rdtsc()` spin + `WaitOnAddress` (`0.42 us` 4P barrier in `bench-hw`) plus auto standby E-core `e_workers_` activated via dynamic scheduling for prefill GEMM (`M >= 16`, `4P+4E dynamic = 567.0 GOP/s` vs `4P = 508.3 GOP/s`) while keeping decode latency optimal on P-cores.
  - **Lossless N-gram `SuffixDecoding` (`src/speculative/suffix_decoder.cpp`):** Multi-token draft + batched `eval_verify_tokens` guaranteeing `speculate=ON === speculate=OFF` bit-exact greedy parity.
- **Automated Test Gate Results (all exited 0):**
  - `test_slice1.exe` (**6/6 passed**): JIT AVX2 dot, `0.000%` idle CPU, IoRing P0–P3 (`ver=400`), MemoryGovernor (`hot_4k_hard_ws_min`), `.packed` SHA-256 roundtrip, `1,000/1,000` crash safety trials.
  - `test_slice2_kernels.exe` (**5/5 passed**): Tokenizer 24-token parity (`.gguf` & `.packed`), bit-exact `prepare_q8_activations`, bit-exact `matmul_q8_0_packed` (4 shapes × 8 batches × `{1,2,4}` threads), decode `1==4` threads (`diff=2.61e-08`) & prefill (`0.00e+00`), RMSNorm/RoPE (`0.00e+00`) & FFN SwiGLU (`M=1==M=3` bit-exact).
  - `test_slice2.exe` (**4/4 passed**):
    - **Gate 1 (Quality Parity):** **100% EXACT** 60-token greedy output match with `llama-completion.exe`.
    - **Gate 2 (Batch & Thread Invariance):** End-to-end 28-layer Qwen3 logits **BIT-IDENTICAL** across `t=1 vs t=4` AND `n=1 vs n=4`; `Prefill(9) max_diff=0.000e+00 | Prefill(16) max_diff=0.000e+00`.
    - **Gate 3 (Lossless Speculation):** `SuffixDecoding` `speculate=ON === OFF` bit-exact across 97 tokens on C++ struct edit prompt, speeding up decode from `61.3 t/s` (`OFF`) to **`85.1 t/s` (`ON`, `43/68` accepted, `1.39x` after post-edit warm run; `95.6–99.5 t/s` cool CLI/cold run)**.
    - **Gate 4 (Longer Context):** `1024`-token prefill + `pos=1024` decode verified cleanly.
- **Verified Back-to-Back Benchmarks vs `llama.cpp` (`b12669` / `30ec35ae2`, `-ngl 0 -t 4`):**
  - **Model Load (`Qwen3-0.6B-Q8_0`):** `ramyainfer` **`404.4 – 456.3 ms`** (`io ~133–142 ms`, parallel token embedding repack `~59–68 ms` via `IoRing`) vs `llama-completion` (`3482.19 ms` default context; `~1930 ms` earlier run).
  - **`pp512` Prefill (clean back-to-back):** `ramyainfer` **`503.46 ± 3.88 t/s`** (`1016.97 ms`, `-t 0`) vs `llama-bench` `403.30 ± 8.97 t/s` (**+24.8% faster**; earlier run hit `520.85 ± 5.20 t/s` vs `427.47 ± 5.03 t/s`).
  - **`pp2048` Prefill (back-to-back):** `ramyainfer` **`313.01 ± 15.06 t/s`** (`6542.91 ms`) vs `llama-bench` `298.84 ± 14.84 t/s` (**+4.7% faster**, both constrained by sustained laptop 45W PL1 thermal throttling).
  - **`tg128` Decode (isolated `p1/n128` steady 5 runs vs `llama-bench p0/n128`):** `ramyainfer -t 0` **`66.59 ± 0.44 t/s`** (`15.02 ms/tok`, `[66.2, 66.8, 66.0, 66.8, 67.0]`) vs `llama-bench -t 4` `59.32 ± 0.67 t/s` (**+12.3% faster**); clean after-`pp512` run hit **`72.47 ± 4.90 t/s`** (peak `76.3 t/s`) vs `llama-bench` `63.21 ± 2.09 t/s`, and `62.54 ± 6.55` vs `57.93 ± 2.14` warm.
  - **Speculative Decoding Head-to-Head (`TelemetryPacket` C++ struct edit prompt, identical output, `--reasoning off` on `llama-cli`):**
    - `ramyainfer` `spec=OFF`: `60.81 t/s` (`pp89 = 507.04 t/s`)
    - `ramyainfer` **`spec=ON` (`SuffixDecoding`)**: **`99.51 t/s`** (`43/68` accepted, **1.64× faster**, `test_slice2` `85.1 t/s` = `1.39×` warm)
    - `llama-cli b12669` `--spec-type none`: `60.4 t/s` | `ngram-simple` (`n=12,m=48`): `61.0 t/s` | `ngram-simple` (`n=2,m=8`): `45.4 t/s` | `ngram-map-k` (`n=2,m=8`): `44.7 t/s`.
- **Decode Silicon Ceiling Tuning (`2026-12-01`):**
  - Probed `bench-hw`: `4` P-cores alone cap out at `52.08 GB/s` raw read (`52.33 GB/s` GEMV), whereas recruiting `4` standby E-cores via dynamic stealing reaches **`56.90 GB/s`** raw read, **`58.17 GB/s`** `256 MB` GEMV, and **`56.22 GB/s`** across `28 × 8.9 MB` DRAM bursts.
  - Implemented asymmetric `P/E` dynamic chunking with E-core tail cutoff (`parallel_for_dynamic(..., e_chunk_size, e_cutoff)`) for `total_groups >= 256` (`qkv`, `ffn_gate+up`, `lm_head` hitting `3.16 ms` = `52.3 GB/s`, `2.93 ms` = `56.4 GB/s` cold), fused residual `add + rmsnorm + Q8`, zero-alloc `attn_decode_gqa2_fast` writing directly to `Q8ActBatch`, and AVX2 branchless `sample_argmax_f32`.
  - Re-verified **all 3 suites (`test_slice1` 6/6 with `0.000%` idle CPU, `test_slice2_kernels` 5/5, `test_slice2` 4/4 with `0.000e+00` logit parity & 60/60 exact text match)** passing cleanly (`exit 0`).
- **Cross-Machine CPU Portability & Non-VNNI Verification (`2026-12-01`):**
  - Unified [jit_kernels.cpp](file:///C:/Users/suyash/Downloads/ramyainference/src/jit_x86/jit_kernels.cpp) into `GenGemvPanel8Gen(use_vnni, multi)` (`prefetcht0+1088` across all paths) and `GenGemmTile4x3Gen(use_vnni)`, bringing full multi-panel decode + 4×3 register-tiled prefill to non-VNNI **`AVX2+FMA+F16C`** CPUs (Ryzen 1000–5000 / Intel 8th–11th Gen).
  - Replaced per-layer `std::vector` churn in generic `GQA != 2` decode attention with zero-alloc `thread_local` scratch (`gqa=4` + direct-Q8 verified in `test_slice2_kernels.exe`).
  - Added `--isa <auto|avx_vnni|avx2>` CLI override ([main.cpp](file:///C:/Users/suyash/Downloads/ramyainference/src/app/main.cpp)) and re-verified **all 3 suites (`test_slice1` 6/6, `test_slice2_kernels` 5/5 testing BOTH `AVX-VNNI` and forced `AVX2` bit-exact `memcmp==0`, `test_slice2` 4/4 hitting `OFF=71.2 t/s -> ON=106.4 t/s` lossless `SuffixDecoding`)**.
  - Benchmarked forced non-VNNI **`--isa avx2`** (`Qwen3-0.6B-Q8_0`): `pp512 = 394.90 ± 6.70 t/s`, **`tg128 = 64.26 ± 6.39 t/s` (`[69.0, 66.8, 57.0]`)** vs `llama-bench b12669` (`-t 4` alderlake VNNI) `426.20 ± 1.68` / `61.19 ± 0.26 t/s`, plus CLI `run --isa avx2` 60-token exact text parity.
- **Slice 3 Baseline Probe (`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, `2026-12-01`):**
  - Inspected cached model (`7,492,338,944` bytes): `arch=qwen35`, `65` blocks (`64` main layers: 48 DeltaNet + 16 GQA + `1` MTP block `blk.64`), `248,320` vocab, `402` `PQ2_0` (type `142`), `8` `Q4_0` (type `2`, MTP), `456` `F32` tensors, `prism.hadamard.block_size=1024` (`401` folded weights, `1` inverse `token_embd`, `sign_values=28672`, `gdn_v_grouped=True`).
  - Verified upstream `llama-bench b12669` fails to load `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (`invalid ggml type 142`).
- **Next (Slice 3):** Implement `PQ2_0` (type `142`) & `Q4_0` (type `2`) sub-byte LUT JIT kernels, FWHT `block_size=1024` Hadamard transforms (`prism_graph.cpp` reference), `qwen35` Gated DeltaNet + MRoPE + GQA forward pass, deferred-commit DeltaNet replay + MTP speculation, and Vulkan iGPU/dGPU backend.

---

## 2026-12-01 — Slice 3A Baseline: `Ternary-Bonsai-2.5-27B` (`qwen35`) Runs End-to-End

- **Implemented:** `PQ2_0` (type `142`) and `Q4_0` RowPanel8 SoA packing + AVX-VNNI/AVX2 JIT GEMV/GEMM (incl. u8 K-tile prefill GEMM), Prism Hadamard FWHT-1024 forward/inverse + `gdn_v_perm` + fused Hadamard→Q8, `Qwen35Model` (48 Gated DeltaNet + 16 gated GQA layers, partial NeoX RoPE, BF16 KV), `blk.64` MTP drafting with deferred-commit DeltaNet state replay, `RamOnly`/`HybridMap`/`StreamIoRing` residency planner, `run`/`bench` CLI dispatch on `general.architecture`.
- **Gates (all exit 0):** `test_slice1` 6/6, `test_slice2_kernels` 5/5, `test_slice2` 4/4 (edit prompt `69.9 → 101.5 t/s` spec), `test_slice3_kernels` 6/6 (PQ2_0 & Q4_0 `memcmp==0` vs scalar ref on AVX-VNNI and AVX2; FWHT err `4.77e-07`), `test_slice3` synthetic (prefill, MTP spec, replay, VNNI==AVX2).
- **Real model (`test_slice3 --real`):** `HYBRID_MAP`, `48/64` layers pinned (`5430.7 MiB` hot, `1565.7 MiB` mapped), load `2743 ms`. Output `"2 + 2 equals 4."`, speculative == baseline tokens.
  - `pp26 = 7.58 t/s`, `tg = 5.28 t/s` (spec OFF); MTP spec `tg = 4.68 t/s` with `6/6` accepted → **speculation currently a net loss**.
- **Open Slice 3 gate items:** logits parity vs PrismML fork CPU (`tools/prism_cpu`), batched (M>1) PQ2_0/DeltaNet throughput (prefill only ~1.4× decode), MTP draft overhead, benchmarks vs PrismML `llama-bench`.

### 2026-12-01 — Row-lane batched PQ2_0 GEMM (prefill 2.3×)

- **Problem:** batched PQ2_0 4×3 tile kernel paid a full 12-accumulator horizontal reduction per 32-column block (more work than the VNNI ops), so prefill ran at ~200 GMAC/s.
- **Fix:** `pq2_rowlane_panel` — each ymm lane = one output row; 8-row panels unpacked once per 8 K-blocks into an 8 KiB L1 `[s][b][row][4]` u8 tile; 6-token register tiles of `vpdpbusd` (AVX2: `vpmaddubsw`+`vpmaddwd`) with broadcast activations; all float ops vertical in `gemv_pq2_0_rowpanel8_ref` order → **bit-identical to the M=1 GEMV** (`memcmp==0`, M=1..64, VNNI & AVX2, threads 1/4). Used for matmul, multi-target and FFN SwiGLU when M ≥ 4.
- **Bonsai 27B, back-to-back vs PrismML fork (`llama-bench` b12232 `f70247610`, CPU, `-t 4`):**

| Test | ramyainfer before | **ramyainfer now** | PrismML llama.cpp | Delta |
|---|---|---|---|---|
| `pp64` | 8.42 ± 0.11 t/s | **19.32 ± 0.35 t/s** | 10.45 ± 0.38 t/s | **+85%** |
| `tg32` | 5.08 ± 0.06 t/s | **6.33 ± 0.04 t/s** (54/64 pinned) | 3.82 ± 0.12 t/s | **+66%** |

- pp64 profile/run: FFN `5051 → 2174 ms`, GDN `2024 → 869 ms`, attn `514 → 265 ms`.
- All suites green (`test_slice1/2_kernels/2/3_kernels/3 --real`); real-model spec ON == OFF. MTP spec still a net loss (`tg 5.20 → 4.00`, 6/6 acc) — next.

### 2026-12-01 — Bit-plane PQ2_0 panels + JIT row-lane kernel for every M; MTP speculation now a win

- **Format:** new pack type `P_ROWPANEL8_PQ2PL` (4) for PQ2_0 full 8-row panels: per 128-col K-block `[fp16 d[8]] + 8×32 B` where `(V[m] >> 2j) & 3` is directly the row-lane u8 tile (byte `row*4+p`). Same size, still bijective (27B repack re-verified `sha256(unpack(pack(x))) == source`). Older PQ2 sidecars are rejected with a "re-run pack" message.
- **Kernel:** Xbyak `GenPq2RlTile(vnni, NT)`, NT = 1..6 (AVX2 1..5): registers pinned, NA independent int chains per token (4 at NT=1), token-interleaved cached activations (`qs_rl/dx_rl/xs_rl`). The same per-lane float sequence for M = 1 and M > 1 → decode and verify bit-identical by construction. Replaces the MSVC-intrinsics version (rolled loops, accumulators spilled to stack).
- **Kernel parity:** `test_slice3_kernels` 7/7, `memcmp==0` vs reference for M = 1..7, 17, 64 on AVX-VNNI, AVX2 and scalar.
- **Micro-benchmark (5120×17408 PQ2_0, 4 threads):** M=1 `38.6 GB/s`; M=16 `742 GMAC/s` (was 417).
- **Bonsai 27B forward cost vs tokens:** 1 → `157 ms`, 2 → `162 ms` (was 328), 4 → `187 ms` (was 489), 6 → `285 ms` (was 614), `pp64 = 23.44 t/s` (was 19.32; PrismML 10.45 → **2.24×**).
- **End-to-end 96-token code prompt (identical output ON vs OFF):** spec OFF `5.96 t/s`, **MTP spec ON `8.45 t/s`** (66/101 accepted, 1.42×) — vs PrismML llama.cpp `tg32 = 3.82 t/s` → **2.2×**. Verify per call `749 → 337 ms`.
- All suites green (`test_slice1`, `test_slice2_kernels`, `test_slice2`, `test_slice3_kernels`, `test_slice3 --real`).

### 2026-12-01 — Slice 3 quality gate: byte-identical to PrismML llama.cpp CPU

- Greedy outputs on two prompts (64-token explanation, 96-token C code) are **byte-identical** to the PrismML fork CPU build (`llama-completion` b12232 `f70247610`, `--temp 0 -t 4 -dev none`), with speculation OFF and MTP+suffix speculation ON. Captured as golden text in `test_slice3 --real` (Gate `test_bonsai_golden_parity`).
- `test_slice3` synthetic now also checks batch invariance (batched prefill + decode == strict 1-by-1 evaluation); it was computed but never compared before.

### 2026-12-01 — Stock Qwen3.5 support (tied head, quantized GDN alpha/beta)

- `Qwen35Model` now runs stock llama.cpp-converted Qwen3.5 GGUFs: tied `token_embd` LM head (RowPanel8 copy built at load) and quantized `ssm_alpha/ssm_beta` (fused into the `attn_qkv/attn_gate` multi-target matmul when no Hadamard is involved).
- **`Qwen3.5-0.8B-Q8_0` (unsloth):** 64-token greedy output byte-identical to upstream llama.cpp b12669 (`30ec35ae2`) CPU, spec OFF and ON (new `test_slice3` Test 1b).
- **Back-to-back vs llama.cpp b12669 (`llama-bench -t 4 -dev none`):** `pp512 394.09 ± 4.08` vs `238.80 ± 5.93 t/s` (**+65%**), `tg128 51.70 ± 4.24` vs `41.69 ± 0.77 t/s` (**+24%**).

### 2026-12-01 — PTQ1_0 Bonsai (K4) via lossless bit-plane repack; position-keyed sampling (K12)

- **PTQ1_0:** base-3 blocks (28 B / 128 weights, TQ1_0-style `ceil(t·256/243)` trit bytes, fp16 `d` last) are repacked at pack time into the PQ2_0 bit-plane panels (`P_ROWPANEL8_PQ2PL`, 34 B/block) and run on the same JIT kernels. Verified: pack `sha256(unpack(pack(x)))` == source over the whole 6.23 GB file; random-block codec + dequant parity in `test_slice3_kernels`; greedy output byte-identical to PrismML llama.cpp CPU on the same PTQ1_0 GGUF (spec OFF/ON, `test_slice3 --real` Test 3).
- **PTQ1_0 back-to-back vs PrismML fork CPU (`llama-bench -t 4`):** `pp64 17.54 ± 2.16` vs `2.32 ± 0.00 t/s` (**7.6×**), `tg32 5.09 ± 0.26` vs `1.68 ± 0.08 t/s` (**3.0×**).
- **Sampling:** `core/sampling.{hpp,cpp}` — temperature, top-k, top-p, min-p, deterministic tie-break; the uniform draw is a pure function of `(seed, position)`. `Qwen35Model::generate()` + verify use it, so speculation stays lossless under sampling (Qwen3.5-0.8B, `--temp 0.8 --seed 7`: spec ON/OFF outputs identical md5). CLI: `--temp --top-k --top-p --min-p --seed`.
- All suites green.

### 2026-12-01 — K-quants (Q4_K / Q5_K / Q6_K): correct, not yet fast

- New `kernels/kquant.{hpp,cpp}` + pack type `P_ROWPANEL8_KQ` (5): lossless row-lane panel superblocks (Q6_K same size, Q4_K +2.8%, Q5_K +2.3%); Q8_K activations with `quantize_row_q8_K_ref` semantics; integer-exact sub-block sums × scales, one fp32 FMA per superblock. `qwen35` runs stock Q4_K_M GGUFs (mixed Q4_K/Q5_K/Q6_K/Q8_0, Q6_K tied head/embeddings).
- **Verified:** pack sha256 round-trip on Qwen3.5-0.8B and 4B Q4_K_M; `test_slice3_kernels` Test K on real tensors: bijection, fast kernel `memcmp==0` vs scalar reference on VNNI/AVX2/scalar × threads 1/4 × M 1/3/8, and within 2e-2 of an fp64 dequantized reference.
- Not bit-identical to llama.cpp by design (its AVX2 Q4_K dot keeps 8 fp32 lane partials across superblocks); Qwen3.5-0.8B-Q4_K_M greedy output matches llama.cpp for ~25 tokens, then a near-synonym choice differs; output is fluent.
- **Back-to-back vs llama.cpp b12669 (`-t 4 -dev none`):**

| Model | Test | ramyainfer | llama.cpp |
|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M | pp512 | 363.14 ± 4.17 | 358.82 ± 10.19 |
| Qwen3.5-0.8B Q4_K_M | tg128 | **65.07 ± 0.64** | 58.91 ± 1.43 |
| Qwen3.5-4B Q4_K_M | pp512 | 34.81 ± 7.02 | **55.96 ± 0.47** |
| Qwen3.5-4B Q4_K_M | tg128 | 10.84 ± 0.23 | **11.47 ± 0.45** |

- **Next:** Xbyak JIT K-quant tile (pinned registers, NT-token tiles, no tile-buffer round trip) — the intrinsics kernel only streams ~30 GB/s on decode and ~146 GMAC/s on prefill.
- Note: `test_slice1` gate 4 (MemoryGovernor) failed once while system commit was ~20.1/21.8 GiB; passed on rerun.

### 2026-12-01 — JIT K-quant tiles: Q4_K_M now faster than llama.cpp

- Xbyak `GenKqTile(Q4_K|Q5_K|Q6_K, vnni, NT=1..6)` replaces the intrinsics kernel: weight tiles built in registers from nibble/high-bit planes, `vpdpbusd` with broadcast interleaved Q8_K activations (`kqs_rl` + precomputed `bsum32`, `-32·bsum16`), per-sub-block `vpmulld` scaling, split accumulator chains at small NT. Bit-exact vs the scalar reference on real Q4_K/Q5_K/Q6_K tensors for M = 1,2,3,5,6,7,13 × VNNI/AVX2/scalar × threads 1/4.
- **Back-to-back vs llama.cpp b12669 (`llama-bench -t 4 -dev none`):**

| Model | Test | ramyainfer | llama.cpp | Delta |
|---|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M | pp512 | **514.87 ± 2.45** | 350.06 ± 2.72 | **+47%** |
| Qwen3.5-0.8B Q4_K_M | tg128 | **67.47 ± 6.00** | 57.45 ± 0.55 | **+17%** |
| Qwen3.5-4B Q4_K_M | pp512 | **84.24 ± 2.53** | 56.18 ± 0.27 | **+50%** |
| Qwen3.5-4B Q4_K_M | tg128 | **14.13 ± 0.44** | 12.04 ± 0.06 | **+17%** |

- All suites green (`test_slice1`, `test_slice2_kernels`, `test_slice2`, `test_slice3_kernels` 8/8, `test_slice3 --real`).

### 2026-12-01 — Dense Qwen3 on the general engine (K-quant Qwen3 models)

- `Qwen35Model` also loads `general.architecture = qwen3`: arch-prefixed metadata, every layer full attention, ungated `attn_q` (detected from its row count), RoPE over the full head, `ffn_norm` naming, no DeltaNet state. The CLI uses it for qwen3 whenever the weights are not Q8_0 (e.g. Q4_K_M), or with `--generic`.
- New `test_slice3` Test 1c: Qwen3-0.6B-Q8_0 on `Qwen35Model` is token-identical to the dedicated `Qwen3Model` (48 tokens, spec OFF and ON).

### 2026-12-01 — Slice 5 start: qwen3moe mixture-of-experts on the general engine

- 3-D expert tensors `[cols, rows, n_expert]` are packed (sidecar) as `n_expert` stacked RowPanel8/KQ matrices (rows % 8 == 0 → no panel straddles experts; expert `e` at `e × stride`), verified by the pack sha256 round trip.
- `qwen3moe`: dense Qwen3 attention + MoE FFN — F32 router, softmax, top-k, renormalised weights; tokens grouped per expert so each expert's gate/up/down run once per batch; each token accumulates its experts in ascending expert order, so decode and batched verify are bit-identical.
- New `test_slice3` Test 1d (synthetic qwen3moe, 8 experts top-2, Q8_0 experts): batched prefill and speculation ON/OFF == strict 1-by-1 decoding.
- **Pending:** real Qwen3-30B-A3B-Q4_K_M (18.56 GB, larger than RAM) parity vs llama.cpp and benchmarks — downloading.

### 2026-12-01 — Slice 6 start: OpenAI-compatible HTTP server

- `ramyainfer serve`: Winsock HTTP/1.1, `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (ChatML, `enable_thinking`), sampling fields, `stop` strings (with stream hold-back), SSE streaming, cooperative stop on client disconnect (`Qwen35Model::request_stop`). Serves qwen3 / qwen35 / qwen3moe on the general engine.
- Verified live with curl on Qwen3.5-0.8B-Q4_K_M (`--speculate`): chat, text completion stopping before `" 9"` (`finish_reason: stop`), streamed chunks + `[DONE]`, 400 on malformed requests. All suites green.
- **Slice 4 (GPU) deferred:** this machine has only an Intel UHD iGPU sharing the same DDR5 (no extra decode bandwidth, modest prefill gain) and no discrete GPU to validate a Vulkan/CUDA backend against; Slices 5–6 are measurable here.

### 2026-12-01 — Prompt-prefix reuse (multi-turn chat)

- `Qwen35Model` records the exact tokens held in its KV cache / DeltaNet state (`state_tokens_`, maintained through prefill, decode and speculative verify; invalidated by any external `eval_tokens`/`verify`/`reset_state`). `generate()` evaluates only the uncached suffix: any common prefix for attention-only models (qwen3, qwen3moe), an exact extension for DeltaNet hybrids; off while MTP drafting is active. The server benefits automatically on multi-turn chats.
- New `test_slice3` Test 1e: second chat turn on Qwen3.5-0.8B (hybrid) and Qwen3-0.6B (dense) reuses 32/47 prompt tokens and is token-identical to a fresh run, spec OFF and ON.

### 2026-12-01 — Qwen3-8B Q4_K_M (dense, K-quant) vs llama.cpp; skip unused Q8_0 activations

- `Qwen3-8B-Q4_K_M` (unsloth): 48-token greedy output **byte-identical** to llama.cpp b12669 CPU.
- **Back-to-back (`llama-bench -t 4 -dev none`):** `pp512 37.10 ± 0.75` vs `27.53 ± 0.89 t/s` (**+35%**), `tg128 8.27 ± 0.15` vs `7.54 ± 0.08 t/s` (**+10%**). Decode streams ~42 GB/s end-to-end; the Q4_K M=1 kernel alone reaches 47.3 GB/s on 4 threads (micro-benchmark, 4096×12288), Q6_K 43.3 GB/s.
- Activation prep now builds Q8_0 only when some consumer of the batch is not a K-quant (`act_mode_`); pure K-quant models skip it. First measurement on Qwen3-8B pp512: `42.68 ± 1.41 t/s`; outputs unchanged (byte-identical). Note: after hours of continuous benchmarking the laptop throttles (Qwen3.5-4B pp512 fell 71.6 → 54.8 t/s over four consecutive identical runs), so late-session numbers are conservative.
- Chunked prompt prefill (`Qwen35RunConfig::prefill_chunk`, default 512): bounds scratch memory for long prompts; synthetic hybrid (with MTP) and MoE tests now prefill in 4-token chunks and still match strict 1-by-1 decoding.

### 2026-12-01 — Qwen3-30B-A3B Q4_K_M (MoE, larger than RAM) vs llama.cpp

- Packed 18.56 GB → 18.95 GB with 3-D expert panels; pack sha256 round trip OK. Loads in ~0.3 s (`HYBRID_MAP`, all 48 layers mapped: pinning whole MoE layers would waste RAM on unused experts). Greedy output fluent; diverges from llama.cpp at char 131 ("longer ones" vs "longer wavelengths"), the expected K-quant rounding difference.
- **Back-to-back (`llama-bench -t 4 -dev none`):** `pp64 64.56 ± 8.06` vs `9.77 ± 1.61 t/s` (**6.6×**; tokens are batched per routed expert). Decode `tg128 4.99 ± 0.32` vs `6.52 ± 3.93 t/s` — not a win: each token touches ~1.2 GB of expert weights, only ~half of the 17.6 GB of experts fits in the page cache, so decode is SSD-bound (~200 ms/token) for both engines, with large run-to-run variance from page-cache state (each engine maps a different file and evicts the other).
- Mapped-MoE soft working-set floor (sized to the RAM budget) cut soft page faults 21,000 → 14,782 per token and steadied timings; throughput unchanged (SSD-bound).
- **Next for Slice 5:** routing-frequency-aware expert residency (pinned hot-expert cache + IoRing reads of misses) — the lever that matters when experts exceed RAM.
- Tried and reverted (no measurable gain): pinning MoE per-layer dense weights in a hot arena (attention 36 → 32 ms/token, within noise, +1.7 s load) and P-core-only dispatch for K-quant matrices under 256 panels (Qwen3-8B decode unchanged, attention 28.6 ms/token is real matmul time on the small q/k/v/o matrices).

---

### 2026-12-01 — Slice 5 Complete: Dual-Class `MoEExpertCache`, `Inkling-2-Mini` & `Qwen3.6-35B-A3B`

- **`MoEExpertCache` (`src/core/moe_cache.{hpp,cpp}`):** Frequency-protected 2-class SLRU expert cache backed by unbuffered `IoRing` DMA slabs + asynchronous next-layer look-ahead prefetch (`--moe-cache-mb`, `--moe-cache-slots`, `--no-moe-spec`), eliminating ~31% Q5_K slot padding on heterogeneous MoEs and giving `3×` access protection to looped layers (`blk.6..17`). Memory governor backoff refined to `7/8` (`1,434–1,569` cached slots, `96.9%–97.1%` hit rate on `Inkling-2-Mini`; `3,371–3,620` cached slots, `93.3%–94.9%` hit rate, `63.8%–66.7%` spec hit rate on `Qwen3.6-35B-A3B`).
- **`Inkling-2-Mini-UD-Q4_K_M` (`inkling2_loop`, commit `9e09613`):**
  - NVFP4 + Q5_K/Q8_0 MoE, ISWA, ShortConv (`[L][C]` pre-transposed AVX2), dynamic router/looped layers (`blk.6..17 × 3`), parallel 2-chain `eval_fp_panel_range`, stack/member scratch (`max_diff = 0.00e+00` in `test_inkling2.exe`).
  - Quality parity vs `llama-completion.exe`: `24/24` tokens byte-identical on `"The capital of France is"`; exact fibonacci sequence (`21 34 55 89 144 233 377 610`).
  - Benchmarks vs `llama-bench`: `pp64: 16.94 ± 0.77 t/s` (`16.93` on `-r 1`) vs `10.84 ± 0.02 t/s` (**+56%–75%**); `tg32: 6.01 ± 0.58 t/s (6.4 peak)` vs `6.29`; `tg128: 5.77 t/s` vs `6.26`.
- **`Qwen3.6-35B-A3B-UD-Q4_K_M` (`qwen35moe`):**
  - 40 layers (`E=2048, H=16, Hkv=2, D=256, Hk=16, Hv=32, NE=256, K=8, F=512`), mixed `{F32, Q8_0, Q4_K, Q5_K, Q6_K}`, sidecar packed (`22,625,521,664` B). `AVX-VNNI == AVX2` bit-exact fluent output (`llama-completion` looped on France prompt while `ramyainfer` produced `" Paris, a city renowned for its iconic landmarks..."`).
  - Back-to-back vs `llama-bench b12669` (`-dev none -t 4`):
    - `pp64 (-r 2)`: **`70.95 ± 7.33 t/s`** (`902 ms`, `100%` cache hit) vs `1.94 ± 0.43 t/s` (**36.6× faster**); `pp64 (-r 1)`: **`46.18`** vs `9.62 t/s` (**4.8×**).
    - `tg32 (-r 2)`: **`6.52 ± 1.62 t/s`** (`runs: 5.4, 7.7`, `3620` slots, `94.9%` hit) vs `4.28 ± 3.38 t/s` (**1.52×–1.80×**).
    - `tg128 (-r 1)`: **`7.60 t/s`** (`131.5 ms/tok`, `3371` slots, `93.3%` hit, `66.7%` spec) vs `3.70 t/s` (**2.05× faster**).

---

### 2026-12-01 — Slice 4 Complete: Zero-SDK Vulkan GPU Compute (`src/gpu_vk/`)

- **Zero-SDK Runtime (`vk_defs.hpp`, `spirv_emit.hpp`, `vk_backend.{hpp,cpp}`):** Dynamically loads `vulkan-1.dll` (`LoadLibraryW`, zero Vulkan SDK build dependency), compiles in-memory SPIR-V 1.0 compute pipelines (`build_spv_matmul_f32` and `build_spv_matmul_q8_0_panel8` matching SoA XOR-0x80 `P_ROWPANEL8`), supports persistent device/UMA buffers, bounded weight caching, and automatic `>64 MiB` `N`-panel chunk splitting.
- **CLI & Model Integration (`--gpu auto|vk|off`):** Wired into `ramyainfer` (`probe`, `run`, `bench`) and dense `Q8_0` prefill dispatch across `Qwen3Model`, `Qwen35Model`, and `Inkling2Model`. `--gpu off` skips `vulkan-1.dll` completely; `--gpu auto` calibrates lazily at `pp >= 32` (`vk` vs CPU AVX-VNNI/AVX2) so discrete GPUs offload automatically while fast UMA CPUs keep native CPU speed (`Intel(R) UHD Graphics: uma=1, vk=16.78ms cpu=1.19ms -> cpu faster`, preserving `pp128 = 524.92 t/s`).
- **`test_slice4.exe` PASS on `Intel(R) UHD Graphics` (`vendor=0x8086, dev=0xa7a8, api=1.4.323, uma=1, vram=8022 MiB`):**
  - `matmul_f32`: `max_err = 4.77e-07..5.72e-05`; `matmul_q8_0_panel8` (incl. odd tail rows & cached weight reuse): `max_err = 5.96e-07..9.54e-06`; chunked `68.0 MiB` (`2 × 4099 × 16384`): `max_err = 2.86e-05`.
  - Microbench `M=64, N=2048, K=2048`: Vulkan `21.69 ms (24.8 GFLOP/s)` vs CPU AVX-VNNI `1.76 ms (304.2 GFLOP/s)`.
  - End-to-end `--gpu vk` vs `--gpu off` **20/20 token-identical** on `Qwen3-0.6B-Q8_0` and `Qwen3.5-0.8B-Q8_0`.
- **Full Regression Suite Verification (all 7 executables exited `0`):** `test_slice1` (`6/6`), `test_slice2_kernels` (`5/5`), `test_slice2` (`4/4`), `test_slice3_kernels` (`10/10`), `test_slice3 --real` (incl. `1e`, `1f`, `Qwen3.5-0.8B-Q8_0`, Bonsai `PQ2_0` & `PTQ1_0`), `test_inkling2`, and `test_slice4`.

### 2026-12-01 14:30 — NVFP4 direct row-lane layout (`P_ROWPANEL8_NVRL`) — verified and committed (Claude takeover)

- Work-in-progress left by Antigravity (new pack type `P_ROWPANEL8_NVRL` = 6, `GenNvfp4RlTile` JIT, interleaved Q8_0 sub-block activations, Inkling attention vectorisation) was reviewed, rebuilt and verified before commit:
  - All suites exit 0: `test_slice1`, `test_slice2_kernels`, `test_slice2`, `test_slice3_kernels` (10/10, incl. NVRL bijection + parity), `test_slice3 --real`, `test_inkling2` (max_diff 0), `test_slice4`.
  - Inkling 16.6 GB repacked to NVRL; pack sha256 round trip OK. Real-model greedy output (`"The capital of France is"`, 24 tokens) **byte-identical to llama.cpp b12669** on both the old and the NVRL layout. Old-layout files still load (legacy `P_ROWPANEL8` NVFP4 path kept).
  - NVRL vs old layout (same session): `pp64 43.14 ± 0.96` vs `17.07 ± 2.21 t/s`, `tg32 4.49 ± 0.20` vs `2.49 ± 1.14 t/s`.
- **Back-to-back vs llama.cpp b12669 (`-t 4 -dev none`):** `pp64 35.39 ± 3.12` vs `7.10 ± 0.42 t/s` (**5.0×**); `tg32 3.17 ± 0.06` vs `4.27 ± 0.75 t/s` — decode still behind: the 16.6 GB model exceeds RAM, decode is expert-I/O bound and sensitive to cache state (llama.cpp ran first and owned the page cache). Next: improve decode expert residency/prefetch for Inkling.

### 2026-12-01 (afternoon) — MoE decode beyond RAM: diagnosis; look-ahead expert prefetch made opt-in

- **Inkling 2 Mini decode profile** (`--profile`, warm, default cache 4.5 GB): ~205 ms/token = expert I/O wait 65 + expert compute 62 + attention 48 + LM head 10. Hit rate 94.4% (~21 misses/token × 4.5 MB).
- **Cache capacity is the dominant lever:** `--moe-cache-mb` 4532 → 5596 → 6598 MiB gave `tg64 4.88 → 5.73 → 6.47 t/s` (hit 94.4 → 96.1 → 97.0%, I/O wait 65 → 40 → 31 ms). The automatic size keeps the 1.6 GB desktop headroom on purpose, so the default stays; users with free RAM can raise `--moe-cache-mb`.
- **Look-ahead (router pre-evaluation) prefetch was a net loss:** only ~34% of speculative reads were used; the rest competed with demand reads for SSD bandwidth and evicted useful experts (throughput fell run over run). Alternating A/B, `-n 128 -r 3` Inkling: spec ON `4.53 ± 1.65`, `3.56 ± 0.11` vs OFF `5.26 ± 0.36`, `4.85 ± 0.56 t/s`; Qwen3.6-35B-A3B `-n 96 -r 2`: ON `2.83`, `3.08` vs OFF `3.41`, `3.39 t/s`. It is now opt-in (`--moe-spec`; `--no-moe-spec` still accepted). Outputs unchanged (Inkling still byte-identical to llama.cpp); all 7 suites pass, cache tests still exercise the prefetch path explicitly.
- Absolute numbers drift down over a long session (thermal throttling; same config 6.56 → 3.56 t/s across the session), so only alternating A/B comparisons are used for decisions.

### 2026-12-01 (afternoon) — Expert-cache misses read through the OS file cache (llama.cpp's mmap advantage, kept our pinned cache)

- **Diagnosis:** late in the session the NVMe drive had throttled to ~0.8 GB/s at 1 MiB reads (`bench-io`; 3.4 GB/s at session start), and our decode fell to 2.5 t/s while llama.cpp held ~4.2 t/s: llama.cpp reads experts through mmap, so its pages stay in Windows standby memory (all free RAM, persists across runs), while our cache read misses unbuffered from the SSD every time and started cold in each process.
- **Change:** expert-cache misses now use a second, buffered handle (`FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`, same aligned IoRing requests); dense weights keep the unbuffered handle. Two levels: our frequency-protected pinned cache, then the OS standby list. `--moe-unbuffered` restores the old path.
- **Alternating A/B (`-n 128 -r 2`, Inkling):** buffered `7.59 ± 0.79` (I/O wait 12 ms) vs unbuffered `5.97 ± 0.27 t/s` (64 ms); second pair `5.02 ± 0.84` vs `4.86 ± 0.77`. Qwen3.6-35B-A3B (`-n 96 -r 2`): `3.63 ± 0.46` vs `3.32 ± 0.65 t/s`. Same bytes are read, outputs unchanged (Inkling still byte-identical to llama.cpp); all 7 suites pass.

### 2026-12-01 (afternoon) — Expert cache gives memory back under pressure (elastic shrink); aggressive sizing rejected

- `MoEExpertCache::shrink(bytes)`: decommits never-used capacity first, then the coldest slots (probation, then protected tails) into a retired tier, keeping at least `max(2·K, 8)` live slots; protected/probation caps rescaled. Both MoE models call it between tokens (rate-limited to 250 ms) when Windows' available RAM falls below `max(512 MB, RAM/32)`, and log what they released. `Qwen35Model::release_moe_cache()` exposes it.
- New `test_slice3` check (Q8_0 and Q4_K experts): shrinking the cache to its minimum mid-decode leaves tokens unchanged (3.38 → 1.69 MiB, 2.06 → 1.03 MiB).
- Tried and rejected: sizing the cache with a ~0.8 GB reserve instead of the 1.6 GB desktop headroom (6.0–6.2 GB cache). Alternating A/B vs the old 5.4 GB size was mixed (4.85 vs 4.42, then 3.46 vs 4.51 t/s): near-zero available memory slowed even attention (40 → 70 ms/token) and squeezed out the OS standby cache that buffered misses use. Auto sizing keeps the headroom; the shrink hook remains as a safety net (it fired once in testing, releasing 283 MiB).
- All 7 suites pass; Inkling greedy output still byte-identical to llama.cpp.

### 2026-12-01 (afternoon) — Fix: expert cache silently disabled when a model is reloaded right after a previous run

- **Bug:** cache sizing sampled available RAM once. Starting a run right after the previous process exited (Windows still reclaiming its ~6 GB) could size the cache tiny or disable it entirely, silently: Inkling decode fell to 1.7 t/s with `moe hit=0/0` (normal ~6.5 t/s in the same session).
- **Fix:** sizing re-samples every 200 ms while the RAM budget is still rising (one extra check when settled, at most ~3 s), and a disabled cache is now reported on stderr. Verified with three back-to-back Inkling loads: 1315 / 1333 / 1359 slots (~5.9 GB), load ~2.7 s each, none disabled. All 7 suites pass; Inkling output still byte-identical to llama.cpp.
- Note: the laptop switched to battery power during this session (BatteryStatus 1, ~90%); performance numbers taken while on battery are invalid and benchmarking is paused until AC power returns.

### 2026-12-01 (afternoon) — MoE-beyond-RAM decode ahead of llama.cpp (throttled SSD; see the healthy-SSD re-measurement below)

All of today's MoE changes together (opt-in look-ahead prefetch, buffered expert misses, settled cache sizing, shrink under pressure), `llama-bench b12669 -t 4 -dev none`, `tg64 -r 2`:

| Model | Ours | llama.cpp | Conditions |
|---|---|---|---|
| Inkling-2-Mini UD-Q4_K_M | `6.88 ± 0.80`, `6.19 ± 0.64` | `2.91 ± 1.84`, `3.14 ± 1.87` | alternating ours/llama ×2 |
| Inkling-2-Mini UD-Q4_K_M | `7.13 ± 1.65`, `7.18 ± 2.88` (runs up to 9.2) | `2.84 ± 2.18`, `2.85 ± 2.21` | each engine twice in a row (warm page cache for llama.cpp) |
| Qwen3-30B-A3B Q4_K_M | `9.46 ± 4.69`, `8.04 ± 5.49` (runs up to 12.8) | `2.92 ± 1.32`, `3.18 ± 2.27` | alternating ours/llama ×2 |

Earlier today llama.cpp reached 4.3–4.9 t/s on Inkling; the NVMe drive has since throttled (~0.8 GB/s at 1 MiB), which hurts llama.cpp's page-fault-driven reads far more than our cached/batched path. Variance is large for both engines; the ranking held in every pair.

### 2026-12-01 16:40 — Re-measured after a reboot (SSD healthy again: 3.15 GB/s at 1 MiB, on AC)

The previous entry's margins were inflated by the throttled SSD (it hurt llama.cpp's page-fault reads far more than our cache). With the drive healthy, alternating ours/llama ×2, `tg64 -r 2`:

| Model | Ours | llama.cpp b12669 |
|---|---|---|
| Inkling-2-Mini UD-Q4_K_M | `5.30 ± 0.16`, `6.36 ± 0.18` | `4.80 ± 1.12`, `5.01 ± 0.77` → **+10–27%** |
| Qwen3-30B-A3B Q4_K_M | `11.38 ± 3.16`, `7.44 ± 5.73` | `3.18 ± 1.16`, `2.65 ± 2.25` → **~2.8–3.5×** |

README updated to these numbers.

### 2026-12-01 (evening) — Qwen3.6-35B-A3B decode re-measured; attention-projection investigation

Qwen3.6-35B-A3B UD-Q4_K_M, healthy SSD (3.4 GB/s at 1 MiB), on AC, `tg64 -r 2`, alternating with `llama-bench b12669 -t 4 -dev none`: ours `6.24 ± 0.74`, `6.63 ± 1.60`, `7.66 ± 3.05`, `6.58 ± 4.25` t/s vs llama.cpp `4.48 ± 1.44`, `1.93 ± 0.97` t/s (**~1.5–3.4×**). The README row (older tg32/tg128 numbers from a throttled-SSD session) now shows these.

Inkling decode attention profile (per virtual layer, 48 per token): projections 0.70 ms, O-proj 0.30 ms, input mixing/control/norm 0.12 ms, conv/clip/KV 0.01 ms, attention core 0.03 ms. The projections and O-proj stream Q8_0 weights at ~30 and ~25 GB/s in the model; a standalone micro-benchmark (12 distinct layers, M=1) reproduces 31–47 GB/s, while one large 60 MB Q8_0 GEMV streams at 50–54 GB/s. Tried and rejected (no consistent gain, within run-to-run noise of ±20%): other P/E chunk sizes and E-core cutoffs, and guided (shrinking) chunk scheduling.

### 2026-12-01 (night) — Prefill attention: correctness fix at chunk boundaries + fast path for GQA 4/8; `bench -d`

- **Bug fixed:** in `attn_prefill_avx2`'s 8-head fast path (then only GQA 2, i.e. Qwen3-0.6B), a query row with no visible keys in a later 256-key chunk got `alpha = beta = 0`, zeroing its accumulated output. It triggers when a query block straddles a chunk boundary, i.e. when the prefill starts at a position that is not a multiple of 4 (continued multi-turn context). Measured error before the fix: max |diff| 0.065 (GQA 2, pos0 = 1, 300 tokens). New test in `test_slice2_kernels` [4]: prefill vs the scalar decode reference over GQA 2/4/8, head dims 128/256, pos0 in {0, 1, 3, 250}, 9 and 300 tokens; max diff now 1.2e-7.
- **Speed:** the 8-head fast path now covers any block of 8 query heads (GQA 2 → 4 tokens, GQA 4 → 2 tokens, GQA 8 → 1 token), so Qwen3.5/3.6, Qwen3-8B and Qwen3-30B-A3B no longer fall back to the per-dot scalar path. Qwen3.5-0.8B `pp512 @ d4096`: attention 1214 → ~470 ms per run.
- **`ramyainfer bench -d N`** (llama-bench semantics): N context tokens are prefilled untimed before every timed pp/tg run.

Back-to-back vs `llama-bench b12669 -t 4 -dev none`, same `-d`:

| Model | Test | Ours | llama.cpp |
|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M | `pp512 @ d4096` | `353.64 ± 68.34`, `314.86 ± 16.78` (was `190–219` before the fast path) | `219.82 ± 0.10`, `233.03 ± 6.80` |
| Qwen3.5-0.8B Q4_K_M | `tg32 @ d4096` | `49.34 ± 0.04` | `40.46 ± 1.68` |
| Qwen3-0.6B Q8_0 | `pp512 / tg32 @ d4096` | `143.85 ± 2.75` / `31.47 ± 8.11` | `101.14 ± 1.78` / `14.76 ± 0.54` |
| Qwen3-8B Q4_K_M | `pp512 / tg32 @ d2048` (2 alternating pairs) | `28.83 ± 5.40` / `6.24 ± 0.42`; `32.21 ± 3.43` / `7.37 ± 0.36` | `25.31 ± 0.03` / `5.51 ± 0.25`; `23.28 ± 0.15` / `5.56 ± 0.02` |

### 2026-12-01 (night) — First head-to-head with Strata (CPU-only Inkling engine)

Strata (github.com/Niko1221/Strata, MIT, C++) has a CPU-only backend in its Inkling engine (`strata-inkling --cpu`) that reads the same Unsloth GGUF we use. Built from source on this laptop with MSVC + OpenMP (`/arch:AVX2`/`AVX512` per target, `-openmp`), CUDA off. Same file `Inkling-2-Mini-UD-Q4_K_M.gguf`, prompt 64 / gen 64, alternating:

| Engine | Prefill | Decode |
|---|---|---|
| Strata `--bench --cpu` | 1.5–1.6 t/s | 0.8–1.3 t/s (0.3 on a 32-token run) |
| ramyainfer | 30.98 t/s | 5.88 t/s |

Strata's peak working set was only 1.93 GB (4.77 GB private): its experts are memory-mapped and re-faulted from the SSD every token. Its docs ask for 16–32 GB of RAM for Inkling on CPU, so this 16 GB laptop with a 16.6 GB model is outside what its CPU path is built for. Its intended setup is a discrete GPU holding the trunk and an expert cache in VRAM with all experts in RAM, and no GPU was available here to test that.

### 2026-12-01 (night) — Linux port (for Colab / cloud GPUs)

The engine now builds and runs on x86-64 Linux from the same sources; Windows code paths are unchanged.

- `src/platform/os.hpp`: `<windows.h>` on Windows; elsewhere a small Win32-on-POSIX shim (`posix_win32.{hpp,cpp}`) for the subset used by the loaders/packer/models (file I/O, mappings, VirtualAlloc/Protect, QPC, process counters, UTF-8).
- Native Linux code for the parts that matter: `io_engine_posix.cpp` (pread worker pool, O_DIRECT with page-cache fallback, same async begin/finish API), futex parking + sysfs topology (incl. hybrid `cpu_core`/`cpu_atom`) in the thread pool, `/proc/meminfo` memory governor with transparent huge pages for hot/cache arenas, portable SHA-256, cpuid/xgetbv, dlopen'd `libvulkan.so.1`, BSD sockets for `serve`.
- JIT kernels are emitted for the Windows x64 ABI. On Linux every finalized kernel is entered through a generated System V → Win64 adapter (7 integer args, shadow space; all kernel signatures are integer/pointer only), so the kernels stay bit-identical.
- Build: `-march=x86-64-v3 -ffp-contract=off` (no FMA contraction in scalar code).
- Tests: model paths via `RI_MODELS_DIR` (`tests/test_paths.hpp`), forward-slash relative paths.

Results under WSL2 (Ubuntu 26.04, GCC 15.2, 7 GB RAM): all 7 suites pass. Highlights: JIT Q8_0 matmuls bit-exact vs reference (AVX-VNNI and AVX2), Qwen3-0.6B 60-token greedy byte-identical to llama.cpp, Ternary-Bonsai 27B PQ2_0/PTQ1_0 byte-identical to the PrismML goldens, Inkling2 synthetic parity, Vulkan backend tests.

Finding: Qwen3.5-0.8B's greedy text is not stable across platforms even for llama.cpp b12669 itself (Windows/MSVC and Linux/GCC+glibc print different continuations from the same prompt), because the model sits on near-ties that flip with last-bit libm/compiler differences. On Linux, test 1b therefore teacher-forces llama.cpp's own Linux output: 61/64 tokens are our argmax and the other 3 are near-ties (worst logit gap 0.14). Tried and dropped: double-precision "deterministic" exp/tanh/log1p — it made Windows and Linux agree with each other but broke the byte-exact Windows parity with llama.cpp (which uses the platform libm).

### 2026-12-01 (night) — CUDA backend, stage 1 (unvalidated on hardware)

- `src/gpu_cuda/cuda_driver.*`: CUDA driver API loaded at run time (`nvcuda.dll` / `libcuda.so.1`); no toolkit dependency.
- `src/gpu_cuda/kernels/matmul.cu` → `kernels_ptx.inc` via `scripts/gen_cuda_ptx.py` (NVRTC + ptxas from pip wheels): `q8p8_gemm` (64x64 tiles over the P_ROWPANEL8 Q8_0 layout, dequantize-on-load), `q8p8_gemv` (warp per row, up to 8 activation rows), `f32_gemm`. compute_75 PTX; ptxas OK for sm_75/80/86/89/90/120 (32–79 registers, 17 KB smem).
- `src/gpu_cuda/cuda_backend.*`: best-device pick, PTX JIT, VRAM-budgeted LRU weight cache, pinned staging. Wired in behind the existing GPU front-end: `GpuMode::Cuda` (`--gpu cuda`); `auto` tries CUDA first, then Vulkan. `probe` reports CUDA and Vulkan separately.
- `tests/test_cuda.cpp`: all kernels vs a CPU reference (partial panels, odd M, M = 1..8 GEMV, K % 32 != 0 for F32) + GB/s vs theoretical peak; skips without an NVIDIA GPU.
- `notebooks/colab_ramyainference.ipynb`: build, `test_cuda`, Linux correctness gates, CPU vs CUDA benchmarks, optional llama.cpp CUDA comparison.

Not yet verified: kernel correctness and speed on a real NVIDIA GPU (none on the dev machine). Both builds skip CUDA cleanly; all 7 suites still pass on Windows and Linux.

### 2026-12-02 — Looped Qwen3.8-27B adapter: MTP under the loop, speed, quality defaults

- The published adapter (`ckpt_final`, `v3.1/ckpt_200`, SHA-256 checked) runs unchanged; the engine implements its forward pass (port of `looped_qwen38.py`). LoRA factors are permuted from HF grouped to the engine's tiled DeltaNet V-head order at load.
- Head-order check (teacher-forced NLL, Bonsai PTQ1_0, T=2, 222 tokens): grouped->tiled 0.7389, no permutation 0.7403, inverse 0.7436; stock T=1 0.7476. Small margins (the V-head LoRAs are a subset of the adapter), consistent with the derivation.
- Speculative decoding under the loop: eval and batched verify share `run_trunk()`; deferred DeltaNet commit/replay covers every (layer, pass) state slot. Test 1g: MTP/suffix speculative == non-speculative == strict 1-by-1 at T=2,3, Bonsai-style and stock-style synthetic models.
- Adapter math parallelized for decode (per-row instead of per-token): T=2 decode 3.70 -> 4.10 t/s.
- Defaults from the adapter authors' Hard-18 grid: T=2 + LoopCD 0.25 for Prism 1.76-bit Bonsai, T=3 + LoopCD 0.15 otherwise.

Bonsai 27B PTQ1_0, 160-token decode (one run each): T=1 5.18 / 6.41 t/s (spec off / MTP), T=2 4.10 / 4.88, T=3 MTP 4.03. MTP acceptance unchanged under the loop (104/194 vs 105/191).
GSM8K-style x6 (greedy, thinking): 6/6 at T=1, 2, 3; mean thinking tokens 139 / 135 / 152 — not discriminative.

### 2026-12-02 — Adapter authors' tuned MTP head (`--mtp-head`)

- Loads HF-layout MTP heads (`mtp.fc`, `mtp.layers.0.*`, `mtp.norm`, `mtp.pre_fc_norm_*`; BF16/F16/F32) in place of blk.N: matrices -> Q8_0 row panels, norms -> F32 with +1 folded when zero-centered (same >5%-negative probe as the authors' mlx-serve plugin), pinned in RAM. Seeded with the pre-output-norm hidden state (the authors' `mtp_pre_norm` default; llama.cpp's GGUF MTP uses post-norm), `--mtp-postnorm` to flip. `model-mtp.safetensors` SHA-256 matches the published sum.
- Test 1g: replacement head (pre- and post-norm, folded and unfolded norms) keeps speculation lossless at T=2,3.
- Bonsai 27B PTQ1_0, 200-token reasoning decode, one run each: T=2 + Bonsai MTP 127/257 accepted; tuned head 118/281 (pre-norm) and 121/275 (post-norm), 4.74 / 4.81 t/s; T=1 + tuned head 117/290 vs Bonsai MTP 127/264. The tuned head (calibrated on full-precision Qwen3.8 states) is worse than Bonsai's own ternary head on Bonsai, and each draft step reads 451 MB instead of a ternary layer, so it stays opt-in.
- Repeated alternating runs (Bonsai MTP): T=2 MTP 4.76 / 4.79 t/s, T=2 no-spec 3.58 / 3.81, T=1 MTP 7.11 / 5.59 (thermal variance on this laptop is +-15%; an earlier single T=2 MTP reading of 6.21 t/s was an outlier).

### 2026-12-02 — Native PTQ1_0 (base-3) CPU kernel: measured, rejected

Bonsai decode profile (PTQ1_0 repacked to 2-bit PQ2 panels, 6.9 GB read per token): 179 ms/token = FFN 109 + DeltaNet 51 + attention 13 + LM head 7 ms; ~38 GB/s effective, ~70% of this laptop's ~54 GB/s (ceiling ~8 t/s for the 2-bit layout). Pinned vs memory-mapped layers cost the same once the file is cached (2.70 vs 2.75 ms/layer), so pinning more of the model does not help.

Research decision D3 asked whether decoding PTQ1_0 natively (1.75 bpw, 5.70 GB/token, 21% fewer bytes) beats the lossless 2-bit repack. Micro-benchmark on the Bonsai FFN shape (17408 x 5120, M = 1, AVX-VNNI intrinsics, 2 rows per 256-bit op, trit = (v > 85) + (v > 170) with v = q * 3^n mod 256): correct (rel err 1.8e-7) but 1.06-1.48 ms (13-18 GB/s) vs 0.46-0.69 ms (35-52 GB/s) for the current PQ2 panels — 1.8-2.3x slower; one thread decodes only 4.3 GB/s of base-3 data, so decode would become compute-bound on 4P+4E AVX2 cores. Rejected for the CPU. Base-3 decoding is cheap on GPUs, where the 21% smaller layout also saves VRAM (5.7 vs 6.9 GB for Bonsai), so the native layout is a candidate for the CUDA path.

### 2026-12-02 — CUDA on a Colab T4: GEMV results, llama.cpp baseline, whole-model GPU decode (unvalidated)

T4 measurements (`test_cuda`, kernel time from CUDA events, 14336 x 4096 Q8_0 = 60 MiB, ~320 GB/s peak):

| Kernel | Before | Now |
|---|---|---|
| GEMV, 1 activation row (v1 warp per row / v2 warp per panel / v3) | 37 GB/s / 185 GB/s | **232 GB/s (73%)** |
| GEMV path, 4 activation rows | 16 GB/s (was routed to the GEMM) | **222 GB/s (69%)** |
| GEMM, 64 rows (fp32 FMA) | 2.58 TFLOP/s | 2.48 TFLOP/s |

GEMV v3: each lane covers one 8-column segment of a K-block for all 8 rows of its panel, so activations are read once per 8 rows; GEMV is used for up to 8 activation rows. CPU-emulated before the run; all CUDA correctness checks passed on the T4.

llama.cpp (build e5cd6e3, CUDA, same T4, Qwen3-0.6B Q8_0): pp256 6576 t/s and tg64 201 t/s with `-ngl 99`; pp256 1136 t/s and tg64 10.9 t/s with `-ngl 0`. Our engine offloaded only prefill matmuls, so decode ran on Colab's 2 vCPUs.

Whole-model GPU decode for dense Qwen3 (`src/gpu_cuda/cuda_decoder.*`, `kernels/decode.cu`):
- All weights (Q|K|V and gate|up concatenated so each is one GEMV), the BF16 KV cache (CPU layout) and activations live in VRAM. Per token: embedding row up, logits down.
- Kernels: RMSNorm, fused residual-add + RMSNorm, Q/K norm + NeoX RoPE + KV append, single-query GQA attention (16 warps, online softmax, merged in shared memory; head_dim 64/128/256), SwiGLU, plus the Q8_0 GEMV.
- The token position is read from device memory, so the ~280 launches per token are captured once into a CUDA graph and replayed (`RI_CUDA_GRAPH=0` disables graphs, `RI_CUDA_DECODE=0` disables GPU decode).
- KV hand-off: prefill and speculative-verify batches stay on the CPU path; the model copies the missing KV positions to or from VRAM when the other side needs them.
- Prefill matmuls reuse the decoder's VRAM copies of the weights instead of caching a second set.
- Used with `--gpu cuda` when the whole model fits in free VRAM (else CPU decode, reason shown in the gpu status line). Opt-in until validated on hardware; `auto` will use it afterwards.
- Checks so far: attention kernel CPU-emulated against a plain softmax reference (head_dim 64/128/256, contexts 1-300 including warp-boundary tails); PTX assembles for sm_75-sm_120 with no spills. `test_cuda` [4] compares GPU decode against the CPU engine on Qwen3-0.6B (greedy agreement, logit error, KV hand-off both ways) and reports GPU tok/s; it has not yet run on NVIDIA hardware.


### 2026-12-03 — Bug fix: Inkling 2 Mini gave garbage for prompts longer than ~5 tokens

**Symptom.** Chat-templated Inkling prompts, and any plain prompt where one expert received 6 or more prompt tokens in a prefill batch, produced garbage ("PhenomenonPeters..."). Example: llama.cpp b12669 continues `The quick brown fox jumps` with ` over the lazy dog.`, ours did not. Earlier llama.cpp parity checks used the 5-token prompt `The capital of France is`, which never put 6 tokens on one expert, so they passed.

**Cause.** The JIT NVFP4 row-lane tile (`GenNvfp4RlTile`) was generated for 1-6 tokens. At 6 tokens, its scratch registers (YMM13/14) are the same registers that hold the FP4 lookup table and the 0x0F mask, so both were overwritten inside the loop. Tiles of 1-5 tokens are correct. The kernel test did run M = 6, 7 and 13, but on a mismatch it printed a message and `continue`d instead of failing.

**Fix.**
- The tile is now capped at 5 tokens.
- The test now fails on any mismatch. It was confirmed to fail with the old 6-token cap (`M=6 got=-478.9 ref=80.07`) and to pass with the fix.

**Verification.**
- Batched prefill now equals token-by-token decode for every chunk size (1-6 and the whole 22-token prompt).
- A 48-token greedy continuation of a 22-token prompt is byte-identical to llama.cpp b12669.
- Inkling's own chat format works: the model thinks, answers `4`, and stops at `<|content_model_end_sampling|>`.
- All 7 suites pass.
- Only NVFP4 weights (Inkling 2 Mini experts) used this tile. K-quant and PQ2 tiles allocate registers sequentially with a bound check and are unaffected.

**Inkling numbers re-measured with the fix** (`-p 64 -n 32 -r 2`, ours, then llama.cpp `-t 4`, then ours):

| | pp64 | tg32 |
|---|---|---|
| ours | 38.98 ± 4.01 / 32.06 ± 1.71 t/s | 7.49 ± 1.01 / 4.72 ± 1.81 t/s |
| llama.cpp b12669 | 9.99 ± 0.19 t/s | 5.13 ± 0.76 t/s |

Our second run followed llama.cpp, which had taken over the page cache. Our earlier prefill numbers (pp64 ~35 t/s) were measured with the broken 6-token tile, but the fixed kernel is as fast.

Also new: `ramyainfer tokenize -m <model> -p "text"`, which prints token ids like llama-tokenize. Our Inkling tokenization matches llama-tokenize exactly on the prompts above.
