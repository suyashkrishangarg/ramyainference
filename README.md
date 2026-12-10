# ramyainference (`winfer`)

A Windows-first, C++20 LLM inference engine designed from bare-metal physics to run dense, hybrid Gated DeltaNet, ternary (`PQ2_0` / `PTQ1_0`), and MoE models up to ~40B parameters with **zero silent quality loss** and **maximum hardware bandwidth utilization**.

> Built on custom **Xbyak runtime x86-64 JIT kernels** (AVX-VNNI + non-VNNI AVX2), **Zero-SDK Vulkan SPIR-V GPU compute** (`--gpu auto|vk|off`), **Windows 11 `IoRing` async unbuffered I/O**, **dual-class `MoEExpertCache`**, **zero-idle hybrid P/E scheduling**, **crash-safe SoA `.packed` containers**, and **lossless speculative decoding** (`SuffixDecoding` + `MTP`, also lossless under sampling).

---

## Start here (no experience needed)

1. **Download** `ramyainfer-windows-x64.zip` (or the Linux `.tar.gz`) from the [Releases page](https://github.com/suyashkrishangarg/ramyainference/releases), right-click it and choose **Extract All**.
2. **Double-click `ramyainfer.exe`.** It offers to download a model (the AI's "brain", once). Type `y` and press Enter.
3. **Type your question** and press Enter. Everything runs on your computer; nothing you type is sent anywhere.

Prefer your web browser? Open a terminal in that folder and type `ramyainfer web`. Want a bigger model? `ramyainfer pull` lists them and shows which fit your computer.

The [Guide](GUIDE.md) explains every step in plain words, what to do if something goes wrong, and how to build the program yourself if the Releases page is still empty.

| Command | What it does |
|---|---|
| `ramyainfer chat` | chat in the terminal (`--think low` to let it reason first, `/image photo.jpg` to show it a picture, Ctrl+C stops an answer) |
| `ramyainfer web` | chat in your browser, with llama.cpp's chat page built in (chat list, pictures, thinking control, skip reasoning, stop, edit, regenerate) |
| `ramyainfer serve` | server for other apps: OpenAI (`http://127.0.0.1:8080/v1`, chat and Responses), Anthropic (`/v1/messages`) and Ollama APIs, llama-server extras (`reasoning_content`, `timings`, `/props`, `/tokenize`) |
| `ramyainfer pull [name]` | list / download tested models (with their vision file), or any GGUF on Hugging Face: `pull unsloth/Qwen3.5-4B-GGUF:Q8_0` |
| `ramyainfer run`, `bench`, `tokenize` | raw prompts, benchmarks, token ids |

---

## Slices 3–5 Status: MoE (>RAM), Hybrid Qwen3.5, Ternary Bonsai 27B, Inkling-2-Mini & Vulkan GPU

Decode on MoE models larger than RAM depends on expert reads from the SSD and varies strongly with cache state (± up to 2–5 t/s between runs); our two-level expert cache (pinned frequency-protected arena + OS standby via buffered reads) keeps it ahead of llama.cpp's mmap, by a much wider margin when the SSD throttles. All numbers are measured back-to-back on Windows 11 x64 (`i5-13420H` 4P+4E, 16 GiB DDR5-4800, Intel UHD Graphics, NVMe SSD; CPU `-t 4` for reference engines); details and full verification logs in [progress.md](progress.md).

| Model | Arch / Format | Test | ramyainfer | Reference engine (`llama.cpp`) | Delta |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3.6-35B-A3B** (MoE > RAM) | `qwen35moe` / UD-Q4_K_M | `pp64` (cold, `-r 1`) | **46.18 t/s** | 9.62 t/s | **4.8×** |
| **Qwen3.6-35B-A3B** (MoE > RAM) | `qwen35moe` / UD-Q4_K_M | `tg64` | **6.24–7.66 t/s** | 1.93–4.48 t/s | **~1.5–3.4×** (healthy SSD, alternating runs; high variance, I/O bound) |
| **Inkling-2-Mini** (Looped MoE > RAM) | `inkling2_loop` / NVFP4+Q5_K | `pp64` / `tg32` | **32.06–38.98** / **4.72–7.49 t/s** | 9.99 / 5.13 t/s | **3.2–3.9×** / **−8% to +46%** (2026-12-03, ours–llama.cpp–ours; our second run followed llama.cpp's use of the page cache; prefill re-measured after the 6-token kernel fix) |
| **Qwen3-30B-A3B** (MoE > RAM) | `qwen3moe` / Q4_K_M | `pp64` / `tg64` | **64.56** / **7.44–11.38 t/s** | 9.77 / 2.65–3.18 t/s | **6.6×** / **~2.8–3.5×** (healthy SSD, alternating runs) |
| **Ternary-Bonsai-2.5-27B** | `qwen35` / `PQ2_0` | `pp64` / gen (MTP) | **23.44** / **8.45 t/s** | 10.45 / 3.82 `tg32` (PrismML) | **2.2× / 2.2×** |
| **Ternary-Bonsai-2.5-27B** | `qwen35` / `PTQ1_0` | `pp64` / `tg32` | **17.54** / **5.09 t/s** | 2.32 / 1.68 (PrismML) | **7.6× / 3.0×** |
| **Qwen3-8B** | `qwen3` / Q4_K_M | `pp512` / `tg128` | **37.10** (`42.68`) / **8.27 t/s** | 27.53 / 7.54 t/s | **+35% / +10%** |
| **Nanbeige4.3-3B** (2 loops, full quality) | `nanbeige` / BF16 | `pp512` / `tg64` | **20.13** / **3.44 t/s** | 9.56 / 3.35 t/s | **2.1× / +3%** (2026-12-10, llama.cpp built from source the same day; generation is memory bound) |
| **Nanbeige4.3-3B** | `nanbeige` / Q4_K_M | `pp512` / `tg64` | **39.95** / **9.11 t/s** | 26.55 / 8.64 t/s | **+50% / +5%** |
| **Nanbeige4.3-3B** (long context) | `nanbeige` / Q4_K_M | `pp512 @ d2048` | **26.25 t/s** | 19.27 t/s | **+36%** |
| **Qwen4-35B-A3B** (MoE > RAM, 35 GB on 16 GB) | `qwen4exp` / UD-Q4_K_M | 4,671-token prompt + 12 tokens, whole request (QSA sparse attention active) | **133 s** | 549 s (prefill 9.9 t/s) | **4.1×** (2026-12-10; same answer, max logprob gap 0.07) |
| **Qwen4-35B-A3B** (MoE > RAM) | `qwen4exp` / UD-Q4_K_M | decode | **~2.0 t/s** | 0.09 t/s cold / ~0.95 t/s warm | **2–20×** (I/O bound, varies with cache state) |
| **Qwen3.5-4B** | `qwen35` / Q4_K_M | `pp512` / `tg128` | **84.24** / **14.13 t/s** | 56.18 / 12.04 t/s | **+50% / +17%** |
| **Qwen3.5-0.8B** | `qwen35` / Q4_K_M | `pp512` / `tg128` | **514.87** / **67.47 t/s** | 350.06 / 57.45 t/s | **+47% / +17%** |
| **Qwen3.5-0.8B** | `qwen35` / `Q8_0` | `pp512` / `tg128` | **394.09** / **51.70 t/s** | 238.80 / 41.69 t/s | **+65% / +24%** |
| **Qwen3.5-0.8B** (long context) | `qwen35` / Q4_K_M | `pp512` / `tg32` `@ d4096` | **315–354** / **49.34 t/s** | 220–233 / 40.46 t/s | **+35–50% / +22%** |
| **Qwen3-8B** (long context) | `qwen3` / Q4_K_M | `pp512` / `tg32` `@ d2048` | **28.83–32.21** / **6.24–7.37 t/s** | 23.28–25.31 / 5.51–5.56 t/s | **+14–38% / +13–33%** |

- **Quality & Correctness Gates (7/7 test binaries passed):** Bonsai 27B (`PQ2_0` and `PTQ1_0`), `Qwen3-8B-Q4_K_M`, `Qwen3.5-0.8B-Q8_0`, `Qwen3-0.6B-Q8_0`, and `Inkling-2-Mini` (`24/24` tok) greedy outputs match reference engines, and Vulkan `--gpu vk` is 20/20 token-identical to CPU `--gpu off`.
- **Inkling-2-Mini fix (2026-12-03):** prompts that sent 6 or more tokens to one expert in a prefill batch (most chat prompts) gave garbage because the 6-token NVFP4 kernel tile overwrote two constant registers. Fixed and covered by a test that now fails on any mismatch; a 22-token prompt's 48-token greedy continuation is byte-identical to llama.cpp, and batched prefill equals token-by-token decode. Earlier parity checks used a 5-token prompt and missed it (details in [progress.md](progress.md)).
- **Supported Formats:** `Q8_0`, `Q4_0`, `PQ2_0`, `PTQ1_0`, `Q4_K`, `Q5_K`, `Q6_K`, `NVFP4`, `F32`/`BF16`.
- **Supported Architectures:** `qwen3`, `qwen35` (Gated DeltaNet hybrid, MTP, Prism Hadamard, tied/untied heads), `qwen3moe`, `qwen35moe`, `inkling2`, `inkling2_loop`.
- **Chat, web UI and OpenAI server for every supported model (incl. Inkling 2 Mini):** `chat` (terminal), `web` (llama.cpp's prebuilt chat UI, MIT, embedded; our small page at `/lite`), `serve` (`/v1/chat/completions` and `/v1/completions` with streaming, `stop`, sampling, `reasoning_content`, live `timings`, skip-reasoning control, prompt-prefix reuse; llama-server-style `/props`, `/slots`, `/tokenize`, `/detokenize`, `/health`, `/v1/models`), plus Ollama's `/api/chat`, `/api/generate`, `/api/tags`, `/api/show` so Ollama apps work unchanged.
- **Persistent prompt cache (`--prompt-cache DIR`):** a long prompt is read once; later prompts that start the same way, also after a restart, resume from disk. Same output; first word 70–125x sooner for a new question about a 2,700-token document.
- **JSON output and repetition control:** JSON Schema / `json_object` / GBNF grammars force valid structured output (also with thinking on); repeat, presence and frequency penalties and DRY; OpenAI-style `logprobs` with up to 20 alternatives per token. All keep speculative decoding lossless.
- **Draft-model speculative decoding:** a small Qwen3.5 model drafts, the big one verifies a batch at once; output identical. Qwen3.5-9B: 7.6 -> 11.8 t/s in `run`, 1.15–1.5x in chat depending on the text. On by default in `chat`/`serve` where it pays off (`--draft auto`).
- **DFlash block drafting (z-lab):** a 6-layer drafter reads 8 tapped target layers and proposes up to 16 tokens per pass (GGUF `dflash` arch or z-lab safetensors; `pull-dflash` fetches it). Q8_0 weights, AVX2 attention over a context ring, adaptive block size from a measured cost model, MTP head as the prose fallback; lossless (tested greedy + sampling, follow-up turns). Qwen3.5-4B Q4_K_M code 14.1 -> 31.4 t/s, 9B code 7.8 -> 15.4 t/s. DFlash2 (conv + selector) is implemented but not yet checked against a real DFlash2 checkpoint for a supported model.
- **Helper-free drafting with Qwen3.5's own MTP head:** GGUF files drop it; `pull` (or `pull-mtp`) fetches just the `mtp.*` tensors from the original checkpoint by HTTP byte ranges (241 MB for 4B). Used automatically for Qwen3.5 4B+ when no helper model is present; output identical. Qwen3.5-4B Q4_K_M code: 14.1 -> 23.7 t/s; 9B code 1.86x.
- **Long conversations keep going:** chats longer than the context drop their oldest turns in large steps (system prompt and latest message kept, room left for the reply), so the cache keeps being re-used.
- **Several users at once:** the server answers up to 4 requests together (`--parallel N`), reading the weights once per step for all of them: Qwen3.5-4B, 4 requests at once, 37.0 tokens/s in total vs llama-server's 19.0 (8 at once: 42.4 vs 18.3); each reply is exactly what it would be alone. Other conversations' caches stay in RAM (`--cache-ram`, default 2 GB), so interleaved chats each continue without re-reading.
- **Save and resume conversations (every model, Inkling 2 included):** `/save` and `/load` in `chat`, llama-server's `POST /slots/0?action=save|restore|erase` on the server; restored conversations continue without re-reading. Multi-turn chats on Qwen3.5-family hybrids re-use the cached conversation even though the template re-writes the last answer (DeltaNet state snapshot).
- **Model switching without restart:** a request naming another model in `models` (file name, `pull` name or Ollama `name:latest`) loads it in place of the current one; `/v1/models` and `/api/tags` list them all.
- **Pictures (vision):** Qwen3.5 models answer questions about images with their Qwen3-VL projector (`mmproj`): `/image` in `chat`, the attach button in `web`, OpenAI `image_url` parts and Ollama `images` on the server. Our CPU vision encoder is faster than llama.cpp's (448x320 picture: 355 vs 475 ms; 768x768: 2.07 vs 2.53 s on 0.8B's projector); follow-up questions reuse the cache, and different pictures never share cache entries.
- **Pull any model:** `ramyainfer pull <owner>/<repo>[:QUANT]` downloads any GGUF from Hugging Face (resumable), plus its vision file. Private and gated repositories work after `ramyainfer login` (or `HF_TOKEN`, or the Hugging Face CLI's saved token); the token goes only to huggingface.co and never appears on a command line.
- **Models window in the web page:** every model on the computer, live Hugging Face search with a fits-in-memory bar per file, downloads with progress/resume, and Hugging Face sign-in (your private models appear in the search).
- **Longer conversations in less memory:** `--cache-type q8_0` / `q4_0` stores the conversation memory (KV cache) in 8 or 4 bits: about 56% / 31% of the memory, same speed, answers checked on a multi-turn memory test.
- **LoRA adapters:** `--lora <folder or file>[:scale]` loads Hugging Face PEFT adapters directly (no conversion) and llama.cpp GGUF LoRA files; several can be stacked. Probabilities match llama.cpp's to its no-adapter noise level on Qwen3.5-4B; about 4% slower with a rank-8 adapter on every layer.
- **Embeddings:** OpenAI `/v1/embeddings` (texts, token ids, base64) and Ollama `/api/embed`, mean or last-token pooling; cosine similarity 0.9999 with llama.cpp's; never disturbs the conversations being answered.
- **Anthropic and OpenAI Responses APIs:** `/v1/messages` (+ `count_tokens`) and `/v1/responses` (with `previous_response_id`), streaming, tools, thinking and pictures; checked with the official `anthropic` and `openai` Python libraries.
- **Function calling (tools):** OpenAI and Ollama `tools`, streaming included; prompts match each model's chat template byte for byte (checked on Qwen3.5, Qwen3.6, Ternary Bonsai, Inkling 2). Qwen3.6 and Bonsai now get their own template rules (thinking on by default, Bonsai's reasoning-effort line).

---

## Slice 1–2 Status & Benchmarks (vs `llama.cpp b12669`)

**Slice 1 (Core Foundations)** and **Slice 2 (`Qwen3-0.6B-Q8_0` Engine + Cross-Machine `AVX2` Hardening)** are implemented and verified end-to-end on Windows 11 x64 (`13th Gen Intel Core i5-13420H`, `4P+4E`, `16 GiB DDR5-4800`, NVMe SSD). Every metric below is directly measured back-to-back in [progress.md](progress.md).

### Verified Correctness Gates
- **`test_slice1` (6/6 passed):** Xbyak W^X JIT (`VirtualAlloc RW -> VirtualProtect RX`), **`0.000%` idle CPU** over 500 ms, unbuffered `IoRing` P0–P3 (`ver=400`), `MemoryGovernor` arenas & state machine, byte-identical `.packed` SHA-256 roundtrip, and **1,000 / 1,000 crash-safety fault-injection trials (`0` corruptions)**.
- **`test_slice2_kernels` (5/5 passed):** Pure C++20 BPE tokenizer parity (`.gguf` and `.packed`), bit-exact Q8 activation quantization, **`memcmp == 0` bit-exact matmul** against scalar reference for **both `AVX-VNNI` and forced non-VNNI `AVX2`**, zero-alloc `gqa=2` & `gqa=4` attention, and RMSNorm/RoPE/SwiGLU exactness.
- **`test_slice2` (4/4 passed):**
  - **100% exact 60-token greedy match** with `llama-completion.exe`
  - **`0.000e+00` logit parity** across thread counts (`t=1` vs `t=4`) and prefill vs single-token decode across all 28 layers
  - **Lossless `SuffixDecoding`:** `speculate=ON` is bit-identical to `speculate=OFF` (`100%` same tokens) while boosting edit-prompt decode to **`99.5 – 106.4 t/s`** (`1.49× – 1.64×` speedup)
  - `1024`-token context prefill + decode verified

### Measured Speed vs `llama.cpp b12669` (`Qwen3-0.6B-Q8_0`, `-ngl 0`)

| Metric | `ramyainfer.exe` (`-t 0` auto P+E) | `llama.cpp b12669` (`-t 4`) | Delta |
| :--- | :--- | :--- | :--- |
| **Model Load** | **`404.4 – 456.3 ms`** | `3482.19 ms` (`llama-completion`, default ctx) | **~7.6× – 8.6× faster** |
| **Prefill (`pp512`)** | **`503.46 ± 3.88 t/s`** (`520.85` peak run) | `403.30 ± 8.97 t/s` | **+24.8% faster** |
| **Long Prefill (`pp2048`)** | **`313.01 ± 15.06 t/s`** | `298.84 ± 14.84 t/s` | **+4.7% faster** (45W laptop PL1) |
| **Isolated Decode (`tg128`)** | **`66.59 ± 0.44 t/s`** (`72.47 ± 4.90` / `76.3` cool) | `59.32 ± 0.67 t/s` (`63.21` cool) | **+12.3% – +14.6% faster** |
| **Non-VNNI `--isa avx2` Decode** | **`64.26 ± 6.39 t/s`** (`69.0` cool) | `61.19 ± 0.26 t/s` (`alderlake` VNNI) | **Beats VNNI baseline even without VNNI** |
| **Non-VNNI `--isa avx2` Prefill** | **`394.90 ± 6.70 t/s`** | `426.20 ± 1.68 t/s` (`alderlake` VNNI) | **Full 4×3 GEMM fallback** |
| **Speculative Edit Prompt** | **`99.51 – 106.4 t/s`** (`OFF = 60.8 – 71.2`) | `61.0 t/s` (`ngram-simple`), `45.4` (`n=2,m=8`) | **+63% over `llama-cli` ngram** |

> Hardware bandwidth check (`ramyainfer.exe bench-hw`): `4P + 4E` dynamic stealing pushes 256 MB Q8_0 GEMV to **`58.17 GB/s`** and 28-layer DRAM bursts to **`56.22 GB/s`** (`98%+` of the chip's measured `56.90 GB/s` 8-thread read limit on dual-channel DDR5-4800), with `lm_head` hitting `52.3 – 56.4 GB/s`.

---

## Key Architecture Components

- **`src/core/`** — GGUF v3 & Safetensors readers, zero-duplication crash-safe `.packed` (`WPK1FOOT`) sidecar/inplace packer with SHA-256 verification and `P_ROWPANEL8` SoA weight layouts, dual-class `MoEExpertCache` (`IoRing` + speculative prefetch), and the hybrid P+E `ComputePool` (`WaitOnAddress` zero-idle barriers + asymmetric dynamic chunking with E-core tail cutoff).
- **`src/jit_x86/`** — CPUID feature probe (`SSE4.2`..`AVX-VNNI`..`AVX-512`..`AVX10.2`), W^X JIT code arena, parameterized `GenGemvPanel8Gen`, `GenGemmTile4x3Gen`, `GenPq2RlTile`, `GenKqTile`, and NVFP4 runtime assemblers (`AVX-VNNI` and `AVX2+FMA+F16C`), fused residual+RMSNorm+Q8, fused L1 SwiGLU→Q8, and zero-alloc GQA attention.
- **`src/gpu_vk/`** — Zero-SDK Vulkan GPU compute backend dynamically loading `vulkan-1.dll`, compiling in-memory SPIR-V 1.0 compute shaders (`F32` + `Q8_0 P_ROWPANEL8`), managing bounded weight caches and >64 MiB chunk splitting (`--gpu auto|vk|off`).
- **`src/win32_io/`** — Windows 11 `IoRing` async unbuffered P0–P3 priority I/O engine with automatic overlapped Win32 fallback.
- **`src/memory_gov/`** — Live Win32 + DXGI VRAM/RAM budget governor (`H_ram`, `B_ram`, `STEADY`/`TIGHT`/`SHED`/`EMERGENCY` arenas, optional `MEM_LARGE_PAGES`, offerable cache memory).
- **`src/speculative/`** — Lossless O(1) bigram `SuffixDecoder` + MTP NextN speculative drafting with batched verification.
- **`src/models/`** — Dedicated `Qwen3` (`qwen3`), general `Qwen35` (`qwen35`, `qwen3`, `qwen3moe`, `qwen35moe` incl. `Qwen3.6-35B-A3B` & `Ternary-Bonsai-2.5-27B`; `qwen4exp` = Qwen4-35B-A3B with hyper-connections, PLE n-gram memory and QSA sparse attention), and `Inkling2` (`inkling2`, `inkling2_loop`) inference engines. `Qwen35` also runs `nanbeige` (Nanbeige4.3: weight-shared loops, Llama-style RoPE, SentencePiece tokenizer, BF16 weights).

---

## Quick Start (Windows 10/11 x64)

### Prerequisites
- Windows 10 or Windows 11 x64
- Visual Studio 2022 (or Build Tools 2022) with **Desktop development with C++** (`MSVC 19.38+`)
- CMake `>= 3.24` and Ninja

*(Dependencies `xbyak` and `xxHash` are already vendored under `third_party/` — no external package manager required.)*

### Build & Verify

Open **PowerShell** (or **x64 Native Tools Command Prompt for VS 2022**):

```powershell
# 1. Configure & build Release in one command from PowerShell
cmd /c "call `"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"

# 2. Probe your CPU, hybrid topology, DDR5/RAM budget, GPU VRAM, and IoRing
.\build\ramyainfer.exe probe
.\build\ramyainfer.exe bench-hw
```

*(Adjust the `vcvars64.bat` path if you installed full Visual Studio Community/Pro instead of Build Tools.)*

### Chat, Pack & Run a Model

```powershell
# Chat (terminal / browser); without -m it uses the model in .\models or asks which one
.\build\ramyainfer.exe pull qwen3.5-0.8b
.\build\ramyainfer.exe chat
.\build\ramyainfer.exe web

# Optional: pre-pack a GGUF into .packed (also auto-created if you pass .gguf directly to run/bench)
.\build\ramyainfer.exe pack models\Qwen3.5-0.8B-Q8_0.gguf

# Generate text (use --speculate for lossless acceleration on edits/structured text)
.\build\ramyainfer.exe run -m models\Qwen3.5-0.8B-Q8_0.packed -n 128 --speculate -p "Explain how a CPU cache works."

# Benchmark prefill (pp512) and decode (tg128)
.\build\ramyainfer.exe bench -m models\Qwen3.5-0.8B-Q8_0.packed -p 512 -n 128 -r 3 -t 0 --profile
```

### Linux (Colab, cloud machines, WSL)

The same sources build on x86-64 Linux with GCC 12+ or Clang 15+ (AVX2 CPU required; AVX-VNNI / AVX-512 are picked up at run time by the JIT):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/ramyainfer probe
RI_MODELS_DIR=$PWD/models ./build/test_slice2      # tests look for models in $RI_MODELS_DIR (default ./models)
```

On Colab, `notebooks/colab_ramyainference.ipynb` does everything in one **Run all**: it builds this engine and llama.cpp (CUDA), downloads and packs every supported model (Qwen3 0.6B/8B, Qwen3.5 0.8B/4B, Ternary Bonsai 27B, the Looped-Qwen3.8 adapter, Qwen3-30B-A3B, Inkling 2 Mini, Qwen3.6-35B-A3B), runs all test suites, and benchmarks both engines on CPU and GPU. Large models are deleted after use to fit Colab's disk. It ends by printing one summary to share.

For a quick GPU check (about 30–45 minutes), `notebooks/colab_gpu_quick.ipynb` downloads four small and mid models while the engine builds, then benchmarks both engines on the GPU only (`pp512`/`tg128`, empty and 4096-token context).

Status: all 7 test suites pass on Linux (Ubuntu 26.04, GCC 15, under WSL2), including byte-identical greedy output vs llama.cpp for Qwen3-0.6B and the Ternary-Bonsai 27B models, and Inkling-2-Mini synthetic parity. Expert reads use `pread` workers (O_DIRECT where the filesystem allows it); `io_uring` is not used yet. The Vulkan backend loads `libvulkan.so.1` and passes its tests.

### NVIDIA GPUs (CUDA backend, Windows + Linux) — first stage, limited hardware validation

`--gpu cuda` (and `--gpu auto` when an NVIDIA driver is present) routes prefill matmuls to a CUDA backend. No CUDA toolkit is needed to build or run it: the kernels (`src/gpu_cuda/kernels/*.cu`) are compiled by `scripts/gen_cuda_ptx.py` (NVRTC and ptxas from pip) into ready-made machine code for each common GPU generation (sm_75 T4/RTX 20, sm_80 A100, sm_86 RTX 30, sm_89 RTX 40/L4, sm_90 H100, sm_120 RTX 50), which loads instantly, plus PTX that the driver compiles for any other GPU — Turing through Blackwell from one binary. `ramyainfer probe` shows which one was used and how long loading took. Machines without an NVIDIA driver report it as unavailable and use Vulkan or the CPU.

Status: on a Colab T4 every kernel matches the CPU reference; the decode GEMV streams Q8_0 weights at 232 GB/s (73% of the T4's ~320 GB/s). On an RTX 4050 Laptop (sm_89, 6 GiB VRAM, ~192 GB/s theoretical, 181–188.5 GB/s measured 128 MiB read ceiling), whole-model Q8_0 GPU decode (`--gpu auto` and `--gpu cuda`, `Qwen3-0.6B-Q8_0`) passes `test_cuda` and all 8 test suites bit-exact on batched verify `M=1..8` and lossless SuffixDecoding (`338.2 t/s` on edit prompt), reaching `231.26 ± 5.90 t/s` (up to `244.66 t/s`, ~87–91% of achievable DRAM read bandwidth including KV) vs `llama-bench -ngl 99` `213.77 ± 2.55 t/s` (`tg128`, `d=0`), and `127.87 ± 4.24 t/s` (`131.39 ± 1.51 t/s` warm) vs `llama-bench` `135.70 ± 1.07 t/s` (`d=4096`). For K-quant dense Qwen3 (`Qwen3-8B-Q4_K_M`, whole-model `36/36` GPU at `--ctx 1024`, `4754 MiB` VRAM), fused Q8_K norm/SwiGLU, `kq_coop8` / `kq_gemv_qkv_coop1` decode, `sm_80` INT8 Tensor-Core K-quant prefill (`matmul_sm80.cu`), and tiled causal GQA prefill attention push `pp512` `120.45 -> 1014.71 ± 4.04 t/s` (`8.4x`) and `tg128` `35.19 -> 36.11 ± 0.47 t/s` (`[35.6, 36.2, 36.5]`, `~93.5%` of achievable read BW despite `+2.78%` `P_ROWPANEL8_KQ` bytes) vs `llama-bench -ngl 99` `2001.31 ± 89.00` / `36.65 ± 0.04 t/s`.

`nvidia-6gb-peak` also adds `q8p8_gemm_tc` (Q8_0 INT8 Tensor Core prefill, `12.32 TOPS` at `M=256`), whole-model/prefix CUDA decode for hybrid `Qwen3.5` (Gated DeltaNet + FullAttn + partial RoPE, `Qwen3.5-0.8B` and `Qwen3.5-4B` verified in `test_cuda`), `PQ2_0` / `FWHT-1024` / `pq2_gemm_tc` prefix offload (`Ternary-Bonsai-2.5-27B` `44/64` layers + head in `4781 MiB` VRAM), and MoE CUDA dense trunk + VRAM SLRU expert cache + batched `M=1` K-quant MoE kernels (`Qwen3-30B-A3B`: single `--profile` run `pp64 = 52.69 t/s`, `tg32 = 4.03 t/s`, `tg48 = 4.26 t/s`, `P-core` `M < 16` routing). See the session wrap-up section in `progress.md` for what was verified vs remaining untested/unfinished items (`f >= 8` SLRU threshold tweak, 3-run MoE/hybrid benchmarks, `Inkling-2-Mini`, `Qwen3.6-35B-A3B`, and final 8-suite sweep).

Mixed Qwen3 Q4_K_M files that retain `attn_v.weight` in F16 are supported by the generic CPU path. An existing Ollama Qwen3-8B file passed a bounded generation regression on an RTX 4050 Laptop / 16 GB Windows machine after adding its F16 value projection. Explicit `--gpu cuda --mem-mode hybrid` now offloads resident Q4_K/Q5_K/Q6_K RowPanel8 matrices for dense Qwen3, with CPU fallback when the bounded cache fills. The cache defaults to 3072 MiB; process-local `RI_CUDA_KQ_CACHE_MB` accepts 128–4096 MiB, further limited by available VRAM. A 3584 MiB cache was tested on this laptop. F16 value projections, attention, KV updates, and remaining matrices stay on the CPU. This is partial matrix offload, not whole-model Q4_K_M CUDA decode; auto, streaming, RAM-only, and other architectures retain their existing paths. On a tight RAM budget, `--mem-mode stream` avoids mapping the entire model but can be much slower; see the dated baseline and coverage limits in `progress.md`.

### Looped-depth adapter (Looped Qwen3.8-27B) on Bonsai 27B and Qwen3.8-27B

`--loop-adapter <ckpt.safetensors> [--loop T] [--loop-cd w]` runs the published [Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) adapter (MIT; reference code [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)) unchanged on a frozen hybrid 27B base: core layers 24..39 run T times with the gated workspace entry, cross-pass mixers, pass-gated LoRAs, coda LoRAs and LoopCD-Hidden; each pass has its own KV / DeltaNet state. Defaults follow the adapter authors' depth x LoopCD grid: T=2 / LoopCD 0.25 on Prism 1.76-bit Bonsai, T=3 / 0.15 otherwise. MTP / suffix speculative decoding works under the loop and stays lossless (tested).

Measured on this laptop (Ternary-Bonsai-2.5-27B PTQ1_0, `v3.1/ckpt_200`, 160-token reasoning decode):

| | no speculation | MTP speculation |
|---|---|---|
| stock (T=1) | 5.18 t/s | 6.41 t/s |
| looped T=2 | 4.10 t/s (~99% of the T=1 x 0.8 layer-count ceiling) | 4.88 t/s |
| looped T=3 | — | 4.03 t/s |

`--mtp-head <model-mtp.safetensors>` loads the adapter authors' calibrated BF16 MTP head in place of the model's own (stored as Q8_0, zero-centered norms detected and folded, seeded with the pre-output-norm hidden state like their plugin; `--mtp-postnorm` flips that). On Bonsai it is **not** better than Bonsai's own ternary MTP head (T=2: 42-44% vs 49% draft acceptance, 4.7-4.8 vs 4.8 t/s; it was calibrated on full-precision Qwen3.8), so Bonsai keeps its own head by default; the tuned head is meant for 8-bit/BF16 Qwen3.8 bases.

Quality: on 6 GSM8K-style problems all of T=1/2/3 scored 6/6 with similar thinking length (139 / 135 / 152 tokens) — too easy to separate them; the adapter's published gains are on hard sets (AIME, LiveCodeBench). Teacher-forced NLL on a reasoning passage: 0.7476 (T=1) -> 0.7389 (T=2).

---

## Documentation

- **[Guide](GUIDE.md)** — Part 1: step-by-step for complete beginners (download, first chat, web chat, choosing a model, troubleshooting). Part 2: building, every command and flag, server API, tests.
- **[Third-party notices](THIRD_PARTY_NOTICES.md)** — licenses of the bundled Xbyak and xxHash code.
- **[Architecture](ARCHITECTURE.md)** — Deep technical design across CPU/GPU tiers, memory governance, packing format, and hybrid DeltaNet speculation.
- **[Research Notes](RESEARCH.md)** — Hardware roofline calculations, upstream findings, and format specifications (`PQ2_0`, `PTQ1_0`, Hadamard, Inkling 2 Mini).
- **[Progress Log](progress.md)** — Ground-truth verified test gates and hardware benchmark history.
