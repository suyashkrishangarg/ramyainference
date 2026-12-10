# ramyainfer guide

**Part 1** is for everyone, even if you have never used a terminal: get the program, get a model, chat.
**Part 2** is the technical reference: building from source, every command and option, the server API, tests.

---

# Part 1 — Chat with an AI on your own computer

## What you need

- A Windows 10 or 11 computer, or a Linux computer (64-bit Intel or AMD processor from about 2015 or newer).
- At least 4 GB of memory (RAM). 8 GB or more is better.
- About 1–3 GB of free disk space for a small model.
- The internet, only once, to download the model. After that everything works offline: what you type never leaves your computer.

**How much memory does my computer have?** On Windows press the **Windows key**, type `about`, open **About your PC** and look at **Installed RAM**.

## Step 1 — Get the program

1. Open **https://github.com/suyashkrishangarg/ramyainference/releases** in your web browser.
2. Under the newest version, click **ramyainfer-windows-x64.zip** (on Linux: **ramyainfer-linux-x64.tar.gz**). It downloads.
3. Open your **Downloads** folder. **Right-click** the zip file, choose **Extract All…**, then click **Extract**.
   A folder called `ramyainfer` opens. Inside is **ramyainfer.exe**.

> No file on the Releases page yet? The program has to be built once from the source code. Follow
> [Build it yourself](#build-it-yourself-windows) in Part 2, or ask someone who has built it to send you the
> `ramyainfer.exe` file.

## Step 2 — Start it and download a model

1. **Double-click `ramyainfer.exe`.** A black window opens.
   - If a blue box says **"Windows protected your PC"**: click **More info**, then **Run anyway**. This appears because
     the program is new and not signed by a company. It does not mean something is wrong.
2. The black window says there is no model yet and asks if it should download one. A **model** is the AI's "brain":
   one big file you download once.
   Type the letter **y** and press **Enter**.
3. Wait for the download to finish (a progress bar shows how far it is; a few minutes on a normal connection).
   If the internet drops, just start `ramyainfer.exe` again: the download continues where it stopped.

## Step 3 — Chat

When you see `>` you can type. Write a question, for example `How do plants make food?`, and press **Enter**.
The answer appears word by word. Then type your next message.

- Grey text = the model's thinking (only if you turned thinking on, see below).
- To **stop** a long answer: press **Ctrl** and **C** together.
- To **start a new conversation**: type `/reset` and press Enter.
- To **keep a conversation for later**: type `/save trip` (any name). Next time, start the same model and type
  `/load trip`: the model remembers everything and carries on instantly, without re-reading it. Saved
  conversations are files in a `sessions` folder next to where you started the program.
- To **quit**: type `/exit` and press Enter, or close the window.

## Chat in your web browser instead (nicer)

1. Open the `ramyainfer` folder (the one with `ramyainfer.exe`).
2. Click in the **address bar** at the top of the folder window (where it shows the folder's name), type `cmd` and press
   **Enter**. A black window opens in that folder.
3. Type this and press **Enter**:
   ```
   ramyainfer web
   ```
4. Your web browser opens a chat page (the same one llama.cpp uses). Type in the box at the bottom and press **Enter**.
   - The **list on the left** keeps your old chats; **New chat** starts a fresh one.
   - **Reasoning** (above an answer) shows what the model thought before answering. Click it to open it.
   - The **light bulb** next to the model name chooses how much it thinks first: Off is fastest, more thinking is
     slower but often better for maths and tricky questions.
   - **Skip reasoning** (while it is thinking) makes it stop thinking and answer right away. **Stop** ends the answer.
   - Under each answer: copy, edit, try again, and the speed (tokens per second).
   - The **gear** (settings) has instructions for the assistant (for example "Answer in simple words"), creativity
     (temperature) and much more.
5. Keep the black window open while you chat. When you are done, close the browser tab and the black window.

The page is only reachable from your own computer. Your chats are saved in your browser, not sent anywhere.
Pictures work (see the next section); voice does not yet.
A simpler page is at `http://127.0.0.1:8080/lite`.

## Show the model a picture

Qwen3.5 models can look at pictures and answer questions about them: "what is in this photo?", "read the text on
this sign", "which shape is on the left?". For that the model needs a second, smaller file, its **vision file**
(its name starts with `mmproj`). `ramyainfer pull qwen3.5-4b` downloads it together with the model, so usually there
is nothing to do. The startup line says **sees images** when it was found.

**In the browser** (`ramyainfer web`): click the **paperclip / +** next to the message box, choose a picture
(JPG, PNG, BMP or GIF), type your question and press **Enter**. You can ask more questions about the same picture
afterwards, and add other pictures later in the same chat.

**In the black window** (`ramyainfer chat`): type `/image` followed by the picture's file name, press **Enter**, then
type your question:

```
> /image C:\Users\me\Pictures\cat.jpg
(image added: 140 pieces, looked at in 360 ms; now type your question)
> What is the cat doing?
```

Tip: drag the picture file from a folder into the black window to paste its full name. If the name has spaces, put
it in quotes: `/image "C:\My Pictures\cat.jpg"`.

Good to know:
- Looking at a picture takes a moment (about a third of a second on a laptop for a normal photo; very large pictures
  are scaled down to 768 x 768 pixels first, which takes about 2 seconds).
- Small models describe pictures well but miss fine details; Qwen3.5-4B and 9B read text and count objects better.
- A conversation with a picture cannot be saved with `/save` yet.

## Choosing a model

Bigger models are smarter but slower and need more memory. In the black window type:

```
ramyainfer pull
```

It lists the models that work with this program and tells you which ones fit your computer. Download one by name:

```
ramyainfer pull qwen3.5-4b
```

The Qwen3.5 models also get their vision file (for pictures, see above); add `--no-vision` to skip it.

**Any other model on Hugging Face.** Give its page name (the part after `huggingface.co/`) and, after a colon, the
size you want:

```
ramyainfer pull unsloth/Qwen3.5-4B-GGUF:Q8_0
```

Without `:...` it picks `Q4_K_M` (a good balance of size and quality). If the name does not match a file, it lists
the files the page has. The model must be a GGUF file of a kind this program supports
(see [Supported models](#supported-models-and-formats)).

**Private and gated models.** Some models are private (only their owner's account can see them) or *gated* (their
page asks you to accept terms first). For these, sign in once with a Hugging Face access token:

1. Make a token at https://huggingface.co/settings/tokens ("Read" access is enough).
2. Run `ramyainfer login` and paste it (or sign in under **Models → Account** in the web page).
3. For a gated model, open its page on huggingface.co and accept its terms with the same account.

`ramyainfer logout` deletes the saved token. A token in the `HF_TOKEN` environment variable, or one saved by the
Hugging Face CLI (`hf auth login`), is used too. The token stays on your computer and is sent only to huggingface.co.

| Your computer's memory | Good choice | Download |
|---|---|---|
| 4 GB | `qwen3.5-0.8b` (fast, simple answers) or `qwen3.5-2b` (a bit smarter) | 0.8–2 GB |
| 8 GB | `qwen3.5-4b` (good everyday assistant) or `nanbeige4.3-3b` (strong at reasoning, thinks first) | 2.7–2.8 GB |
| 16 GB or more | `qwen3.5-9b`, or the big `inkling-2-mini` / `qwen3.6-35b-a3b` / `unsloth/Qwen4-35B-A3B-GGUF` (slower, smartest) | 5.7–35 GB |

If you have more than one model, `ramyainfer chat` and `ramyainfer web` show a numbered list. Type the number and press
Enter. To pick one directly: `ramyainfer chat -m models\Qwen3.5-4B-Q4_K_M.gguf`.

## Useful extras

| Type this | What it does |
|---|---|
| `ramyainfer chat` | chat in the black window |
| `ramyainfer web` | chat in the browser |
| `ramyainfer chat --think low` | the model thinks before answering (`off`, `low`, `medium`, `high`) |
| `ramyainfer chat --system "Answer like a pirate."` | give the assistant standing instructions |
| `/think low` (while chatting) | turn thinking on; `/think off` turns it off |
| `/image photo.jpg` (while chatting) | show the model a picture, then ask about it |
| `/save trip` and `/load trip` (while chatting) | keep a conversation and continue it later |
| `ramyainfer serve` | a server that other apps can talk to, see [Part 2](#openai-compatible-server-serve) |

## If something goes wrong

| What you see | What to do |
|---|---|
| The window opens and closes at once | Open a black window in the folder (Step "Chat in your web browser", points 1–2) and type `ramyainfer chat` to see the message. |
| "Windows protected your PC" | Click **More info**, then **Run anyway**. |
| "No model found yet" | Type `ramyainfer pull qwen3.5-0.8b`, then `ramyainfer chat`. |
| The download stopped | Run the same `pull` command again: it continues. |
| "too big for this computer" | Pick a smaller model from `ramyainfer pull`. |
| Answers are very slow | Use a smaller model. Plug in a laptop's charger (on battery it runs slower). Close other big programs. The program runs at low priority so the PC stays usable; if nothing else is running and you want every bit of speed, add `--priority normal`. |
| "Cannot listen on 127.0.0.1:8080" | The web chat is already open in another black window. Use that one, or type `ramyainfer web --port 8081`. |
| The answer is cut off | Type `continue`, or start with a larger limit: `ramyainfer chat -n 4096`. |
| Wrong or silly answers | Small models make mistakes (the tiny `qwen3.5-0.8b` even gets some sums wrong). Try a bigger model or `--think low`. |
| "This model cannot see images" | The vision file is missing. Download the model again with `ramyainfer pull <name>` (it only fetches what is missing). |
| "Could not read the image" | Use a JPG, PNG, BMP or GIF file. HEIC photos from iPhones and WEBP pictures need converting first (open and "Save as" PNG). |

---

# Part 2 — Technical reference

## Supported models and formats

- **Architectures:** `qwen3` (dense Qwen3), `qwen35` (Qwen3.5 Gated DeltaNet hybrids, incl. Ternary Bonsai with Prism
  Hadamard and MTP), `qwen3moe` (Qwen3 MoE), `qwen35moe` (Qwen3.5/3.6 hybrid DeltaNet + MoE, e.g. Qwen3.6-35B-A3B),
  `inkling2`, `inkling2_loop` (Inkling 2 Mini), `nanbeige` (Nanbeige4.3-3B: 22 layers run twice with shared weights,
  SentencePiece tokenizer; tested with the BF16 and Q4_K_M files), `qwen4exp` (Qwen4-35B-A3B: 4 parallel residual streams
  ("hyper-connections"), an n-gram memory table at layer 1, and QSA sparse attention: past 2,048 tokens each attention
  layer reads only the 2,048 earlier positions a small indexer scores highest, so long conversations stay fast). Its built-in
  draft head (MTP) is used only with `--speculate`: on a PC whose RAM is smaller than the model it measured slower than
  plain decoding (each check reads more experts from the disk), so it is off by default.
  **Qwen4 on a 16 GB laptop:** even its smallest download (21 GB) is bigger than the RAM, so it writes about 3–5 words a
  second (llama.cpp is slower still there). Most of the wait is its hidden thinking: in the web page pick thinking
  **Low** (or `"reasoning_effort": "low"` in the API, `--think low` in `chat`) and it thinks briefly before answering; Medium is
  its normal level and High thinks longest. Models that read experts from the disk like this decode on the fast cores only
  (Qwen4 3.54 vs 2.85 t/s with the slow cores helping); `RI_DECODE_ECORES=1` brings them back.
- **Weight formats:** `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `NVFP4`, `PQ2_0`, `PTQ1_0`,
  `F32`/`BF16`. Not yet: other `IQ*` types, `Q2_K`, `Q3_K`.
- **Split files:** a model published in parts (`name-00001-of-00002.gguf`, `…-00002-of-00002.gguf`) is joined
  automatically when you `pack` (or first open) part 1; keep all parts in the same folder.
- **Pictures:** Qwen3.5 dense models with their Qwen3-VL vision projector (`mmproj-*.gguf`,
  `clip.projector_type = qwen3vl_merger`, F16/BF16/F32), tested with the 0.8B and 2B projectors.
- **CPU:** x86-64 with AVX2 + FMA + F16C. AVX-VNNI (Intel 12th gen and newer) is used automatically.
- **OS:** Windows 11 (native `IoRing` I/O), Windows 10 (overlapped I/O fallback), Linux x86-64.

## Build it yourself (Windows)

1. Install **Visual Studio 2022 Build Tools** (free): https://visualstudio.microsoft.com/downloads/ → *Tools for Visual
   Studio* → *Build Tools for Visual Studio 2022*. In the installer tick **Desktop development with C++** and install.
   This includes CMake and Ninja.
2. Install **Git**: https://git-scm.com/download/win (all defaults are fine).
3. Open **PowerShell** (Windows key, type `powershell`, Enter) and run:

```powershell
git clone https://github.com/suyashkrishangarg/ramyainference.git
cd ramyainference
cmd /c "call `"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
.\build\ramyainfer.exe chat
```

If you installed Visual Studio Community instead of the Build Tools, replace `BuildTools` with `Community` in that
path. Add `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` to the first `cmake` to get an `.exe` that runs on computers
without the Visual C++ runtime installed (this is how the release downloads are built).

Dependencies (`third_party/xbyak`, `third_party/xxhash`) are included in the repository.

## Build it yourself (Linux)

GCC 12+ or Clang 15+, CMake 3.24+, Ninja:

```bash
git clone https://github.com/suyashkrishangarg/ramyainference.git && cd ramyainference
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
./build/ramyainfer pull qwen3.5-0.8b && ./build/ramyainfer chat
```

On Google Colab, `notebooks/colab_ramyainference.ipynb` builds this engine and llama.cpp, downloads every supported
model, runs all tests and benchmarks both engines on CPU and GPU in one **Run all** (3–4 hours).
`notebooks/colab_gpu_quick.ipynb` is the short version (30–45 minutes): GPU benchmarks of four models only.

Built programs in `build/`:
- `ramyainfer` — the program (all commands below)
- `test_slice1`, `test_slice2_kernels`, `test_slice2`, `test_slice3_kernels`, `test_slice3`, `test_inkling2`,
  `test_slice4`, `test_cuda` — verification suites (see [Tests](#running-the-verification-suites))

## Commands

| Command | What it does |
|---|---|
| `chat [-m model]` | interactive chat in the terminal |
| `web [-m model]` | server + opens the chat page in the browser |
| `serve [-m model]` | OpenAI-compatible HTTP server (and the chat page at `/`) |
| `pull [name]` | list / download tested models into `./models` (resumable; uses `curl` or `wget`), with their vision file |
| `login [token]` / `logout` | save (or delete) a Hugging Face token for private and gated models |
| `pull <owner>/<repo>[:QUANT]` | any GGUF repository on Hugging Face; default `Q4_K_M`, else `Q8_0`. Also fetches the repo's `mmproj` (F16) as `mmproj-<model>-F16.gguf`. `--no-vision` skips it. Models split into parts (`-00001-of-…`) are downloaded part by part |
| `run -m model -p "text"` | complete a raw prompt (no chat template) and print speed |
| `bench -m model` | llama-bench-style prefill/decode benchmark |
| `tokenize -m model -p "text"` | print token ids (like `llama-tokenize`) |
| `pack`, `unpack`, `inspect` | convert GGUF ↔ `.packed`, show file contents |
| `probe`, `bench-hw`, `bench-io file` | show what the program sees on this computer; measure memory and disk speed |

Without `-m`, `chat`, `web` and `serve` look for models in `./models`, `<program folder>/models`, the current folder and
the program folder (a `.packed` file is preferred over the `.gguf` with the same name). One model is used directly;
several give a numbered list.

### `chat` options

| Option | Default | Meaning |
|---|---|---|
| `-m <file>` | ask | model (`.gguf` or `.packed`) |
| `--think off\|low\|medium\|high` | `off` | let the model reason first. Qwen: any level = thinking on; Inkling: effort 0.2 / 0.7 / 0.9 |
| `--system "<text>"` | none | standing instructions |
| `--temp`, `--top-p`, `--top-k`, `--min-p` | 0.7, 0.8, 20, 0 | sampling (`--temp 0` = always the most likely word) |
| `--seed <n>` | random per reply | fixed seed for repeatable sampling |
| `--repeat-penalty`, `--dry-multiplier`, ... | off | repetition control, see [Stopping repetition](#stopping-repetition) |
| `-n <tokens>` | 2048 | longest reply |
| `--ctx <tokens>` | 4096 | conversation memory; older turns are dropped when it is full |
| `-t <threads>`, `--gpu auto\|cuda\|vk\|off`, `--speculate` | auto | same as `run` |
| `--draft auto\|off\|<model>` | `auto` | a small helper model that makes big ones answer faster, see [Faster answers from big models](#faster-answers-from-big-models) |
| `--mtp-head auto\|off\|<file>` | `auto` | the model's own draft head (Qwen3.5 4B+, when no helper model is there), same section |
| `--dflash auto\|off\|<file or folder>` | `auto` | the DFlash drafter (Qwen3.5 4B, 9B, 27B), same section |
| `--mmproj auto\|off\|<file>` | `auto` | vision file for pictures. `auto` looks next to the model and in `models/vision/` for an `mmproj*.gguf` whose name contains the model's name without its quantization (`Qwen3.5-4B` for `Qwen3.5-4B-Q4_K_M.gguf`) |
| `--cache-type bf16\|q8_0\|q4_0` | `bf16` | how the conversation memory is stored; `q8_0` / `q4_0` use about half / a third of the memory, see [Longer conversations in less memory](#longer-conversations-in-less-memory) |
| `--lora <file>[:scale]` | none | add a LoRA adapter (a small add-on file that changes the model's style or skills), see [LoRA adapters](#lora-adapters). Repeat for several |
| `--stats` / `--no-color` | stats on, color on | speed line after each reply / plain output |

### Faster answers from big models

A small model can guess the next few words and the big model checks all the guesses at once, which costs about
the same as writing one word. It keeps only the guesses it would have written itself, so **the answer is exactly
the same**, it just arrives sooner. `chat` and `serve` do this on their own (`--draft auto`) when the `models`
folder has a Qwen3.5 model at least 5 times smaller than the one you chat with, for example
Qwen3.5-0.8B next to `Qwen3.5-9B-Q4_K_M` (get it with `ramyainfer pull qwen3.5-0.8b`). The startup line
names the helper ("draft model ...").

Measured on a laptop (Core i5-13420H, 16 GB RAM), Qwen3.5-9B Q4_K_M with Qwen3.5-0.8B Q4_K_M helping, in tokens per second:

| What you ask for | Without | With the helper |
| :--- | :--- | :--- |
| code | 7.2 | 10.7 (1.5x) |
| explanations | 7.2 | 8.5 (1.2x) |
| stories | 7.2 | 8.3 (1.15x) |

Speeds are tokens per second (a token is about three quarters of a word). The downloaded 0.8B file (Q8_0) helps a
little less than the Q4_K_M one used here (10.6 instead of 11.8 t/s for 9B in `run`). Qwen3.5-4B gains about 1.13x
with the Q4_K_M helper (the Q8_0 one is too big a share of it, so `auto` skips that pair). For 2B and smaller the
helper costs more than it saves. Bonsai has its own built-in helper (`--speculate`), and MoE models such as
Qwen3.6-35B-A3B are left as they are. The helper uses 0.5–0.8 GB of RAM and is only loaded when at least 1 GB stays
free. `--draft off` turns it off; `--draft <file>` picks one.

**No helper? The model's own draft head.** Qwen3.5 models were trained with a small extra layer that guesses the
next word (an "MTP head"). GGUF files leave it out, so `ramyainfer pull` fetches just that part (241 MB for 4B,
487 MB for 9B) from the original Qwen checkpoint into `models\Qwen3.5-4B.mtp.safetensors` for Qwen3.5 models of 4B
and more. For a model you already have, run `ramyainfer pull-mtp models\Qwen3.5-4B-Q4_K_M.packed` (`pull --no-mtp`
skips it). `chat`, `web` and `serve` then use it on their own, and the startup line says "draft head ...". The answer is
again exactly the same. The helper model is faster where you have both, so the head is used only when there is no
helper:

| Qwen3.5 Q4_K_M | Nothing | Draft head | 0.8B helper |
| :--- | :--- | :--- | :--- |
| 4B, code | 14.1 t/s | 23.7 t/s (1.7x) | 25.9 t/s (1.8x) |
| 4B, explanations | 13.0 t/s | 12.8 t/s (1.0x) | 15.4 t/s (1.2x) |
| 9B, code | 1x | 1.86x | 2.3x |
| 9B, explanations | 1x | 1.1x | |

`--mtp-head off` turns it off; `--mtp-head <file>` picks one. With `serve --parallel 2` or more it is not used.

**Fastest for code and math: DFlash.** [DFlash](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) is a small
add-on model (6 layers) that reads the big model's own inner layers and guesses a whole block of up to 16 words in
one go. The big model checks the block in one pass and keeps the words it agrees with, so the answer is again
exactly the same. Get it with:

```
ramyainfer pull-dflash models\Qwen3.5-9B-Q4_K_M.packed
```

This puts it in `models\Qwen3.5-9B-DFlash\` (2.6 GB for 9B, 1.3 GB for 4B; published for Qwen3.5 4B, 9B and 27B).
A ready-made GGUF such as `Qwen3.5-4B-DFlash-Q8_0.gguf` next to the model works too. `chat`, `web` and `serve` then use
it on their own, and the startup line says "DFlash drafter ...". It takes the place of the helper model. If the draft
head is there as well, DFlash handles code and math, and on stories (where its guesses rarely land) it steps aside
and the draft head guesses instead.

| Qwen3.5 Q4_K_M, laptop CPU | Nothing | Draft head | 0.8B helper | DFlash (+ draft head) |
| :--- | :--- | :--- | :--- | :--- |
| 4B, code | 14.1 t/s | 22.8 t/s | 21.8 t/s | **31.4 t/s (2.2x)** |
| 4B, math | 12.9 t/s | 17.8 t/s | | **25.1 t/s (1.9x)** |
| 9B, code | 7.8 t/s | 14.1 t/s | | **15.4 t/s (2.0x)** |
| 9B, stories | 7.6 t/s | 8.2 t/s | | 8.1 t/s |

It uses about 0.7 GB (4B) or 1.3 GB (9B) of RAM plus 0.2 GB for its own memory, and is only loaded when 1 GB more
stays free. `--dflash off` turns it off; `--dflash <file or folder>` picks one. With `serve --parallel 2` or more it is
not used. `run --dflash <file> [--dflash-block N]` tries one by hand (`N` fixes how many words it guesses at a time;
by default this follows how often its guesses land).

### Longer conversations in less memory

While it talks, the model keeps a memory of the conversation (the "KV cache"). It grows with every word, and
for long chats it can take more room than you would expect: for Qwen3.5-4B it is 128 MB at 4,096 tokens and 1 GB
at 32,768. `--cache-type q8_0` stores it in 8 bits instead of 16 (about **56%** of the memory) and `--cache-type
q4_0` in 4 bits (about **31%**), so the same RAM holds a conversation about 2x or 3x longer. Works in `chat`,
`run`, `bench` and `serve` (`-ctk` / `-ctv` are accepted too, like llama.cpp).

The answers stay good: on Qwen3.5-4B a several-turn test where the model has to remember a name, a city and a pet
was answered correctly with all three settings. The exact wording can differ from `bf16` because the numbers
are rounded. Speed is about the same (Qwen3.5-4B Q4_K_M after 4,096 tokens: 11.6 tokens/s with `bf16`, 11.4 with
`q8_0`, 11.0 with `q4_0`). `q8_0` is the safe choice; use `q4_0` when memory is really tight. A saved
conversation (`/save`, `?action=save`) can only be loaded with the same setting. Works with every model:
Qwen3.5, Qwen3.6, Qwen4, Bonsai, Nanbeige and Inkling 2. Inkling 2 Mini answered a question about a 1,400-token
document with the same words at all three settings, with its cache at 288 MB (`bf16`), 162 MB (`q8_0`) and 90 MB
(`q4_0`). When a CUDA GPU holds the model, the layers on the GPU keep a 16-bit cache.

### Instant answers about the same long text (`--prompt-cache`)

Reading a long prompt (a document, a big system prompt, code) is the slow part: Qwen3.5-9B needs about a minute
for 2,700 tokens on a laptop. `--prompt-cache <folder>` saves what the model worked out about each long prompt in
that folder. The next time a prompt starts the same way, even after you close and reopen the program, it picks up
from there and only reads what is new. Works in `run`, `chat`, `web` and `serve`.

It helps when you ask several questions about the same document, or reuse the same long system prompt. The answer
is exactly the same as without the cache. Measured on a laptop (Core i5-13420H, 16 GB), a 2,700-token document with a
new question after it, time until the first word:

| Model | Without | With `--prompt-cache` |
| :--- | :--- | :--- |
| Qwen3.5-9B Q4_K_M | 69.7 s | 1.0 s (70x) |
| Nanbeige4.3-3B Q4_K_M | 120.6 s | 0.96 s (125x) |
| Qwen4-35B-A3B (1,300 tokens; the model is bigger than RAM) | 80.3 s | 5.4 s (15x) |

Asking the very same thing again: 9B 60.7 s → 0.49 s. Only prompts that cost at least 256 tokens of reading are saved.
One saved prompt takes about 100–300 MB (Qwen3.5-9B at 2,700 tokens: 300 MB). The folder is kept under 8 GB by
removing the least recently used files; change that with `--prompt-cache-mb`. For Qwen3.5 / Qwen3.6 / Qwen4 the
cache can resume where a message starts, after a paragraph break near the end, or at the end, because their
memory of the text can't be cut at any other point. Nanbeige can resume anywhere. Not used with pictures, LoRA,
the looped adapter or a CUDA GPU holding the model.

### LoRA adapters

A LoRA is a small add-on file (usually a few MB to a few hundred MB) that someone trained to give a model a new
style, language or skill, without changing the model file. Load one with `--lora`:

```powershell
.\build\ramyainfer.exe chat -m models\Qwen3.5-4B-Q4_K_M.packed --lora my-adapter
```

- **Hugging Face (PEFT) adapters work directly.** Point `--lora` at the downloaded folder (the one with
  `adapter_model.safetensors` and `adapter_config.json`) or at the `.safetensors` file; no conversion step.
  llama.cpp needs them converted to GGUF first.
- **llama.cpp GGUF LoRA files** (`--lora adapter.gguf`) work too.
- **Strength:** `--lora file:0.5` (or `--lora-scaled file 0.5`, as in llama.cpp) uses it at half strength; `1` is
  normal, `0` turns it off.
- **Several at once:** repeat `--lora`; they are added together.
- The adapter must be made for the same model (same size); otherwise loading stops with a message saying which layer
  does not fit. Qwen3.5 / Qwen3.6 / Bonsai models; on mixture-of-experts models only the attention can be adapted.

Checked against llama.cpp on Qwen3.5-4B with test adapters on every kind of layer: its answers' probabilities
match llama.cpp's as closely as the two engines match without an adapter, and a Hugging Face adapter gives exactly
the same answers as the same adapter converted to GGUF. Cost: a rank-8 adapter on every layer slowed Qwen3.5-4B
from 13.5 to 12.9 tokens/s (llama.cpp: 12.0 to 11.2). Works in `chat`, `run`, `bench` and `serve` (the GPU
(CUDA) whole-model path is turned off while an adapter is loaded; the CPU path is used).

In-chat commands: `/think <level>`, `/system <text>`, `/reset`, `/image <file>`, `/save <name>`, `/load <name>`, `/stats`, `/exit`. A line ending in `\` continues on
the next line. **Ctrl+C** stops the current reply (the conversation continues); at the prompt it quits.

The conversation is kept as the exact token history, so each new turn only processes the new tokens (the reply speed
line shows how many prompt tokens were new).

### `run` options

```powershell
.\build\ramyainfer.exe run -m models\Qwen3.5-0.8B-Q8_0.packed [options]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m`, `--model <path>` | *(required)* | `.packed` or `.gguf` model |
| `-p`, `--prompt <text>` | `"Hello"` | raw prompt (UTF-8). Special tokens such as `<\|im_start\|>` are recognised |
| `-n`, `--n-predict <N>` | `128` | maximum tokens to generate |
| `-t`, `--threads <N>` | `0` | `0` = auto (P-cores + E-cores on demand); `N` = fixed worker count |
| `--ctx <N>` | `4096` | KV cache capacity |
| `--isa <tier>` | `auto` | `auto`, `avx_vnni`, `avx2`, `scalar` |
| `--speculate` | off | lossless SuffixDecoding / MTP speculation (output identical to off) |
| `--draft <model>` | none | lossless speculative decoding with a small draft model of the same family (`-md` also works). Qwen3.5-9B Q4_K_M + 0.8B Q4_K_M: 7.6 -> 11.8 t/s, identical output |
| `--temp <T>`, `--top-k`, `--top-p`, `--min-p`, `--seed` | `0` (greedy) / 40 / 0.95 / 0.05 / 0 | sampling; the draw for each position depends only on `(seed, position)`, so `--speculate` stays identical when sampling |
| `--repeat-penalty`, `--dry-multiplier`, ... | off | repetition control, see [Stopping repetition](#stopping-repetition) |
| `--json-schema '<schema>'` / `--json-schema-file <f>` | off | output must be JSON matching the schema (`'{}'` = any JSON) |
| `--grammar '<gbnf>'` / `--grammar-file <f>` | off | output must match a GBNF grammar (llama.cpp's format) |
| `--mem-mode <m>` | `auto` | `qwen35`: `ram`, `hybrid` (pin prefix, map the rest), `stream` (IoRing double-buffered) |
| `--gpu <mode>` | `auto` | `auto`, `cuda` (NVIDIA), `vk` (Vulkan), `off` |
| `--moe-cache-mb <N>` / `--moe-cache-slots <N>` | auto | MoE expert-cache size |
| `--moe-spec` / `--moe-unbuffered` | off / buffered | look-ahead expert prefetch (measured net loss); bypass the OS file cache for expert misses |
| `--generic` | off | use the general engine for dense `Q8_0` Qwen3 |
| `--no-mtp` / `--mtp-steps <N>` | MTP on, 3 | `qwen35` models with a NextN head |
| `--cache-type bf16\|q8_0\|q4_0` | `bf16` | conversation memory precision, see [Longer conversations in less memory](#longer-conversations-in-less-memory) |
| `--lora <file>[:scale]`, `--lora-scaled <file> <scale>` | none | LoRA adapters, see [LoRA adapters](#lora-adapters) |
| `--loop-adapter <file>` `--loop T` `--loop-cd w` `--mtp-head <file>` | off | Looped Qwen3.8-27B adapter, see README |
| `--profile` | off | per-stage timing |

### Stopping repetition

Small models sometimes repeat themselves. These options push them away from it. All are off by default and work in
`run`, `chat` and the server (as JSON fields with `_` instead of `-`, e.g. `"repeat_penalty": 1.1`).

| Option | Typical value | What it does |
| :--- | :--- | :--- |
| `--repeat-penalty <x>` | 1.1 | makes any word from the last `--repeat-last-n` (64) tokens less likely |
| `--presence-penalty <x>` / `--frequency-penalty <x>` | 0.5 | OpenAI-style: a flat penalty once a word appeared / a penalty growing with each use |
| `--dry-multiplier <x>` | 0.8 | DRY: stops the model from repeating whole phrases it already wrote, and leaves single words alone. Usually the best choice |
| `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker` | 1.75, 2, -1 (all), newline `:` `"` `*` | DRY fine-tuning, same meaning as in llama.cpp |

Penalties keep `--speculate` lossless: the output with speculation on is identical to the output with it off.

### Forcing JSON output

`--json-schema` makes the model's reply valid JSON with exactly the fields you ask for. Words that would break the
format are never picked:

Save the shape you want in a file, e.g. `person.json`:
`{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}`, then:

```powershell
.\build\ramyainfer.exe chat -m models\Qwen3.5-2B-Q8_0.packed --json-schema-file person.json
```

Supported schema parts: `type` (object, array, string, integer, number, boolean, null), `properties`, `required`,
`additionalProperties`, `items`, `prefixItems`, `minItems`/`maxItems`, `enum`, `const`, `anyOf`/`oneOf`/`allOf`, local
`$ref`, `minLength`/`maxLength`, `format` `date`/`time`/`date-time`/`uuid`. `pattern` and number ranges are ignored. For anything else write a GBNF grammar (`--grammar`). When thinking is on,
the thinking is free text and the rule starts after it.

JSON output works with the speed-ups from [Faster answers from big models](#faster-answers-from-big-models), and
JSON gains more than prose because keys and punctuation repeat. The output is byte-for-byte the same as without them,
also with `--temp` and penalties. Listing the 8 planets with a 5-field schema on Qwen3.5-9B Q4_K_M:
7.5 tokens/s plain, 12.6 with `--speculate`, 16.1 with the 0.8B helper (2.15x). Qwen3.5-4B at `--temp 0.9`: 13.3 → 22.2.

### `bench` options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-p <N>` / `-n <N>` / `-r <N>` | 512 / 128 / 3 | prompt tokens, generated tokens, repetitions (after one warm-up) |
| `-d <N>` | 0 | context depth before the measured tokens (llama-bench `-d`) |
| `-t`, `--ctx`, `--isa`, `--mem-mode`, `--gpu`, `--moe-cache-mb`, `--cache-type`, `--lora`, `--profile` | | as for `run` |

## OpenAI-compatible server (`serve`)

```powershell
.\build\ramyainfer.exe serve -m models\Qwen3.5-4B-Q4_K_M.packed --port 8080 --ctx 8192
```

Options: `--host` (default `127.0.0.1`), `--port` (8080), `--ctx`, `-t`, `--gpu`, `--speculate`, `--draft` (as in
`chat`; replies then report `draft_n` and `draft_n_accepted` in `timings`), `--cache-ram <MB>`, `--mmproj`,
`--cache-type`, `--lora` (as in `chat`; a model switch keeps them, and fails with a message if the adapter does
not fit the new model), `--pooling mean|last` (how embeddings are made, see [Embeddings](#embeddings-for-search-and-similarity)), `--parallel <N>` (`-np`; how many requests are generated at once, default 4, `1` = one
at a time; see below), `--alias <name>`,
`--open` / `--no-open` (open the browser; `web` = `serve --open`), `--no-switch`, `--slot-save-path <folder>`
(where saved conversations go, default `sessions`).

**Follow-up messages are fast.** The server remembers the conversation it just answered, so the next message only
reads what is new. Qwen3.5-family models re-write the previous answer slightly when it goes back in (the template
drops the empty thinking block), so the server keeps a snapshot from just before that answer and continues from it:
on a 4-turn chat the 4th message re-used 131 of its 216 prompt tokens instead of 0, with identical answers.

**Long conversations keep going.** When a chat no longer fits the context (`--ctx`), the server leaves out the
oldest turns (the system message and your latest message always stay) and keeps room for the reply. It drops a
good chunk at once rather than one message per request, so the following requests can still re-use the cache.
Responses say how many messages were left out (`timings.dropped_messages`). On Qwen3.5-0.8B with `--ctx 1024`,
a 14-turn chat ran to the end; 11 of the 14 requests re-used the cache.

**Several people (or apps) at once.** Up to 4 requests are answered at the same time (`--parallel N` changes
the number). The model reads its weights once per step for all of them together, so the total speed goes up a
lot while each person's reply gets somewhat slower. Measured on Qwen3.5-4B Q4_K_M (i5-13420H, 96-token replies):

| requests at once | ramyainfer, total tokens/s | llama-server `-np 8`, total tokens/s |
|---|---|---|
| 1 | 14.3 | 12.2 |
| 2 | 24.0 | 14.2 |
| 4 | 37.0 | 19.0 |
| 8 (with `--parallel 8`) | 42.4 | 18.3 |

The replies are exactly the ones each request gets alone (same words, same probabilities; checked with greedy
decoding, repetition penalties, stop words and `logprobs`). One request alone runs at full speed. Stopping one
(closing its connection, or a stop word) does not affect the others. A long prompt is read in pieces of 512
tokens, so the replies already running keep going meanwhile. Each extra request needs its own conversation
memory (the size of the KV cache for `--ctx`); it is only started while at least 1 GB of RAM stays free, and
requests beyond the limit wait their turn. Turned off automatically (one at a time) with a draft model, CUDA
whole-model mode or a looped adapter; `--parallel 2` or more turns off the automatic draft model.

**Several conversations take turns.** When two apps (or two people) take turns talking to the same server, each
request usually belongs to a different conversation. Each of the `--parallel` places keeps its conversation, and
the server keeps more conversations' memory in RAM (up to `--cache-ram` MB, default 2048; `0` turns it off) and
switches to the right one in a few milliseconds, so every follow-up only reads what is new. Three interleaved 3-turn chats on Qwen3.5-2B: the third message of each
re-used 90-97 of about 175 prompt tokens instead of 0 (prompt time 1.8 s -> 0.85 s), with identical answers.
Conversations are only kept while at least 1 GB of RAM stays free; `POST /slots/0?action=erase` forgets them all.

**Pictures.** With a vision file (see `--mmproj`), chat messages may contain images in OpenAI's format,
`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`, next to `{"type": "text", ...}` parts
(several images per message and per conversation are fine; only `data:` URLs, the server does not download).
Ollama's `"images": ["<base64>", ...]` works in `/api/chat` messages and `/api/generate`. `timings.image_ms` reports
the time spent looking at new pictures. Each picture becomes one prompt token per 32 x 32 pixels after scaling
(at most 768 x 768 = 576 tokens). The same picture sent again (as apps do with every follow-up) is not looked at
again: the last 8 are kept, and the conversation's cache is reused as with text. `/props` reports
`modalities.vision: true` so the web UI shows its attach button.

Speed of looking at a picture, Qwen3.5-0.8B's projector on a Core i5-13420H (both engines on 8 threads, same file):

| Picture | ramyainfer | llama.cpp b12669 (`llama-mtmd-cli`) |
| :--- | :--- | :--- |
| 448 x 320 (140 tokens) | 355 ms | 475 ms |
| 768 x 768 (576 tokens) | 2.07 s | 2.53 s |

Both engines describe the test pictures correctly. The wording of an answer can differ a little, because the
arithmetic runs in a different order.

**Switching models without restarting.** `GET /v1/models` (and Ollama's `/api/tags`) lists every model in the
`models` folder, the loaded one first. A request whose `"model"` names another of them, by file name
(`"Qwen3.5-2B-Q8_0"`), by its `pull` name (`"qwen3.5-2b"`) or Ollama-style (`"qwen3.5-2b-q8_0:latest"`), unloads the
current model and loads that one (a 2B model takes about 2 seconds), then answers. Names that match no file, such
as `"gpt-4o"`, use the loaded model, so apps that send a fixed name keep working. If the new model cannot be loaded
the previous one is loaded again and the request gets an error. `--no-switch` keeps the first model.

**Any model on this computer.** Besides the `models` folder, `chat`, `web` and `serve` see:

- models you added, with `ramyainfer models add <file or folder>` or in the web page (below);
- the folders other apps download to: LM Studio, the Hugging Face cache, llama.cpp's `-hf` downloads, GPT4All, Jan,
  `Downloads` and a `models` folder in your user folder.

`ramyainfer models` lists them all with their folders, and `ramyainfer models remove <path>` takes one off the list (the
file stays where it is). `-m` takes any path, for example `ramyainfer chat -m "D:\AI\some-model-Q4_K_M.gguf"`. A
`.gguf` is converted once to a `.packed` file next to it. If that folder cannot be written to (another app's folder, a
read-only drive), the `.packed` file goes to `%LOCALAPPDATA%\ramyainfer\packed` instead. The original file is never
changed. The list is kept in `%APPDATA%\ramyainfer\library.json`.

In the web page, the **Models** button (bottom right) opens the Models window. It has four sections on the left.

**This computer** lists every model with its folder, size and quantization. Models too big for this computer's
memory are marked. A filter box at the top narrows the list.

- **Use** switches the chat to that model.
- The folder icon opens it in File Explorer.
- **Add file** and **Add folder** open the Windows file picker. The picker can appear behind the browser window; look
  for it in the taskbar.

**Discover** searches Hugging Face live as you type. Sort with **Popular**, **Trending**, **Newest** or **Most liked**.
**Only models that run here** (on by default) hides models of a type ramyainfer cannot run yet. Each result shows:

- **Runs here**, its size in parameters and its context length;
- **Private** or **Gated** when that applies;
- downloads, likes and when it was last updated.

**See files** lists the repository's downloads. For each file you see:

- its size (a model split into parts counts as one file) and quantization;
- a bar comparing its size with this computer's memory: **Fits in memory**, **Tight fit** or **Bigger than memory**;
- **Recommended** on the smallest Q4_K_M that fits;
- **Draft helper** on files that only speed up another model (not chat models);
- **Format not supported yet** for quantizations ramyainfer cannot run.

**Download** fetches the file into the `models` folder. **Downloads** shows the progress. Cancel stops a download,
and Resume continues where it stopped. The download includes the model's vision file and, for Qwen3.5 4B and larger,
its draft head. When it finishes, **Use** loads it. Downloads are made by ramyainfer with `curl` and stop when the
server closes.

**Account** is where you sign in to Hugging Face with an access token (see
[private and gated models](#choosing-a-model)). Signed in, Discover also shows your private models, and gated models
download once you have accepted their terms. Without a token, the search goes from your browser straight to
huggingface.co. With one, it goes through ramyainfer, which adds the token. Opening the page at
`http://127.0.0.1:8080/#models` opens the Models window directly.

You can also paste a path. A request may also name a model by its full path (`"model": "D:\\AI\\x.gguf"`). Adding,
switching by path and opening windows work only while the server listens on this computer alone (`--host 127.0.0.1`,
the default) and only from its own page or local programs; other web sites you have open cannot use them.

| Endpoint | Notes |
| :--- | :--- |
| `GET /` | llama.cpp's chat web UI (prebuilt, `third_party/llama-ui`, served gzipped); `GET /lite`: our small page |
| `GET /health`, `GET /v1/models`, `GET /props` | liveness; the loaded model (`--alias` renames it) and the other models in `models` (`status.value` `loaded` / `unloaded`); llama-server-style props: context size, `chat_template`, `chat_template_caps` (Inkling lists effort levels), plus `chat_format`, `architecture`, `description` |
| `GET /slots` | one slot; `is_processing` while a reply is generated |
| `POST /slots/0?action=save` / `restore` / `erase` | llama-server-style: `{"filename": "name.bin"}` saves the conversation the model holds to the `--slot-save-path` folder, or loads it back so the next request carrying that conversation continues without re-reading it; `erase` forgets it. A file only loads into the model that saved it. Not available while a CUDA GPU holds the model |
| `POST /v1/chat/completions` | `messages` (text, or `text` + `image_url` parts), `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `max_tokens` / `max_completion_tokens`, `stop`, `stream`, `stream_options.include_usage`. Thinking: `reasoning_effort` (`none`, `low`, `medium`, `high`) or `chat_template_kwargs.enable_thinking` / `enable_thinking`. Default = the model template's default (Qwen3.5: off; Qwen3, Qwen3.6, Bonsai: on — Bonsai at its xhigh effort; Inkling: high). |
| `POST /v1/completions` | raw `prompt`, same sampling fields |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic's Messages API, see [Apps made for Claude or for OpenAI's Responses API](#apps-made-for-claude-or-for-openais-responses-api) |
| `POST /v1/responses` | OpenAI's Responses API, same section |
| `POST /v1/embeddings` (also `/embedding`) | text embeddings, see [Embeddings](#embeddings-for-search-and-similarity) |
| JSON output (both endpoints above) | `response_format: {"type": "json_object"}` (any JSON object), `{"type": "json_object", "schema": {...}}` or `{"type": "json_schema", "json_schema": {"schema": {...}}}` (OpenAI), `json_schema` / `grammar` (llama-server) |
| Repetition (both endpoints above) | `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` |
| Token probabilities (both endpoints above) | chat: `"logprobs": true, "top_logprobs": n`; completions: `"logprobs": n`; `n` ≤ 20 (`n_probs` also works). Returned in OpenAI's format: how sure the model was of each answer token (`logprob`, the log of its probability under the model, before penalties and temperature) and the `n` alternatives it considered. Thinking tokens are left out |
| Function calling (chat) | `tools` (OpenAI format), `tool_choice` (`auto`, or `none` to leave the tools out). See [Letting the model call your functions](#letting-the-model-call-your-functions) |
| `POST /tokenize`, `POST /detokenize` | `{"content": "..."}` ↔ `{"tokens": [...]}` |
| `POST /apply-template` | a chat request's `messages` (and `tools`) → `{"prompt": "..."}`: the exact text the model sees |
| `POST /v1/chat/completions/control` | `{"id": "...", "action": "reasoning_end"}`: the reply being generated stops thinking and answers (the web UI's "Skip reasoning") |
| `DELETE /v1/stream` | stops the reply being generated (the web UI's Stop) |

Responses put the thinking in `reasoning_content` and the answer in `content` (like llama-server). Streaming sends
Server-Sent Events ending with `data: [DONE]`; the last chunk carries `timings` (`prompt_n`, `prompt_per_second`,
`predicted_n`, `predicted_per_second`, `cache_n`). With `"timings_per_token": true` every chunk carries live
timings, and `"return_progress": true` adds `prompt_progress` (llama-server extensions the web UI uses). Assistant messages may include `reasoning_content`; for Inkling it is
put back into the prompt so the conversation prefix matches what was generated and the KV cache is reused.

Up to `--parallel` replies are generated at once (see above); closing the connection stops that reply. There is no authentication: keep the
default `127.0.0.1` unless you trust the network (`--host 0.0.0.0` exposes it to the whole network).

Any OpenAI-compatible app can use it with base URL `http://127.0.0.1:8080/v1` and any API key.

### Embeddings (for search and similarity)

An embedding turns a text into a list of numbers; texts with similar meaning get similar lists. Apps use them to
search documents ("RAG"), group texts or find duplicates. Ask for them like this:

```powershell
curl.exe http://127.0.0.1:8080/v1/embeddings -H "Content-Type: application/json" -d '{\"input\": [\"The cat sat on the mat.\", \"A kitten rests on a rug.\"]}'
```

- `input` can be one text, a list of texts, or token ids. `"encoding_format": "base64"` sends the numbers packed
  (smaller), as OpenAI's libraries ask for by default.
- Each embedding is the model's final hidden state averaged over the text's tokens and scaled to length 1, the
  same as `llama-server --embeddings --pooling mean` (checked: cosine similarity 0.9999 with llama.cpp's on
  Qwen3.5-0.8B). For embedding models trained to use the last token (such as Qwen3-Embedding), start the server
  with `--pooling last`.
- Embeddings never disturb the conversations being answered: they use their own memory, so a chat's next message
  still continues from its cache.
- Ollama apps: `POST /api/embed` and `/api/embeddings` work too.

### Letting the model call your functions

Give the model a list of functions (`tools`) and it can answer with a request to call one instead of text. Your
program runs the function and sends the result back; the model then answers using it. This is how agents, coding
assistants and "search the web" features work.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "Is it raining in Paris?"}]
reply = client.chat.completions.create(model="local", messages=messages, tools=tools).choices[0].message
call = reply.tool_calls[0]                     # get_weather {"city": "Paris"}
messages += [reply, {"role": "tool", "tool_call_id": call.id, "content": "light rain, 14 C"}]
print(client.chat.completions.create(model="local", messages=messages, tools=tools).choices[0].message.content)
```

The reply has `finish_reason: "tool_calls"` and `message.tool_calls` (`arguments` is JSON text, as in OpenAI's
API); when streaming, each call arrives whole in one chunk's `delta.tool_calls`. A model may call several functions
at once, and with thinking on it thinks first. The prompt is written exactly as each model's own chat template does
(checked character by character against the templates of Qwen3.5, Qwen3.6, Ternary Bonsai and Inkling 2), including
the thinking of earlier steps of the same task, Bonsai's reasoning-effort line and Qwen3.6's `developer` messages.
Older Qwen3 models use their JSON call format. Also works through the Ollama API.

### Using it in place of Ollama

The server also speaks Ollama's API, so apps written for Ollama (Open WebUI, Continue, the `ollama` Python and
JavaScript libraries, ...) work unchanged. Start it on Ollama's port:

```powershell
.\build\ramyainfer.exe serve -m models\Qwen3.5-4B-Q4_K_M.packed --port 11434
```

| Endpoint | Notes |
| :--- | :--- |
| `POST /api/chat` | `messages` (with `images`), `stream` (default true, one JSON object per line), `think` (`true`/`false` or `"low"`/`"medium"`/`"high"`), `format` (`"json"` or a JSON schema), `options` (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `num_predict`, `stop`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`), `logprobs` + `top_logprobs`, `tools` (calls come back in `message.tool_calls`; send results as `{"role": "tool", "tool_name": ..., "content": ...}`) |
| `POST /api/generate` | `prompt`, `system`, `raw`, plus the fields above; the reply is in `response`, thinking in `thinking` |
| `POST /api/embed`, `POST /api/embeddings` | embeddings: `input` (text or list) returns `embeddings`; the older `prompt` form returns `embedding` |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | the models in `models` (`tags`), the loaded one (`ps`), its template and context length (`show`) |

The `model` field picks the model, as described above for `/v1/models`. `/api/pull` and the other model-management
endpoints return 501 (use `ramyainfer pull` to download).

### Apps made for Claude or for OpenAI's Responses API

Some apps and libraries talk to Anthropic's API (`/v1/messages`, used by the `anthropic` Python and JavaScript
libraries and tools built on them) or to OpenAI's newer Responses API (`/v1/responses`). The server answers both, so
these apps can use a local model by changing their base URL:

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="local", max_tokens=512,
                             messages=[{"role": "user", "content": "Name three rivers in India."}])
print(msg.content[0].text)

from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
first = client.responses.create(model="local", input="My name is Asha.")
again = client.responses.create(model="local", input="What is my name?", previous_response_id=first.id)
print(again.output_text)
```

**Anthropic `/v1/messages`:** `system`, `messages` with `text`, `image` (base64), `tool_use`, `tool_result`,
`thinking` and text `document` blocks, `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `tools`
(`input_schema`), `tool_choice` `{"type": "none"}`, `thinking` `{"type": "enabled"}` (thinking is off unless asked,
as in Anthropic's API), `stream`. Replies have `content` blocks (`thinking`, `text`, `tool_use`), `stop_reason`
(`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`), `stop_sequence` and `usage` (with
`cache_read_input_tokens` = prompt tokens re-used from the cache). Streaming sends Anthropic's events
(`message_start`, `content_block_start` / `_delta` / `_stop`, `message_delta`, `message_stop`).
`/v1/messages/count_tokens` returns `{"input_tokens": n}`.

**OpenAI `/v1/responses`:** `input` (text, or a list of messages with `input_text` / `input_image` parts,
`function_call` and `function_call_output` items), `instructions`, `previous_response_id` (the server remembers
the last 256 responses), `max_output_tokens`, `temperature`, `top_p`, `tools` (functions), `reasoning.effort`,
`text.format` (`json_schema` / `json_object`), `store`, `stream`. Replies have `output` items (`reasoning` with the
thinking, `message` with `output_text`, `function_call`), `status` (`incomplete` when `max_output_tokens` ran out)
and `usage`; streaming sends the `response.*` events (`response.output_text.delta`, ...). Hosted tools such as web
search are not available (they need OpenAI's servers) and are skipped.

Both were checked with the official `anthropic` and `openai` Python libraries (text, streaming, thinking, tool calls
and their results, pictures, stop sequences, length limits, JSON output, follow-ups by `previous_response_id`).
Pictures must be sent inline (base64); the server does not download URLs.

## Model files: `.gguf` and `.packed`

`.packed` files keep the original GGUF bytes plus weight layouts (`P_ROWPANEL8` structure-of-arrays panels) that the CPU
kernels stream without gathers. They load faster. `run` and `bench` create the `.packed` next to a `.gguf`
automatically the first time; `chat`/`web`/`serve` load a `.gguf` directly too.

```powershell
.\build\ramyainfer.exe pack models\Qwen3.5-0.8B-Q8_0.gguf            # sibling .packed, original untouched
.\build\ramyainfer.exe pack --inplace models\Qwen3.5-0.8B-Q8_0.gguf  # in place, crash-safe journal (not for PTQ1_0, K-quant or MoE models)
.\build\ramyainfer.exe unpack models\Qwen3.5-0.8B-Q8_0.packed restored.gguf   # byte-identical GGUF (SHA-256 checked)
.\build\ramyainfer.exe inspect models\Qwen3.5-0.8B-Q8_0.packed
```

> PQ2_0 (Ternary Bonsai) panels use the bit-plane layout `P_ROWPANEL8_PQ2PL` since 2026-12-01; an older Bonsai
> `.packed` is rejected at load. Delete it and pack again (about a minute for the 27B).

## Checking your machine

```powershell
.\build\ramyainfer.exe probe      # CPU features, P/E cores, RAM budget, GPU memory, IoRing support
.\build\ramyainfer.exe bench-hw   # memory bandwidth, GEMV streaming rate, P vs P+E scaling, GEMM GOP/s
.\build\ramyainfer.exe bench-io C:\path\to\large_model.gguf   # unbuffered SSD read speed
```

## Running the verification suites

The suites expect models in `models\` (or `$RI_MODELS_DIR` on Linux): `Qwen3.5-0.8B-Q8_0.packed` for the Slice 1–2,
feature and chat suites (`ramyainfer pull qwen3.5-0.8b`, then `ramyainfer pack`), plus Qwen3.5 / Bonsai / MoE models
for `test_slice3 --real`, `Qwen3.5-0.8B-Q4_K_M.packed` (draft-model test) and `vision/mmproj-Qwen3.5-0.8B-F16.gguf`
(picture test). Suites skip the tests whose model is missing.

```powershell
.\build\test_slice1.exe          # hardware probe, 0% idle CPU, IoRing, MemoryGovernor, .packed SHA-256, 1000 crash trials
.\build\test_slice2_kernels.exe  # tokenizer, Q8 quant, AVX-VNNI & AVX2 bit-exact GEMM/GEMV, attention, norms
.\build\test_slice2.exe          # 60-token parity vs llama.cpp, logit invariance, SuffixDecoding, 1024 ctx
.\build\test_slice3_kernels.exe  # PQ2_0, Q4_0, K-quant, NVFP4 JIT parity (1-13 tokens), FWHT, Inkling tokenizer
.\build\test_slice3.exe --real   # Qwen3.5, MoE cache/routing, prefix reuse, Bonsai 27B parity
.\build\test_inkling2.exe        # Inkling2 looped SWA/full attention, ShortConv, NVFP4/Q5_K/Q8_0, MoE cache
.\build\test_slice4.exe          # Vulkan compute (F32 + Q8_0 panels, chunking, GPU vs CPU)
.\build\test_cuda.exe            # NVIDIA only: CUDA kernels and whole-model GPU decode vs CPU
.\build\test_features.exe        # 8/4-bit KV cache, LoRA, penalties + DRY, GBNF / JSON Schema, logprobs, draft model, pictures
.\build\test_chat.exe            # tool-call parsing, template rendering, thinking / answer / tool-call splitting
```

GitHub Actions (`.github/workflows/build.yml`) builds Windows and Linux on every push and runs the kernel suites,
the Qwen3.5-0.8B suites and a chat/server smoke test. Pushing a tag `v*` publishes the release downloads.

## Performance tips

1. **Keep `-t 0`** (the default). On Intel 12th–14th gen laptops 4 P-cores alone cannot saturate dual-channel DDR5;
   auto mode adds E-cores during large matmuls and keeps them idle otherwise.
2. **Plug in the charger.** Thin laptops throttle heavily on battery or in quiet/eco power modes.
3. **Models larger than RAM** (Inkling 2 Mini, Qwen3.6-35B-A3B on 16 GB): decode speed depends on the
   SSD and on what is already cached; the first answers are slower than later ones. Close other large programs.
4. **Optional 2 MiB large pages:** grant your account "Lock pages in memory" (`secpol.msc`) and sign in again; weight
   memory then uses `MEM_LARGE_PAGES` automatically.
5. **The PC stays usable while a model runs.** The program runs below normal priority, so whatever you are using is
   served first and an idle PC loses no speed. It also leaves at least 2 GB (or 1/8 of RAM) free for Windows and your
   apps. `--priority normal` (or `high`) on any command, or the `RI_PRIORITY` setting, changes the priority.
6. **Full-quality (BF16) models answer faster with a draft.** Give a smaller file of the same model as the draft, for
   example `--draft models\Nanbeige4.3-3B-Q4_K_M.packed` with the BF16 Nanbeige: the small one guesses a few words
   ahead and the BF16 model checks them all at once (about +17% here; every word is still the BF16 model's choice).
