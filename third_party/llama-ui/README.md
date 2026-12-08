# llama.cpp web UI ("Llama Chat"), prebuilt

`llama-ui-b12669.tar.gz` is the prebuilt chat web page of [llama.cpp](https://github.com/ggml-org/llama.cpp)
(source: `ui/apps/chat` at tag `b12669`), exactly as llama.cpp publishes it:

- downloaded from `https://huggingface.co/buckets/ggml-org/llama-ui/resolve/b12669/dist.tar.gz`
- SHA-256 `cb89937dbbcde0d86cf7e842d7799ee663d1ac0b42ffc74ef6d9ff77fcc3ec7c`, matching the
  `dist.tar.gz.sha256` published next to it

It is unmodified. `cmake/embed_llama_ui.cmake` gzips every file in it and compiles them into `ramyainfer`, and
`ramyainfer serve` / `ramyainfer web` serve them at `/`. The server answers the llama-server endpoints the page
uses (`/props`, `/v1/models`, `/slots`, `/v1/chat/completions` with `timings` and `prompt_progress`, ...).

License: MIT, see [LICENSE](LICENSE).

To update: download a newer `dist.tar.gz` from the same place, check its `.sha256`, replace the file, update the
name in `CMakeLists.txt` and this README, and test the page with `ramyainfer web`.
