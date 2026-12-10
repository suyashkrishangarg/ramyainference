// DFlash / DFlash2 block-diffusion drafter for Qwen35Model. Included at the end of qwen35.cpp (same translation unit:
// it uses that file's matmul helpers).
//
// A DFlash drafter is a small transformer that reads the TARGET's hidden states. Per committed position it takes the
// outputs of a few target layers (the "taps"), concatenates them, projects them with fc (taps * E -> E) and
// hidden_norm, and turns that row into one K/V entry per drafter layer (k_proj / v_proj, k_norm, RoPE): the context.
// To draft, it runs a block [anchor, mask, mask, ...] (the target's embeddings of the last committed token and of the
// mask token) through its layers; each block row attends to the context entries and to the block's own rows (causal
// or not, per layer; sliding-window layers see the last `window` positions). The final rows go through the target's
// LM head: row i (i >= 1) proposes the token at anchor position + i, all in one pass.
//
// DFlash2 (GGUF arch "dflash" with selector_* tensors) adds:
//   - a dynamic causal 2-tap depthwise conv in the block around attention and around the MLP: dyn = conv_proj(xn)
//     ([side][tap][group] coefficients per row), weight[c] = dyn[side][tap][c / group_size] + base[side][tap][c],
//     y[t][c] = sum_tap weight[t][tap][c] * x[t - tap][c] (zero before the block start); side 0 before q/k/v and
//     gate/up, side 1 on the attention output and the MLP output.
//   - a candidate selector: per row the top-16 logits, a rank-256 gate = selector_hidden(final row), and the
//     greedy walk score[j] = logit[j] + dot(succ[cand_j], pred[prev] * gate), prev = the previous pick (anchor first).
//
// References: z-lab/dflash (dflash/model.py, Apache-2.0); llama.cpp-style dflash graph in Strata's vendored llama
// (MIT); Strata's DFlash2 selector kernel (MIT). Drafts only propose: verify_draft_tokens decides, so the output is
// exactly the target's.

struct Qwen35Model::DFlash {
    struct Layer {
        Qwen35TensorRef q, k, v, o, gate, up, down, aconv, fconv;
        std::vector<float> attn_norm, ffn_norm, q_norm, k_norm, aconv_base, fconv_base;
        bool sliding = false, causal = true;
    };
    uint32_t E = 0, L = 0, H = 0, Hkv = 0, D = 0, F = 0, T = 0, trained_block = 16, block = 8, window = 0;
    uint32_t conv_k = 0, conv_g = 0, rank = 0, topk = 0;
    int32_t mask_id = -1;
    float theta = 1e7f, eps = 1e-6f, logit_scale = 1.0f, softcap = 0.0f;
    std::vector<int32_t> tap_slot;   // per target layer: index among the taps, -1 none
    Qwen35TensorRef fc, sel_hidden;
    std::vector<float> hidden_norm, out_norm;
    std::vector<BlockQ8_0> sel_prev, sel_next; // [vocab][rank / 32]
    std::vector<Layer> layers;
    std::vector<std::vector<uint8_t>> store;
    std::string kind;
    // context ring: slot = pos % cap; tag = epoch << 32 | pos (one tag per slot, shared by every layer)
    uint32_t cap = 0;
    std::vector<std::vector<float>> K, V; // per layer [cap][Hkv * D]
    std::vector<int64_t> tag;
    int64_t epoch = 1;
    std::vector<int32_t> fed;              // token fed at each position of this epoch's lineage
    // decode rows wait here and are projected together before the next draft (one pass over the weights)
    std::vector<float> pend_taps;
    std::vector<int32_t> pend_tok;
    uint32_t pend_pos0 = 0;
    Q8ActBatch act;
    std::vector<float> x, g, kbuf, vbuf, h, xn, xc, dyn, q, kb, vb, att, o, gt, up, logits, sel_g;
    // adaptive block: per-draft acceptance estimate from recent rounds, and plain-decode steps left before a probe
    bool adaptive = true, q4 = true;
    double s_acc = 1.5, s_rej = 1.0; // a neutral start (p ~ 0.57): the first block is short, it grows as drafts land
    uint32_t plain_left = 0, last_block = 0;
    // stats
    uint64_t rounds = 0, ctx_rows = 0, plain_steps = 0;
    double ms_draft = 0, ms_ctx = 0, ms_attn = 0, ms_head = 0, ms_mm = 0;
};

namespace {

// Adaptive block cost model, in plain decode steps (see dflash_propose).
// Qwen3.5-4B Q4_K_M + its Q8_0 DFlash drafter, i5-13420H: a verify of B rows ~ 1.15 + 0.14 (B - 1) decode steps, a
// draft ~ 0.3 + 0.055 (B - 1) (its layers, attention and the target's LM head on B - 1 rows).
constexpr double kDfVerifyBase = 0.15, kDfVerifyPerRow = 0.14, kDfDraftBase = 0.3, kDfDraftPerRow = 0.055;
constexpr uint32_t kDfPlainRun = 6;

uint64_t dflash_qpf() {
    static const uint64_t f = [] { LARGE_INTEGER li{}; QueryPerformanceFrequency(&li); return static_cast<uint64_t>(li.QuadPart); }();
    return f;
}

// Rows x cols float matrix -> Q4_0 row-panel (ggml Q4_0 blocks: d = max / -8, q = x / d + 8, low nibbles hold
// values 0..15 of the block, high nibbles 16..31).
Qwen35TensorRef dflash_pack_q4(std::vector<std::vector<uint8_t>>& store, const float* w, uint64_t rows, uint64_t cols) {
    const uint64_t nkb = cols / 32;
    std::vector<BlockQ4_0> raw(rows * nkb);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t kb = 0; kb < nkb; ++kb) {
            const float* x = w + r * cols + kb * 32;
            float amax = 0.0f, mx = 0.0f;
            for (int i = 0; i < 32; ++i) if (std::fabs(x[i]) > amax) { amax = std::fabs(x[i]); mx = x[i]; }
            const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            BlockQ4_0& b = raw[r * nkb + kb];
            b.d = fp32_to_fp16(d);
            for (int i = 0; i < 16; ++i) {
                const int lo = (std::min)(15, static_cast<int>(x[i] * id + 8.5f));
                const int hi = (std::min)(15, static_cast<int>(x[i + 16] * id + 8.5f));
                b.qs[i] = static_cast<uint8_t>((std::max)(0, lo) | ((std::max)(0, hi) << 4));
            }
        }
    const uint64_t pb = rowpanel8_packed_bytes(GGMLType::Q4_0, cols, rows);
    store.emplace_back(pb);
    pack_rowpanel8(reinterpret_cast<const uint8_t*>(raw.data()), store.back().data(), cols, rows, GGMLType::Q4_0);
    Qwen35TensorRef ref{};
    ref.type = GGMLType::Q4_0;
    ref.pack_type = P_ROWPANEL8;
    ref.cols = cols;
    ref.rows = rows;
    ref.ptr = store.back().data();
    ref.bytes = pb;
    ref.owned = true;
    return ref;
}

// Rows x cols float matrix -> Q8_0 row-panel (the layout matmul_qweight reads).
Qwen35TensorRef dflash_pack_q8(std::vector<std::vector<uint8_t>>& store, const float* w, uint64_t rows, uint64_t cols) {
    const uint64_t nkb = cols / 32;
    std::vector<BlockQ8_0> raw(rows * nkb);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t kb = 0; kb < nkb; ++kb) {
            const float* x = w + r * cols + kb * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(x[i]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            BlockQ8_0& b = raw[r * nkb + kb];
            b.d = fp32_to_fp16(d);
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(std::lround(x[i] * id));
        }
    const uint64_t pb = rowpanel8_packed_bytes(GGMLType::Q8_0, cols, rows);
    store.emplace_back(pb);
    pack_rowpanel8(reinterpret_cast<const uint8_t*>(raw.data()), store.back().data(), cols, rows, GGMLType::Q8_0);
    Qwen35TensorRef ref{};
    ref.type = GGMLType::Q8_0;
    ref.pack_type = P_ROWPANEL8;
    ref.cols = cols;
    ref.rows = rows;
    ref.ptr = store.back().data();
    ref.bytes = pb;
    ref.owned = true;
    return ref;
}

Qwen35TensorRef dflash_pack_q8_raw(std::vector<std::vector<uint8_t>>& store, const uint8_t* blocks, uint64_t rows, uint64_t cols) {
    const uint64_t pb = rowpanel8_packed_bytes(GGMLType::Q8_0, cols, rows);
    store.emplace_back(pb);
    pack_rowpanel8(blocks, store.back().data(), cols, rows, GGMLType::Q8_0);
    Qwen35TensorRef ref{};
    ref.type = GGMLType::Q8_0;
    ref.pack_type = P_ROWPANEL8;
    ref.cols = cols;
    ref.rows = rows;
    ref.ptr = store.back().data();
    ref.bytes = pb;
    ref.owned = true;
    return ref;
}

inline float dflash_dot(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s0 = _mm256_add_ps(s0, s1);
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    float s = _mm_cvtss_f32(r);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void dflash_axpy(float* y, const float* x, float a, size_t n) {
    const __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}

// One Q8_0 row of `n` values to floats.
inline void dflash_deq_row(const BlockQ8_0* row, float* out, size_t n) {
    for (size_t kb = 0; kb < n / 32; ++kb) {
        const float d = fp16_to_fp32(row[kb].d);
        for (int i = 0; i < 32; ++i) out[kb * 32 + i] = d * row[kb].qs[i];
    }
}

} // namespace

bool Qwen35Model::dflash_usable() const {
    return dflash_ && cfg_.hc == 0 && cfg_.n_loops <= 1 && !loop_ && images_.empty() && !cuda_dec_ && !cuda_q35_dec_ &&
           !multi_;
}

Result<void> Qwen35Model::load_dflash(const std::wstring& path_in, uint32_t block) {
    namespace fs = std::filesystem;
    auto d = std::make_shared<DFlash>();
    const size_t TE = cfg_.n_embd;
    std::error_code ec;
    fs::path path(path_in);
    if (fs::is_directory(path, ec)) path /= "model.safetensors";
    const std::string pname = posix_name_of(path.wstring());
    auto bad = [&](const std::string& m) { return fail("--dflash " + pname + ": " + m); };

    // Tensor access: name -> floats (any of F32 / F16 / BF16 / Q8_0), or Q8_0 blocks as they are.
    std::function<Result<void>(const std::string&, std::vector<uint64_t>, std::vector<float>&)> get_f32;
    std::function<bool(const std::string&)> has;
    std::function<Result<Qwen35TensorRef>(const std::string&, uint64_t, uint64_t)> get_mat; // rows (out) x cols (in)
    std::function<Result<std::vector<BlockQ8_0>>(const std::string&, uint64_t, uint64_t)> get_q8_rows;

    std::ifstream file(path, std::ios::binary);
    if (!file) return bad("cannot open the file");
    auto read_at = [&](uint64_t off, uint64_t n, std::vector<uint8_t>& out) -> bool {
        out.resize(n);
        file.clear();
        file.seekg(static_cast<std::streamoff>(off));
        return static_cast<bool>(file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n)));
    };
    auto to_f32 = [&](const std::vector<uint8_t>& raw, const std::string& dt, uint64_t n, std::vector<float>& out) -> bool {
        out.resize(n);
        if (dt == "F32" && raw.size() == n * 4) { std::memcpy(out.data(), raw.data(), n * 4); return true; }
        if ((dt == "BF16" || dt == "F16") && raw.size() == n * 2) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            if (dt == "BF16") for (uint64_t i = 0; i < n; ++i) { const uint32_t u = uint32_t(p[i]) << 16; std::memcpy(&out[i], &u, 4); }
            else for (uint64_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(p[i]);
            return true;
        }
        if (dt == "Q8_0" && raw.size() == n / 32 * sizeof(BlockQ8_0)) {
            dflash_deq_row(reinterpret_cast<const BlockQ8_0*>(raw.data()), out.data(), n);
            return true;
        }
        return false;
    };

    const bool is_gguf = [&] { char m[4]{}; file.read(m, 4); return std::memcmp(m, "GGUF", 4) == 0; }();
    std::shared_ptr<GGUFFile> gg;
    std::shared_ptr<SafetensorsFile> sf;
    std::map<std::string, const SafetensorInfo*, std::less<>> st_by;
    if (is_gguf) {
        auto g = GGUFFile::open(path.wstring());
        if (!g) return bad(g.error().message);
        gg = std::make_shared<GGUFFile>(std::move(*g));
        if (gg->get_str("general.architecture").value_or("") != "dflash") return bad("not a DFlash GGUF (architecture is not \"dflash\")");
        auto tinfo = [&](const std::string& n) { return gg->find_tensor(n); };
        auto dtname = [](GGMLType t) -> std::string {
            switch (t) { case GGMLType::F32: return "F32"; case GGMLType::F16: return "F16"; case GGMLType::BF16: return "BF16";
                         case GGMLType::Q8_0: return "Q8_0"; default: return "?"; }
        };
        has = [=](const std::string& n) { return tinfo(n) != nullptr; };
        get_f32 = [=, &read_at, &to_f32](const std::string& n, std::vector<uint64_t> want, std::vector<float>& out) -> Result<void> {
            const GGUFTensorInfo* t = tinfo(n);
            if (!t) return fail("--dflash: missing tensor " + n);
            uint64_t cnt = 1;
            for (uint32_t i = 0; i < t->ndims; ++i) cnt *= t->dims[i];
            uint64_t wc = 1;
            for (auto w : want) wc *= w;
            if (cnt != wc) return fail("--dflash: " + n + " has an unexpected size");
            std::vector<uint8_t> raw;
            if (!read_at(t->file_offset, t->byte_size, raw) || !to_f32(raw, dtname(t->type), cnt, out))
                return fail("--dflash: cannot read " + n + " (type " + dtname(t->type) + ")");
            return {};
        };
        get_q8_rows = [=, &read_at](const std::string& n, uint64_t rows, uint64_t cols) -> Result<std::vector<BlockQ8_0>> {
            const GGUFTensorInfo* t = tinfo(n);
            if (!t) return fail("--dflash: missing tensor " + n);
            if (t->dims[0] != cols || t->dims[1] != rows) return fail("--dflash: " + n + " has an unexpected shape");
            std::vector<BlockQ8_0> out(rows * (cols / 32));
            std::vector<uint8_t> raw;
            if (t->type == GGMLType::Q8_0) {
                if (!read_at(t->file_offset, t->byte_size, raw) || raw.size() != out.size() * sizeof(BlockQ8_0))
                    return fail("--dflash: cannot read " + n);
                std::memcpy(out.data(), raw.data(), raw.size());
                return out;
            }
            return fail("--dflash: " + n + " must be Q8_0");
        };
    } else {
        file.close();
        auto s = SafetensorsFile::open(path.wstring());
        if (!s) return bad(s.error().message);
        sf = std::make_shared<SafetensorsFile>(std::move(*s));
        for (const auto& t : sf->tensors) st_by[t.name] = &t;
        file.open(path, std::ios::binary);
        has = [&](const std::string& n) { return st_by.count(n) > 0; };
        get_f32 = [&](const std::string& n, std::vector<uint64_t> want, std::vector<float>& out) -> Result<void> {
            auto it = st_by.find(n);
            if (it == st_by.end()) return fail("--dflash: missing tensor " + n);
            uint64_t cnt = 1, wc = 1;
            for (auto x : it->second->shape) cnt *= x;
            for (auto w : want) wc *= w;
            if (cnt != wc) return fail("--dflash: " + n + " has an unexpected size");
            std::vector<uint8_t> raw;
            if (!read_at(it->second->data_offset, it->second->byte_size, raw) || !to_f32(raw, it->second->dtype, cnt, out))
                return fail("--dflash: cannot read " + n + " (dtype " + it->second->dtype + ")");
            return {};
        };
    }
    // Q8_0 by default: at the block sizes that pay off (8-16 rows) the drafter is compute-bound and the Q8_0 kernel
    // is faster (block 12: 67 vs 80 ms a round); RI_DFLASH_Q4=1 halves its memory instead.
    const char* q4env = std::getenv("RI_DFLASH_Q4");
    d->q4 = q4env && *q4env == '1';
    get_mat = [&](const std::string& n, uint64_t rows, uint64_t cols) -> Result<Qwen35TensorRef> {
        if (cols % 32) return fail("--dflash: " + n + " width is not a multiple of 32");
        if (gg && !d->q4) {
            const GGUFTensorInfo* t = gg->find_tensor(n);
            if (t && t->type == GGMLType::Q8_0) {
                auto rws = get_q8_rows(n, rows, cols);
                if (!rws) return rws.error();
                return dflash_pack_q8_raw(d->store, reinterpret_cast<const uint8_t*>(rws->data()), rows, cols);
            }
        }
        std::vector<float> w;
        if (gg && gg->find_tensor(n) && gg->find_tensor(n)->type == GGMLType::Q8_0) {
            auto rws = get_q8_rows(n, rows, cols);
            if (!rws) return rws.error();
            w.resize(rows * cols);
            for (uint64_t r = 0; r < rows; ++r) dflash_deq_row(rws->data() + r * (cols / 32), w.data() + r * cols, cols);
        } else if (auto r = get_f32(n, {rows, cols}, w); !r) {
            return r.error();
        }
        return d->q4 ? dflash_pack_q4(d->store, w.data(), rows, cols) : dflash_pack_q8(d->store, w.data(), rows, cols);
    };

    // ---- configuration
    std::vector<int64_t> taps_hs; // hidden-states indices (HF convention: 0 = embeddings, i = output of layer i - 1)
    std::vector<bool> causal_per;
    std::vector<bool> sliding_per;
    if (gg) {
        auto u = [&](const char* k, uint64_t def) { return gg->get_u64(k).value_or(def); };
        d->E = static_cast<uint32_t>(u("dflash.embedding_length", 0));
        d->L = static_cast<uint32_t>(u("dflash.block_count", 0));
        d->H = static_cast<uint32_t>(u("dflash.attention.head_count", 0));
        d->Hkv = static_cast<uint32_t>(u("dflash.attention.head_count_kv", 0));
        d->D = static_cast<uint32_t>(u("dflash.attention.key_length", 128));
        d->F = static_cast<uint32_t>(u("dflash.feed_forward_length", 0));
        d->trained_block = static_cast<uint32_t>(u("dflash.block_size", 16));
        d->window = static_cast<uint32_t>(u("dflash.attention.sliding_window", 0));
        d->conv_k = static_cast<uint32_t>(u("dflash.conv_kernel_size", 0));
        d->conv_g = static_cast<uint32_t>(u("dflash.conv_group_size", 0));
        d->rank = static_cast<uint32_t>(u("dflash.selector_rank", 0));
        d->topk = static_cast<uint32_t>(u("dflash.selector_top_k", 0));
        d->mask_id = static_cast<int32_t>(u("tokenizer.ggml.mask_token_id", static_cast<uint64_t>(-1)));
        d->theta = static_cast<float>(gg->get_f64("dflash.rope.freq_base").value_or(1e7));
        d->eps = static_cast<float>(gg->get_f64("dflash.attention.layer_norm_rms_epsilon").value_or(1e-6));
        d->logit_scale = static_cast<float>(gg->get_f64("dflash.logit_scale").value_or(1.0));
        d->softcap = static_cast<float>(gg->get_f64("dflash.final_logit_softcapping").value_or(0.0));
        if (const GGUFValue* v = gg->find_kv("dflash.target_layers"))
            for (const auto& e : v->arr) taps_hs.push_back(e.as_i64().value_or(-1));
        auto bool_arr = [&](const char* k, std::vector<bool>& out, bool def) {
            out.assign(d->L, def);
            if (const GGUFValue* v = gg->find_kv(k)) {
                if (v->type == GGUFValType::ARRAY) { for (size_t i = 0; i < v->arr.size() && i < d->L; ++i) out[i] = v->arr[i].as_bool().value_or(def); }
                else out.assign(d->L, v->as_bool().value_or(def));
            }
        };
        bool_arr("dflash.attention.causal", causal_per, true);
        bool_arr("dflash.attention.sliding_window_pattern", sliding_per, d->window > 0);
        if (gg->get_u64("dflash.hyper_connection_count").value_or(0) > 0) return bad("DSpark / DeepSeek drafters are not supported");
        if (has("d2t") || has("dspark_markov_w1.weight")) return bad("this drafter variant is not supported");
        d->kind = d->rank > 0 ? "DFlash2" : "DFlash";
    } else {
        // z-lab layout: config.json next to model.safetensors
        std::ifstream cf(path.parent_path() / "config.json", std::ios::binary);
        if (!cf) return bad("config.json is missing next to the safetensors file");
        const std::string txt((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        auto js = parse_json(txt);
        if (!js) return bad("config.json is not valid JSON");
        auto num = [&](const JsonValue* o, const char* k, double def) {
            const JsonValue* v = o ? o->get(k) : nullptr;
            return v && v->as_double() ? *v->as_double() : def;
        };
        d->E = static_cast<uint32_t>(num(&*js, "hidden_size", 0));
        d->L = static_cast<uint32_t>(num(&*js, "num_hidden_layers", 0));
        d->H = static_cast<uint32_t>(num(&*js, "num_attention_heads", 0));
        d->Hkv = static_cast<uint32_t>(num(&*js, "num_key_value_heads", 0));
        d->D = static_cast<uint32_t>(num(&*js, "head_dim", 128));
        d->F = static_cast<uint32_t>(num(&*js, "intermediate_size", 0));
        d->eps = static_cast<float>(num(&*js, "rms_norm_eps", 1e-6));
        const JsonValue* rp = js->get("rope_parameters");
        d->theta = static_cast<float>(num(rp, "rope_theta", num(&*js, "rope_theta", 1e7)));
        d->window = js->get("use_sliding_window") && js->get("use_sliding_window")->as_bool() && *js->get("use_sliding_window")->as_bool()
                        ? static_cast<uint32_t>(num(&*js, "sliding_window", 0)) : 0;
        const JsonValue* dc = js->get("dflash_config");
        d->trained_block = static_cast<uint32_t>(num(dc, "block_size", 16));
        d->mask_id = static_cast<int32_t>(num(dc, "mask_token_id", -1));
        if (const JsonValue* tl = dc ? dc->get("target_layer_ids") : nullptr; tl && tl->as_array())
            for (const JsonValue& e : *tl->as_array()) taps_hs.push_back(static_cast<int64_t>(e.as_double().value_or(-2)) + 1);
        sliding_per.assign(d->L, false);
        causal_per.assign(d->L, true);
        if (const JsonValue* lt = js->get("layer_types"); lt && lt->as_array()) {
            for (size_t i = 0; i < lt->as_array()->size() && i < d->L; ++i) {
                const JsonValue& e = (*lt->as_array())[i];
                const bool sl = e.as_string() && *e.as_string() == "sliding_attention";
                sliding_per[i] = sl && d->window > 0;
                causal_per[i] = sl; // the reference: sliding layers causal, the full-attention layer bidirectional
            }
        }
        d->kind = "DFlash";
    }
    d->T = static_cast<uint32_t>(taps_hs.size());
    if (d->E != TE) return bad("its hidden size (" + std::to_string(d->E) + ") is not this model's (" + std::to_string(TE) + "): it was made for another model");
    if (!d->L || !d->H || !d->Hkv || !d->F || d->T == 0 || d->D % 32 || d->H % d->Hkv || d->mask_id < 0 ||
        d->mask_id >= static_cast<int32_t>(cfg_.vocab_size))
        return bad("incomplete DFlash configuration");
    d->tap_slot.assign(cfg_.n_layer, -1);
    for (uint32_t i = 0; i < d->T; ++i) {
        const int64_t after = taps_hs[i] - 1; // tap the output of this target layer
        if (after < 0 || after >= static_cast<int64_t>(cfg_.n_layer)) return bad("target layer " + std::to_string(taps_hs[i]) + " is not in this model");
        d->tap_slot[static_cast<size_t>(after)] = static_cast<int32_t>(i);
    }
    d->adaptive = block == 0; // --dflash-block N fixes the block size
    d->block = (std::max)(2u, (std::min)(block ? block : d->trained_block, d->trained_block));
    if (d->rank) {
        if (d->conv_k == 0 || d->conv_g == 0 || d->E % d->conv_g || d->rank % 32 || d->topk == 0 || d->topk > 64)
            return bad("incomplete DFlash2 configuration");
    }

    // ---- weights
    const uint64_t E = d->E, qd = uint64_t(d->H) * d->D, kvd = uint64_t(d->Hkv) * d->D, F = d->F;
    const bool G = static_cast<bool>(gg);
    auto nm = [&](const char* gguf, const char* st, int il = -1) {
        std::string s = G ? gguf : st;
        if (il >= 0) s = (G ? "blk." : "layers.") + std::to_string(il) + "." + s;
        return s;
    };
    {
        auto r = get_mat(G ? "fc.weight" : "fc.weight", E, uint64_t(d->T) * E);
        if (!r) return r.error();
        d->fc = *r;
    }
    if (auto r = get_f32(nm("enc.output_norm.weight", "hidden_norm.weight"), {E}, d->hidden_norm); !r) return r;
    if (auto r = get_f32(nm("output_norm.weight", "norm.weight"), {E}, d->out_norm); !r) return r;
    d->layers.resize(d->L);
    for (uint32_t il = 0; il < d->L; ++il) {
        auto& Ly = d->layers[il];
        const int i = static_cast<int>(il);
        if (auto r = get_f32(nm("attn_norm.weight", "input_layernorm.weight", i), {E}, Ly.attn_norm); !r) return r;
        if (auto r = get_f32(nm("ffn_norm.weight", "post_attention_layernorm.weight", i), {E}, Ly.ffn_norm); !r) return r;
        if (auto r = get_f32(nm("attn_q_norm.weight", "self_attn.q_norm.weight", i), {d->D}, Ly.q_norm); !r) return r;
        if (auto r = get_f32(nm("attn_k_norm.weight", "self_attn.k_norm.weight", i), {d->D}, Ly.k_norm); !r) return r;
        struct M { Qwen35TensorRef* dst; const char* g; const char* s; uint64_t rows, cols; };
        const M ms[] = {{&Ly.q, "attn_q.weight", "self_attn.q_proj.weight", qd, E},
                        {&Ly.k, "attn_k.weight", "self_attn.k_proj.weight", kvd, E},
                        {&Ly.v, "attn_v.weight", "self_attn.v_proj.weight", kvd, E},
                        {&Ly.o, "attn_output.weight", "self_attn.o_proj.weight", E, qd},
                        {&Ly.gate, "ffn_gate.weight", "mlp.gate_proj.weight", F, E},
                        {&Ly.up, "ffn_up.weight", "mlp.up_proj.weight", F, E},
                        {&Ly.down, "ffn_down.weight", "mlp.down_proj.weight", E, F}};
        for (const M& m : ms) {
            auto r = get_mat(nm(m.g, m.s, i), m.rows, m.cols);
            if (!r) return r.error();
            *m.dst = *r;
        }
        Ly.sliding = il < sliding_per.size() && sliding_per[il];
        Ly.causal = il < causal_per.size() ? causal_per[il] : true;
        if (d->rank) {
            const uint64_t dyn = uint64_t(E / d->conv_g) * d->conv_k * 2;
            auto ra = get_mat(nm("attn_conv_proj.weight", "", i), dyn, E);
            if (!ra) return ra.error();
            Ly.aconv = *ra;
            auto rf = get_mat(nm("ffn_conv_proj.weight", "", i), dyn, E);
            if (!rf) return rf.error();
            Ly.fconv = *rf;
            if (auto r = get_f32(nm("attn_conv_base", "", i), {E, d->conv_k, 2}, Ly.aconv_base); !r) return r;
            if (auto r = get_f32(nm("ffn_conv_base", "", i), {E, d->conv_k, 2}, Ly.fconv_base); !r) return r;
        }
    }
    if (d->rank) {
        auto sh = get_mat("selector_hidden.weight", d->rank, E);
        if (!sh) return sh.error();
        d->sel_hidden = *sh;
        auto sp = get_q8_rows("selector_predecessor.weight", cfg_.vocab_size, d->rank);
        if (!sp) return sp.error();
        d->sel_prev = std::move(*sp);
        auto ss = get_q8_rows("selector_successor.weight", cfg_.vocab_size, d->rank);
        if (!ss) return ss.error();
        d->sel_next = std::move(*ss);
    }

    // ---- context ring: the sliding window (or 4096) positions, capped by the context size
    const uint32_t want = d->window ? d->window : 4096u;
    d->cap = (std::min)(run_cfg_.max_context, want) + 64;
    d->K.assign(d->L, std::vector<float>(size_t(d->cap) * kvd));
    d->V.assign(d->L, std::vector<float>(size_t(d->cap) * kvd));
    d->tag.assign(d->cap, -1);

    uint64_t bytes = 0;
    for (const auto& b : d->store) bytes += b.size();
    bytes += (d->sel_prev.size() + d->sel_next.size()) * sizeof(BlockQ8_0);
    std::fprintf(stderr, "[dflash] %s drafter %s: %u layers, taps after target layers", d->kind.c_str(), pname.c_str(), d->L);
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) if (d->tap_slot[il] >= 0) std::fprintf(stderr, " %u", il);
    std::fprintf(stderr, ", block %s%u (trained %u), %.0f MiB %s weights + %.0f MiB context\n", d->adaptive ? "up to " : "", d->block,
                 d->trained_block, bytes / 1048576.0, d->q4 ? "Q4_0" : "Q8_0",
                 2.0 * d->L * d->cap * kvd * 4 / 1048576.0);
    dflash_ = std::move(d);
    return {};
}

void Qwen35Model::dflash_tap(uint32_t il, size_t n_tokens) {
    const int32_t s = dflash_->tap_slot[il];
    if (s < 0) return;
    const size_t E = cfg_.n_embd, T = dflash_->T;
    if (dflash_taps_.size() < n_tokens * T * E) dflash_taps_.resize(n_tokens * T * E);
    for (size_t t = 0; t < n_tokens; ++t)
        std::memcpy(dflash_taps_.data() + (t * T + static_cast<size_t>(s)) * E, hidden_.data() + t * E, E * sizeof(float));
}

void Qwen35Model::dflash_begin(const std::vector<int32_t>& prompt, size_t reuse) {
    DFlash& d = *dflash_;
    if (!d.pend_tok.empty() && d.pend_pos0 + d.pend_tok.size() <= reuse) (void)dflash_flush(); // still this lineage
    d.pend_taps.clear();
    d.pend_tok.clear();
    // The ring's rows below `reuse` stay only if they were made from this same prompt prefix.
    size_t common = 0;
    while (common < d.fed.size() && common < reuse && d.fed[common] == prompt[common]) ++common;
    if (common < reuse && common < d.fed.size()) { ++d.epoch; d.fed.clear(); common = 0; }
    if (d.fed.size() > common) d.fed.resize(common);
    if (d.fed.size() < reuse) d.fed.resize(reuse, -1); // positions without context rows (never fed): skipped
}

// Context rows from the last evaluation (dflash_taps_ rows 0 .. n-1). Decode rows (defer) wait in a small buffer.
Result<void> Qwen35Model::dflash_feed(const int32_t* toks, size_t n, uint32_t pos0, bool defer) {
    DFlash& d = *dflash_;
    if (n == 0) return {};
    const size_t row = size_t(d.T) * d.E;
    const size_t pn = d.pend_tok.size();
    if (pn && (d.pend_pos0 + pn != pos0 || !defer || pn + n > 64)) {
        if (auto r = dflash_flush(); !r) return r;
    }
    if (defer) {
        if (d.pend_tok.empty()) d.pend_pos0 = pos0;
        d.pend_taps.insert(d.pend_taps.end(), dflash_taps_.begin(), dflash_taps_.begin() + static_cast<ptrdiff_t>(n * row));
        d.pend_tok.insert(d.pend_tok.end(), toks, toks + n);
        return {};
    }
    return dflash_project(dflash_taps_.data(), toks, n, pos0);
}

Result<void> Qwen35Model::dflash_flush() {
    DFlash& d = *dflash_;
    if (d.pend_tok.empty()) return {};
    auto r = dflash_project(d.pend_taps.data(), d.pend_tok.data(), d.pend_tok.size(), d.pend_pos0);
    d.pend_taps.clear();
    d.pend_tok.clear();
    return r;
}

Result<void> Qwen35Model::dflash_project(const float* taps, const int32_t* toks, size_t n, uint32_t pos0) {
    DFlash& d = *dflash_;
    const double t0 = qpc_now_ms(dflash_qpf());
    const size_t E = d.E, T = d.T, kvd = size_t(d.Hkv) * d.D;
    d.g.resize(n * E);
    d.kbuf.resize(n * kvd);
    d.vbuf.resize(n * kvd);
    prepare_act_kq(0, pool_, taps, d.act, n, T * E, false, 0, nullptr);
    matmul_qweight(jit_, pool_, d.fc, d.act, d.g.data());
    rmsnorm_batch_f32(pool_, d.g.data(), d.hidden_norm.data(), d.g.data(), n, E, d.eps);
    prepare_act_kq(0, pool_, d.g.data(), d.act, n, E, false, 0, nullptr);
    for (uint32_t il = 0; il < d.L; ++il) {
        auto& Ly = d.layers[il];
        const Qwen35TensorRef ws[2]{Ly.k, Ly.v};
        float* outs[2]{d.kbuf.data(), d.vbuf.data()};
        matmul_qweight_multi(jit_, pool_, ws, outs, 2, d.act);
        for (size_t t = 0; t < n; ++t) {
            float* kt = d.kbuf.data() + t * kvd;
            for (size_t h = 0; h < d.Hkv; ++h) rmsnorm_f32_avx2(kt + h * d.D, Ly.k_norm.data(), kt + h * d.D, d.D, d.eps);
            rope_neox_f32_avx2(kt, d.Hkv, d.D, d.D, pos0 + static_cast<uint32_t>(t), d.theta);
            const size_t slot = (pos0 + t) % d.cap;
            std::memcpy(d.K[il].data() + slot * kvd, kt, kvd * sizeof(float));
            std::memcpy(d.V[il].data() + slot * kvd, d.vbuf.data() + t * kvd, kvd * sizeof(float));
        }
    }
    for (size_t t = 0; t < n; ++t) {
        const uint64_t p = pos0 + t;
        d.tag[p % d.cap] = static_cast<int64_t>((uint64_t(d.epoch) << 32) | p);
        if (d.fed.size() <= p) d.fed.resize(p + 1, -1);
        d.fed[p] = toks ? toks[t] : -1;
    }
    d.ctx_rows += n;
    d.ms_ctx += qpc_now_ms(dflash_qpf()) - t0;
    return {};
}

Result<void> Qwen35Model::dflash_propose(int32_t anchor, uint32_t pos, size_t max_d, std::vector<int32_t>& out) {
    DFlash& d = *dflash_;
    out.clear();
    size_t B = (std::min)(size_t(d.block), max_d + 1);
    if (B < 2) return {};
    if (d.adaptive && d.plain_left > 0) { --d.plain_left; ++d.plain_steps; return {}; }
    if (auto r = dflash_flush(); !r) return r;
    if (d.adaptive) {
        // Pick the block that maximises expected tokens per unit of time. With per-draft acceptance p, a block of B
        // rows yields (1 - p^B) / (1 - p) tokens (accepted drafts + the target's own next token); a round costs a
        // verify of B rows plus a draft, in units of one plain decode step (measured on Qwen3.5-4B / 9B, i5-13420H).
        const double p = (std::min)(0.97, (d.s_acc + 0.5) / (d.s_acc + d.s_rej + 1.0));
        double best = 1.0;
        size_t best_b = 0;
        for (size_t b = 2; b <= B; ++b) {
            const double tok = (1.0 - std::pow(p, double(b))) / (1.0 - p);
            const double cost = 1.0 + kDfVerifyBase + kDfVerifyPerRow * double(b - 1) + kDfDraftBase + kDfDraftPerRow * double(b - 1);
            if (tok / cost > best) { best = tok / cost; best_b = b; }
        }
        if (best_b == 0) {
            // drafting does not pay now: decode plainly for a while, then probe with a short block
            d.plain_left = kDfPlainRun;
            d.s_acc = (std::max)(d.s_acc, 1.2); // the probe gets a fair chance
            return {};
        }
        B = best_b;
    }
    d.last_block = static_cast<uint32_t>(B);
    const double t0 = qpc_now_ms(dflash_qpf());
    const size_t E = d.E, H = d.H, Hkv = d.Hkv, D = d.D, F = d.F, qd = H * D, kvd = Hkv * D, rep = H / Hkv;
    d.h.resize(B * E);
    d.xn.resize(B * E);
    d.q.resize(B * qd);
    d.kb.resize(B * kvd);
    d.vb.resize(B * kvd);
    d.att.resize(B * qd);
    d.o.resize(B * E);
    d.gt.resize(B * F);
    d.up.resize(B * F);
    std::vector<int32_t> toks(B, d.mask_id);
    toks[0] = anchor;
    if (auto r = lookup_embeddings(toks.data(), B, d.h.data()); !r) return r.error();

    // the context slots this block can read: tags of this epoch below `pos`
    std::vector<uint32_t> ctx_pos;
    ctx_pos.reserve(d.cap);
    {
        const int64_t ep = static_cast<int64_t>(uint64_t(d.epoch) << 32);
        const uint32_t lo = pos > d.cap - 64 ? pos - (d.cap - 64) : 0;
        for (uint32_t p = lo; p < pos; ++p)
            if (d.tag[p % d.cap] == (ep | int64_t(p))) ctx_pos.push_back(p);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    // DFlash2 dynamic conv over the block rows (in place on x): dyn rows [B][2][K][groups]
    auto conv = [&](float* x, const float* dyn, const std::vector<float>& base, int side) {
        const size_t K = d.conv_k, gs = d.conv_g, ng = E / gs;
        d.xc.assign(B * E, 0.0f);
        for (size_t t = 0; t < B; ++t) {
            float* y = d.xc.data() + t * E;
            for (size_t tap = 0; tap < K && tap <= t; ++tap) {
                const float* xs = x + (t - tap) * E;
                const float* dc = dyn + t * (2 * K * ng) + (size_t(side) * K + tap) * ng;
                const float* bs = base.data() + (size_t(side) * K + tap) * E;
                for (size_t c = 0; c < E; ++c) y[c] += (dc[c / gs] + bs[c]) * xs[c];
            }
        }
        std::memcpy(x, d.xc.data(), B * E * sizeof(float));
    };

    for (uint32_t il = 0; il < d.L; ++il) {
        auto& Ly = d.layers[il];
        rmsnorm_batch_f32(pool_, d.h.data(), Ly.attn_norm.data(), d.xn.data(), B, E, d.eps);
        std::vector<float> adyn, fdyn;
        if (d.rank) {
            prepare_act_kq(0, pool_, d.xn.data(), d.act, B, E, false, 0, nullptr);
            adyn.resize(B * Ly.aconv.rows);
            matmul_qweight(jit_, pool_, Ly.aconv, d.act, adyn.data());
            conv(d.xn.data(), adyn.data(), Ly.aconv_base, 0);
        }
        prepare_act_kq(0, pool_, d.xn.data(), d.act, B, E, false, 0, nullptr);
        {
            const Qwen35TensorRef ws[3]{Ly.q, Ly.k, Ly.v};
            float* outs[3]{d.q.data(), d.kb.data(), d.vb.data()};
            matmul_qweight_multi(jit_, pool_, ws, outs, 3, d.act);
        }
        for (size_t t = 0; t < B; ++t) {
            float* qt = d.q.data() + t * qd;
            float* kt = d.kb.data() + t * kvd;
            for (size_t h = 0; h < H; ++h) rmsnorm_f32_avx2(qt + h * D, Ly.q_norm.data(), qt + h * D, D, d.eps);
            for (size_t h = 0; h < Hkv; ++h) rmsnorm_f32_avx2(kt + h * D, Ly.k_norm.data(), kt + h * D, D, d.eps);
            rope_neox_f32_avx2(qt, H, D, D, pos + static_cast<uint32_t>(t), d.theta);
            rope_neox_f32_avx2(kt, Hkv, D, D, pos + static_cast<uint32_t>(t), d.theta);
        }
        const double ta0 = qpc_now_ms(dflash_qpf());
        // attention: per (kv head, query head in group, row) over the visible context slots + block rows
        const std::vector<float>& Kc = d.K[il];
        const std::vector<float>& Vc = d.V[il];
        const size_t n_ctx = ctx_pos.size();
        auto work = [&](uint64_t b, uint64_t e, uint32_t) {
            std::vector<float> sc(n_ctx + B);
            for (uint64_t job = b; job < e; ++job) {
                const size_t t = job % B, h = job / B, kvh = h / rep;
                const float* qv = d.q.data() + t * qd + h * D;
                const uint32_t qp = pos + static_cast<uint32_t>(t);
                size_t ns = 0;
                float mx = -INFINITY;
                // context
                size_t c0 = 0;
                if (Ly.sliding && d.window) {
                    const uint32_t lo = qp >= d.window ? qp - d.window + 1 : 0;
                    while (c0 < n_ctx && ctx_pos[c0] < lo) ++c0;
                }
                for (size_t c = c0; c < n_ctx; ++c) {
                    const float s = dflash_dot(qv, Kc.data() + size_t(ctx_pos[c] % d.cap) * kvd + kvh * D, D) * scale;
                    sc[ns++] = s;
                    mx = (std::max)(mx, s);
                }
                const size_t nb = Ly.causal ? t + 1 : B;
                for (size_t j = 0; j < nb; ++j) {
                    const float s = dflash_dot(qv, d.kb.data() + j * kvd + kvh * D, D) * scale;
                    sc[ns++] = s;
                    mx = (std::max)(mx, s);
                }
                float z = 0.0f;
                for (size_t i = 0; i < ns; ++i) { sc[i] = std::exp(sc[i] - mx); z += sc[i]; }
                const float iz = 1.0f / z;
                float* ov = d.att.data() + t * qd + h * D;
                std::fill(ov, ov + D, 0.0f);
                size_t i = 0;
                for (size_t c = c0; c < n_ctx; ++c) dflash_axpy(ov, Vc.data() + size_t(ctx_pos[c] % d.cap) * kvd + kvh * D, sc[i++] * iz, D);
                for (size_t j = 0; j < nb; ++j) dflash_axpy(ov, d.vb.data() + j * kvd + kvh * D, sc[i++] * iz, D);
            }
        };
        pool_.parallel_for_dynamic(uint64_t(H) * B, 1, work);
        d.ms_attn += qpc_now_ms(dflash_qpf()) - ta0;
        prepare_act_kq(0, pool_, d.att.data(), d.act, B, qd, false, 0, nullptr);
        matmul_qweight(jit_, pool_, Ly.o, d.act, d.o.data());
        if (d.rank) conv(d.o.data(), adyn.data(), Ly.aconv_base, 1);
        for (size_t i = 0; i < B * E; ++i) d.h[i] += d.o[i];

        rmsnorm_batch_f32(pool_, d.h.data(), Ly.ffn_norm.data(), d.xn.data(), B, E, d.eps);
        if (d.rank) {
            prepare_act_kq(0, pool_, d.xn.data(), d.act, B, E, false, 0, nullptr);
            fdyn.resize(B * Ly.fconv.rows);
            matmul_qweight(jit_, pool_, Ly.fconv, d.act, fdyn.data());
            conv(d.xn.data(), fdyn.data(), Ly.fconv_base, 0);
        }
        prepare_act_kq(0, pool_, d.xn.data(), d.act, B, E, false, 0, nullptr);
        {
            const Qwen35TensorRef ws[2]{Ly.gate, Ly.up};
            float* outs[2]{d.gt.data(), d.up.data()};
            matmul_qweight_multi(jit_, pool_, ws, outs, 2, d.act);
        }
        vec_mul_silu_f32_avx2(d.up.data(), d.gt.data(), B * F);
        prepare_act_kq(0, pool_, d.up.data(), d.act, B, F, false, 0, nullptr);
        matmul_qweight(jit_, pool_, Ly.down, d.act, d.o.data());
        if (d.rank) conv(d.o.data(), fdyn.data(), Ly.fconv_base, 1);
        for (size_t i = 0; i < B * E; ++i) d.h[i] += d.o[i];
    }

    // rows 1 .. B-1 -> the target's LM head
    const double th0 = qpc_now_ms(dflash_qpf());
    const size_t R = B - 1;
    rmsnorm_batch_f32(pool_, d.h.data() + E, d.out_norm.data(), d.xn.data(), R, E, d.eps);
    const size_t Vv = cfg_.vocab_size;
    d.logits.resize(R * Vv);
    prepare_act_kq(act_mode_, pool_, d.xn.data(), d.act, R, E, output_w_.hadamard, cfg_.hdmd_block_size, signs_for(E));
    matmul_qweight(jit_, pool_, output_w_, d.act, d.logits.data());
    if (!d.rank) {
        for (size_t r = 0; r < R; ++r) out.push_back(static_cast<int32_t>(sample_argmax_f32(d.logits.data() + r * Vv, Vv)));
    } else {
        // DFlash2 selector: top-k per row, then the left-to-right walk
        const size_t K = d.topk, RK = d.rank;
        if (d.logit_scale != 1.0f || d.softcap > 0.0f)
            for (float& v : d.logits) {
                v *= d.logit_scale;
                if (d.softcap > 0.0f) v = d.softcap * std::tanh(v / d.softcap);
            }
        std::vector<int32_t> cand(R * K);
        std::vector<float> cval(R * K);
        pool_.parallel_for_dynamic(R, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t r = b; r < e; ++r) {
                const float* lg = d.logits.data() + r * Vv;
                std::vector<std::pair<float, int32_t>> top; // ascending by value (top[0] = smallest kept)
                top.reserve(K + 1);
                for (size_t v = 0; v < Vv; ++v) {
                    if (top.size() == K && lg[v] <= top[0].first) continue;
                    std::pair<float, int32_t> it{lg[v], static_cast<int32_t>(v)};
                    top.insert(std::upper_bound(top.begin(), top.end(), it,
                                                [](const auto& a, const auto& bb) { return a.first < bb.first; }), it);
                    if (top.size() > K) top.erase(top.begin());
                }
                for (size_t j = 0; j < K; ++j) {
                    cand[r * K + j] = top[K - 1 - j].second;
                    cval[r * K + j] = top[K - 1 - j].first;
                }
            }
        });
        d.sel_g.resize(R * RK);
        prepare_act_kq(0, pool_, d.xn.data(), d.act, R, E, false, 0, nullptr);
        matmul_qweight(jit_, pool_, d.sel_hidden, d.act, d.sel_g.data());
        std::vector<float> pv(RK), sv(RK);
        int32_t prev = anchor;
        const size_t nkb = RK / 32;
        for (size_t r = 0; r < R; ++r) {
            dflash_deq_row(d.sel_prev.data() + size_t(prev) * nkb, pv.data(), RK);
            for (size_t i = 0; i < RK; ++i) pv[i] *= d.sel_g[r * RK + i];
            size_t bj = 0;
            float bv = -INFINITY;
            for (size_t j = 0; j < K; ++j) {
                dflash_deq_row(d.sel_next.data() + size_t(cand[r * K + j]) * nkb, sv.data(), RK);
                const float s = cval[r * K + j] + dflash_dot(sv.data(), pv.data(), RK);
                if (s > bv) { bv = s; bj = j; }
            }
            prev = cand[r * K + bj];
            out.push_back(prev);
        }
    }
    ++d.rounds;
    d.ms_head += qpc_now_ms(dflash_qpf()) - th0;
    d.ms_draft += qpc_now_ms(dflash_qpf()) - t0;
    return {};
}

void Qwen35Model::dflash_note(size_t drafted, size_t accepted) {
    DFlash& d = *dflash_;
    // recent rounds count most: decay the counts, then add this round (accepted drafts, and a rejection if one
    // draft was refused)
    d.s_acc = d.s_acc * 0.7 + double(accepted);
    d.s_rej = d.s_rej * 0.7 + (accepted < drafted ? 1.0 : 0.0);
}

void Qwen35Model::dflash_report(uint64_t verifications, uint64_t accepted) const {
    const DFlash& d = *dflash_;
    if (!d.rounds) return;
    std::fprintf(stderr, "[dflash] %llu rounds (+%llu plain steps), %.2f drafts accepted per check, draft %.1f ms/round (attention %.1f, head %.1f), context %.2f ms/row\n",
                 static_cast<unsigned long long>(d.rounds), static_cast<unsigned long long>(d.plain_steps),
                 double(accepted) / double(verifications ? verifications : 1),
                 d.ms_draft / double(d.rounds), d.ms_attn / double(d.rounds), d.ms_head / double(d.rounds),
                 d.ms_ctx / double(d.ctx_rows ? d.ctx_rows : 1));
}
