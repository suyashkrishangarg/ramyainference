#include "models/lora.hpp"

#include "core/gguf.hpp"
#include "core/json_min.hpp"
#include "core/safetensors.hpp"
#include "core/thread_pool.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace winfer {
namespace {

namespace fs = std::filesystem;
using T = LoopLoraTarget;

std::string u8(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

float bf16f(uint16_t h) { const uint32_t u = uint32_t(h) << 16; float v; std::memcpy(&v, &u, 4); return v; }

float f16f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 0x400), static_cast<int>(e) - 25);
    return s ? -v : v;
}

// Reads `count` values of type F32 / F16 / BF16 at `off` into floats.
Result<std::vector<float>> read_floats(const fs::path& p, uint64_t off, uint64_t count, int kind /*0 f32, 1 f16, 2 bf16*/) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return fail("cannot open " + u8(p));
    const size_t esz = kind == 0 ? 4 : 2;
    std::vector<uint8_t> buf(count * esz);
    f.seekg(static_cast<std::streamoff>(off));
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!f) return fail(u8(p) + " is truncated");
    std::vector<float> out(count);
    for (uint64_t i = 0; i < count; ++i) {
        if (kind == 0) std::memcpy(&out[i], &buf[i * 4], 4);
        else {
            uint16_t h;
            std::memcpy(&h, &buf[i * 2], 2);
            out[i] = kind == 1 ? f16f(h) : bf16f(h);
        }
    }
    return out;
}

// One adapter's factors for one projection, before stacking.
struct Piece {
    uint32_t layer = 0;
    T target = T::Count;
    uint32_t rank = 0, in = 0, out = 0;
    std::vector<float> A, B; // [rank, in], [out, rank]
    float scale = 1.0f;
};

std::vector<uint32_t> grouped_to_tiled(uint32_t nk, uint32_t rep, uint32_t hd) {
    std::vector<uint32_t> src(static_cast<size_t>(nk) * rep * hd);
    for (uint32_t r = 0; r < rep; ++r)
        for (uint32_t k = 0; k < nk; ++k)
            for (uint32_t d = 0; d < hd; ++d) src[(size_t(r) * nk + k) * hd + d] = (k * rep + r) * hd + d;
    return src;
}

// Hugging Face module name (after "layers.<i>.") -> target.
bool hf_target(const std::string& mod, T& t) {
    static const std::pair<const char*, T> kMap[] = {
        {"self_attn.q_proj", T::Q}, {"self_attn.k_proj", T::K}, {"self_attn.v_proj", T::V}, {"self_attn.o_proj", T::O},
        {"linear_attn.in_proj_qkv", T::Qkv}, {"linear_attn.in_proj_z", T::Z}, {"linear_attn.in_proj_a", T::Alpha},
        {"linear_attn.in_proj_b", T::Beta}, {"linear_attn.out_proj", T::SsmOut},
        {"mlp.gate_proj", T::Gate}, {"mlp.up_proj", T::Up}, {"mlp.down_proj", T::Down}};
    for (const auto& [n, tt] : kMap) if (mod == n) { t = tt; return true; }
    return false;
}

// GGUF tensor name (after "blk.<i>.", without ".weight") -> target.
bool gguf_target(const std::string& mod, T& t) {
    static const std::pair<const char*, T> kMap[] = {
        {"attn_q", T::Q}, {"attn_k", T::K}, {"attn_v", T::V}, {"attn_output", T::O},
        {"attn_qkv", T::Qkv}, {"attn_gate", T::Z}, {"ssm_alpha", T::Alpha}, {"ssm_beta", T::Beta}, {"ssm_out", T::SsmOut},
        {"ffn_gate", T::Gate}, {"ffn_up", T::Up}, {"ffn_down", T::Down}};
    for (const auto& [n, tt] : kMap) if (mod == n) { t = tt; return true; }
    return false;
}

// "....layers.12.self_attn.q_proj.lora_A.weight" -> layer 12, module "self_attn.q_proj", which 'A'.
bool split_hf_name(const std::string& name, uint32_t& layer, std::string& mod, char& which) {
    size_t at = name.find(".lora_A.");
    which = 'A';
    if (at == std::string::npos) { at = name.find(".lora_B."); which = 'B'; }
    if (at == std::string::npos) return false;
    const size_t lp = name.rfind("layers.", at);
    if (lp == std::string::npos) return false;
    size_t i = lp + 7, j = i;
    while (j < at && std::isdigit(static_cast<unsigned char>(name[j]))) ++j;
    if (j == i || j >= at || name[j] != '.') return false;
    layer = static_cast<uint32_t>(std::strtoul(name.substr(i, j - i).c_str(), nullptr, 10));
    mod = name.substr(j + 1, at - j - 1);
    return true;
}

// A PEFT pattern key matches a module path when it is the path, its suffix, or (PEFT's regex form) equal after
// dropping a leading ".*" / "^".
bool pattern_matches(std::string key, const std::string& path) {
    if (key.rfind(".*", 0) == 0) key = key.substr(2);
    if (!key.empty() && key[0] == '^') key = key.substr(1);
    if (!key.empty() && key.back() == '$') key.pop_back();
    if (key.empty()) return false;
    return path == key || (path.size() > key.size() && path.ends_with(key) && path[path.size() - key.size() - 1] == '.') ||
           path.find(key) != std::string::npos;
}

Result<std::vector<Piece>> load_peft(const fs::path& in_path, float user_scale, std::string& info) {
    fs::path st_path = in_path, dir = in_path;
    if (fs::is_directory(in_path)) st_path = in_path / "adapter_model.safetensors";
    else dir = in_path.parent_path();
    if (!fs::exists(st_path)) return fail("no adapter_model.safetensors in " + u8(in_path));
    double alpha = 0.0, r_cfg = 0.0;
    bool rslora = false;
    const JsonValue* rank_pattern = nullptr;
    const JsonValue* alpha_pattern = nullptr;
    JsonValue cfg;
    {
        std::ifstream jf(dir / "adapter_config.json", std::ios::binary);
        if (!jf) return fail("adapter_config.json is missing next to " + u8(st_path) + " (it holds lora_alpha)");
        std::stringstream ss;
        ss << jf.rdbuf();
        auto j = parse_json(ss.str());
        if (!j) return fail("adapter_config.json: " + j.error().message);
        cfg = std::move(*j);
        if (auto* v = cfg.get("peft_type"); v && v->as_string() && *v->as_string() != "LORA")
            return fail("only LoRA adapters are supported (this one is " + *v->as_string() + ")");
        if (auto* v = cfg.get("lora_alpha")) alpha = v->as_double().value_or(0.0);
        if (auto* v = cfg.get("r")) r_cfg = v->as_double().value_or(0.0);
        if (auto* v = cfg.get("use_rslora")) rslora = v->as_bool().value_or(false);
        if (auto* v = cfg.get("use_dora"); v && v->as_bool().value_or(false)) return fail("DoRA adapters are not supported");
        rank_pattern = cfg.get("rank_pattern");
        alpha_pattern = cfg.get("alpha_pattern");
    }
    auto sf = SafetensorsFile::open(st_path.wstring());
    if (!sf) return fail(sf.error().message);
    std::map<std::string, std::pair<const SafetensorInfo*, const SafetensorInfo*>> mods; // path -> (A, B)
    std::vector<std::string> skipped;
    for (const SafetensorInfo& t : sf->tensors) {
        uint32_t layer;
        std::string mod;
        char which;
        if (!split_hf_name(t.name, layer, mod, which)) {
            if (t.name.find("lora_embedding") != std::string::npos || t.name.find("embed_tokens") != std::string::npos ||
                t.name.find("lm_head") != std::string::npos)
                return fail("adapters that change the embeddings or the output head are not supported (" + t.name + ")");
            skipped.push_back(t.name);
            continue;
        }
        if (t.name.find("visual") != std::string::npos) { skipped.push_back(t.name); continue; }
        const std::string key = t.name.substr(0, t.name.find(which == 'A' ? ".lora_A." : ".lora_B."));
        (which == 'A' ? mods[key].first : mods[key].second) = &t;
    }
    std::vector<Piece> out;
    for (const auto& [path, ab] : mods) {
        uint32_t layer;
        std::string mod;
        char which;
        split_hf_name(path + ".lora_A.weight", layer, mod, which);
        T target;
        if (!hf_target(mod, target)) {
            if (mod.find("experts") != std::string::npos)
                return fail("LoRAs on mixture-of-experts experts are not supported (" + path + ")");
            return fail("unsupported LoRA module '" + mod + "' (" + path + ")");
        }
        if (!ab.first || !ab.second) return fail("LoRA " + path + " lacks its lora_A or lora_B tensor");
        const SafetensorInfo& a = *ab.first;
        const SafetensorInfo& b = *ab.second;
        if (a.shape.size() != 2 || b.shape.size() != 2 || a.shape[0] != b.shape[1])
            return fail("LoRA " + path + " has inconsistent shapes");
        auto kind = [&](const std::string& dt) { return dt == "F32" ? 0 : dt == "F16" ? 1 : dt == "BF16" ? 2 : -1; };
        if (kind(a.dtype) < 0 || kind(b.dtype) < 0) return fail("LoRA " + path + ": only F32 / F16 / BF16 tensors are supported");
        Piece p;
        p.layer = layer;
        p.target = target;
        p.rank = static_cast<uint32_t>(a.shape[0]);
        p.in = static_cast<uint32_t>(a.shape[1]);
        p.out = static_cast<uint32_t>(b.shape[0]);
        auto A = read_floats(fs::path(a.shard_path.empty() ? st_path.wstring() : a.shard_path), a.data_offset, uint64_t(p.rank) * p.in, kind(a.dtype));
        if (!A) return A.error();
        auto B = read_floats(fs::path(b.shard_path.empty() ? st_path.wstring() : b.shard_path), b.data_offset, uint64_t(p.out) * p.rank, kind(b.dtype));
        if (!B) return B.error();
        p.A = std::move(*A);
        p.B = std::move(*B);
        double r = p.rank, al = alpha > 0 ? alpha : (r_cfg > 0 ? r_cfg : r);
        if (rank_pattern && rank_pattern->as_object())
            for (const auto& [k, v] : *rank_pattern->as_object()) if (pattern_matches(k, path)) r = v.as_double().value_or(r);
        if (alpha_pattern && alpha_pattern->as_object())
            for (const auto& [k, v] : *alpha_pattern->as_object()) if (pattern_matches(k, path)) al = v.as_double().value_or(al);
        p.scale = static_cast<float>(user_scale * al / (rslora ? std::sqrt(r) : r));
        out.push_back(std::move(p));
    }
    if (out.empty()) return fail("no LoRA weights found in " + u8(st_path));
    char b[160];
    std::snprintf(b, sizeof(b), "PEFT, %zu projections, alpha %.4g, r %.4g%s", out.size(), alpha, r_cfg, rslora ? ", rsLoRA" : "");
    info = b;
    if (!skipped.empty()) info += ", " + std::to_string(skipped.size()) + " vision-tower/other tensors ignored";
    return out;
}

Result<std::vector<Piece>> load_gguf_lora(const fs::path& p, float user_scale, std::string& info) {
    auto gf = GGUFFile::open(p.wstring());
    if (!gf) return fail(gf.error().message);
    const auto gtype = gf->get_str("general.type");
    const auto atype = gf->get_str("adapter.type");
    if ((gtype && *gtype != "adapter") || (atype && *atype != "lora"))
        return fail(u8(p) + " is not a LoRA adapter (general.type=" + gtype.value_or("?") + ", adapter.type=" + atype.value_or("?") + ")");
    const double alpha = gf->get_f64("adapter.lora.alpha").value_or(0.0);
    struct AB { const GGUFTensorInfo* a = nullptr; const GGUFTensorInfo* b = nullptr; };
    std::map<std::string, AB> mods;
    for (const GGUFTensorInfo& t : gf->tensors) {
        const bool is_a = t.name.ends_with(".lora_a"), is_b = t.name.ends_with(".lora_b");
        if (!is_a && !is_b) continue;
        const std::string base = t.name.substr(0, t.name.size() - 7);
        (is_a ? mods[base].a : mods[base].b) = &t;
    }
    std::vector<Piece> out;
    for (const auto& [base, ab] : mods) {
        // "blk.<i>.<name>.weight"
        if (base.rfind("blk.", 0) != 0 || !base.ends_with(".weight"))
            return fail("unsupported LoRA tensor '" + base + "' (only the layers' projections can be adapted)");
        const size_t dot = base.find('.', 4);
        const uint32_t layer = static_cast<uint32_t>(std::strtoul(base.substr(4, dot - 4).c_str(), nullptr, 10));
        const std::string mod = base.substr(dot + 1, base.size() - dot - 1 - 7);
        T target;
        if (!gguf_target(mod, target)) return fail("unsupported LoRA tensor '" + base + "'");
        if (!ab.a || !ab.b) return fail("LoRA " + base + " lacks its lora_a or lora_b tensor");
        // ggml dims: lora_a [in, r], lora_b [r, out] (= row-major [r][in] and [out][r]).
        if (ab.a->ndims != 2 || ab.b->ndims != 2 || ab.a->dims[1] != ab.b->dims[0]) return fail("LoRA " + base + " has inconsistent shapes");
        auto kind = [](GGMLType t) { return t == GGMLType::F32 ? 0 : t == GGMLType::F16 ? 1 : t == GGMLType::BF16 ? 2 : -1; };
        if (kind(ab.a->type) < 0 || kind(ab.b->type) < 0) return fail("LoRA " + base + ": only F32 / F16 / BF16 tensors are supported");
        Piece pc;
        pc.layer = layer;
        pc.target = target;
        pc.rank = static_cast<uint32_t>(ab.a->dims[1]);
        pc.in = static_cast<uint32_t>(ab.a->dims[0]);
        pc.out = static_cast<uint32_t>(ab.b->dims[1]);
        auto A = read_floats(p, ab.a->file_offset, uint64_t(pc.rank) * pc.in, kind(ab.a->type));
        if (!A) return A.error();
        auto B = read_floats(p, ab.b->file_offset, uint64_t(pc.out) * pc.rank, kind(ab.b->type));
        if (!B) return B.error();
        pc.A = std::move(*A);
        pc.B = std::move(*B);
        // llama.cpp: scale * alpha / rank, or the scale alone when the file has no alpha.
        pc.scale = static_cast<float>(alpha > 0 ? user_scale * alpha / pc.rank : user_scale);
        out.push_back(std::move(pc));
    }
    if (out.empty()) return fail("no LoRA weights found in " + u8(p));
    char b[120];
    std::snprintf(b, sizeof(b), "GGUF, %zu projections, alpha %.4g", out.size(), alpha);
    info = b;
    return out;
}

} // namespace

LoraSpec parse_lora_arg(const std::string& arg) {
    LoraSpec s;
    std::string path = arg;
    const size_t at = arg.find_last_of(":=");
    if (at != std::string::npos && at > 1 && at + 1 < arg.size()) { // "C:\..." keeps its drive colon
        char* end = nullptr;
        const std::string tail = arg.substr(at + 1);
        const float v = std::strtof(tail.c_str(), &end);
        if (end && *end == '\0') { s.scale = v; path = arg.substr(0, at); }
    }
    s.path = fs::path(reinterpret_cast<const char8_t*>(path.c_str())).wstring();
    return s;
}

Result<LoraSet> load_loras(const std::vector<LoraSpec>& specs, const LoraModelDims& d) {
    LoraSet set;
    set.layers.assign(d.n_layer, {});
    const auto perm_v = grouped_to_tiled(d.n_hk, d.v_rep, d.head_dim);
    const auto perm_h = grouped_to_tiled(d.n_hk, d.v_rep, 1);
    const uint64_t key_dim = uint64_t(d.n_hk) * d.head_dim, val_dim = perm_v.size();
    std::map<std::pair<uint32_t, int>, std::vector<Piece>> all;
    for (const LoraSpec& sp : specs) {
        const fs::path p(sp.path);
        if (!fs::exists(p)) return fail("LoRA file not found: " + u8(p));
        std::string info;
        const bool is_gguf = !fs::is_directory(p) && p.extension() == ".gguf";
        auto pieces = is_gguf ? load_gguf_lora(p, sp.scale, info) : load_peft(p, sp.scale, info);
        if (!pieces) return fail("LoRA " + u8(p.filename()) + ": " + pieces.error().message);
        for (Piece& pc : *pieces) {
            if (pc.layer >= d.n_layer) return fail("LoRA " + u8(p.filename()) + " adapts layer " + std::to_string(pc.layer) +
                                                   " but the model has " + std::to_string(d.n_layer));
            const bool linear = ((pc.layer + 1) % d.full_attn_interval) != 0;
            const bool lin_t = pc.target == T::Qkv || pc.target == T::Z || pc.target == T::Alpha || pc.target == T::Beta || pc.target == T::SsmOut;
            const bool att_t = pc.target == T::Q || pc.target == T::K || pc.target == T::V || pc.target == T::O;
            if ((lin_t && !linear) || (att_t && linear))
                return fail("LoRA " + u8(p.filename()) + " does not fit this model's layer types (layer " + std::to_string(pc.layer) + ")");
            if (!is_gguf && d.n_hk > 0) { // Hugging Face value-head order (grouped) -> the engine's (tiled)
                auto permute_rows = [&](uint64_t row0, const std::vector<uint32_t>& perm) {
                    if (pc.out < row0 + perm.size()) return false;
                    std::vector<float> src(pc.B.begin() + row0 * pc.rank, pc.B.begin() + (row0 + perm.size()) * pc.rank);
                    for (size_t i = 0; i < perm.size(); ++i)
                        std::memcpy(pc.B.data() + (row0 + i) * pc.rank, src.data() + size_t(perm[i]) * pc.rank, pc.rank * sizeof(float));
                    return true;
                };
                bool ok = true;
                if (pc.target == T::Qkv) ok = pc.out == 2 * key_dim + val_dim && permute_rows(2 * key_dim, perm_v);
                else if (pc.target == T::Z) ok = pc.out == val_dim && permute_rows(0, perm_v);
                else if (pc.target == T::Alpha || pc.target == T::Beta) ok = pc.out == perm_h.size() && permute_rows(0, perm_h);
                else if (pc.target == T::SsmOut) {
                    ok = pc.in == val_dim;
                    if (ok) {
                        std::vector<float> src = pc.A;
                        for (uint32_t rr = 0; rr < pc.rank; ++rr)
                            for (size_t i = 0; i < perm_v.size(); ++i) pc.A[size_t(rr) * pc.in + i] = src[size_t(rr) * pc.in + perm_v[i]];
                    }
                }
                if (!ok) return fail("LoRA " + u8(p.filename()) + " does not match this model's linear-attention shapes");
            }
            all[{pc.layer, static_cast<int>(pc.target)}].push_back(std::move(pc));
        }
        set.summary += (set.summary.empty() ? "" : "\n") + u8(p.filename()) + " (scale " + std::to_string(sp.scale).substr(0, 4) + "): " + info;
    }
    // Stack the adapters of each projection: A = [A1; A2; ...], Bt = [s1 B1^T; s2 B2^T; ...].
    for (auto& [key, pcs] : all) {
        LoraWeights& w = set.layers[key.first].w[key.second];
        w.in = pcs[0].in;
        w.out = pcs[0].out;
        for (const Piece& pc : pcs) {
            if (pc.in != w.in || pc.out != w.out) return fail("stacked LoRAs disagree on the shape of layer " + std::to_string(key.first));
            w.rank += pc.rank;
        }
        w.A.reserve(size_t(w.rank) * w.in);
        w.Bt.assign(size_t(w.rank) * w.out, 0.0f);
        uint32_t r0 = 0;
        for (const Piece& pc : pcs) {
            w.A.insert(w.A.end(), pc.A.begin(), pc.A.end());
            for (uint32_t o = 0; o < pc.out; ++o)
                for (uint32_t k = 0; k < pc.rank; ++k) w.Bt[size_t(r0 + k) * w.out + o] = pc.scale * pc.B[size_t(o) * pc.rank + k];
            r0 += pc.rank;
        }
        set.params += uint64_t(w.rank) * (w.in + w.out);
    }
    return set;
}

namespace {

float dot8(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float r = _mm_cvtss_f32(lo);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

} // namespace

void lora_apply(ComputePool& pool, const LoraWeights& l, const float* x, size_t xs, float* y, size_t ys, size_t M) {
    if (!l.present() || M == 0) return;
    const size_t R = l.rank, in = l.in, out = l.out;
    thread_local std::vector<float> h_tl;
    std::vector<float>& h = h_tl; // bound here: pool workers must not see their own (empty) copies
    h.resize(M * R);
    const bool par = pool.num_threads() > 1;
    // h[t, k] = A_k . x_t
    auto hrows = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t i = b; i < e; ++i) h[i] = dot8(l.A.data() + (i % R) * in, x + (i / R) * xs, in);
    };
    if (par && M * R * in >= (1u << 16)) pool.parallel_for_dynamic(M * R, 8, hrows, true);
    else hrows(0, M * R, 0);
    // y_t[o] += sum_k h[t, k] Bt[k, o], in column blocks so a block of Bt stays in cache across tokens.
    const size_t blk = 256;
    const size_t nblk = (out + blk - 1) / blk;
    auto cols = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t bi = b; bi < e; ++bi) {
            const size_t o0 = bi * blk, o1 = (std::min)(out, o0 + blk);
            for (size_t t = 0; t < M; ++t) {
                float* yt = y + t * ys;
                const float* ht = h.data() + t * R;
                size_t o = o0;
                for (; o + 8 <= o1; o += 8) {
                    __m256 acc = _mm256_loadu_ps(yt + o);
                    for (size_t k = 0; k < R; ++k)
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(ht[k]), _mm256_loadu_ps(l.Bt.data() + k * out + o), acc);
                    _mm256_storeu_ps(yt + o, acc);
                }
                for (; o < o1; ++o) {
                    float acc = yt[o];
                    for (size_t k = 0; k < R; ++k) acc += ht[k] * l.Bt[k * out + o];
                    yt[o] = acc;
                }
            }
        }
    };
    if (par && M * R * out >= (1u << 16) && nblk > 1) pool.parallel_for_dynamic(nblk, 1, cols, true);
    else cols(0, nblk, 0);
}

} // namespace winfer
