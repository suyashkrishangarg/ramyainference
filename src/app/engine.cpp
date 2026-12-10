#include "app/engine.hpp"
#include "app/model_store.hpp"

#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "models/inkling2.hpp"
#include "models/qwen35.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cwctype>
#include <deque>
#include <mutex>
#include <filesystem>
#include <string_view>

#include "xxhash.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace winfer {

namespace {

std::string narrow_name(const std::wstring& path) {
    size_t s = path.find_last_of(L"/\\");
    std::wstring base = (s == std::wstring::npos) ? path : path.substr(s + 1);
    std::string out;
    for (wchar_t c : base) out.push_back((c >= 32 && c < 127) ? static_cast<char>(c) : '?');
    return out;
}

uint64_t available_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return (pages > 0 && page > 0) ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(page) : 0;
#endif
}

struct ModelHeader {
    std::string arch = "qwen3";
    std::string chat_template;
};

Result<ModelHeader> read_header(const std::wstring& path) {
    uint64_t hdr = 0;
    if (path.ends_with(L".packed")) {
        auto pf = PackedFile::open(path);
        if (!pf) return pf.error();
        hdr = pf->footer.hdr_copy_off;
    }
    auto gf = GGUFFile::open(path, hdr);
    if (!gf) return gf.error();
    ModelHeader h;
    h.arch = gf->get_str("general.architecture").value_or("qwen3");
    h.chat_template = gf->get_str("tokenizer.chat_template").value_or("");
    return h;
}

// A request of a parallel engine (QwenEngine::enable_parallel). The connection thread waits on `out`; the model
// thread fills it.
struct ParTask {
    // set by the caller
    std::vector<int32_t> ids, view; // view: the ids as the cache records them (image positions get image ids)
    std::vector<Qwen35Model::ImageSpan> images;
    size_t max_new = 0;
    SamplerParams sp;
    std::atomic<bool> stop{false};
    // model thread
    std::unique_ptr<Sampler> sampler;
    std::vector<TokenLogprob> lp; // log-probabilities of the token being sampled
    int seq = -1;
    size_t done_ids = 0;  // prompt tokens read so far
    bool started = false, decoding = false;
    int32_t next = 0;     // the last sampled token, fed in the next step
    size_t sampled = 0;
    std::chrono::steady_clock::time_point t0, t_first;
    EngineResult er;
    // shared (mu)
    struct Msg { int32_t tok; std::vector<TokenLogprob> lps; };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Msg> out;
    bool done = false;
    std::string error;
};
// The request whose generate() runs on this thread (so request_stop() from its on_token ends only that one).
thread_local ParTask* tl_task = nullptr;
// Images placed by place_images() for this thread's next generate().
thread_local std::vector<Qwen35Model::ImageSpan> tl_images;

class QwenEngine final : public ChatEngine {
public:
    Result<void> load(const EngineOptions& o, const std::string& arch, const std::string& tmpl) {
        Qwen35RunConfig rc;
        rc.max_context = o.max_context;
        rc.threads = o.threads;
        rc.max_isa = o.max_isa;
        rc.mem_mode = o.mem_mode;
        rc.gpu_mode = o.gpu_mode;
        rc.speculate = o.speculate;
        if (!parse_kv_cache_type(o.cache_type, rc.kv_cache_type))
            return fail("--cache-type takes bf16, q8_0 or q4_0 (got '" + o.cache_type + "')");
        for (const std::string& l : o.loras) rc.loras.push_back(parse_lora_arg(l));
        if (!o.prompt_cache.empty()) rc.prompt_cache_dir = std::filesystem::path(std::u8string(o.prompt_cache.begin(), o.prompt_cache.end())).wstring();
        rc.prompt_cache_mb = o.prompt_cache_mb;
        rc.dflash = pick_dflash(o, arch);
        const std::wstring head = pick_mtp_head(o, arch, !rc.dflash.empty());
        rc.mtp_head = head;
        auto lr = model_.load(o.model_path, rc);
        if (!lr && !rc.dflash.empty() && o.dflash == "auto") { // a drafter that does not load: carry on without it
            rc.dflash.clear();
            lr = model_.load(o.model_path, rc);
        }
        if (!lr && !head.empty() && o.mtp_head == "auto") { // a head that does not fit: carry on without it
            rc.mtp_head.clear();
            lr = model_.load(o.model_path, rc);
        }
        if (!lr) return lr.error();
        speculate_ = o.speculate;
        if (!rc.mtp_head.empty() && model_.load_stats().mtp_loaded && !model_.cuda_active()) {
            speculate_ = true;
            mtp_path_ = rc.mtp_head;
        }
        if (!rc.dflash.empty() && model_.dflash_usable()) {
            speculate_ = true;
            dflash_path_ = rc.dflash;
        }
        stash_budget_ = static_cast<uint64_t>(o.cache_ram_mb) << 20;
        find_mmproj(o);
        if (auto r = load_draft(o, arch, rc); !r) return r.error();
        arch_ = arch;
        set_file_info(o.model_path, tmpl);
        // Qwen3.5-family templates (Qwen3.5, Qwen3.6, Bonsai) prefill "<think>\n" when thinking is on; Qwen3
        // lets the model open it. The template source has the prefill as the literal '<think>\n'.
        style_ = (tmpl.find("'<think>\\n'") != std::string::npos || is_nanbeige_template(tmpl)) ? ChatStyle::Qwen35 : ChatStyle::Qwen3;
        if (tmpl.find("'Reasoning effort is set to ' + effort") != std::string::npos) style_ = ChatStyle::Qwen4;
        traits_ = detect_template_traits(style_, tmpl);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (%s, context %u) loaded in %.1f s",
                      narrow_name(o.model_path).c_str(), arch.c_str(), o.max_context, model_.load_stats().load_ms / 1000.0);
        desc_ = buf;
        if (draft_) desc_ += ", draft model " + narrow_name(draft_path_);
        if (!dflash_path_.empty()) desc_ += ", DFlash drafter " + narrow_name(dflash_path_);
        if (!mtp_path_.empty()) desc_ += ", draft head " + narrow_name(mtp_path_);
        if (!mmproj_path_.empty()) desc_ += ", sees images (" + narrow_name(mmproj_path_) + ")";
        return {};
    }
    const Tokenizer& tokenizer() const override { return model_.tokenizer(); }
    uint32_t context() const override { return model_.run_config().max_context; }
    std::string description() const override { return desc_; }
    void request_stop() override {
        if (tl_task) { tl_task->stop = true; return; }
        model_.request_stop();
        if (par_n_) {
            std::lock_guard<std::mutex> lk(par_mu_);
            for (ParTask* t : all_) t->stop = true;
        }
    }
    Result<size_t> save_state(const std::wstring& path) const override { return model_.save_state(path); }
    Result<std::vector<int32_t>> load_state(const std::wstring& path) override {
        auto r = model_.load_state(path);
        if (!r) return r.error();
        return model_.state_tokens();
    }
    void clear_state() override {
        for (size_t i = 0; i < par_n_; ++i) model_.invalidate_seq(i);
        model_.reset_state();
        stash_.clear();
        stash_bytes_ = 0;
    }
    Result<EngineResult> generate(const std::vector<int32_t>& ids, size_t max_new, const SamplerParams& sp,
                                  const std::function<void(int32_t)>& on_token) override {
        if (par_n_) return generate_parallel(ids, max_new, sp, on_token);
        EngineResult er;
        if (auto r = model_.set_images(std::move(tl_images)); !r) { tl_images.clear(); return r.error(); }
        tl_images.clear();
        pick_conversation(ids);
        auto gr = model_.generate(ids, max_new, speculate_, sp, [&](int32_t t) {
            if (is_end_token(t)) { er.ended_turn = true; return; }
            ++er.generated_tokens;
            if (on_token) on_token(t);
        });
        if (!gr) return gr.error();
        er.prompt_tokens = gr->prompt_tokens;
        er.reused_tokens = gr->reused_prompt_tokens;
        er.prefill_ms = gr->prefill_ms;
        er.prefill_tps = gr->prefill_tps;
        er.decode_ms = gr->decode_ms;
        er.decode_tps = gr->decode_tps;
        er.draft_n = gr->spec_drafted;
        er.draft_accepted = gr->spec_accepted;
        return er;
    }

private:
    // The model's own multi-token-prediction head (from the original checkpoint), measured on Qwen3.5 Q4_K_M with
    // identical output: 4B 13.3 -> 21.4 t/s (code) / 13.9 -> 20.5 (prose), 9B 6.8 -> 12.6 (code). 2B and 0.8B gain
    // nothing, so "auto" starts at 4B; on 9B the 0.8B draft model is faster still for code, so it wins when present.
    // DFlash (z-lab block diffusion drafter): one pass drafts a block of up to 16 tokens from the target's own
    // hidden layers. Qwen3.5 Q4_K_M, identical output, best of 3 on a laptop: 9B code 7.8 -> 15.4 t/s (MTP head
    // 14.1), 4B code 14.1 -> 31.4 (head 22.8, 0.8B helper 21.8). On prose it hands over to the MTP head.
    std::wstring pick_dflash(const EngineOptions& o, const std::string& arch) const {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (o.dflash == "off" || o.dflash.empty()) return {};
        if (o.dflash != "auto") return fs::path(std::u8string(o.dflash.begin(), o.dflash.end())).wstring();
        if (arch != "qwen35") return {};
        const fs::path mp(o.model_path);
        const std::string base = model_base_name(mp.stem().string());
        if (base.rfind("Qwen3.5-", 0) != 0) return {};
        const std::wstring wbase = fs::path(std::u8string(base.begin(), base.end())).wstring() + L"-DFlash";
        fs::path pick;
        for (const auto& de : fs::directory_iterator(mp.parent_path(), ec)) {
            const std::wstring name = de.path().filename().wstring();
            if (!name.starts_with(wbase)) continue;
            if (de.is_directory(ec) && fs::exists(de.path() / L"model.safetensors", ec)) { pick = de.path(); break; }
            if (de.path().extension() == L".gguf") pick = de.path();
        }
        if (pick.empty()) return {};
        uint64_t bytes = 0;
        if (fs::is_directory(pick, ec)) bytes = fs::file_size(pick / L"model.safetensors", ec) / 2; // stored as Q8_0
        else bytes = fs::file_size(pick, ec);
        if (available_ram_bytes() < bytes + (1ull << 30)) return {};
        return pick.wstring();
    }

    std::wstring pick_mtp_head(const EngineOptions& o, const std::string& arch, bool have_dflash) const {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (o.mtp_head == "off" || o.mtp_head.empty()) return {};
        if (o.mtp_head != "auto") return fs::path(std::u8string(o.mtp_head.begin(), o.mtp_head.end())).wstring();
        if (arch != "qwen35") return {};
        const fs::path mp(o.model_path);
        const std::string base = model_base_name(mp.stem().string());
        if (base.rfind("Qwen3.5-", 0) != 0) return {};
        const double billions = std::atof(base.c_str() + 8);
        if (billions < 4.0 || base.find('B') == std::string::npos) return {};
        const fs::path head = mp.parent_path() / (base + ".mtp.safetensors");
        if (!fs::exists(head, ec)) return {};
        if (o.draft != "auto" && o.draft != "off" && !o.draft.empty()) return {}; // an explicit draft model wins
        // A helper model (the one "auto" drafting would pick) beats the head: Qwen3.5-4B Q4_K_M, 13.0-14.1 t/s
        // alone -> 23.7 code / 12.8 prose with the head, 25.9 / 15.4 with the 0.8B helper. The head is for those
        // who do not have the helper.
        if (o.draft == "auto" && !have_dflash) { // with DFlash the head covers prose and the helper stays out
            const uint64_t main_bytes = fs::file_size(mp, ec);
            for (const auto& de : fs::directory_iterator(mp.parent_path(), ec)) {
                const std::wstring name = de.path().filename().wstring();
                if (de.path().extension() != L".packed" || !name.starts_with(L"Qwen3.5-") || fs::equivalent(de.path(), mp, ec)) continue;
                const uint64_t b = de.file_size(ec);
                if (!ec && b > 0 && b * 5 <= main_bytes && available_ram_bytes() >= b + (1ull << 30)) return {};
            }
        }
        if (available_ram_bytes() < fs::file_size(head, ec) + (1ull << 30)) return {};
        return head.wstring();
    }

    // Speculative decoding with a small model of the same family. It pays off when the main model is much
    // slower than the draft: measured on Qwen3.5 (0.8B Q4_K_M drafting), 9B Q4_K_M 7.6 -> 11.8 t/s, 4B 13.5 ->
    // 15.3, but 2B Q8_0 22.8 -> 18.4. Models with an MTP head (Bonsai) draft better on their own, and MoE models
    // touch more experts per verify batch, so "auto" leaves them alone.
    Result<void> load_draft(const EngineOptions& o, const std::string& arch, const Qwen35RunConfig& rc) {
        if (o.draft == "off" || o.draft.empty()) return {};
        const bool automatic = (o.draft == "auto");
        namespace fs = std::filesystem;
        std::error_code ec;
        std::wstring pick;
        if (automatic) {
            if (arch != "qwen35" || model_.config().moe || model_.load_stats().mtp_loaded || o.speculate ||
                model_.cuda_active() || model_.dflash_usable())
                return {};
            const uint64_t main_bytes = fs::file_size(fs::path(o.model_path), ec);
            if (ec) return {};
            uint64_t best = 0;
            for (const auto& de : fs::directory_iterator(fs::path(o.model_path).parent_path(), ec)) {
                const fs::path& p = de.path();
                const std::wstring name = p.filename().wstring();
                if (p.extension() != L".packed" || !name.starts_with(L"Qwen3.5-") || fs::equivalent(p, fs::path(o.model_path), ec))
                    continue;
                const uint64_t b = de.file_size(ec);
                if (ec || b == 0 || b * 5 > main_bytes) continue;
                if (best == 0 || b < best) { best = b; pick = p.wstring(); }
            }
            if (pick.empty()) return {};
            if (available_ram_bytes() < best + (1ull << 30)) return {}; // keep 1 GB free beyond it
        } else {
            pick = fs::path(std::u8string(o.draft.begin(), o.draft.end())).wstring();
        }
        Qwen35RunConfig dc;
        dc.max_context = rc.max_context;
        dc.threads = rc.threads;
        dc.max_isa = rc.max_isa;
        dc.use_mtp = false;
        dc.gpu_mode = vk::GpuMode::Off;
        auto d = std::make_unique<Qwen35Model>();
        if (auto r = d->load(pick, dc); !r) {
            if (automatic) return {};
            return fail("draft model: " + r.error().message);
        }
        if (auto r = model_.set_draft_model(d.get()); !r) {
            if (automatic) return {};
            return fail("draft model: " + r.error().message);
        }
        draft_ = std::move(d);
        draft_path_ = pick;
        return {};
    }

    // Other conversations' caches, most recently used last. Before a request: if a stored conversation serves
    // more of the prompt than the live cache, swap it in (copying ~tens of MB, versus re-reading thousands of
    // tokens); if the request has little to do with the live conversation, keep that one for later.
    struct Stashed {
        std::vector<int32_t> tokens;
        size_t ckpt = 0;
        std::string blob;
    };
    void stash_live() {
        if (model_.state_tokens().size() < 64) return; // not worth keeping
        auto blob = model_.serialize_state(true);
        if (!blob || blob->size() > stash_budget_) return;
        if (available_ram_bytes() < blob->size() + (1ull << 30)) return;
        const std::vector<int32_t>& t = model_.state_tokens();
        for (size_t i = 0; i < stash_.size();) { // superseded: an older copy of this conversation
            const auto& o = stash_[i].tokens;
            if (o.size() <= t.size() && std::equal(o.begin(), o.end(), t.begin())) {
                stash_bytes_ -= stash_[i].blob.size();
                stash_.erase(stash_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        stash_bytes_ += blob->size();
        stash_.push_back({t, model_.state_checkpoint(), std::move(*blob)});
        while (stash_bytes_ > stash_budget_ && !stash_.empty()) { // least recently used first
            stash_bytes_ -= stash_.front().blob.size();
            stash_.erase(stash_.begin());
        }
    }
    void pick_conversation(const std::vector<int32_t>& prompt) {
        if (stash_budget_ == 0 || model_.cuda_active()) return;
        const std::vector<int32_t> ids = model_.cache_view(prompt); // with the ids of its images
        const size_t live_n = model_.state_tokens().size();
        const size_t live = model_.reusable_prefix(ids);
        size_t best = 0, best_i = stash_.size();
        for (size_t i = 0; i < stash_.size(); ++i) {
            const size_t r = Qwen35Model::reusable_prefix(stash_[i].tokens, stash_[i].ckpt, model_.is_hybrid(), ids);
            if (r > best) { best = r; best_i = i; }
        }
        // A different conversation (not the next turn of this one): the prompt leaves the cached tokens before
        // the start of their last reply (the checkpoint), or, without one, shares less than half of them.
        const std::vector<int32_t>& cached = model_.state_tokens();
        size_t common = 0;
        while (common < cached.size() && common < ids.size() && cached[common] == ids[common]) ++common;
        const size_t ck = model_.state_checkpoint();
        const bool unrelated = live_n > 0 && (ck > 0 ? common < ck : common * 2 < live_n);
        if (best_i < stash_.size() && best > live + 4) { // a swap copies ~10-100 MB: cheaper than a few tokens
            Stashed s = std::move(stash_[best_i]);
            stash_.erase(stash_.begin() + static_cast<ptrdiff_t>(best_i));
            stash_bytes_ -= s.blob.size();
            if (unrelated) stash_live();
            if (!model_.deserialize_state(s.blob, true)) model_.reset_state(); // then the prompt is simply read again
        } else if (unrelated) {
            stash_live();
        }
    }

public:
    bool enable_parallel(size_t n, std::function<void()> wake) override {
        if (n < 2 || !model_.can_batch() || draft_ || !mtp_path_.empty() || !dflash_path_.empty()) return false;
        par_n_ = n;
        wake_ = std::move(wake);
        slots_.assign(n, Slot{});
        return true;
    }
    size_t parallel() const override { return par_n_; }
    Result<std::vector<float>> embed(const std::vector<int32_t>& ids, bool last_token) override {
        if (model_.can_batch()) { // its own sequence (after the conversations' ones), so conversations are untouched
            const size_t prev = model_.current_seq();
            if (auto r = model_.select_seq((std::max)(par_n_, size_t(1))); !r) return r.error();
            auto e = model_.embed(ids, last_token);
            if (auto r = model_.select_seq(prev); !r) return r.error();
            return e;
        }
        stash_live(); // keep the conversation in RAM; the next request picks it back up
        return model_.embed(ids, last_token);
    }

    // One round of the model thread's work: start waiting requests on free sequences, read one piece of one
    // prompt, then one token for every request that is generating (all in one batched pass).
    bool pump() override {
        if (!par_n_) return false;
        {
            std::lock_guard<std::mutex> lk(par_mu_);
            while (!queue_.empty() && active_.size() < par_n_) {
                const int s = pick_slot(queue_.front()->view);
                if (s < 0) break;
                std::shared_ptr<ParTask> t = std::move(queue_.front());
                queue_.pop_front();
                t->seq = s;
                slots_[s].busy = true;
                active_.push_back(std::move(t));
            }
        }
        for (auto& t : active_)
            if (!t->decoding && !t->done) { prefill_piece(*t); break; }
        decode_round();
        for (size_t i = 0; i < active_.size();) {
            if (active_[i]->done) active_.erase(active_.begin() + static_cast<ptrdiff_t>(i));
            else ++i;
        }
        std::lock_guard<std::mutex> lk(par_mu_);
        return !active_.empty() || !queue_.empty();
    }

private:
    static constexpr size_t kPiece = 512; // prompt tokens read per round while others are generating
    struct Slot { bool busy = false; bool dead = false; uint64_t used = 0; };

    Result<EngineResult> generate_parallel(const std::vector<int32_t>& ids, size_t max_new, const SamplerParams& sp,
                                           const std::function<void(int32_t)>& on_token) {
        auto t = std::make_shared<ParTask>();
        t->images = std::move(tl_images);
        tl_images.clear();
        if (ids.empty()) return fail("Prompt cannot be empty");
        if (ids.size() + max_new > context()) return fail("Prompt + max_new_tokens exceeds max_context");
        t->ids = ids;
        t->view = Qwen35Model::cache_view_of(t->images, ids);
        t->max_new = max_new;
        t->sp = sp;
        std::vector<TokenLogprob>* caller_lp = sp.logprobs_out;
        t->sp.logprobs_out = caller_lp ? &t->lp : nullptr;
        {
            std::lock_guard<std::mutex> lk(par_mu_);
            queue_.push_back(t);
            all_.push_back(t.get());
        }
        wake_();
        struct Current {
            ParTask* prev;
            explicit Current(ParTask* x) : prev(tl_task) { tl_task = x; }
            ~Current() { tl_task = prev; }
        } current(t.get());
        size_t delivered = 0;
        bool ended = false;
        for (;;) {
            std::deque<ParTask::Msg> got;
            bool done;
            {
                std::unique_lock<std::mutex> lk(t->mu);
                t->cv.wait(lk, [&] { return !t->out.empty() || t->done; });
                got.swap(t->out);
                done = t->done;
            }
            for (ParTask::Msg& m : got) {
                if (t->stop || ended) break; // ends after the token being reported, as generate() does
                if (caller_lp) for (TokenLogprob& e : m.lps) caller_lp->push_back(std::move(e));
                if (is_end_token(m.tok)) { ended = true; break; }
                ++delivered;
                if (on_token) on_token(m.tok);
            }
            if (done) break;
        }
        {
            std::lock_guard<std::mutex> lk(par_mu_);
            std::erase(all_, t.get());
        }
        if (!t->error.empty()) return fail(t->error);
        EngineResult er = t->er;
        er.generated_tokens = delivered;
        er.ended_turn = ended;
        return er;
    }

    // A free sequence for a prompt: the one that already holds the most of it, else one never used (while RAM
    // allows another cache), else the least recently used. -1: none free.
    int pick_slot(const std::vector<int32_t>& view) {
        int best = -1;
        size_t best_reuse = 0;
        bool best_fresh = false;
        uint64_t best_used = 0;
        for (size_t i = 0; i < par_n_; ++i) {
            const Slot& s = slots_[i];
            if (s.busy || s.dead) continue;
            const bool allocated = model_.seq_allocated(i);
            if (!allocated && available_ram_bytes() < model_.seq_bytes() + (1ull << 30)) continue;
            const size_t r = model_.seq_reusable(i, view);
            const bool fresh = !allocated;
            bool better = best < 0 || r > best_reuse;
            if (!better && r == best_reuse) {
                if (fresh != best_fresh) better = fresh;
                else better = s.used < best_used;
            }
            if (better) { best = static_cast<int>(i); best_reuse = r; best_fresh = fresh; best_used = s.used; }
        }
        if (best >= 0 && !model_.seq_allocated(static_cast<size_t>(best))) {
            if (!model_.select_seq(static_cast<size_t>(best))) { // not enough memory after all
                slots_[best].dead = true;
                return pick_slot(view);
            }
        }
        return best;
    }

    void deliver(ParTask& t, int32_t tok) {
        ParTask::Msg m{tok, {}};
        if (!t.lp.empty()) { m.lps = std::move(t.lp); t.lp.clear(); }
        std::lock_guard<std::mutex> lk(t.mu);
        t.out.push_back(std::move(m));
        t.cv.notify_one();
    }
    void finish(ParTask& t, const std::string& error = {}) {
        if (t.done) return;
        const auto now = std::chrono::steady_clock::now();
        if (t.decoding) {
            t.er.decode_ms = std::chrono::duration<double, std::milli>(now - t.t_first).count();
            if (t.er.decode_ms > 0.0 && t.sampled > 1) t.er.decode_tps = (t.sampled - 1) * 1000.0 / t.er.decode_ms;
        }
        if (t.seq >= 0) {
            slots_[t.seq].busy = false;
            slots_[t.seq].used = ++tick_;
            if (!error.empty()) model_.invalidate_seq(static_cast<size_t>(t.seq));
        }
        std::lock_guard<std::mutex> lk(t.mu);
        t.error = error;
        t.done = true;
        t.cv.notify_one();
    }
    // After a sampled token: hand it over and decide whether the request goes on.
    void after_sample(ParTask& t, int32_t tok) {
        ++t.sampled;
        t.next = tok;
        deliver(t, tok);
        if (is_end_token(tok) || t.sampled >= t.max_new || t.stop ||
            t.ids.size() + t.sampled > context()) // the next step would not fit
            finish(t);
    }

    void prefill_piece(ParTask& t) {
        if (t.stop) { finish(t); return; }
        if (auto r = model_.select_seq(static_cast<size_t>(t.seq)); !r) { finish(t, r.error().message); return; }
        if (!t.started) {
            t.started = true;
            t.t0 = std::chrono::steady_clock::now();
            if (auto r = model_.set_images(t.images); !r) { finish(t, r.error().message); return; }
            // A sequence taken over by another conversation: keep its old one in RAM (--cache-ram), or bring back
            // a stored one that serves more of this prompt.
            pick_conversation(t.ids);
            model_.prepare_sampling(t.sp);
            t.sampler = std::make_unique<Sampler>(t.sp);
            t.sampler->set_history(t.ids.data(), t.ids.size());
            t.done_ids = model_.seq_reusable(static_cast<size_t>(t.seq), t.view);
            t.er.reused_tokens = t.done_ids;
            t.er.prompt_tokens = t.ids.size();
        }
        // Long prompts are read in pieces so the requests already generating keep going between them.
        size_t end = t.ids.size();
        if (t.images.empty() && end - t.done_ids > kPiece + kPiece / 2) end = t.done_ids + kPiece;
        const std::vector<int32_t> part(t.ids.begin(), t.ids.begin() + static_cast<ptrdiff_t>(end));
        auto r = model_.prefill(part);
        if (!r) { finish(t, r.error().message); return; }
        t.done_ids = end;
        if (end < t.ids.size()) return;
        const auto now = std::chrono::steady_clock::now();
        t.er.prefill_ms = std::chrono::duration<double, std::milli>(now - t.t0).count();
        if (t.er.prefill_ms > 0.0) t.er.prefill_tps = t.ids.size() * 1000.0 / t.er.prefill_ms;
        t.t_first = now;
        t.decoding = true;
        const int32_t tok = static_cast<int32_t>(t.sampler->sample(model_.logits(), model_.config().vocab_size, t.ids.size()));
        after_sample(t, tok);
    }

    void decode_round() {
        std::vector<ParTask*> rows;
        for (auto& t : active_) {
            if (!t->decoding || t->done) continue;
            if (t->stop) { finish(*t); continue; }
            rows.push_back(t.get());
        }
        if (rows.empty()) return;
        const size_t V = model_.config().vocab_size;
        std::vector<size_t> seqs;
        std::vector<int32_t> toks;
        for (ParTask* t : rows) {
            const uint64_t pos = t->ids.size() + t->sampled - 1; // where t->next goes
            t->sampler->note(pos, t->next);
            seqs.push_back(static_cast<size_t>(t->seq));
            toks.push_back(t->next);
        }
        const float* lg = nullptr;
        if (rows.size() == 1) { // one request: the regular decode path
            Result<void> r = model_.select_seq(seqs[0]);
            if (r) r = model_.decode_step(toks[0]);
            if (!r) { finish(*rows[0], r.error().message); return; }
            lg = model_.logits();
        } else {
            if (auto r = model_.decode_batch(seqs, toks, batch_logits_); !r) {
                for (ParTask* t : rows) finish(*t, r.error().message);
                return;
            }
            lg = batch_logits_.data();
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            ParTask& t = *rows[i];
            const uint64_t pos = t.ids.size() + t.sampled; // position of the token being sampled
            after_sample(t, static_cast<int32_t>(t.sampler->sample(lg + i * V, V, pos)));
        }
    }

    size_t par_n_ = 0;
    std::function<void()> wake_;
    std::mutex par_mu_;                            // queue_, all_
    std::deque<std::shared_ptr<ParTask>> queue_;   // waiting for a sequence
    std::vector<ParTask*> all_;                    // every request in flight (for request_stop)
    std::vector<std::shared_ptr<ParTask>> active_; // model thread only
    std::vector<Slot> slots_;
    uint64_t tick_ = 0;
    std::vector<float> batch_logits_;

public:
    bool can_see_images() const override { return !mmproj_path_.empty(); }

    Result<VisionImage> encode_image(const std::string& bytes) override {
        if (mmproj_path_.empty()) return ChatEngine::encode_image(bytes);
        if (!vision_) {
            auto v = std::make_unique<VisionEncoder>();
            if (auto r = v->load(mmproj_path_); !r) return fail("vision projector " + narrow_name(mmproj_path_) + ": " + r.error().message);
            if (v->out_dim() != model_.config().n_embd)
                return fail("the vision projector " + narrow_name(mmproj_path_) + " belongs to a different model size");
            v->set_max_pixels(image_max_pixels_);
            vision_ = std::move(v);
        }
        const uint64_t key = XXH3_64bits(bytes.data(), bytes.size());
        for (size_t i = 0; i < image_cache_.size(); ++i)
            if (image_cache_[i].first == key) { // most recent last
                auto hit = std::move(image_cache_[i]);
                image_cache_.erase(image_cache_.begin() + static_cast<ptrdiff_t>(i));
                image_cache_.push_back(std::move(hit));
                VisionImage v = image_cache_.back().second;
                v.encode_ms = 0.0;
                return v;
            }
        auto r = vision_->encode_file(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), model_.pool());
        if (!r) return r.error();
        image_cache_.emplace_back(key, *r);
        if (image_cache_.size() > 8) image_cache_.erase(image_cache_.begin());
        return r;
    }

    Result<std::vector<int32_t>> place_images(const std::vector<int32_t>& ids, std::vector<VisionImage> imgs) override {
        const std::vector<int32_t> pad = model_.tokenizer().encode("<|image_pad|>", true);
        if (pad.size() != 1) return fail("this model's vocabulary has no image token");
        std::vector<int32_t> out;
        std::vector<Qwen35Model::ImageSpan> spans;
        size_t k = 0;
        for (int32_t t : ids) {
            if (t != pad[0]) { out.push_back(t); continue; }
            if (k == imgs.size()) return fail("the prompt has more image markers than images");
            Qwen35Model::ImageSpan s;
            s.pos = out.size();
            s.gw = imgs[k].gw;
            s.gh = imgs[k].gh;
            s.hash = imgs[k].hash;
            s.embd = std::move(imgs[k].embd);
            out.insert(out.end(), size_t(s.gw) * s.gh, pad[0]);
            spans.push_back(std::move(s));
            ++k;
        }
        if (k != imgs.size()) return fail("the prompt has fewer image markers than images");
        tl_images = std::move(spans);
        return out;
    }

private:
    void find_mmproj(const EngineOptions& o) {
        mmproj_path_.clear();
        image_max_pixels_ = o.image_max_pixels;
        if (o.mmproj == "off" || o.mmproj.empty() || !model_.supports_images()) return;
        namespace fs = std::filesystem;
        if (o.mmproj != "auto") { mmproj_path_ = fs::path(std::u8string(o.mmproj.begin(), o.mmproj.end())).wstring(); return; }
        // Model base name: the file name without the quantization suffix ("Qwen3.5-0.8B-Q8_0" -> "Qwen3.5-0.8B").
        const std::wstring full = fs::path(o.model_path).stem().wstring();
        std::string narrow;
        for (wchar_t c : full) narrow.push_back(c < 128 ? static_cast<char>(c) : '?'); // the tags are ASCII
        const std::string base = model_base_name(narrow);
        std::wstring stem(base.begin(), base.end());
        auto lower = [](std::wstring s) { for (auto& c : s) c = static_cast<wchar_t>(std::towlower(c)); return s; };
        const std::wstring want = lower(stem);
        std::error_code ec;
        for (const fs::path& dir : {fs::path(o.model_path).parent_path(), fs::path(o.model_path).parent_path() / L"vision"}) {
            for (const auto& de : fs::directory_iterator(dir, ec)) {
                const std::wstring name = lower(de.path().filename().wstring());
                if (name.starts_with(L"mmproj") && de.path().extension() == L".gguf") {
                    // the base name must be followed by a separator, so "qwen3.5-2b" does not match "...-27b"
                    const size_t at = name.find(want);
                    if (at != std::wstring::npos && (at + want.size() == name.size() || name[at + want.size()] == L'-' ||
                                                     name[at + want.size()] == L'.' || name[at + want.size()] == L'_')) {
                        mmproj_path_ = de.path().wstring();
                        return;
                    }
                }
            }
        }
    }

    Qwen35Model model_;
    std::unique_ptr<VisionEncoder> vision_; // loaded on the first image
    std::wstring mmproj_path_;
    uint32_t image_max_pixels_ = 768 * 768;
    std::vector<std::pair<uint64_t, VisionImage>> image_cache_;
    std::unique_ptr<Qwen35Model> draft_; // destroyed before model_, which only holds a pointer to it
    std::wstring draft_path_;
    std::wstring mtp_path_; // draft head in use (see pick_mtp_head)
    std::wstring dflash_path_; // DFlash drafter in use (see pick_dflash)
    std::vector<Stashed> stash_;
    uint64_t stash_bytes_ = 0, stash_budget_ = 0;
    bool speculate_ = false;
    std::string desc_;
};

class InklingEngine final : public ChatEngine {
public:
    Result<void> load(const EngineOptions& o, const std::string& arch, const std::string& tmpl) {
        Inkling2RunConfig rc;
        rc.max_context = o.max_context;
        rc.threads = o.threads;
        rc.max_isa = o.max_isa;
        rc.gpu_mode = o.gpu_mode;
        if (!parse_kv_cache_type(o.cache_type, rc.kv_cache_type))
            return fail("--cache-type takes bf16, q8_0 or q4_0 (got '" + o.cache_type + "')");
        if (auto r = model_.load(o.model_path, rc); !r) return r.error();
        arch_ = arch;
        set_file_info(o.model_path, tmpl);
        style_ = ChatStyle::Inkling;
        ctx_ = o.max_context;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (%s, context %u) loaded in %.1f s",
                      narrow_name(o.model_path).c_str(), arch.c_str(), o.max_context, model_.load_stats().load_ms / 1000.0);
        desc_ = buf;
        return {};
    }
    const Tokenizer& tokenizer() const override { return model_.tokenizer(); }
    uint32_t context() const override { return ctx_; }
    std::string description() const override { return desc_; }
    void request_stop() override { model_.request_stop(); }
    Result<size_t> save_state(const std::wstring& path) const override { return model_.save_state(path); }
    Result<std::vector<int32_t>> load_state(const std::wstring& path) override {
        auto r = model_.load_state(path);
        if (!r) return r.error();
        return model_.state_tokens();
    }
    void clear_state() override { model_.reset_kv(); }
    Result<EngineResult> generate(const std::vector<int32_t>& ids, size_t max_new, const SamplerParams& sp,
                                  const std::function<void(int32_t)>& on_token) override {
        EngineResult er;
        // Inkling2Model::generate stops at its EOS without reporting it; a reply shorter than max_new
        // therefore ended the turn (unless request_stop() cut it short - callers know when they did that).
        auto gr = model_.generate(ids, max_new, sp, [&](int32_t t) {
            if (is_end_token(t)) { er.ended_turn = true; return; }
            ++er.generated_tokens;
            if (on_token) on_token(t);
        });
        if (!gr) return gr.error();
        if (gr->generated_tokens < max_new) er.ended_turn = true;
        er.reused_tokens = gr->reused_prompt_tokens;
        er.prompt_tokens = gr->prompt_tokens;
        er.prefill_ms = gr->prefill_ms;
        er.prefill_tps = gr->prefill_tps;
        er.decode_ms = gr->decode_ms;
        er.decode_tps = gr->decode_tps;
        return er;
    }

private:
    Inkling2Model model_;
    uint32_t ctx_ = 4096;
    std::string desc_;
};

} // namespace

void ChatEngine::set_file_info(const std::wstring& path, const std::string& tmpl) {
    chat_template_ = tmpl;
    std::error_code ec;
    const auto n = std::filesystem::file_size(std::filesystem::path(path), ec);
    file_bytes_ = ec ? 0 : static_cast<uint64_t>(n);
}

bool ChatEngine::is_end_token(int32_t id) const {
    const Tokenizer& t = tokenizer();
    return id == t.eos_id() || (t.im_end_id() >= 0 && id == t.im_end_id());
}

Result<std::unique_ptr<ChatEngine>> load_chat_engine(const EngineOptions& opt) {
    auto h = read_header(opt.model_path);
    if (!h) return h.error();
    if (h->arch == "inkling2" || h->arch == "inkling2_loop") {
        auto e = std::make_unique<InklingEngine>();
        if (auto r = e->load(opt, h->arch, h->chat_template); !r) return r.error();
        return std::unique_ptr<ChatEngine>(std::move(e));
    }
    if (h->arch == "qwen3" || h->arch == "qwen35" || h->arch == "qwen3moe" || h->arch == "qwen35moe" || h->arch == "nanbeige" ||
        h->arch == "qwen4exp") {
        auto e = std::make_unique<QwenEngine>();
        if (auto r = e->load(opt, h->arch, h->chat_template); !r) return r.error();
        return std::unique_ptr<ChatEngine>(std::move(e));
    }
    return fail("Unsupported model architecture '" + h->arch + "' (supported: qwen3, qwen35, qwen3moe, qwen35moe, qwen4exp, nanbeige, inkling2)");
}

// ---------------------------------------------------------------------------------------------------------
// Chat formats

bool parse_reasoning(std::string_view s, Reasoning& out) {
    if (s == "off" || s == "none" || s == "0" || s == "false" || s == "no") { out = Reasoning::Off; return true; }
    if (s == "low" || s == "on" || s == "1" || s == "true" || s == "yes") { out = Reasoning::Low; return true; }
    if (s == "medium") { out = Reasoning::Medium; return true; }
    if (s == "high" || s == "xhigh" || s == "max") { out = Reasoning::High; return true; }
    return false;
}

const char* reasoning_name(Reasoning r) {
    switch (r) {
    case Reasoning::Off: return "off";
    case Reasoning::Low: return "low";
    case Reasoning::Medium: return "medium";
    case Reasoning::High: return "high";
    }
    return "off";
}

namespace {

// Inkling's template: effort map none 0, low 0.2, medium 0.7, high 0.9 (its default when unset).
const char* inkling_effort(Reasoning r) {
    switch (r) {
    case Reasoning::Off: return "0";
    case Reasoning::Low: return "0.2";
    case Reasoning::Medium: return "0.7";
    case Reasoning::High: return "0.9";
    }
    return "0";
}

std::string assistant_opener(ChatStyle style, Reasoning reasoning) {
    switch (style) {
    case ChatStyle::Qwen3:
        return reasoning == Reasoning::Off ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n";
    case ChatStyle::Qwen35:
        return reasoning == Reasoning::Off ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n<think>\n";
    case ChatStyle::Inkling:
        // Without thinking, open the visible-text channel directly (as Strata does); with thinking the model
        // opens its own turn with <|message_model|><|content_thinking|>.
        return reasoning == Reasoning::Off ? "<|message_model|><|content_text|>" : "";
    case ChatStyle::Qwen4:
        return reasoning == Reasoning::Off ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
    }
    return {};
}

// Qwen4's efforts are off / low / high (its default) / xhigh.
const char* qwen4_effort(Reasoning r) {
    switch (r) {
    case Reasoning::Off: return "off";
    case Reasoning::Low: return "low";
    case Reasoning::Medium: return "high";
    case Reasoning::High: return "xhigh";
    }
    return "high";
}

} // namespace

bool is_nanbeige_template(const std::string& tmpl) {
    return tmpl.find("\xE5\x8D\x97\xE5\x8C\x97\xE9\x98\x81") != std::string::npos; // the model's name, in its default system prompt
}

TemplateTraits detect_template_traits(ChatStyle style, const std::string& tmpl) {
    auto has = [&](const char* s) { return tmpl.find(s) != std::string::npos; };
    TemplateTraits t;
    if (style == ChatStyle::Qwen35) {
        // Qwen3.5 thinks only when asked ("enable_thinking is true"); Qwen3.6 / Bonsai unless told not to.
        t.think_by_default = tmpl.empty() ? false : !has("enable_thinking is defined and enable_thinking is true");
        t.xml_tool_calls = tmpl.empty() || has("<function=");
    } else if (style == ChatStyle::Qwen3) {
        t.think_by_default = true;
        t.xml_tool_calls = has("<function=");
    } else if (style == ChatStyle::Qwen4) {
        t.think_by_default = true; // effort "high" unless told otherwise
        t.xml_tool_calls = true;
    }
    t.keep_thinking = has("preserve_thinking is undefined or preserve_thinking is true");
    t.effort_instructions = has("Reasoning effort is set to xhigh");
    t.json_scalar_args = has("args_value | string if args_value is string else args_value | tojson");
    t.merge_system = has("merged_system");
    if (style == ChatStyle::Qwen4) {
        t.keep_thinking = true;    // preserve_thinking defaults to true
        t.json_scalar_args = true; // arg_value if string else arg_value | tojson
    }
    if (is_nanbeige_template(tmpl)) {
        t.nanbeige = true;
        t.keep_thinking = true;    // earlier thinking is kept unless the request sets preserve_thinking=false
        t.json_scalar_args = true; // args_value | string if string else args_value | tojson
    }
    return t;
}

std::string qwen4_effort_system(Reasoning reasoning) {
    return std::string("<|im_start|>system\nReasoning effort is set to ") + qwen4_effort(reasoning) + ".<|im_end|>\n";
}

std::string render_system(ChatStyle style, const std::string& system_text) {
    if (system_text.empty()) return {};
    if (style == ChatStyle::Inkling) return "<|message_system|><|content_text|>" + system_text + "<|end_message|>";
    return "<|im_start|>system\n" + system_text + "<|im_end|>\n";
}

std::string render_user_turn(ChatStyle style, const std::string& user_text, Reasoning reasoning, bool first_turn) {
    std::string p;
    if (style == ChatStyle::Inkling) {
        if (first_turn) p += std::string("<|message_system|><|content_text|>Thinking effort level: ") + inkling_effort(reasoning) + "<|end_message|>";
        p += "<|message_user|><|content_text|>" + user_text + "<|end_message|>";
    } else {
        p += "<|im_start|>user\n" + user_text + "<|im_end|>\n";
    }
    return p + assistant_opener(style, reasoning);
}

std::string assistant_turn_end(ChatStyle style) {
    // The end-of-turn token the model emitted (not part of the generated ids) plus the template's separator.
    return style == ChatStyle::Inkling ? "<|content_model_end_sampling|>" : "<|im_end|>\n";
}

namespace {

std::string trim_ws(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

// Python's json.dumps (the templates' `tojson`): ", " and ": " separators, non-ASCII kept.
std::string py_json(const JsonValue& v) {
    if (const JsonObject* o = v.as_object()) {
        std::string s = "{";
        for (const auto& [k, x] : *o) s += (s.size() > 1 ? ", \"" : "\"") + json_escape(k) + "\": " + py_json(x);
        return s + "}";
    }
    if (const JsonArray* a = v.as_array()) {
        std::string s = "[";
        for (size_t i = 0; i < a->size(); ++i) s += (i ? ", " : "") + py_json((*a)[i]);
        return s + "]";
    }
    return dump_json(v);
}

// Jinja's `value | string` on a parsed JSON value (Python's str()).
std::string py_str(const JsonValue& v) {
    if (const std::string* s = v.as_string()) return *s;
    if (auto b = v.as_bool()) return *b ? "True" : "False";
    if (v.is_null()) return "None";
    return dump_json(v);
}

JsonObject args_object(const std::string& arguments) {
    auto j = parse_json(arguments.empty() ? "{}" : arguments);
    if (j && j->as_object()) return *j->as_object();
    return {};
}

const char* const kQwen35ToolHelp =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

const char* const kQwen3ToolHelp =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call><|im_end|>\n";

// Nanbeige4.3's default system prompts, verbatim from its chat template: without tools, and with tools.
const char* const kNanbeigeSystem = "\xE4\xBD\xA0\xE6\x98\xAF\xE5\x8D\x97\xE5\x8C\x97\xE9\x98\x81\xEF\xBC\x8C\xE4\xB8\x80\xE6\xAC\xBE\xE7\x94\xB1" "BOSS\xE7\x9B\xB4\xE8\x81\x98\xE8\x87\xAA\xE4\xB8\xBB\xE7\xA0\x94\xE5\x8F\x91\xE5\xB9\xB6\xE8\xAE\xAD\xE7\xBB\x83\xE7\x9A\x84\xE4\xB8\x93\xE4\xB8\x9A\xE5\xA4\xA7\xE8\xAF\xAD\xE8\xA8\x80\xE6\xA8\xA1\xE5\x9E\x8B\xE3\x80\x82";
const char* const kNanbeigeToolSystem = "\xE4\xBD\xA0\xE6\x98\xAF\xE4\xB8\x80\xE4\xBD\x8D\xE5\xB7\xA5\xE5\x85\xB7\xE5\x87\xBD\xE6\x95\xB0\xE8\xB0\x83\xE7\x94\xA8\xE4\xB8\x93\xE5\xAE\xB6\xEF\xBC\x8C\xE4\xBD\xA0\xE4\xBC\x9A\xE5\xBE\x97\xE5\x88\xB0\xE4\xB8\x80\xE4\xB8\xAA\xE9\x97\xAE\xE9\xA2\x98\xE5\x92\x8C\xE4\xB8\x80\xE7\xBB\x84\xE5\x8F\xAF\xE8\x83\xBD\xE7\x9A\x84\xE5\xB7\xA5\xE5\x85\xB7\xE5\x87\xBD\xE6\x95\xB0\xE3\x80\x82\xE6\xA0\xB9\xE6\x8D\xAE\xE9\x97\xAE\xE9\xA2\x98\xEF\xBC\x8C\xE4\xBD\xA0\xE9\x9C\x80\xE8\xA6\x81\xE8\xBF\x9B\xE8\xA1\x8C\xE4\xB8\x80\xE4\xB8\xAA\xE6\x88\x96\xE5\xA4\x9A\xE4\xB8\xAA\xE5\x87\xBD\xE6\x95\xB0/\xE5\xB7\xA5\xE5\x85\xB7\xE8\xB0\x83\xE7\x94\xA8\xE4\xBB\xA5\xE5\xAE\x9E\xE7\x8E\xB0\xE7\x9B\xAE\xE7\x9A\x84\xEF\xBC\x8C\xE8\xAF\xB7\xE5\xB0\xBD\xE9\x87\x8F\xE5\xB0\x9D\xE8\xAF\x95\xE6\x8E\xA2\xE7\xB4\xA2\xE9\x80\x9A\xE8\xBF\x87\xE5\xB7\xA5\xE5\x85\xB7\xE8\xA7\xA3\xE5\x86\xB3\xE9\x97\xAE\xE9\xA2\x98\xE3\x80\x82\n\xE5\xA6\x82\xE6\x9E\x9C\xE6\xB2\xA1\xE6\x9C\x89\xE4\xB8\x80\xE4\xB8\xAA\xE5\x87\xBD\xE6\x95\xB0\xE5\x8F\xAF\xE4\xBB\xA5\xE4\xBD\xBF\xE7\x94\xA8\xEF\xBC\x8C\xE8\xAF\xB7\xE7\x9B\xB4\xE6\x8E\xA5\xE4\xBD\xBF\xE7\x94\xA8\xE8\x87\xAA\xE7\x84\xB6\xE8\xAF\xAD\xE8\xA8\x80\xE5\x9B\x9E\xE5\xA4\x8D\xE7\x94\xA8\xE6\x88\xB7\xE3\x80\x82\n\xE5\xA6\x82\xE6\x9E\x9C\xE7\xBB\x99\xE5\xAE\x9A\xE7\x9A\x84\xE9\x97\xAE\xE9\xA2\x98\xE7\xBC\xBA\xE5\xB0\x91\xE5\x87\xBD\xE6\x95\xB0\xE6\x89\x80\xE9\x9C\x80\xE7\x9A\x84\xE5\x8F\x82\xE6\x95\xB0\xEF\xBC\x8C\xE8\xAF\xB7\xE4\xBD\xBF\xE7\x94\xA8\xE8\x87\xAA\xE7\x84\xB6\xE8\xAF\xAD\xE8\xA8\x80\xE8\xBF\x9B\xE8\xA1\x8C\xE6\x8F\x90\xE9\x97\xAE\xEF\xBC\x8C\xE5\x90\x91\xE7\x94\xA8\xE6\x88\xB7\xE8\xAF\xA2\xE9\x97\xAE\xE5\xBF\x85\xE8\xA6\x81\xE4\xBF\xA1\xE6\x81\xAF\xE3\x80\x82\n\xE5\xA6\x82\xE6\x9E\x9C\xE8\xB0\x83\xE7\x94\xA8\xE7\xBB\x93\xE6\x9E\x9C\xE5\xB7\xB2\xE7\xBB\x8F\xE8\xB6\xB3\xE5\xA4\x9F\xE5\x9B\x9E\xE7\xAD\x94\xE7\x94\xA8\xE6\x88\xB7\xE9\x97\xAE\xE9\xA2\x98\xEF\xBC\x8C\xE8\xAF\xB7\xE5\xAF\xB9\xE5\x8E\x86\xE5\x8F\xB2\xE7\xBB\x93\xE6\x9E\x9C\xE8\xBF\x9B\xE8\xA1\x8C\xE6\x80\xBB\xE7\xBB\x93\xEF\xBC\x8C\xE4\xBD\xBF\xE7\x94\xA8\xE8\x87\xAA\xE7\x84\xB6\xE8\xAF\xAD\xE8\xA8\x80\xE5\x9B\x9E\xE5\xA4\x8D\xE7\x94\xA8\xE6\x88\xB7\xE3\x80\x82";

bool is_system(const ChatMessage& m, const TemplateTraits& tr) {
    return m.role == "system" || (tr.merge_system && m.role == "developer");
}

std::string render_chatml(ChatStyle style, const std::vector<ChatMessage>& msgs, Reasoning reasoning,
                          const std::vector<JsonValue>& tools, const TemplateTraits& tr) {
    const bool q35 = style == ChatStyle::Qwen35;
    const bool xml = tr.xml_tool_calls;
    std::string p;
    // Leading system message(s): Qwen3.6 merges two (and drops system messages elsewhere).
    size_t start = 0;
    std::string sys_text;
    if (!msgs.empty() && is_system(msgs[0], tr)) {
        start = 1;
        sys_text = (q35 && !tr.nanbeige) ? trim_ws(msgs[0].content) : msgs[0].content;
        if (tr.merge_system && msgs.size() > 1 && is_system(msgs[1], tr)) {
            sys_text += "\n" + trim_ws(msgs[1].content);
            start = 2;
        }
    }
    // Bonsai: a line about the reasoning effort opens the system prompt when thinking is on.
    std::string instr;
    if (tr.effort_instructions && reasoning != Reasoning::Off) {
        if (reasoning == Reasoning::High)
            instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
                    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
        else if (reasoning == Reasoning::Low)
            instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
                    "without unnecessary elaboration.";
    }
    if (!tools.empty() && tr.nanbeige) {
        p += "<|im_start|>system\n";
        p += start ? sys_text + "\n\n" : std::string(kNanbeigeToolSystem);
        p += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided "
             "with function signatures within <tools></tools> XML tags:\n<tools>";
        for (const JsonValue& t : tools) p += "\n" + py_json(t);
        p += "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
             "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
             "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
             "</parameter>\n</function>\n</tool_call><|im_end|>\n";
    } else if (!tools.empty()) {
        p += "<|im_start|>system\n";
        if (xml) {
            if (!instr.empty()) p += instr + "\n\n";
            p += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const JsonValue& t : tools) p += "\n" + py_json(t);
            p += std::string("\n</tools>") + kQwen35ToolHelp;
            if (!trim_ws(sys_text).empty()) p += "\n\n" + trim_ws(sys_text);
            p += "<|im_end|>\n";
        } else {
            if (start) p += sys_text + "\n\n";
            p += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided "
                 "with function signatures within <tools></tools> XML tags:\n<tools>";
            for (const JsonValue& t : tools) p += "\n" + py_json(t);
            p += kQwen3ToolHelp;
        }
    } else if (start) {
        if (tr.effort_instructions) {
            if (!sys_text.empty()) p += "<|im_start|>system\n" + (instr.empty() ? "" : instr + "\n\n") + sys_text + "<|im_end|>\n";
            else if (!instr.empty()) p += "<|im_start|>system\n" + instr + "<|im_end|>\n";
        } else if (!tr.merge_system || !sys_text.empty()) {
            p += "<|im_start|>system\n" + sys_text + "<|im_end|>\n";
        }
    } else if (!instr.empty()) {
        p += "<|im_start|>system\n" + instr + "<|im_end|>\n";
    } else if (tr.nanbeige) {
        p += std::string("<|im_start|>system\n") + kNanbeigeSystem + "<|im_end|>\n";
    }
    // The last real user message (tool results are sent as user turns): assistant turns after it keep their
    // thinking, as the templates do for multi-step tool use.
    size_t last_query = msgs.size();
    for (size_t i = msgs.size(); i-- > 0;) {
        if (msgs[i].role != "user") continue;
        const std::string c = trim_ws(msgs[i].content);
        if (!(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))) { last_query = i; break; }
    }
    for (size_t i = start; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        const bool last = i + 1 == msgs.size();
        if (is_system(m, tr)) {
            if (!tr.merge_system) p += render_system(style, q35 ? trim_ws(m.content) : m.content);
        } else if (m.role == "assistant") {
            const std::string content = q35 ? trim_ws(m.content) : m.content;
            const bool after = last_query < msgs.size() && i > last_query;
            if (tr.keep_thinking || (after && (q35 || last || !m.reasoning.empty()))) {
                std::string r = trim_ws(m.reasoning);
                std::string c = content;
                if (!q35) c.erase(0, c.find_first_not_of('\n') == std::string::npos ? c.size() : c.find_first_not_of('\n'));
                p += "<|im_start|>assistant\n<think>\n" + r + "\n</think>\n\n" + c;
            } else {
                p += "<|im_start|>assistant\n" + content;
            }
            for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                const ToolCall& tc = m.tool_calls[k];
                if (xml) {
                    p += k > 0 ? "\n<tool_call>\n<function=" : (trim_ws(content).empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=");
                    p += tc.name + ">\n";
                    for (const auto& [key, v] : args_object(tc.arguments)) {
                        const bool as_json = v.is_object() || v.is_array() || (tr.json_scalar_args && !v.is_string());
                        p += "<parameter=" + key + ">\n" + (as_json ? py_json(v) : py_str(v)) + "\n</parameter>\n";
                    }
                    p += "</function>\n</tool_call>";
                } else {
                    if (k > 0 || !content.empty()) p += "\n";
                    p += "<tool_call>\n{\"name\": \"" + tc.name + "\", \"arguments\": " + py_json(JsonValue{args_object(tc.arguments)}) +
                         "}\n</tool_call>";
                }
            }
            p += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i == 0 || msgs[i - 1].role != "tool") p += "<|im_start|>user";
            p += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (last || msgs[i + 1].role != "tool") p += "<|im_end|>\n";
        } else { // user (and anything else)
            p += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
        }
    }
    return p + assistant_opener(style, reasoning);
}

// Qwen4's template: a system turn with the reasoning effort (and the tools), then every message as its own turn
// (system messages too), assistant turns as <think>reasoning</think>content (thinking kept by default), tool results
// in a "tool" turn.
std::string render_qwen4(const std::vector<ChatMessage>& msgs, Reasoning reasoning, const std::vector<JsonValue>& tools,
                         const TemplateTraits& tr) {
    std::string p = std::string("<|im_start|>system\nReasoning effort is set to ") + qwen4_effort(reasoning) + ".";
    if (!tools.empty()) {
        p += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
             "function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const JsonValue& t : tools) {
            const JsonValue* ty = t.get("type");
            if (ty && ty->as_string() && *ty->as_string() == "function" && t.get("function")) {
                p += py_json(t);
            } else {
                JsonObject o;
                o["type"] = JsonValue{std::string("function")};
                o["function"] = t.get("function") ? *t.get("function") : t;
                p += py_json(JsonValue{o});
            }
            p += "\n";
        }
        p += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
             "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    p += "<|im_end|>\n";
    for (const ChatMessage& m : msgs) {
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "assistant") {
            p += "<|im_start|>assistant\n<think>" + (tr.keep_thinking ? trim_ws(m.reasoning) : std::string()) + "</think>" +
                 trim_ws(m.content);
            for (const ToolCall& tc : m.tool_calls) {
                p += "<tool_call>\n<function=" + tc.name + ">\n";
                for (const auto& [key, v] : args_object(tc.arguments))
                    p += "<parameter=" + key + ">\n" + (v.as_string() ? *v.as_string() : py_json(v)) + "\n</parameter>\n";
                p += "</function>\n</tool_call>";
            }
            p += "<|im_end|>\n";
        } else if (role == "tool") {
            p += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else {
            p += "<|im_start|>" + (role == "system" ? role : std::string("user")) + "\n" + m.content + "<|im_end|>\n";
        }
    }
    return p + assistant_opener(ChatStyle::Qwen4, reasoning);
}

std::string render_inkling(const std::vector<ChatMessage>& msgs, Reasoning reasoning, const std::vector<JsonValue>& tools) {
    std::string p;
    if (!tools.empty()) {
        // Sorted keys, compact separators (std::map keeps keys sorted, dump_json is compact).
        JsonArray specs;
        for (const JsonValue& t : tools) {
            const JsonValue* fn = t.get("function") ? t.get("function") : &t;
            JsonObject s;
            const JsonValue* d = fn->get("description");
            s["description"] = d && d->as_string() ? *d : JsonValue{std::string()};
            s["name"] = fn->get("name") ? *fn->get("name") : JsonValue{std::string()};
            const JsonValue* par = fn->get("parameters");
            s["parameters"] = par && par->as_object() && !par->as_object()->empty() ? *par : JsonValue{JsonObject{}};
            const JsonValue* ty = t.get("type");
            s["type"] = ty && ty->as_string() && !ty->as_string()->empty() ? *ty : JsonValue{std::string("function")};
            specs.push_back(JsonValue{s});
        }
        p += "<|message_system|>tool_declare<|content_xml|>" + dump_json(JsonValue{specs}) + "<|end_message|>";
    }
    const std::string effort = std::string("<|message_system|><|content_text|>Thinking effort level: ") +
                               inkling_effort(reasoning) + "<|end_message|>";
    bool effort_done = false;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (!effort_done && m.role != "system") { p += effort; effort_done = true; }
        if (m.role == "system") {
            p += render_system(ChatStyle::Inkling, m.content);
        } else if (m.role == "assistant") {
            if (!m.reasoning.empty()) p += "<|message_model|><|content_thinking|>" + m.reasoning + "<|end_message|>";
            if (!m.content.empty() || (m.tool_calls.empty() && m.reasoning.empty()))
                p += "<|message_model|><|content_text|>" + m.content + "<|end_message|>";
            for (const ToolCall& tc : m.tool_calls) {
                std::string args;
                for (const auto& [key, v] : args_object(tc.arguments))
                    args += (args.empty() ? "\"" : ",\"") + json_escape(key) + "\":" + dump_json(v);
                p += "<|message_model|>" + tc.name + "<|content_invoke_tool_json|>{\"name\":\"" + json_escape(tc.name) +
                     "\",\"args\":{" + args + "}}<|end_message|>";
            }
            p += "<|content_model_end_sampling|>";
        } else if (m.role == "tool") {
            std::string name = m.name;
            for (size_t j = 0; name.empty() && j < i; ++j)
                for (const ToolCall& tc : msgs[j].tool_calls)
                    if (!m.tool_call_id.empty() && tc.id == m.tool_call_id) name = tc.name;
            p += "<|message_tool|>" + name + "<|content_text|>" + m.content + "<|end_message|>";
        } else {
            p += "<|message_user|><|content_text|>" + m.content + "<|end_message|>";
        }
    }
    if (!effort_done) p += effort;
    return p + assistant_opener(ChatStyle::Inkling, reasoning);
}

} // namespace

std::string render_chat(ChatStyle style, const std::vector<ChatMessage>& msgs, Reasoning reasoning,
                        const std::vector<JsonValue>& tools, const TemplateTraits* traits) {
    if (style == ChatStyle::Inkling) return render_inkling(msgs, reasoning, tools);
    const TemplateTraits def = detect_template_traits(style, {});
    if (style == ChatStyle::Qwen4) return render_qwen4(msgs, reasoning, tools, traits ? *traits : def);
    return render_chatml(style, msgs, reasoning, tools, traits ? *traits : def);
}

Result<ToolCall> parse_tool_call(ChatStyle style, const std::string& name_hint, const std::string& body,
                                 const std::vector<JsonValue>& tools) {
    ToolCall tc;
    const std::string b = trim_ws(body);
    if (style == ChatStyle::Inkling || b.starts_with("{")) {
        auto j = parse_json(b);
        if (!j || !j->as_object()) return fail("tool call is not a JSON object: " + b.substr(0, 200));
        const JsonValue* n = j->get("name");
        tc.name = n && n->as_string() ? *n->as_string() : name_hint;
        const JsonValue* a = j->get("arguments") ? j->get("arguments") : j->get("args");
        if (a && a->as_string()) tc.arguments = *a->as_string(); // already JSON text
        else tc.arguments = a && a->as_object() ? dump_json(*a) : "{}";
        if (tc.name.empty()) return fail("tool call without a function name");
        return tc;
    }
    // <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>
    const size_t f = b.find("<function=");
    if (f == std::string::npos) return fail("tool call without <function=...>: " + b.substr(0, 200));
    const size_t fe = b.find('>', f);
    if (fe == std::string::npos) return fail("unterminated <function=...>");
    tc.name = trim_ws(b.substr(f + 10, fe - f - 10));
    const JsonValue* props = nullptr;
    for (const JsonValue& t : tools) {
        const JsonValue* fn = t.get("function") ? t.get("function") : &t;
        const JsonValue* n = fn->get("name");
        if (n && n->as_string() && *n->as_string() == tc.name) {
            if (const JsonValue* par = fn->get("parameters")) props = par->get("properties");
        }
    }
    JsonObject args;
    size_t pos = fe + 1;
    for (;;) {
        const size_t ps = b.find("<parameter=", pos);
        if (ps == std::string::npos) break;
        const size_t pe = b.find('>', ps);
        if (pe == std::string::npos) break;
        const std::string key = trim_ws(b.substr(ps + 11, pe - ps - 11));
        size_t vs = pe + 1;
        size_t ve = b.find("</parameter>", vs);
        const size_t next = b.find("<parameter=", vs);
        if (ve == std::string::npos || (next != std::string::npos && next < ve)) ve = next != std::string::npos ? next : b.find("</function>", vs);
        if (ve == std::string::npos) ve = b.size();
        std::string v = b.substr(vs, ve - vs);
        if (v.starts_with("\n")) v.erase(0, 1);
        if (v.ends_with("\n")) v.pop_back();
        pos = ve;
        // The schema says how to read the value: strings verbatim, anything else as JSON (falling back to text).
        std::string type;
        if (props) if (const JsonValue* pr = props->get(key)) if (const JsonValue* ty = pr->get("type"); ty && ty->as_string()) type = *ty->as_string();
        JsonValue val{v};
        if (type != "string") {
            if (auto j = parse_json(v)) val = *j;
            else if (type == "boolean" && (v == "True" || v == "False")) val = JsonValue{v == "True"};
        }
        args[key] = val;
    }
    tc.arguments = dump_json(JsonValue{args});
    if (tc.name.empty()) return fail("tool call without a function name");
    return tc;
}

// ---------------------------------------------------------------------------------------------------------
// Reply parser

ReplyParser::ReplyParser(ChatStyle style, Reasoning reasoning) : style_(style) {
    // Qwen3.5 with thinking: the prompt already opened <think>.
    thinking_ = ((style == ChatStyle::Qwen35 || style == ChatStyle::Qwen4) && reasoning != Reasoning::Off);
}

std::string ReplyParser::take_complete_utf8(std::string& buf) {
    // Keep back a trailing incomplete UTF-8 sequence.
    size_t n = buf.size();
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = static_cast<unsigned char>(buf[i - 1]);
        if ((c & 0xC0) != 0x80) { // lead byte (or ASCII)
            size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
            if (n - (i - 1) < need) n = i - 1;
            break;
        }
        --i; ++back;
    }
    std::string out = buf.substr(0, n);
    buf.erase(0, n);
    return out;
}

ReplyParser::Delta ReplyParser::feed(const Tokenizer& tok, int32_t id) {
    Delta d;
    const std::string piece = tok.decode_token(id);
    if (style_ == ChatStyle::Inkling) {
        // A tool call: <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>
        if (piece == "<|message_model|>") { header_ = true; tool_name_.clear(); return d; }
        if (piece == "<|content_invoke_tool_json|>") { header_ = false; tool_ = true; tool_buf_.clear(); return d; }
        if (piece == "<|end_message|>") {
            if (tool_) d.calls.push_back({tool_name_, tool_buf_});
            tool_ = false;
            tool_buf_.clear();
            return d;
        }
        if (piece == "<|content_thinking|>") { header_ = false; thinking_ = true; return d; }
        if (piece == "<|content_text|>") { header_ = false; thinking_ = false; return d; }
        if (piece.size() > 4 && piece.starts_with("<|") && piece.ends_with("|>")) return d; // role / end markers
        if (header_) { tool_name_ += piece; return d; }
        if (tool_) { tool_buf_ += piece; return d; }
    } else {
        if (piece == "<think>") { thinking_ = true; return d; }
        if (piece == "</think>") { thinking_ = false; strip_lead_ = true; return d; }
        if (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>") return d;
        if (piece == "<tool_call>" && !thinking_) { tool_ = true; tool_buf_.clear(); return d; }
        if (piece == "</tool_call>" && tool_) {
            d.calls.push_back({std::string(), tool_buf_});
            tool_ = false;
            tool_buf_.clear();
            return d;
        }
        if (tool_) { tool_buf_ += piece; return d; }
    }
    auto strip_newlines = [](std::string& s, bool& strip) {
        if (!strip) return;
        size_t k = 0;
        while (k < s.size() && (s[k] == '\n' || s[k] == '\r')) ++k;
        s.erase(0, k);
        if (!s.empty()) strip = false;
    };
    if (thinking_) {
        pend_think_ += piece;
        strip_newlines(pend_think_, think_lead_);
        d.thinking = take_complete_utf8(pend_think_);
    } else {
        pend_text_ += piece;
        strip_newlines(pend_text_, strip_lead_);
        d.content = take_complete_utf8(pend_text_);
    }
    return d;
}

ReplyParser::Delta ReplyParser::flush() {
    Delta d;
    if (tool_ && !trim_ws(tool_buf_).empty()) d.calls.push_back({tool_name_, tool_buf_}); // ended without its close tag
    tool_ = header_ = false;
    tool_buf_.clear();
    d.thinking.swap(pend_think_);
    d.content.swap(pend_text_);
    return d;
}

} // namespace winfer
