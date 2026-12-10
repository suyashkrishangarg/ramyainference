#pragma once

#include "core/moe_cache.hpp"
#include <atomic>
#include "core/packed_format.hpp"
#include "core/sampling.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "models/looped_adapter.hpp"
#include "models/lora.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "jit_x86/kv_quant.hpp"
#include "memory_gov/memory_gov.hpp"
#include "tokenizer/tokenizer.hpp"
#include "win32_io/io_engine.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace winfer {
namespace cuda { class CudaDenseDecoder; class CudaQwen35Decoder; }

enum class Qwen35MemMode {
    Auto = 0,
    RamOnly,       // Pin all trunk (+ MTP if enabled) layers strictly inside MemoryGovernor hot arena
    HybridMap,     // Pin hot prefix + output/states in RAM; map tail via zero-commit read-only file mapping
    StreamIoRing,  // Pin hot prefix + states in RAM; stream tail asynchronously via NO_BUFFERING double buffers
};

struct Qwen35Config {
    uint32_t vocab_size = 248320;
    uint32_t n_layer = 64;
    uint32_t n_layer_all = 65;
    uint32_t n_embd = 5120;
    uint32_t n_ff = 17408;
    uint32_t n_head = 24;
    uint32_t n_head_kv = 4;
    uint32_t head_dim = 256;
    uint32_t rotary_dim = 64;
    uint32_t full_attn_interval = 4;
    uint32_t max_seq_model = 262144;
    float    rope_freq_base = 10000000.0f;
    uint32_t rope_sections[4] = {0, 0, 0, 0}; // multi-axis (time, row, column) rotary sections, in frequency pairs
    float    rms_eps = 1e-6f;
    bool     tied_embeddings = false;
    bool     has_mtp = false;
    // Nanbeige-style weight-shared depth: the n_layer blocks run n_loops times (each pass with its own KV),
    // with output_norm applied between passes unless skip_loop_final_norm.
    uint32_t n_loops = 1;
    bool     skip_loop_final_norm = false;
    bool     rope_norm = false; // Llama-style adjacent-pair RoPE (NeoX halves otherwise)

    // Gated DeltaNet parameters
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_d_state = 128;
    uint32_t ssm_n_group = 16;
    uint32_t ssm_dt_rank = 48;
    uint32_t ssm_d_inner = 6144;
    uint32_t ssm_conv_channels = 10240;

    // Prism Hadamard parameters
    bool     has_hadamard = false;
    uint32_t hdmd_block_size = 1024;
    bool     hdmd_gdn_v_grouped = false;
    bool     hdmd_tied_output = false;
    bool     hdmd_inv_tok_embd = false;

    // Mixture of experts (qwen3moe / qwen35moe)
    std::string arch;
    bool     moe = false;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    float    expert_weights_scale = 0.0f;

    // Qwen4 (qwen4exp): hyper-connections keep hc parallel residual streams (0 = plain residual); each block's
    // input is a learned mix of the streams (replacing the RMSNorm) and its output is added back to every stream
    // with its own weight. The final mix replaces output_norm.
    uint32_t hc = 0;
    uint32_t hc_low_rank = 0;
    bool     gdn_sigmoid_gate = false; // DeltaNet output gate: sigmoid(z) instead of silu(z)
    // PLE n-gram hash embeddings (one layer): every token gathers ple_n_heads rows of a large shared table,
    // selected by hashes of the last 2..ngram tokens, and feeds them into the residual through a gated conv.
    int32_t  ple_layer = -1;
    uint32_t ple_ngram = 0, ple_heads_per_ngram = 0, ple_n_heads = 0, ple_conv_kernel = 0, ple_dim = 0;
    int32_t  ple_eos = -1;
    uint64_t ple_mult[8]{};
    uint64_t ple_head_off[32]{};
    uint64_t ple_head_vocab[32]{};
    // Qwen4 QSA: past top_k positions each full-attention layer attends only to the top_k / idx_kpool blocks of
    // idx_kpool positions a small indexer scores highest, plus the token's own unfinished block (0 = dense).
    uint32_t idx_kpool = 0, idx_n_head = 0, idx_head_dim = 0, idx_top_k = 0;
};

struct Qwen35RunConfig {
    uint32_t      max_context = 2048;
    uint32_t      threads = 0; // 0 = auto 4P+4E dynamic
    PowerProfile  power_profile = PowerProfile::Performance;
    bool          pin_pcores = true;
    IsaTier       max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
    bool          use_mtp = true;
    bool          speculate = false; // generation will speculate (Qwen4 loads its MTP head only then)
    uint32_t      mtp_draft_steps = 3;
    uint32_t      prefill_chunk = 512; // prompt tokens per prefill pass (bounds scratch memory)
    KvCacheType   kv_cache_type = KvCacheType::BF16; // q8_0 / q4_0 shrink the attention cache (CPU layers)
    uint32_t      moe_cache_mb = 0;    // 0 = Auto (MemoryGovernor); >0 overrides MoE expert cache budget in MiB
    uint32_t      moe_cache_slots = 0; // 0 = Auto from moe_cache_mb; >0 forces exact slot count (testing)
    bool          moe_spec_prefetch = false; // P2 look-ahead expert prefetch; opt-in (--moe-spec), measured net loss by default
    bool          moe_buffered_io = true;    // expert misses through the OS file cache (--moe-unbuffered to disable)
    bool          profile = false;
    vk::GpuMode   gpu_mode = vk::GpuMode::Auto;
    // Looped-depth adapter (Looped Qwen3.8-27B, see models/looped_adapter.hpp). Empty = stock model.
    std::wstring  loop_adapter;
    // LoRA adapters (PEFT folder / .safetensors, or llama.cpp GGUF LoRA), stacked, each with its scale.
    std::vector<LoraSpec> loras;
    uint32_t      loop_passes = 0;       // T; 0 = 3 when an adapter is given (the adapter authors' default)
    float         loop_cd_omega = -1.0f; // LoopCD-Hidden extrapolation; < 0 = 0.15 when T >= 2, 0 disables
    // Replacement MTP (NextN) head in HF safetensors layout (mtp.fc, mtp.layers.0.*, mtp.norm, mtp.pre_fc_norm_*),
    // e.g. the Looped Qwen3.8-27B authors' calibrated BF16 head (model-mtp.safetensors). Stored as Q8_0.
    std::wstring  mtp_head;
    bool          mtp_head_prenorm = true; // seed it with the pre-output-norm hidden state (the authors' convention)
    // Persistent prompt cache (--prompt-cache DIR): prompts that cost at least prompt_cache_min tokens of prefill
    // are saved there (KV + DeltaNet snapshots at each message start and one token before the end), and a later
    // prompt sharing a long enough prefix with a saved one resumes from it instead of recomputing, also after a
    // restart. Files beyond prompt_cache_mb are removed oldest first. Empty = off.
    std::wstring  prompt_cache_dir;
    // DFlash block-diffusion drafter (z-lab DFlash safetensors folder/file, or a GGUF of architecture "dflash",
    // DFlash2 included): drafts a whole block from the target's hidden states in one pass. Empty = off.
    std::wstring  dflash;
    uint32_t      dflash_block = 0; // rows per draft block incl. the anchor; 0 = 8 (capped at the trained size)
    uint32_t      prompt_cache_min = 256;
    uint64_t      prompt_cache_mb = 8192;
};

struct Qwen35TensorRef {
    GGMLType       type = GGMLType::F32;
    uint16_t       pack_type = P_IDENTITY;
    uint64_t       cols = 0;
    uint64_t       rows = 0;
    const uint8_t* ptr = nullptr;
    uint64_t       packed_off = 0;
    uint64_t       bytes = 0;
    uint32_t       layer = 0xFFFFFFFFu;
    bool           hadamard = false;
    bool           gdn_v_perm = false;
    bool           owned = false; // ptr is a private load-time copy: never rebound to the file mapping
    uint32_t       n_expert = 0;      // 3-D expert tensors: rows are per expert
    uint64_t       expert_stride = 0; // packed bytes per expert
};

struct Qwen35LayerWeights {
    bool is_recr = false;
    bool is_mtp = false;

    Qwen35TensorRef attn_norm;
    Qwen35TensorRef post_attention_norm;
    Qwen35TensorRef ffn_gate;
    Qwen35TensorRef ffn_up;
    Qwen35TensorRef ffn_down;

    // Gated DeltaNet
    Qwen35TensorRef attn_qkv;
    Qwen35TensorRef attn_gate;
    Qwen35TensorRef ssm_a;
    Qwen35TensorRef ssm_dt_bias;
    Qwen35TensorRef ssm_alpha;
    Qwen35TensorRef ssm_beta;
    Qwen35TensorRef ssm_conv1d;
    Qwen35TensorRef ssm_norm;
    Qwen35TensorRef ssm_out;

    // Full Attention / MTP Attention
    Qwen35TensorRef attn_q;
    Qwen35TensorRef attn_k;
    Qwen35TensorRef attn_v;
    Qwen35TensorRef attn_output;
    Qwen35TensorRef attn_q_norm;
    Qwen35TensorRef attn_k_norm;

    // MTP NextN
    Qwen35TensorRef nextn_enorm;
    Qwen35TensorRef nextn_hnorm;
    Qwen35TensorRef nextn_eh_proj;
    Qwen35TensorRef nextn_shared_head_norm;
    Qwen35TensorRef nextn_shared_head;
    Qwen35TensorRef nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up; // Qwen4 MTP output mixer

    // MoE FFN
    bool is_moe = false;
    Qwen35TensorRef ffn_gate_inp;       // F32 router [n_embd, n_expert]
    Qwen35TensorRef ffn_gate_exps;      // [n_embd, n_ff_exp, n_expert]
    Qwen35TensorRef ffn_up_exps;
    Qwen35TensorRef ffn_down_exps;      // [n_ff_exp, n_embd, n_expert]
    Qwen35TensorRef ffn_gate_inp_shexp; // [n_embd] shared expert sigmoid gate
    Qwen35TensorRef ffn_gate_shexp;     // [n_embd, n_ff_shexp]
    Qwen35TensorRef ffn_up_shexp;
    Qwen35TensorRef ffn_down_shexp;

    // Qwen4: merged projections (attn_qkv holds qkv then z rows; ssm_beta holds beta then alpha rows)
    bool qkvz_merged = false;
    bool ba_merged = false;
    // Hyper-connection mixers (attention and FFN): grouped norm [hc*E], down+inject [hc*E -> low_rank+hc], up [low_rank -> hc*E]
    Qwen35TensorRef hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    Qwen35TensorRef hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    // PLE (one layer)
    Qwen35TensorRef ple_key, ple_value, ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv;
    // QSA indexer (full-attention layers)
    Qwen35TensorRef idx_q, idx_k, idx_q_norm, idx_k_norm;
};

struct Qwen35GenStats {
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double ttft_ms = 0.0;
    uint32_t stop_reason = 0; // 0=max_tokens, 1=eos
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_verifications = 0;
    uint64_t spec_mtp_drafted = 0;
    uint64_t spec_dflash_drafted = 0;
    uint64_t spec_suffix_drafted = 0;
    uint64_t spec_model_drafted = 0;   // drafts from the --draft model
    size_t   reused_prompt_tokens = 0; // prompt prefix served from the previous request's state
    size_t   disk_cached_tokens = 0;   // of those, tokens loaded from the --prompt-cache folder
    bool     prompt_cache_saved = false; // this prompt was written to the --prompt-cache folder
};

struct Qwen35LoadStats {
    double   load_ms = 0.0;
    double   io_ms = 0.0;
    uint64_t bytes_read = 0;
    uint64_t hot_bytes = 0;
    uint64_t mapped_bytes = 0;
    uint64_t streamed_bytes = 0;
    uint32_t pinned_layers = 0;
    bool     used_ioring = false;
    bool     mtp_loaded = false;
    bool     moe_dense_pinned = false;
    uint32_t moe_cache_slots = 0;
    uint64_t moe_cache_bytes = 0;
    std::string active_mem_mode;
    std::string gpu_info = "off";
};

struct Qwen35Timing {
    double   prefill_ms = 0.0;
    double   decode_attn_ms = 0.0;
    double   decode_gdn_ms = 0.0;
    double   decode_ffn_ms = 0.0;
    double   decode_lm_head_ms = 0.0;
    double   decode_hadamard_ms = 0.0;
    double   decode_mtp_ms = 0.0;
    double   decode_stream_io_ms = 0.0;
    double   verify_ms = 0.0;        // verify_draft_tokens forward (excl. replay)
    double   verify_replay_ms = 0.0; // DeltaNet deferred-commit replay on partial accept
    double   verify_lm_ms = 0.0;     // batched LM head inside verify
    uint64_t verify_calls = 0;
    uint64_t verify_rows = 0;
    double   pin_layers_ms = 0.0;
    double   map_layers_ms = 0.0;
    uint64_t eval_page_faults = 0;
    uint64_t moe_hits = 0;
    uint64_t moe_misses = 0;
    uint64_t moe_spec_issued = 0;
    uint64_t moe_spec_hits = 0;
    double   moe_io_ms = 0.0;        // unhidden NVMe stall wait inside MoE cache
    double   moe_compute_ms = 0.0;
};

class Qwen35Model {
public:
    Qwen35Model();
    ~Qwen35Model();
    Qwen35Model(const Qwen35Model&) = delete;
    Qwen35Model& operator=(const Qwen35Model&) = delete;

    Result<void> load(const std::wstring& model_path, const Qwen35RunConfig& cfg = {});
    void shutdown();

    void reset_state();
    void reset_timing() { timing_ = Qwen35Timing{}; }

    // Speculative decoding with a small draft model of the same family (same tokenizer): the draft proposes a
    // few tokens, this model checks them in one batch and keeps the ones it would have produced itself, so the
    // output is unchanged. Not owned; pass nullptr to stop using it. Fails if the vocabularies differ.
    Result<void> set_draft_model(Qwen35Model* draft);
    bool has_draft_model() const { return draft_ != nullptr; }

    // Image input: the next generate() prompt carries image embeddings at these positions (the prompt holds the
    // image-pad token there, one per embedding). Image tokens get (time, row, column) rotary positions and the
    // text after an image continues from its largest one, as the Qwen3.5 multi-axis rotary scheme defines.
    struct ImageSpan {
        size_t pos = 0;            // first prompt position
        uint32_t gw = 0, gh = 0;   // embedding grid (columns x rows); n = gw * gh positions
        std::vector<float> embd;   // gw * gh * n_embd
        uint64_t hash = 0;         // identifies the image, so a later prompt with the same image reuses the cache
    };
    Result<void> set_images(std::vector<ImageSpan> spans);
    // The prompt as the cache records it: image positions carry ids derived from the image (see set_images), so a
    // different picture at the same place never matches a cached one.
    std::vector<int32_t> cache_view(const std::vector<int32_t>& prompt) const;
    static std::vector<int32_t> cache_view_of(const std::vector<ImageSpan>& images, const std::vector<int32_t>& prompt);
    bool supports_images() const { return cfg_.rope_sections[0] + cfg_.rope_sections[1] + cfg_.rope_sections[2] > 0; }
    bool cuda_active() const; // a CUDA decoder holds the model (KV and DeltaNet state live in VRAM)
    // Draft side: the greedy continuation (up to k tokens) of ctx. Keeps its own cache between calls and
    // rewinds it to the accepted tokens through a DeltaNet snapshot taken at the end of ctx.
    Result<std::vector<int32_t>> draft_propose(const std::vector<int32_t>& ctx, size_t k);

    // Saves the conversation state (the tokens processed so far, their KV cache and the DeltaNet states) so a
    // later load_state() + generate() with a prompt that starts with those tokens continues without
    // recomputing them. The file is tied to this model (shape and file size). Not available while a CUDA
    // decoder holds the state on the GPU. Returns the number of tokens saved / restored.
    Result<size_t> save_state(const std::wstring& path) const;
    Result<size_t> load_state(const std::wstring& path);
    const std::vector<int32_t>& state_tokens() const { return state_tokens_; }

    // Parallel sequences (several conversations generating at once). Each sequence has its own KV cache,
    // DeltaNet state, token history, checkpoint and images; sequence 0 uses the model's own buffers, others are
    // allocated on first use. select_seq makes one the current sequence, so prefill_prompt / generate / save work
    // on it as usual. decode_batch runs one new token of several sequences in a single pass (their matmuls
    // share one read of the weights) and returns each one's logits. CPU only (no CUDA whole-model decode, no
    // looped adapter).
    Result<void> select_seq(size_t i);
    size_t current_seq() const { return cur_seq_; }
    const std::vector<int32_t>& seq_tokens(size_t i) const;
    bool seq_tokens_valid(size_t i) const;
    void invalidate_seq(size_t i);
    bool can_batch() const { return loaded_ && !cuda_active() && !loop_; }
    bool seq_allocated(size_t i) const { return i == 0 || i == cur_seq_ || (i < seqs_.size() && seqs_[i].k); }
    // Prompt tokens sequence i could keep for `ids` (see reusable_prefix).
    size_t seq_reusable(size_t i, const std::vector<int32_t>& ids) const;
    // Reads `ids` into the current sequence (keeping what it can, like generate), without sampling; logits() then
    // holds the last position's logits. Returns the number of tokens kept from before.
    Result<size_t> prefill(const std::vector<int32_t>& ids);
    // Embedding of `ids`: the final hidden states (after the output norm), averaged over the tokens (or the last
    // token's), L2-normalized. Uses the current sequence, which is empty afterwards.
    Result<std::vector<float>> embed(const std::vector<int32_t>& ids, bool last_token);
    // One token appended to the current sequence through the regular decode path; logits() then holds its logits.
    Result<void> decode_step(int32_t tok);
    // The sampler set-up generate() does (DRY breakers, grammar token tables, end-of-generation tokens).
    void prepare_sampling(SamplerParams& sp) const;
    // logits: [seqs.size(), vocab]. Appends each token to its sequence's history.
    Result<void> decode_batch(const std::vector<size_t>& seqs, const std::vector<int32_t>& tokens, std::vector<float>& logits);
    uint64_t seq_bytes() const { return uint64_t(n_kv_layers_) * (k_layer_bytes_ + kv_layer_bytes_) + uint64_t(n_recr_layers_) * (recr_s_layer_elems_ + recr_conv_layer_elems_) * sizeof(float); }
    // The same state as an in-memory blob (the file format), for keeping several conversations at hand.
    // allow_images: keep conversations that contain images (their tokens carry per-image ids). Only for blobs that
    // stay in this process; files refuse them, as the pictures themselves are not saved.
    Result<std::string> serialize_state(bool allow_images = false) const;
    Result<size_t> deserialize_state(std::string_view blob, bool allow_images = false);
    size_t state_checkpoint() const { return ckpt_pos_; }
    bool is_hybrid() const { return n_recr_layers_ > 0; }
    // How many tokens of `prompt` the current state (or a stored one) would serve without recomputing them.
    size_t reusable_prefix(const std::vector<int32_t>& prompt) const;
    static size_t reusable_prefix(const std::vector<int32_t>& cached, size_t ckpt_pos, bool hybrid,
                                  const std::vector<int32_t>& prompt);

    // Evaluates [n_tokens] starting at trunk position pos0.
    // Populates logits() (if compute_logits == true) and saves last_hidden_state (and optionally all hidden states if capture_h).
    Result<void> eval_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                             bool compute_logits = true, std::vector<float>* capture_h = nullptr);

    // Lossless verify helper with O(0)-copy / deferred-commit DeltaNet state swap & <2ms replay.
    // Returns committed_count in [1..n_tokens] and matching greedy argmax tokens up to mismatch.
    Result<void> verify_draft_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                     size_t& out_accepted, std::vector<int32_t>& out_tokens,
                                     std::vector<float>* out_h_accepted = nullptr);

    Result<Qwen35GenStats> generate_greedy(const std::vector<int32_t>& prompt_ids,
                                           size_t max_new_tokens,
                                           bool speculate = false,
                                           const std::function<void(int32_t)>& on_token = nullptr);

    // Sampled generation (temperature/top-k/top-p/min-p, position-keyed RNG). Speculation stays
    // lossless: verify accepts a draft only if it equals the token this sampler picks at that position.
    Result<Qwen35GenStats> generate(const std::vector<int32_t>& prompt_ids,
                                    size_t max_new_tokens,
                                    bool speculate,
                                    const SamplerParams& sampling,
                                    const std::function<void(int32_t)>& on_token = nullptr);

    // Ends the current generate() after the token being reported (call from the on_token callback).
    void request_stop() { stop_requested_ = true; }

    // Gives up to `bytes` of MoE expert-cache memory back to Windows (coldest experts first). Outputs are
    // unaffected; later misses are re-read. Returns bytes released.
    uint64_t release_moe_cache(uint64_t bytes) { return moe_cache_.shrink(bytes); }
    uint64_t moe_cache_bytes() const { return moe_cache_.enabled() ? moe_cache_.live_bytes() : 0; }

    const float* logits() const;
    const std::vector<float>& last_hidden() const { return last_h_; }
    uint32_t sample_greedy() const;

    const Qwen35Config&    config() const { return cfg_; }
    const Qwen35RunConfig& run_config() const { return run_cfg_; }
    uint64_t cuda_dispatch_count() const;
    uint64_t cuda_cached_weight_bytes() const;
    const Qwen35LoadStats& load_stats() const { return load_stats_; }
    const Qwen35Timing&    timing() const { return timing_; }
    const Tokenizer&       tokenizer() const { return tokenizer_; }
    uint32_t               loop_passes() const { return loop_T_; }
    float                  loop_cd_omega() const { return loop_omega_; }
    ComputePool&           pool() { return pool_; }
    const JitKernels&      jit() const { return jit_; }
    const MemoryGovernor&  governor() const { return gov_; }
    bool                   dflash_usable() const; // a DFlash drafter is loaded and this model can use it

private:
    enum class LayerResidency : uint8_t {
        PinnedHot = 0,
        MappedFile = 1,
        StreamedIoRing = 2,
    };

    struct StreamGroupInfo {
        uint64_t file_off = 0;
        uint64_t bytes = 0;
        uint64_t aligned_off = 0;
        uint32_t aligned_bytes = 0;
        LayerResidency residency = LayerResidency::PinnedHot;
    };

    Qwen35Config cfg_{};
    Qwen35RunConfig run_cfg_{};
    Qwen35LoadStats load_stats_{};
    Qwen35Timing timing_{};
    CpuFeatures cpu_{};

    MemoryGovernor gov_;
    IoEngine io_;
    int io_fd_ = -1;
    int moe_fd_ = -1; // expert-miss reads (buffered by default, see moe_buffered_io)
    JitCodeArena jit_arena_;
    JitKernels jit_;
    ComputePool pool_;
    Tokenizer tokenizer_;

    // Memory Arenas & optional zero-commit read-only file mapping
    Arena hot_weights_arena_;
    Arena kv_arena_;
    Arena state_arena_;
    Arena state_work_arena_;
    Arena stream_slab_[2]{};
    Arena tied_head_arena_;      // RowPanel8 copy of token_embd used as LM head when output.weight is tied
    Arena moe_dense_arena_;      // Pinned non-expert trunk weights when MoE experts live in MoECache
    Arena moe_cache_arena_;      // Frequency-protected unbuffered DMA MoE expert cache + staging slots
    size_t stream_slab_bytes_ = 0;
    void* file_h_ = nullptr;
    void* map_h_ = nullptr;
    const uint8_t* map_base_ = nullptr;
    uint64_t map_size_ = 0;

    std::wstring packed_path_;
    PackedFile packed_meta_;

    Qwen35TensorRef token_embd_;
    Qwen35TensorRef output_norm_;
    Qwen35TensorRef output_hc_norm_, output_hc_down_, output_hc_up_; // Qwen4 final stream mix (replaces output_norm)
    Qwen35TensorRef ple_table_;                                       // per_layer_token_embd (read row by row)
    std::vector<float> ple_conv_w_;                                   // [channel][kernel] F32 copy of ple_conv1d
    Qwen35TensorRef output_w_;
    std::vector<Qwen35LayerWeights> layers_;
    std::vector<StreamGroupInfo> layer_groups_; // index = 0..n_layer_all-1 corresponding to blk.0..blk.N-1
    mutable std::vector<uint8_t> mapped_prefetched_;
    std::vector<uint8_t> hot_global_buf_;       // small global tensors if needed

    // Hadamard sign vectors indexed by width (e.g. 5120, 6144, 17408)
    std::unordered_map<uint32_t, std::vector<float>> hdmd_signs_;

    // Compact KV cache (16 trunk full-attn layers + optional 1 MTP layer)
    std::vector<int32_t> layer_kv_idx_;
    uint32_t n_kv_layers_ = 0;
    KvCacheType kv_type_ = KvCacheType::BF16;
    size_t kv_row_bytes_ = 0;   // one cached row (head_dim values) in kv_type_
    size_t kv_layer_bytes_ = 0; // one V layer: n_head_kv x max_context rows
    // One K layer: the n_head_kv heads, plus (QSA) one more "head" whose row at position p holds the indexer's raw key
    // of p in its first half and, at the first position of each finished block, the block's pooled key in the second.
    size_t k_layer_bytes_ = 0;
    size_t k_heads_store_ = 0;
    uint8_t* k_cache_ = nullptr;
    uint8_t* v_cache_ = nullptr;
    std::vector<uint16_t> kv_deq_k_, kv_deq_v_; // quantized cache read back as BF16 for long prefill batches

    // DeltaNet states: 48 linear layers
    std::vector<int32_t> layer_recr_idx_;
    uint32_t n_recr_layers_ = 0;
    size_t recr_s_layer_elems_ = 0;   // dt_rank * d_state * d_state
    size_t recr_conv_layer_elems_ = 0; // (conv_kernel - 1) * conv_channels
    float* recr_s_curr_ = nullptr;
    float* recr_s_work_ = nullptr;
    float* recr_conv_ = nullptr;
    // DeltaNet checkpoint: the recurrent state after the first ckpt_pos_ tokens of state_tokens_ (0 = none).
    // Recorded just before the prompt's last <|im_start|>, because chat templates re-render the previous
    // assistant turn differently (the empty <think></think> is dropped), so the next prompt only matches the
    // cached sequence up to there. Without it a hybrid model re-reads the whole conversation every turn.
    std::vector<float> ckpt_s_, ckpt_conv_;
    size_t ckpt_pos_ = 0;
    bool recr_on_cpu() const;
    // Second snapshot, used when this model drafts for a bigger one: the state at the end of the last context.
    std::vector<float> spec_s_, spec_conv_;
    size_t spec_pos_ = 0;
    // Persistent prompt cache (Qwen35RunConfig::prompt_cache_dir).
    struct PcSnap { size_t pos; std::vector<float> s, conv; };
    std::vector<PcSnap> pc_snaps_;
    bool synth_mtp_ = false;         // the MTP layer comes only from --mtp-head (the model file has none)   // DeltaNet snapshots taken during the current prefill
    size_t pc_loaded_ = 0;           // tokens the last prefill_prompt loaded from disk
    bool pc_saved_ = false;          // the last prefill_prompt wrote a cache file
    bool pc_usable(const std::vector<int32_t>& prompt) const;
    size_t pc_try_load(const std::vector<int32_t>& prompt, size_t mem_reuse);
    void pc_save(const std::vector<int32_t>& prompt);
    std::vector<ImageSpan> images_;  // images in the current prompt (see set_images)
    struct SeqSlot {
        uint8_t* k = nullptr;
        uint8_t* v = nullptr;
        float* s = nullptr;
        float* conv = nullptr;
        std::vector<uint8_t> kv_mem; // storage of sequences >= 1
        std::vector<float> st_mem;
        std::vector<int32_t> tokens;
        bool tokens_valid = false;
        std::vector<float> ckpt_s, ckpt_conv;
        size_t ckpt_pos = 0;
        std::vector<ImageSpan> images;
    };
    std::vector<SeqSlot> seqs_; // empty until a second sequence is used; seqs_[cur_seq_] is stale (live in members)
    size_t cur_seq_ = 0;
    struct RowSeq { // decode_batch: where row t's sequence keeps its state
        uint8_t* k;
        uint8_t* v;
        float* s;
        float* conv;
        uint32_t pos;
        const std::vector<ImageSpan>* images;
    };
    std::vector<RowSeq> rows_;
    bool multi_ = false; // the layers run rows of different sequences (decode_batch)
    static bool rope_position_in(const std::vector<ImageSpan>& images, size_t slot, uint32_t& t, uint32_t& h, uint32_t& w);
    int32_t image_pad_id_ = -1;      // <|image_pad|>
    // Rotary position(s) of cache slot `slot`: false = text (one position in t), true = image (t, h, w).
    bool rope_position(size_t slot, uint32_t& t, uint32_t& h, uint32_t& w) const;
    Qwen35Model* draft_ = nullptr;
    size_t draft_k_ = 4; // adapts to the acceptance rate
    // Makes the cache hold exactly `ids` (reusing what it can) and computes the last token's logits.
    Result<size_t> prefill_prompt(const std::vector<int32_t>& ids, bool use_mtp_spec, std::vector<float>* prompt_hs);
    std::vector<float> mtp_k_cache_; // optional or stored in k_cache_[16] directly!
    uint32_t mtp_kv_pos_ = 0;

    // Preallocated scratch buffers (zero heap churn during inference)
    Q8ActBatch q8_act_;
    Q8ActBatch q8_aux_;           // primal-space activations when the main batch is Hadamard-rotated
    std::vector<float> hidden_;
    std::vector<float> residual_;
    std::vector<float> norm_buf_;
    std::vector<float> q_full_buf_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> gate_buf_;
    std::vector<float> attn_out_buf_;
    std::vector<float> ffn_buf_;
    std::vector<float> logits_buf_;
    std::vector<float> last_h_;
    std::vector<float> mtp_h_;
    std::vector<float> mtp_e_;
    std::vector<float> mtp_concat_;
    // DeltaNet layer scratch
    std::vector<float> gdn_qkv_mixed_;
    std::vector<float> gdn_z_;
    std::vector<float> gdn_alpha_;
    std::vector<float> gdn_beta_;
    std::vector<float> gdn_gate_;
    std::vector<float> gdn_conv_out_;
    std::vector<float> gdn_out_;
    std::vector<float> gdn_qkvz_tmp_, gdn_ba_tmp_; // merged Qwen4 projections before the split
    // MoE scratch
    std::vector<float>   moe_logits_;
    std::vector<int32_t> moe_sel_;
    std::vector<float>   moe_w_;
    std::vector<float>   moe_x_, moe_g_, moe_u_, moe_y_, moe_sub_u_, moe_shexp_g_, moe_shexp_y_;
    std::vector<int32_t> moe_tok_;
    Q8ActBatch           moe_act_;
    Q8ActBatch           moe_norm_q8_;
    Q8ActBatch           moe_down_q8_;
    std::vector<Q8ActBatch> moe_acts_;      // per routed-expert Gate/Up activation batches (M > 1)
    std::vector<Q8ActBatch> moe_down_acts_; // per routed-expert Down activation batches

    MoEExpertCache moe_cache_;
    bool moe_gpu_acc_active_ = false;
    bool moe_cpu_res_active_ = false;
    // Elastic expert cache: between tokens, if Windows is low on available RAM, give cache memory back.
    void maybe_shrink_moe_cache();
    uint64_t moe_shrink_last_qpc_ = 0;
    uint64_t moe_released_bytes_ = 0;

    std::vector<float> moe_spec_norm_;
    // Replay buffers during deferred-commit verification
    std::vector<float> replay_conv_backup_;
    std::vector<float> replay_qkv_;
    std::vector<float> replay_g_;
    std::vector<float> replay_beta_;

    bool loaded_ = false;
    bool uses_kq_ = false;
    int  act_mode_ = 0;                 // prepare_act_kq mode: 0 Q8_0, 1 Q8_0+Q8_K, 2 Q8_K only              // model has Q4_K/Q5_K/Q6_K weights -> also build Q8_K activations
    Sampler* active_sampler_ = nullptr; // set for the duration of generate(); nullptr = greedy
    std::atomic<bool> stop_requested_{false}; // set from other threads (Ctrl+C, server stop)
    bool in_generate_ = false;
    bool state_tokens_valid_ = false;
    std::vector<int32_t> state_tokens_; // tokens whose effects are in the KV cache / DeltaNet state       // set by request_stop() (e.g. from on_token) to end generate() early
    std::unique_ptr<vk::GpuVkBackend> gpu_;
    std::unique_ptr<cuda::CudaDenseDecoder> cuda_dec_; std::unique_ptr<cuda::CudaQwen35Decoder> cuda_q35_dec_;
    uint32_t gpu_prefix_layers_ = 0;
    std::vector<float> dec_rope_inv_;
    mutable bool gpu_logits_dirty_ = false;
    uint32_t gpu_logits_row_ = 0;
    uint32_t gpu_argmax_ = 0;
    bool gpu_argmax_valid_ = false;
    bool gpu_init_attempted_ = false;
    uint32_t pick_token(const float* logits, uint64_t pos);

    Result<void> lookup_embeddings(const int32_t* tokens, size_t n_tokens, float* out_embd);
    const float* signs_for(size_t width) const;
    Result<void> ensure_stream_layer_loaded(uint32_t layer_idx, int slab_idx, const uint8_t*& out_base);
    void rebind_layer_pointers(uint32_t layer_idx, const uint8_t* group_base, uint64_t group_off);
    void prefetch_mapped_layer(uint32_t layer_idx) const;

    // Core block runners
    void run_gdn_layer(uint32_t il, size_t M, bool deferred_verify, const float* saved_conv,
                       float* out_replay_qkv, float* out_replay_g, float* out_replay_beta);
    void run_full_attn_layer(uint32_t il, size_t M, uint32_t pos0, bool kv_only = false);
    Result<void> run_trunk(size_t n_tokens, uint32_t pos0, bool deferred, bool prof, uint64_t qpf);
    Result<void> run_ffn_layer(uint32_t il, size_t M);
    Result<void> run_moe_ffn(uint32_t il, size_t M, bool norm_on_gpu = false);
    Result<void> eval_moe_cuda_chunk(const float* embd, uint32_t m, uint32_t pos0,
                                     bool compute_logits, bool all_token_logits,
                                     float* logits_out, uint32_t* argmax_out,
                                     bool prof, uint64_t qpf, uint32_t pf0);
    Result<void> init_moe_runtime(const Qwen35RunConfig& cfg, uint64_t reserved_hot_bytes);
    void         moe_spec_prefetch_next(uint32_t next_il);
    void run_lm_head(const Qwen35TensorRef& head_w, const float* hidden_vec, float* out_logits);

    // Looped-depth adapter state (T core passes, each with its own KV / DeltaNet slots)
    std::unique_ptr<LoopAdapter> loop_;
    LoraSet lora_;                                // user LoRAs (empty layers = none)
    const LoraLayer* cur_ulora_ = nullptr;        // user LoRA of the layer being run
    void set_layer_lora(uint32_t il) {
        cur_ulora_ = (il < lora_.layers.size() && lora_.layers[il].any()) ? &lora_.layers[il] : nullptr;
    }
    uint32_t loop_T_ = 1;
    float loop_omega_ = 0.0f;
    std::vector<int32_t> loop_kv_idx_, loop_recr_idx_; // [pass * n_layer_all + il] for pass >= 1
    uint32_t cur_pass_ = 0;
    void native_loop_norm(size_t n_tokens); // output_norm over hidden_ between native loop passes
    // Final norm of n rows (in -> out): output_norm, or a copy when the trunk already ends in the hc head mix.
    void final_norm(const float* in, float* out, size_t n);

    // Hyper-connections (Qwen4)
    std::vector<float> hc_res_;      // [M, hc, E] residual streams
    std::vector<float> hc_xn_;       // [M, hc*E] normed streams
    std::vector<float> hc_lo_;       // [M, low_rank + hc]
    std::vector<float> hc_loc_;      // [M, low_rank] silu(lo / hc)
    std::vector<float> hc_gate_;     // [M, hc*E]
    std::vector<float> hc_inject_;   // [M, hc]
    Q8ActBatch hc_act_;
    bool pre_normed_ = false;        // layers take norm_buf_ as their (already mixed) input and skip their own norm
    // Mixes the streams in hc_res_ into norm_buf_ (and the per-stream output weights into hc_inject_ if inject).
    void hc_mix(size_t M, const Qwen35TensorRef& w_norm, const Qwen35TensorRef& w_down, const Qwen35TensorRef& w_up, bool inject);
    // hc_res_[t, s] += hidden_[t] * 2*sigmoid(hc_inject_[t, s])
    void hc_combine(size_t M);
    Result<void> run_trunk_hc(size_t n_tokens, uint32_t pos0, bool deferred, bool prof, uint64_t qpf);
    // Width of the hidden state the MTP head reads: n_embd, or hc * n_embd (Qwen4: the residual streams).
    size_t mtp_hd() const { return cfg_.hc ? size_t(cfg_.hc) * cfg_.n_embd : cfg_.n_embd; }
    // After a partly accepted verify: the PLE history as if only the first k tokens had been evaluated.
    void ple_commit_prefix(size_t k);
    // PLE: adds the n-gram embedding branch to hc_res_ (layer il); tokens = the M tokens being evaluated.
    Result<void> run_ple(uint32_t il, size_t M);
    const int32_t* cur_tokens_ = nullptr; // tokens of the current eval (PLE hashes them)
    size_t ple_state_off_ = 0;            // offset of the PLE history inside the PLE layer's conv-state slot
    std::vector<float> ple_emb_, ple_key_, ple_val_, ple_q_, ple_gated_, ple_pad_;
    std::vector<int32_t> ple_rows_;
    Q8ActBatch ple_act_;
    Q8ActBatch idx_act_;
    std::vector<float> idx_k_buf_, idx_q_buf_, idx_pool_f32_;
    std::vector<int32_t> qsa_cells_;
    std::vector<uint32_t> qsa_ncells_;
    const LoopLayerAdapter* cur_lada_ = nullptr; // adapter for the layer being run (null = stock layer)
    bool cur_gated_ = false;
    uint32_t cur_pidx_ = 0, cur_ridx_ = 0;
    std::vector<float> loop_anchor_, loop_prev_, loop_prev2_, ffn_gate_buf_;
    // Replacement MTP head storage + seeding convention
    std::vector<std::vector<uint8_t>> mtp_head_store_;
    std::vector<std::vector<uint8_t>> hc_store_; // private copies of the Qwen4 output mixer
    bool mtp_prenorm_ = false;          // MTP seed = pre-output-norm hidden (true) or post-norm (false)
    std::vector<float> mtp_seed_h_;     // hidden state that seeds the next MTP draft (last evaluated row)
    Result<void> load_mtp_head(const std::wstring& path);
    // DFlash drafter (models/qwen35_dflash.inc). dflash_capture_: run_trunk copies the tapped layers' outputs
    // of every evaluated row into dflash_taps_ ([rows][taps][n_embd]).
    struct DFlash;
    std::shared_ptr<DFlash> dflash_;
    bool dflash_capture_ = false;
    std::vector<float> dflash_taps_;
    Result<void> load_dflash(const std::wstring& path, uint32_t block);
    void dflash_begin(const std::vector<int32_t>& prompt, size_t reuse);
    Result<void> dflash_feed(const int32_t* toks, size_t n, uint32_t pos0, bool defer = false);
    Result<void> dflash_flush();
    Result<void> dflash_project(const float* taps, const int32_t* toks, size_t n, uint32_t pos0);
    Result<void> dflash_propose(int32_t anchor, uint32_t pos, size_t max_d, std::vector<int32_t>& out);
    void dflash_tap(uint32_t il, size_t n_tokens);
    void dflash_report(uint64_t verifications, uint64_t accepted) const;
    void dflash_note(size_t drafted, size_t accepted);
    int32_t kv_slot(uint32_t il) const {
        return cur_pass_ == 0 ? layer_kv_idx_[il] : loop_kv_idx_[size_t(cur_pass_) * cfg_.n_layer_all + il];
    }
    int32_t recr_slot(uint32_t il) const {
        return cur_pass_ == 0 ? layer_recr_idx_[il] : loop_recr_idx_[size_t(cur_pass_) * cfg_.n_layer_all + il];
    }
    void loop_lora(LoopLoraTarget t, const float* x, size_t xs, float* y, size_t ys, size_t M) {
        if (cur_lada_) loop_->lora_add(pool_, cur_lada_->lora[size_t(t)], x, xs, y, ys, M, cur_gated_, cur_pidx_, cur_ridx_);
        if (cur_ulora_) lora_apply(pool_, cur_ulora_->w[size_t(t)], x, xs, y, ys, M);
    }
    bool loop_has(LoopLoraTarget t) const {
        return (cur_lada_ && cur_lada_->lora[size_t(t)].present()) || (cur_ulora_ && cur_ulora_->w[size_t(t)].present());
    }
    bool any_lora() const { return cur_lada_ || cur_ulora_; }

    // MTP NextN runners (blk.64)
    Result<void> mtp_catchup_and_step(const int32_t* tokens, const float* h_ptr, size_t n_catchup,
                                      uint32_t start_pos, bool produce_logits);
};

} // namespace winfer
