#include "core/types.hpp"
#include "core/grammar.hpp"
#include "core/gguf.hpp"
#include "core/safetensors.hpp"
#include "core/packed_format.hpp"
#include "core/sha256.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "memory_gov/memory_gov.hpp"
#include "models/inkling2.hpp"
#include "models/qwen3.hpp"
#include "models/qwen35.hpp"
#include "app/chat_cli.hpp"
#include "app/model_store.hpp"
#include "app/server.hpp"
#include "tokenizer/tokenizer.hpp"
#include "win32_io/io_engine.hpp"
#include "gpu_cuda/cuda_backend.hpp"
#include "gpu_vk/vk_backend.hpp"

#include "platform/os.hpp"
#ifdef _WIN32
#include <shellapi.h>
#endif
#include <immintrin.h>
#include <xbyak.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace winfer;

namespace {

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string wide_to_utf8(std::wstring_view w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

int cmd_probe() {
    auto cpu = probe_cpu_features();
    auto topo = probe_cpu_topology();
    std::printf("CPU       : %s (%s)\n", cpu.brand.c_str(), cpu.vendor.c_str());
    std::printf("ISA tier  : %s (AVX2=%d FMA=%d F16C=%d AVX-VNNI=%d VNNI-INT8=%d AVX-512=%d WAITPKG=%d)\n",
                isa_tier_name(cpu.best_tier), cpu.avx2, cpu.fma, cpu.f16c, cpu.avx_vnni,
                cpu.avx_vnni_int8, cpu.avx512_f, cpu.waitpkg);
    std::printf("Topology  : %u P-cores, %u E-cores, %u logical CPUs\n",
                topo.p_core_count, topo.e_core_count, topo.total_logical);

    MemoryGovernor gov;
    auto snap_r = gov.init();
    if (!snap_r) {
        std::fprintf(stderr, "MemoryGovernor probe failed: %s\n", snap_r.error().message.c_str());
        return 1;
    }
    const auto& s = *snap_r;
    std::printf("RAM       : total %.2f GiB | avail %.2f GiB | headroom H_ram %.2f GiB | budget B_ram %.2f GiB\n",
                s.total_phys / (1024.0 * 1024 * 1024),
                s.avail_phys / (1024.0 * 1024 * 1024),
                s.headroom_ram / (1024.0 * 1024 * 1024),
                s.budget_ram / (1024.0 * 1024 * 1024));
    std::printf("Commit    : %.2f GiB / %.2f GiB | LargePages priv=%d (min=%zu KiB)\n",
                s.commit_total / (1024.0 * 1024 * 1024),
                s.commit_limit / (1024.0 * 1024 * 1024),
                s.large_page_privilege ? 1 : 0, s.large_page_min / 1024);
    if (s.has_dxgi_gpu) {
        std::printf("DXGI GPU  : %s | dedicated %.2f GiB | budget %.2f GiB | usable B_vram %.2f GiB\n",
                    wide_to_utf8(s.gpu_name).c_str(),
                    s.dedicated_vram / (1024.0 * 1024 * 1024),
                    s.dxgi_budget / (1024.0 * 1024 * 1024),
                    s.budget_vram / (1024.0 * 1024 * 1024));
    }

    {
        cuda::CudaBackend cb;
        if (auto cr = cb.init(); cr) {
            std::printf("CUDA GPU  : %s\n", cb.describe().c_str());
        } else {
            std::printf("CUDA GPU  : unavailable (%s)\n", cr.error().message.c_str());
        }
    }

    vk::GpuVkBackend vkb;
    vkb.set_mode(vk::GpuMode::Vk); // report the Vulkan device itself (Auto would hand an NVIDIA GPU to CUDA)
    if (vkb.init()) {
        const auto& vi = vkb.info();
        std::printf("Vulkan GPU: %s (vendor=0x%04x, dev=0x%04x, api=%u.%u.%u, discrete=%d, uma=%d, vram=%llu MiB, max_ssbo=%llu MiB)\n",
                    vi.device_name.c_str(), vi.vendor_id, vi.device_id,
                    (vi.api_version >> 22) & 0x3FFu, (vi.api_version >> 12) & 0x3FFu, vi.api_version & 0xFFFu,
                    vi.is_discrete ? 1 : 0, vi.is_uma ? 1 : 0,
                    static_cast<unsigned long long>(vi.device_local_mb),
                    static_cast<unsigned long long>(vi.max_storage_mb));
    } else {
        std::printf("Vulkan GPU: unavailable\n");
    }

    IoEngine io;
    io.init();
    auto ic = io.capabilities();
    std::printf("IoRing    : available=%d (ver=%u, max_sq=%u, max_cq=%u, write=%d, flush=%d)\n",
                ic.ioring_available, ic.max_version, ic.max_sq, ic.max_cq,
                ic.ioring_write_supported, ic.ioring_flush_supported);
    return 0;
}

int cmd_inspect(const std::wstring& path) {
    if (path.ends_with(L".packed")) {
        auto pf = PackedFile::open(path);
        if (!pf) { std::fprintf(stderr, "Error: %s\n", pf.error().message.c_str()); return 1; }
        std::printf("Packed    : %s\n", wide_to_utf8(path).c_str());
        std::printf("FileSize  : %llu bytes (src: %llu bytes, inplace=%d)\n",
                    pf->footer.file_bytes, pf->footer.src_file_bytes,
                    (pf->footer.flags & WPK_FLAG_INPLACE) ? 1 : 0);
        std::printf("Groups    : %u | Tensors: %u\n", pf->footer.n_groups, pf->footer.n_tensors);
        Sha256Digest d{};
        std::memcpy(d.data(), pf->footer.source_sha256, 32);
        std::printf("SrcSHA256 : %s\n", sha256_hex(d).c_str());
        return 0;
    }
    if (path.ends_with(L".safetensors")) {
        auto sf = SafetensorsFile::open(path);
        if (!sf) { std::fprintf(stderr, "Error: %s\n", sf.error().message.c_str()); return 1; }
        std::printf("Safetensors: %zu tensors, %llu bytes\n", sf->tensors.size(), sf->file_bytes);
        return 0;
    }
    auto gf = GGUFFile::open(path);
    if (!gf) { std::fprintf(stderr, "Error: %s\n", gf.error().message.c_str()); return 1; }
    auto arch = gf->get_str("general.architecture").value_or("unknown");
    auto name = gf->get_str("general.name").value_or("unknown");
    std::printf("GGUF v%u   : arch=%s | name=%s | tensors=%llu | kv=%llu | data_off=%llu | size=%llu\n",
                gf->version, arch.c_str(), name.c_str(), (unsigned long long)gf->tensor_count, (unsigned long long)gf->kv_count,
                (unsigned long long)gf->data_offset, (unsigned long long)gf->file_bytes);
    if (auto bs = gf->get_u64("prism.hadamard.block_size")) {
        std::printf("Hadamard  : block_size=%llu\n", (unsigned long long)*bs);
    }
    return 0;
}

int cmd_pack(int argc, char** argv) {
    bool inplace = false;
    std::vector<std::string> pos;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--inplace") inplace = true;
        else pos.push_back(a);
    }
    if (pos.empty()) {
        std::fprintf(stderr, "Usage: ramyainfer pack [--inplace] <model.gguf> [out.packed]\n");
        return 1;
    }
    std::wstring src = utf8_to_wide(pos[0]);
    std::wstring dst;
    if (pos.size() >= 2) {
        dst = utf8_to_wide(pos[1]);
    } else {
        dst = default_packed_path(src);
    }
    auto r = inplace ? pack_gguf_inplace(src, dst) : pack_gguf_sidecar(src, dst);
    if (!r) {
        std::fprintf(stderr, "Pack failed: %s\n", r.error().message.c_str());
        return 1;
    }
    std::printf("Packed OK : %s -> %s\n", wide_to_utf8(src).c_str(), wide_to_utf8(dst).c_str());
    std::printf("Stats     : src=%llu B | packed=%llu B | written=%llu B | groups=%u | tensors=%u | sha256=%s\n",
                (unsigned long long)r->src_bytes, (unsigned long long)r->packed_bytes, (unsigned long long)r->bytes_written, r->n_groups, r->n_tensors,
                sha256_hex(r->source_sha256).c_str());
    return 0;
}

int cmd_unpack(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: ramyainfer unpack <model.packed> <out.gguf>\n");
        return 1;
    }
    std::wstring src = utf8_to_wide(argv[2]);
    std::wstring dst = utf8_to_wide(argv[3]);
    auto r = unpack_to_gguf(src, dst);
    if (!r) {
        std::fprintf(stderr, "Unpack failed: %s\n", r.error().message.c_str());
        return 1;
    }
    std::printf("Unpack OK : %s (%llu bytes, sha256=%s)\n",
                wide_to_utf8(dst).c_str(), r->src_bytes, sha256_hex(r->source_sha256).c_str());
    return 0;
}

int cmd_bench_io(const std::wstring& path) {
    IoEngine io;
    if (auto r = io.init(); !r) {
        std::fprintf(stderr, "IoEngine init failed: %s\n", r.error().message.c_str());
        return 1;
    }
    auto prof = io.tune_queue_depth(path);
    if (!prof) {
        std::fprintf(stderr, "IO tune failed: %s\n", prof.error().message.c_str());
        return 1;
    }
    std::printf("IoRing    : %s\n", io.capabilities().ioring_available ? "active" : "overlapped-fallback");
    std::printf("128 KiB   : best QD=%u | peak=%.2f GB/s\n", prof->qd_128k, prof->gbps_128k);
    std::printf("  1 MiB   : best QD=%u | peak=%.2f GB/s\n", prof->qd_1m,   prof->gbps_1m);
    std::printf("  4 MiB   : best QD=%u | peak=%.2f GB/s\n", prof->qd_4m,   prof->gbps_4m);
    return 0;
}

double now_ms() {
    static uint64_t freq = []() {
        LARGE_INTEGER li{};
        QueryPerformanceFrequency(&li);
        return static_cast<uint64_t>(li.QuadPart);
    }();
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return static_cast<double>(li.QuadPart) * 1000.0 / static_cast<double>(freq);
}

IsaTier parse_isa_flag(std::string_view s) {
    if (s == "avx2" || s == "AVX2") return IsaTier::AVX2_FMA_F16C;
    if (s == "avx_vnni" || s == "vnni" || s == "AVX_VNNI") return IsaTier::AVX_VNNI;
    if (s == "scalar") return IsaTier::Scalar;
    return IsaTier::AVX10_2;
}

Qwen35MemMode parse_mem_mode_flag(std::string_view s) {
    if (s == "ram")    return Qwen35MemMode::RamOnly;
    if (s == "hybrid") return Qwen35MemMode::HybridMap;
    if (s == "stream") return Qwen35MemMode::StreamIoRing;
    return Qwen35MemMode::Auto;
}

vk::GpuMode parse_gpu_flag(std::string_view s) {
    vk::GpuMode m = vk::GpuMode::Auto;
    if (!vk::parse_gpu_mode(s, m)) {
        std::fprintf(stderr, "Unknown --gpu mode '%.*s' (expected auto|cuda|vk|off), using auto\n",
                     static_cast<int>(s.size()), s.data());
        return vk::GpuMode::Auto;
    }
    return m;
}

std::string detect_model_arch(const std::wstring& path) {
    if (path.ends_with(L".packed")) {
        auto pf = PackedFile::open(path);
        if (pf) {
            auto gf = GGUFFile::open(path, pf->footer.hdr_copy_off);
            if (gf) return gf->get_str("general.architecture").value_or("qwen3");
        }
        return "qwen3";
    }
    auto gf = GGUFFile::open(path);
    if (gf) return gf->get_str("general.architecture").value_or("qwen3");
    return "qwen3";
}

bool is_inkling2_arch(const std::string& arch) {
    return arch == "inkling2" || arch == "inkling2_loop";
}

// qwen35 always runs on Qwen35Model. Dense qwen3 uses the Q8_0-specialised Qwen3Model unless its
// weights are another format (e.g. Q4_K_M) or --generic is given, then the general Qwen35Model.
bool use_generic_engine(const std::wstring& path, const std::string& arch, bool force_generic) {
    if (arch == "qwen35" || arch == "qwen3moe" || arch == "qwen35moe" || arch == "nanbeige" || arch == "qwen4exp") return true;
    if (arch != "qwen3") return false;
    if (force_generic) return true;
    uint32_t t = static_cast<uint32_t>(GGMLType::Q8_0);
    if (path.ends_with(L".packed")) {
        auto pf = PackedFile::open(path);
        if (pf) if (const WpkTensor* wt = pf->find_tensor("blk.0.ffn_gate.weight")) t = wt->src_type;
    } else if (auto gf = GGUFFile::open(path)) {
        if (const GGUFTensorInfo* ti = gf->find_tensor("blk.0.ffn_gate.weight")) t = static_cast<uint32_t>(ti->type);
    }
    return t != static_cast<uint32_t>(GGMLType::Q8_0);
}

// Looped-depth adapter options shared by run / bench (--loop-adapter <file.safetensors> [--loop T] [--loop-cd w]).
struct LoopCli {
    std::wstring adapter;
    uint32_t passes = 0;
    float omega = -1.0f;
    std::wstring mtp_head;
    std::wstring dflash;
    uint32_t dflash_block = 0;
    bool mtp_prenorm = true;
    KvCacheType kv_type = KvCacheType::BF16;
    std::vector<LoraSpec> loras;
    std::wstring prompt_cache;
    uint64_t prompt_cache_mb = 8192;
    bool parse(const std::string& a, int& i, int argc, char** argv) {
        if (a == "--prompt-cache" && i + 1 < argc) { prompt_cache = utf8_to_wide(argv[++i]); return true; }
        if (a == "--prompt-cache-mb" && i + 1 < argc) { prompt_cache_mb = std::strtoull(argv[++i], nullptr, 10); return true; }
        if (a == "--lora" && i + 1 < argc) { loras.push_back(parse_lora_arg(argv[++i])); return true; }
        if (a == "--lora-scaled" && i + 2 < argc) {
            LoraSpec s = parse_lora_arg(argv[++i]);
            s.scale = static_cast<float>(std::atof(argv[++i]));
            loras.push_back(s);
            return true;
        }
        if ((a == "--cache-type" || a == "-ctk" || a == "-ctv" || a == "--cache-type-k" || a == "--cache-type-v") && i + 1 < argc) {
            if (!parse_kv_cache_type(argv[++i], kv_type)) {
                std::fprintf(stderr, "--cache-type takes bf16, q8_0 or q4_0\n");
                std::exit(1);
            }
            return true;
        }
        if (a == "--mtp-head" && i + 1 < argc) { mtp_head = utf8_to_wide(argv[++i]); return true; }
        if (a == "--dflash" && i + 1 < argc) { dflash = utf8_to_wide(argv[++i]); return true; }
        if (a == "--dflash-block" && i + 1 < argc) { dflash_block = static_cast<uint32_t>(std::atoi(argv[++i])); return true; }
        if (a == "--mtp-postnorm") { mtp_prenorm = false; return true; }
        if (a == "--loop-adapter" && i + 1 < argc) { adapter = utf8_to_wide(argv[++i]); return true; }
        if (a == "--loop" && i + 1 < argc) { passes = static_cast<uint32_t>(std::atoi(argv[++i])); return true; }
        if (a == "--loop-cd" && i + 1 < argc) { omega = static_cast<float>(std::atof(argv[++i])); return true; }
        return false;
    }
    void apply(Qwen35RunConfig& rc) const {
        rc.loop_adapter = adapter;
        rc.loop_passes = passes;
        rc.loop_cd_omega = omega;
        rc.mtp_head = mtp_head;
        rc.dflash = dflash;
        rc.dflash_block = dflash_block;
        rc.mtp_head_prenorm = mtp_prenorm;
        rc.kv_cache_type = kv_type;
        rc.loras = loras;
        rc.prompt_cache_dir = prompt_cache;
        rc.prompt_cache_mb = prompt_cache_mb;
    }
};
LoopCli g_loop_cli;

int cmd_run(int argc, char** argv) {
    std::string model_path;
    std::string prompt = "Hello";
    int n_predict = 128;
    uint32_t threads = 0;
    uint32_t max_ctx = 4096;
    bool profile = false;
    bool speculate = false;
    std::string draft_path;
    bool use_mtp = true;
    uint32_t mtp_steps = 3;
    IsaTier max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
    SamplerParams sampling;
    bool force_generic = false;
    uint32_t moe_cache_mb = 0;
    uint32_t moe_cache_slots = 0;
    bool moe_spec = false; // look-ahead expert prefetch is opt-in: measured net loss (see progress.md)
    bool moe_buffered = true; // expert misses through the OS file cache
    vk::GpuMode gpu_mode = vk::GpuMode::Auto;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--temp" && i + 1 < argc) { sampling.temperature = static_cast<float>(std::atof(argv[++i])); continue; }
        if (a == "--top-k" && i + 1 < argc) { sampling.top_k = static_cast<uint32_t>(std::atoi(argv[++i])); continue; }
        if (a == "--top-p" && i + 1 < argc) { sampling.top_p = static_cast<float>(std::atof(argv[++i])); continue; }
        if (a == "--min-p" && i + 1 < argc) { sampling.min_p = static_cast<float>(std::atof(argv[++i])); continue; }
        if (a == "--seed" && i + 1 < argc) { sampling.seed = std::strtoull(argv[++i], nullptr, 10); continue; }
        if (i + 1 < argc && apply_sampling_flag(a, argv[i + 1], sampling)) { ++i; continue; }
        {
            std::string gerr;
            const int gr = apply_grammar_flag(a, i + 1 < argc ? argv[i + 1] : nullptr, sampling, gerr);
            if (gr < 0) { std::fprintf(stderr, "%s\n", gerr.c_str()); return 1; }
            if (gr > 0) { ++i; continue; }
        }
        if (a == "--generic") { force_generic = true; continue; }
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-n" || a == "--n-predict") && i + 1 < argc) n_predict = std::atoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) threads = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--isa" && i + 1 < argc) max_isa = parse_isa_flag(argv[++i]);
        else if (g_loop_cli.parse(a, i, argc, argv)) {}
        else if (a == "--mem-mode" && i + 1 < argc) mem_mode = parse_mem_mode_flag(argv[++i]);
        else if (a == "--gpu" && i + 1 < argc) gpu_mode = parse_gpu_flag(argv[++i]);
        else if (a == "--moe-cache-mb" && i + 1 < argc) moe_cache_mb = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--moe-cache-slots" && i + 1 < argc) moe_cache_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-moe-spec") moe_spec = false;
        else if (a == "--moe-spec") moe_spec = true;
        else if (a == "--moe-unbuffered") moe_buffered = false;
        else if (a == "--mtp-steps" && i + 1 < argc) mtp_steps = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-mtp") use_mtp = false;
        else if (a == "--profile") profile = true;
        else if (a == "--speculate") speculate = true;
        else if ((a == "--draft" || a == "-md") && i + 1 < argc) draft_path = argv[++i];
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: ramyainfer run -m <model.packed|gguf> [-p prompt] [-n max_tok] [-t threads] [--ctx 4096] [--isa auto|avx_vnni|avx2] [--mem-mode auto|ram|hybrid|stream] [--gpu auto|cuda|vk|off] [--moe-cache-mb N] [--moe-spec] [--speculate] [--draft MODEL] [--no-mtp] [--temp T --top-k K --top-p P --min-p M --seed S] [--cache-type bf16|q8_0|q4_0] [--lora FILE[:scale]] [--prompt-cache DIR] [--profile]\n"
                     "Structured output: --grammar GBNF | --grammar-file F | --json-schema JSON | --json-schema-file F\n"
                     "Repetition control:\n%s", kSamplingFlagsHelp);
        return 1;
    }

    const std::wstring wpath = utf8_to_wide(model_path);
    const std::string arch = detect_model_arch(wpath);
    if (is_inkling2_arch(arch)) {
        Inkling2RunConfig rcfg;
        rcfg.max_context = max_ctx;
        rcfg.threads = threads;
        rcfg.max_isa = max_isa;
        rcfg.moe_cache_mb = moe_cache_mb;
        rcfg.moe_cache_slots = moe_cache_slots;
        rcfg.moe_spec_prefetch = moe_spec;
    rcfg.moe_buffered_io = moe_buffered;
        rcfg.enable_timing = profile;
        rcfg.gpu_mode = gpu_mode;
        rcfg.kv_cache_type = g_loop_cli.kv_type;

        Inkling2Model model;
        auto lr = model.load(wpath, rcfg);
        if (!lr) { std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str()); return 1; }
        std::vector<int32_t> prompt_ids = model.tokenizer().encode(prompt, true);
        if (prompt_ids.empty()) { std::fprintf(stderr, "Empty prompt tokens\n"); return 1; }
        auto gr = model.generate(prompt_ids, static_cast<size_t>(n_predict), sampling,
                                 [&](int32_t tid) {
            std::string piece = model.tokenizer().decode_token(tid);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        });
        if (!gr) { std::fprintf(stderr, "\nRun failed: %s\n", gr.error().message.c_str()); return 1; }
        std::printf("\n");
        const auto& ls = model.load_stats();
        const auto& gs = *gr;
        std::fprintf(stderr,
            "[stats] arch=%s mode=%s phys=%u/%u load=%.1f ms (io=%.1f ms, hot=%.1f MiB, kv=%.1f MiB, slots=%u, ioring=%d) | threads=%u | gpu=%s\n"
            "[perf ] pp%zu=%.2f ms (%.2f t/s) | tg%zu=%.2f ms (%.2f t/s)\n",
            model.config().arch.c_str(), ls.active_mem_mode.c_str(),
            ls.n_phys_pinned, model.config().n_phys, ls.load_ms, ls.io_ms,
            ls.hot_bytes / (1024.0 * 1024.0), ls.kv_bytes / (1024.0 * 1024.0),
            ls.moe_cache_slots, ls.used_ioring ? 1 : 0, model.pool().num_threads(),
            ls.gpu_info.c_str(),
            gs.prompt_tokens, gs.prefill_ms, gs.prefill_tps,
            gs.generated_tokens, gs.decode_ms, gs.decode_tps);
        if (profile) {
            const auto& tm = model.timing();
            std::fprintf(stderr,
                "[prof ] embd=%.1f | attn=%.1f | ffn=%.1f (cmp=%.1f io=%.1f) | lm=%.1f ms | moe hits=%llu misses=%llu spec=%llu/%llu\n",
                tm.embd_ms, tm.attn_ms, tm.ffn_ms, tm.moe_compute_ms, tm.moe_io_ms, tm.lm_head_ms,
                static_cast<unsigned long long>(tm.moe_hits), static_cast<unsigned long long>(tm.moe_misses),
                static_cast<unsigned long long>(tm.moe_spec_hits), static_cast<unsigned long long>(tm.moe_spec_issued));
        }
        return 0;
    }
    if (use_generic_engine(wpath, arch, force_generic || g_loop_cli.kv_type != KvCacheType::BF16)) { // the Q8_0 Qwen3 engine has no quantized cache
        Qwen35RunConfig rcfg;
        rcfg.max_context = max_ctx;
        rcfg.threads = threads;
        rcfg.max_isa = max_isa;
        rcfg.mem_mode = mem_mode;
        rcfg.use_mtp = use_mtp;
        rcfg.speculate = speculate;
        rcfg.mtp_draft_steps = mtp_steps;
        g_loop_cli.apply(rcfg);
        rcfg.moe_cache_mb = moe_cache_mb;
        rcfg.moe_cache_slots = moe_cache_slots;
        rcfg.moe_spec_prefetch = moe_spec;
    rcfg.moe_buffered_io = moe_buffered;
        rcfg.profile = profile;
        rcfg.gpu_mode = gpu_mode;

        Qwen35Model model;
        auto lr = model.load(wpath, rcfg);
        if (!lr) { std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str()); return 1; }
        Qwen35Model draft;
        if (!draft_path.empty()) {
            Qwen35RunConfig dcfg;
            dcfg.max_context = max_ctx;
            dcfg.threads = threads;
            dcfg.max_isa = max_isa;
            dcfg.use_mtp = false;
            dcfg.gpu_mode = vk::GpuMode::Off;
            if (auto dr = draft.load(utf8_to_wide(draft_path), dcfg); !dr) {
                std::fprintf(stderr, "Draft model load failed: %s\n", dr.error().message.c_str()); return 1;
            }
            if (auto sr = model.set_draft_model(&draft); !sr) {
                std::fprintf(stderr, "Draft model: %s\n", sr.error().message.c_str()); return 1;
            }
        }
        std::vector<int32_t> prompt_ids = model.tokenizer().encode(prompt, true);
        if (prompt_ids.empty()) { std::fprintf(stderr, "Empty prompt tokens\n"); return 1; }
        auto gr = model.generate(prompt_ids, static_cast<size_t>(n_predict), speculate, sampling,
                                 [&](int32_t tid) {
            std::string piece = model.tokenizer().decode_token(tid);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        });
        if (!gr) { std::fprintf(stderr, "\nRun failed: %s\n", gr.error().message.c_str()); return 1; }
        std::printf("\n");
        const auto& ls = model.load_stats();
        const auto& gs = *gr;
        if (gs.disk_cached_tokens || gs.prompt_cache_saved)
            std::fprintf(stderr, "[cache] prompt cache: %zu of %zu prompt tokens loaded from disk%s\n", gs.disk_cached_tokens,
                         gs.prompt_tokens, gs.prompt_cache_saved ? ", prompt saved" : "");
        std::fprintf(stderr,
            "[stats] arch=%s mode=%s pin=%u/%u load=%.1f ms (io=%.1f ms, hot=%.1f MiB, map=%.1f MiB, ioring=%d, mtp=%d) | threads=%u | gpu=%s | spec=%s (%llu/%llu acc)\n"
            "[perf ] pp%zu=%.2f ms (%.2f t/s) | tg%zu=%.2f ms (%.2f t/s)\n",
            !model.config().arch.empty() ? model.config().arch.c_str()
                : (model.config().moe ? "qwen3moe" : (model.config().full_attn_interval == 1 ? "qwen3" : "qwen35")),
            ls.active_mem_mode.c_str(), ls.pinned_layers, model.config().n_layer,
            ls.load_ms, ls.io_ms, ls.hot_bytes / (1024.0 * 1024.0), ls.mapped_bytes / (1024.0 * 1024.0),
            ls.used_ioring ? 1 : 0, ls.mtp_loaded ? 1 : 0,
            model.pool().num_threads(), ls.gpu_info.c_str(),
            model.has_draft_model() ? (speculate ? "draft+suffix" : "draft") : (speculate ? "ON" : "OFF"),
            static_cast<unsigned long long>(gs.spec_accepted), static_cast<unsigned long long>(gs.spec_drafted),
            gs.prompt_tokens, gs.prefill_ms, gs.prefill_tps,
            gs.generated_tokens, gs.decode_ms, gs.decode_tps);
        if (profile) {
            const auto& tm = model.timing();
            std::fprintf(stderr,
                "[prof ] gdn=%.0f attn=%.0f ffn=%.0f lm=%.0f mtp=%.0f ms | verify: calls=%llu rows=%llu fwd=%.0f ms (lm=%.0f) replay=%.0f ms | suffix_drafted=%llu mtp_drafted=%llu\n",
                tm.decode_gdn_ms, tm.decode_attn_ms, tm.decode_ffn_ms, tm.decode_lm_head_ms, tm.decode_mtp_ms,
                static_cast<unsigned long long>(tm.verify_calls), static_cast<unsigned long long>(tm.verify_rows),
                tm.verify_ms, tm.verify_lm_ms, tm.verify_replay_ms,
                static_cast<unsigned long long>(gs.spec_suffix_drafted), static_cast<unsigned long long>(gs.spec_mtp_drafted));
        }
        return 0;
    }

    Qwen3RunConfig rcfg;
    rcfg.max_context = max_ctx;
    rcfg.threads = threads;
    rcfg.enable_timing = profile;
    rcfg.max_isa = max_isa;
    rcfg.gpu_mode = gpu_mode;

    Qwen3Model model;
    auto lr = model.load(wpath, rcfg);
    if (!lr) {
        std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str());
        return 1;
    }

    const auto& ls = model.load_stats();
    std::vector<int32_t> prompt_ids = model.tokenizer().encode(prompt, true);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "Empty prompt tokens\n");
        return 1;
    }

    auto gr = model.generate_greedy(prompt_ids, static_cast<size_t>(n_predict), speculate,
                                    [&](int32_t tid) {
        std::string piece = model.tokenizer().decode_token(tid);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    });
    if (!gr) {
        std::fprintf(stderr, "\nRun failed: %s\n", gr.error().message.c_str());
        return 1;
    }
    std::printf("\n");

    const auto& gs = *gr;
    const double pp_tps = (gs.pp_ms > 0.0) ? (1000.0 * gs.prompt_tokens / gs.pp_ms) : 0.0;
    const double tg_tps = (gs.tg_ms > 0.0 && gs.generated_tokens > 1) ? (1000.0 * (gs.generated_tokens - 1) / gs.tg_ms) : 0.0;
    std::fprintf(stderr,
        "[stats] load=%.1f ms (io=%.1f ms, repack=%.1f ms, %.1f MiB, ioring=%d) | threads=%u | gpu=%s | spec=%s (%zu/%zu accepted)\n"
        "[perf ] pp%zu=%.2f ms (%.2f t/s) | tg%zu=%.2f ms (%.2f t/s)\n",
        ls.load_ms, ls.io_ms, ls.repack_ms, ls.bytes_read / (1024.0 * 1024.0), ls.used_ioring ? 1 : 0,
        model.pool().num_threads(), ls.gpu_info.c_str(), speculate ? "ON" : "OFF", gs.spec_accepted, gs.spec_drafted,
        gs.prompt_tokens, gs.pp_ms, pp_tps,
        gs.generated_tokens, gs.tg_ms, tg_tps);

    if (profile) {
        const auto& tm = model.timing();
        std::fprintf(stderr,
            "[prof ] embd=%.2f | qkv=%.2f | qknorm+rope+kv=%.2f | attn=%.2f | o=%.2f | ffn=%.2f | lmhead=%.2f (ms over %llu tok)\n",
            tm.embd_ms, tm.qkv_ms, tm.qk_norm_rope_kv_ms, tm.attn_ms, tm.o_proj_ms, tm.ffn_ms, tm.lm_head_ms,
            tm.total_tokens);
    }
    return 0;
}

// llama-bench style depth (-d N): before each timed pp/tg run, N context tokens are prefilled
// (untimed) so the measurement runs against an N-token KV cache.
inline std::string depth_tag(int n_depth) {
    return n_depth > 0 ? (" @ d" + std::to_string(n_depth)) : std::string();
}

template <class Model>
bool bench_prefill_depth(Model& model, int n_depth, uint32_t vocab_mod) {
    if (n_depth <= 0) return true;
    std::vector<int32_t> toks(static_cast<size_t>(n_depth));
    for (int i = 0; i < n_depth; ++i) toks[static_cast<size_t>(i)] = static_cast<int32_t>((1000 + 7 * i) % vocab_mod);
    auto r = model.eval_tokens(toks.data(), toks.size(), 0, false);
    if (!r) { std::fprintf(stderr, "depth prefill failed: %s\n", r.error().message.c_str()); return false; }
    return true;
}

template <typename MeanFn>
int run_qwen35_bench(const std::wstring& wpath, int n_prompt, int n_gen, int reps,
                     uint32_t threads, uint32_t max_ctx, IsaTier max_isa,
                     Qwen35MemMode mem_mode, vk::GpuMode gpu_mode, bool use_mtp, bool profile,
                     uint32_t moe_cache_mb, uint32_t moe_cache_slots, bool moe_spec, bool moe_buffered,
                     int n_depth, MeanFn&& mean_std) {
    Qwen35RunConfig rcfg;
    rcfg.max_context = (std::max)(max_ctx, static_cast<uint32_t>(n_depth + (std::max)(n_prompt, n_gen) + 64));
    rcfg.threads = threads;
    rcfg.max_isa = max_isa;
    rcfg.mem_mode = mem_mode;
    rcfg.use_mtp = use_mtp;
    rcfg.speculate = use_mtp;
    rcfg.moe_cache_mb = moe_cache_mb;
    rcfg.moe_cache_slots = moe_cache_slots;
    rcfg.moe_spec_prefetch = moe_spec;
    g_loop_cli.apply(rcfg);
    rcfg.moe_buffered_io = moe_buffered;
    rcfg.profile = profile;
    rcfg.gpu_mode = gpu_mode;

    Qwen35Model model;
    auto lr = model.load(wpath, rcfg);
    if (!lr) { std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str()); return 1; }
    const auto& ls = model.load_stats();
    std::printf("ramyainfer bench | arch=%s | mode=%s | pin=%u/%u | isa=%s | threads=%u | gpu=%s | load=%.1f ms (io=%.1f ms)\n",
                !model.config().arch.empty() ? model.config().arch.c_str()
                : (model.config().moe ? "qwen3moe" : (model.config().full_attn_interval == 1 ? "qwen3" : "qwen35")),
                ls.active_mem_mode.c_str(), ls.pinned_layers, model.config().n_layer,
                isa_tier_name(model.jit().tier), model.pool().num_threads(),
                ls.gpu_info.c_str(), ls.load_ms, ls.io_ms);
    if (ls.moe_cache_slots > 0) {
        std::printf("  [moe cache] slots=%u (%.1f MiB) | dense_pinned=%d | ioring=%d | spec_prefetch=%d\n",
                    ls.moe_cache_slots, ls.moe_cache_bytes / (1024.0 * 1024.0),
                    ls.moe_dense_pinned ? 1 : 0, ls.used_ioring ? 1 : 0, moe_spec ? 1 : 0);
    }

    if (n_prompt > 0) {
        std::vector<int32_t> pp_toks(static_cast<size_t>(n_prompt));
        for (int i = 0; i < n_prompt; ++i) pp_toks[static_cast<size_t>(i)] = 100 + (i % 5000);
        model.reset_state();
        const std::string gpu0 = ls.gpu_info;
        if (auto wr = model.eval_tokens(pp_toks.data(), pp_toks.size(), 0, true); !wr) return 1;
        if (ls.gpu_info != gpu0) std::printf("  [gpu] %s\n", ls.gpu_info.c_str());
        std::vector<double> tps_list;
        model.reset_timing();
        const uint32_t pp_pos = static_cast<uint32_t>((std::max)(0, n_depth));
        for (int r = 0; r < reps; ++r) {
            model.reset_state();
            if (!bench_prefill_depth(model, n_depth, 5000u)) return 1;
            if (n_depth > 0) model.reset_timing();
            double t0 = now_ms();
            if (auto er = model.eval_tokens(pp_toks.data(), pp_toks.size(), pp_pos, true); !er) return 1;
            tps_list.push_back(1000.0 * n_prompt / (now_ms() - t0));
        }
        const int pp_div = n_depth > 0 ? 1 : reps;
        auto [m, sd] = mean_std(tps_list);
        std::printf("  pp%-5d%s : %8.2f +- %5.2f t/s  (%.2f ms)\n", n_prompt, depth_tag(n_depth).c_str(), m, sd, 1000.0 * n_prompt / m);
        if (profile) {
            const auto& tm = model.timing();
            std::printf("    [pp prof/run] gdn=%.1f | attn=%.1f | ffn=%.1f (cmp=%.1f io=%.1f) | lm=%.1f | pin_L=%.1f | map_L=%.1f ms | pf=%llu\n",
                        tm.decode_gdn_ms / pp_div, tm.decode_attn_ms / pp_div, tm.decode_ffn_ms / pp_div,
                        tm.moe_compute_ms / pp_div, tm.moe_io_ms / pp_div,
                        tm.decode_lm_head_ms / pp_div, tm.pin_layers_ms / pp_div, tm.map_layers_ms / pp_div,
                        static_cast<unsigned long long>(tm.eval_page_faults / pp_div));
            if (tm.moe_hits + tm.moe_misses > 0) {
                const double hr = 100.0 * static_cast<double>(tm.moe_hits) / static_cast<double>(tm.moe_hits + tm.moe_misses);
                std::printf("    [pp moe] hits=%llu misses=%llu (hit=%.1f%%)\n",
                            static_cast<unsigned long long>(tm.moe_hits),
                            static_cast<unsigned long long>(tm.moe_misses), hr);
            }
        }
    }
    if (n_gen > 0) {
        model.reset_state();
        int32_t seed_tok = 9707;
        if (auto wr = model.eval_tokens(&seed_tok, 1, 0, true); !wr) return 1;
        model.reset_timing();
        std::vector<double> tps_list;
        for (int r = 0; r < reps; ++r) {
            model.reset_state();
            if (!bench_prefill_depth(model, n_depth, 5000u)) return 1;
            if (n_depth > 0) model.reset_timing();
            int32_t cur = 9707;
            double t0 = now_ms();
            for (int step = 0; step < n_gen; ++step) {
                if (auto er = model.eval_tokens(&cur, 1, static_cast<uint32_t>((std::max)(0, n_depth) + step), true); !er) return 1;
                cur = static_cast<int32_t>(model.sample_greedy());
            }
            tps_list.push_back(1000.0 * n_gen / (now_ms() - t0));
        }
        auto [m, sd] = mean_std(tps_list);
        std::printf("  tg%-5d%s : %8.2f +- %5.2f t/s  (%.2f ms/tok) [runs:", n_gen, depth_tag(n_depth).c_str(), m, sd, 1000.0 / m);
        for (double v : tps_list) std::printf(" %.1f", v);
        std::printf("]\n");
        if (profile) {
            const auto& tm = model.timing();
            const double d = static_cast<double>((n_depth > 0 ? 1 : reps) * n_gen);
            std::printf("    [tg prof/tok] gdn=%.2f | attn=%.2f | ffn=%.2f (cmp=%.2f io=%.2f) | lm=%.2f | pin_L=%.2f | map_L=%.2f ms/tok | pf=%.0f/tok\n",
                        tm.decode_gdn_ms / d, tm.decode_attn_ms / d, tm.decode_ffn_ms / d,
                        tm.moe_compute_ms / d, tm.moe_io_ms / d,
                        tm.decode_lm_head_ms / d, tm.pin_layers_ms / d, tm.map_layers_ms / d,
                        static_cast<double>(tm.eval_page_faults) / d);
            if (tm.moe_hits + tm.moe_misses > 0) {
                const double hr = 100.0 * static_cast<double>(tm.moe_hits) / static_cast<double>(tm.moe_hits + tm.moe_misses);
                const double shr = tm.moe_spec_issued > 0
                    ? (100.0 * static_cast<double>(tm.moe_spec_hits) / static_cast<double>(tm.moe_spec_issued)) : 0.0;
                std::printf("    [tg moe] hits=%llu misses=%llu (hit=%.1f%%) | spec=%llu/%llu (%.1f%%)\n",
                            static_cast<unsigned long long>(tm.moe_hits),
                            static_cast<unsigned long long>(tm.moe_misses), hr,
                            static_cast<unsigned long long>(tm.moe_spec_hits),
                            static_cast<unsigned long long>(tm.moe_spec_issued), shr);
            }
        }
    }
    return 0;
}

int cmd_bench(int argc, char** argv) {
    std::string model_path;
    int n_prompt = 512;
    int n_gen = 128;
    int reps = 3;
    int n_depth = 0;
    uint32_t threads = 0;
    uint32_t max_ctx = 4096;
    bool profile = false;
    bool use_mtp = false;
    bool force_generic = false;
    IsaTier max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
    uint32_t moe_cache_mb = 0;
    uint32_t moe_cache_slots = 0;
    bool moe_spec = false; // look-ahead expert prefetch is opt-in: measured net loss (see progress.md)
    bool moe_buffered = true; // expert misses through the OS file cache
    vk::GpuMode gpu_mode = vk::GpuMode::Auto;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "-p" && i + 1 < argc) n_prompt = std::atoi(argv[++i]);
        else if (a == "-n" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "-r" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "-d" && i + 1 < argc) n_depth = (std::max)(0, std::atoi(argv[++i]));
        else if (a == "-t" && i + 1 < argc) threads = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--isa" && i + 1 < argc) max_isa = parse_isa_flag(argv[++i]);
        else if (g_loop_cli.parse(a, i, argc, argv)) {}
        else if (a == "--mem-mode" && i + 1 < argc) mem_mode = parse_mem_mode_flag(argv[++i]);
        else if (a == "--gpu" && i + 1 < argc) gpu_mode = parse_gpu_flag(argv[++i]);
        else if (a == "--moe-cache-mb" && i + 1 < argc) moe_cache_mb = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--moe-cache-slots" && i + 1 < argc) moe_cache_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-moe-spec") moe_spec = false;
        else if (a == "--moe-spec") moe_spec = true;
        else if (a == "--moe-unbuffered") moe_buffered = false;
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--generic") force_generic = true;
        else if (a == "--profile") profile = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: ramyainfer bench -m <model.packed|gguf> [-p 512] [-n 128] [-r 3] [-d 0] [-t 0] [--ctx 4096] [--isa auto|avx_vnni|avx2] [--mem-mode auto|ram|hybrid|stream] [--gpu auto|cuda|vk|off] [--moe-cache-mb N] [--moe-spec] [--mtp] [--cache-type bf16|q8_0|q4_0] [--lora FILE[:scale]] [--profile]\n");
        return 1;
    }

    auto mean_std = [](const std::vector<double>& v) -> std::pair<double, double> {
        double m = 0.0;
        for (double x : v) m += x;
        m /= v.size();
        double s = 0.0;
        for (double x : v) s += (x - m) * (x - m);
        s = v.size() > 1 ? std::sqrt(s / (v.size() - 1)) : 0.0;
        return {m, s};
    };

    const std::wstring wpath = utf8_to_wide(model_path);
    const std::string arch = detect_model_arch(wpath);
    if (is_inkling2_arch(arch)) {
        Inkling2RunConfig rcfg;
        rcfg.max_context = (std::max)(max_ctx, static_cast<uint32_t>(n_depth + (std::max)(n_prompt, n_gen) + 64));
        rcfg.threads = threads;
        rcfg.max_isa = max_isa;
        rcfg.moe_cache_mb = moe_cache_mb;
        rcfg.moe_cache_slots = moe_cache_slots;
        rcfg.moe_spec_prefetch = moe_spec;
    rcfg.moe_buffered_io = moe_buffered;
        rcfg.enable_timing = profile;
        rcfg.gpu_mode = gpu_mode;
        rcfg.kv_cache_type = g_loop_cli.kv_type;

        Inkling2Model model;
        auto lr = model.load(wpath, rcfg);
        if (!lr) { std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str()); return 1; }
        const auto& ls = model.load_stats();
        std::printf("ramyainfer bench | arch=%s | mode=%s | phys=%u/%u | isa=%s | threads=%u | gpu=%s | load=%.1f ms (io=%.1f ms)\n",
                    model.config().arch.c_str(), ls.active_mem_mode.c_str(),
                    ls.n_phys_pinned, model.config().n_phys, isa_tier_name(model.jit().tier),
                    model.pool().num_threads(), ls.gpu_info.c_str(), ls.load_ms, ls.io_ms);
        if (ls.moe_cache_slots > 0) {
            std::printf("  [moe cache] slots=%u (%.1f MiB) | ioring=%d | spec_prefetch=%d\n",
                        ls.moe_cache_slots, ls.moe_cache_bytes / (1024.0 * 1024.0),
                        ls.used_ioring ? 1 : 0, moe_spec ? 1 : 0);
        }
        const uint32_t vocab_mod = (std::max)(1u, model.config().vocab_unpadded);
        if (n_prompt > 0) {
            std::vector<int32_t> pp_toks(static_cast<size_t>(n_prompt));
            for (int i = 0; i < n_prompt; ++i) pp_toks[static_cast<size_t>(i)] = static_cast<int32_t>((100 + i) % vocab_mod);
            model.reset_kv();
            const std::string gpu0 = ls.gpu_info;
            if (auto wr = model.eval_tokens(pp_toks.data(), pp_toks.size(), 0, true); !wr) return 1;
            if (ls.gpu_info != gpu0) std::printf("  [gpu] %s\n", ls.gpu_info.c_str());
            std::vector<double> tps_list;
            model.reset_timing();
            for (int r = 0; r < reps; ++r) {
                model.reset_kv();
                if (!bench_prefill_depth(model, n_depth, vocab_mod)) return 1;
                if (n_depth > 0) model.reset_timing();
                double t0 = now_ms();
                if (auto er = model.eval_tokens(pp_toks.data(), pp_toks.size(), static_cast<uint32_t>(n_depth), true); !er) return 1;
                tps_list.push_back(1000.0 * n_prompt / (now_ms() - t0));
            }
            const int pp_div = n_depth > 0 ? 1 : reps;
            auto [m, sd] = mean_std(tps_list);
            std::printf("  pp%-5d%s : %8.2f +- %5.2f t/s  (%.2f ms)\n", n_prompt, depth_tag(n_depth).c_str(), m, sd, 1000.0 * n_prompt / m);
            if (profile) {
                const auto& tm = model.timing();
                std::printf("    [pp prof/run] embd=%.1f | attn=%.1f | ffn=%.1f (cmp=%.1f io=%.1f) | lm=%.1f ms\n",
                            tm.embd_ms / pp_div, tm.attn_ms / pp_div, tm.ffn_ms / pp_div,
                            tm.moe_compute_ms / pp_div, tm.moe_io_ms / pp_div, tm.lm_head_ms / pp_div);
                if (tm.moe_hits + tm.moe_misses > 0) {
                    const double hr = 100.0 * static_cast<double>(tm.moe_hits) / static_cast<double>(tm.moe_hits + tm.moe_misses);
                    std::printf("    [pp moe] hits=%llu misses=%llu (hit=%.1f%%)\n",
                                static_cast<unsigned long long>(tm.moe_hits),
                                static_cast<unsigned long long>(tm.moe_misses), hr);
                }
            }
        }
        if (n_gen > 0) {
            int32_t seed_tok = static_cast<int32_t>(9707 % vocab_mod);
            model.reset_kv();
            if (auto wr = model.eval_tokens(&seed_tok, 1, 0, true); !wr) return 1;
            model.reset_timing();
            std::vector<double> tps_list;
            for (int r = 0; r < reps; ++r) {
                model.reset_kv();
                if (!bench_prefill_depth(model, n_depth, vocab_mod)) return 1;
                if (n_depth > 0) model.reset_timing();
                int32_t cur = seed_tok;
                double t0 = now_ms();
                for (int step = 0; step < n_gen; ++step) {
                    if (auto er = model.eval_tokens(&cur, 1, static_cast<uint32_t>(n_depth + step), true); !er) return 1;
                    cur = static_cast<int32_t>(model.sample_greedy());
                }
                tps_list.push_back(1000.0 * n_gen / (now_ms() - t0));
            }
            auto [m, sd] = mean_std(tps_list);
            std::printf("  tg%-5d%s : %8.2f +- %5.2f t/s  (%.2f ms/tok) [runs:", n_gen, depth_tag(n_depth).c_str(), m, sd, 1000.0 / m);
            for (double v : tps_list) std::printf(" %.1f", v);
            std::printf("]\n");
            if (profile) {
                const auto& tm = model.timing();
                const double d = static_cast<double>((n_depth > 0 ? 1 : reps) * n_gen);
                const double hr = (tm.moe_hits + tm.moe_misses) > 0
                    ? (100.0 * static_cast<double>(tm.moe_hits) / static_cast<double>(tm.moe_hits + tm.moe_misses)) : 0.0;
                const double shr = tm.moe_spec_issued > 0
                    ? (100.0 * static_cast<double>(tm.moe_spec_hits) / static_cast<double>(tm.moe_spec_issued)) : 0.0;
                std::printf("    [tg prof/tok] attn=%.2f | ffn=%.2f (cmp=%.2f io=%.2f) | lm=%.2f ms/tok | moe hit=%.1f%% (%llu/%llu) spec=%.1f%% (%llu/%llu)\n",
                            tm.attn_ms / d, tm.ffn_ms / d, tm.moe_compute_ms / d, tm.moe_io_ms / d, tm.lm_head_ms / d,
                            hr, static_cast<unsigned long long>(tm.moe_hits), static_cast<unsigned long long>(tm.moe_hits + tm.moe_misses),
                            shr, static_cast<unsigned long long>(tm.moe_spec_hits), static_cast<unsigned long long>(tm.moe_spec_issued));
            }
        }
        return 0;
    }
    if (use_generic_engine(wpath, arch, force_generic || g_loop_cli.kv_type != KvCacheType::BF16)) { // the Q8_0 Qwen3 engine has no quantized cache
        return run_qwen35_bench(wpath, n_prompt, n_gen, reps, threads, max_ctx, max_isa, mem_mode, gpu_mode, use_mtp, profile,
                                moe_cache_mb, moe_cache_slots, moe_spec, moe_buffered, n_depth, mean_std);
    }

    Qwen3RunConfig rcfg;
    rcfg.max_context = (std::max)(max_ctx, static_cast<uint32_t>(n_depth + (std::max)(n_prompt, n_gen) + 64));
    rcfg.threads = threads;
    rcfg.enable_timing = profile;
    rcfg.max_isa = max_isa;
    rcfg.gpu_mode = gpu_mode;

    Qwen3Model model;
    auto lr = model.load(wpath, rcfg);
    if (!lr) {
        std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str());
        return 1;
    }

    const auto& ls = model.load_stats();
    std::printf("ramyainfer bench | isa=%s | threads=%u | gpu=%s | load=%.1f ms (io=%.1f ms, repack=%.1f ms)\n",
                isa_tier_name(model.jit().tier), model.pool().num_threads(), ls.gpu_info.c_str(), ls.load_ms, ls.io_ms, ls.repack_ms);

    std::vector<int32_t> pp_toks(static_cast<size_t>(n_prompt));
    for (int i = 0; i < n_prompt; ++i) {
        pp_toks[static_cast<size_t>(i)] = 100 + (i % 5000);
    }

    if (n_prompt > 0) {
        // Warmup
        model.reset_kv();
        const std::string gpu0 = ls.gpu_info;
        auto wr = model.eval_tokens(pp_toks.data(), pp_toks.size(), 0, true);
        if (!wr) { std::fprintf(stderr, "Warmup pp failed: %s\n", wr.error().message.c_str()); return 1; }
        if (ls.gpu_info != gpu0) std::printf("  [gpu] %s\n", ls.gpu_info.c_str());
        model.reset_timing();

        std::vector<double> tps_list;
        for (int r = 0; r < reps; ++r) {
            model.reset_kv();
            if (!bench_prefill_depth(model, n_depth, 5000u)) return 1;
            if (n_depth > 0) model.reset_timing();
            double t0 = now_ms();
            auto er = model.eval_tokens(pp_toks.data(), pp_toks.size(), static_cast<uint32_t>(n_depth), true);
            if (!er) return 1;
            double dt = now_ms() - t0;
            tps_list.push_back(1000.0 * n_prompt / dt);
        }
        const int pp_div = n_depth > 0 ? 1 : reps;
        auto [m, sd] = mean_std(tps_list);
        std::printf("  pp%-5d%s : %8.2f +- %5.2f t/s  (%.2f ms)\n", n_prompt, depth_tag(n_depth).c_str(), m, sd, 1000.0 * n_prompt / m);
        if (profile) {
            const auto& tm = model.timing();
            std::printf("    [pp prof avg/run] embd=%.2f | qkv=%.2f | qkn+rope+kv=%.2f | attn=%.2f | o=%.2f | ffn=%.2f | lm=%.2f ms\n",
                        tm.embd_ms / pp_div, tm.qkv_ms / pp_div, tm.qk_norm_rope_kv_ms / pp_div,
                        tm.attn_ms / pp_div, tm.o_proj_ms / pp_div, tm.ffn_ms / pp_div, tm.lm_head_ms / pp_div);
        }
    }

    if (n_gen > 0) {
        model.reset_kv();
        int32_t seed_tok = 9707;
        model.eval_tokens(&seed_tok, 1, 0, true); // warmup
        model.reset_timing();

        std::vector<double> tps_list;
        for (int r = 0; r < reps; ++r) {
            model.reset_kv();
            if (!bench_prefill_depth(model, n_depth, 5000u)) return 1;
            if (n_depth > 0) model.reset_timing();
            int32_t cur = 9707;
            double t0 = now_ms();
            for (int step = 0; step < n_gen; ++step) {
                auto er = model.eval_tokens(&cur, 1, static_cast<uint32_t>(n_depth + step), true);
                if (!er) return 1;
                cur = static_cast<int32_t>(model.sample_greedy());
            }
            double dt = now_ms() - t0;
            tps_list.push_back(1000.0 * n_gen / dt);
        }
        auto [m, sd] = mean_std(tps_list);
        std::printf("  tg%-5d%s : %8.2f +- %5.2f t/s  (%.2f ms/tok) [runs:", n_gen, depth_tag(n_depth).c_str(), m, sd, 1000.0 / m);
        for (double v : tps_list) std::printf(" %.1f", v);
        std::printf("]\n");
        if (profile) {
            const auto& tm = model.timing();
            const double denom = static_cast<double>((n_depth > 0 ? 1 : reps) * n_gen);
            std::printf("    [tg prof ms/tok] embd=%.3f | qkv=%.3f | qkn+rope+kv=%.3f | attn=%.3f | o=%.3f | ffn=%.3f | lm=%.3f (total=%.3f)\n",
                        tm.embd_ms / denom, tm.qkv_ms / denom, tm.qk_norm_rope_kv_ms / denom,
                        tm.attn_ms / denom, tm.o_proj_ms / denom, tm.ffn_ms / denom, tm.lm_head_ms / denom,
                        1000.0 / m);
        }
    }
    return 0;
}

int cmd_bench_hw(int argc, char** argv) {
    uint32_t threads = 4;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-t" && i + 1 < argc) threads = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
    MemoryGovernor gov;
    gov.init();
    constexpr size_t kBufBytes = 256ull * 1024 * 1024;
    auto ar = gov.alloc_hot_arena(kBufBytes, true);
    if (!ar) { std::fprintf(stderr, "alloc failed: %s\n", ar.error().message.c_str()); return 1; }
    std::memset(ar->base, 0x5A, kBufBytes);
    const uint8_t* ptr_base = static_cast<const uint8_t*>(ar->base);

    for (uint32_t tc : {1u, 2u, 4u, 6u, 8u}) {
        ComputePool pool;
        pool.init(tc, PowerProfile::Performance, true);

        // 1. Barrier latency test (141 empty barriers, matching 28-layer decode)
        double t0 = now_ms();
        for (int it = 0; it < 20; ++it) {
            for (int b = 0; b < 141; ++b) {
                pool.parallel_for_threads([](uint32_t, uint32_t) {});
            }
        }
        double bar_ms = (now_ms() - t0) / 20.0;

        // 2. Pure DDR5 read bandwidth (unrolled 4x AVX2 load across kBufBytes)
        // Warmup
        std::atomic<uint64_t> sink{0};
        pool.parallel_for_range(kBufBytes / 128, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            __m256i acc = _mm256_setzero_si256();
            for (uint64_t idx = b; idx < e; ++idx) {
                const __m256i* p = reinterpret_cast<const __m256i*>(ptr_base + idx * 128);
                acc = _mm256_xor_si256(acc, _mm256_load_si256(p + 0));
                acc = _mm256_xor_si256(acc, _mm256_load_si256(p + 1));
                acc = _mm256_xor_si256(acc, _mm256_load_si256(p + 2));
                acc = _mm256_xor_si256(acc, _mm256_load_si256(p + 3));
            }
            sink.fetch_add(static_cast<uint64_t>(_mm256_extract_epi64(acc, 0)), std::memory_order_relaxed);
        });

        double best_gbps = 0.0;
        for (int r = 0; r < 5; ++r) {
            t0 = now_ms();
            pool.parallel_for_range(kBufBytes / 128, 1, [&](uint64_t b, uint64_t e, uint32_t) {
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                for (uint64_t idx = b; idx < e; ++idx) {
                    const __m256i* p = reinterpret_cast<const __m256i*>(ptr_base + idx * 128);
                    acc0 = _mm256_xor_si256(acc0, _mm256_load_si256(p + 0));
                    acc1 = _mm256_xor_si256(acc1, _mm256_load_si256(p + 1));
                    acc0 = _mm256_xor_si256(acc0, _mm256_load_si256(p + 2));
                    acc1 = _mm256_xor_si256(acc1, _mm256_load_si256(p + 3));
                }
                sink.fetch_add(static_cast<uint64_t>(_mm256_extract_epi64(_mm256_xor_si256(acc0, acc1), 0)), std::memory_order_relaxed);
            });
            double dt = now_ms() - t0;
            double gbps = (static_cast<double>(kBufBytes) / 1e9) / (dt / 1000.0);
            if (gbps > best_gbps) best_gbps = gbps;
        }
        std::printf("t=%u | 141-barrier=%.3f ms/tok (%.2f us/bar) | Peak RAM Read BW = %.2f GB/s | arena=%s\n",
                    tc, bar_ms, (bar_ms * 1000.0) / 141.0, best_gbps, arena_kind_name(ar->kind));
    }
    (void)threads;

    // 3. Test isolated Q8_0 GEMV variants (prefetchnta vs prefetcht0 vs no-prefetch vs 16-row) on 256 MB
    {
        CpuFeatures cpu = probe_cpu_features();
        JitCodeArena arena;
        arena.init(1024 * 1024);
        JitKernels jk;
        jk.init(arena, cpu);

        // Build 3 tiny variants of GenGemvPanel8Vnni (0=no_prefetch, 1=prefetcht0+544, 2=prefetcht0+1088)
        struct PrefetchGemv : Xbyak::CodeGenerator {
            PrefetchGemv(int mode) : Xbyak::CodeGenerator(8192) {
                using namespace Xbyak;
                setDefaultEncoding(VexEncoding);
                mov(r10, ptr[rsp + 40]);
                mov(r11, ptr[rsp + 48]);
                sub(rsp, 168);
                for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
                vxorps(ymm15, ymm15, ymm15);
                test(r11, r11);
                jz("d", T_NEAR);
                L("l");
                if (mode == 1) prefetcht0(ptr[rcx + 544]);
                else if (mode == 2) prefetcht0(ptr[rcx + 1088]);
                vmovdqu(ymm8, ptr[rdx]);
                for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
                for (int i = 0; i < 8; ++i) {
                    vmovdqu(ymm9, ptr[rcx + 16 + i * 32]);
                    vpdpbusd(Ymm(i), ymm9, ymm8);
                }
                vphaddd(ymm0, ymm0, ymm1); vphaddd(ymm2, ymm2, ymm3);
                vphaddd(ymm4, ymm4, ymm5); vphaddd(ymm6, ymm6, ymm7);
                vphaddd(ymm0, ymm0, ymm2); vphaddd(ymm4, ymm4, ymm6);
                vperm2i128(ymm1, ymm0, ymm4, 0x20);
                vperm2i128(ymm2, ymm0, ymm4, 0x31);
                vpaddd(ymm0, ymm1, ymm2);
                vpbroadcastd(ymm1, ptr[r9]);
                vpsubd(ymm0, ymm0, ymm1);
                vcvtdq2ps(ymm0, ymm0);
                vcvtph2ps(ymm1, ptr[rcx]);
                vbroadcastss(ymm2, ptr[r8]);
                vmulps(ymm1, ymm1, ymm2);
                vfmadd231ps(ymm15, ymm0, ymm1);
                add(rcx, 272); add(rdx, 32); add(r8, 4); add(r9, 4);
                dec(r11); jnz("l", T_NEAR);
                L("d");
                vmovups(ptr[r10], ymm15);
                vzeroupper();
                for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
                add(rsp, 168);
                ret();
            }
        };

        PrefetchGemv g_np(0), g_t0_544(1), g_t0_1088(2);
        GemvPanel8Fn fn_np      = reinterpret_cast<GemvPanel8Fn>(*arena.finalize_code(g_np.getCode(), g_np.getSize()));
        GemvPanel8Fn fn_t0_544  = reinterpret_cast<GemvPanel8Fn>(*arena.finalize_code(g_t0_544.getCode(), g_t0_544.getSize()));
        GemvPanel8Fn fn_t0_1088 = reinterpret_cast<GemvPanel8Fn>(*arena.finalize_code(g_t0_1088.getCode(), g_t0_1088.getSize()));

        constexpr size_t kCols = 1024, kKb = kCols / 32, kPanelBytes = kKb * 8 * 34;
        const size_t n_panels = kBufBytes / kPanelBytes;
        const size_t gemv_bytes = n_panels * kPanelBytes;
        std::vector<int8_t>  xqs(kCols, 3);
        std::vector<float>   xdx(kKb, 0.01f);
        std::vector<int32_t> xs(kKb, 128 * 3 * 32);
        std::vector<float>   out(n_panels * 8, 0.0f);

        ComputePool pool;
        pool.init(4, PowerProfile::Performance, true);
        auto run_gemv = [&](const char* label, GemvPanel8Fn fn) {
            pool.parallel_for_range(n_panels, 1, [&](uint64_t b, uint64_t e, uint32_t) {
                for (uint64_t g = b; g < e; ++g) fn(ptr_base + g * kPanelBytes, xqs.data(), xdx.data(), xs.data(), out.data() + g * 8, kKb);
            });
            double best = 0.0;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_ms();
                pool.parallel_for_range(n_panels, 1, [&](uint64_t b, uint64_t e, uint32_t) {
                    for (uint64_t g = b; g < e; ++g) fn(ptr_base + g * kPanelBytes, xqs.data(), xdx.data(), xs.data(), out.data() + g * 8, kKb);
                });
                double dt = now_ms() - t0;
                double gbps = (static_cast<double>(gemv_bytes) / 1e9) / (dt / 1000.0);
                if (gbps > best) best = gbps;
            }
            std::printf("GEMV 4T [k=1024, 256MB] %-16s = %6.2f GB/s\n", label, best);
        };
        run_gemv("prefetchnta+544", jk.gemv_panel8);
        run_gemv("no_prefetch",     fn_np);
        run_gemv("prefetcht0+544",  fn_t0_544);
        run_gemv("prefetcht0+1088", fn_t0_1088);

        // 3b. Multi-panel JIT variants: vpunpck (no vphaddd), 16-row dual-stream, prefetch dist, and threads
        struct MultiFastGemv : Xbyak::CodeGenerator {
            MultiFastGemv(int pf_dist) : Xbyak::CodeGenerator(12288) {
                using namespace Xbyak;
                setDefaultEncoding(VexEncoding);
                mov(r10, ptr[rsp + 40]); // out
                mov(r11, ptr[rsp + 48]); // n_kb
                mov(rax, ptr[rsp + 56]); // n_panels
                push(rbx); push(rsi); push(rdi); push(r12); push(r13);
                sub(rsp, 168);
                for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
                test(r11, r11); jz("done", T_NEAR);
                test(rax, rax); jz("done", T_NEAR);
                mov(rbx, rdx); mov(rsi, r8); mov(rdi, r9); mov(r12, r11); mov(r13, rax);
                L("pl");
                mov(rdx, rbx); mov(r8, rsi); mov(r9, rdi); mov(r11, r12);
                vxorps(ymm15, ymm15, ymm15);
                L("kl");
                prefetcht0(ptr[rcx + pf_dist]);
                vmovdqu(ymm14, ptr[rdx]);
                for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
                for (int i = 0; i < 8; ++i) {
                    vmovdqu(ymm8, ptr[rcx + 16 + i * 32]);
                    vpdpbusd(Ymm(i), ymm8, ymm14);
                }
                vpunpckldq(ymm8, ymm0, ymm1);  vpunpckhdq(ymm9, ymm0, ymm1);   vpaddd(ymm0, ymm8, ymm9);
                vpunpckldq(ymm10, ymm2, ymm3); vpunpckhdq(ymm11, ymm2, ymm3);  vpaddd(ymm2, ymm10, ymm11);
                vpunpcklqdq(ymm8, ymm0, ymm2); vpunpckhqdq(ymm9, ymm0, ymm2);  vpaddd(ymm0, ymm8, ymm9);
                vpunpckldq(ymm10, ymm4, ymm5); vpunpckhdq(ymm11, ymm4, ymm5);  vpaddd(ymm4, ymm10, ymm11);
                vpunpckldq(ymm8, ymm6, ymm7);  vpunpckhdq(ymm9, ymm6, ymm7);   vpaddd(ymm6, ymm8, ymm9);
                vpunpcklqdq(ymm10, ymm4, ymm6); vpunpckhqdq(ymm11, ymm4, ymm6); vpaddd(ymm4, ymm10, ymm11);
                vperm2i128(ymm1, ymm0, ymm4, 0x20);
                vperm2i128(ymm2, ymm0, ymm4, 0x31);
                vpaddd(ymm0, ymm1, ymm2);
                vpbroadcastd(ymm1, ptr[r9]);
                vpsubd(ymm0, ymm0, ymm1);
                vcvtdq2ps(ymm0, ymm0);
                vcvtph2ps(ymm1, ptr[rcx]);
                vbroadcastss(ymm2, ptr[r8]);
                vmulps(ymm1, ymm1, ymm2);
                vfmadd231ps(ymm15, ymm0, ymm1);
                add(rcx, 272); add(rdx, 32); add(r8, 4); add(r9, 4);
                dec(r11); jnz("kl", T_NEAR);
                vmovups(ptr[r10], ymm15);
                add(r10, 32);
                dec(r13); jnz("pl", T_NEAR);
                L("done");
                vzeroupper();
                for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
                add(rsp, 168);
                pop(r13); pop(r12); pop(rdi); pop(rsi); pop(rbx);
                ret();
            }
        };

        struct MultiDualGemv : Xbyak::CodeGenerator {
            MultiDualGemv(int pf_dist) : Xbyak::CodeGenerator(16384) {
                using namespace Xbyak;
                setDefaultEncoding(VexEncoding);
                mov(r10, ptr[rsp + 40]); // out
                mov(r11, ptr[rsp + 48]); // n_kb
                mov(rax, ptr[rsp + 56]); // n_panels (must be even for this test)
                push(rbx); push(rsi); push(rdi); push(r12); push(r13); push(r14); push(r15);
                sub(rsp, 168);
                for (int i = 6; i <= 15; ++i) vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
                shr(rax, 1);
                test(r11, r11); jz("done", T_NEAR);
                test(rax, rax); jz("done", T_NEAR);
                mov(rbx, rdx); mov(rsi, r8); mov(rdi, r9); mov(r12, r11); mov(r13, rax);
                imul(r15, r12, 272);
                L("pl");
                lea(rax, ptr[rcx + r15]);
                mov(rdx, rbx); mov(r8, rsi); mov(r9, rdi); mov(r11, r12);
                vxorps(ymm14, ymm14, ymm14);
                vxorps(ymm15, ymm15, ymm15);
                L("kl");
                prefetcht0(ptr[rcx + pf_dist]);
                prefetcht0(ptr[rax + pf_dist]);
                vmovdqu(ymm13, ptr[rdx]);
                vpbroadcastd(ymm11, ptr[r9]);
                vbroadcastss(ymm12, ptr[r8]);
                for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
                for (int i = 0; i < 8; ++i) {
                    vmovdqu(ymm8, ptr[rcx + 16 + i * 32]);
                    vpdpbusd(Ymm(i), ymm8, ymm13);
                }
                vpunpckldq(ymm8, ymm0, ymm1);   vpunpckhdq(ymm9, ymm0, ymm1);   vpaddd(ymm0, ymm8, ymm9);
                vpunpckldq(ymm10, ymm2, ymm3);  vpunpckhdq(ymm8, ymm2, ymm3);   vpaddd(ymm2, ymm10, ymm8);
                vpunpcklqdq(ymm8, ymm0, ymm2);  vpunpckhqdq(ymm9, ymm0, ymm2);  vpaddd(ymm0, ymm8, ymm9);
                vpunpckldq(ymm10, ymm4, ymm5);  vpunpckhdq(ymm8, ymm4, ymm5);   vpaddd(ymm4, ymm10, ymm8);
                vpunpckldq(ymm9, ymm6, ymm7);   vpunpckhdq(ymm10, ymm6, ymm7);  vpaddd(ymm6, ymm9, ymm10);
                vpunpcklqdq(ymm8, ymm4, ymm6);  vpunpckhqdq(ymm9, ymm4, ymm6);  vpaddd(ymm4, ymm8, ymm9);
                vperm2i128(ymm1, ymm0, ymm4, 0x20);
                vperm2i128(ymm2, ymm0, ymm4, 0x31);
                vpaddd(ymm0, ymm1, ymm2);
                vpsubd(ymm0, ymm0, ymm11);
                vcvtdq2ps(ymm0, ymm0);
                vcvtph2ps(ymm1, ptr[rcx]);
                vmulps(ymm1, ymm1, ymm12);
                vfmadd231ps(ymm14, ymm0, ymm1);

                for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
                for (int i = 0; i < 8; ++i) {
                    vmovdqu(ymm8, ptr[rax + 16 + i * 32]);
                    vpdpbusd(Ymm(i), ymm8, ymm13);
                }
                vpunpckldq(ymm8, ymm0, ymm1);   vpunpckhdq(ymm9, ymm0, ymm1);   vpaddd(ymm0, ymm8, ymm9);
                vpunpckldq(ymm10, ymm2, ymm3);  vpunpckhdq(ymm8, ymm2, ymm3);   vpaddd(ymm2, ymm10, ymm8);
                vpunpcklqdq(ymm8, ymm0, ymm2);  vpunpckhqdq(ymm9, ymm0, ymm2);  vpaddd(ymm0, ymm8, ymm9);
                vpunpckldq(ymm10, ymm4, ymm5);  vpunpckhdq(ymm8, ymm4, ymm5);   vpaddd(ymm4, ymm10, ymm8);
                vpunpckldq(ymm9, ymm6, ymm7);   vpunpckhdq(ymm10, ymm6, ymm7);  vpaddd(ymm6, ymm9, ymm10);
                vpunpcklqdq(ymm8, ymm4, ymm6);  vpunpckhqdq(ymm9, ymm4, ymm6);  vpaddd(ymm4, ymm8, ymm9);
                vperm2i128(ymm1, ymm0, ymm4, 0x20);
                vperm2i128(ymm2, ymm0, ymm4, 0x31);
                vpaddd(ymm0, ymm1, ymm2);
                vpsubd(ymm0, ymm0, ymm11);
                vcvtdq2ps(ymm0, ymm0);
                vcvtph2ps(ymm1, ptr[rax]);
                vmulps(ymm1, ymm1, ymm12);
                vfmadd231ps(ymm15, ymm0, ymm1);

                add(rcx, 272); add(rax, 272); add(rdx, 32); add(r8, 4); add(r9, 4);
                dec(r11); jnz("kl", T_NEAR);
                vmovups(ptr[r10], ymm14);
                vmovups(ptr[r10 + 32], ymm15);
                add(r10, 64);
                mov(rcx, rax);
                dec(r13); jnz("pl", T_NEAR);
                L("done");
                vzeroupper();
                for (int i = 6; i <= 15; ++i) vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
                add(rsp, 168);
                pop(r15); pop(r14); pop(r13); pop(r12); pop(rdi); pop(rsi); pop(rbx);
                ret();
            }
        };

        MultiFastGemv g_mf_1088(1088), g_mf_1632(1632);
        MultiDualGemv g_md_1088(1088), g_md_1632(1632), g_md_2176(2176);
        auto fn_mf_1088 = reinterpret_cast<GemvPanel8MultiFn>(*arena.finalize_code(g_mf_1088.getCode(), g_mf_1088.getSize()));
        auto fn_mf_1632 = reinterpret_cast<GemvPanel8MultiFn>(*arena.finalize_code(g_mf_1632.getCode(), g_mf_1632.getSize()));
        auto fn_md_1088 = reinterpret_cast<GemvPanel8MultiFn>(*arena.finalize_code(g_md_1088.getCode(), g_md_1088.getSize()));
        auto fn_md_1632 = reinterpret_cast<GemvPanel8MultiFn>(*arena.finalize_code(g_md_1632.getCode(), g_md_1632.getSize()));
        auto fn_md_2176 = reinterpret_cast<GemvPanel8MultiFn>(*arena.finalize_code(g_md_2176.getCode(), g_md_2176.getSize()));

        auto run_mgemv = [&](const char* label, GemvPanel8MultiFn fn, ComputePool& mp, bool dyn, bool use_e) {
            const uint64_t np_even = n_panels & ~1ull;
            auto work = [&](uint64_t b, uint64_t e, uint32_t) {
                fn(ptr_base + b * kPanelBytes, xqs.data(), xdx.data(), xs.data(), out.data() + b * 8, kKb, static_cast<size_t>(e - b));
            };
            if (dyn) mp.parallel_for_dynamic(np_even, 32, work, use_e);
            else mp.parallel_for_range(np_even, 2, work);
            double best = 0.0;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_ms();
                if (dyn) mp.parallel_for_dynamic(np_even, 32, work, use_e);
                else mp.parallel_for_range(np_even, 2, work);
                double dt = now_ms() - t0;
                double gbps = (static_cast<double>(np_even * kPanelBytes) / 1e9) / (dt / 1000.0);
                if (gbps > best) best = gbps;
            }
            std::printf("GEMV    [k=1024, 256MB] %-22s = %6.2f GB/s\n", label, best);
        };
        (void)fn_mf_1088; (void)fn_mf_1632; (void)fn_md_1088; (void)fn_md_1632; (void)fn_md_2176;
        run_mgemv("cur_multi_4P",       jk.gemv_panel8_multi, pool, false, false);
        ComputePool pool_auto;
        pool_auto.init(0, PowerProfile::Performance, true);
        run_mgemv("cur_multi_4P+4Edyn", jk.gemv_panel8_multi, pool_auto, true, true);

        // True DRAM test (zero L3 reuse): 28 consecutive 1024-panel (8.9 MB) slices = 250 MB across 28 barriers!
        auto run_dram_layers = [&](const char* label, GemvPanel8MultiFn fn, ComputePool& mp, bool dyn, bool use_e, uint64_t chunk) {
            constexpr uint64_t kLayerPanels = 1024; // ~8.9 MB distinct per layer -> 250 MB total > 12 MB L3
            auto do_pass = [&]() {
                for (int l = 0; l < 28; ++l) {
                    const uint64_t base_p = static_cast<uint64_t>(l) * kLayerPanels;
                    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
                        fn(ptr_base + (base_p + b) * kPanelBytes, xqs.data(), xdx.data(), xs.data(),
                           out.data() + (base_p + b) * 8, kKb, static_cast<size_t>(e - b));
                    };
                    if (dyn) mp.parallel_for_dynamic(kLayerPanels, chunk, work, use_e);
                    else mp.parallel_for_range(kLayerPanels, 1, work);
                }
            };
            do_pass();
            double best = 0.0;
            for (int r = 0; r < 5; ++r) {
                double t0 = now_ms();
                do_pass();
                double dt = now_ms() - t0;
                double gbps = (28.0 * static_cast<double>(kLayerPanels * kPanelBytes) / 1e9) / (dt / 1000.0);
                if (gbps > best) best = gbps;
            }
            std::printf("GEMV28x [8.9MB DRAM]     %-22s = %6.2f GB/s\n", label, best);
        };
        run_dram_layers("4P static",        jk.gemv_panel8_multi, pool, false, false, 1);
        run_dram_layers("4P dyn c=16",      jk.gemv_panel8_multi, pool, true,  false, 16);
        run_dram_layers("4P+4E dyn c=8",    jk.gemv_panel8_multi, pool_auto, true, true, 8);
        run_dram_layers("4P+4E dyn c=16",   jk.gemv_panel8_multi, pool_auto, true, true, 16);
        run_dram_layers("4P+4E dyn c=32",   jk.gemv_panel8_multi, pool_auto, true, true, 32);
        run_dram_layers("4P+4E dual16 c=16",fn_md_1632, pool_auto, true, true, 16);

        // 4. Isolated Prefill GEMM throughput (512 x 1024 -> 3072): 4 P-cores vs 8 (P+E) dynamic atomic work-steal
        Q8ActBatch act;
        std::vector<float> xf(512 * 1024, 0.25f);
        prepare_q8_activations(xf.data(), 512, 1024, act, &pool);
        std::vector<float> g_out(512 * 3072, 0.0f);
        const size_t g_panels = 3072 / 8;

        auto run_gemm_dyn = [&](uint32_t tc, const char* label) {
            ComputePool gp;
            gp.init(tc, PowerProfile::Performance, true);
            const double ops = 2.0 * 512.0 * 1024.0 * 3072.0; // 3.22 GOP
            double best_gops = 0.0;
            for (int r = 0; r < 5; ++r) {
                std::atomic<uint64_t> next_p{0};
                double t0 = now_ms();
                gp.parallel_for_threads([&](uint32_t, uint32_t) {
                    for (;;) {
                        uint64_t g0 = next_p.fetch_add(8, std::memory_order_relaxed);
                        if (g0 >= g_panels) break;
                        uint64_t g1 = (std::min)(static_cast<uint64_t>(g_panels), g0 + 8);
                        for (size_t tb = 0; tb < 512; tb += 24) {
                            size_t te = (std::min)(size_t(512), tb + 24);
                            size_t ntri = (te - tb) / 3;
                            for (uint64_t g = g0; g < g1; ++g) {
                                const uint8_t* wp = ptr_base + g * kPanelBytes;
                                if (ntri > 0) {
                                    GemmBatchArgs a0{wp, act.qs.data() + tb * 1024, act.dx.data() + tb * 32,
                                                     act.xsum128.data() + tb * 32, g_out.data() + tb * 3072 + g * 8,
                                                     32, 0, ntri, 1024, 32 * 4, 3072 * 4};
                                    jk.gemm_tile4x3(&a0);
                                    GemmBatchArgs a1 = a0; a1.out += 4; a1.half_idx = 1; jk.gemm_tile4x3(&a1);
                                }
                                for (size_t t = tb + ntri * 3; t < te; ++t) {
                                    jk.gemv_panel8(wp, act.qs.data() + t * 1024, act.dx.data() + t * 32,
                                                   act.xsum128.data() + t * 32, g_out.data() + t * 3072 + g * 8, 32);
                                }
                            }
                        }
                    }
                });
                double dt = now_ms() - t0;
                double gops = (ops / 1e9) / (dt / 1000.0);
                if (gops > best_gops) best_gops = gops;
            }
            std::printf("GEMM [512x1024->3072] %-18s = %6.1f GOP/s\n", label, best_gops);
        };
        run_gemm_dyn(4, "4P dynamic");
        run_gemm_dyn(6, "4P+2E dynamic");
        run_gemm_dyn(8, "4P+4E dynamic");
        run_gemm_dyn(12, "all-12 dynamic");
    }

    gov.free_arena(*ar);
    return 0;
}

// Prints the token ids of a text (like llama-tokenize), for checking chat templates and special tokens.
int cmd_tokenize(int argc, char** argv) {
    std::string model_path, text;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) text = argv[++i];
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: ramyainfer tokenize -m <model.packed|gguf> -p \"text\"\n");
        return 1;
    }
    const std::wstring w = utf8_to_wide(model_path);
    uint64_t hdr = 0;
    if (w.ends_with(L".packed")) {
        auto pf = PackedFile::open(w);
        if (!pf) { std::fprintf(stderr, "Cannot open %s\n", model_path.c_str()); return 1; }
        hdr = pf->footer.hdr_copy_off;
    }
    auto gf = GGUFFile::open(w, hdr);
    if (!gf) { std::fprintf(stderr, "Cannot read %s: %s\n", model_path.c_str(), gf.error().message.c_str()); return 1; }
    Tokenizer tok;
    if (auto r = tok.load_from_gguf(*gf); !r) { std::fprintf(stderr, "Tokenizer: %s\n", r.error().message.c_str()); return 1; }
    const std::vector<int32_t> ids = tok.encode(text, true);
    for (int32_t id : ids) std::printf("%6d -> '%s'\n", id, tok.decode_token(id).c_str());
    std::printf("%zu tokens\n", ids.size());
    return 0;
}

} // namespace

void print_usage() {
    std::printf(
        "ramyainfer - run AI language models on your own computer\n"
        "\n"
        "Everyday commands:\n"
        "  ramyainfer pull                  list models you can download\n"
        "  ramyainfer pull <name>           download one (example: ramyainfer pull qwen3.5-4b)\n"
        "  ramyainfer pull <owner>/<repo>   any GGUF model on Hugging Face (example: unsloth/Qwen3.5-4B-GGUF:Q8_0)\n"
        "  ramyainfer pull-mtp <model>      add the draft head of a Qwen3.5 model (4B+): faster, same answers\n"
        "  ramyainfer pull-dflash <model>   add the DFlash drafter (Qwen3.5 4B/9B/27B): code ~2x faster, same answers\n"
        "  ramyainfer login [token]         save a Hugging Face token, for private and gated models (logout: remove it)\n"
        "  ramyainfer models                every model on this computer (add <file or folder> / remove <path>)\n"
        "  ramyainfer chat                  chat in this window\n"
        "  ramyainfer web                   chat in your web browser\n"
        "  ramyainfer serve                 OpenAI-compatible server for other apps (http://127.0.0.1:8080/v1)\n"
        "  (add --help after any of these for options, e.g. ramyainfer chat --help)\n"
        "\n"
        "Tools:\n"
        "  run -m <model> [-p prompt] [-n max_tok] [-t threads] [--ctx 4096] [--isa auto|avx_vnni|avx2] [--mem-mode auto|ram|hybrid|stream] [--gpu auto|cuda|vk|off] [--speculate] [--draft MODEL] [--no-mtp] [--cache-type bf16|q8_0|q4_0] [--lora FILE[:scale]] [--profile]\n"
        "  bench -m <model> [-p 512] [-n 128] [-r 3] [-d 0] [-t 0] [--ctx 4096] [--isa auto|avx_vnni|avx2] [--mem-mode auto|ram|hybrid|stream] [--gpu auto|cuda|vk|off] [--mtp] [--cache-type bf16|q8_0|q4_0] [--lora FILE[:scale]] [--profile]\n"
        "  tokenize -m <model> -p <text>\n"
        "  pack [--inplace] <model.gguf> [out.packed]   |   unpack <model.packed> <out.gguf>\n"
        "  inspect <model>   |   probe   |   bench-hw   |   bench-io <large_file>\n");
}

int main(int argc, char** argv) {
#ifdef _WIN32
    // The C runtime hands argv over in the ANSI code page, which turns non-ASCII prompts and paths into '?'.
    // Re-read the command line as UTF-16 and convert to UTF-8 (what every other part of the program expects).
    static std::vector<std::string> u8_args;
    static std::vector<char*> u8_argv;
    {
        int wargc = 0;
        if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc)) {
            u8_args.resize(static_cast<size_t>(wargc));
            for (int i = 0; i < wargc; ++i) {
                const int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
                std::string a(n > 0 ? static_cast<size_t>(n - 1) : 0, '\0');
                if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, a.data(), n, nullptr, nullptr);
                u8_args[static_cast<size_t>(i)] = std::move(a);
            }
            LocalFree(wargv);
            for (auto& a : u8_args) u8_argv.push_back(a.data());
            u8_argv.push_back(nullptr);
            argc = wargc;
            argv = u8_argv.data();
        }
    }
    // Stay out of the way of the person using the PC: run below normal priority unless asked otherwise
    // (--priority low|normal|high anywhere on the command line, or RI_PRIORITY). An idle PC loses no speed;
    // a busy one gets its foreground apps served first.
    {
        std::string pr = "low";
        if (const char* ev = std::getenv("RI_PRIORITY")) pr = ev;
        int out = 1;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--priority") == 0 && i + 1 < argc) { pr = argv[++i]; continue; }
            argv[out++] = argv[i];
        }
        argv[out] = nullptr;
        argc = out;
        const DWORD cls = (pr == "high") ? ABOVE_NORMAL_PRIORITY_CLASS
                        : (pr == "normal") ? NORMAL_PRIORITY_CLASS : BELOW_NORMAL_PRIORITY_CLASS;
        SetPriorityClass(GetCurrentProcess(), cls);
    }
#endif
    if (argc < 2) {
        if (launched_from_explorer()) {
            // Double-clicked: go straight to a chat (offering to download a model first if there is none).
            ChatOptions co;
            co.offer_download = true;
            const int rc = run_chat(co);
            std::printf("\nPress Enter to close this window.");
            std::fflush(stdout);
            std::getchar();
            return rc;
        }
        print_usage();
        return 0;
    }
    std::string cmd = argv[1];
    if (cmd == "probe") return cmd_probe();
    if (cmd == "inspect" && argc >= 3) return cmd_inspect(utf8_to_wide(argv[2]));
    if (cmd == "pack") return cmd_pack(argc, argv);
    if (cmd == "unpack") return cmd_unpack(argc, argv);
    if (cmd == "bench-io" && argc >= 3) return cmd_bench_io(utf8_to_wide(argv[2]));
    if (cmd == "bench-hw") return cmd_bench_hw(argc, argv);
    if (cmd == "run") return cmd_run(argc, argv);
    if (cmd == "bench") return cmd_bench(argc, argv);
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv, false);
    if (cmd == "web") return cmd_serve(argc, argv, true);
    if (cmd == "chat") return cmd_chat(argc, argv);
    if (cmd == "pull" || cmd == "download") return cmd_pull(argc, argv);
    if (cmd == "pull-mtp") return cmd_pull_mtp(argc, argv);
    if (cmd == "pull-dflash") return cmd_pull_dflash(argc, argv);
    if (cmd == "models") return cmd_models(argc, argv);
    if (cmd == "login") return cmd_login(argc, argv);
    if (cmd == "logout") return cmd_logout();
    if (cmd == "help" || cmd == "-h" || cmd == "--help") { print_usage(); return 0; }
    if (cmd == "tokenize") return cmd_tokenize(argc, argv);

    std::fprintf(stderr, "Unknown command or missing arguments: %s\n", cmd.c_str());
    return 1;
}
