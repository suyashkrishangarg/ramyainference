#include "core/types.hpp"
#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "core/sha256.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "memory_gov/memory_gov.hpp"
#include "win32_io/io_engine.hpp"

#include "platform/os.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <vector>

using namespace winfer;

namespace {

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);        \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

uint64_t filetime_to_u64(const FILETIME& ft) {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
}

// Writes a valid synthetic multi-layer GGUF file (Q8_0 matrices + F32 norms + alignment)
// for fast 1,000-trial crash-recovery testing.
Result<void> write_synthetic_gguf(const std::wstring& path, uint32_t seed) {
    struct TensorSpec {
        std::string name;
        GGMLType type;
        uint64_t cols;
        uint64_t rows;
    };
    std::vector<TensorSpec> specs = {
        {"token_embd.weight", GGMLType::Q8_0, 64, 32},
        {"output.weight",     GGMLType::Q8_0, 64, 32},
    };
    for (int l = 0; l < 4; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "attn_norm.weight", GGMLType::F32, 64, 1});
        specs.push_back({p + "attn_q.weight",    GGMLType::Q8_0, 64, 16});
        specs.push_back({p + "ffn_gate.weight",  GGMLType::Q8_0, 64, 24});
        specs.push_back({p + "ffn_down.weight",  GGMLType::Q8_0, 64, 16});
    }

    std::vector<uint8_t> hdr;
    auto push_bytes = [&](const void* d, size_t n) {
        const auto* p = static_cast<const uint8_t*>(d);
        hdr.insert(hdr.end(), p, p + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_str = [&](std::string_view s) {
        push_u64(s.size());
        push_bytes(s.data(), s.size());
    };

    push_bytes("GGUF", 4);
    push_u32(3);
    push_u64(specs.size());
    push_u64(1); // 1 KV
    push_str("general.architecture");
    push_u32(static_cast<uint32_t>(GGUFValType::STRING));
    push_str("qwen3");

    uint64_t rel = 0;
    std::vector<uint64_t> rels;
    for (const auto& s : specs) {
        push_str(s.name);
        uint32_t nd = s.rows > 1 ? 2u : 1u;
        push_u32(nd);
        push_u64(s.cols);
        if (nd == 2) push_u64(s.rows);
        push_u32(static_cast<uint32_t>(s.type));
        push_u64(rel);
        rels.push_back(rel);
        uint64_t dims[2]{s.cols, s.rows};
        uint64_t sz = ggml_tensor_bytes(s.type, dims, nd);
        rel = align_up(rel + sz, 32);
    }

    const uint64_t data_off = align_up(hdr.size(), 32);
    hdr.resize(data_off, 0);

    std::mt19937 rng(seed);
    std::vector<uint8_t> payload(rel, 0);
    for (size_t i = 0; i < specs.size(); ++i) {
        uint64_t dims[2]{specs[i].cols, specs[i].rows};
        size_t sz = ggml_tensor_bytes(specs[i].type, dims, specs[i].rows > 1 ? 2u : 1u);
        for (size_t j = 0; j < sz; ++j) {
            payload[rels[i] + j] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }

    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return fail("Cannot create synthetic GGUF");
    DWORD w = 0;
    WriteFile(h, hdr.data(), static_cast<DWORD>(hdr.size()), &w, nullptr);
    WriteFile(h, payload.data(), static_cast<DWORD>(payload.size()), &w, nullptr);
    CloseHandle(h);
    return {};
}

int test_cpu_and_jit() {
    auto cpu = probe_cpu_features();
    std::printf("[1] CPU: %s | tier: %s | AVX2=%d VNNI=%d\n",
                cpu.brand.c_str(), isa_tier_name(cpu.best_tier), cpu.avx2, cpu.avx_vnni);
    CHECK(cpu.sse42, "Expected SSE4.2");

    JitCodeArena arena;
    CHECK(arena.init(1024 * 1024).has_value(), "JitCodeArena init");
    auto fn_r = emit_dot_f32_smoke_kernel(arena, cpu.avx2 && cpu.fma);
    CHECK(fn_r.has_value(), "emit_dot_f32_smoke_kernel");

    using DotFn = float(*)(const float*, const float*, size_t);
    auto fn = reinterpret_cast<DotFn>(*fn_r);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t n : {0u, 1u, 3u, 7u, 8u, 9u, 17u, 64u, 259u, 1025u}) {
        std::vector<float> a(n), b(n);
        double ref = 0.0;
        for (size_t i = 0; i < n; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
            ref += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        float got = fn(a.data(), b.data(), n);
        CHECK(std::fabs(static_cast<double>(got) - ref) < 1e-3, "JIT dot product mismatch");
    }
    std::printf("    PASS: Xbyak W^X JIT dot-product verified across 10 sizes\n");
    return 0;
}

int test_thread_pool_and_idle() {
    ComputePool pool;
    CHECK(pool.init(0, PowerProfile::Balanced, true).has_value(), "ComputePool init");
    const uint32_t nt = pool.num_threads();
    std::printf("[2] ComputePool threads (P-cores): %u\n", nt);

    constexpr size_t N = 4096;
    std::vector<uint64_t> out(N, 0);
    pool.parallel_for_range(N, 64, [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t i = b; i < e; ++i) out[i] = i * 3 + 7;
    });
    for (size_t i = 0; i < N; ++i) {
        CHECK(out[i] == i * 3 + 7, "parallel_for_range result mismatch");
    }

    // Wait past the 50 us spin window so workers park on WaitOnAddress, then measure 500 ms idle CPU
    Sleep(50);
    FILETIME ct0{}, et0{}, kt0{}, ut0{};
    FILETIME ct1{}, et1{}, kt1{}, ut1{};
    GetProcessTimes(GetCurrentProcess(), &ct0, &et0, &kt0, &ut0);
    Sleep(500);
    GetProcessTimes(GetCurrentProcess(), &ct1, &et1, &kt1, &ut1);

    const uint64_t cpu_100ns = (filetime_to_u64(kt1) - filetime_to_u64(kt0)) +
                               (filetime_to_u64(ut1) - filetime_to_u64(ut0));
    const double cpu_ms = static_cast<double>(cpu_100ns) / 10000.0;
    const double idle_pct = (cpu_ms / 500.0) * 100.0;
    std::printf("    PASS: Idle CPU over 500 ms = %.3f ms (%.3f%%)\n", cpu_ms, idle_pct);
    CHECK(idle_pct < 1.0, "Idle CPU exceeded 1%");
    return 0;
}

int test_win32_io() {
    IoEngine io;
    CHECK(io.init(256, true).has_value(), "IoEngine init");
    auto caps = io.capabilities();
    std::printf("[3] IoEngine IoRing=%d (ver=%u, write=%d, flush=%d)\n",
                caps.ioring_available, caps.max_version, caps.ioring_write_supported, caps.ioring_flush_supported);

    const std::wstring test_file = L"test_io_tmp.bin";
    const size_t file_sz = 4 * 1024 * 1024;
    void* src = VirtualAlloc(nullptr, file_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    void* dst = VirtualAlloc(nullptr, file_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(src && dst, "VirtualAlloc aligned I/O buffers");

    auto* sp = static_cast<uint32_t*>(src);
    for (size_t i = 0; i < file_sz / 4; ++i) sp[i] = static_cast<uint32_t>(i * 2654435761u);

    {
        HANDLE h = CreateFileW(test_file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                               FILE_FLAG_NO_BUFFERING, nullptr);
        CHECK(h != INVALID_HANDLE_VALUE, "Create temp unbuffered file");
        DWORD w = 0;
        CHECK(WriteFile(h, src, static_cast<DWORD>(file_sz), &w, nullptr) && w == file_sz, "Write test I/O file");
        CloseHandle(h);
    }

    auto fd_r = io.open_file(test_file, true);
    CHECK(fd_r.has_value(), "IoEngine open_file");
    int fd = *fd_r;
    CHECK(io.register_buffers({{dst, static_cast<uint32_t>(file_sz)}}).has_value(), "register_buffers");

    std::vector<IoReadRequest> reqs;
    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t chunk = 512 * 1024;
        uint32_t off = i * chunk;
        reqs.push_back(IoReadRequest{
            static_cast<uint8_t*>(dst) + off,
            off,
            chunk,
            (i % 2 == 0) ? IoPriority::P0_Demand : IoPriority::P2_Speculative,
            i
        });
    }
    CHECK(io.read_batch(fd, reqs, 8).has_value(), "read_batch");
    CHECK(std::memcmp(src, dst, file_sz) == 0, "Unbuffered IoRing read data mismatch");

    // Test read-only unbuffered async split begin_read_batch / finish_read_batch with multi-wave QD + overlapped CPU work
    std::memset(dst, 0, file_sz);
    auto fd_ro_r = io.open_file(test_file, false);
    CHECK(fd_ro_r.has_value(), "IoEngine open_file read-only");
    int fd_ro = *fd_ro_r;
    AsyncReadBatch empty_batch;
    CHECK(io.begin_read_batch(fd_ro, {}, empty_batch, 4).has_value(), "begin_read_batch empty");
    CHECK(io.finish_read_batch(empty_batch).has_value(), "finish_read_batch empty");

    AsyncReadBatch async_batch;
    CHECK(io.begin_read_batch(fd_ro, reqs, async_batch, 4).has_value(), "begin_read_batch");
    volatile uint64_t cpu_acc = 0;
    for (size_t i = 0; i < file_sz / 4; ++i) cpu_acc ^= sp[i];
    (void)cpu_acc;
    CHECK(io.finish_read_batch(async_batch).has_value(), "finish_read_batch");
    CHECK(std::memcmp(src, dst, file_sz) == 0, "Async split IoRing overlapped read mismatch");
    io.close_file(fd_ro);

    // Test aligned write + flush
    sp[0] ^= 0x12345678u;
    CHECK(io.write_aligned(fd, 0, 4096, src, true).has_value(), "write_aligned");
    std::memset(dst, 0, 4096);
    CHECK(io.read_aligned(fd, 0, 4096, dst).has_value(), "read_aligned after write");
    CHECK(std::memcmp(src, dst, 4096) == 0, "Aligned write/read verify mismatch");

    io.close_file(fd);
    VirtualFree(src, 0, MEM_RELEASE);
    VirtualFree(dst, 0, MEM_RELEASE);
    DeleteFileW(test_file.c_str());
    std::printf("    PASS: Unbuffered IoRing P0-P3 read/write verified\n");
    return 0;
}

int test_memory_governor() {
    MemoryGovernor gov;
    auto snap_r = gov.init();
    CHECK(snap_r.has_value(), "MemoryGovernor init");
    const auto s = *snap_r;
    std::printf("[4] MemoryGovernor H_ram=%.2f GiB | B_ram=%.2f GiB | Commit=%.2f/%.2f GiB\n",
                s.headroom_ram / (1024.0 * 1024 * 1024),
                s.budget_ram / (1024.0 * 1024 * 1024),
                s.commit_total / (1024.0 * 1024 * 1024),
                s.commit_limit / (1024.0 * 1024 * 1024));

    auto hot = gov.alloc_hot_arena(8 * 1024 * 1024, true);
    CHECK(hot.has_value(), "alloc_hot_arena");
    auto cache = gov.alloc_cache_arena(8 * 1024 * 1024);
    CHECK(cache.has_value(), "alloc_cache_arena");

    std::memset(cache->base, 0xA5, cache->size);
#ifdef _WIN32
    CHECK(gov.offer_cache(*cache), "OfferVirtualMemory");
#else
    CHECK(!gov.offer_cache(*cache), "offer_cache must report unsupported on Linux (no keep/discard answer)");
#endif
    (void)gov.reclaim_cache(*cache);

    // State-machine fault-injection checks + real memory-ballast probe
    std::vector<GovState> transitions;
    gov.set_shed_callback([&](GovState st) { transitions.push_back(st); });

    MemorySnapshot sim = s;
    sim.avail_phys = s.headroom_ram + s.hysteresis / 2;
    CHECK(gov.evaluate_transition(sim) == GovState::Tight, "Expected TIGHT state");
    sim.avail_phys = s.headroom_ram - (100ull * 1024 * 1024);
    CHECK(gov.evaluate_transition(sim) == GovState::Shed, "Expected SHED state");
    sim.avail_phys = s.headroom_ram / 3;
    CHECK(gov.evaluate_transition(sim) == GovState::Emergency, "Expected EMERGENCY state");
    sim.avail_phys = s.headroom_ram + 3 * s.hysteresis;
    CHECK(gov.evaluate_transition(sim, 10) == GovState::Steady, "Expected RECOVER->STEADY after 10s");
    CHECK(transitions.size() == 3, "Expected 3 shed callbacks");

    // Real ballast allocation test: allocate temporary ballast while ensuring governor stays responsive
    const size_t ballast_sz = 256 * 1024 * 1024;
    void* ballast = VirtualAlloc(nullptr, ballast_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (ballast) {
        volatile uint8_t* bp = static_cast<volatile uint8_t*>(ballast);
        for (size_t off = 0; off < ballast_sz; off += 4096) bp[off] = 1;
        auto after_ballast = gov.sample();
        CHECK(after_ballast.avail_phys >= after_ballast.headroom_ram, "System dropped below H_ram during 256MB ballast");
        VirtualFree(ballast, 0, MEM_RELEASE);
    }

    gov.free_arena(*hot);
    gov.free_arena(*cache);
    std::printf("    PASS: Hot/Offerable arenas, state machine, and ballast test verified (%s)\n",
                arena_kind_name(hot->kind));
    return 0;
}

int test_real_qwen_pack_and_unpack() {
    // Real-model round trip without keeping a .gguf on disk: packed -> GGUF -> packed -> GGUF, all byte-identical.
    const std::wstring packed_path = L"models/Qwen3.5-0.8B-Q8_0.packed";
    if (GetFileAttributesW(packed_path.c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::printf("[5] SKIP: models/Qwen3.5-0.8B-Q8_0.packed not found\n");
        return 0;
    }
    const std::wstring gguf1 = L"models/_rt_test.gguf";
    const std::wstring packed2 = L"models/_rt_test.packed";
    const std::wstring gguf2 = L"models/_rt_test2.gguf";

    auto u1 = unpack_to_gguf(packed_path, gguf1);
    CHECK(u1.has_value(), u1 ? "ok" : u1.error().message.c_str());
    auto sha1 = sha256_file(gguf1);
    CHECK(sha1.has_value() && *sha1 == u1->source_sha256, "Unpacked GGUF SHA-256 != recorded source SHA-256");
    auto gf = GGUFFile::open(gguf1);
    CHECK(gf.has_value(), "GGUFFile::open(unpacked Qwen3.5-0.8B)");
    std::printf("[5] Qwen3.5-0.8B-Q8_0: %llu tensors, %llu bytes, sha256=%s\n",
                gf->tensor_count, gf->file_bytes, sha256_hex(*sha1).substr(0, 16).c_str());

    auto pst = pack_gguf_sidecar(gguf1, packed2);
    CHECK(pst.has_value(), pst ? "ok" : pst.error().message.c_str());
    CHECK(pst->source_sha256 == *sha1, "Sidecar pack SHA-256 mismatch");
    auto u2 = unpack_to_gguf(packed2, gguf2);
    CHECK(u2.has_value(), u2 ? "ok" : u2.error().message.c_str());
    auto sha2 = sha256_file(gguf2);
    CHECK(sha2.has_value() && *sha2 == *sha1, "Re-packed then unpacked GGUF SHA-256 != original!");

    DeleteFileW(gguf1.c_str());
    DeleteFileW(packed2.c_str());
    DeleteFileW(gguf2.c_str());
    std::printf("    PASS: packed -> GGUF -> packed -> GGUF byte-identical on Qwen3.5-0.8B-Q8_0 (%u groups)\n",
                pst->n_groups);
    return 0;
}

int test_1000_kill_during_pack_trials() {
    std::printf("[6] Running 1,000 kill-during-pack fault-injection trials...\n");
    const std::wstring base_gguf = L"test_synth_base.gguf";
    const std::wstring work_gguf = L"test_synth_work.gguf";
    const std::wstring work_packed = L"test_synth_work.packed";
    const std::wstring work_journal = work_gguf + L".wpkj";

    CHECK(write_synthetic_gguf(base_gguf, 12345).has_value(), "write_synthetic_gguf");
    auto base_sha = sha256_file(base_gguf);
    CHECK(base_sha.has_value(), "sha256_file(base_gguf)");

    // First discover total fault steps in a clean inplace run
    uint32_t max_steps = 0;
    CHECK(CopyFileW(base_gguf.c_str(), work_gguf.c_str(), FALSE), "CopyFileW");
    auto dry = pack_gguf_inplace(work_gguf, work_packed, [&](uint32_t s) {
        max_steps = (std::max)(max_steps, s);
        return true;
    });
    CHECK(dry.has_value(), "Dry inplace pack");
    DeleteFileW(work_packed.c_str());

    std::mt19937 rng(777);
    uint32_t completed_count = 0;
    uint32_t rolled_back_count = 0;

    for (int trial = 0; trial < 1000; ++trial) {
        DeleteFileW(work_gguf.c_str());
        DeleteFileW(work_packed.c_str());
        DeleteFileW(work_journal.c_str());
        CHECK(CopyFileW(base_gguf.c_str(), work_gguf.c_str(), FALSE), "Trial CopyFileW");

        const uint32_t kill_step = (trial % max_steps) + 1;
        auto pr = pack_gguf_inplace(work_gguf, work_packed, [&](uint32_t s) {
            return s < kill_step; // abort right at kill_step
        });
        CHECK(!pr.has_value(), "Expected simulated crash abort");

        auto rec = recover_inplace_journal(work_gguf, work_packed);
        CHECK(rec.has_value(), rec ? "ok" : rec.error().message.c_str());
        if (*rec) {
            // Completed cleanly to work_packed: verify unpack restores base_sha!
            const std::wstring rt = L"test_synth_rt.gguf";
            auto ur = unpack_to_gguf(work_packed, rt);
            CHECK(ur.has_value() && ur->source_sha256 == *base_sha, "Completed trial unpack SHA mismatch");
            DeleteFileW(rt.c_str());
            ++completed_count;
        } else {
            // Rolled back cleanly to work_gguf: verify SHA == base_sha!
            auto cur_sha = sha256_file(work_gguf);
            CHECK(cur_sha.has_value() && *cur_sha == *base_sha, "Rolled-back GGUF SHA mismatch");
            ++rolled_back_count;
        }
    }

    DeleteFileW(base_gguf.c_str());
    DeleteFileW(work_gguf.c_str());
    DeleteFileW(work_packed.c_str());
    DeleteFileW(work_journal.c_str());

    std::printf("    PASS: 1,000/1,000 kill-during-pack trials verified (%u rolled back, %u completed, 0 corruptions)\n",
                rolled_back_count, completed_count);
    return 0;
}

} // namespace

int main() {
    std::printf("=== winfer Slice 1 Automated Gate Suite ===\n");
    if (test_cpu_and_jit() != 0) return 1;
    if (test_thread_pool_and_idle() != 0) return 1;
    if (test_win32_io() != 0) return 1;
    if (test_memory_governor() != 0) return 1;
    if (test_real_qwen_pack_and_unpack() != 0) return 1;
    if (test_1000_kill_during_pack_trials() != 0) return 1;
    std::printf("=== ALL SLICE 1 GATES PASSED ===\n");
    return 0;
}
