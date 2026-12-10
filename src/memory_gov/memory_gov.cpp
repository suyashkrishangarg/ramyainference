#include "memory_gov/memory_gov.hpp"

#include "platform/os.hpp"
#ifdef _WIN32
#include <dxgi1_4.h>
#else
#include "platform/posix_util.hpp"
#include <cstdio>
#include <sys/mman.h>
#endif
#include <algorithm>
#include <cstring>

namespace winfer {

#ifdef _WIN32
namespace {

using OfferVirtualMemoryFn = DWORD(WINAPI*)(PVOID, SIZE_T, OFFER_PRIORITY);
using ReclaimVirtualMemoryFn = DWORD(WINAPI*)(void const*, SIZE_T);

OfferVirtualMemoryFn get_offer_vm() {
    static auto fn = reinterpret_cast<OfferVirtualMemoryFn>(
        GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "OfferVirtualMemory"));
    return fn;
}

ReclaimVirtualMemoryFn get_reclaim_vm() {
    static auto fn = reinterpret_cast<ReclaimVirtualMemoryFn>(
        GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "ReclaimVirtualMemory"));
    return fn;
}

bool check_lock_memory_privilege() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    LUID luid{};
    if (!LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &luid)) {
        CloseHandle(token);
        return false;
    }
    PRIVILEGE_SET ps{};
    ps.PrivilegeCount = 1;
    ps.Control = PRIVILEGE_SET_ALL_NECESSARY;
    ps.Privilege[0].Luid = luid;
    ps.Privilege[0].Attributes = 0;
    BOOL has = FALSE;
    PrivilegeCheck(token, &ps, &has);
    CloseHandle(token);
    return has != FALSE;
}

void query_dxgi_vram(MemorySnapshot& snap) {
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
        return;
    }
    IDXGIAdapter1* best_adp = nullptr;
    uint64_t best_vram = 0;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* adp = nullptr;
        if (factory->EnumAdapters1(i, &adp) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adp->GetDesc1(&desc))) {
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 && desc.DedicatedVideoMemory >= best_vram) {
                if (best_adp) best_adp->Release();
                best_adp = adp;
                best_vram = desc.DedicatedVideoMemory;
                snap.gpu_name = desc.Description;
                snap.dedicated_vram = desc.DedicatedVideoMemory;
                IDXGIOutput* out = nullptr;
                snap.vram_display_attached = (adp->EnumOutputs(0, &out) == S_OK);
                if (out) out->Release();
            } else {
                adp->Release();
            }
        } else {
            adp->Release();
        }
    }
    if (best_adp) {
        IDXGIAdapter3* adp3 = nullptr;
        if (SUCCEEDED(best_adp->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adp3))) && adp3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                snap.has_dxgi_gpu = true;
                snap.dxgi_budget = info.Budget;
                snap.dxgi_usage = info.CurrentUsage;
                snap.headroom_vram = snap.vram_display_attached ? (1024ull * 1024 * 1024) : (512ull * 1024 * 1024);
                uint64_t cap = (std::min)(snap.dxgi_budget, snap.dedicated_vram);
                uint64_t ctx_overhead = 256ull * 1024 * 1024;
                snap.budget_vram = cap > (snap.headroom_vram + ctx_overhead)
                                       ? (cap - snap.headroom_vram - ctx_overhead)
                                       : 0;
            }
            adp3->Release();
        }
        best_adp->Release();
    }
    factory->Release();
}

} // namespace
#endif

const char* gov_state_name(GovState s) {
    switch (s) {
        case GovState::Probe:     return "PROBE";
        case GovState::Plan:      return "PLAN";
        case GovState::Load:      return "LOAD";
        case GovState::Steady:    return "STEADY";
        case GovState::Tight:     return "TIGHT";
        case GovState::Shed:      return "SHED";
        case GovState::Emergency: return "EMERGENCY";
        case GovState::Recover:   return "RECOVER";
        case GovState::IdleTrim:  return "IDLE_TRIM";
        default:                  return "UNKNOWN";
    }
}

const char* arena_kind_name(ArenaKind k) {
    switch (k) {
        case ArenaKind::HotLargePages:  return "hot_large_pages";
        case ArenaKind::Hot4KHardMin:   return "hot_4k_hard_ws_min";
        case ArenaKind::CacheOfferable: return "cache_offerable";
        case ArenaKind::StreamingOnly:  return "streaming_only";
        default:                        return "unknown";
    }
}

MemoryGovernor::~MemoryGovernor() {
    shutdown();
}

#ifndef _WIN32
namespace {
// /proc/meminfo value in bytes (0 if absent).
uint64_t meminfo_bytes(const char* key) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t out = 0;
    const size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, klen) == 0 && line[klen] == ':') {
            unsigned long long kb = 0;
            if (std::sscanf(line + klen + 1, "%llu", &kb) == 1) out = kb * 1024ull;
            break;
        }
    }
    std::fclose(f);
    return out;
}
bool strict_overcommit() {
    FILE* f = std::fopen("/proc/sys/vm/overcommit_memory", "r");
    if (!f) return false;
    int v = 0;
    const bool ok = std::fscanf(f, "%d", &v) == 1;
    std::fclose(f);
    return ok && v == 2;
}
} // namespace

Result<MemorySnapshot> MemoryGovernor::init(uint64_t desktop_headroom_override) {
    shutdown();
    headroom_override_ = desktop_headroom_override;
    state_ = GovState::Probe;
    auto snap = sample();
    avail_start_ = snap.avail_phys;
    own_start_ = snap.own_working_set;
    snap = sample();
    state_ = GovState::Plan;
    return snap;
}

void MemoryGovernor::shutdown() {}

MemorySnapshot MemoryGovernor::sample() {
    MemorySnapshot s{};
    s.total_phys = meminfo_bytes("MemTotal");
    s.avail_phys = meminfo_bytes("MemAvailable");
    if (strict_overcommit()) { // only then is CommitLimit enforced by the kernel
        s.commit_total = meminfo_bytes("Committed_AS");
        s.commit_limit = meminfo_bytes("CommitLimit");
    }
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        s.own_working_set = pmc.WorkingSetSize;
        s.own_private_bytes = pmc.PrivateUsage;
    }
    // A server/notebook has no desktop to protect, but the OS and page cache still need room.
    const uint64_t min_h = 1024ull * 1024 * 1024;
    const uint64_t ten_pct = s.total_phys / 10;
    s.headroom_ram = headroom_override_ > 0 ? headroom_override_ : (std::max)(min_h, ten_pct);
    s.hysteresis = (std::max<uint64_t>)(256ull * 1024 * 1024, s.total_phys / 50);
    s.low_mem_signal = s.avail_phys < s.total_phys / 20;
    s.high_mem_signal = s.avail_phys > s.total_phys / 2;

    const uint64_t avail0 = avail_start_ > 0 ? avail_start_ : s.avail_phys;
    const uint64_t own0 = own_start_ > 0 ? own_start_ : s.own_working_set;
    const uint64_t cap0 = static_cast<uint64_t>(0.90 * static_cast<double>(avail0)) + own0;
    const uint64_t now_plus_own = s.avail_phys + s.own_working_set;
    const uint64_t cap_now = now_plus_own > s.headroom_ram ? (now_plus_own - s.headroom_ram) : 0;
    s.budget_ram = (std::min)(cap0, cap_now);
    s.large_page_privilege = false;
    s.large_page_min = 0;
    return s;
}
#else
Result<MemorySnapshot> MemoryGovernor::init(uint64_t desktop_headroom_override) {
    shutdown();
    headroom_override_ = desktop_headroom_override;
    low_notify_ = CreateMemoryResourceNotification(LowMemoryResourceNotification);
    high_notify_ = CreateMemoryResourceNotification(HighMemoryResourceNotification);
    state_ = GovState::Probe;

    auto snap = sample();
    avail_start_ = snap.avail_phys;
    own_start_ = snap.own_working_set;
    snap = sample(); // recompute B_ram with start anchor
    state_ = GovState::Plan;
    return snap;
}

void MemoryGovernor::shutdown() {
    if (low_notify_) {
        CloseHandle(static_cast<HANDLE>(low_notify_));
        low_notify_ = nullptr;
    }
    if (high_notify_) {
        CloseHandle(static_cast<HANDLE>(high_notify_));
        high_notify_ = nullptr;
    }
}

MemorySnapshot MemoryGovernor::sample() {
    MemorySnapshot s{};
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        s.total_phys = ms.ullTotalPhys;
        s.avail_phys = ms.ullAvailPhys;
    }

    PERFORMANCE_INFORMATION pi{};
    pi.cb = sizeof(pi);
    if (GetPerformanceInfo(&pi, sizeof(pi))) {
        s.commit_total = static_cast<uint64_t>(pi.CommitTotal) * pi.PageSize;
        s.commit_limit = static_cast<uint64_t>(pi.CommitLimit) * pi.PageSize;
    }

    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        s.own_working_set = pmc.WorkingSetSize;
        s.own_private_bytes = pmc.PrivateUsage;
    }

    if (low_notify_) {
        BOOL val = FALSE;
        if (QueryMemoryResourceNotification(static_cast<HANDLE>(low_notify_), &val)) s.low_mem_signal = (val != FALSE);
    }
    if (high_notify_) {
        BOOL val = FALSE;
        if (QueryMemoryResourceNotification(static_cast<HANDLE>(high_notify_), &val)) s.high_mem_signal = (val != FALSE);
    }

    // Desktop headroom so the PC stays usable while a model runs: at least 2 GiB, 1/8 of RAM on bigger machines.
    const uint64_t min_h = 2048ull * 1024 * 1024;
    const uint64_t ten_pct = s.total_phys / 8;
    s.headroom_ram = headroom_override_ > 0 ? headroom_override_ : (std::max)(min_h, ten_pct);
    s.hysteresis = (std::max<uint64_t>)(256ull * 1024 * 1024, s.total_phys / 50);

    const uint64_t avail0 = avail_start_ > 0 ? avail_start_ : s.avail_phys;
    const uint64_t own0 = own_start_ > 0 ? own_start_ : s.own_working_set;
    const uint64_t cap0 = static_cast<uint64_t>(0.90 * static_cast<double>(avail0)) + own0;
    const uint64_t now_plus_own = s.avail_phys + s.own_working_set;
    const uint64_t cap_now = now_plus_own > s.headroom_ram ? (now_plus_own - s.headroom_ram) : 0;
    s.budget_ram = (std::min)(cap0, cap_now);

    s.large_page_privilege = check_lock_memory_privilege();
    s.large_page_min = s.large_page_privilege ? GetLargePageMinimum() : 0;

    query_dxgi_vram(s);
    return s;
}
#endif

GovState MemoryGovernor::evaluate_transition(const MemorySnapshot& snap, uint64_t steady_high_seconds) {
    const uint64_t H = snap.headroom_ram;
    const uint64_t d = snap.hysteresis;
    const bool commit_critical = (snap.commit_limit > 0) &&
                                 (snap.commit_total + (512ull * 1024 * 1024) >= snap.commit_limit);

    if (snap.avail_phys < H / 2 || commit_critical) {
        state_ = GovState::Emergency;
    } else if (snap.avail_phys < H) {
        state_ = GovState::Shed;
    } else if (snap.low_mem_signal || snap.avail_phys < H + d) {
        if (state_ != GovState::Shed && state_ != GovState::Emergency) {
            state_ = GovState::Tight;
        } else {
            state_ = GovState::Recover;
        }
    } else if (state_ == GovState::Shed || state_ == GovState::Emergency || state_ == GovState::Recover) {
        if (snap.avail_phys > H + 2 * d && steady_high_seconds >= 10) {
            state_ = GovState::Steady;
        } else {
            state_ = GovState::Recover;
        }
    } else {
        state_ = GovState::Steady;
    }

    if (shed_cb_ && (state_ == GovState::Tight || state_ == GovState::Shed || state_ == GovState::Emergency)) {
        shed_cb_(state_);
    }
    return state_;
}

bool MemoryGovernor::check_commit_safe(const MemorySnapshot& snap, uint64_t planned_bytes) const {
    if (snap.commit_limit == 0) return true;
    const uint64_t margin = 128ull * 1024 * 1024;
    if (snap.commit_limit > margin && snap.commit_total + planned_bytes <= snap.commit_limit - margin) {
        return true;
    }
    // On Windows with a system-managed pagefile, CommitLimit only reflects the current pagefile size before
    // on-demand expansion. If enough free physical RAM exists above H_ram, allow VirtualAlloc to try committing.
    return snap.avail_phys >= planned_bytes + snap.headroom_ram;
}

#ifndef _WIN32
Result<Arena> MemoryGovernor::alloc_hot_arena(size_t bytes, bool /*try_large_pages*/) {
    if (bytes == 0) return fail("Zero-byte arena request");
    auto snap = sample();
    if (!check_commit_safe(snap, bytes)) return fail("Planned arena allocation would breach the commit limit");
    const size_t sz = align_up(bytes, 4096);
    void* p = posix::map_anonymous(sz, true); // transparent huge pages where the kernel allows
    if (!p) return fail("mmap failed for hot arena");
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t off = 0; off < sz; off += 4096) vp[off] = 0;
    state_ = GovState::Steady;
    return Arena{p, sz, ArenaKind::Hot4KHardMin, false};
}

Result<Arena> MemoryGovernor::alloc_cache_arena(size_t bytes) {
    if (bytes == 0) return fail("Zero-byte cache arena request");
    const size_t sz = align_up(bytes, 4096);
    auto snap = sample();
    if (!check_commit_safe(snap, sz)) return fail("Cache arena allocation exceeds commit safety margin");
    void* p = posix::map_anonymous(sz, true);
    if (!p) return fail("mmap failed for cache arena");
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t off = 0; off < sz; off += 4096) vp[off] = 0;
    return Arena{p, sz, ArenaKind::CacheOfferable, false};
}
#else
Result<Arena> MemoryGovernor::alloc_hot_arena(size_t bytes, bool try_large_pages) {
    if (bytes == 0) return fail("Zero-byte arena request");
    auto snap = sample();
    if (!check_commit_safe(snap, bytes)) {
        return fail("Planned arena allocation would breach Windows commit limit headroom");
    }

    // Tier 1: Single attempt at MEM_LARGE_PAGES when SeLockMemoryPrivilege is present (no retry loop).
    if (try_large_pages && snap.large_page_privilege && snap.large_page_min > 0) {
        const size_t lp_size = align_up(bytes, snap.large_page_min);
        void* p = VirtualAlloc(nullptr, lp_size, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p) {
            state_ = GovState::Steady;
            return Arena{p, lp_size, ArenaKind::HotLargePages, false};
        }
    }

    // Tier 2: 4 KiB pages + hard working-set minimum + page touch
    const size_t sz = align_up(bytes, 4096);
    void* p = VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
        return fail("VirtualAlloc failed for hot arena (" + std::to_string(GetLastError()) + ")");
    }
    // Touch pages so commit is backed immediately, then raise hard WS minimum safely
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t off = 0; off < sz; off += 4096) {
        vp[off] = 0;
    }
    SIZE_T cur_min = 0, cur_max = 0;
    DWORD flags = 0;
    if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &cur_min, &cur_max, &flags)) {
        const SIZE_T new_min = (std::max)(cur_min, static_cast<SIZE_T>(sz + 64ull * 1024 * 1024));
        const SIZE_T new_max = (std::max)(cur_max, new_min + (512ull * 1024 * 1024));
        SetProcessWorkingSetSizeEx(GetCurrentProcess(), new_min, new_max, QUOTA_LIMITS_HARDWS_MIN_ENABLE);
    }
    state_ = GovState::Steady;
    return Arena{p, sz, ArenaKind::Hot4KHardMin, false};
}

Result<Arena> MemoryGovernor::alloc_cache_arena(size_t bytes) {
    if (bytes == 0) return fail("Zero-byte cache arena request");
    const size_t sz = align_up(bytes, 4096);
    auto snap = sample();
    if (!check_commit_safe(snap, sz)) {
        return fail("Cache arena allocation exceeds commit safety margin");
    }
    void* p = VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
        return fail("VirtualAlloc failed for cache arena");
    }
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t off = 0; off < sz; off += 4096) vp[off] = 0;
    return Arena{p, sz, ArenaKind::CacheOfferable, false};
}
#endif

void MemoryGovernor::free_arena(Arena& a) {
    if (a.base) {
        VirtualFree(a.base, 0, MEM_RELEASE);
        a.base = nullptr;
        a.size = 0;
    }
}

#ifndef _WIN32
// Linux has no offer/reclaim with a "were the contents kept?" answer, so cache arenas are never offered.
bool MemoryGovernor::offer_cache(Arena&) { return false; }
bool MemoryGovernor::reclaim_cache(Arena& a) { a.offered = false; return true; }
#else
bool MemoryGovernor::offer_cache(Arena& a) {
    if (!a.base || a.size == 0 || a.kind != ArenaKind::CacheOfferable) return false;
    auto fn = get_offer_vm();
    if (!fn) return false;
    DWORD err = fn(a.base, a.size, VmOfferPriorityBelowNormal);
    if (err == ERROR_SUCCESS) {
        a.offered = true;
        return true;
    }
    return false;
}

bool MemoryGovernor::reclaim_cache(Arena& a) {
    if (!a.base || a.size == 0 || !a.offered) return true;
    auto fn = get_reclaim_vm();
    if (!fn) { a.offered = false; return true; }
    DWORD err = fn(a.base, a.size);
    a.offered = false;
    // ERROR_SUCCESS = contents preserved; ERROR_BUSY = OS discarded pages -> cache miss
    return err == ERROR_SUCCESS;
}

#endif

} // namespace winfer
