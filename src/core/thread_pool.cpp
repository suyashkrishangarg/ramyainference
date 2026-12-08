#include "core/thread_pool.hpp"

#include "platform/os.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <cstring>

#ifndef _WIN32
#include <climits>
#include <cstdio>
#include <fstream>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace winfer {

#ifndef _WIN32
namespace {

// WaitOnAddress / WakeByAddressAll on Linux: futex on the (little-endian) low 32-bit word. The 64-bit epoch
// counters only ever increment, which always changes their low word, so waiting on it is exact.
void WaitOnAddress(volatile void* addr, const void* cmp, size_t size, uint32_t /*timeout*/) {
    uint32_t expect = 0;
    std::memcpy(&expect, cmp, size < 4 ? size : 4);
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(const_cast<void*>(addr)), FUTEX_WAIT_PRIVATE, expect, nullptr,
            nullptr, 0);
}
void WakeByAddressAll(volatile void* addr) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(const_cast<void*>(addr)), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr,
            nullptr, 0);
}

std::set<int> parse_cpu_list(const std::string& path) {
    std::set<int> out;
    std::ifstream f(path);
    std::string txt;
    if (!(f >> txt)) return out;
    size_t i = 0;
    while (i < txt.size()) {
        size_t j = txt.find(',', i);
        if (j == std::string::npos) j = txt.size();
        const std::string part = txt.substr(i, j - i);
        const size_t dash = part.find('-');
        if (dash == std::string::npos) {
            out.insert(std::stoi(part));
        } else {
            const int a = std::stoi(part.substr(0, dash)), b = std::stoi(part.substr(dash + 1));
            for (int c = a; c <= b; ++c) out.insert(c);
        }
        i = j + 1;
    }
    return out;
}

int read_int_file(const std::string& path, int dflt) {
    std::ifstream f(path);
    int v = dflt;
    if (!(f >> v)) return dflt;
    return v;
}

} // namespace

// Linux topology: logical CPUs from the affinity mask; physical cores from sysfs core_id/package; hybrid Intel
// parts expose their P-cores under /sys/devices/cpu_core/cpus and E-cores under /sys/devices/cpu_atom/cpus.
// CPU "set ids" are logical CPU index + 1 (0 means "do not pin" in worker_loop).
CpuTopology probe_cpu_topology() {
    CpuTopology topo;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &mask)) cpus.push_back(c);
    }
    if (cpus.empty()) {
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (int c = 0; c < (n > 0 ? n : 1); ++c) cpus.push_back(c);
    }
    const std::set<int> p_list = parse_cpu_list("/sys/devices/cpu_core/cpus");
    const std::set<int> e_list = parse_cpu_list("/sys/devices/cpu_atom/cpus");
    const bool hybrid = !p_list.empty() && !e_list.empty();

    std::map<long, uint8_t> core_ids; // (package << 20 | core_id) -> dense index
    for (int c : cpus) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        const long pkg = read_int_file(base + "physical_package_id", 0);
        const long cid = read_int_file(base + "core_id", c);
        const long key = (pkg << 20) | cid;
        if (!core_ids.count(key)) core_ids[key] = static_cast<uint8_t>(core_ids.size() & 0xFF);
        CpuTopology::CoreSetGroup g;
        g.id = static_cast<uint32_t>(c + 1);
        g.efficiency_class = (hybrid && e_list.count(c)) ? 0 : 1;
        g.core_index = core_ids[key];
        g.logical_index = static_cast<uint8_t>(c & 0xFF);
        g.parked = false;
        topo.all_logical.push_back(g);
    }
    topo.total_logical = static_cast<uint32_t>(topo.all_logical.size());
    std::map<uint8_t, uint32_t> seen_p_cores, seen_e_cores;
    for (const auto& g : topo.all_logical) {
        if (g.efficiency_class == 1) {
            if (!seen_p_cores.count(g.core_index)) {
                seen_p_cores[g.core_index] = g.id;
                topo.p_core_cpu_sets.push_back(g.id);
            }
        } else {
            if (!seen_e_cores.count(g.core_index)) seen_e_cores[g.core_index] = g.id;
            topo.e_core_cpu_sets.push_back(g.id);
        }
    }
    topo.p_core_count = static_cast<uint32_t>(topo.p_core_cpu_sets.size());
    topo.e_core_count = static_cast<uint32_t>(seen_e_cores.size());
    return topo;
}

bool pin_current_thread_cpu_sets(const std::vector<uint32_t>& ids) {
    if (ids.empty()) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (uint32_t id : ids) if (id > 0 && id - 1 < CPU_SETSIZE) CPU_SET(static_cast<int>(id - 1), &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) == 0;
}

void set_current_thread_eco_qos(bool /*enable*/) {
    // No portable per-thread efficiency QoS on Linux; the scheduler handles hybrid placement.
}

#else

CpuTopology probe_cpu_topology() {
    CpuTopology topo;
    ULONG buf_size = 0;
    GetSystemCpuSetInformation(nullptr, 0, &buf_size, GetCurrentProcess(), 0);
    if (buf_size == 0) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        topo.total_logical = si.dwNumberOfProcessors;
        topo.p_core_count = si.dwNumberOfProcessors;
        return topo;
    }

    std::vector<uint8_t> buf(buf_size);
    if (!GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()),
                                    buf_size, &buf_size, GetCurrentProcess(), 0)) {
        return topo;
    }

    uint8_t max_eff = 0;
    uint8_t min_eff = 255;
    size_t offset = 0;
    while (offset < buf_size) {
        auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + offset);
        if (info->Size == 0) break;
        if (info->Type == CpuSetInformation) {
            CpuTopology::CoreSetGroup g;
            g.id = info->CpuSet.Id;
            g.efficiency_class = info->CpuSet.EfficiencyClass;
            g.core_index = info->CpuSet.CoreIndex;
            g.logical_index = info->CpuSet.LogicalProcessorIndex;
            g.parked = info->CpuSet.Parked != 0;
            max_eff = (std::max)(max_eff, g.efficiency_class);
            min_eff = (std::min)(min_eff, g.efficiency_class);
            topo.all_logical.push_back(g);
        }
        offset += info->Size;
    }
    topo.total_logical = static_cast<uint32_t>(topo.all_logical.size());

    // One logical CPU Set ID per physical P-core (CoreIndex dedup).
    std::map<uint8_t, uint32_t> seen_p_cores;
    std::map<uint8_t, uint32_t> seen_e_cores;
    for (const auto& g : topo.all_logical) {
        if (g.efficiency_class == max_eff) {
            if (!seen_p_cores.count(g.core_index)) {
                seen_p_cores[g.core_index] = g.id;
                topo.p_core_cpu_sets.push_back(g.id);
            }
        } else {
            if (!seen_e_cores.count(g.core_index)) {
                seen_e_cores[g.core_index] = g.id;
            }
            topo.e_core_cpu_sets.push_back(g.id);
        }
    }
    topo.p_core_count = static_cast<uint32_t>(topo.p_core_cpu_sets.size());
    topo.e_core_count = static_cast<uint32_t>(seen_e_cores.size());
    if (topo.p_core_count == 0 && !topo.all_logical.empty()) {
        for (const auto& g : topo.all_logical) {
            if (!seen_p_cores.count(g.core_index)) {
                seen_p_cores[g.core_index] = g.id;
                topo.p_core_cpu_sets.push_back(g.id);
            }
        }
        topo.p_core_count = static_cast<uint32_t>(topo.p_core_cpu_sets.size());
    }
    return topo;
}

bool pin_current_thread_cpu_sets(const std::vector<uint32_t>& ids) {
    if (ids.empty()) return false;
    static_assert(sizeof(ULONG) == sizeof(uint32_t));
    return SetThreadSelectedCpuSets(GetCurrentThread(), reinterpret_cast<const ULONG*>(ids.data()),
                                    static_cast<ULONG>(ids.size())) != FALSE;
}

void set_current_thread_eco_qos(bool enable) {
    THREAD_POWER_THROTTLING_STATE state{};
    state.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask = enable ? THREAD_POWER_THROTTLING_EXECUTION_SPEED : 0;
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &state, sizeof(state));
}

#endif

ComputePool::~ComputePool() {
    shutdown();
}

Result<void> ComputePool::init(uint32_t thread_count, PowerProfile profile, bool pin_pcores) {
    shutdown();
    LARGE_INTEGER fq{};
    QueryPerformanceFrequency(&fq);
    qpc_freq_ = static_cast<uint64_t>(fq.QuadPart ? fq.QuadPart : 10000000ll);

    // Quick TSC rate calibration over 1 ms QPC window so worker spin uses cheap __rdtsc()
    {
        LARGE_INTEGER q0{}, q1{};
        QueryPerformanceCounter(&q0);
        const uint64_t t0 = __rdtsc();
        const uint64_t target = static_cast<uint64_t>(q0.QuadPart) + qpc_freq_ / 1000ull;
        do {
            _mm_pause();
            QueryPerformanceCounter(&q1);
        } while (static_cast<uint64_t>(q1.QuadPart) < target);
        const uint64_t t1 = __rdtsc();
        const double us = static_cast<double>(q1.QuadPart - q0.QuadPart) * 1e6 / static_cast<double>(qpc_freq_);
        tsc_per_us_ = us > 1.0 ? static_cast<uint64_t>((t1 - t0) / us) : 2500ull;
        if (tsc_per_us_ < 500ull) tsc_per_us_ = 2500ull;
    }

    const auto topo = probe_cpu_topology();
    decode_ecores_ = topo.p_core_count <= 4;
    if (const char* ev = std::getenv("RI_DECODE_ECORES"); ev && (ev[0] == '0' || ev[0] == '1')) decode_ecores_ = ev[0] == '1';
    uint32_t default_threads = topo.p_core_count > 0 ? topo.p_core_count : (std::max)(1u, topo.total_logical);
    num_threads_ = thread_count > 0 ? thread_count : default_threads;
    if (num_threads_ == 0) num_threads_ = 1;

    shared_.stop.store(0, std::memory_order_relaxed);
    shared_.epoch.store(0, std::memory_order_relaxed);
    shared_.active_done.store(0, std::memory_order_relaxed);
    shared_.sleeping_workers.store(0, std::memory_order_relaxed);
    shared_.master_waiting.store(0, std::memory_order_relaxed);

    e_shared_.stop.store(0, std::memory_order_relaxed);
    e_shared_.epoch.store(0, std::memory_order_relaxed);
    e_shared_.active_done.store(0, std::memory_order_relaxed);
    e_shared_.sleeping_workers.store(0, std::memory_order_relaxed);
    e_shared_.master_waiting.store(0, std::memory_order_relaxed);
    set_profile(profile);

    // Order CPU set assignment: 1 thread per P-core -> E-cores -> remaining logical (P-core SMT)
    std::vector<uint32_t> ordered_cpu_sets = topo.p_core_cpu_sets;
    for (uint32_t id : topo.e_core_cpu_sets) ordered_cpu_sets.push_back(id);
    for (const auto& g : topo.all_logical) {
        if (std::find(ordered_cpu_sets.begin(), ordered_cpu_sets.end(), g.id) == ordered_cpu_sets.end()) {
            ordered_cpu_sets.push_back(g.id);
        }
    }

    if (pin_pcores && !ordered_cpu_sets.empty()) {
        pin_current_thread_cpu_sets({ordered_cpu_sets[0]});
    }

    workers_.reserve(num_threads_ > 1 ? num_threads_ - 1 : 0);
    for (uint32_t tid = 1; tid < num_threads_; ++tid) {
        uint32_t cid = 0;
        if (pin_pcores && !ordered_cpu_sets.empty()) {
            cid = ordered_cpu_sets[tid % ordered_cpu_sets.size()];
        }
        workers_.emplace_back(&ComputePool::worker_loop, this, &shared_, tid, cid, true);
    }

    // In auto mode (thread_count == 0), create standby E-core helpers sleeping on WaitOnAddress (0% idle CPU)
    // that assist both heavy compute prefill and DDR5-bound GEMV decode via dynamic work-stealing.
    if (thread_count == 0 && pin_pcores && !topo.e_core_cpu_sets.empty()) {
        e_shared_.active_limit = static_cast<uint32_t>(topo.e_core_cpu_sets.size());
        e_workers_.reserve(topo.e_core_cpu_sets.size());
        for (uint32_t ei = 0; ei < topo.e_core_cpu_sets.size(); ++ei) {
            e_workers_.emplace_back(&ComputePool::worker_loop, this, &e_shared_, ei, topo.e_core_cpu_sets[ei], false);
        }
    }
    return {};
}

void ComputePool::shutdown_group(SharedState& st, std::vector<std::thread>& grp) {
    if (grp.empty()) return;
    st.stop.store(1, std::memory_order_release);
    st.epoch.fetch_add(1, std::memory_order_acq_rel);
    WakeByAddressAll(&st.epoch);
    for (auto& w : grp) {
        if (w.joinable()) w.join();
    }
    grp.clear();
}

void ComputePool::shutdown() {
    shutdown_group(shared_, workers_);
    shutdown_group(e_shared_, e_workers_);
    num_threads_ = 1;
}

void ComputePool::set_profile(PowerProfile profile) {
    profile_ = profile;
    uint32_t spin = 50;
    switch (profile) {
        case PowerProfile::Performance: spin = 200; active_threads_ = num_threads_; break;
        case PowerProfile::Balanced:    spin = 50;  active_threads_ = num_threads_; break;
        case PowerProfile::Eco:
            spin = 0;
            active_threads_ = num_threads_ > 2 ? (std::max)(2u, num_threads_ - 2) : num_threads_;
            break;
    }
    shared_.active_limit = active_threads_;
    const uint32_t eff_spin = (batch_boost_ && profile_ != PowerProfile::Eco) ? (std::max)(spin, 300u) : spin;
    shared_.spin_us.store(eff_spin, std::memory_order_relaxed);
    e_shared_.spin_us.store(eff_spin, std::memory_order_relaxed);
}

void ComputePool::set_batch_boost(bool enable) {
    batch_boost_ = enable;
    set_profile(profile_);
}

void ComputePool::worker_loop(SharedState* st_ptr, uint32_t tid, uint32_t cpu_set_id, bool check_active_limit) {
    SharedState& st = *st_ptr;
    if (cpu_set_id != 0) {
        pin_current_thread_cpu_sets({cpu_set_id});
    }
    uint64_t seen_epoch = 0;
    for (;;) {
        uint64_t cur = st.epoch.load(std::memory_order_acquire);
        if (cur == seen_epoch) {
            const uint32_t spin_us = st.spin_us.load(std::memory_order_relaxed);
            if (spin_us > 0) {
                const uint64_t deadline = __rdtsc() + static_cast<uint64_t>(spin_us) * tsc_per_us_;
                while (cur == seen_epoch) {
                    for (int s = 0; s < 16; ++s) {
                        _mm_pause();
                        cur = st.epoch.load(std::memory_order_acquire);
                        if (cur != seen_epoch) goto woke;
                    }
                    if (__rdtsc() >= deadline) break;
                }
            }
            if (cur == seen_epoch) {
                st.sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                cur = st.epoch.load(std::memory_order_seq_cst);
                while (cur == seen_epoch) {
                    WaitOnAddress(&st.epoch, &seen_epoch, sizeof(seen_epoch), INFINITE);
                    cur = st.epoch.load(std::memory_order_seq_cst);
                }
                st.sleeping_workers.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    woke:
        seen_epoch = cur;
        if (st.stop.load(std::memory_order_acquire) != 0) {
            break;
        }
        const uint32_t active = check_active_limit ? active_threads_ : st.active_limit;
        if ((!check_active_limit || tid < active) && st.fn != nullptr) {
            (*st.fn)(tid, active);
            st.active_done.fetch_add(1, std::memory_order_seq_cst);
            if (st.master_waiting.load(std::memory_order_seq_cst) != 0) {
                WakeByAddressAll(&st.active_done);
            }
        }
    }
}

void ComputePool::signal_and_wait_workers(SharedState& st, uint32_t expected_workers) {
    uint32_t done = st.active_done.load(std::memory_order_acquire);
    if (done >= expected_workers) return;
    const uint32_t spin_us = st.spin_us.load(std::memory_order_relaxed);
    if (spin_us > 0) {
        const uint64_t deadline = __rdtsc() + static_cast<uint64_t>(spin_us) * tsc_per_us_;
        while (done < expected_workers) {
            for (int s = 0; s < 16; ++s) {
                _mm_pause();
                done = st.active_done.load(std::memory_order_acquire);
                if (done >= expected_workers) return;
            }
            if (__rdtsc() >= deadline) break;
        }
    }
    if (done < expected_workers) {
        st.master_waiting.store(1, std::memory_order_seq_cst);
        done = st.active_done.load(std::memory_order_seq_cst);
        while (done < expected_workers) {
            WaitOnAddress(&st.active_done, &done, sizeof(done), INFINITE);
            done = st.active_done.load(std::memory_order_seq_cst);
        }
        st.master_waiting.store(0, std::memory_order_relaxed);
    }
}

void ComputePool::parallel_for_threads(const std::function<void(uint32_t tid, uint32_t nthreads)>& fn) {
    const uint32_t active = active_threads_;
    if (active <= 1 || workers_.empty()) {
        fn(0, 1);
        return;
    }
    shared_.fn = &fn;
    shared_.active_done.store(0, std::memory_order_relaxed);
    shared_.master_waiting.store(0, std::memory_order_relaxed);
    shared_.epoch.fetch_add(1, std::memory_order_seq_cst);
    if (shared_.sleeping_workers.load(std::memory_order_seq_cst) > 0) {
        WakeByAddressAll(&shared_.epoch);
    }

    fn(0, active);

    signal_and_wait_workers(shared_, active - 1);
    shared_.fn = nullptr;
}

void ComputePool::parallel_for_range(uint64_t total_items, uint64_t chunk_align,
                                     const std::function<void(uint64_t begin, uint64_t end, uint32_t tid)>& fn) {
    if (total_items == 0) return;
    if (chunk_align == 0) chunk_align = 1;
    if (batch_boost_ && !e_workers_.empty() && profile_ != PowerProfile::Eco &&
        total_items > chunk_align * active_threads_) {
        parallel_for_dynamic(total_items, chunk_align, fn, true, chunk_align, 0);
        return;
    }
    parallel_for_threads([&](uint32_t tid, uint32_t nthreads) {
        const uint64_t n_chunks = (total_items + chunk_align - 1) / chunk_align;
        const uint64_t c0 = (n_chunks * tid) / nthreads;
        const uint64_t c1 = (n_chunks * (tid + 1)) / nthreads;
        const uint64_t b = (std::min)(total_items, c0 * chunk_align);
        const uint64_t e = (std::min)(total_items, c1 * chunk_align);
        if (b < e) fn(b, e, tid);
    });
}

void ComputePool::parallel_for_dynamic(uint64_t total_items, uint64_t chunk_size,
                                       const std::function<void(uint64_t begin, uint64_t end, uint32_t tid)>& fn,
                                       bool use_e_cores,
                                       uint64_t e_chunk_size,
                                       uint64_t e_cutoff) {
    if (total_items == 0) return;
    if (chunk_size == 0) chunk_size = 1;
    const uint64_t ech = (e_chunk_size == 0) ? chunk_size : e_chunk_size;
    const uint64_t eff_cut = batch_boost_ ? (e_cutoff / 2) : e_cutoff;
    const uint64_t e_stop = (eff_cut > 0 && total_items > eff_cut) ? (total_items - eff_cut) : total_items;
    const uint32_t p_active = active_threads_;
    const bool recruit_e = use_e_cores && !e_workers_.empty() && profile_ != PowerProfile::Eco &&
                           (e_cutoff == 0 || total_items > e_cutoff);
    if (p_active <= 1 && !recruit_e) {
        fn(0, total_items, 0);
        return;
    }

    alignas(64) std::atomic<uint64_t> next_item{0};
    auto p_steal = [&](uint32_t tid, uint32_t) {
        for (;;) {
            const uint64_t b = next_item.fetch_add(chunk_size, std::memory_order_relaxed);
            if (b >= total_items) break;
            const uint64_t e = (std::min)(total_items, b + chunk_size);
            fn(b, e, tid);
        }
    };
    auto e_steal = [&](uint32_t etid, uint32_t) {
        const uint32_t full_t = p_active + static_cast<uint32_t>(e_workers_.size());
        for (;;) {
            const uint64_t cur = next_item.load(std::memory_order_relaxed);
            if (cur >= e_stop) break;
            const uint64_t b = next_item.fetch_add(ech, std::memory_order_relaxed);
            if (b >= total_items) break;
            const uint64_t e = (std::min)(total_items, b + ech);
            fn(b, e, p_active + etid);
            (void)full_t;
        }
    };

    const std::function<void(uint32_t, uint32_t)> p_fn(p_steal);
    const std::function<void(uint32_t, uint32_t)> e_fn(e_steal);

    if (recruit_e) {
        e_shared_.fn = &e_fn;
        e_shared_.active_done.store(0, std::memory_order_relaxed);
        e_shared_.master_waiting.store(0, std::memory_order_relaxed);
        e_shared_.epoch.fetch_add(1, std::memory_order_seq_cst);
        if (e_shared_.sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            WakeByAddressAll(&e_shared_.epoch);
        }
    }

    if (p_active > 1 && !workers_.empty()) {
        shared_.fn = &p_fn;
        shared_.active_done.store(0, std::memory_order_relaxed);
        shared_.master_waiting.store(0, std::memory_order_relaxed);
        shared_.epoch.fetch_add(1, std::memory_order_seq_cst);
        if (shared_.sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            WakeByAddressAll(&shared_.epoch);
        }
        p_fn(0, p_active);
        signal_and_wait_workers(shared_, p_active - 1);
        shared_.fn = nullptr;
    } else {
        p_fn(0, 1);
    }

    if (recruit_e) {
        signal_and_wait_workers(e_shared_, static_cast<uint32_t>(e_workers_.size()));
        e_shared_.fn = nullptr;
    }
}

void ComputePool::park_idle() {
    // Workers automatically sleep on WaitOnAddress once spin window expires.
}

} // namespace winfer
