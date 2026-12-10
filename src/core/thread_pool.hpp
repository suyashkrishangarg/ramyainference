#pragma once

#include "core/types.hpp"
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace winfer {

struct CpuTopology {
    struct CoreSetGroup {
        uint32_t id = 0;
        uint8_t efficiency_class = 0; // higher = faster P-core on hybrid Intel
        uint8_t core_index = 0;
        uint8_t logical_index = 0;
        bool parked = false;
    };
    std::vector<CoreSetGroup> all_logical;
    std::vector<uint32_t> p_core_cpu_sets; // one logical ID per physical P-core
    std::vector<uint32_t> e_core_cpu_sets; // E-core logical IDs
    uint32_t p_core_count = 0;
    uint32_t e_core_count = 0;
    uint32_t total_logical = 0;
};

CpuTopology probe_cpu_topology();
bool pin_current_thread_cpu_sets(const std::vector<uint32_t>& ids);
void set_current_thread_eco_qos(bool enable);

class ComputePool {
public:
    ComputePool() = default;
    ~ComputePool();
    ComputePool(const ComputePool&) = delete;
    ComputePool& operator=(const ComputePool&) = delete;

    Result<void> init(uint32_t thread_count = 0, PowerProfile profile = PowerProfile::Balanced, bool pin_pcores = true);
    void shutdown();

    void set_profile(PowerProfile profile);
    uint32_t num_threads() const { return num_threads_; }

    // Dispatches fn(thread_idx, num_threads) across all pool threads (including caller as thread 0).
    // Spins for the profile window before parking workers via WaitOnAddress (~0% idle CPU).
    void parallel_for_threads(const std::function<void(uint32_t tid, uint32_t nthreads)>& fn);

    // Static chunked partition over [0, total_items) in chunk_align units (P-cores only for determinism).
    void parallel_for_range(uint64_t total_items, uint64_t chunk_align,
                            const std::function<void(uint64_t begin, uint64_t end, uint32_t tid)>& fn);

    // Dynamic work-stealing dispatch (LPT / compute-bound ops); when use_e_cores=true and hybrid
    // E-cores are available (thread_count==0), recruits E-cores as well to harvest full CPU silicon.
    // Optional e_chunk_size / e_cutoff let E-cores steal smaller pieces and stop before the tail
    // so P-cores never wait on a slow E-core straggler at barriers.
    void parallel_for_dynamic(uint64_t total_items, uint64_t chunk_size,
                              const std::function<void(uint64_t begin, uint64_t end, uint32_t tid)>& fn,
                              bool use_e_cores = false,
                              uint64_t e_chunk_size = 0,
                              uint64_t e_cutoff = 0);

    uint32_t hybrid_total_threads() const { return num_threads_ + static_cast<uint32_t>(e_workers_.size()); }

    // Whether E-cores help small-batch (M < 16, i.e. decode) matmuls. Measured: with 4 P-cores (i5-13420H) they
    // raise memory-bound decode (Inkling-2-Mini tg32 ~8.3 vs ~7.5 t/s without); with 6 P-cores (i5-13450HX, PR #1)
    // the P-cores alone did better. RI_DECODE_ECORES=0/1 overrides.
    bool decode_ecores() const { return decode_ecores_; }
    // Models that stream MoE experts from disk decode faster on the P-cores alone (Qwen4-35B-A3B on the i5-13420H:
    // 3.54 vs 2.85 t/s, 6 of 6 alternating runs). Ignored when RI_DECODE_ECORES is set.
    void prefer_pcores_for_decode() { if (!std::getenv("RI_DECODE_ECORES")) decode_ecores_ = false; }

    // Temporarily recruits hybrid E-cores for parallel_for_range & warms spin windows during batched M>=2 passes.
    void set_batch_boost(bool enable);

    // Explicitly wakes or ensures workers settle into WaitOnAddress idle state.
    void park_idle();

    struct BatchBoostGuard {
        ComputePool& pool;
        bool active = false;
        BatchBoostGuard(ComputePool& p, bool enable) : pool(p), active(enable) {
            if (active) pool.set_batch_boost(true);
        }
        ~BatchBoostGuard() {
            if (active) pool.set_batch_boost(false);
        }
        BatchBoostGuard(const BatchBoostGuard&) = delete;
        BatchBoostGuard& operator=(const BatchBoostGuard&) = delete;
    };

private:
    struct alignas(64) SharedState {
        std::atomic<uint64_t> epoch{0};
        std::atomic<uint32_t> active_done{0};
        std::atomic<uint32_t> stop{0};
        std::atomic<uint32_t> spin_us{50};
        std::atomic<uint32_t> sleeping_workers{0};
        std::atomic<uint32_t> master_waiting{0};
        uint32_t active_limit{1};
        const std::function<void(uint32_t, uint32_t)>* fn = nullptr;
        uint8_t pad1[24]{};
    };

    SharedState shared_;
    SharedState e_shared_;
    uint32_t num_threads_ = 1;
    uint32_t active_threads_ = 1;
    PowerProfile profile_ = PowerProfile::Balanced;
    bool batch_boost_ = false;
    bool decode_ecores_ = true;
    std::vector<std::thread> workers_;
    std::vector<std::thread> e_workers_;
    uint64_t qpc_freq_ = 10000000ull;
    uint64_t tsc_per_us_ = 2500ull;

    void worker_loop(SharedState* st, uint32_t tid, uint32_t cpu_set_id, bool check_active_limit);
    void signal_and_wait_workers(SharedState& st, uint32_t expected_workers);
    void shutdown_group(SharedState& st, std::vector<std::thread>& grp);
};

} // namespace winfer
