#pragma once
// Parallel variant of fastcluster's generic_linkage_vector_alternative for
// METHOD_VECTOR_CENTROID (MimicScribe fork). It produces the same dendrogram as
// the serial algorithm with the same distance function: every argmin scan keeps
// the serial semantics (the FIRST index reaching the minimum wins, comparisons
// strictly `<`); blocks reduce first-min locally and are combined in index
// order, so the result never depends on thread scheduling. Included by
// FastClusterWrapper.cpp after fastcluster_internal.hpp.
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <sched.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

constexpr size_t kTeamParallelMinItems = 512;
constexpr size_t kTeamParallelMinWork = 512u * 256u;
constexpr size_t kTeamBlockItems = 128;
constexpr size_t kFallbackParallelMinItems = 4096;
constexpr size_t kFallbackParallelMinWork = 4096u * 256u;
constexpr size_t kFallbackBlockItems = 1024;
// The initial pass does rows²/2 distances, so it pays off far earlier than a
// single-row scan does.
constexpr size_t kParallelMinInitialRows = 1024;

// Half the online cores (at least 1): the scans run at the caller's QoS, and a
// meeting may start while a finished one is still clustering — live capture
// keeps the other half.
inline size_t parallelWidth() noexcept {
    static const size_t width = [] {
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        return static_cast<size_t>(n > 1 ? n / 2 : 1);
    }();
    return width;
}

inline bool scanTeamEnabled() noexcept {
    static const bool enabled = [] {
        const char *v = std::getenv("FLUIDAUDIO_AHC_SCAN_TEAM");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

inline void cpuRelax() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    _mm_pause();
#endif
}

inline uint64_t nsToTicks(uint64_t ns) noexcept {
    static const mach_timebase_info_data_t tb = []() noexcept {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        if (info.numer == 0) { info.numer = 1; }
        return info;
    }();
    const uint64_t t = (ns * static_cast<uint64_t>(tb.denom)) / static_cast<uint64_t>(tb.numer);
    return t > 0 ? t : 1ULL;
}

inline uint64_t spinTicks() noexcept {
    static const uint64_t ticks = nsToTicks(100000ULL);
    return ticks;
}

inline uint64_t stallTicksForDim(size_t dim) noexcept {
    const uint64_t blocksOf256 = std::max<uint64_t>(1ULL, (static_cast<uint64_t>(dim) + 255ULL) / 256ULL);
    const uint64_t ns = std::min<uint64_t>(5000000ULL, 80000ULL * blocksOf256);
    return nsToTicks(ns);
}

// Runs body(item) for item in [0, count) on at most parallelWidth() threads via
// dynamic block claiming. Each item writes only its own output slot, so results
// never depend on the schedule.
void boundedApply(size_t count, void (^body)(size_t)) {
    const size_t workers = std::min(count, parallelWidth());
    if (workers <= 1) {
        for (size_t item = 0; item < count; ++item) { body(item); }
        return;
    }
    std::atomic<size_t> next(0);
    std::atomic<size_t> *np = &next;
    dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t) {
        for (;;) {
            const size_t item = np->fetch_add(1, std::memory_order_relaxed);
            if (item >= count) { break; }
            body(item);
        }
    });
}

// Long-lived team of scan workers for a single merge loop, eliminating per-scan
// GCD wakeup overhead. Workers claim remaining blocks from a packed (epoch, rem)
// countdown word so a late worker can never execute a superseded scan's callback.
class ScanTeam {
public:
    using TaskFn = void (*)(void *, size_t) noexcept;

    explicit ScanTeam(uint64_t stallLimitTicks) noexcept : stallLimitTicks_(stallLimitTicks) {}

    template <typename Fn>
    bool run(size_t blocks, Fn &fn) noexcept {
        return runErased(
            blocks,
            +[](void *ctx, size_t idx) noexcept { (*static_cast<Fn *>(ctx))(idx); },
            static_cast<void *>(&fn));
    }

    void parkWorkers(bool park) noexcept {
        park_.store(park, std::memory_order_release);
    }

    void workerLoop() noexcept {
        try {
            uint64_t seen = 0;
            for (;;) {
                if (quit_.load(std::memory_order_acquire)) { return; }
                uint64_t e = 0;
                uint64_t idleStart = 0;
                bool hasIdleStart = false;
                size_t spins = 0;
                while ((e = epoch_.load(std::memory_order_acquire)) == seen) {
                    if (quit_.load(std::memory_order_acquire)) { return; }
                    bool shouldSleep = park_.load(std::memory_order_acquire);
                    if (!shouldSleep) {
                        cpuRelax();
                        if ((++spins & 63u) == 0u) {
                            const uint64_t now = mach_absolute_time();
                            if (!hasIdleStart) {
                                idleStart = now;
                                hasIdleStart = true;
                            } else if (now >= idleStart && (now - idleStart) >= spinTicks()) {
                                shouldSleep = true;
                            }
                        }
                    }
                    if (shouldSleep) {
                        std::unique_lock<std::mutex> lock(mutex_);
                        sleepers_.fetch_add(1, std::memory_order_seq_cst);
                        while (epoch_.load(std::memory_order_seq_cst) == seen
                               && !quit_.load(std::memory_order_seq_cst))
                        {
                            wake_.wait(lock);
                        }
                        sleepers_.fetch_sub(1, std::memory_order_seq_cst);
                        hasIdleStart = false;
                        spins = 0;
                    }
                }
                if (quit_.load(std::memory_order_acquire)) { return; }
                seen = e;
                work(e);
            }
        } catch (...) {
        }
    }

    void shutdown() noexcept {
        try {
            quit_.store(true, std::memory_order_seq_cst);
            std::lock_guard<std::mutex> guard(mutex_);
            wake_.notify_all();
        } catch (...) {
        }
    }

private:
    static constexpr uint64_t kLowMask = 0xffffffffull;

    bool runErased(size_t blocks, TaskFn fn, void *ctx) noexcept {
        if (blocks == 0) { return false; }
        const uint64_t e = epoch_.load(std::memory_order_relaxed) + 1;
        if (blocks > kLowMask || e >= kLowMask) {
            for (size_t b = 0; b < blocks; ++b) { fn(ctx, b); }
            return false;
        }
        fn_ = fn;
        ctx_ = ctx;
        blocks_ = blocks;
        finished_.store(0, std::memory_order_relaxed);
        claim_.store((e << 32) | static_cast<uint64_t>(blocks), std::memory_order_release);
        epoch_.store(e, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            try {
                std::lock_guard<std::mutex> guard(mutex_);
                wake_.notify_all();
            } catch (...) {
            }
        }
        work(e);
        bool stalled = false;
        if (finished_.load(std::memory_order_acquire) < blocks) {
            const uint64_t waitStart = mach_absolute_time();
            size_t waitSpins = 0;
            while (finished_.load(std::memory_order_acquire) < blocks) {
                cpuRelax();
                if ((++waitSpins & 63u) == 0u) {
                    const uint64_t now = mach_absolute_time();
                    if (now >= waitStart && (now - waitStart) >= stallLimitTicks_) {
                        stalled = true;
                        park_.store(true, std::memory_order_release);
                        sched_yield();
                    }
                }
            }
        }
        return stalled;
    }

    void work(uint64_t e) noexcept {
        for (;;) {
            uint64_t c = claim_.load(std::memory_order_acquire);
            if ((c >> 32) != e) { return; }
            const uint32_t rem = static_cast<uint32_t>(c & kLowMask);
            if (rem == 0) { return; }
            if (!claim_.compare_exchange_weak(
                    c, c - 1, std::memory_order_acq_rel, std::memory_order_acquire))
            {
                continue;
            }
            const size_t idx = blocks_ - static_cast<size_t>(rem);
            fn_(ctx_, idx);
            finished_.fetch_add(1, std::memory_order_release);
        }
    }

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint64_t> claim_{0};
    alignas(64) std::atomic<size_t> finished_{0};
    TaskFn fn_{nullptr};
    void *ctx_{nullptr};
    size_t blocks_{0};
    alignas(64) std::atomic<bool> quit_{false};
    std::atomic<bool> park_{false};
    const uint64_t stallLimitTicks_;
    std::atomic<int> sleepers_{0};
    std::mutex mutex_;
    std::condition_variable wake_;
};

struct ArgMin {
    t_float value;
    t_index index;
};

// First-min of distance(k) over k in [0, m), stepping two targets at a time so
// the fixed vector stays in registers, reusing caller-owned `partial` storage.
template <typename FSingle, typename FPair>
ArgMin parallelFirstMin(
    size_t m, FSingle fSingle, FPair fPair, std::atomic<bool> &sawNaN,
    std::vector<ArgMin> &partial, ScanTeam *team, size_t minItems,
    size_t &serialCooldown, size_t &backoffScans) {
    auto scanRange = [&fSingle, &fPair, &sawNaN](size_t lo, size_t hi) noexcept -> ArgMin {
        ArgMin best{std::numeric_limits<t_float>::infinity(), -1};
        size_t k = lo;
        for (; k + 1 < hi; k += 2) {
            t_float d0 = 0;
            t_float d1 = 0;
            fPair(k, k + 1, d0, d1);
            if (d0 != d0 || d1 != d1) { sawNaN.store(true, std::memory_order_relaxed); }
            if (best.index < 0 || d0 < best.value) { best = {d0, static_cast<t_index>(k)}; }
            if (d1 < best.value) { best = {d1, static_cast<t_index>(k + 1)}; }
        }
        if (k < hi) {
            const t_float d = fSingle(k);
            if (d != d) { sawNaN.store(true, std::memory_order_relaxed); }
            if (best.index < 0 || d < best.value) { best = {d, static_cast<t_index>(k)}; }
        }
        return best;
    };
    if (m == 0) {
        return ArgMin{std::numeric_limits<t_float>::infinity(), -1};
    }

    size_t blocks = 0;
    if (team != nullptr) {
        if (m < minItems) {
            return scanRange(0, m);
        }
        if (serialCooldown > 0) {
            --serialCooldown;
            return scanRange(0, m);
        }
        blocks = (m + kTeamBlockItems - 1) / kTeamBlockItems;
        partial.resize(blocks);
        ArgMin *out = partial.data();
        auto blockFn = [&scanRange, out, m](size_t b) noexcept {
            const size_t lo = b * kTeamBlockItems;
            const size_t hi = std::min(m, lo + kTeamBlockItems);
            out[b] = scanRange(lo, hi);
        };
        if (team->run(blocks, blockFn)) {
            serialCooldown = backoffScans;
            backoffScans = std::min<size_t>(backoffScans * 2, 1024);
        } else {
            team->parkWorkers(false);
            backoffScans = 64;
        }
    } else {
        if (m < minItems || parallelWidth() <= 1) {
            return scanRange(0, m);
        }
        blocks = (m + kFallbackBlockItems - 1) / kFallbackBlockItems;
        partial.resize(blocks);
        ArgMin *out = partial.data();
        boundedApply(blocks, ^(size_t b) {
            const size_t lo = b * kFallbackBlockItems;
            const size_t hi = std::min(m, lo + kFallbackBlockItems);
            out[b] = scanRange(lo, hi);
        });
    }

    ArgMin best = partial[0];
    for (size_t b = 1; b < blocks; ++b) {
        if (partial[b].value < best.value) { best = partial[b]; }
    }
    return best;
}

template <typename Dist>
void centroidLinkageParallel(const t_index N, Dist &dist, cluster_result &Z2) {
    const t_index N_1 = N - 1;
    auto_array_ptr<t_index> n_nghbr(2 * N - 2);
    auto_array_ptr<t_float> mindist(2 * N - 2);
    doubly_linked_list active_nodes(N + N_1);
    binary_min_heap nn_distances(&*mindist, N_1, 2 * N - 2, 1);
    std::atomic<bool> sawNaN(false);

    // Initial nearest neighbours: row i scans j < i. Rows are grouped in 4s so
    // each loaded base vector pj feeds 4 independent targets per loop iteration.
    // Groups run longest-first under dynamic claiming for balanced tail latency.
    {
        t_index *nn = &*n_nghbr;
        t_float *md = &*mindist;
        Dist *dp = &dist;
        std::atomic<bool> *nanFlag = &sawNaN;
        const size_t rows = static_cast<size_t>(N - 1);
        const size_t groups = (rows + 3) / 4;
        void (^groupFn)(size_t) = ^(size_t g) {
            const size_t pairG = groups - 1 - g;
            const t_index i0 = static_cast<t_index>(1 + pairG * 4);
            const size_t cnt = std::min<size_t>(4, static_cast<size_t>(N - i0));
            if (cnt == 4) {
                t_float min0 = std::numeric_limits<t_float>::infinity();
                t_float min1 = std::numeric_limits<t_float>::infinity();
                t_float min2 = std::numeric_limits<t_float>::infinity();
                t_float min3 = std::numeric_limits<t_float>::infinity();
                t_index idx0 = 0, idx1 = 0, idx2 = 0, idx3 = 0;
                for (t_index j = 0; j < i0; ++j) {
                    t_float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    dp->sqeuclidean_base_4(j, i0, d0, d1, d2, d3);
                    if (d0 != d0 || d1 != d1 || d2 != d2 || d3 != d3) {
                        nanFlag->store(true, std::memory_order_relaxed);
                    }
                    if (d0 < min0) { min0 = d0; idx0 = j; }
                    if (d1 < min1) { min1 = d1; idx1 = j; }
                    if (d2 < min2) { min2 = d2; idx2 = j; }
                    if (d3 < min3) { min3 = d3; idx3 = j; }
                }
                t_float *mins[4] = {&min0, &min1, &min2, &min3};
                t_index *idxs[4] = {&idx0, &idx1, &idx2, &idx3};
                for (t_index a = 1; a < 4; ++a) {
                    const t_index row = i0 + a;
                    for (t_index j = i0; j < row; ++j) {
                        const t_float tmp = dp->template sqeuclidean<false>(row, j);
                        if (tmp != tmp) { nanFlag->store(true, std::memory_order_relaxed); }
                        if (tmp < *mins[a]) { *mins[a] = tmp; *idxs[a] = j; }
                    }
                }
                md[i0 + 0] = min0; nn[i0 + 0] = idx0;
                md[i0 + 1] = min1; nn[i0 + 1] = idx1;
                md[i0 + 2] = min2; nn[i0 + 2] = idx2;
                md[i0 + 3] = min3; nn[i0 + 3] = idx3;
            } else {
                for (size_t a = 0; a < cnt; ++a) {
                    const t_index row = i0 + static_cast<t_index>(a);
                    t_float min = std::numeric_limits<t_float>::infinity();
                    t_index idx = 0;
                    for (t_index j = 0; j < row; ++j) {
                        const t_float tmp = dp->template sqeuclidean<false>(row, j);
                        if (tmp != tmp) { nanFlag->store(true, std::memory_order_relaxed); }
                        if (tmp < min) { min = tmp; idx = j; }
                    }
                    md[row] = min;
                    nn[row] = idx;
                }
            }
        };
        // Small inputs stay on the calling thread: waking workers costs more
        // than the whole pass.
        if (rows < kParallelMinInitialRows) {
            for (size_t g = 0; g < groups; ++g) { groupFn(g); }
        } else {
            boundedApply(groups, groupFn);
        }
    }
    if (sawNaN.load()) { throw nan_error(); }
    nn_distances.heapify();

    // Active nodes below the node being created, ascending (mirrors the
    // linked list's order, which is what the serial scans walk).
    std::vector<t_index> act(static_cast<size_t>(N));
    std::vector<ArgMin> partialScratch;
    for (t_index k = 0; k < N; ++k) { act[static_cast<size_t>(k)] = k; }
    auto eraseActive = [&act](t_index v) {
        auto it = std::lower_bound(act.begin(), act.end(), v);
        if (it == act.end() || *it != v) { throw std::runtime_error("active set out of sync"); }
        act.erase(it);
    };

    const size_t dim = std::max<size_t>(1, static_cast<size_t>(dist.dimension));
    const size_t teamMinItems = std::max(kTeamParallelMinItems, kTeamParallelMinWork / dim);
    const size_t fallbackMinItems = std::max(kFallbackParallelMinItems, kFallbackParallelMinWork / dim);

    auto mergeLoop = [&](ScanTeam *team) {
        const size_t activeMinItems = (team != nullptr) ? teamMinItems : fallbackMinItems;
        size_t serialCooldown = 0;
        size_t backoffScans = 64;
        for (t_index i = N; i < N + N_1; ++i) {
            t_index idx1 = nn_distances.argmin();
            while (active_nodes.is_inactive(n_nghbr[idx1])) {
                const size_t m = static_cast<size_t>(
                    std::lower_bound(act.begin(), act.end(), idx1) - act.begin());
                const t_index *a = act.data();
                const t_index row = idx1;
                ArgMin best = parallelFirstMin(
                    m,
                    [&dist, a, row](size_t k) noexcept {
                        return dist.sqeuclidean_extended_nothrow(row, a[k]);
                    },
                    [&dist, a, row](size_t kA, size_t kB, t_float &dA, t_float &dB) noexcept {
                        dist.sqeuclidean_extended_nothrow_pair(row, a[kA], a[kB], dA, dB);
                    },
                    sawNaN, partialScratch, team, activeMinItems, serialCooldown, backoffScans);
                if (sawNaN.load()) { throw nan_error(); }
                if (best.index < 0) { throw std::runtime_error("no active neighbour"); }
                n_nghbr[idx1] = act[static_cast<size_t>(best.index)];
                nn_distances.update_geq(idx1, best.value);
                idx1 = nn_distances.argmin();
            }

            const t_index idx2 = n_nghbr[idx1];
            active_nodes.remove(idx1);
            active_nodes.remove(idx2);
            eraseActive(idx1);
            eraseActive(idx2);

            Z2.append(idx1, idx2, mindist[idx1]);

            if (i < 2 * N_1) {
                dist.merge(idx1, idx2, i);
                const t_index *a = act.data();
                const t_index node = i;
                ArgMin best = parallelFirstMin(
                    act.size(),
                    [&dist, a, node](size_t k) noexcept {
                        return dist.sqeuclidean_extended_nothrow(node, a[k]);
                    },
                    [&dist, a, node](size_t kA, size_t kB, t_float &dA, t_float &dB) noexcept {
                        dist.sqeuclidean_extended_nothrow_pair(node, a[kA], a[kB], dA, dB);
                    },
                    sawNaN, partialScratch, team, activeMinItems, serialCooldown, backoffScans);
                if (sawNaN.load()) { throw nan_error(); }
                if (best.index < 0) { throw std::runtime_error("no active neighbour"); }
                n_nghbr[i] = act[static_cast<size_t>(best.index)];
                if (idx2 < active_nodes.start) {
                    nn_distances.remove(active_nodes.start);
                } else {
                    nn_distances.remove(idx2);
                }
                nn_distances.replace(idx1, i, best.value);
                act.push_back(i);
            }
        }
    };

    const size_t width = parallelWidth();
    if (!scanTeamEnabled() || width <= 1 || static_cast<size_t>(N) < teamMinItems + 2) {
        mergeLoop(nullptr);
        return;
    }

    std::atomic<bool> hasLeader(false);
    std::exception_ptr error;
    ScanTeam team(stallTicksForDim(dim));
    std::atomic<bool> *leaderFlag = &hasLeader;
    std::exception_ptr *errorOut = &error;
    ScanTeam *shared = &team;
    auto *loop = &mergeLoop;
    dispatch_apply(width, DISPATCH_APPLY_AUTO, ^(size_t) {
        if (!leaderFlag->exchange(true, std::memory_order_acq_rel)) {
            try {
                (*loop)(shared);
            } catch (...) {
                *errorOut = std::current_exception();
            }
            shared->shutdown();
            return;
        }
        shared->workerLoop();
    });
    if (error) { std::rethrow_exception(error); }
}

} // namespace
