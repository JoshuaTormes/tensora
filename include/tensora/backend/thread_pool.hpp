#pragma once

#include "tensora/core/scalar.hpp"

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tensora::backend {

// Persistent workers with a parallel_for over index ranges — the only shape of
// parallelism the kernels need. Written by hand rather than via OpenMP so the
// library stays free of toolchain-specific runtime dependencies.
//
// The calling thread executes one of the ranges itself, so a pool of size 1
// runs entirely inline and never touches a mutex.
class ThreadPool {
public:
    using Range = std::function<void(Index begin, Index end)>;

    // threads == 0 asks the platform; the count includes the calling thread.
    explicit ThreadPool(unsigned threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&)            = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    unsigned size() const { return static_cast<unsigned>(workers_.size()) + 1; }

    // Splits [0, count) into at most size() contiguous ranges. The body must
    // not throw: an exception crossing a worker boundary terminates.
    void parallel_for(Index count, const Range& body);

    static ThreadPool& shared();

private:
    void run_worker();

    std::vector<std::thread>  workers_;
    std::mutex                mutex_;
    std::condition_variable   work_ready_;
    std::condition_variable   work_done_;
    const Range*              body_      = nullptr;
    Index                     chunk_     = 0;
    Index                     count_     = 0;
    Index                     next_      = 0;
    std::size_t               remaining_ = 0;
    bool                      stopping_  = false;
};

} // namespace tensora::backend
