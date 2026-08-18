#include "tensora/backend/thread_pool.hpp"

#include <algorithm>

namespace tensora::backend {

ThreadPool::ThreadPool(unsigned threads) {
    if (threads == 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
    }
    workers_.reserve(threads - 1);
    for (unsigned i = 1; i < threads; ++i) {
        workers_.emplace_back([this] { run_worker(); });
    }
}

ThreadPool::~ThreadPool() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    work_ready_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void ThreadPool::parallel_for(Index count, const Range& body) {
    if (count <= 0) {
        return;
    }
    const auto slots = static_cast<Index>(size());
    if (slots == 1 || count == 1) {
        body(0, count);
        return;
    }

    const Index chunk = (count + slots - 1) / slots;
    {
        const std::lock_guard lock(mutex_);
        body_      = &body;
        chunk_     = chunk;
        count_     = count;
        next_      = 0;
        remaining_ = static_cast<std::size_t>((count + chunk - 1) / chunk);
    }
    work_ready_.notify_all();

    // The caller is a worker too: it drains ranges until the batch is empty.
    while (true) {
        Index begin = 0;
        {
            const std::lock_guard lock(mutex_);
            if (next_ >= count_) {
                break;
            }
            begin = next_;
            next_ += chunk_;
        }
        body(begin, std::min(begin + chunk, count));
        {
            const std::lock_guard lock(mutex_);
            --remaining_;
        }
        work_done_.notify_all();
    }

    std::unique_lock lock(mutex_);
    work_done_.wait(lock, [this] { return remaining_ == 0; });
    body_ = nullptr;
}

void ThreadPool::run_worker() {
    while (true) {
        const Range* body  = nullptr;
        Index        begin = 0;
        Index        end   = 0;
        {
            std::unique_lock lock(mutex_);
            work_ready_.wait(lock, [this] { return stopping_ || (body_ != nullptr && next_ < count_); });
            if (stopping_) {
                return;
            }
            body  = body_;
            begin = next_;
            end   = std::min(begin + chunk_, count_);
            next_ += chunk_;
        }
        (*body)(begin, end);
        {
            const std::lock_guard lock(mutex_);
            --remaining_;
        }
        work_done_.notify_all();
    }
}

ThreadPool& ThreadPool::shared() {
    static ThreadPool pool;
    return pool;
}

} // namespace tensora::backend
