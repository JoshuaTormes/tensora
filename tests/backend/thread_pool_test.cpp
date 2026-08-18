#include "tensora_test.hpp"

#include "tensora/backend/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <numeric>
#include <vector>

using namespace tensora;
using namespace tensora::backend;

TENSORA_TEST(parallel_for_visits_every_index_exactly_once) {
    constexpr Index count = 1000;

    ThreadPool          pool(8);
    std::vector<int>    visits(static_cast<std::size_t>(count), 0);
    pool.parallel_for(count, [&visits](Index begin, Index end) {
        for (Index i = begin; i < end; ++i) {
            ++visits[static_cast<std::size_t>(i)];
        }
    });

    TT_CHECK_EQ(std::accumulate(visits.begin(), visits.end(), 0), static_cast<int>(count));
    TT_CHECK(std::ranges::all_of(visits, [](int seen) { return seen == 1; }));
}

TENSORA_TEST(the_ranges_are_contiguous_and_disjoint) {
    ThreadPool pool(4);

    std::mutex                            mutex;
    std::vector<std::pair<Index, Index>>  ranges;
    pool.parallel_for(97, [&](Index begin, Index end) {
        const std::lock_guard lock(mutex);
        ranges.emplace_back(begin, end);
    });

    std::ranges::sort(ranges);
    Index expected = 0;
    for (const auto& [begin, end] : ranges) {
        TT_CHECK_EQ(begin, expected);
        TT_CHECK(end > begin);
        expected = end;
    }
    TT_CHECK_EQ(expected, 97);
}

TENSORA_TEST(a_single_thread_pool_runs_the_body_inline) {
    ThreadPool pool(1);
    TT_CHECK_EQ(pool.size(), 1u);

    const std::thread::id caller = std::this_thread::get_id();
    std::thread::id       seen{};
    pool.parallel_for(10, [&seen](Index, Index) { seen = std::this_thread::get_id(); });

    TT_CHECK(seen == caller);
}

TENSORA_TEST(more_workers_than_work_is_not_a_deadlock) {
    ThreadPool       pool(8);
    std::atomic<int> total{0};

    for (const Index count : {Index{0}, Index{1}, Index{2}, Index{3}}) {
        pool.parallel_for(count, [&total](Index begin, Index end) { total += static_cast<int>(end - begin); });
    }

    TT_CHECK_EQ(total.load(), 6);
}

TENSORA_TEST(the_pool_can_be_reused_many_times) {
    ThreadPool       pool(4);
    std::atomic<Index> total{0};

    for (int round = 0; round < 200; ++round) {
        pool.parallel_for(64, [&total](Index begin, Index end) { total += end - begin; });
    }

    TT_CHECK_EQ(total.load(), Index{200 * 64});
}
