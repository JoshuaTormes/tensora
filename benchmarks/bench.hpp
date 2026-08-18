#pragma once

#include "tensora/core/scalar.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace tensora::bench {

// Median of a handful of runs: robust against the scheduler stealing one of
// them, and cheap enough that a whole sweep still finishes in seconds.
template <typename Fn>
double median_seconds(Fn&& body, int repeats = 5) {
    body();

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        body();
        const auto finish = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double>(finish - start).count());
    }
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

inline void report(const std::string& label, double seconds, double flops = 0) {
    if (flops > 0) {
        std::printf("%-34s %10.3f ms  %8.2f GFLOP/s\n", label.c_str(), seconds * 1e3,
                    flops / seconds / 1e9);
    } else {
        std::printf("%-34s %10.3f ms\n", label.c_str(), seconds * 1e3);
    }
    std::fflush(stdout);
}

} // namespace tensora::bench
