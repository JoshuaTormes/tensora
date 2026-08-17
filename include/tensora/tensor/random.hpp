#pragma once

#include "tensora/core/scalar.hpp"

#include <cstdint>
#include <random>

namespace tensora {

// The library owns no global random state: every source of randomness takes an
// Rng by reference, which is what makes runs reproducible from a single seed.
class Rng {
public:
    explicit Rng(std::uint64_t seed = 0) : engine_(seed) {}

    Scalar uniform(Scalar low, Scalar high);
    Scalar normal(Scalar mean, Scalar stddev);
    bool   bernoulli(double probability);

    // Uniform integer in [0, count).
    std::size_t index(std::size_t count);

    std::mt19937_64& engine() { return engine_; }

private:
    std::mt19937_64 engine_;
};

} // namespace tensora
