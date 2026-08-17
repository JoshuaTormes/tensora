#include "tensora/tensor/random.hpp"

namespace tensora {

Scalar Rng::uniform(Scalar low, Scalar high) {
    std::uniform_real_distribution<double> dist(static_cast<double>(low),
                                                static_cast<double>(high));
    return static_cast<Scalar>(dist(engine_));
}

Scalar Rng::normal(Scalar mean, Scalar stddev) {
    std::normal_distribution<double> dist(static_cast<double>(mean), static_cast<double>(stddev));
    return static_cast<Scalar>(dist(engine_));
}

bool Rng::bernoulli(double probability) {
    std::bernoulli_distribution dist(probability);
    return dist(engine_);
}

std::size_t Rng::index(std::size_t count) {
    std::uniform_int_distribution<std::size_t> dist(0, count - 1);
    return dist(engine_);
}

} // namespace tensora
