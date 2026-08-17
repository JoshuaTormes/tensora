#include "tensora/tensor/init.hpp"

#include "tensora/core/diagnostics.hpp"

#include <cmath>

namespace tensora {

namespace {

void fill_uniform(Tensor& weight, double limit, Rng& rng) {
    const Index count = weight.size();
    for (Index i = 0; i < count; ++i) {
        weight.flat(i) = rng.uniform(static_cast<Scalar>(-limit), static_cast<Scalar>(limit));
    }
}

void fill_normal(Tensor& weight, double stddev, Rng& rng) {
    const Index count = weight.size();
    for (Index i = 0; i < count; ++i) {
        weight.flat(i) = rng.normal(Scalar{0}, static_cast<Scalar>(stddev));
    }
}

} // namespace

Fan fan_of(const Shape& shape) {
    if (shape.rank() == 0) {
        throw ShapeError("fan is undefined for a rank-0 tensor");
    }
    if (shape.rank() == 1) {
        return {shape[0], shape[0]};
    }
    return {shape[shape.rank() - 2], shape[shape.rank() - 1]};
}

void xavier_uniform(Tensor& weight, Rng& rng) {
    const Fan fan = fan_of(weight.shape());
    fill_uniform(weight, std::sqrt(6.0 / static_cast<double>(fan.in + fan.out)), rng);
}

void xavier_normal(Tensor& weight, Rng& rng) {
    const Fan fan = fan_of(weight.shape());
    fill_normal(weight, std::sqrt(2.0 / static_cast<double>(fan.in + fan.out)), rng);
}

void kaiming_uniform(Tensor& weight, Rng& rng) {
    const Fan fan = fan_of(weight.shape());
    fill_uniform(weight, std::sqrt(6.0 / static_cast<double>(fan.in)), rng);
}

void kaiming_normal(Tensor& weight, Rng& rng) {
    const Fan fan = fan_of(weight.shape());
    fill_normal(weight, std::sqrt(2.0 / static_cast<double>(fan.in)), rng);
}

} // namespace tensora
