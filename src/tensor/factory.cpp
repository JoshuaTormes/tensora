#include "tensora/tensor/factory.hpp"

#include "tensora/core/diagnostics.hpp"

#include <algorithm>

namespace tensora {

Tensor zeros(const Shape& shape) { return Tensor(shape); }

Tensor ones(const Shape& shape) { return full(shape, Scalar{1}); }

Tensor full(const Shape& shape, Scalar value) {
    Tensor result(shape);
    result.fill(value);
    return result;
}

Tensor arange(Index count) {
    Tensor result(Shape{count});
    for (Index i = 0; i < count; ++i) {
        result.data()[i] = static_cast<Scalar>(i);
    }
    return result;
}

Tensor from_data(const Shape& shape, std::span<const Scalar> values) {
    if (static_cast<Index>(values.size()) != numel(shape)) {
        throw ShapeError("expected " + std::to_string(numel(shape)) + " values for " +
                         shape.to_string() + ", got " + std::to_string(values.size()));
    }
    Tensor result(shape);
    std::copy(values.begin(), values.end(), result.data());
    return result;
}

Tensor from_data(const Shape& shape, std::initializer_list<Scalar> values) {
    return from_data(shape, std::span<const Scalar>(values));
}

Tensor zeros_like(const Tensor& other) { return Tensor(other.shape()); }

Tensor uniform(const Shape& shape, Scalar low, Scalar high, Rng& rng) {
    Tensor      result(shape);
    const Index count = result.size();
    for (Index i = 0; i < count; ++i) {
        result.data()[i] = rng.uniform(low, high);
    }
    return result;
}

Tensor normal(const Shape& shape, Scalar mean, Scalar stddev, Rng& rng) {
    Tensor      result(shape);
    const Index count = result.size();
    for (Index i = 0; i < count; ++i) {
        result.data()[i] = rng.normal(mean, stddev);
    }
    return result;
}

} // namespace tensora
