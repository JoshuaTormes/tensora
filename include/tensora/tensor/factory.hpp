#pragma once

#include "tensora/tensor/random.hpp"
#include "tensora/tensor/tensor.hpp"

#include <initializer_list>
#include <span>

namespace tensora {

Tensor zeros(const Shape& shape);
Tensor ones(const Shape& shape);
Tensor full(const Shape& shape, Scalar value);
Tensor arange(Index count);
Tensor from_data(const Shape& shape, std::span<const Scalar> values);
Tensor from_data(const Shape& shape, std::initializer_list<Scalar> values);

Tensor zeros_like(const Tensor& other);

Tensor uniform(const Shape& shape, Scalar low, Scalar high, Rng& rng);
Tensor normal(const Shape& shape, Scalar mean, Scalar stddev, Rng& rng);

} // namespace tensora
