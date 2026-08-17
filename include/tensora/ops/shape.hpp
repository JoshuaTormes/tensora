#pragma once

#include "tensora/ops/common.hpp"

#include <vector>

namespace tensora::ops {

inline constexpr std::size_t max_concat_inputs = 8;

Variable reshape(const Variable& x, const Shape& shape);
Variable transpose(const Variable& x, std::size_t a, std::size_t b);
Variable permute(const Variable& x, const Dims& order);
Variable slice(const Variable& x, std::size_t axis, Index start, Index stop);
Variable expand(const Variable& x, const Shape& target);
Variable concat(const std::vector<Variable>& inputs, std::size_t axis);

} // namespace tensora::ops
