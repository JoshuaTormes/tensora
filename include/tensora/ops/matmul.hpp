#pragma once

#include "tensora/ops/common.hpp"

namespace tensora::ops {

// (..., m, k) x (..., k, n) -> (..., m, n). Leading dimensions are treated as a
// batch and must match on both operands.
Variable matmul(const Variable& a, const Variable& b);

} // namespace tensora::ops
