#pragma once

#include "tensora/ops/common.hpp"

namespace tensora::ops {

Variable sum(const Variable& x, const Dims& axes, bool keepdim = false);
Variable sum(const Variable& x);

Variable mean(const Variable& x, const Dims& axes, bool keepdim = false);
Variable mean(const Variable& x);

// Ties route the gradient to the first maximum in row-major order, matching the
// convention of every mainstream framework.
Variable max(const Variable& x, const Dims& axes, bool keepdim = false);

} // namespace tensora::ops
