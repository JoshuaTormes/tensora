#pragma once

#include "tensora/ops/common.hpp"

namespace tensora::ops {

Variable exp(const Variable& x);
Variable log(const Variable& x);
Variable sqrt(const Variable& x);
Variable pow(const Variable& x, Scalar exponent);
Variable tanh(const Variable& x);

} // namespace tensora::ops
