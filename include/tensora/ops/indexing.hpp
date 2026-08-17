#pragma once

#include "tensora/ops/common.hpp"

namespace tensora::ops {

// table (rows, width) + indices (...) -> (..., width). The backward is a
// scatter-add, which is what makes Embedding trainable.
Variable gather(const Variable& table, const Tensor& indices);

} // namespace tensora::ops
