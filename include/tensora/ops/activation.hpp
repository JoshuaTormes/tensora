#pragma once

#include "tensora/ops/common.hpp"

namespace tensora::ops {

Variable relu(const Variable& x);
Variable sigmoid(const Variable& x);
Variable gelu(const Variable& x);

// Normalise over the last axis — the layout every consumer in this library uses
// (classifier logits, attention scores).
Variable softmax(const Variable& x);
Variable log_softmax(const Variable& x);

} // namespace tensora::ops
