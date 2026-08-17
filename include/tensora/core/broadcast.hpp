#pragma once

#include "tensora/core/diagnostics.hpp"
#include "tensora/core/shape.hpp"

#include <expected>

namespace tensora {

// Right-aligned broadcasting: extents must match or one of them must be 1.
std::expected<Shape, ShapeError> try_broadcast_shapes(const Shape& a, const Shape& b);

Shape broadcast_shapes(const Shape& a, const Shape& b);

bool is_broadcastable_to(const Shape& from, const Shape& to);

// Axes of `broadcasted` that `original` did not have, or had with extent 1.
// Summing the gradient over these is what makes a broadcasting VJP correct —
// without it gradients silently keep the wrong shape (spec R5.1).
Dims broadcast_reduced_axes(const Shape& original, const Shape& broadcasted);

} // namespace tensora
