#include "tensora/core/broadcast.hpp"

#include "tensora/core/diagnostics.hpp"

#include <algorithm>

namespace tensora {

namespace {

// Extent of `dims` at an axis counted from the right; 1 past the left edge,
// which is exactly the identity element broadcasting expects.
Index extent_from_right(const Dims& dims, std::size_t offset) {
    return offset < dims.rank() ? dims[dims.rank() - 1 - offset] : 1;
}

} // namespace

std::expected<Shape, ShapeError> try_broadcast_shapes(const Shape& a, const Shape& b) {
    const std::size_t rank = std::max(a.rank(), b.rank());
    Shape             result;

    for (std::size_t offset = rank; offset-- > 0;) {
        const Index ea = extent_from_right(a, offset);
        const Index eb = extent_from_right(b, offset);

        if (ea != eb && ea != 1 && eb != 1) {
            return std::unexpected(ShapeError("cannot broadcast " + a.to_string() + " with " +
                                              b.to_string()));
        }
        result.push_back(std::max(ea, eb));
    }
    return result;
}

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    auto result = try_broadcast_shapes(a, b);
    if (!result) {
        throw result.error();
    }
    return *result;
}

bool is_broadcastable_to(const Shape& from, const Shape& to) {
    if (from.rank() > to.rank()) {
        return false;
    }
    for (std::size_t offset = 0; offset < to.rank(); ++offset) {
        const Index ef = extent_from_right(from, offset);
        const Index et = extent_from_right(to, offset);
        if (ef != et && ef != 1) {
            return false;
        }
    }
    return true;
}

Dims broadcast_reduced_axes(const Shape& original, const Shape& broadcasted) {
    if (!is_broadcastable_to(original, broadcasted)) {
        throw ShapeError(original.to_string() + " does not broadcast to " + broadcasted.to_string());
    }

    Dims              axes;
    const std::size_t rank = broadcasted.rank();
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const std::size_t offset = rank - 1 - axis;
        if (extent_from_right(original, offset) != broadcasted[axis]) {
            axes.push_back(static_cast<Index>(axis));
        }
    }
    return axes;
}

} // namespace tensora
