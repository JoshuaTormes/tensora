#include "tensora/ops/common.hpp"

#include <array>

namespace tensora::ops {

namespace {

bool contains(const Dims& axes, std::size_t axis) {
    for (Index candidate : axes) {
        if (static_cast<std::size_t>(candidate) == axis) {
            return true;
        }
    }
    return false;
}

} // namespace

Dims all_axes(std::size_t rank) {
    Dims axes;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        axes.push_back(static_cast<Index>(axis));
    }
    return axes;
}

Tensor sum_over(const Tensor& source, const Dims& axes, bool keepdim) {
    const Shape& shape = source.shape();

    Shape kept;
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        kept.push_back(contains(axes, axis) ? 1 : shape[axis]);
    }

    Tensor      out(kept);
    const Index count       = source.size();
    const auto  rank        = shape.rank();
    const auto  out_strides = contiguous_strides(kept);

    std::array<Index, max_rank> coords{};
    for (Index i = 0; i < count; ++i) {
        Index remaining = i;
        for (std::size_t axis = rank; axis-- > 0;) {
            coords[axis] = remaining % shape[axis];
            remaining /= shape[axis];
        }
        Index position = 0;
        for (std::size_t axis = 0; axis < rank; ++axis) {
            position += (kept[axis] == 1 ? 0 : coords[axis]) * out_strides[axis];
        }
        out.data()[position] += source.flat(i);
    }

    if (keepdim) {
        return out;
    }

    Shape squeezed;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        if (!contains(axes, axis)) {
            squeezed.push_back(shape[axis]);
        }
    }
    return out.reshape(squeezed);
}

Tensor reduce_to_shape(const Tensor& gradient, const Shape& target) {
    if (gradient.shape() == target) {
        return gradient;
    }
    const Dims axes = broadcast_reduced_axes(target, gradient.shape());
    return sum_over(gradient, axes, true).reshape(target);
}

} // namespace tensora::ops
