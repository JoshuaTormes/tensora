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
    // One dense pass beats decoding strides per element; clone() already walks a
    // strided view efficiently.
    const Tensor dense = source.contiguous();
    const Shape& shape = dense.shape();

    Shape kept;
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        kept.push_back(contains(axes, axis) ? 1 : shape[axis]);
    }

    Tensor      out(kept);
    const Index count       = dense.size();
    const auto  rank        = shape.rank();
    const auto  out_strides = contiguous_strides(kept);

    // Trailing axes that survive the reduction map one-to-one onto contiguous
    // output, so they are added as a straight run; only the axes that actually
    // collapse need the odometer, which replaces a divide per axis per element.
    Index       run   = 1;
    std::size_t outer = rank;
    while (outer > 0 && kept[outer - 1] == shape[outer - 1] && out_strides[outer - 1] == run) {
        run *= shape[outer - 1];
        --outer;
    }

    const Scalar*               values = dense.data();
    Scalar*                     target = out.data();
    std::array<Index, max_rank> coords{};
    Index                       position = 0;
    for (Index written = 0; written < count; written += run) {
        for (Index j = 0; j < run; ++j) {
            target[position + j] += values[written + j];
        }

        for (std::size_t axis = outer; axis-- > 0;) {
            const Index stride = kept[axis] == 1 ? 0 : out_strides[axis];
            if (++coords[axis] < shape[axis]) {
                position += stride;
                break;
            }
            coords[axis] = 0;
            position -= stride * (shape[axis] - 1);
        }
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
