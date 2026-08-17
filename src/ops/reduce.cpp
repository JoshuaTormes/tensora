#include "tensora/ops/reduce.hpp"

#include <array>
#include <limits>
#include <vector>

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

Shape keepdim_shape(const Shape& shape, const Dims& axes) {
    Shape kept;
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        kept.push_back(contains(axes, axis) ? 1 : shape[axis]);
    }
    return kept;
}

Index reduced_count(const Shape& shape, const Dims& axes) {
    Index count = 1;
    for (Index axis : axes) {
        count *= shape[static_cast<std::size_t>(axis)];
    }
    return count;
}

Tensor finish(Tensor kept, const Shape& shape, const Dims& axes, bool keepdim) {
    if (keepdim) {
        return kept;
    }
    Shape squeezed;
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        if (!contains(axes, axis)) {
            squeezed.push_back(shape[axis]);
        }
    }
    return kept.reshape(squeezed);
}

// Position in the keepdim-shaped output that logical index `i` of `shape` maps
// onto. Shared by the max forward and its gradient routing.
Index projected_index(Index i, const Shape& shape, const Shape& kept, const Strides& kept_strides) {
    std::array<Index, max_rank> coords{};
    Index                       remaining = i;
    for (std::size_t axis = shape.rank(); axis-- > 0;) {
        coords[axis] = remaining % shape[axis];
        remaining /= shape[axis];
    }
    Index position = 0;
    for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
        position += (kept[axis] == 1 ? 0 : coords[axis]) * kept_strides[axis];
    }
    return position;
}

} // namespace

Variable sum(const Variable& x, const Dims& axes, bool keepdim) {
    const Shape shape = x.shape();
    const Shape kept  = keepdim_shape(shape, axes);

    return make_unary(x, finish(sum_over(x.value(), axes, true), shape, axes, keepdim),
                      [shape, kept](const Tensor& g, const Tensor&, const Tensor&) {
                          return g.reshape(kept).broadcast_to(shape);
                      });
}

Variable sum(const Variable& x) { return sum(x, all_axes(x.shape().rank()), false); }

Variable mean(const Variable& x, const Dims& axes, bool keepdim) {
    const Shape  shape = x.shape();
    const Shape  kept  = keepdim_shape(shape, axes);
    const Scalar scale = Scalar{1} / static_cast<Scalar>(reduced_count(shape, axes));

    Tensor value = sum_over(x.value(), axes, true);
    for (Index i = 0; i < value.size(); ++i) {
        value.data()[i] *= scale;
    }

    return make_unary(x, finish(std::move(value), shape, axes, keepdim),
                      [shape, kept, scale](const Tensor& g, const Tensor&, const Tensor&) {
                          const Tensor spread = g.reshape(kept).broadcast_to(shape);
                          return map(spread, [scale](Scalar v) { return v * scale; });
                      });
}

Variable mean(const Variable& x) { return mean(x, all_axes(x.shape().rank()), false); }

Variable max(const Variable& x, const Dims& axes, bool keepdim) {
    const Shape   shape        = x.shape();
    const Shape   kept         = keepdim_shape(shape, axes);
    const Strides kept_strides = contiguous_strides(kept);
    const Tensor& source       = x.value();

    Tensor value(kept);
    value.fill(-std::numeric_limits<Scalar>::infinity());
    for (Index i = 0; i < source.size(); ++i) {
        Scalar&      slot    = value.data()[projected_index(i, shape, kept, kept_strides)];
        const Scalar element = source.flat(i);
        if (element > slot) {
            slot = element;
        }
    }

    return make_unary(
        x, finish(std::move(value), shape, axes, keepdim),
        [shape, kept](const Tensor& g, const Tensor& in, const Tensor& out_value) {
            const Strides     strides   = contiguous_strides(kept);
            const Tensor      maxima    = out_value.reshape(kept);
            const Tensor      flat_grad = g.contiguous().reshape(kept);
            Tensor            out(shape);
            std::vector<bool> claimed(static_cast<std::size_t>(maxima.size()), false);

            for (Index i = 0; i < in.size(); ++i) {
                const Index position = projected_index(i, shape, kept, strides);
                const auto  slot     = static_cast<std::size_t>(position);
                if (!claimed[slot] && in.flat(i) == maxima.data()[position]) {
                    claimed[slot] = true;
                    out.data()[i] = flat_grad.data()[position];
                }
            }
            return out;
        });
}

} // namespace tensora::ops
