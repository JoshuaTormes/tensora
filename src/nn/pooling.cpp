#include "tensora/nn/pooling.hpp"

#include "tensora/ops/reduce.hpp"
#include "tensora/ops/shape.hpp"

namespace tensora::nn {

MaxPool2d::MaxPool2d(Index kernel, std::optional<Index> stride)
    : window_{kernel, kernel, stride.value_or(kernel), 0} {}

Variable MaxPool2d::forward(const Variable& input) {
    const Shape& shape = input.shape();
    if (shape.rank() != 4) {
        throw ShapeError("MaxPool2d expects a rank-4 (N, C, H, W) input, got " +
                         shape.to_string());
    }
    const ops::WindowShape out     = ops::window_shape(shape, window_);
    const Index            channels = shape[1];
    const Index            patch    = window_.kernel_h * window_.kernel_w;

    // unfold stacks rows as (channel, position-in-window), so splitting that
    // axis in two puts the window on its own axis for ops::max to reduce.
    const Variable columns = ops::reshape(ops::unfold(input, window_),
                                          Shape{shape[0], channels, patch, out.columns()});
    const Variable pooled  = ops::max(columns, Dims{2});

    return ops::reshape(pooled, Shape{shape[0], channels, out.height, out.width});
}

} // namespace tensora::nn
