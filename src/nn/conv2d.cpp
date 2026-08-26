#include "tensora/nn/conv2d.hpp"

#include "tensora/ops/arith.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/ops/shape.hpp"
#include "tensora/tensor/factory.hpp"
#include "tensora/tensor/init.hpp"

namespace tensora::nn {

Conv2d::Conv2d(Index in_channels, Index out_channels, const ops::Window& window, Rng& rng,
               bool bias)
    : window_(window), in_channels_(in_channels), out_channels_(out_channels) {
    // Storing the patch flattened makes fan-in fall out of the shape itself:
    // kaiming_uniform reads C_in*kh*kw without being told what a kernel is.
    Tensor weight =
        zeros(Shape{in_channels * window.kernel_h * window.kernel_w, out_channels});
    kaiming_uniform(weight, rng);
    weight_ = &register_parameter("weight", std::move(weight));

    if (bias) {
        bias_ = &register_parameter("bias", zeros(Shape{out_channels}));
    }
}

Variable Conv2d::forward(const Variable& input) {
    const Shape& shape = input.shape();
    if (shape.rank() != 4 || shape[1] != in_channels_) {
        throw ShapeError("Conv2d expects (N, " + std::to_string(in_channels_) + ", H, W), got " +
                         shape.to_string());
    }
    const ops::WindowShape out = ops::window_shape(shape, window_);

    // (N, C_in*kh*kw, L) -> (N, L, C_in*kh*kw): one row per window position, so
    // the matmul below is the same one Linear runs over a batch of sequences.
    const Variable patches   = ops::transpose(ops::unfold(input, window_), 1, 2);
    const Variable projected = ops::matmul(patches, weight_->variable());
    const Variable biased =
        bias_ == nullptr ? projected : ops::add(projected, bias_->variable());

    return ops::reshape(ops::transpose(biased, 1, 2),
                        Shape{shape[0], out_channels_, out.height, out.width});
}

} // namespace tensora::nn
