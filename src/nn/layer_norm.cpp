#include "tensora/nn/layer_norm.hpp"

#include "tensora/tensor/factory.hpp"

#include <cmath>

namespace tensora::nn {

namespace {

using autograd::NodeId;
using autograd::no_node;
using autograd::Tape;
using autograd::tape;

Index row_width(const Shape& shape) {
    if (shape.rank() == 0) {
        throw ShapeError("layer_norm needs rank >= 1");
    }
    return shape[shape.rank() - 1];
}

} // namespace

Variable layer_norm(const Variable& input, const Variable& gamma, const Variable& beta,
                    Scalar epsilon) {
    const Shape& shape = input.shape();
    const Index  cols  = row_width(shape);
    const Index  rows  = input.size() / cols;

    if (gamma.size() != cols || beta.size() != cols) {
        throw ShapeError("layer_norm scale and shift must match the last axis of " +
                         shape.to_string());
    }

    const Tensor source     = input.value().contiguous();
    const Tensor scale      = gamma.value().contiguous();
    const Tensor shift      = beta.value().contiguous();
    Tensor       normalised(shape);
    Tensor       inverse_sigma(Shape{rows});
    Tensor       value(shape);

    for (Index row = 0; row < rows; ++row) {
        const Scalar* in   = source.data() + row * cols;
        Scalar*       hat  = normalised.data() + row * cols;
        Scalar*       out  = value.data() + row * cols;

        Scalar mean = 0;
        for (Index i = 0; i < cols; ++i) {
            mean += in[i];
        }
        mean /= static_cast<Scalar>(cols);

        Scalar variance = 0;
        for (Index i = 0; i < cols; ++i) {
            const Scalar centred = in[i] - mean;
            variance += centred * centred;
        }
        variance /= static_cast<Scalar>(cols);

        const Scalar inverse = 1 / std::sqrt(variance + epsilon);
        inverse_sigma.data()[row] = inverse;
        for (Index i = 0; i < cols; ++i) {
            hat[i] = (in[i] - mean) * inverse;
            out[i] = scale.data()[i] * hat[i] + shift.data()[i];
        }
    }

    if (!tape().recording() ||
        (!input.requires_grad() && !gamma.requires_grad() && !beta.requires_grad())) {
        return Variable(std::move(value));
    }

    const NodeId node = tape().record(
        shape, [x = input.node(), g = gamma.node(), b = beta.node(), normalised, inverse_sigma,
                scale, rows, cols](const Tensor& grad, Tape& t) {
            const Tensor dy = grad.contiguous();

            if (g != no_node || b != no_node) {
                Tensor d_scale(Shape{cols});
                Tensor d_shift(Shape{cols});
                d_scale.fill(0);
                d_shift.fill(0);
                for (Index row = 0; row < rows; ++row) {
                    const Scalar* dyp = dy.data() + row * cols;
                    const Scalar* hat = normalised.data() + row * cols;
                    for (Index i = 0; i < cols; ++i) {
                        d_scale.data()[i] += dyp[i] * hat[i];
                        d_shift.data()[i] += dyp[i];
                    }
                }
                if (g != no_node) {
                    t.accumulate(g, d_scale);
                }
                if (b != no_node) {
                    t.accumulate(b, d_shift);
                }
            }

            if (x == no_node) {
                return;
            }
            Tensor      dx(dy.shape());
            const auto  width = static_cast<Scalar>(cols);
            for (Index row = 0; row < rows; ++row) {
                const Scalar* dyp = dy.data() + row * cols;
                const Scalar* hat = normalised.data() + row * cols;
                Scalar*       out = dx.data() + row * cols;

                Scalar mean_g     = 0;
                Scalar mean_g_hat = 0;
                for (Index i = 0; i < cols; ++i) {
                    const Scalar scaled = dyp[i] * scale.data()[i];
                    mean_g += scaled;
                    mean_g_hat += scaled * hat[i];
                }
                mean_g /= width;
                mean_g_hat /= width;

                const Scalar inverse = inverse_sigma.data()[row];
                for (Index i = 0; i < cols; ++i) {
                    out[i] = (dyp[i] * scale.data()[i] - mean_g - hat[i] * mean_g_hat) * inverse;
                }
            }
            t.accumulate(x, dx);
        });

    return {std::move(value), node};
}

LayerNorm::LayerNorm(Index features, Scalar epsilon) : features_(features), epsilon_(epsilon) {
    gamma_ = &register_parameter("weight", ones(Shape{features}));
    beta_  = &register_parameter("bias", zeros(Shape{features}));
}

Variable LayerNorm::forward(const Variable& input) {
    return layer_norm(input, gamma_->variable(), beta_->variable(), epsilon_);
}

} // namespace tensora::nn
