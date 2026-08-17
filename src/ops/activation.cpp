#include "tensora/ops/activation.hpp"

#include <cmath>

namespace tensora::ops {

namespace {

constexpr Scalar gelu_coefficient = static_cast<Scalar>(0.044715);
const Scalar     gelu_scale       = std::sqrt(Scalar{2} / std::acos(Scalar{-1}));

Index row_width(const Shape& shape) {
    if (shape.rank() == 0) {
        throw ShapeError("softmax needs rank >= 1");
    }
    return shape[shape.rank() - 1];
}

// Subtracting the row maximum before exponentiating is what keeps this finite
// for large logits (spec R5.6).
Tensor log_softmax_forward(const Tensor& source) {
    const Tensor input = source.contiguous();
    const Index  cols  = row_width(input.shape());
    const Index  rows  = input.size() / cols;

    Tensor out(input.shape());
    for (Index row = 0; row < rows; ++row) {
        const Scalar* in  = input.data() + row * cols;
        Scalar*       dst = out.data() + row * cols;

        Scalar peak = in[0];
        for (Index i = 1; i < cols; ++i) {
            peak = in[i] > peak ? in[i] : peak;
        }
        Scalar total = 0;
        for (Index i = 0; i < cols; ++i) {
            total += std::exp(in[i] - peak);
        }
        const Scalar offset = peak + std::log(total);
        for (Index i = 0; i < cols; ++i) {
            dst[i] = in[i] - offset;
        }
    }
    return out;
}

// out_j = softmax_j, g_j -> out_j * (g_j - sum_k g_k * out_k)
template <typename Weight>
Tensor row_correct(const Tensor& g, const Tensor& out, Weight weight) {
    const Tensor grad  = g.contiguous();
    const Index  cols  = row_width(out.shape());
    const Index  rows  = out.size() / cols;

    Tensor result(out.shape());
    for (Index row = 0; row < rows; ++row) {
        const Scalar* gp  = grad.data() + row * cols;
        const Scalar* op  = out.data() + row * cols;
        Scalar*       dst = result.data() + row * cols;

        Scalar total = 0;
        for (Index i = 0; i < cols; ++i) {
            total += gp[i] * weight(op[i]);
        }
        for (Index i = 0; i < cols; ++i) {
            dst[i] = weight(op[i]) * (gp[i] - total);
        }
    }
    return result;
}

} // namespace

Variable relu(const Variable& x) {
    return make_unary(x, map(x.value(), [](Scalar v) { return v > 0 ? v : Scalar{0}; }),
                      [](const Tensor& g, const Tensor& in, const Tensor&) {
                          return zip(g, in, [](Scalar gv, Scalar iv) {
                              return iv > 0 ? gv : Scalar{0};
                          });
                      });
}

Variable sigmoid(const Variable& x) {
    return make_unary(
        x, map(x.value(), [](Scalar v) { return Scalar{1} / (Scalar{1} + std::exp(-v)); }),
        [](const Tensor& g, const Tensor&, const Tensor& out) {
            return zip(g, out, [](Scalar gv, Scalar ov) { return gv * ov * (Scalar{1} - ov); });
        });
}

Variable gelu(const Variable& x) {
    const Scalar scale = gelu_scale;
    return make_unary(
        x,
        map(x.value(),
            [scale](Scalar v) {
                const Scalar inner = scale * (v + gelu_coefficient * v * v * v);
                return Scalar{0.5} * v * (Scalar{1} + std::tanh(inner));
            }),
        [scale](const Tensor& g, const Tensor& in, const Tensor&) {
            return zip(g, in, [scale](Scalar gv, Scalar v) {
                const Scalar inner = scale * (v + gelu_coefficient * v * v * v);
                const Scalar t     = std::tanh(inner);
                const Scalar slope = Scalar{0.5} * (Scalar{1} + t) +
                                     Scalar{0.5} * v * (Scalar{1} - t * t) * scale *
                                         (Scalar{1} + Scalar{3} * gelu_coefficient * v * v);
                return gv * slope;
            });
        });
}

Variable softmax(const Variable& x) {
    return make_unary(x, map(log_softmax_forward(x.value()), [](Scalar v) { return std::exp(v); }),
                      [](const Tensor& g, const Tensor&, const Tensor& out) {
                          return row_correct(g, out, [](Scalar ov) { return ov; });
                      });
}

Variable log_softmax(const Variable& x) {
    return make_unary(x, log_softmax_forward(x.value()),
                      [](const Tensor& g, const Tensor&, const Tensor& out) {
                          // d/dx log_softmax = g - softmax * sum(g)
                          const Tensor grad  = g.contiguous();
                          const Index  cols  = row_width(out.shape());
                          const Index  rows  = out.size() / cols;

                          Tensor result(out.shape());
                          for (Index row = 0; row < rows; ++row) {
                              const Scalar* gp  = grad.data() + row * cols;
                              const Scalar* op  = out.data() + row * cols;
                              Scalar*       dst = result.data() + row * cols;

                              Scalar total = 0;
                              for (Index i = 0; i < cols; ++i) {
                                  total += gp[i];
                              }
                              for (Index i = 0; i < cols; ++i) {
                                  dst[i] = gp[i] - std::exp(op[i]) * total;
                              }
                          }
                          return result;
                      });
}

} // namespace tensora::ops
