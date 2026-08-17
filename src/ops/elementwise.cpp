#include "tensora/ops/elementwise.hpp"

#include <cmath>

namespace tensora::ops {

Variable exp(const Variable& x) {
    return make_unary(
        x, map(x.value(), [](Scalar v) { return std::exp(v); }),
        // d(e^x) = e^x, already computed as the output.
        [](const Tensor& g, const Tensor&, const Tensor& out) {
            return zip(g, out, [](Scalar a, Scalar b) { return a * b; });
        });
}

Variable log(const Variable& x) {
    return make_unary(
        x, map(x.value(), [](Scalar v) { return std::log(v); }),
        [](const Tensor& g, const Tensor& in, const Tensor&) {
            return zip(g, in, [](Scalar a, Scalar b) { return a / b; });
        });
}

Variable sqrt(const Variable& x) {
    return make_unary(
        x, map(x.value(), [](Scalar v) { return std::sqrt(v); }),
        [](const Tensor& g, const Tensor&, const Tensor& out) {
            return zip(g, out, [](Scalar a, Scalar b) { return a / (Scalar{2} * b); });
        });
}

Variable pow(const Variable& x, Scalar exponent) {
    return make_unary(
        x, map(x.value(), [exponent](Scalar v) { return std::pow(v, exponent); }),
        [exponent](const Tensor& g, const Tensor& in, const Tensor&) {
            return zip(g, in, [exponent](Scalar a, Scalar b) {
                return a * exponent * std::pow(b, exponent - Scalar{1});
            });
        });
}

Variable tanh(const Variable& x) {
    return make_unary(
        x, map(x.value(), [](Scalar v) { return std::tanh(v); }),
        [](const Tensor& g, const Tensor&, const Tensor& out) {
            return zip(g, out, [](Scalar a, Scalar b) { return a * (Scalar{1} - b * b); });
        });
}

} // namespace tensora::ops
