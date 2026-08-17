#include "tensora/ops/arith.hpp"

namespace tensora::ops {

namespace {

Scalar plus(Scalar a, Scalar b) { return a + b; }
Scalar minus(Scalar a, Scalar b) { return a - b; }
Scalar times(Scalar a, Scalar b) { return a * b; }
Scalar over(Scalar a, Scalar b) { return a / b; }

} // namespace

Variable add(const Variable& a, const Variable& b) {
    return make_binary(
        a, b, zip(a.value(), b.value(), plus),
        [](const Tensor& g, const Tensor&, const Tensor&) { return g; },
        [](const Tensor& g, const Tensor&, const Tensor&) { return g; });
}

Variable sub(const Variable& a, const Variable& b) {
    return make_binary(
        a, b, zip(a.value(), b.value(), minus),
        [](const Tensor& g, const Tensor&, const Tensor&) { return g; },
        [](const Tensor& g, const Tensor&, const Tensor&) {
            return map(g, [](Scalar v) { return -v; });
        });
}

Variable mul(const Variable& a, const Variable& b) {
    return make_binary(
        a, b, zip(a.value(), b.value(), times),
        [](const Tensor& g, const Tensor&, const Tensor& rhs) { return zip(g, rhs, times); },
        [](const Tensor& g, const Tensor& lhs, const Tensor&) { return zip(g, lhs, times); });
}

Variable div(const Variable& a, const Variable& b) {
    return make_binary(
        a, b, zip(a.value(), b.value(), over),
        [](const Tensor& g, const Tensor&, const Tensor& rhs) { return zip(g, rhs, over); },
        [](const Tensor& g, const Tensor& lhs, const Tensor& rhs) {
            // d(a/b)/db = -a / b^2
            const Tensor scaled = zip(g, lhs, times);
            return zip(scaled, rhs, [](Scalar s, Scalar denominator) {
                return -s / (denominator * denominator);
            });
        });
}

Variable neg(const Variable& x) {
    return make_unary(
        x, map(x.value(), [](Scalar v) { return -v; }),
        [](const Tensor& g, const Tensor&, const Tensor&) {
            return map(g, [](Scalar v) { return -v; });
        });
}

Variable add_scalar(const Variable& x, Scalar value) {
    return make_unary(
        x, map(x.value(), [value](Scalar v) { return v + value; }),
        [](const Tensor& g, const Tensor&, const Tensor&) { return g; });
}

Variable mul_scalar(const Variable& x, Scalar value) {
    return make_unary(
        x, map(x.value(), [value](Scalar v) { return v * value; }),
        [value](const Tensor& g, const Tensor&, const Tensor&) {
            return map(g, [value](Scalar v) { return v * value; });
        });
}

} // namespace tensora::ops
