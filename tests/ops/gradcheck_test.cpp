#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/ops/activation.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/elementwise.hpp"
#include "tensora/ops/indexing.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/ops/reduce.hpp"
#include "tensora/ops/shape.hpp"

using namespace tensora;
using namespace tensora::ops;
using tensora::autograd::Variable;
using tensora::test::gradcheck;
using tensora::test::gradcheck_tolerance;

namespace {

using Inputs = const std::vector<Variable>&;

Rng& generator() {
    static Rng rng(20260817);
    return rng;
}

// Values are kept away from 0 so that kinks (relu) and poles (log, div) are not
// straddled by the finite-difference step.
Tensor spread(const Shape& shape, Scalar low, Scalar high) {
    return uniform(shape, low, high, generator());
}

#define TT_GRADCHECK(fn, ...)                                                                      \
    TT_CHECK_NEAR(gradcheck(fn, {__VA_ARGS__}, generator()), 0, gradcheck_tolerance)

} // namespace

TENSORA_TEST(gradcheck_add_with_broadcast) {
    TT_GRADCHECK([](Inputs v) { return v[0] + v[1]; }, spread(Shape{3, 4}, 1, 2),
                 spread(Shape{4}, 1, 2));
}

TENSORA_TEST(gradcheck_sub_and_neg) {
    TT_GRADCHECK([](Inputs v) { return neg(v[0] - v[1]); }, spread(Shape{3, 2}, 1, 2),
                 spread(Shape{3, 2}, 1, 2));
}

TENSORA_TEST(gradcheck_mul_with_broadcast) {
    TT_GRADCHECK([](Inputs v) { return v[0] * v[1]; }, spread(Shape({2, 3, 1}), 1, 2),
                 spread(Shape{3, 4}, 1, 2));
}

TENSORA_TEST(gradcheck_div) {
    TT_GRADCHECK([](Inputs v) { return v[0] / v[1]; }, spread(Shape{3, 3}, 1, 2),
                 spread(Shape{3, 3}, 2, 4));
}

TENSORA_TEST(gradcheck_shared_input_accumulates) {
    TT_GRADCHECK([](Inputs v) { return v[0] * v[0] + v[0]; }, spread(Shape{4}, 1, 2));
}

TENSORA_TEST(gradcheck_exp_log_sqrt_pow_tanh) {
    TT_GRADCHECK([](Inputs v) { return exp(v[0]); }, spread(Shape{5}, -1, 1));
    TT_GRADCHECK([](Inputs v) { return log(v[0]); }, spread(Shape{5}, 1, 3));
    TT_GRADCHECK([](Inputs v) { return sqrt(v[0]); }, spread(Shape{5}, 1, 3));
    TT_GRADCHECK([](Inputs v) { return pow(v[0], 3); }, spread(Shape{5}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return tanh(v[0]); }, spread(Shape{5}, -1, 1));
}

TENSORA_TEST(gradcheck_sum_and_mean) {
    TT_GRADCHECK([](Inputs v) { return sum(v[0], Dims{1}); }, spread(Shape{3, 4}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return sum(v[0], Dims{1}, true); }, spread(Shape{3, 4}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return mean(v[0], Dims{0}); }, spread(Shape{3, 4}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return mean(v[0]); }, spread(Shape{3, 4}, 1, 2));
}

TENSORA_TEST(gradcheck_max) {
    TT_GRADCHECK([](Inputs v) { return max(v[0], Dims{1}); }, spread(Shape{3, 4}, 1, 5));
}

TENSORA_TEST(gradcheck_matmul) {
    TT_GRADCHECK([](Inputs v) { return matmul(v[0], v[1]); }, spread(Shape{3, 4}, 1, 2),
                 spread(Shape{4, 2}, 1, 2));
}

TENSORA_TEST(gradcheck_matmul_batched) {
    TT_GRADCHECK([](Inputs v) { return matmul(v[0], v[1]); }, spread(Shape({2, 3, 4}), 1, 2),
                 spread(Shape({2, 4, 3}), 1, 2));
}

TENSORA_TEST(gradcheck_matmul_with_broadcast_weight) {
    TT_GRADCHECK([](Inputs v) { return matmul(v[0], v[1]); }, spread(Shape({2, 3, 4}), 1, 2),
                 spread(Shape{4, 2}, 1, 2));
}

TENSORA_TEST(gradcheck_shape_ops) {
    TT_GRADCHECK([](Inputs v) { return reshape(v[0], Shape{4, 3}); }, spread(Shape{3, 4}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return transpose(v[0], 0, 1); }, spread(Shape{3, 4}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return permute(v[0], Dims({2, 0, 1})); },
                 spread(Shape({2, 3, 4}), 1, 2));
    TT_GRADCHECK([](Inputs v) { return slice(v[0], 1, 1, 3); }, spread(Shape{3, 4}, 1, 2));
    TT_GRADCHECK([](Inputs v) { return expand(v[0], Shape{3, 4}); }, spread(Shape{1, 4}, 1, 2));
}

TENSORA_TEST(gradcheck_concat) {
    TT_GRADCHECK([](Inputs v) { return concat({v[0], v[1], v[2]}, 0); }, spread(Shape{2, 3}, 1, 2),
                 spread(Shape{1, 3}, 1, 2), spread(Shape{3, 3}, 1, 2));
}

TENSORA_TEST(gradcheck_activations) {
    TT_GRADCHECK([](Inputs v) { return relu(v[0]); }, spread(Shape{6}, 0.5, 2));
    TT_GRADCHECK([](Inputs v) { return relu(neg(v[0])); }, spread(Shape{6}, 0.5, 2));
    TT_GRADCHECK([](Inputs v) { return sigmoid(v[0]); }, spread(Shape{6}, -2, 2));
    TT_GRADCHECK([](Inputs v) { return gelu(v[0]); }, spread(Shape{6}, -2, 2));
}

TENSORA_TEST(gradcheck_softmax_and_log_softmax) {
    TT_GRADCHECK([](Inputs v) { return softmax(v[0]); }, spread(Shape{3, 5}, -2, 2));
    TT_GRADCHECK([](Inputs v) { return log_softmax(v[0]); }, spread(Shape{3, 5}, -2, 2));
}

TENSORA_TEST(gradcheck_gather) {
    const Tensor indices = from_data(Shape{4}, {2, 0, 2, 1});
    TT_GRADCHECK([&indices](Inputs v) { return gather(v[0], indices); },
                 spread(Shape{3, 4}, 1, 2));
}

TENSORA_TEST(gradcheck_composed_mlp_layer) {
    // The composition every later phase relies on: affine, activation, reduction.
    TT_GRADCHECK(
        [](Inputs v) {
            return mean(log_softmax(matmul(relu(matmul(v[0], v[1]) + v[2]), v[3])));
        },
        spread(Shape{4, 3}, 0.5, 1.5), spread(Shape{3, 5}, 0.5, 1.5), spread(Shape{5}, 0.5, 1.5),
        spread(Shape{5, 2}, 0.5, 1.5));
}
