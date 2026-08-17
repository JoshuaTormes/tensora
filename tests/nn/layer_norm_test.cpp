#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/nn/layer_norm.hpp"
#include "tensora/ops/elementwise.hpp"
#include "tensora/ops/reduce.hpp"

#include <cmath>

using namespace tensora;
using namespace tensora::nn;

namespace {

using Inputs = const std::vector<Variable>&;

Rng& generator() {
    static Rng rng(23);
    return rng;
}

constexpr Scalar epsilon = static_cast<Scalar>(1e-5);

} // namespace

TENSORA_TEST(layer_norm_gives_each_row_zero_mean_and_unit_deviation) {
    autograd::tape().clear();

    constexpr Index rows = 3;
    constexpr Index cols = 6;
    const Variable  out  = layer_norm(Variable(uniform(Shape({rows, cols}), -5, 5, generator())),
                                      Variable(ones(Shape{cols})), Variable(zeros(Shape{cols})),
                                      epsilon);

    for (Index row = 0; row < rows; ++row) {
        Scalar mean = 0;
        for (Index i = 0; i < cols; ++i) {
            mean += out.value().flat(row * cols + i);
        }
        mean /= static_cast<Scalar>(cols);

        Scalar variance = 0;
        for (Index i = 0; i < cols; ++i) {
            const Scalar centred = out.value().flat(row * cols + i) - mean;
            variance += centred * centred;
        }
        variance /= static_cast<Scalar>(cols);

        TT_CHECK_NEAR(mean, 0, 1e-5);
        TT_CHECK_NEAR(std::sqrt(variance), 1, 1e-4);
    }
}

TENSORA_TEST(layer_norm_applies_the_learnable_scale_and_shift) {
    autograd::tape().clear();

    const Tensor input = uniform(Shape({2, 4}), -2, 2, generator());
    const Tensor gamma = from_data(Shape{4}, {2, 3, 4, 5});
    const Tensor beta  = from_data(Shape{4}, {1, -1, 0.5, -0.5});

    const Variable plain =
        layer_norm(Variable(input), Variable(ones(Shape{4})), Variable(zeros(Shape{4})), epsilon);
    const Variable scaled = layer_norm(Variable(input), Variable(gamma), Variable(beta), epsilon);

    for (Index i = 0; i < scaled.size(); ++i) {
        const Index column   = i % 4;
        const Scalar expected = plain.value().flat(i) * gamma.flat(column) + beta.flat(column);
        TT_CHECK_NEAR(scaled.value().flat(i), expected, 1e-5);
    }
}

TENSORA_TEST(gradcheck_layer_norm_over_input_scale_and_shift) {
    const Scalar error = test::gradcheck(
        [](Inputs v) { return layer_norm(v[0], v[1], v[2], epsilon); },
        {uniform(Shape({3, 5}), -2, 2, generator()), uniform(Shape{5}, 0.5, 1.5, generator()),
         uniform(Shape{5}, -1, 1, generator())},
        generator());

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(gradcheck_layer_norm_through_the_module) {
    LayerNorm    layer(4);
    const Tensor input = uniform(Shape({3, 4}), -2, 2, generator());

    const Scalar error = test::gradcheck_parameters(layer.parameters(), [&layer, &input] {
        return ops::sum(ops::pow(layer.forward(Variable(input)), 2));
    });

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(layer_norm_rejects_a_scale_that_does_not_match_the_last_axis) {
    autograd::tape().clear();

    TT_REQUIRE_THROWS(layer_norm(Variable(zeros(Shape({2, 4}))), Variable(ones(Shape{3})),
                                 Variable(zeros(Shape{4})), epsilon),
                      ShapeError);
}
