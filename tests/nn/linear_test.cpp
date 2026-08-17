#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/nn/linear.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/ops/reduce.hpp"

#include <algorithm>
#include <cmath>

using namespace tensora;
using namespace tensora::nn;

namespace {

Rng& generator() {
    static Rng rng(11);
    return rng;
}

} // namespace

TENSORA_TEST(linear_shapes_and_bias_broadcast_over_the_batch) {
    autograd::tape().clear();

    Linear         layer(3, 2, generator());
    const Variable out = layer.forward(Variable(uniform(Shape({4, 5, 3}), -1, 1, generator())));

    TT_CHECK(out.shape() == Shape({4, 5, 2}));
    TT_CHECK(layer.weight().value().shape() == Shape({3, 2}));
    TT_CHECK(layer.bias() != nullptr);
    TT_CHECK(layer.bias()->value().shape() == Shape{2});
}

TENSORA_TEST(linear_without_bias_registers_only_the_weight) {
    autograd::tape().clear();

    Linear layer(3, 2, generator(), false);
    TT_CHECK(layer.bias() == nullptr);
    TT_CHECK_EQ(layer.named_parameters().size(), std::size_t{1});
}

TENSORA_TEST(kaiming_initialisation_scales_with_fan_in) {
    autograd::tape().clear();

    Linear narrow(4, 64, generator());
    Linear wide(256, 64, generator());

    const auto spread = [](const Tensor& weight) {
        Scalar total = 0;
        for (Index i = 0; i < weight.size(); ++i) {
            total += weight.flat(i) * weight.flat(i);
        }
        return total / static_cast<Scalar>(weight.size());
    };
    // Variance is 2/fan_in, so a 64x wider input must shrink it by roughly 64x.
    const Scalar ratio = spread(narrow.weight().value()) / spread(wide.weight().value());
    TT_CHECK(ratio > 32 && ratio < 128);
}

// The layer as a whole is a function of its parameters, so the whole layer is
// what gets checked here — module included, not just the ops it calls.
TENSORA_TEST(gradcheck_linear_through_the_module_itself) {
    Linear       layer(4, 3, generator());
    const Tensor input = uniform(Shape{2, 4}, -1, 1, generator());

    const auto loss = [&layer, &input] {
        return ops::sum(layer.forward(Variable(input))).value().flat(0);
    };

    autograd::tape().clear();
    ops::sum(layer.forward(Variable(input))).backward();

    Scalar worst = 0;
    for (Parameter* parameter : layer.parameters()) {
        const Tensor analytic = parameter->grad().clone();
        for (Index i = 0; i < parameter->value().size(); ++i) {
            const Scalar original = parameter->value().flat(i);

            const autograd::NoGradGuard guard;
            parameter->value().flat(i) = original + test::gradcheck_step;
            const Scalar plus          = loss();
            parameter->value().flat(i) = original - test::gradcheck_step;
            const Scalar minus         = loss();
            parameter->value().flat(i) = original;

            const Scalar numeric = (plus - minus) / (2 * test::gradcheck_step);
            worst = std::max(worst, std::abs(analytic.flat(i) - numeric) /
                                        std::max({std::abs(numeric), Scalar{1}}));
        }
    }
    TT_CHECK_NEAR(worst, 0, test::gradcheck_tolerance);
}
