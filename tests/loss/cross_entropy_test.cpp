#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/loss/cross_entropy.hpp"
#include "tensora/loss/mse.hpp"
#include "tensora/ops/activation.hpp"

#include <cmath>

using namespace tensora;
using namespace tensora::loss;

namespace {

Rng& generator() {
    static Rng rng(101);
    return rng;
}

} // namespace

TENSORA_TEST(cross_entropy_matches_the_naive_composition) {
    autograd::tape().clear();

    const Tensor   logits  = from_data(Shape{2, 3}, {1, 2, 3, 0.5, -1, 0.25});
    const Tensor   targets = from_data(Shape{2}, {2, 0});
    const Variable fused   = cross_entropy(Variable::parameter(logits), targets);

    const Tensor log_probabilities = ops::log_softmax(Variable(logits)).value();
    const Scalar expected =
        -(log_probabilities.flat(2) + log_probabilities.flat(3)) / static_cast<Scalar>(2);

    TT_CHECK_NEAR(fused.value().flat(0), expected, 1e-5);
}

TENSORA_TEST(cross_entropy_stays_finite_for_extreme_logits) {
    autograd::tape().clear();

    const Tensor   logits  = from_data(Shape{2, 2}, {100, -100, -100, 100});
    const Tensor   targets = from_data(Shape{2}, {0, 1});
    const Variable loss    = cross_entropy(Variable::parameter(logits), targets);

    TT_CHECK(std::isfinite(loss.value().flat(0)));
    TT_CHECK_NEAR(loss.value().flat(0), 0, 1e-6);

    loss.backward();
    const Tensor& gradient = autograd::tape().gradient(loss.node());
    TT_CHECK(std::isfinite(gradient.flat(0)));
}

TENSORA_TEST(gradcheck_fused_cross_entropy) {
    const Tensor targets = from_data(Shape{4}, {0, 2, 1, 2});
    const Scalar error   = test::gradcheck(
        [&targets](const std::vector<Variable>& v) { return cross_entropy(v[0], targets); },
        {uniform(Shape{4, 3}, -2, 2, generator())}, generator());

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(cross_entropy_gradient_is_softmax_minus_onehot_over_n) {
    autograd::tape().clear();

    const Variable logits  = Variable::parameter(from_data(Shape{2, 3}, {1, 2, 3, 0.5, -1, 0.25}));
    const Tensor   targets = from_data(Shape{2}, {2, 0});

    cross_entropy(logits, targets).backward();

    const Tensor probabilities = ops::softmax(Variable(logits.value())).value();
    for (Index row = 0; row < 2; ++row) {
        for (Index i = 0; i < 3; ++i) {
            const Index  flat     = row * 3 + i;
            const Scalar onehot   = i == static_cast<Index>(targets.flat(row)) ? 1 : 0;
            const Scalar expected = (probabilities.flat(flat) - onehot) / static_cast<Scalar>(2);
            TT_CHECK_NEAR(logits.grad().flat(flat), expected, 1e-5);
        }
    }
}

TENSORA_TEST(cross_entropy_rejects_bad_shapes_and_labels) {
    autograd::tape().clear();

    const Variable logits = Variable::parameter(zeros(Shape{2, 3}));
    TT_REQUIRE_THROWS(cross_entropy(logits, from_data(Shape{3}, {0, 1, 2})), ShapeError);
    TT_REQUIRE_THROWS(cross_entropy(logits, from_data(Shape{2}, {0, 7})), IndexError);
}

TENSORA_TEST(mse_reduces_by_mean_or_sum) {
    autograd::tape().clear();

    const Variable prediction = Variable::parameter(from_data(Shape{2, 2}, {1, 2, 3, 4}));
    const Variable target     = Variable(from_data(Shape{2, 2}, {0, 0, 0, 0}));

    TT_CHECK_NEAR(mse_loss(prediction, target).value().flat(0), static_cast<Scalar>(7.5), 1e-5);
    TT_CHECK_NEAR(mse_loss(prediction, target, Reduction::Sum).value().flat(0),
                  static_cast<Scalar>(30), 1e-5);
}

TENSORA_TEST(gradcheck_mse) {
    const Tensor target = uniform(Shape{3, 2}, -1, 1, generator());
    const Scalar error  = test::gradcheck(
        [&target](const std::vector<Variable>& v) { return mse_loss(v[0], Variable(target)); },
        {uniform(Shape{3, 2}, -1, 1, generator())}, generator());

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}
