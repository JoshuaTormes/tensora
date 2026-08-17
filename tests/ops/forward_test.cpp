#include "tensora_test.hpp"

#include "tensora/ops/activation.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/elementwise.hpp"
#include "tensora/ops/indexing.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/ops/reduce.hpp"
#include "tensora/ops/shape.hpp"

#include <cmath>

using namespace tensora;
using namespace tensora::ops;
using tensora::autograd::Variable;

namespace {

Variable param(const Shape& shape, std::initializer_list<Scalar> values) {
    return Variable::parameter(from_data(shape, values));
}

void expect_values(::tensora::test::TestContext& tt_ctx, const Tensor& actual,
                   std::initializer_list<Scalar> expected) {
    TT_CHECK_EQ(actual.size(), static_cast<Index>(expected.size()));
    Index i = 0;
    for (Scalar value : expected) {
        TT_CHECK_NEAR(actual.flat(i), value, 1e-4);
        ++i;
    }
}

} // namespace

TENSORA_TEST(arith_broadcasts_and_reduces_gradient) {
    autograd::tape().clear();

    const Variable a = param(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    const Variable b = param(Shape{3}, {10, 20, 30});

    const Variable c = a + b;
    expect_values(tt_ctx, c.value(), {11, 22, 33, 14, 25, 36});

    c.backward();
    // b is broadcast over 2 rows, so its gradient is summed back to shape (3).
    TT_CHECK(b.grad().shape() == Shape{3});
    expect_values(tt_ctx, b.grad(), {2, 2, 2});
    expect_values(tt_ctx, a.grad(), {1, 1, 1, 1, 1, 1});
}

TENSORA_TEST(elementwise_values) {
    autograd::tape().clear();

    const Variable x = param(Shape{3}, {1, 4, 9});
    expect_values(tt_ctx, sqrt(x).value(), {1, 2, 3});
    expect_values(tt_ctx, log(exp(x)).value(), {1, 4, 9});
    expect_values(tt_ctx, pow(x, 2).value(), {1, 16, 81});
}

TENSORA_TEST(reduce_over_axes) {
    autograd::tape().clear();

    const Variable x = param(Shape{2, 3}, {1, 2, 3, 4, 5, 6});

    expect_values(tt_ctx, sum(x, Dims{1}).value(), {6, 15});
    expect_values(tt_ctx, sum(x, Dims{0}).value(), {5, 7, 9});
    expect_values(tt_ctx, mean(x, Dims{1}).value(), {2, 5});
    expect_values(tt_ctx, max(x, Dims{1}).value(), {3, 6});
    expect_values(tt_ctx, sum(x).value(), {21});

    TT_CHECK(sum(x, Dims{1}, true).shape() == Shape({2, 1}));
    TT_CHECK(sum(x, Dims{1}, false).shape() == Shape{2});
}

TENSORA_TEST(max_routes_gradient_to_the_winner_only) {
    autograd::tape().clear();

    const Variable x = param(Shape{2, 3}, {1, 5, 3, 9, 2, 4});
    max(x, Dims{1}).backward();
    expect_values(tt_ctx, x.grad(), {0, 1, 0, 1, 0, 0});
}

TENSORA_TEST(matmul_matches_hand_computed_product) {
    autograd::tape().clear();

    const Variable a = param(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    const Variable b = param(Shape{3, 2}, {7, 8, 9, 10, 11, 12});

    const Variable c = matmul(a, b);
    TT_CHECK(c.shape() == Shape({2, 2}));
    expect_values(tt_ctx, c.value(), {58, 64, 139, 154});
}

TENSORA_TEST(matmul_batches_over_leading_dimensions) {
    autograd::tape().clear();

    const Variable a = param(Shape({2, 1, 2}), {1, 2, 3, 4});
    const Variable b = param(Shape({2, 2, 1}), {1, 1, 1, 1});

    const Variable c = matmul(a, b);
    TT_CHECK(c.shape() == Shape({2, 1, 1}));
    expect_values(tt_ctx, c.value(), {3, 7});
}

TENSORA_TEST(matmul_broadcasts_a_single_matrix_over_a_batch) {
    autograd::tape().clear();

    const Variable x = param(Shape({2, 1, 2}), {1, 2, 3, 4});
    const Variable w = param(Shape{2, 1}, {1, 1});

    const Variable y = matmul(x, w);
    TT_CHECK(y.shape() == Shape({2, 1, 1}));
    expect_values(tt_ctx, y.value(), {3, 7});

    sum(y).backward();
    // The shared weight collects the gradient of every batch element.
    TT_CHECK(w.grad().shape() == Shape({2, 1}));
    expect_values(tt_ctx, w.grad(), {4, 6});
}

TENSORA_TEST(matmul_rejects_mismatched_inner_dimensions) {
    autograd::tape().clear();
    const Variable a = param(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    const Variable b = param(Shape{2, 2}, {1, 2, 3, 4});
    TT_REQUIRE_THROWS(matmul(a, b), ShapeError);
}

TENSORA_TEST(shape_ops_preserve_values_and_route_gradient) {
    autograd::tape().clear();

    const Variable x = param(Shape{2, 3}, {1, 2, 3, 4, 5, 6});

    expect_values(tt_ctx, transpose(x, 0, 1).value(), {1, 4, 2, 5, 3, 6});
    expect_values(tt_ctx, reshape(x, Shape{3, 2}).value(), {1, 2, 3, 4, 5, 6});
    expect_values(tt_ctx, slice(x, 1, 1, 3).value(), {2, 3, 5, 6});

    sum(slice(x, 1, 1, 3)).backward();
    expect_values(tt_ctx, x.grad(), {0, 1, 1, 0, 1, 1});
}

TENSORA_TEST(concat_joins_and_splits_the_gradient) {
    autograd::tape().clear();

    const Variable a = param(Shape{2, 1}, {1, 2});
    const Variable b = param(Shape{2, 2}, {3, 4, 5, 6});

    const Variable joined = concat({a, b}, 1);
    TT_CHECK(joined.shape() == Shape({2, 3}));
    expect_values(tt_ctx, joined.value(), {1, 3, 4, 2, 5, 6});

    sum(mul_scalar(joined, 2)).backward();
    expect_values(tt_ctx, a.grad(), {2, 2});
    expect_values(tt_ctx, b.grad(), {2, 2, 2, 2});
}

TENSORA_TEST(softmax_rows_sum_to_one_and_survive_large_logits) {
    autograd::tape().clear();

    const Variable x = param(Shape{2, 3}, {1, 2, 3, 1000, 1001, 1002});
    const Tensor   p = softmax(x).value();

    for (Index row = 0; row < 2; ++row) {
        Scalar total = 0;
        for (Index i = 0; i < 3; ++i) {
            total += p.flat(row * 3 + i);
        }
        TT_CHECK_NEAR(total, static_cast<Scalar>(1), 1e-4);
    }
    // Shift invariance: both rows are the same logits offset by a constant.
    for (Index i = 0; i < 3; ++i) {
        TT_CHECK_NEAR(p.flat(i), p.flat(3 + i), 1e-5);
    }
}

TENSORA_TEST(log_softmax_equals_log_of_softmax) {
    autograd::tape().clear();

    const Variable x = param(Shape{2, 3}, {0.5, -1.25, 2, 3, 0, -0.75});
    const Tensor   a = log_softmax(x).value();
    const Tensor   b = softmax(x).value();

    for (Index i = 0; i < a.size(); ++i) {
        TT_CHECK_NEAR(a.flat(i), std::log(b.flat(i)), 1e-4);
    }
}

TENSORA_TEST(activations_match_their_definitions) {
    autograd::tape().clear();

    const Variable x = param(Shape{4}, {-2, -0.5, 0.5, 2});
    expect_values(tt_ctx, relu(x).value(), {0, 0, 0.5, 2});

    const Tensor s = sigmoid(x).value();
    for (Index i = 0; i < s.size(); ++i) {
        TT_CHECK_NEAR(s.flat(i), Scalar{1} / (Scalar{1} + std::exp(-x.value().flat(i))), 1e-5);
    }
    // gelu(0) == 0 and gelu is bounded by relu from above for positive inputs.
    const Tensor g = gelu(x).value();
    TT_CHECK(g.flat(3) < 2 && g.flat(3) > static_cast<Scalar>(1.9));
    TT_CHECK(g.flat(0) < 0);
}

TENSORA_TEST(gather_selects_rows_and_scatter_adds_the_gradient) {
    autograd::tape().clear();

    const Variable table   = param(Shape{3, 2}, {1, 2, 3, 4, 5, 6});
    const Tensor   indices = from_data(Shape{3}, {2, 0, 2});

    const Variable rows = gather(table, indices);
    TT_CHECK(rows.shape() == Shape({3, 2}));
    expect_values(tt_ctx, rows.value(), {5, 6, 1, 2, 5, 6});

    sum(rows).backward();
    // Row 2 was selected twice, so its gradient accumulates.
    expect_values(tt_ctx, table.grad(), {1, 1, 0, 0, 2, 2});
}

TENSORA_TEST(gather_rejects_out_of_range_indices) {
    autograd::tape().clear();
    const Variable table = param(Shape{2, 2}, {1, 2, 3, 4});
    TT_REQUIRE_THROWS(gather(table, from_data(Shape{1}, {5})), IndexError);
}

TENSORA_TEST(no_grad_guard_keeps_ops_off_the_tape) {
    autograd::tape().clear();

    const Variable x = param(Shape{2}, {1, 2});
    const std::size_t before = autograd::tape().size();
    {
        const autograd::NoGradGuard guard;
        const Variable y = mul(x, x);
        TT_CHECK(!y.requires_grad());
    }
    TT_CHECK_EQ(autograd::tape().size(), before);
}
