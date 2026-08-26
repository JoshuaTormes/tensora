#include "tensora/nn/pooling.hpp"

#include "tensora/ops/reduce.hpp"
#include "tensora/tensor/factory.hpp"

#include "gradcheck/gradcheck.hpp"
#include "tensora_test.hpp"

using namespace tensora;
using tensora::test::gradcheck;
using tensora::test::gradcheck_tolerance;

TENSORA_TEST(maxpool_picks_the_window_maximum) {
    // 1..16 laid out 4x4, so each 2x2 window's maximum is its bottom-right cell.
    const Variable input = Variable(from_data(Shape{1, 1, 4, 4}, {1, 2,  3,  4,  5,  6,  7,  8,
                                                                 9, 10, 11, 12, 13, 14, 15, 16}));
    nn::MaxPool2d  pool(2);

    const Variable out = pool.forward(input);
    TT_REQUIRE(out.shape()[2] == 2 && out.shape()[3] == 2);
    TT_CHECK_EQ(out.value().flat(0), 6);
    TT_CHECK_EQ(out.value().flat(1), 8);
    TT_CHECK_EQ(out.value().flat(2), 14);
    TT_CHECK_EQ(out.value().flat(3), 16);
}

TENSORA_TEST(maxpool_default_stride_is_the_kernel) {
    const nn::MaxPool2d pool(3);
    TT_CHECK_EQ(pool.window().stride, 3);

    const nn::MaxPool2d overlapping(3, 1);
    TT_CHECK_EQ(overlapping.window().stride, 1);
}

TENSORA_TEST(maxpool_pools_channels_independently) {
    // Channel 0 peaks at its last cell, channel 1 at its first.
    const Variable input =
        Variable(from_data(Shape{1, 2, 2, 2}, {1, 2, 3, 4, 9, 5, 6, 7}));
    nn::MaxPool2d pool(2);

    const Variable out = pool.forward(input);
    TT_REQUIRE(out.shape()[1] == 2);
    TT_CHECK_EQ(out.value().flat(0), 4);
    TT_CHECK_EQ(out.value().flat(1), 9);
}

TENSORA_TEST(maxpool_routes_the_gradient_to_one_cell_per_window) {
    autograd::tape().clear();

    const Variable input = Variable::parameter(from_data(
        Shape{1, 1, 4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
    nn::MaxPool2d pool(2);

    const Variable out = pool.forward(input);
    autograd::tape().backward(out.node(), ones(out.shape()));

    const Tensor& gradient = input.grad();
    Scalar        total    = 0;
    Index         touched  = 0;
    for (Index i = 0; i < gradient.size(); ++i) {
        total += gradient.flat(i);
        if (gradient.flat(i) != 0) {
            ++touched;
        }
    }
    // Four windows, so four cells carry a gradient of 1 and the rest carry none.
    TT_CHECK_EQ(touched, 4);
    TT_CHECK_NEAR(total, 4, 1e-6);
    TT_CHECK_EQ(gradient.flat(5), 1);   // the 6
    TT_CHECK_EQ(gradient.flat(15), 1);  // the 16
    TT_CHECK_EQ(gradient.flat(0), 0);
}

TENSORA_TEST(maxpool_rejects_wrong_rank) {
    nn::MaxPool2d pool(2);
    Rng           rng(11);
    TT_REQUIRE_THROWS(pool.forward(Variable(normal(Shape{4, 4}, 0, 1, rng))), ShapeError);
}

TENSORA_TEST(maxpool_gradcheck) {
    Rng rng(12);

    // A permutation of distinct values keeps every window's maximum unique: a
    // tie is a genuine kink, where the finite difference would rightly disagree.
    Tensor input(Shape{2, 2, 6, 6});
    for (Index i = 0; i < input.size(); ++i) {
        input.flat(i) = static_cast<Scalar>(i) / 7 - 5;
    }

    nn::MaxPool2d pool(2);
    const Scalar  worst = gradcheck(
        [&pool](const std::vector<Variable>& inputs) { return pool.forward(inputs[0]); },
        {input}, rng);
    TT_CHECK_NEAR(worst, 0, gradcheck_tolerance);
}
