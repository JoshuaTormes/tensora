#include "tensora/ops/conv.hpp"
#include "tensora/tensor/factory.hpp"

#include "gradcheck/gradcheck.hpp"
#include "tensora_test.hpp"

using namespace tensora;
using tensora::ops::Window;

namespace {

// 1x1x4x4 holding 1..16 in row-major order, so a window's expected contents can
// be read straight off the grid instead of being computed.
Tensor grid_4x4() {
    return from_data(Shape{1, 1, 4, 4}, {1, 2,  3,  4,  5,  6,  7,  8,
                                         9, 10, 11, 12, 13, 14, 15, 16});
}

} // namespace

TENSORA_TEST(unfold_output_geometry) {
    const Shape input{2, 3, 8, 8};

    const ops::WindowShape plain = ops::window_shape(input, Window{3, 3});
    TT_CHECK_EQ(plain.height, 6);
    TT_CHECK_EQ(plain.width, 6);

    // (8 + 2*1 - 3) / 2 + 1 = 4 on both axes.
    const ops::WindowShape strided = ops::window_shape(input, Window{3, 3, 2, 1});
    TT_CHECK_EQ(strided.height, 4);
    TT_CHECK_EQ(strided.width, 4);

    const Shape columns = ops::unfold_output_shape(input, Window{3, 3, 2, 1});
    TT_CHECK_EQ(columns[0], 2);
    TT_CHECK_EQ(columns[1], 3 * 3 * 3);
    TT_CHECK_EQ(columns[2], 16);
}

TENSORA_TEST(unfold_non_square_input_and_window) {
    const ops::WindowShape out = ops::window_shape(Shape{1, 1, 13, 17}, Window{3, 5, 2, 1});
    TT_CHECK_EQ(out.height, 7);  // (13 + 2 - 3) / 2 + 1
    TT_CHECK_EQ(out.width, 8);   // (17 + 2 - 5) / 2 + 1
}

TENSORA_TEST(unfold_columns_hold_the_windows) {
    const Variable input = Variable(grid_4x4());
    const Variable out   = ops::unfold(input, Window{2, 2});

    // 3x3 window positions, each column a 2x2 patch flattened row-major.
    TT_REQUIRE(out.shape()[1] == 4);
    TT_REQUIRE(out.shape()[2] == 9);

    const Tensor& columns = out.value();

    // First column is the top-left patch: 1, 2, 5, 6.
    TT_CHECK_EQ(columns.flat(0 * 9 + 0), 1);
    TT_CHECK_EQ(columns.flat(1 * 9 + 0), 2);
    TT_CHECK_EQ(columns.flat(2 * 9 + 0), 5);
    TT_CHECK_EQ(columns.flat(3 * 9 + 0), 6);

    // Last column is the bottom-right patch: 11, 12, 15, 16.
    TT_CHECK_EQ(columns.flat(0 * 9 + 8), 11);
    TT_CHECK_EQ(columns.flat(1 * 9 + 8), 12);
    TT_CHECK_EQ(columns.flat(2 * 9 + 8), 15);
    TT_CHECK_EQ(columns.flat(3 * 9 + 8), 16);
}

TENSORA_TEST(unfold_padding_reads_as_zero) {
    const Variable out = ops::unfold(Variable(grid_4x4()), Window{3, 3, 1, 1});

    // 4x4 output positions; the first column is the top-left window, whose first
    // row and first column lie entirely in the padding.
    TT_REQUIRE(out.shape()[2] == 16);
    const Tensor& columns = out.value();

    for (Index row = 0; row < 4; ++row) {  // kernel row 0 and column 0
        TT_CHECK_EQ(columns.flat(row * 16 + 0), 0);
    }
    TT_CHECK_EQ(columns.flat(3 * 16 + 0), 0);
    TT_CHECK_EQ(columns.flat(4 * 16 + 0), 1);  // centre of the window is the corner pixel
}

TENSORA_TEST(unfold_channels_stack_in_row_blocks) {
    // Channel 0 all ones, channel 1 all twos: each channel owns kh*kw rows.
    const Variable input =
        Variable(from_data(Shape{1, 2, 2, 2}, {1, 1, 1, 1, 2, 2, 2, 2}));
    const Tensor columns = ops::unfold(input, Window{2, 2}).value();

    TT_REQUIRE(columns.shape()[1] == 8);
    for (Index row = 0; row < 4; ++row) {
        TT_CHECK_EQ(columns.flat(row), 1);
    }
    for (Index row = 4; row < 8; ++row) {
        TT_CHECK_EQ(columns.flat(row), 2);
    }
}

TENSORA_TEST(unfold_col2im_accumulates_overlaps) {
    // Stride 1 with a 2x2 window makes interior pixels appear in four columns,
    // so a gradient of ones must come back as the overlap count per pixel.
    autograd::tape().clear();

    const Variable input_var = Variable::parameter(grid_4x4());
    const Variable out       = ops::unfold(input_var, Window{2, 2});
    autograd::tape().backward(out.node(), ones(out.shape()));

    const Tensor& gradient = input_var.grad();
    TT_CHECK_EQ(gradient.flat(0), 1);   // corner: one window
    TT_CHECK_EQ(gradient.flat(1), 2);   // top edge: two windows
    TT_CHECK_EQ(gradient.flat(5), 4);   // interior: four windows
    TT_CHECK_EQ(gradient.flat(15), 1);  // opposite corner
}

TENSORA_TEST(unfold_rejects_bad_geometry) {
    TT_REQUIRE_THROWS(ops::window_shape(Shape{4, 4}, Window{2, 2}), ShapeError);
    TT_REQUIRE_THROWS(ops::window_shape(Shape{1, 1, 4, 4}, Window{0, 2}), ShapeError);
    TT_REQUIRE_THROWS(ops::window_shape(Shape{1, 1, 4, 4}, Window{2, 2, 0}), ShapeError);
    TT_REQUIRE_THROWS(ops::window_shape(Shape{1, 1, 4, 4}, Window{2, 2, 1, -1}), ShapeError);
    TT_REQUIRE_THROWS(ops::window_shape(Shape{1, 1, 4, 4}, Window{8, 8}), ShapeError);
}

TENSORA_TEST(unfold_gradcheck) {
    Rng rng(7);

    for (const Window& window : {Window{2, 2}, Window{3, 3, 2, 1}, Window{2, 3, 1, 1}}) {
        const Scalar worst = test::gradcheck(
            [&window](const std::vector<Variable>& inputs) {
                return ops::unfold(inputs[0], window);
            },
            {normal(Shape{2, 2, 5, 6}, 0, 1, rng)}, rng);
        TT_CHECK_NEAR(worst, 0, test::gradcheck_tolerance);
    }
}
