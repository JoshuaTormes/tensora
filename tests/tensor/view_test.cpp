#include "tensora_test.hpp"

#include "tensora/tensor/factory.hpp"

using namespace tensora;

TENSORA_TEST(transpose_shares_storage_and_swaps_axes) {
    const Tensor base = from_data(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor view = base.transpose(0, 1);

    // The view must not copy: same base pointer is the whole point.
    TT_CHECK(view.data() == base.data());
    TT_CHECK(view.shape() == Shape({3, 2}));
    TT_CHECK(!view.is_contiguous());

    // Row-major traversal of the transpose walks the original by columns.
    TT_CHECK_EQ(view.flat(0), Scalar{1});
    TT_CHECK_EQ(view.flat(1), Scalar{4});
    TT_CHECK_EQ(view.flat(2), Scalar{2});
    TT_CHECK_EQ(view.flat(5), Scalar{6});
}

TENSORA_TEST(double_transpose_is_the_identity) {
    const Tensor base  = from_data(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor twice = base.transpose(0, 1).transpose(0, 1);
    TT_CHECK(twice.shape() == base.shape());
    TT_CHECK(twice.is_contiguous());
    for (Index i = 0; i < base.size(); ++i) {
        TT_CHECK_EQ(twice.flat(i), base.flat(i));
    }
}

TENSORA_TEST(strided_traversal_matches_its_contiguous_copy) {
    const Tensor view = from_data(Shape{2, 3}, {1, 2, 3, 4, 5, 6}).transpose(0, 1);
    const Tensor copy = view.contiguous();
    TT_REQUIRE(copy.is_contiguous());
    for (Index i = 0; i < view.size(); ++i) {
        TT_CHECK_EQ(copy.flat(i), view.flat(i));
    }
}

TENSORA_TEST(contiguous_on_a_contiguous_tensor_is_free) {
    const Tensor base = arange(6);
    TT_CHECK(base.contiguous().data() == base.data());
}

TENSORA_TEST(permute_identity_is_a_no_op) {
    const Tensor base = zeros(Shape{2, 3, 4});
    const Tensor same = base.permute(Dims{0, 1, 2});
    TT_CHECK(same.shape() == base.shape());
    TT_CHECK(same.is_contiguous());
}

TENSORA_TEST(permute_reorders_axes_and_rejects_bad_orders) {
    const Tensor base = zeros(Shape{2, 3, 4});
    TT_CHECK(base.permute(Dims{2, 0, 1}).shape() == Shape({4, 2, 3}));
    TT_REQUIRE_THROWS(base.permute(Dims{0, 0, 1}), IndexError);
    TT_REQUIRE_THROWS(base.permute(Dims{0, 1}), ShapeError);
}

TENSORA_TEST(slice_narrows_one_axis_without_copying) {
    const Tensor base = from_data(Shape{3, 2}, {1, 2, 3, 4, 5, 6});
    const Tensor rows = base.slice(0, 1, 3);
    TT_CHECK(rows.shape() == Shape({2, 2}));
    TT_CHECK_EQ(rows.flat(0), Scalar{3});
    TT_CHECK_EQ(rows.flat(3), Scalar{6});

    const Tensor columns = base.slice(1, 1, 2);
    TT_CHECK(columns.shape() == Shape({3, 1}));
    TT_CHECK_EQ(columns.flat(0), Scalar{2});
    TT_CHECK_EQ(columns.flat(1), Scalar{4});

    TT_REQUIRE_THROWS(base.slice(0, 0, 9), IndexError);
}

TENSORA_TEST(reshape_keeps_the_buffer_when_contiguous) {
    const Tensor base    = arange(6);
    const Tensor matrix  = base.reshape(Shape{2, 3});
    TT_CHECK(matrix.data() == base.data());
    TT_CHECK(matrix.shape() == Shape({2, 3}));
    TT_REQUIRE_THROWS(base.reshape(Shape{4}), ShapeError);
}

TENSORA_TEST(reshape_materialises_a_strided_view) {
    const Tensor view    = from_data(Shape{2, 3}, {1, 2, 3, 4, 5, 6}).transpose(0, 1);
    const Tensor flat    = view.reshape(Shape{6});
    TT_CHECK(flat.is_contiguous());
    TT_CHECK_EQ(flat.flat(1), Scalar{4});
}

TENSORA_TEST(broadcast_to_expands_without_allocating) {
    const Tensor column = from_data(Shape{3, 1}, {1, 2, 3});
    const Tensor wide   = column.broadcast_to(Shape{3, 4});

    TT_CHECK(wide.data() == column.data());
    TT_CHECK(wide.shape() == Shape({3, 4}));
    TT_CHECK_EQ(wide.strides()[1], 0);
    for (Index row = 0; row < 3; ++row) {
        for (Index col = 0; col < 4; ++col) {
            TT_CHECK_EQ(wide.flat(row * 4 + col), static_cast<Scalar>(row + 1));
        }
    }
}

TENSORA_TEST(broadcast_to_prepends_axes) {
    const Tensor row  = from_data(Shape{3}, {1, 2, 3});
    const Tensor tile = row.broadcast_to(Shape{2, 3});
    TT_CHECK_EQ(tile.strides()[0], 0);
    TT_CHECK_EQ(tile.flat(0), Scalar{1});
    TT_CHECK_EQ(tile.flat(3), Scalar{1});
    TT_CHECK_EQ(tile.flat(5), Scalar{3});
}

TENSORA_TEST(broadcast_to_rejects_shrinking) {
    TT_REQUIRE_THROWS(zeros(Shape{3, 4}).broadcast_to(Shape{3, 1}), ShapeError);
}
