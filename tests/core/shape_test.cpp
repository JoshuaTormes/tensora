#include "tensora_test.hpp"

#include "tensora/core/diagnostics.hpp"
#include "tensora/core/shape.hpp"

using namespace tensora;

TENSORA_TEST(numel_multiplies_extents) {
    TT_CHECK_EQ(numel(Shape{2, 3, 4}), 24);
    TT_CHECK_EQ(numel(Shape{7}), 7);
}

TENSORA_TEST(rank_zero_shape_holds_one_element) {
    const Shape scalar;
    TT_CHECK_EQ(scalar.rank(), std::size_t{0});
    TT_CHECK_EQ(numel(scalar), 1);
}

TENSORA_TEST(contiguous_strides_are_row_major) {
    const Strides s = contiguous_strides(Shape{2, 3, 4});
    TT_CHECK_EQ(s.rank(), std::size_t{3});
    TT_CHECK_EQ(s[0], 12);
    TT_CHECK_EQ(s[1], 4);
    TT_CHECK_EQ(s[2], 1);
}

TENSORA_TEST(contiguous_strides_of_scalar_is_empty) {
    TT_CHECK_EQ(contiguous_strides(Shape{}).rank(), std::size_t{0});
}

TENSORA_TEST(is_contiguous_accepts_row_major_and_rejects_swapped) {
    const Shape shape{2, 3, 4};
    TT_CHECK(is_contiguous(shape, contiguous_strides(shape)));
    TT_CHECK(!is_contiguous(shape, Strides{1, 2, 3}));
}

TENSORA_TEST(unit_extent_carries_any_stride) {
    // A dimension of size 1 is never traversed, so its stride cannot break
    // contiguity — treating it as a violation would reject legitimate views.
    TT_CHECK(is_contiguous(Shape{3, 1, 2}, Strides{2, 999, 1}));
}

TENSORA_TEST(equality_compares_rank_and_extents) {
    TT_CHECK(Shape({2, 3}) == Shape({2, 3}));
    TT_CHECK(!(Shape({2, 3}) == Shape({3, 2})));
    TT_CHECK(!(Shape({2, 3}) == Shape({2, 3, 1})));
}

TENSORA_TEST(at_rejects_out_of_range_axis) {
    const Shape shape{2, 3};
    TT_CHECK_EQ(shape.at(1), 3);
    TT_REQUIRE_THROWS(shape.at(2), IndexError);
}

TENSORA_TEST(rank_beyond_max_is_rejected) {
    TT_REQUIRE_THROWS(Shape({1, 1, 1, 1, 1, 1, 1}), ShapeError);
}

TENSORA_TEST(to_string_is_readable) { TT_CHECK_EQ(Shape({2, 3}).to_string(), std::string("(2, 3)")); }
