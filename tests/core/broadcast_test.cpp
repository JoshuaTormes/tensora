#include "tensora_test.hpp"

#include "tensora/core/broadcast.hpp"

using namespace tensora;

TENSORA_TEST(equal_shapes_broadcast_to_themselves) {
    TT_CHECK(broadcast_shapes(Shape{2, 3}, Shape{2, 3}) == Shape({2, 3}));
}

TENSORA_TEST(unit_extent_expands_on_either_side) {
    TT_CHECK(broadcast_shapes(Shape{4, 1}, Shape{1, 3}) == Shape({4, 3}));
    TT_CHECK(broadcast_shapes(Shape{1, 3}, Shape{4, 1}) == Shape({4, 3}));
}

TENSORA_TEST(lower_rank_aligns_to_the_right) {
    TT_CHECK(broadcast_shapes(Shape{5, 3, 4}, Shape{4}) == Shape({5, 3, 4}));
    TT_CHECK(broadcast_shapes(Shape{5, 3, 4}, Shape{3, 1}) == Shape({5, 3, 4}));
}

TENSORA_TEST(scalar_broadcasts_with_anything) {
    TT_CHECK(broadcast_shapes(Shape{}, Shape{2, 3}) == Shape({2, 3}));
    TT_CHECK(broadcast_shapes(Shape{2, 3}, Shape{}) == Shape({2, 3}));
}

TENSORA_TEST(incompatible_extents_report_an_error) {
    const auto result = try_broadcast_shapes(Shape{2, 3}, Shape{2, 4});
    TT_CHECK(!result.has_value());

    TT_REQUIRE_THROWS(broadcast_shapes(Shape{2, 3}, Shape{2, 4}), ShapeError);
    TT_REQUIRE_THROWS(broadcast_shapes(Shape{5, 3}, Shape{4, 3}), ShapeError);
}

TENSORA_TEST(broadcastable_to_is_directional) {
    TT_CHECK(is_broadcastable_to(Shape{1, 3}, Shape{4, 3}));
    TT_CHECK(!is_broadcastable_to(Shape{4, 3}, Shape{1, 3}));
    TT_CHECK(is_broadcastable_to(Shape{3}, Shape{2, 3}));
    TT_CHECK(!is_broadcastable_to(Shape{2, 3}, Shape{3}));
}

TENSORA_TEST(reduced_axes_cover_expanded_and_prepended_dimensions) {
    // (3,) -> (2,4,3): axis 0 and 1 were prepended, axis 2 already matched.
    const Dims prepended = broadcast_reduced_axes(Shape{3}, Shape{2, 4, 3});
    TT_CHECK_EQ(prepended.rank(), std::size_t{2});
    TT_CHECK_EQ(prepended[0], 0);
    TT_CHECK_EQ(prepended[1], 1);

    // (4,1) -> (4,3): only the unit extent was expanded.
    const Dims expanded = broadcast_reduced_axes(Shape{4, 1}, Shape{4, 3});
    TT_CHECK_EQ(expanded.rank(), std::size_t{1});
    TT_CHECK_EQ(expanded[0], 1);
}

TENSORA_TEST(reduced_axes_is_empty_when_nothing_expanded) {
    TT_CHECK_EQ(broadcast_reduced_axes(Shape{2, 3}, Shape{2, 3}).rank(), std::size_t{0});
}

TENSORA_TEST(reduced_axes_rejects_non_broadcastable_pair) {
    TT_REQUIRE_THROWS(broadcast_reduced_axes(Shape{4, 3}, Shape{1, 3}), ShapeError);
}
