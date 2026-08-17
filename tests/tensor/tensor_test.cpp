#include "tensora_test.hpp"

#include "tensora/tensor/factory.hpp"
#include "tensora/tensor/print.hpp"

#include <array>

using namespace tensora;

namespace {

Scalar element(const Tensor& t, std::initializer_list<Index> indices) {
    return t.at(std::span<const Index>(indices));
}

} // namespace

TENSORA_TEST(default_tensor_is_undefined) {
    const Tensor t;
    TT_CHECK(!t.defined());
}

TENSORA_TEST(fresh_tensor_is_zeroed_and_contiguous) {
    const Tensor t = zeros(Shape{2, 3});
    TT_CHECK(t.is_contiguous());
    TT_CHECK_EQ(t.size(), 6);
    for (Index i = 0; i < t.size(); ++i) {
        TT_CHECK_EQ(t.flat(i), Scalar{0});
    }
}

TENSORA_TEST(from_data_lays_out_row_major) {
    const Tensor t = from_data(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    TT_CHECK_EQ(element(t, {0, 0}), Scalar{1});
    TT_CHECK_EQ(element(t, {0, 2}), Scalar{3});
    TT_CHECK_EQ(element(t, {1, 0}), Scalar{4});
    TT_CHECK_EQ(element(t, {1, 2}), Scalar{6});
}

TENSORA_TEST(from_data_rejects_wrong_count) {
    TT_REQUIRE_THROWS(from_data(Shape{2, 2}, {1, 2, 3}), ShapeError);
}

TENSORA_TEST(at_rejects_out_of_range_indices) {
    const Tensor            t       = zeros(Shape{2, 3});
    const std::array<Index, 2> bad   = {2, 0};
    const std::array<Index, 1> short_ = {0};
    TT_REQUIRE_THROWS(t.at(bad), IndexError);
    TT_REQUIRE_THROWS(t.at(short_), IndexError);
}

TENSORA_TEST(arange_counts_up) {
    const Tensor t = arange(4);
    TT_CHECK_EQ(t.flat(0), Scalar{0});
    TT_CHECK_EQ(t.flat(3), Scalar{3});
}

TENSORA_TEST(fill_and_copy_from_round_trip) {
    Tensor source = zeros(Shape{2, 2});
    source.fill(Scalar{7});

    Tensor target = zeros(Shape{2, 2});
    target.copy_from(source);
    for (Index i = 0; i < target.size(); ++i) {
        TT_CHECK_EQ(target.flat(i), Scalar{7});
    }

    TT_REQUIRE_THROWS(target.copy_from(zeros(Shape{4})), ShapeError);
}

TENSORA_TEST(clone_does_not_alias_the_source) {
    Tensor       source = from_data(Shape{3}, {1, 2, 3});
    const Tensor copy   = source.clone();
    source.flat(0)      = Scalar{99};
    TT_CHECK_EQ(copy.flat(0), Scalar{1});
}

TENSORA_TEST(printing_truncates_large_tensors) {
    const std::string text = to_string(arange(100), 4);
    TT_CHECK(text.find("96 more") != std::string::npos);
    TT_CHECK(text.find("(100)") != std::string::npos);
}
