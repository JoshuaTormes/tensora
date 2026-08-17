#include "tensora_test.hpp"

#include "tensora/core/storage.hpp"

#include <cstdint>
#include <utility>

using namespace tensora;

TENSORA_TEST(storage_is_zero_initialised) {
    const Storage s(16);
    TT_REQUIRE(s.data() != nullptr);
    for (std::size_t i = 0; i < s.size(); ++i) {
        TT_CHECK_EQ(s.data()[i], Scalar{0});
    }
}

TENSORA_TEST(storage_is_cache_line_aligned) {
    for (std::size_t count : {std::size_t{1}, std::size_t{3}, std::size_t{17}, std::size_t{1024}}) {
        const Storage s(count);
        const auto    address = reinterpret_cast<std::uintptr_t>(s.data());
        TT_CHECK_EQ(address % storage_alignment, std::uintptr_t{0});
    }
}

TENSORA_TEST(empty_storage_allocates_nothing) {
    const Storage s(0);
    TT_CHECK_EQ(s.size(), std::size_t{0});
    TT_CHECK(s.data() == nullptr);
}

TENSORA_TEST(move_transfers_ownership_and_empties_the_source) {
    Storage source(8);
    source.fill(Scalar{3});
    const Scalar* original = source.data();

    Storage moved(std::move(source));
    TT_CHECK(moved.data() == original);
    TT_CHECK_EQ(moved.size(), std::size_t{8});
    TT_CHECK_EQ(moved.data()[0], Scalar{3});
    TT_CHECK(source.data() == nullptr);
    TT_CHECK_EQ(source.size(), std::size_t{0});
}

TENSORA_TEST(move_assignment_releases_the_previous_buffer) {
    Storage target(4);
    Storage source(8);
    source.fill(Scalar{5});

    target = std::move(source);
    TT_CHECK_EQ(target.size(), std::size_t{8});
    TT_CHECK_EQ(target.data()[7], Scalar{5});
}

TENSORA_TEST(self_move_assignment_is_harmless) {
    Storage s(4);
    s.fill(Scalar{2});
    Storage& alias = s;
    s              = std::move(alias);
    TT_CHECK_EQ(s.size(), std::size_t{4});
    TT_CHECK_EQ(s.data()[0], Scalar{2});
}
