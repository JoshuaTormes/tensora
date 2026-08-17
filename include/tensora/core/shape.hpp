#pragma once

#include "tensora/core/diagnostics.hpp"
#include "tensora/core/scalar.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <span>
#include <string>

namespace tensora {

inline constexpr std::size_t max_rank = 6;

// Fixed-capacity vector of extents. Shapes and strides are the same shape of
// data, so they share one type; rank <= max_rank keeps it off the heap.
class Dims {
public:
    Dims() = default;
    Dims(std::initializer_list<Index> values);
    explicit Dims(std::span<const Index> values);

    static Dims filled(std::size_t rank, Index value);

    std::size_t rank() const { return rank_; }
    bool        empty() const { return rank_ == 0; }

    Index&       operator[](std::size_t i) { return values_[i]; }
    const Index& operator[](std::size_t i) const { return values_[i]; }

    Index at(std::size_t i) const;

    const Index* begin() const { return values_.data(); }
    const Index* end() const { return values_.data() + rank_; }

    void push_back(Index value);

    bool operator==(const Dims& other) const;

    std::string to_string() const;

private:
    std::array<Index, max_rank> values_{};
    std::size_t                 rank_ = 0;
};

using Shape   = Dims;
using Strides = Dims;

// Number of elements. A rank-0 shape holds exactly one element, not zero.
Index numel(const Shape& shape);

Strides contiguous_strides(const Shape& shape);

bool is_contiguous(const Shape& shape, const Strides& strides);

std::ostream& operator<<(std::ostream& out, const Dims& dims);

} // namespace tensora
