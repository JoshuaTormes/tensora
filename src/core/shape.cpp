#include "tensora/core/shape.hpp"

#include "tensora/core/diagnostics.hpp"

#include <ostream>

namespace tensora {

namespace {

void check_rank(std::size_t rank) {
    if (rank > max_rank) {
        throw ShapeError("rank " + std::to_string(rank) + " exceeds max_rank " +
                         std::to_string(max_rank));
    }
}

} // namespace

Dims::Dims(std::initializer_list<Index> values) : Dims(std::span<const Index>(values)) {}

Dims::Dims(std::span<const Index> values) {
    check_rank(values.size());
    rank_ = values.size();
    for (std::size_t i = 0; i < rank_; ++i) {
        values_[i] = values[i];
    }
}

Dims Dims::filled(std::size_t rank, Index value) {
    check_rank(rank);
    Dims dims;
    dims.rank_ = rank;
    dims.values_.fill(value);
    return dims;
}

Index Dims::at(std::size_t i) const {
    if (i >= rank_) {
        throw IndexError("axis " + std::to_string(i) + " out of range for rank " +
                         std::to_string(rank_));
    }
    return values_[i];
}

void Dims::push_back(Index value) {
    check_rank(rank_ + 1);
    values_[rank_++] = value;
}

bool Dims::operator==(const Dims& other) const {
    if (rank_ != other.rank_) {
        return false;
    }
    for (std::size_t i = 0; i < rank_; ++i) {
        if (values_[i] != other.values_[i]) {
            return false;
        }
    }
    return true;
}

std::string Dims::to_string() const {
    std::string out = "(";
    for (std::size_t i = 0; i < rank_; ++i) {
        out += std::to_string(values_[i]);
        if (i + 1 < rank_) {
            out += ", ";
        }
    }
    return out + ")";
}

Index numel(const Shape& shape) {
    Index total = 1;
    for (Index extent : shape) {
        total *= extent;
    }
    return total;
}

Strides contiguous_strides(const Shape& shape) {
    Strides strides = Strides::filled(shape.rank(), 1);
    for (std::size_t i = shape.rank(); i-- > 1;) {
        strides[i - 1] = strides[i] * shape[i];
    }
    return strides;
}

bool is_contiguous(const Shape& shape, const Strides& strides) {
    if (shape.rank() != strides.rank()) {
        return false;
    }
    Index expected = 1;
    for (std::size_t i = shape.rank(); i-- > 0;) {
        // A unit extent can carry any stride without breaking traversal order.
        if (shape[i] != 1 && strides[i] != expected) {
            return false;
        }
        expected *= shape[i];
    }
    return true;
}

std::ostream& operator<<(std::ostream& out, const Dims& dims) { return out << dims.to_string(); }

} // namespace tensora
