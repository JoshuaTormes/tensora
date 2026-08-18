#include "tensora/tensor/tensor.hpp"

#include "tensora/core/broadcast.hpp"
#include "tensora/core/diagnostics.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace tensora {

namespace {

std::size_t to_count(Index value) { return static_cast<std::size_t>(value); }

} // namespace

Tensor::Tensor(Shape shape)
    : storage_(std::make_shared<Storage>(to_count(numel(shape)))), shape_(std::move(shape)),
      strides_(contiguous_strides(shape_)), contiguous_(true) {}

Tensor::Tensor(std::shared_ptr<Storage> storage, Shape shape, Strides strides, Index offset)
    : storage_(std::move(storage)), shape_(std::move(shape)), strides_(std::move(strides)),
      offset_(offset), contiguous_(tensora::is_contiguous(shape_, strides_)) {}

Index Tensor::storage_index(Index logical) const {
    if (contiguous_) {
        return offset_ + logical;
    }
    Index position  = offset_;
    Index remaining = logical;
    for (std::size_t axis = shape_.rank(); axis-- > 0;) {
        const Index extent_here = shape_[axis];
        position += (remaining % extent_here) * strides_[axis];
        remaining /= extent_here;
    }
    return position;
}

Index Tensor::storage_offset_of(std::span<const Index> indices) const {
    if (indices.size() != shape_.rank()) {
        throw IndexError("expected " + std::to_string(shape_.rank()) + " indices, got " +
                         std::to_string(indices.size()));
    }
    Index position = offset_;
    for (std::size_t axis = 0; axis < indices.size(); ++axis) {
        if (indices[axis] < 0 || indices[axis] >= shape_[axis]) {
            throw IndexError("index " + std::to_string(indices[axis]) + " out of range for axis " +
                             std::to_string(axis) + " of " + shape_.to_string());
        }
        position += indices[axis] * strides_[axis];
    }
    return position;
}

Scalar& Tensor::at(std::span<const Index> indices) {
    return storage_->data()[storage_offset_of(indices)];
}

const Scalar& Tensor::at(std::span<const Index> indices) const {
    return storage_->data()[storage_offset_of(indices)];
}

Tensor Tensor::reshape(const Shape& shape) const {
    if (numel(shape) != size()) {
        throw ShapeError("cannot reshape " + shape_.to_string() + " into " + shape.to_string());
    }
    if (!contiguous_) {
        return contiguous().reshape(shape);
    }
    return Tensor(storage_, shape, contiguous_strides(shape), offset_);
}

Tensor Tensor::transpose(std::size_t a, std::size_t b) const {
    if (a >= rank() || b >= rank()) {
        throw IndexError("transpose axes out of range for " + shape_.to_string());
    }
    Shape   shape   = shape_;
    Strides strides = strides_;
    std::swap(shape[a], shape[b]);
    std::swap(strides[a], strides[b]);
    return Tensor(storage_, shape, strides, offset_);
}

Tensor Tensor::permute(const Dims& order) const {
    if (order.rank() != rank()) {
        throw ShapeError("permutation rank does not match " + shape_.to_string());
    }
    Shape   shape;
    Strides strides;
    bool    seen[max_rank] = {};
    for (Index axis : order) {
        const auto index = static_cast<std::size_t>(axis);
        if (axis < 0 || index >= rank() || seen[index]) {
            throw IndexError("invalid permutation " + order.to_string());
        }
        seen[index] = true;
        shape.push_back(shape_[index]);
        strides.push_back(strides_[index]);
    }
    return Tensor(storage_, shape, strides, offset_);
}

Tensor Tensor::slice(std::size_t axis, Index start, Index stop) const {
    if (axis >= rank()) {
        throw IndexError("slice axis out of range for " + shape_.to_string());
    }
    if (start < 0 || stop > shape_[axis] || start > stop) {
        throw IndexError("slice [" + std::to_string(start) + ", " + std::to_string(stop) +
                         ") out of range for axis " + std::to_string(axis));
    }
    Shape shape   = shape_;
    shape[axis]   = stop - start;
    return Tensor(storage_, shape, strides_, offset_ + start * strides_[axis]);
}

Tensor Tensor::broadcast_to(const Shape& target) const {
    if (!is_broadcastable_to(shape_, target)) {
        throw ShapeError(shape_.to_string() + " does not broadcast to " + target.to_string());
    }
    // Expanded axes get stride 0, so every logical index maps onto the same
    // element — the broadcast costs no memory and no copy.
    Strides           strides;
    const std::size_t offset_rank = target.rank() - rank();
    for (std::size_t axis = 0; axis < target.rank(); ++axis) {
        if (axis < offset_rank || shape_[axis - offset_rank] != target[axis]) {
            strides.push_back(0);
        } else {
            strides.push_back(strides_[axis - offset_rank]);
        }
    }
    return Tensor(storage_, target, strides, offset_);
}

Tensor Tensor::contiguous() const {
    if (contiguous_) {
        return *this;
    }
    return clone();
}

Tensor Tensor::clone() const {
    Tensor      result(shape_);
    const Index count = size();
    Scalar*     out   = result.data();
    if (contiguous_) {
        std::copy_n(data(), to_count(count), out);
        return result;
    }

    // A permuted view usually keeps its innermost axes packed, so the copy moves
    // whole runs and the odometer only walks the axes that actually jump. Doing
    // this per element made materialising attention tensors the single most
    // expensive step of a Transformer pass.
    const Scalar* base = storage_->data();

    Index       run   = 1;
    std::size_t outer = shape_.rank();
    while (outer > 0 && strides_[outer - 1] == run) {
        run *= shape_[outer - 1];
        --outer;
    }

    std::array<Index, max_rank> coords{};
    Index                       position = offset_;
    for (Index written = 0; written < count; written += run) {
        std::copy_n(base + position, to_count(run), out + written);
        for (std::size_t axis = outer; axis-- > 0;) {
            if (++coords[axis] < shape_[axis]) {
                position += strides_[axis];
                break;
            }
            coords[axis] = 0;
            position -= strides_[axis] * (shape_[axis] - 1);
        }
    }
    return result;
}

void Tensor::fill(Scalar value) {
    const Index count = size();
    if (contiguous_) {
        std::fill_n(data(), to_count(count), value);
        return;
    }
    for (Index i = 0; i < count; ++i) {
        flat(i) = value;
    }
}

void Tensor::copy_from(const Tensor& source) {
    if (!(source.shape() == shape_)) {
        throw ShapeError("copy_from expects " + shape_.to_string() + ", got " +
                         source.shape().to_string());
    }
    const Index count = size();
    if (contiguous_ && source.is_contiguous()) {
        std::copy_n(source.data(), to_count(count), data());
        return;
    }
    for (Index i = 0; i < count; ++i) {
        flat(i) = source.flat(i);
    }
}

} // namespace tensora
