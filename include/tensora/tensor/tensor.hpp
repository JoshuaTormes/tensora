#pragma once

#include "tensora/core/shape.hpp"
#include "tensora/core/storage.hpp"

#include <memory>
#include <span>

namespace tensora {

// Dense strided tensor. Shape/strides/offset are metadata over a shared buffer,
// so reshaping, transposing and slicing hand back views instead of copies.
class Tensor {
public:
    Tensor() = default;
    explicit Tensor(Shape shape);

    const Shape&   shape() const { return shape_; }
    const Strides& strides() const { return strides_; }
    Index          offset() const { return offset_; }
    std::size_t    rank() const { return shape_.rank(); }
    Index          size() const { return numel(shape_); }
    Index          extent(std::size_t axis) const { return shape_.at(axis); }
    bool           is_contiguous() const { return contiguous_; }
    bool           defined() const { return storage_ != nullptr; }

    // Base of this view. Only meaningful together with strides unless the view
    // is contiguous, in which case it is a plain row-major array.
    Scalar*       data() { return storage_->data() + offset_; }
    const Scalar* data() const { return storage_->data() + offset_; }

    // Position of the i-th element in row-major logical order.
    Index storage_index(Index logical) const;

    Scalar&       flat(Index logical) { return storage_->data()[storage_index(logical)]; }
    const Scalar& flat(Index logical) const { return storage_->data()[storage_index(logical)]; }

    Scalar&       at(std::span<const Index> indices);
    const Scalar& at(std::span<const Index> indices) const;

    Tensor reshape(const Shape& shape) const;
    Tensor transpose(std::size_t a, std::size_t b) const;
    Tensor permute(const Dims& order) const;
    Tensor slice(std::size_t axis, Index start, Index stop) const;

    // Stride-0 view over expanded axes: the broadcast never materialises data.
    Tensor broadcast_to(const Shape& target) const;

    Tensor contiguous() const;
    Tensor clone() const;

    void fill(Scalar value);
    void copy_from(const Tensor& source);

    std::span<Scalar>       storage_span() { return {storage_->data(), storage_->size()}; }
    std::span<const Scalar> storage_span() const { return {storage_->data(), storage_->size()}; }

private:
    Tensor(std::shared_ptr<Storage> storage, Shape shape, Strides strides, Index offset);

    Index storage_offset_of(std::span<const Index> indices) const;

    std::shared_ptr<Storage> storage_;
    Shape                    shape_;
    Strides                  strides_;
    Index                    offset_     = 0;
    bool                     contiguous_ = true;
};

} // namespace tensora
