#include "tensora/data/dataset.hpp"

namespace tensora::data {

namespace {

Shape without_leading_axis(const Shape& shape) {
    Shape item;
    for (std::size_t axis = 1; axis < shape.rank(); ++axis) {
        item.push_back(shape[axis]);
    }
    return item;
}

} // namespace

TensorDataset::TensorDataset(Tensor inputs, Tensor targets)
    : inputs_(std::move(inputs)), targets_(std::move(targets)) {
    if (inputs_.rank() == 0 || targets_.rank() == 0) {
        throw ShapeError("TensorDataset needs a leading example axis on both tensors");
    }
    if (inputs_.extent(0) != targets_.extent(0)) {
        throw ShapeError("TensorDataset inputs and targets disagree on the number of examples: " +
                         inputs_.shape().to_string() + " and " + targets_.shape().to_string());
    }
}

Sample TensorDataset::get(Index index) const {
    if (index < 0 || index >= size()) {
        throw IndexError("dataset index out of range: " + std::to_string(index));
    }
    return {inputs_.slice(0, index, index + 1).reshape(without_leading_axis(inputs_.shape())),
            targets_.slice(0, index, index + 1).reshape(without_leading_axis(targets_.shape()))};
}

} // namespace tensora::data
