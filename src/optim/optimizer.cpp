#include "tensora/optim/optimizer.hpp"

#include "tensora/tensor/factory.hpp"

namespace tensora::optim {

void Optimizer::zero_grad() {
    for (Parameter* parameter : parameters_) {
        parameter->zero_grad();
    }
}

Tensor& Optimizer::state_of(std::vector<Tensor>& slots, std::size_t index, const Shape& shape) {
    if (slots.size() <= index) {
        slots.resize(index + 1);
    }
    if (!slots[index].defined()) {
        slots[index] = zeros(shape);
    }
    return slots[index];
}

} // namespace tensora::optim
