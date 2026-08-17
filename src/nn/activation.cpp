#include "tensora/nn/activation.hpp"

#include "tensora/ops/activation.hpp"
#include "tensora/ops/elementwise.hpp"

namespace tensora::nn {

Variable ReLU::forward(const Variable& input) { return ops::relu(input); }
Variable GELU::forward(const Variable& input) { return ops::gelu(input); }
Variable Sigmoid::forward(const Variable& input) { return ops::sigmoid(input); }
Variable Tanh::forward(const Variable& input) { return ops::tanh(input); }

} // namespace tensora::nn
