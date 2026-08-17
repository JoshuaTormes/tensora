#include "tensora/nn/linear.hpp"

#include "tensora/ops/arith.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/tensor/factory.hpp"
#include "tensora/tensor/init.hpp"

namespace tensora::nn {

Linear::Linear(Index in_features, Index out_features, Rng& rng, bool bias)
    : in_features_(in_features), out_features_(out_features) {
    Tensor weight = zeros(Shape({in_features, out_features}));
    kaiming_uniform(weight, rng);
    weight_ = &register_parameter("weight", std::move(weight));

    if (bias) {
        bias_ = &register_parameter("bias", zeros(Shape{out_features}));
    }
}

Variable Linear::forward(const Variable& input) {
    const Variable projected = ops::matmul(input, weight_->variable());
    return bias_ == nullptr ? projected : ops::add(projected, bias_->variable());
}

} // namespace tensora::nn
