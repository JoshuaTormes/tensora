#include "tensora/nn/dropout.hpp"

#include "tensora/ops/arith.hpp"

namespace tensora::nn {

Dropout::Dropout(Scalar probability, Rng& rng) : rng_(&rng), probability_(probability) {
    if (probability < 0 || probability >= 1) {
        throw Error("dropout probability must lie in [0, 1)");
    }
}

Variable Dropout::forward(const Variable& input) {
    if (!training() || probability_ == 0) {
        return input;
    }

    // The mask is a constant, so multiplying by it gives the correct VJP for free.
    const Scalar keep = 1 - probability_;
    Tensor       mask(input.shape());
    for (Index i = 0; i < mask.size(); ++i) {
        mask.data()[i] = rng_->bernoulli(static_cast<double>(probability_)) ? 0 : 1 / keep;
    }
    return ops::mul(input, Variable(std::move(mask)));
}

} // namespace tensora::nn
