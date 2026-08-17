#pragma once

#include "tensora/nn/module.hpp"
#include "tensora/tensor/random.hpp"

namespace tensora::nn {

// Inverted dropout: the surviving units are scaled by 1/(1-p) during training,
// so eval() needs no compensation and is exactly the identity.
class Dropout final : public Module {
public:
    Dropout(Scalar probability, Rng& rng);

    Variable forward(const Variable& input) override;

    Scalar probability() const { return probability_; }

private:
    Rng*   rng_;
    Scalar probability_;
};

} // namespace tensora::nn
