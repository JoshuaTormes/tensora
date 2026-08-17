#pragma once

#include "tensora/nn/module.hpp"

namespace tensora::nn {

// Statistics are taken over the last axis, so every element of a row depends on
// every other one. The VJP is therefore not elementwise, and recording it as a
// single node is what keeps it both correct and cheap:
//   dx = (g - mean(g) - xhat * mean(g * xhat)) / sigma,  g = dy * gamma
Variable layer_norm(const Variable& input, const Variable& gamma, const Variable& beta,
                    Scalar epsilon);

class LayerNorm final : public Module {
public:
    explicit LayerNorm(Index features, Scalar epsilon = static_cast<Scalar>(1e-5));

    Variable forward(const Variable& input) override;

    Index  features() const { return features_; }
    Scalar epsilon() const { return epsilon_; }

private:
    Parameter* gamma_ = nullptr;
    Parameter* beta_  = nullptr;
    Index      features_;
    Scalar     epsilon_;
};

} // namespace tensora::nn
