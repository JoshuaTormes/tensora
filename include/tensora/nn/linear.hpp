#pragma once

#include "tensora/nn/module.hpp"
#include "tensora/tensor/random.hpp"

namespace tensora::nn {

// y = x * W + b, with W stored (in_features, out_features) so that the bias
// broadcasts over every leading batch dimension for free.
class Linear final : public Module {
public:
    Linear(Index in_features, Index out_features, Rng& rng, bool bias = true);

    Variable forward(const Variable& input) override;

    Index in_features() const { return in_features_; }
    Index out_features() const { return out_features_; }

    const Parameter& weight() const { return *weight_; }
    const Parameter* bias() const { return bias_; }

private:
    Parameter* weight_ = nullptr;
    Parameter* bias_   = nullptr;
    Index      in_features_;
    Index      out_features_;
};

} // namespace tensora::nn
