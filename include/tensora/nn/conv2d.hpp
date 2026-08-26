#pragma once

#include "tensora/nn/module.hpp"
#include "tensora/ops/conv.hpp"
#include "tensora/tensor/random.hpp"

namespace tensora::nn {

// 2D convolution as im2col plus one matmul: unfold turns every window position
// into a column, which makes the layer a Linear applied to each patch. Weights
// are stored (C_in*kh*kw, C_out) — the same (in, out) convention as Linear, so
// the bias broadcasts over batch and position without a transpose.
class Conv2d final : public Module {
public:
    Conv2d(Index in_channels, Index out_channels, const ops::Window& window, Rng& rng,
           bool bias = true);

    Variable forward(const Variable& input) override;

    Index              in_channels() const { return in_channels_; }
    Index              out_channels() const { return out_channels_; }
    const ops::Window& window() const { return window_; }

    const Parameter& weight() const { return *weight_; }
    const Parameter* bias() const { return bias_; }

private:
    Parameter*  weight_ = nullptr;
    Parameter*  bias_   = nullptr;
    ops::Window window_;
    Index       in_channels_;
    Index       out_channels_;
};

} // namespace tensora::nn
