#pragma once

#include "tensora/nn/module.hpp"
#include "tensora/ops/conv.hpp"

#include <optional>

namespace tensora::nn {

// Max pooling over the trailing two axes, built from the same unfold Conv2d
// uses: the window becomes an axis, and ops::max reduces it. There is no VJP
// here because ops::max already routes the gradient to one argmax per window.
class MaxPool2d final : public Module {
public:
    // A nullopt stride means "step by one whole window", the usual case. An
    // optional says that in the type; a 0 sentinel would need a reader to know
    // the convention before the line makes sense.
    explicit MaxPool2d(Index kernel, std::optional<Index> stride = std::nullopt);

    Variable forward(const Variable& input) override;

    const ops::Window& window() const { return window_; }

private:
    ops::Window window_;
};

} // namespace tensora::nn
