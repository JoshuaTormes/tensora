#pragma once

#include "tensora/ops/common.hpp"

namespace tensora::ops {

// Geometry of a sliding window over the trailing two axes of an NCHW tensor.
// A plainly named struct rather than a *Options bag: it describes a traversal,
// not the configuration of a module, which is the role Fan plays for init.
struct Window {
    Index kernel_h;
    Index kernel_w;
    Index stride  = 1;
    Index padding = 0;
};

// Spatial extent a Window produces. Conv2d and MaxPool2d both need the two axes
// separately to reshape their output, so the arithmetic lives here once instead
// of being re-derived at each call site.
struct WindowShape {
    Index height;
    Index width;

    Index columns() const { return height * width; }
};

WindowShape window_shape(const Shape& input, const Window& window);

Shape unfold_output_shape(const Shape& input, const Window& window);

// im2col: each window position becomes a column, which turns a convolution over
// the result into a single matmul. (N, C, H, W) -> (N, C*kh*kw, out_h*out_w).
// Positions falling in the padding read as zero and receive no gradient.
Variable unfold(const Variable& input, const Window& window);

} // namespace tensora::ops
