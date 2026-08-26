#include "tensora/ops/conv.hpp"

namespace tensora::ops {

namespace {

Index output_extent(Index extent, Index kernel, const Window& window) {
    return (extent + 2 * window.padding - kernel) / window.stride + 1;
}

void validate(const Shape& input, const Window& window) {
    if (input.rank() != 4) {
        throw ShapeError("unfold expects a rank-4 (N, C, H, W) input, got " + input.to_string());
    }
    if (window.kernel_h < 1 || window.kernel_w < 1) {
        throw ShapeError("unfold kernel must be positive, got " + std::to_string(window.kernel_h) +
                         "x" + std::to_string(window.kernel_w));
    }
    if (window.stride < 1) {
        throw ShapeError("unfold stride must be positive, got " + std::to_string(window.stride));
    }
    if (window.padding < 0) {
        throw ShapeError("unfold padding must not be negative, got " +
                         std::to_string(window.padding));
    }
    if (output_extent(input[2], window.kernel_h, window) < 1 ||
        output_extent(input[3], window.kernel_w, window) < 1) {
        throw ShapeError("unfold window " + std::to_string(window.kernel_h) + "x" +
                         std::to_string(window.kernel_w) + " does not fit input " +
                         input.to_string() + " with padding " + std::to_string(window.padding));
    }
}

// The single place window geometry becomes positions. The forward reads at the
// offsets this yields and the col2im accumulates at the very same ones, so the
// two directions cannot drift apart: there is only one traversal to get wrong.
// Positions are relative to one (C, H, W) plane; the batch axis is a stride the
// callers add, since both walk it identically.
template <typename Visit>
void traverse(const Shape& input, const Window& window, Visit visit) {
    const Index      channels = input[1];
    const Index      height   = input[2];
    const Index      width    = input[3];
    const WindowShape out     = window_shape(input, window);
    const Index      patch    = window.kernel_h * window.kernel_w;

    for (Index row = 0; row < channels * patch; ++row) {
        const Index channel = row / patch;
        const Index within  = row % patch;
        const Index offset_h = within / window.kernel_w;
        const Index offset_w = within % window.kernel_w;

        for (Index column = 0; column < out.columns(); ++column) {
            const Index source_h =
                (column / out.width) * window.stride - window.padding + offset_h;
            const Index source_w =
                (column % out.width) * window.stride - window.padding + offset_w;

            if (source_h < 0 || source_h >= height || source_w < 0 || source_w >= width) {
                continue;
            }
            visit(row, column, (channel * height + source_h) * width + source_w);
        }
    }
}

} // namespace

WindowShape window_shape(const Shape& input, const Window& window) {
    validate(input, window);
    return {output_extent(input[2], window.kernel_h, window),
            output_extent(input[3], window.kernel_w, window)};
}

Shape unfold_output_shape(const Shape& input, const Window& window) {
    const WindowShape out = window_shape(input, window);
    return Shape{input[0], input[1] * window.kernel_h * window.kernel_w, out.columns()};
}

Variable unfold(const Variable& input, const Window& window) {
    const Shape shape     = input.shape();
    const Shape out_shape = unfold_output_shape(shape, window);

    const Index batch   = shape[0];
    const Index plane   = shape[1] * shape[2] * shape[3];
    const Index rows    = out_shape[1];
    const Index columns = out_shape[2];

    const Tensor source = input.value().contiguous();
    Tensor       value(out_shape);
    value.fill(0);

    for (Index n = 0; n < batch; ++n) {
        const Scalar* in  = source.data() + n * plane;
        Scalar*       out = value.data() + n * rows * columns;
        traverse(shape, window, [in, out, columns](Index row, Index column, Index position) {
            out[row * columns + column] = in[position];
        });
    }

    if (!tape().recording() || !input.requires_grad()) {
        return Variable(std::move(value));
    }

    // Recorded by hand rather than through make_unary, which would capture both
    // the input and the output: the unfolded output is kh*kw times the size of
    // the input, and the col2im needs neither of them — only the geometry.
    const NodeId node_id = input.node();

    const NodeId node = tape().record(
        out_shape, [node_id, shape, window, batch, plane, rows, columns](const Tensor& g, Tape& t) {
            const Tensor gradient = g.contiguous();
            Tensor       out(shape);
            out.fill(0);

            for (Index n = 0; n < batch; ++n) {
                const Scalar* incoming = gradient.data() + n * rows * columns;
                Scalar*       target   = out.data() + n * plane;
                traverse(shape, window,
                         [incoming, target, columns](Index row, Index column, Index position) {
                             target[position] += incoming[row * columns + column];
                         });
            }
            t.accumulate(node_id, out);
        });
    return Variable(std::move(value), node);
}

} // namespace tensora::ops
