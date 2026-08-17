#include "tensora/loss/cross_entropy.hpp"

#include "tensora/ops/common.hpp"

#include <cmath>

namespace tensora::loss {

namespace {

using autograd::NodeId;
using autograd::Tape;
using autograd::tape;

Index class_of(const Tensor& targets, Index row, Index classes) {
    const auto label = static_cast<Index>(targets.flat(row));
    if (label < 0 || label >= classes) {
        throw IndexError("cross_entropy target " + std::to_string(label) + " out of range [0, " +
                         std::to_string(classes) + ")");
    }
    return label;
}

} // namespace

Variable cross_entropy(const Variable& logits, const Tensor& targets, Reduction reduction) {
    const Shape& shape = logits.shape();
    if (shape.rank() != 2) {
        throw ShapeError("cross_entropy expects logits (N, C), got " + shape.to_string());
    }
    const Index rows    = shape[0];
    const Index classes = shape[1];
    if (targets.size() != rows) {
        throw ShapeError("cross_entropy got " + std::to_string(targets.size()) + " targets for " +
                         std::to_string(rows) + " rows");
    }

    const Tensor input = logits.value().contiguous();
    Tensor       probabilities(shape);
    Scalar       total = 0;

    for (Index row = 0; row < rows; ++row) {
        const Scalar* in  = input.data() + row * classes;
        Scalar*       out = probabilities.data() + row * classes;

        Scalar peak = in[0];
        for (Index i = 1; i < classes; ++i) {
            peak = in[i] > peak ? in[i] : peak;
        }
        Scalar sum = 0;
        for (Index i = 0; i < classes; ++i) {
            out[i] = std::exp(in[i] - peak);
            sum += out[i];
        }
        for (Index i = 0; i < classes; ++i) {
            out[i] /= sum;
        }
        const Index label = class_of(targets, row, classes);
        total += peak + std::log(sum) - in[label];
    }

    const Scalar scale = reduction == Reduction::Mean ? Scalar{1} / static_cast<Scalar>(rows) : 1;

    Tensor value(Shape{});
    value.data()[0] = total * scale;

    if (!tape().recording() || !logits.requires_grad()) {
        return Variable(std::move(value));
    }

    const NodeId input_node = logits.node();
    const Tensor labels     = targets.contiguous();

    const NodeId node = tape().record(
        Shape{},
        [input_node, probabilities, labels, rows, classes, scale](const Tensor& g, Tape& t) {
            const Scalar seed = g.flat(0) * scale;

            Tensor gradient(probabilities.shape());
            for (Index row = 0; row < rows; ++row) {
                const Scalar* p   = probabilities.data() + row * classes;
                Scalar*       out = gradient.data() + row * classes;
                for (Index i = 0; i < classes; ++i) {
                    out[i] = seed * p[i];
                }
                out[static_cast<Index>(labels.flat(row))] -= seed;
            }
            t.accumulate(input_node, gradient);
        });
    return Variable(std::move(value), node);
}

} // namespace tensora::loss
