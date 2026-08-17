#include "tensora/ops/shape.hpp"

#include <array>

namespace tensora::ops {

namespace {

Dims inverse_order(const Dims& order) {
    Dims inverse = Dims::filled(order.rank(), 0);
    for (std::size_t i = 0; i < order.rank(); ++i) {
        inverse[static_cast<std::size_t>(order.at(i))] = static_cast<Index>(i);
    }
    return inverse;
}

} // namespace

Variable reshape(const Variable& x, const Shape& shape) {
    return make_unary(x, x.value().contiguous().reshape(shape),
                      [](const Tensor& g, const Tensor& in, const Tensor&) {
                          return g.contiguous().reshape(in.shape());
                      });
}

Variable transpose(const Variable& x, std::size_t a, std::size_t b) {
    return make_unary(x, x.value().transpose(a, b),
                      [a, b](const Tensor& g, const Tensor&, const Tensor&) {
                          return g.transpose(a, b).contiguous();
                      });
}

Variable permute(const Variable& x, const Dims& order) {
    const Dims inverse = inverse_order(order);
    return make_unary(x, x.value().permute(order),
                      [inverse](const Tensor& g, const Tensor&, const Tensor&) {
                          return g.permute(inverse).contiguous();
                      });
}

Variable slice(const Variable& x, std::size_t axis, Index start, Index stop) {
    return make_unary(x, x.value().slice(axis, start, stop),
                      [axis, start, stop](const Tensor& g, const Tensor& in, const Tensor&) {
                          Tensor out(in.shape());
                          out.slice(axis, start, stop).copy_from(g);
                          return out;
                      });
}

Variable expand(const Variable& x, const Shape& target) {
    return make_unary(x, x.value().broadcast_to(target),
                      [](const Tensor& g, const Tensor& in, const Tensor&) {
                          return reduce_to_shape(g, in.shape());
                      });
}

// Fixed input capacity keeps the backward closure inside the inline buffer: a
// std::vector capture would put a heap allocation on the recording path.
Variable concat(const std::vector<Variable>& inputs, std::size_t axis) {
    if (inputs.empty() || inputs.size() > max_concat_inputs) {
        throw ShapeError("concat takes 1.." + std::to_string(max_concat_inputs) + " inputs, got " +
                         std::to_string(inputs.size()));
    }

    const Shape& first = inputs.front().shape();
    if (axis >= first.rank()) {
        throw ShapeError("concat axis " + std::to_string(axis) + " out of range for " +
                         first.to_string());
    }
    Shape out_shape = first;
    Index total     = 0;
    for (const Variable& input : inputs) {
        if (input.shape().rank() != first.rank()) {
            throw ShapeError("concat ranks differ: " + first.to_string() + " and " +
                             input.shape().to_string());
        }
        for (std::size_t i = 0; i < first.rank(); ++i) {
            if (i != axis && input.shape()[i] != first[i]) {
                throw ShapeError("concat shapes differ off the axis: " + first.to_string() +
                                 " and " + input.shape().to_string());
            }
        }
        total += input.shape()[axis];
    }
    out_shape[axis] = total;

    std::array<NodeId, max_concat_inputs> nodes{};
    std::array<Index, max_concat_inputs>  bounds{};
    const std::size_t                     count = inputs.size();

    Tensor value(out_shape);
    Index  offset       = 0;
    bool   any_requires = false;
    for (std::size_t i = 0; i < count; ++i) {
        const Index extent = inputs[i].shape()[axis];
        value.slice(axis, offset, offset + extent).copy_from(inputs[i].value());
        nodes[i]  = inputs[i].node();
        bounds[i] = offset;
        offset += extent;
        any_requires = any_requires || inputs[i].requires_grad();
    }

    if (!tape().recording() || !any_requires) {
        return Variable(std::move(value));
    }

    const NodeId node = tape().record(
        out_shape, [nodes, bounds, count, axis, total](const Tensor& g, Tape& t) {
            for (std::size_t i = 0; i < count; ++i) {
                if (nodes[i] == no_node) {
                    continue;
                }
                const Index stop = i + 1 < count ? bounds[i + 1] : total;
                t.accumulate(nodes[i], g.slice(axis, bounds[i], stop).contiguous());
            }
        });
    return Variable(std::move(value), node);
}

} // namespace tensora::ops
