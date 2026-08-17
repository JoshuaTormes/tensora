#pragma once

// =============================================================================
// Hand-rolled elementwise ops used to exercise the tape before ops/ exists.
// Same-shape only, no broadcasting: the point here is the engine, not the ops.
// =============================================================================

#include "tensora/autograd/variable.hpp"
#include "tensora/tensor/factory.hpp"

namespace tensora::testing {

using autograd::no_node;
using autograd::NodeId;
using autograd::tape;
using autograd::Variable;

inline Variable leaf(Scalar value) {
    return Variable::parameter(full(Shape{1}, value));
}

inline bool should_record(const Variable& a, const Variable& b) {
    return tape().recording() && (a.requires_grad() || b.requires_grad());
}

inline Variable mul(const Variable& a, const Variable& b) {
    Tensor      out(a.shape());
    const Index count = out.size();
    for (Index i = 0; i < count; ++i) {
        out.flat(i) = a.value().flat(i) * b.value().flat(i);
    }
    if (!should_record(a, b)) {
        return Variable(std::move(out));
    }

    const NodeId left       = a.node();
    const NodeId right      = b.node();
    const Tensor left_value = a.value();
    const Tensor right_value = b.value();

    const NodeId node = tape().record(
        out.shape(), [left, right, left_value, right_value](const Tensor& g, autograd::Tape& t) {
            if (left != no_node) {
                Tensor grad(g.shape());
                for (Index i = 0; i < grad.size(); ++i) {
                    grad.flat(i) = g.flat(i) * right_value.flat(i);
                }
                t.accumulate(left, grad);
            }
            if (right != no_node) {
                Tensor grad(g.shape());
                for (Index i = 0; i < grad.size(); ++i) {
                    grad.flat(i) = g.flat(i) * left_value.flat(i);
                }
                t.accumulate(right, grad);
            }
        });
    return Variable(std::move(out), node);
}

inline Variable add(const Variable& a, const Variable& b) {
    Tensor      out(a.shape());
    const Index count = out.size();
    for (Index i = 0; i < count; ++i) {
        out.flat(i) = a.value().flat(i) + b.value().flat(i);
    }
    if (!should_record(a, b)) {
        return Variable(std::move(out));
    }

    const NodeId left  = a.node();
    const NodeId right = b.node();

    const NodeId node = tape().record(out.shape(), [left, right](const Tensor& g, autograd::Tape& t) {
        if (left != no_node) {
            t.accumulate(left, g);
        }
        if (right != no_node) {
            t.accumulate(right, g);
        }
    });
    return Variable(std::move(out), node);
}

} // namespace tensora::testing
