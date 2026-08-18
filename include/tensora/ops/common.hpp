#pragma once

#include "tensora/autograd/variable.hpp"
#include "tensora/core/broadcast.hpp"
#include "tensora/tensor/factory.hpp"

namespace tensora::ops {

using autograd::no_node;
using autograd::NodeId;
using autograd::Tape;
using autograd::tape;
using autograd::Variable;

// --- tensor-level primitives -------------------------------------------------

Tensor sum_over(const Tensor& source, const Dims& axes, bool keepdim);

// Sums a gradient back onto the shape it came from. Every broadcasting VJP owes
// this step; make_binary applies it centrally so no operation can forget it.
Tensor reduce_to_shape(const Tensor& gradient, const Shape& target);

Dims all_axes(std::size_t rank);

// Packing a strided view up front keeps the loops dense: flat() decodes strides
// per element, which after a permute costs more than the arithmetic it feeds.
template <typename Fn>
Tensor map(const Tensor& source, Fn fn) {
    const Tensor dense = source.contiguous();

    Tensor        out(source.shape());
    const Index   count  = out.size();
    Scalar*       target = out.data();
    const Scalar* values = dense.data();
    for (Index i = 0; i < count; ++i) {
        target[i] = fn(values[i]);
    }
    return out;
}

// Broadcast operands arrive as stride-0 views. Materialising them costs one
// packed copy; reading them through the stride decoder costs one per element.
template <typename Fn>
Tensor zip(const Tensor& a, const Tensor& b, Fn fn) {
    const Shape  shape = broadcast_shapes(a.shape(), b.shape());
    const Tensor lhs   = a.broadcast_to(shape).contiguous();
    const Tensor rhs   = b.broadcast_to(shape).contiguous();

    Tensor        out(shape);
    const Index   count  = out.size();
    Scalar*       target = out.data();
    const Scalar* left   = lhs.data();
    const Scalar* right  = rhs.data();
    for (Index i = 0; i < count; ++i) {
        target[i] = fn(left[i], right[i]);
    }
    return out;
}

// --- graph recording ---------------------------------------------------------

template <typename Vjp>
Variable make_unary(const Variable& x, Tensor value, Vjp vjp) {
    if (!tape().recording() || !x.requires_grad()) {
        return Variable(std::move(value));
    }
    const NodeId input       = x.node();
    const Tensor input_value = x.value();
    const Tensor out_value   = value;

    const NodeId node = tape().record(
        value.shape(), [input, input_value, out_value, vjp](const Tensor& g, Tape& t) {
            t.accumulate(input, vjp(g, input_value, out_value));
        });
    return Variable(std::move(value), node);
}

template <typename VjpA, typename VjpB>
Variable make_binary(const Variable& a, const Variable& b, Tensor value, VjpA vjp_a, VjpB vjp_b) {
    if (!tape().recording() || (!a.requires_grad() && !b.requires_grad())) {
        return Variable(std::move(value));
    }
    const NodeId left        = a.node();
    const NodeId right       = b.node();
    const Tensor left_value  = a.value();
    const Tensor right_value = b.value();

    const NodeId node = tape().record(
        value.shape(),
        [left, right, left_value, right_value, vjp_a, vjp_b](const Tensor& g, Tape& t) {
            if (left != no_node) {
                t.accumulate(left,
                             reduce_to_shape(vjp_a(g, left_value, right_value), left_value.shape()));
            }
            if (right != no_node) {
                t.accumulate(
                    right, reduce_to_shape(vjp_b(g, left_value, right_value), right_value.shape()));
            }
        });
    return Variable(std::move(value), node);
}

} // namespace tensora::ops
