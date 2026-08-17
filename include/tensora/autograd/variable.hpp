#pragma once

#include "tensora/autograd/tape.hpp"

namespace tensora::autograd {

// A value paired with its position on the tape. Carrying only a NodeId — not a
// parent pointer graph — is what makes the reverse sweep a flat loop.
class Variable {
public:
    Variable() = default;
    Variable(Tensor value, NodeId node) : value_(std::move(value)), node_(node) {}

    explicit Variable(Tensor value) : value_(std::move(value)) {}

    static Variable parameter(Tensor value);

    const Tensor& value() const { return value_; }
    Tensor&       value() { return value_; }
    const Shape&  shape() const { return value_.shape(); }
    Index         size() const { return value_.size(); }

    NodeId node() const { return node_; }
    bool   requires_grad() const { return node_ != no_node; }

    const Tensor& grad() const { return tape().gradient(node_); }
    bool          has_grad() const { return tape().has_gradient(node_); }

    void backward() const { tape().backward(node_); }

private:
    Tensor value_;
    NodeId node_ = no_node;
};

} // namespace tensora::autograd

namespace tensora {

// Promoted to the library namespace: Variable is the type users hold, and
// making them spell the subsystem it lives in buys nothing.
using autograd::Variable;

} // namespace tensora
