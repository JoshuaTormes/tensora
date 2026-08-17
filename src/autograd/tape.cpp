#include "tensora/autograd/tape.hpp"

#include "tensora/core/diagnostics.hpp"
#include "tensora/tensor/factory.hpp"

#include <utility>

namespace tensora::autograd {

namespace {

void add_into(Tensor& target, const Tensor& source) {
    const Index count = target.size();
    if (target.is_contiguous() && source.is_contiguous()) {
        Scalar*       out = target.data();
        const Scalar* in  = source.data();
        for (Index i = 0; i < count; ++i) {
            out[i] += in[i];
        }
        return;
    }
    for (Index i = 0; i < count; ++i) {
        target.flat(i) += source.flat(i);
    }
}

} // namespace

void Tape::reserve_slot() {
    if (node_count_ == nodes_.size()) {
        nodes_.emplace_back();
        gradients_.emplace_back();
        gradient_valid_.push_back(false);
        ++allocation_count_;
    }
}

NodeId Tape::leaf(const Shape& shape) { return record(shape, BackwardFn{}); }

NodeId Tape::record(const Shape& output_shape, BackwardFn backward) {
    reserve_slot();
    Node& node               = nodes_[node_count_];
    node.output_shape        = output_shape;
    node.backward            = std::move(backward);
    gradient_valid_[node_count_] = false;
    return static_cast<NodeId>(node_count_++);
}

void Tape::accumulate(NodeId id, const Tensor& gradient) {
    const auto slot = static_cast<std::size_t>(id);
    TENSORA_ASSERT(slot < node_count_, "gradient accumulated into an unrecorded node");

    if (!gradient_valid_[slot]) {
        Tensor& buffer = gradients_[slot];
        // Reuse the buffer from the previous iteration whenever the shape still
        // matches; that is what keeps the steady state allocation-free.
        if (buffer.defined() && buffer.shape() == gradient.shape()) {
            buffer.copy_from(gradient);
        } else {
            buffer = gradient.clone();
            ++allocation_count_;
        }
        gradient_valid_[slot] = true;
        return;
    }
    // Repeated use of a value means repeated paths through the chain rule, and
    // the chain rule sums them. Assigning here instead would silently drop all
    // but the last contribution.
    add_into(gradients_[slot], gradient);
}

void Tape::reset_gradient(NodeId id) {
    const auto slot = static_cast<std::size_t>(id);
    if (id != no_node && slot < node_count_) {
        gradient_valid_[slot] = false;
    }
}

bool Tape::has_gradient(NodeId id) const {
    const auto slot = static_cast<std::size_t>(id);
    return id != no_node && slot < node_count_ && gradient_valid_[slot];
}

Tensor& Tape::gradient(NodeId id) {
    return const_cast<Tensor&>(std::as_const(*this).gradient(id));
}

const Tensor& Tape::gradient(NodeId id) const {
    if (!has_gradient(id)) {
        throw Error("no gradient recorded for node " + std::to_string(id));
    }
    return gradients_[static_cast<std::size_t>(id)];
}

void Tape::backward(NodeId root) {
    if (root == no_node) {
        throw Error("backward called on a value that does not require grad");
    }
    const auto root_slot = static_cast<std::size_t>(root);
    if (root_slot >= node_count_) {
        throw Error("backward called on a node outside the tape");
    }
    backward(root, ones(nodes_[root_slot].output_shape));
}

void Tape::backward(NodeId root, const Tensor& seed) {
    if (root == no_node) {
        throw Error("backward called on a value that does not require grad");
    }
    const auto root_slot = static_cast<std::size_t>(root);
    if (root_slot >= node_count_) {
        throw Error("backward called on a node outside the tape");
    }
    if (seed.shape() != nodes_[root_slot].output_shape) {
        throw ShapeError("backward seed " + seed.shape().to_string() + " does not match output " +
                         nodes_[root_slot].output_shape.to_string());
    }

    accumulate(root, seed);

    for (std::size_t slot = root_slot + 1; slot-- > 0;) {
        if (!gradient_valid_[slot] || !nodes_[slot].backward) {
            continue;
        }
        nodes_[slot].backward(gradients_[slot], *this);
    }
}

void Tape::clear() {
    for (std::size_t slot = 0; slot < node_count_; ++slot) {
        nodes_[slot].backward = BackwardFn{};
        gradient_valid_[slot] = false;
    }
    node_count_ = 0;
    ++generation_;
}

Tape& tape() {
    static Tape instance;
    return instance;
}

} // namespace tensora::autograd
