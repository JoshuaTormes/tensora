#pragma once

#include "tensora/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensora::autograd {

using NodeId = std::int32_t;

inline constexpr NodeId no_node = -1;

class Tape;

// Backward closures capture a handful of Tensors, each ~144 bytes of metadata.
// Sizing the inline buffer for that is what keeps node recording allocation-free
// (spec R4.6); anything larger is a compile error rather than a silent malloc.
inline constexpr std::size_t backward_buffer_size = 512;

struct BackwardVTable {
    void (*invoke)(const void* self, const Tensor& grad_output, Tape& tape);
    void (*destroy)(void* self) noexcept;
    void (*move_to)(void* from, void* to) noexcept;
};

template <typename F>
inline constexpr BackwardVTable backward_vtable = {
    [](const void* self, const Tensor& grad_output, Tape& tape) {
        (*static_cast<const F*>(self))(grad_output, tape);
    },
    [](void* self) noexcept { static_cast<F*>(self)->~F(); },
    [](void* from, void* to) noexcept { ::new (to) F(std::move(*static_cast<F*>(from))); },
};

// Move-only, fixed-capacity type-erased callable. No heap, ever.
class BackwardFn {
public:
    BackwardFn() = default;

    template <typename F, typename = std::enable_if_t<!std::is_same_v<std::decay_t<F>, BackwardFn>>>
    BackwardFn(F&& fn) {
        using Fn = std::decay_t<F>;
        static_assert(sizeof(Fn) <= backward_buffer_size,
                      "backward closure exceeds the inline buffer; capture less or grow "
                      "backward_buffer_size");
        static_assert(alignof(Fn) <= alignof(std::max_align_t), "backward closure over-aligned");
        ::new (buffer_) Fn(std::forward<F>(fn));
        vtable_ = &backward_vtable<Fn>;
    }

    ~BackwardFn() { reset(); }

    BackwardFn(const BackwardFn&)            = delete;
    BackwardFn& operator=(const BackwardFn&) = delete;

    BackwardFn(BackwardFn&& other) noexcept { adopt(other); }

    BackwardFn& operator=(BackwardFn&& other) noexcept {
        if (this != &other) {
            reset();
            adopt(other);
        }
        return *this;
    }

    explicit operator bool() const { return vtable_ != nullptr; }

    void operator()(const Tensor& grad_output, Tape& tape) const {
        vtable_->invoke(buffer_, grad_output, tape);
    }

private:
    void reset() noexcept {
        if (vtable_ != nullptr) {
            vtable_->destroy(buffer_);
            vtable_ = nullptr;
        }
    }

    void adopt(BackwardFn& other) noexcept {
        if (other.vtable_ != nullptr) {
            other.vtable_->move_to(other.buffer_, buffer_);
            vtable_ = other.vtable_;
            other.reset();
        }
    }

    alignas(std::max_align_t) mutable std::byte buffer_[backward_buffer_size]{};
    const BackwardVTable* vtable_ = nullptr;
};

// Wengert list. Nodes are appended in evaluation order, so the list is already
// topologically sorted and backward is a single reverse sweep — no graph walk,
// no visited set, no shared_ptr cycles (decision D5).
class Tape {
public:
    NodeId leaf(const Shape& shape);
    NodeId record(const Shape& output_shape, BackwardFn backward);

    void accumulate(NodeId id, const Tensor& gradient);
    void reset_gradient(NodeId id);

    const Tensor& gradient(NodeId id) const;
    Tensor&       gradient(NodeId id);
    bool          has_gradient(NodeId id) const;

    void backward(NodeId root);
    // Seeded form: the reverse sweep computes v^T J, and the seed is v. Used by
    // gradient checking to test a random projection in a single backward pass.
    void backward(NodeId root, const Tensor& seed);

    // Resets the node count but keeps arena and gradient buffers alive, so a
    // steady-state training loop stops allocating after the first iteration.
    void clear();

    std::size_t size() const { return node_count_; }

    // Bumped by clear(). Parameters compare against it to notice that their node
    // ids belong to a discarded graph and re-attach themselves.
    std::size_t generation() const { return generation_; }

    bool        recording() const { return recording_; }
    void        set_recording(bool value) { recording_ = value; }

    std::size_t allocation_count() const { return allocation_count_; }

private:
    struct Node {
        Shape      output_shape;
        BackwardFn backward;
    };

    void reserve_slot();

    std::vector<Node>   nodes_;
    std::vector<Tensor> gradients_;
    std::vector<bool>   gradient_valid_;
    std::size_t         node_count_       = 0;
    std::size_t         generation_       = 1;
    std::size_t         allocation_count_ = 0;
    bool                recording_        = true;
};

Tape& tape();

// Suspends recording for its lifetime: inference and optimiser updates must not
// grow the graph they are reading from.
class NoGradGuard {
public:
    NoGradGuard() : previous_(tape().recording()) { tape().set_recording(false); }
    ~NoGradGuard() { tape().set_recording(previous_); }

    NoGradGuard(const NoGradGuard&)            = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;

private:
    bool previous_;
};

} // namespace tensora::autograd
