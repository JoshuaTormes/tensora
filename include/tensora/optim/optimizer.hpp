#pragma once

#include "tensora/nn/module.hpp"

#include <span>
#include <vector>

namespace tensora::optim {

using nn::Parameter;

// Optimisers see parameters as flat tensors plus their gradients; nothing about
// the module tree reaches this layer, so any future layer type is optimisable
// the day it is written.
class Optimizer {
public:
    Optimizer(std::vector<Parameter*> parameters, Scalar learning_rate)
        : parameters_(std::move(parameters)), learning_rate_(learning_rate) {}

    virtual ~Optimizer() = default;

    Optimizer(const Optimizer&)            = delete;
    Optimizer& operator=(const Optimizer&) = delete;

    virtual void step() = 0;

    void zero_grad();

    Scalar learning_rate() const { return learning_rate_; }
    void   set_learning_rate(Scalar value) { learning_rate_ = value; }

    std::span<Parameter* const> parameters() const { return parameters_; }

protected:
    // Visits every parameter that actually received a gradient. Parameters left
    // out of the graph this iteration are skipped rather than decayed to zero.
    template <typename Fn>
    void for_each_gradient(Fn fn) {
        const autograd::NoGradGuard guard;
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            if (parameters_[i]->has_grad()) {
                fn(i, parameters_[i]->value(), parameters_[i]->grad());
            }
        }
    }

    static Tensor& state_of(std::vector<Tensor>& slots, std::size_t index, const Shape& shape);

    std::vector<Parameter*> parameters_;
    Scalar                  learning_rate_;
};

} // namespace tensora::optim
