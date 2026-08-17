#pragma once

#include "tensora/optim/optimizer.hpp"

namespace tensora::optim {

struct AdamOptions {
    Scalar learning_rate = static_cast<Scalar>(1e-3);
    Scalar beta1         = static_cast<Scalar>(0.9);
    Scalar beta2         = static_cast<Scalar>(0.999);
    Scalar epsilon       = static_cast<Scalar>(1e-8);
    Scalar weight_decay  = 0;
};

// Bias correction matters most in the first steps: m and v start at zero, so
// without dividing by (1 - beta^t) the first update would be a small fraction
// of the intended learning rate.
class Adam : public Optimizer {
public:
    explicit Adam(std::vector<Parameter*> parameters, AdamOptions options = {});

    void step() override;

protected:
    Adam(std::vector<Parameter*> parameters, AdamOptions options, bool decoupled_weight_decay);

private:
    AdamOptions         options_;
    bool                decoupled_;
    std::size_t         step_ = 0;
    std::vector<Tensor> first_moment_;
    std::vector<Tensor> second_moment_;
};

// Decoupled weight decay: the penalty is applied to the weights directly rather
// than folded into the gradient, so it is not rescaled by the adaptive term.
class AdamW final : public Adam {
public:
    explicit AdamW(std::vector<Parameter*> parameters, AdamOptions options = {})
        : Adam(std::move(parameters), options, true) {}
};

} // namespace tensora::optim
