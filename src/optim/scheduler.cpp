#include "tensora/optim/scheduler.hpp"

#include <cmath>

namespace tensora::optim {

StepLR::StepLR(Optimizer& optimizer, Scalar base_rate, std::size_t period, Scalar gamma)
    : Scheduler(optimizer, base_rate), period_(period), gamma_(gamma) {
    if (period == 0) {
        throw Error("StepLR period must be positive");
    }
}

Scalar StepLR::rate_at(std::size_t step) const {
    const auto completed = static_cast<Scalar>(step / period_); // integer floor, on purpose
    return base_rate() * std::pow(gamma_, completed);
}

CosineAnnealing::CosineAnnealing(Optimizer& optimizer, Scalar base_rate, std::size_t warmup_steps,
                                 std::size_t total_steps, Scalar min_rate)
    : Scheduler(optimizer, base_rate), warmup_steps_(warmup_steps), total_steps_(total_steps),
      min_rate_(min_rate) {
    if (total_steps <= warmup_steps) {
        throw Error("CosineAnnealing needs total_steps greater than warmup_steps");
    }
}

Scalar CosineAnnealing::rate_at(std::size_t step) const {
    if (step < warmup_steps_) {
        return base_rate() * static_cast<Scalar>(step) / static_cast<Scalar>(warmup_steps_);
    }
    if (step >= total_steps_) {
        return min_rate_;
    }
    const auto progress = static_cast<Scalar>(step - warmup_steps_) /
                          static_cast<Scalar>(total_steps_ - warmup_steps_);
    const Scalar pi    = std::acos(Scalar{-1});
    const Scalar decay = Scalar{0.5} * (Scalar{1} + std::cos(pi * progress));
    return min_rate_ + (base_rate() - min_rate_) * decay;
}

} // namespace tensora::optim
