#pragma once

#include "tensora/optim/optimizer.hpp"

namespace tensora::optim {

// Call step() once per iteration, after the optimiser step. The optimiser keeps
// its construction-time rate until the first call, so rate_at() is only ever
// asked about steps that have happened.
class Scheduler {
public:
    Scheduler(Optimizer& optimizer, Scalar base_rate)
        : optimizer_(&optimizer), base_rate_(base_rate) {
        optimizer_->set_learning_rate(base_rate);
    }

    virtual ~Scheduler() = default;

    Scheduler(const Scheduler&)            = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    void step() {
        ++step_;
        optimizer_->set_learning_rate(rate_at(step_));
    }

    std::size_t step_count() const { return step_; }
    Scalar      base_rate() const { return base_rate_; }

protected:
    virtual Scalar rate_at(std::size_t step) const = 0;

private:
    Optimizer*  optimizer_;
    Scalar      base_rate_;
    std::size_t step_ = 0;
};

class StepLR final : public Scheduler {
public:
    StepLR(Optimizer& optimizer, Scalar base_rate, std::size_t period, Scalar gamma);

protected:
    Scalar rate_at(std::size_t step) const override;

private:
    std::size_t period_;
    Scalar      gamma_;
};

// Linear warmup then a cosine decay to min_rate. Warmup exists because adaptive
// optimisers have no reliable second-moment estimate in the first steps.
class CosineAnnealing final : public Scheduler {
public:
    CosineAnnealing(Optimizer& optimizer, Scalar base_rate, std::size_t warmup_steps,
                    std::size_t total_steps, Scalar min_rate = 0);

protected:
    Scalar rate_at(std::size_t step) const override;

private:
    std::size_t warmup_steps_;
    std::size_t total_steps_;
    Scalar      min_rate_;
};

} // namespace tensora::optim
