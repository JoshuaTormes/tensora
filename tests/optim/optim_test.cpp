#include "tensora_test.hpp"

#include "tensora/loss/mse.hpp"
#include "tensora/nn/module.hpp"
#include "tensora/optim/adam.hpp"
#include "tensora/optim/clip.hpp"
#include "tensora/optim/scheduler.hpp"
#include "tensora/optim/sgd.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/reduce.hpp"

#include <cmath>
#include <memory>

using namespace tensora;
using namespace tensora::optim;

namespace {

// Minimal Module so the optimisers are exercised through the same parameter
// plumbing a real network uses.
class Holder final : public nn::Module {
public:
    explicit Holder(Tensor value) { slot_ = &register_parameter("value", std::move(value)); }

    Variable forward(const Variable& input) override { return input; }

    nn::Parameter& slot() { return *slot_; }

private:
    nn::Parameter* slot_ = nullptr;
};

// Gradient of sum(x * constant) is that constant, so the trajectory is exactly
// hand-computable.
void seed_constant_gradient(Holder& holder, Scalar gradient) {
    autograd::tape().clear();
    ops::sum(ops::mul_scalar(holder.slot().variable(), gradient)).backward();
}

Scalar quadratic_distance(const Tensor& value, const Tensor& target) {
    Scalar total = 0;
    for (Index i = 0; i < value.size(); ++i) {
        const Scalar difference = value.flat(i) - target.flat(i);
        total += difference * difference;
    }
    return total;
}

// f(x) = sum((x - target)^2), the reference quadratic every optimiser must solve.
template <typename Make>
Scalar minimise_quadratic(Make make_optimizer, int steps) {
    Rng          rng(5);
    const Tensor target = uniform(Shape{6}, -1, 1, rng);
    Holder       holder(uniform(Shape{6}, -1, 1, rng));

    const std::unique_ptr<Optimizer> optimizer = make_optimizer(holder.parameters());

    for (int step = 0; step < steps; ++step) {
        autograd::tape().clear();
        loss::mse_loss(holder.slot().variable(), Variable(target), loss::Reduction::Sum).backward();
        optimizer->step();
    }
    return quadratic_distance(holder.slot().value(), target);
}

} // namespace

TENSORA_TEST(sgd_with_momentum_reproduces_the_hand_computed_trajectory) {
    Holder holder(from_data(Shape{1}, {1}));
    SGD    optimizer(holder.parameters(), {.learning_rate = static_cast<Scalar>(0.1),
                                           .momentum      = static_cast<Scalar>(0.9),
                                           .weight_decay  = 0});

    // v = 1, 1.9, 2.71  ->  x = 0.9, 0.71, 0.439
    const Scalar expected[] = {static_cast<Scalar>(0.9), static_cast<Scalar>(0.71),
                               static_cast<Scalar>(0.439)};
    for (const Scalar want : expected) {
        seed_constant_gradient(holder, 1);
        optimizer.step();
        TT_CHECK_NEAR(holder.slot().value().flat(0), want, 1e-5);
    }
}

TENSORA_TEST(sgd_weight_decay_pulls_towards_zero) {
    Holder holder(from_data(Shape{1}, {2}));
    SGD    optimizer(holder.parameters(),
                     {.learning_rate = static_cast<Scalar>(0.1), .momentum = 0, .weight_decay = static_cast<Scalar>(0.5)});

    seed_constant_gradient(holder, 0);
    optimizer.step();
    // No task gradient, so the decay term alone moves it: 2 - 0.1 * 0.5 * 2.
    TT_CHECK_NEAR(holder.slot().value().flat(0), static_cast<Scalar>(1.9), 1e-5);
}

TENSORA_TEST(adam_first_step_moves_by_the_learning_rate_at_any_gradient_scale) {
    for (const Scalar magnitude : {static_cast<Scalar>(1e-4), static_cast<Scalar>(1),
                                   static_cast<Scalar>(1e4)}) {
        Holder holder(from_data(Shape{1}, {0}));
        Adam   optimizer(holder.parameters(), {.learning_rate = static_cast<Scalar>(0.01)});

        seed_constant_gradient(holder, magnitude);
        optimizer.step();

        // Bias correction makes the first step lr * g / |g| = lr, whatever g is.
        TT_CHECK_NEAR(holder.slot().value().flat(0), static_cast<Scalar>(-0.01), 1e-5);
    }
}

TENSORA_TEST(adamw_decouples_weight_decay_from_the_adaptive_term) {
    Holder holder(from_data(Shape{1}, {1}));
    AdamW  optimizer(holder.parameters(), {.learning_rate = static_cast<Scalar>(0.1),
                                           .weight_decay  = static_cast<Scalar>(0.1)});

    seed_constant_gradient(holder, 0);
    optimizer.step();
    // Zero gradient, so only the decoupled decay applies: 1 - 0.1 * 0.1 * 1.
    TT_CHECK_NEAR(holder.slot().value().flat(0), static_cast<Scalar>(0.99), 1e-4);
}

TENSORA_TEST(optimisers_minimise_the_reference_quadratic) {
    const Scalar sgd_error = minimise_quadratic(
        [](std::vector<nn::Parameter*> p) -> std::unique_ptr<Optimizer> {
            return std::make_unique<SGD>(std::move(p),
                                         SgdOptions{.learning_rate = static_cast<Scalar>(0.1),
                                                    .momentum      = static_cast<Scalar>(0.9),
                                                    .weight_decay  = 0});
        },
        400);
    TT_CHECK(sgd_error < static_cast<Scalar>(1e-6));

    const Scalar adam_error = minimise_quadratic(
        [](std::vector<nn::Parameter*> p) -> std::unique_ptr<Optimizer> {
            return std::make_unique<Adam>(std::move(p),
                                          AdamOptions{.learning_rate = static_cast<Scalar>(0.1)});
        },
        2000);
    TT_CHECK(adam_error < static_cast<Scalar>(1e-6));
}

TENSORA_TEST(step_lr_decays_on_the_period_boundary) {
    Holder holder(zeros(Shape{1}));
    SGD    optimizer(holder.parameters(), {.learning_rate = 1});
    StepLR schedule(optimizer, 1, 3, static_cast<Scalar>(0.5));

    const Scalar expected[] = {1, 1, static_cast<Scalar>(0.5), static_cast<Scalar>(0.5),
                               static_cast<Scalar>(0.5), static_cast<Scalar>(0.25)};
    TT_CHECK_NEAR(optimizer.learning_rate(), 1, 1e-6);
    for (const Scalar want : expected) {
        schedule.step();
        TT_CHECK_NEAR(optimizer.learning_rate(), want, 1e-6);
    }
}

TENSORA_TEST(cosine_annealing_warms_up_then_decays_to_the_floor) {
    Holder          holder(zeros(Shape{1}));
    SGD             optimizer(holder.parameters(), {.learning_rate = 1});
    CosineAnnealing schedule(optimizer, 1, 4, 20, static_cast<Scalar>(0.1));

    Scalar previous = 0;
    for (std::size_t step = 1; step <= 4; ++step) {
        schedule.step();
        TT_CHECK(optimizer.learning_rate() > previous);
        previous = optimizer.learning_rate();
    }
    TT_CHECK_NEAR(previous, 1, 1e-6);

    for (std::size_t step = 5; step <= 20; ++step) {
        schedule.step();
        TT_CHECK(optimizer.learning_rate() <= previous);
        previous = optimizer.learning_rate();
    }
    TT_CHECK_NEAR(optimizer.learning_rate(), static_cast<Scalar>(0.1), 1e-6);
}

TENSORA_TEST(cosine_annealing_rejects_a_warmup_longer_than_the_schedule) {
    Holder holder(zeros(Shape{1}));
    SGD    optimizer(holder.parameters(), {.learning_rate = 1});
    TT_REQUIRE_THROWS(CosineAnnealing(optimizer, 1, 10, 10), Error);
}

TENSORA_TEST(clip_grad_norm_rescales_only_when_the_global_norm_exceeds_the_cap) {
    Holder holder(zeros(Shape{4}));

    autograd::tape().clear();
    ops::sum(ops::mul_scalar(holder.slot().variable(), 3)).backward();

    // Four entries of 3 give a global norm of 6.
    const Scalar before = clip_grad_norm(holder.parameters(), 1);
    TT_CHECK_NEAR(before, 6, 1e-5);

    Scalar total = 0;
    for (Index i = 0; i < 4; ++i) {
        total += holder.slot().grad().flat(i) * holder.slot().grad().flat(i);
    }
    TT_CHECK_NEAR(std::sqrt(total), 1, 1e-5);

    // Already inside the cap: nothing moves.
    const Scalar again = clip_grad_norm(holder.parameters(), 10);
    TT_CHECK_NEAR(again, 1, 1e-5);
    TT_CHECK_NEAR(holder.slot().grad().flat(0), static_cast<Scalar>(0.5), 1e-5);
}

TENSORA_TEST(clip_grad_norm_rejects_a_non_positive_cap) {
    Holder holder(zeros(Shape{1}));
    TT_REQUIRE_THROWS(clip_grad_norm(holder.parameters(), 0), Error);
}
