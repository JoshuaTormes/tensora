#include "bench.hpp"

#include "tensora/backend/blocked.hpp"
#include "tensora/backend/reference.hpp"
#include "tensora/loss/cross_entropy.hpp"
#include "tensora/nn/activation.hpp"
#include "tensora/nn/language_model.hpp"
#include "tensora/nn/linear.hpp"
#include "tensora/nn/sequential.hpp"
#include "tensora/ops/shape.hpp"
#include "tensora/optim/sgd.hpp"
#include "tensora/tensor/factory.hpp"

#include <cmath>
#include <memory>

using namespace tensora;

namespace {

Tensor random_labels(Index count, Index classes, Rng& rng) {
    Tensor labels(Shape{count});
    for (Index i = 0; i < count; ++i) {
        labels.data()[i] = static_cast<Scalar>(rng.index(static_cast<std::size_t>(classes)));
    }
    return labels;
}

// Splitting the phases is what tells us whether the backward pass or the
// optimiser dominates, and therefore what is worth optimising at all.
void time_phases(const std::string& label, auto&& forward, optim::Optimizer& optimizer) {
    constexpr int repeats = 3;

    const double forward_seconds = bench::median_seconds([&] {
        autograd::tape().clear();
        [[maybe_unused]] const Variable loss = forward();
    }, repeats);
    const double step_seconds = bench::median_seconds([&] {
        autograd::tape().clear();
        Variable loss = forward();
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
    }, repeats);

    bench::report(label + " forward", forward_seconds);
    bench::report(label + " full step", step_seconds);
}

void mlp_step(Rng& rng) {
    constexpr Index batch    = 128;
    constexpr Index features = 784;
    constexpr Index hidden   = 256;
    constexpr Index classes  = 10;

    nn::Sequential model;
    model.emplace<nn::Linear>(features, hidden, rng);
    model.emplace<nn::ReLU>();
    model.emplace<nn::Linear>(hidden, classes, rng);

    const Tensor inputs  = uniform(Shape({batch, features}), -1, 1, rng);
    const Tensor targets = random_labels(batch, classes, rng);

    optim::SGD optimizer(model.parameters(), {.learning_rate = static_cast<Scalar>(0.1)});
    time_phases("mlp 784-256-10 batch 128",
                [&] { return loss::cross_entropy(model.forward(Variable(inputs)), targets); },
                optimizer);
}

void transformer_step(Rng& rng) {
    constexpr Index batch   = 16;
    constexpr Index context = 64;
    constexpr Index vocab   = 96;

    nn::TransformerLM model({.vocab_size = vocab, .context = context, .model_dim = 128,
                             .layers = 4, .heads = 4},
                            rng);

    const Tensor tokens  = random_labels(batch * context, vocab, rng).reshape(Shape({batch, context}));
    const Tensor targets = random_labels(batch * context, vocab, rng);

    optim::SGD optimizer(model.parameters(), {.learning_rate = static_cast<Scalar>(0.01)});
    time_phases("transformer d128 L4 ctx64 batch 16", [&] {
        const Variable logits = model.logits(tokens);
        return loss::cross_entropy(ops::reshape(logits, Shape({batch * context, vocab})), targets);
    }, optimizer);
}

} // namespace

int main() {
    Rng rng(11);
    for (int choice = 0; choice < 2; ++choice) {
        if (choice == 0) {
            backend::set(std::make_unique<backend::ReferenceBackend>());
        } else {
            backend::set(std::make_unique<backend::BlockedBackend>());
        }
        std::printf("[%s]\n", backend::current().name());
        mlp_step(rng);
        transformer_step(rng);
    }
    return 0;
}
