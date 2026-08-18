#include "tensora_test.hpp"

#include "tensora/loss/cross_entropy.hpp"
#include "tensora/nn/language_model.hpp"
#include "tensora/optim/adam.hpp"
#include "tensora/optim/clip.hpp"
#include "tensora/ops/shape.hpp"

#include <vector>

using namespace tensora;

namespace {

constexpr Index vocab   = 7;
constexpr Index context = 6;
constexpr Index batch   = 3;

nn::TransformerLMOptions tiny_options() {
    return {.vocab_size = vocab,
            .context    = context,
            .model_dim  = 32,
            .layers     = 2,
            .heads      = 2,
            .dropout    = 0};
}

Tensor random_tokens(Rng& rng) {
    Tensor tokens(Shape({batch, context}));
    for (Index i = 0; i < tokens.size(); ++i) {
        tokens.data()[i] = static_cast<Scalar>(rng.index(static_cast<std::size_t>(vocab)));
    }
    return tokens;
}

// Attention is causal, so position 0 of a row is conditioned on that row's first
// token alone. Two rows sharing it would make their first targets contradictory
// and put an irreducible floor under the loss, which would look like a model bug.
Tensor distinct_prefixes(Rng& rng) {
    Tensor tokens = random_tokens(rng);
    for (Index row = 0; row < batch; ++row) {
        tokens.data()[row * context] = static_cast<Scalar>(row);
    }
    return tokens;
}

// Language-model loss: every position predicts the next token, so the (B, T, V)
// logits and (B, T) targets collapse to the plain (N, C) form.
Variable sequence_loss(nn::TransformerLM& model, const Tensor& inputs, const Tensor& targets) {
    const Variable logits = model.logits(inputs);
    return loss::cross_entropy(ops::reshape(logits, Shape({batch * context, vocab})),
                               targets.contiguous().reshape(Shape{batch * context}));
}

} // namespace

// The single most informative Transformer diagnostic: a model that cannot drive
// the loss to zero on one fixed tiny batch has a modelling bug, not a tuning
// problem. Everything downstream is meaningless until this passes.
TENSORA_TEST(the_model_overfits_a_single_tiny_batch) {
    Rng                 rng(4242);
    nn::TransformerLM   model(tiny_options(), rng);
    optim::AdamW        optimizer(model.parameters(), {.learning_rate = static_cast<Scalar>(0.01)});

    const Tensor inputs  = distinct_prefixes(rng);
    const Tensor targets = random_tokens(rng);

    Scalar value = 0;
    for (int step = 0; step < 600; ++step) {
        autograd::tape().clear();
        const Variable objective = sequence_loss(model, inputs, targets);

        optimizer.zero_grad();
        objective.backward();
        optim::clip_grad_norm(model.parameters(), 1);
        optimizer.step();

        value = objective.value().flat(0);
        if (value < static_cast<Scalar>(0.01)) {
            break;
        }
    }
    TT_CHECK(value < static_cast<Scalar>(0.01));
}

TENSORA_TEST(generation_is_deterministic_under_a_fixed_seed) {
    Rng               setup(9);
    nn::TransformerLM model(tiny_options(), setup);

    const std::vector<Index> prompt = {1, 2, 3};
    const nn::SamplingOptions options{.temperature = static_cast<Scalar>(0.8), .top_k = 3};

    Rng first(77);
    Rng second(77);
    TT_CHECK(nn::generate(model, prompt, 20, first, options) ==
             nn::generate(model, prompt, 20, second, options));

    Rng third(78);
    TT_CHECK(nn::generate(model, prompt, 20, third, options) !=
             nn::generate(model, prompt, 20, first, options));
}

TENSORA_TEST(generation_respects_the_context_window_and_the_top_k_cut) {
    Rng               rng(5);
    nn::TransformerLM model(tiny_options(), rng);

    // Longer than the context window: the model must crop rather than throw.
    const std::vector<Index> prompt(static_cast<std::size_t>(context) + 4, 0);
    const std::vector<Index> produced = nn::generate(model, prompt, 5, rng, {.top_k = 1});

    TT_CHECK_EQ(static_cast<Index>(produced.size()), static_cast<Index>(prompt.size()) + 5);
    for (const Index token : produced) {
        TT_CHECK(token >= 0 && token < vocab);
    }

    // Greedy sampling ignores the Rng, so two draws must agree exactly.
    Rng other(1234);
    TT_CHECK(nn::generate(model, prompt, 5, other, {.top_k = 1}) == produced);
}

TENSORA_TEST(generation_validates_its_arguments) {
    Rng               rng(3);
    nn::TransformerLM model(tiny_options(), rng);

    TT_REQUIRE_THROWS(nn::generate(model, {}, 1, rng), Error);
    TT_REQUIRE_THROWS(nn::generate(model, {0}, 1, rng, {.temperature = 0}), Error);
}
