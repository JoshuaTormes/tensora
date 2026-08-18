#include "tensora/nn/language_model.hpp"

#include "tensora/ops/arith.hpp"
#include "tensora/ops/shape.hpp"
#include "tensora/tensor/factory.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tensora::nn {

namespace {

Tensor positions_up_to(Index length) {
    Tensor positions(Shape{length});
    for (Index i = 0; i < length; ++i) {
        positions.data()[i] = static_cast<Scalar>(i);
    }
    return positions;
}

} // namespace

TransformerLM::TransformerLM(TransformerLMOptions options, Rng& rng) : options_(options) {
    token_embedding_ = &register_module(
        "tokens", std::make_unique<Embedding>(options.vocab_size, options.model_dim, rng));
    position_embedding_ = &register_module(
        "positions", std::make_unique<Embedding>(options.context, options.model_dim, rng));
    dropout_ = &register_module("dropout", std::make_unique<Dropout>(options.dropout, rng));

    blocks_.reserve(static_cast<std::size_t>(options.layers));
    for (Index layer = 0; layer < options.layers; ++layer) {
        blocks_.push_back(&register_module(
            "block" + std::to_string(layer),
            std::make_unique<TransformerBlock>(
                options.model_dim, rng,
                TransformerBlockOptions{.heads   = options.heads,
                                        .dropout = options.dropout,
                                        .causal  = true})));
    }
    norm_ = &register_module("norm", std::make_unique<LayerNorm>(options.model_dim));
    head_ = &register_module(
        "head", std::make_unique<Linear>(options.model_dim, options.vocab_size, rng, false));
}

Variable TransformerLM::logits(const Tensor& tokens) {
    if (tokens.rank() != 2) {
        throw ShapeError("TransformerLM expects tokens (batch, seq), got " +
                         tokens.shape().to_string());
    }
    const Index length = tokens.extent(1);
    if (length > options_.context) {
        throw ShapeError("sequence of " + std::to_string(length) + " exceeds the context window " +
                         std::to_string(options_.context));
    }

    // Positions broadcast over the batch: one (seq, dim) table serves every row.
    Variable state = dropout_->forward(ops::add(token_embedding_->lookup(tokens),
                                                position_embedding_->lookup(positions_up_to(length))));
    for (TransformerBlock* block : blocks_) {
        state = block->forward(state);
    }
    return head_->forward(norm_->forward(state));
}

std::vector<Index> generate(TransformerLM& model, std::vector<Index> prompt, Index new_tokens,
                            Rng& rng, SamplingOptions options) {
    if (options.temperature <= 0) {
        throw Error("sampling temperature must be positive");
    }
    if (prompt.empty()) {
        throw Error("generation needs at least one prompt token");
    }

    const autograd::NoGradGuard guard;
    const Index                 vocab = model.vocab_size();
    const Index limit = options.top_k > 0 ? std::min(options.top_k, vocab) : vocab;

    std::vector<Index> ranked(static_cast<std::size_t>(vocab));
    std::vector<Scalar> probabilities(static_cast<std::size_t>(vocab));

    for (Index step = 0; step < new_tokens; ++step) {
        const auto used  = std::min(static_cast<Index>(prompt.size()), model.context());
        const auto first = prompt.end() - used;

        Tensor window(Shape({1, used}));
        for (Index i = 0; i < used; ++i) {
            window.data()[i] = static_cast<Scalar>(first[i]);
        }

        autograd::tape().clear();
        const Tensor scores = model.logits(window).value().contiguous();
        const Scalar* last  = scores.data() + (used - 1) * vocab;

        std::iota(ranked.begin(), ranked.end(), Index{0});
        std::partial_sort(ranked.begin(), ranked.begin() + limit, ranked.end(),
                          [last](Index a, Index b) { return last[a] > last[b]; });

        const Scalar peak = last[ranked[0]];
        Scalar       total = 0;
        for (Index i = 0; i < limit; ++i) {
            const Scalar weight = std::exp((last[ranked[static_cast<std::size_t>(i)]] - peak) /
                                           options.temperature);
            probabilities[static_cast<std::size_t>(i)] = weight;
            total += weight;
        }

        Scalar threshold = rng.uniform(0, 1) * total;
        Index  chosen    = ranked[0];
        for (Index i = 0; i < limit; ++i) {
            threshold -= probabilities[static_cast<std::size_t>(i)];
            if (threshold <= 0) {
                chosen = ranked[static_cast<std::size_t>(i)];
                break;
            }
        }
        prompt.push_back(chosen);
    }
    return prompt;
}

} // namespace tensora::nn
