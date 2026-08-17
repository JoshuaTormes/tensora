#include "tensora/nn/transformer.hpp"

#include "tensora/nn/activation.hpp"
#include "tensora/ops/arith.hpp"

namespace tensora::nn {

TransformerBlock::TransformerBlock(Index model_dim, Rng& rng, TransformerBlockOptions options)
    : model_dim_(model_dim) {
    const Index hidden = options.hidden_dim > 0 ? options.hidden_dim : 4 * model_dim;

    norm1_     = &register_module("norm1", std::make_unique<LayerNorm>(model_dim));
    attention_ = &register_module(
        "attention", std::make_unique<MultiHeadAttention>(model_dim, options.heads, rng,
                                                          options.causal));
    norm2_ = &register_module("norm2", std::make_unique<LayerNorm>(model_dim));

    auto mlp = std::make_unique<Sequential>();
    mlp->emplace<Linear>(model_dim, hidden, rng);
    mlp->emplace<GELU>();
    mlp->emplace<Linear>(hidden, model_dim, rng);
    mlp_ = &register_module("mlp", std::move(mlp));

    residual_ = &register_module("dropout", std::make_unique<Dropout>(options.dropout, rng));
}

Variable TransformerBlock::forward(const Variable& input) {
    const Variable attended =
        ops::add(input, residual_->forward(attention_->forward(norm1_->forward(input))));
    return ops::add(attended, residual_->forward(mlp_->forward(norm2_->forward(attended))));
}

} // namespace tensora::nn
