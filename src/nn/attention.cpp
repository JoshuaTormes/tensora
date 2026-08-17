#include "tensora/nn/attention.hpp"

#include "tensora/ops/activation.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/ops/shape.hpp"

#include <cmath>

namespace tensora::nn {

namespace {

Shape split_heads_shape(const Shape& shape, Index heads, Index head_dim) {
    return {shape[0], shape[1], heads, head_dim};
}

// (batch, seq, heads, head_dim) -> (batch, heads, seq, head_dim)
Variable to_head_major(const Variable& x) { return ops::permute(x, Dims{0, 2, 1, 3}); }

} // namespace

Attended scaled_dot_product_attention(const Variable& q, const Variable& k, const Variable& v,
                                      const Tensor* mask) {
    const Shape& shape = q.shape();
    if (shape.rank() < 2) {
        throw ShapeError("attention needs at least (seq, d_head), got " + shape.to_string());
    }
    const Scalar scale = 1 / std::sqrt(static_cast<Scalar>(shape[shape.rank() - 1]));

    Variable scores = ops::mul_scalar(
        ops::matmul(q, ops::transpose(k, k.shape().rank() - 2, k.shape().rank() - 1)), scale);
    if (mask != nullptr) {
        scores = ops::add(scores, Variable(*mask));
    }

    Variable weights = ops::softmax(scores);
    return {ops::matmul(weights, v), std::move(weights)};
}

Tensor causal_mask(Index length) {
    Tensor mask(Shape({length, length}));
    for (Index row = 0; row < length; ++row) {
        for (Index col = 0; col < length; ++col) {
            mask.data()[row * length + col] = col <= row ? 0 : mask_fill;
        }
    }
    return mask;
}

MultiHeadAttention::MultiHeadAttention(Index model_dim, Index heads, Rng& rng, bool causal)
    : model_dim_(model_dim), heads_(heads), causal_(causal) {
    if (heads <= 0 || model_dim % heads != 0) {
        throw ShapeError("model_dim " + std::to_string(model_dim) + " is not divisible into " +
                         std::to_string(heads) + " heads");
    }
    query_  = &register_module("query", std::make_unique<Linear>(model_dim, model_dim, rng));
    key_    = &register_module("key", std::make_unique<Linear>(model_dim, model_dim, rng));
    value_  = &register_module("value", std::make_unique<Linear>(model_dim, model_dim, rng));
    output_ = &register_module("output", std::make_unique<Linear>(model_dim, model_dim, rng));
}

Attended MultiHeadAttention::attend(const Variable& input) {
    const Shape& shape = input.shape();
    if (shape.rank() != 3 || shape[2] != model_dim_) {
        throw ShapeError("MultiHeadAttention expects (batch, seq, " + std::to_string(model_dim_) +
                         "), got " + shape.to_string());
    }
    const Shape heads = split_heads_shape(shape, heads_, head_dim());

    const Variable q = to_head_major(ops::reshape(query_->forward(input), heads));
    const Variable k = to_head_major(ops::reshape(key_->forward(input), heads));
    const Variable v = to_head_major(ops::reshape(value_->forward(input), heads));

    const Tensor   mask     = causal_ ? causal_mask(shape[1]) : Tensor();
    const Attended attended = scaled_dot_product_attention(q, k, v, causal_ ? &mask : nullptr);

    const Variable merged = ops::reshape(ops::permute(attended.output, Dims{0, 2, 1, 3}), shape);
    return {output_->forward(merged), attended.weights};
}

Variable MultiHeadAttention::forward(const Variable& input) { return attend(input).output; }

} // namespace tensora::nn
