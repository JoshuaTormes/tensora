#pragma once

#include "tensora/nn/linear.hpp"

namespace tensora::nn {

// Large but finite: -inf would make softmax produce 0 * inf = NaN on a row that
// is masked out entirely.
inline constexpr Scalar mask_fill = static_cast<Scalar>(-1e9);

struct Attended {
    Variable output;
    Variable weights;
};

// q, k, v are (..., seq, d_head). The mask, when given, is added to the scores
// before the softmax and broadcasts against their trailing (seq, seq).
Attended scaled_dot_product_attention(const Variable& q, const Variable& k, const Variable& v,
                                      const Tensor* mask = nullptr);

// Zero on and below the diagonal, mask_fill above it: position t may attend to
// everything up to t and nothing after.
Tensor causal_mask(Index length);

// Self-attention over (batch, seq, model_dim). Heads are a reshape plus a
// permute, so a single batched matmul serves all of them at once.
class MultiHeadAttention final : public Module {
public:
    MultiHeadAttention(Index model_dim, Index heads, Rng& rng, bool causal = false);

    Variable forward(const Variable& input) override;

    // Same forward, with the attention weights exposed for inspection.
    Attended attend(const Variable& input);

    Index model_dim() const { return model_dim_; }
    Index heads() const { return heads_; }
    Index head_dim() const { return model_dim_ / heads_; }

private:
    Linear* query_  = nullptr;
    Linear* key_    = nullptr;
    Linear* value_  = nullptr;
    Linear* output_ = nullptr;
    Index   model_dim_;
    Index   heads_;
    bool    causal_;
};

} // namespace tensora::nn
