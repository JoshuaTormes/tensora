#pragma once

#include "tensora/nn/attention.hpp"
#include "tensora/nn/dropout.hpp"
#include "tensora/nn/layer_norm.hpp"
#include "tensora/nn/sequential.hpp"

namespace tensora::nn {

struct TransformerBlockOptions {
    Index  heads       = 4;
    Index  hidden_dim  = 0; // 0 selects the usual 4 * model_dim
    Scalar dropout     = 0;
    bool   causal      = true;
};

// Pre-LN: x + attn(ln1(x)), then x + mlp(ln2(x)). Normalising before each
// sublayer keeps the residual path an identity, which is what lets a deep stack
// train without the aggressive warmup post-LN needs.
class TransformerBlock final : public Module {
public:
    TransformerBlock(Index model_dim, Rng& rng, TransformerBlockOptions options = {});

    Variable forward(const Variable& input) override;

    Index model_dim() const { return model_dim_; }

private:
    LayerNorm*           norm1_     = nullptr;
    MultiHeadAttention*  attention_ = nullptr;
    LayerNorm*           norm2_     = nullptr;
    Sequential*          mlp_       = nullptr;
    Dropout*             residual_  = nullptr;
    Index                model_dim_;
};

} // namespace tensora::nn
