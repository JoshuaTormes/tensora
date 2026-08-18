#pragma once

#include "tensora/nn/embedding.hpp"
#include "tensora/nn/transformer.hpp"

#include <vector>

namespace tensora::nn {

struct TransformerLMOptions {
    Index  vocab_size;
    Index  context;
    Index  model_dim = 128;
    Index  layers    = 4;
    Index  heads     = 4;
    Scalar dropout   = 0;
};

// Decoder-only stack: token embedding + learned positional embedding, N causal
// blocks, a final LayerNorm and a projection back to the vocabulary.
class TransformerLM final : public Module {
public:
    TransformerLM(TransformerLMOptions options, Rng& rng);

    // tokens (batch, seq) -> logits (batch, seq, vocab)
    Variable logits(const Tensor& tokens);

    Variable forward(const Variable& tokens) override { return logits(tokens.value()); }

    Index vocab_size() const { return options_.vocab_size; }
    Index context() const { return options_.context; }

private:
    Embedding*                     token_embedding_    = nullptr;
    Embedding*                     position_embedding_ = nullptr;
    Dropout*                       dropout_            = nullptr;
    std::vector<TransformerBlock*> blocks_;
    LayerNorm*                     norm_ = nullptr;
    Linear*                        head_ = nullptr;
    TransformerLMOptions           options_;
};

struct SamplingOptions {
    Scalar temperature = 1;
    // 0 disables the cut; otherwise only the k most likely tokens can be drawn.
    Index top_k = 0;
};

// Autoregressive continuation of prompt, cropped to the model's context window.
// Deterministic for a given Rng state, temperature and top_k.
std::vector<Index> generate(TransformerLM& model, std::vector<Index> prompt, Index new_tokens,
                            Rng& rng, SamplingOptions options = {});

} // namespace tensora::nn
