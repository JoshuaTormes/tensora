#pragma once

#include "tensora/nn/module.hpp"
#include "tensora/tensor/random.hpp"

namespace tensora::nn {

// Lookup table (vocab, dim). Token ids arrive as a Tensor of integral values
// rather than a Variable: an index has no gradient, only the row it selects has.
class Embedding final : public Module {
public:
    Embedding(Index vocab_size, Index dim, Rng& rng);

    Variable lookup(const Tensor& tokens);

    // Present so Embedding is a Module like any other; tokens carry no gradient,
    // so the Variable is read for its values only.
    Variable forward(const Variable& tokens) override { return lookup(tokens.value()); }

    Index vocab_size() const { return vocab_size_; }
    Index dim() const { return dim_; }

private:
    Parameter* table_ = nullptr;
    Index      vocab_size_;
    Index      dim_;
};

} // namespace tensora::nn
