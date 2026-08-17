#include "tensora/nn/embedding.hpp"

#include "tensora/ops/indexing.hpp"
#include "tensora/tensor/factory.hpp"

namespace tensora::nn {

Embedding::Embedding(Index vocab_size, Index dim, Rng& rng)
    : vocab_size_(vocab_size), dim_(dim) {
    table_ = &register_parameter("weight", normal(Shape({vocab_size, dim}), 0,
                                                  static_cast<Scalar>(0.02), rng));
}

Variable Embedding::lookup(const Tensor& tokens) {
    return ops::gather(table_->variable(), tokens);
}

} // namespace tensora::nn
