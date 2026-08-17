#pragma once

#include "tensora/tensor/random.hpp"
#include "tensora/tensor/tensor.hpp"

namespace tensora {

// Weight matrices are stored (in_features, out_features), so fan-in is the
// second-to-last extent and fan-out the last.
struct Fan {
    Index in;
    Index out;
};

Fan fan_of(const Shape& shape);

// Variance 2/(fan_in + fan_out) — keeps forward activations and backward
// gradients at comparable scale through a stack of linear layers.
void xavier_uniform(Tensor& weight, Rng& rng);
void xavier_normal(Tensor& weight, Rng& rng);

// Variance 2/fan_in — the factor 2 compensates for ReLU zeroing half the input.
void kaiming_uniform(Tensor& weight, Rng& rng);
void kaiming_normal(Tensor& weight, Rng& rng);

} // namespace tensora
