#pragma once

#include "tensora/loss/reduction.hpp"

namespace tensora::loss {

// Takes raw logits (N, C) and integer class targets (N). log_softmax happens
// inside a single node whose VJP is (softmax - onehot) / N: composing the two
// would recompute the softmax in the backward pass and lose the cancellation
// that keeps logits of +-100 finite.
Variable cross_entropy(const Variable& logits, const Tensor& targets,
                       Reduction reduction = Reduction::Mean);

class CrossEntropyLoss {
public:
    explicit CrossEntropyLoss(Reduction reduction = Reduction::Mean) : reduction_(reduction) {}

    Variable operator()(const Variable& logits, const Tensor& targets) const {
        return cross_entropy(logits, targets, reduction_);
    }

private:
    Reduction reduction_;
};

} // namespace tensora::loss
