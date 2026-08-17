#pragma once

#include "tensora/tensor/tensor.hpp"

namespace tensora::data {

// One example, without a batch axis: the DataLoader is what adds it.
struct Sample {
    Tensor input;
    Tensor target;
};

struct Batch {
    Tensor inputs;
    Tensor targets;
};

// The single hook a new data source has to implement.
class Dataset {
public:
    virtual ~Dataset() = default;

    virtual Index  size() const     = 0;
    virtual Sample get(Index index) const = 0;
};

// Datasets that already live in memory as two stacked tensors, which covers
// every source that is read once and then iterated many times.
class TensorDataset final : public Dataset {
public:
    TensorDataset(Tensor inputs, Tensor targets);

    Index  size() const override { return inputs_.extent(0); }
    Sample get(Index index) const override;

    const Tensor& inputs() const { return inputs_; }
    const Tensor& targets() const { return targets_; }

private:
    Tensor inputs_;
    Tensor targets_;
};

} // namespace tensora::data
