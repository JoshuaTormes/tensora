#pragma once

#include "tensora/optim/optimizer.hpp"

namespace tensora::optim {

struct SgdOptions {
    Scalar learning_rate = static_cast<Scalar>(0.01);
    Scalar momentum      = 0;
    Scalar weight_decay  = 0;
};

class SGD final : public Optimizer {
public:
    explicit SGD(std::vector<Parameter*> parameters, SgdOptions options = {});

    void step() override;

private:
    SgdOptions          options_;
    std::vector<Tensor> velocity_;
};

} // namespace tensora::optim
