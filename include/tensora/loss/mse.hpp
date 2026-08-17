#pragma once

#include "tensora/loss/reduction.hpp"

namespace tensora::loss {

Variable mse_loss(const Variable& prediction, const Variable& target,
                  Reduction reduction = Reduction::Mean);

class MSELoss {
public:
    explicit MSELoss(Reduction reduction = Reduction::Mean) : reduction_(reduction) {}

    Variable operator()(const Variable& prediction, const Variable& target) const {
        return mse_loss(prediction, target, reduction_);
    }

private:
    Reduction reduction_;
};

} // namespace tensora::loss
