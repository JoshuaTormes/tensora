#include "tensora/loss/mse.hpp"

#include "tensora/ops/arith.hpp"
#include "tensora/ops/elementwise.hpp"

namespace tensora::loss {

Variable mse_loss(const Variable& prediction, const Variable& target, Reduction reduction) {
    return reduce(ops::pow(ops::sub(prediction, target), 2), reduction);
}

} // namespace tensora::loss
