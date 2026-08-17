#include "tensora/loss/reduction.hpp"

#include "tensora/ops/reduce.hpp"

namespace tensora::loss {

Variable reduce(const Variable& elementwise, Reduction reduction) {
    return reduction == Reduction::Mean ? ops::mean(elementwise) : ops::sum(elementwise);
}

} // namespace tensora::loss
