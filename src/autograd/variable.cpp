#include "tensora/autograd/variable.hpp"

namespace tensora::autograd {

Variable Variable::parameter(Tensor value) {
    const Shape shape = value.shape();
    return Variable(std::move(value), tape().leaf(shape));
}

} // namespace tensora::autograd
