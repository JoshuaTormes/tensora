#include "tensora/optim/sgd.hpp"

namespace tensora::optim {

SGD::SGD(std::vector<Parameter*> parameters, SgdOptions options)
    : Optimizer(std::move(parameters), options.learning_rate), options_(options) {}

void SGD::step() {
    const Scalar momentum     = options_.momentum;
    const Scalar weight_decay = options_.weight_decay;
    const Scalar rate         = learning_rate_;

    for_each_gradient([&](std::size_t index, Tensor& value, const Tensor& gradient) {
        Tensor* velocity =
            momentum == 0 ? nullptr : &state_of(velocity_, index, value.shape());

        for (Index i = 0; i < value.size(); ++i) {
            Scalar direction = gradient.flat(i) + weight_decay * value.flat(i);
            if (velocity != nullptr) {
                velocity->flat(i) = momentum * velocity->flat(i) + direction;
                direction         = velocity->flat(i);
            }
            value.flat(i) -= rate * direction;
        }
    });
}

} // namespace tensora::optim
