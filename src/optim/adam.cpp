#include "tensora/optim/adam.hpp"

#include <cmath>

namespace tensora::optim {

Adam::Adam(std::vector<Parameter*> parameters, AdamOptions options)
    : Adam(std::move(parameters), options, false) {}

Adam::Adam(std::vector<Parameter*> parameters, AdamOptions options, bool decoupled_weight_decay)
    : Optimizer(std::move(parameters), options.learning_rate), options_(options),
      decoupled_(decoupled_weight_decay) {}

void Adam::step() {
    ++step_;
    const auto   t             = static_cast<Scalar>(step_);
    const Scalar beta1         = options_.beta1;
    const Scalar beta2         = options_.beta2;
    const Scalar epsilon       = options_.epsilon;
    const Scalar weight_decay  = options_.weight_decay;
    const Scalar rate          = learning_rate_;
    const Scalar first_scale   = Scalar{1} / (Scalar{1} - std::pow(beta1, t));
    const Scalar second_scale  = Scalar{1} / (Scalar{1} - std::pow(beta2, t));

    for_each_gradient([&](std::size_t index, Tensor& value, const Tensor& gradient) {
        Tensor& first  = state_of(first_moment_, index, value.shape());
        Tensor& second = state_of(second_moment_, index, value.shape());

        for (Index i = 0; i < value.size(); ++i) {
            Scalar g = gradient.flat(i);
            if (weight_decay != 0 && !decoupled_) {
                g += weight_decay * value.flat(i);
            }

            first.flat(i)  = beta1 * first.flat(i) + (Scalar{1} - beta1) * g;
            second.flat(i) = beta2 * second.flat(i) + (Scalar{1} - beta2) * g * g;

            const Scalar corrected_first  = first.flat(i) * first_scale;
            const Scalar corrected_second = second.flat(i) * second_scale;

            if (weight_decay != 0 && decoupled_) {
                value.flat(i) -= rate * weight_decay * value.flat(i);
            }
            value.flat(i) -= rate * corrected_first / (std::sqrt(corrected_second) + epsilon);
        }
    });
}

} // namespace tensora::optim
