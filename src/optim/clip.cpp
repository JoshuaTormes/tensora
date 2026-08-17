#include "tensora/optim/clip.hpp"

#include <cmath>

namespace tensora::optim {

Scalar clip_grad_norm(std::span<Parameter* const> parameters, Scalar max_norm) {
    if (max_norm <= 0) {
        throw Error("clip_grad_norm needs a positive max_norm");
    }

    Scalar total = 0;
    for (const Parameter* parameter : parameters) {
        if (!parameter->has_grad()) {
            continue;
        }
        const Tensor& gradient = parameter->grad();
        for (Index i = 0; i < gradient.size(); ++i) {
            total += gradient.flat(i) * gradient.flat(i);
        }
    }

    const Scalar norm = std::sqrt(total);
    if (norm <= max_norm) {
        return norm;
    }

    const Scalar factor = max_norm / norm;
    for (Parameter* parameter : parameters) {
        if (!parameter->has_grad()) {
            continue;
        }
        Tensor& gradient = parameter->grad();
        for (Index i = 0; i < gradient.size(); ++i) {
            gradient.flat(i) *= factor;
        }
    }
    return norm;
}

} // namespace tensora::optim
