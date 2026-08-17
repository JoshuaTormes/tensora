#pragma once

#include "tensora/autograd/variable.hpp"
#include "tensora/nn/module.hpp"
#include "tensora/tensor/factory.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tensora::test {

using autograd::Variable;

#if TENSORA_DOUBLE_PRECISION
inline constexpr Scalar gradcheck_step      = static_cast<Scalar>(1e-5);
inline constexpr double gradcheck_tolerance = 1e-6;
#else
inline constexpr Scalar gradcheck_step      = static_cast<Scalar>(1e-2);
inline constexpr double gradcheck_tolerance = 1e-2;
#endif

namespace detail {

template <typename Fn>
Scalar project(Fn& fn, const std::vector<Tensor>& inputs, const Tensor& probe) {
    autograd::NoGradGuard guard;

    std::vector<Variable> vars;
    vars.reserve(inputs.size());
    for (const Tensor& input : inputs) {
        vars.emplace_back(input);
    }

    const Variable out   = fn(vars);
    Scalar         total = 0;
    for (Index i = 0; i < out.size(); ++i) {
        total += out.value().flat(i) * probe.flat(i);
    }
    return total;
}

} // namespace detail

// Compares each analytic gradient against a central difference of the same
// scalar function. Projecting the output onto a fixed random probe reduces the
// whole Jacobian to one backward pass instead of one per output element.
template <typename Fn>
Scalar gradcheck(Fn fn, std::vector<Tensor> inputs, Rng& rng) {
    autograd::Tape& tape = autograd::tape();
    tape.clear();

    std::vector<Variable> vars;
    vars.reserve(inputs.size());
    for (const Tensor& input : inputs) {
        vars.push_back(Variable::parameter(input));
    }

    const Variable out   = fn(vars);
    const Tensor   probe = normal(out.shape(), 0, 1, rng);
    tape.backward(out.node(), probe);

    std::vector<Tensor> analytic;
    analytic.reserve(vars.size());
    for (const Variable& var : vars) {
        analytic.push_back(var.grad().clone());
    }

    Scalar worst = 0;
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        for (Index i = 0; i < inputs[k].size(); ++i) {
            const Scalar original = inputs[k].flat(i);

            inputs[k].flat(i)   = original + gradcheck_step;
            const Scalar plus   = detail::project(fn, inputs, probe);
            inputs[k].flat(i)   = original - gradcheck_step;
            const Scalar minus  = detail::project(fn, inputs, probe);
            inputs[k].flat(i)   = original;

            const Scalar numeric = (plus - minus) / (2 * gradcheck_step);
            const Scalar exact   = analytic[k].flat(i);
            const Scalar scale =
                std::max({std::abs(exact), std::abs(numeric), static_cast<Scalar>(1)});
            worst = std::max(worst, std::abs(exact - numeric) / scale);
        }
    }
    return worst;
}

// Same central-difference comparison, but the unknowns are a module's own
// parameters: what gets checked is the layer as a whole, not the ops it calls.
template <typename Loss>
Scalar gradcheck_parameters(const std::vector<nn::Parameter*>& parameters, Loss loss) {
    autograd::tape().clear();
    loss().backward();

    std::vector<Tensor> analytic;
    analytic.reserve(parameters.size());
    for (const nn::Parameter* parameter : parameters) {
        analytic.push_back(parameter->grad().clone());
    }

    const auto evaluate = [&loss] {
        const autograd::NoGradGuard guard;
        return loss().value().flat(0);
    };

    Scalar worst = 0;
    for (std::size_t k = 0; k < parameters.size(); ++k) {
        Tensor& value = parameters[k]->value();
        for (Index i = 0; i < value.size(); ++i) {
            const Scalar original = value.flat(i);

            value.flat(i)      = original + gradcheck_step;
            const Scalar plus  = evaluate();
            value.flat(i)      = original - gradcheck_step;
            const Scalar minus = evaluate();
            value.flat(i)      = original;

            const Scalar numeric = (plus - minus) / (2 * gradcheck_step);
            const Scalar exact   = analytic[k].flat(i);
            const Scalar scale =
                std::max({std::abs(exact), std::abs(numeric), static_cast<Scalar>(1)});
            worst = std::max(worst, std::abs(exact - numeric) / scale);
        }
    }
    return worst;
}

} // namespace tensora::test
