// XOR is the smallest problem a linear model provably cannot solve, so a network
// that drives its loss to zero has demonstrably learned a non-linear boundary.
// Optimisers arrive in a later phase; the update here is plain gradient descent,
// which is exactly enough to prove the forward -> backward -> update cycle.

#include "tensora/nn/activation.hpp"
#include "tensora/nn/linear.hpp"
#include "tensora/nn/sequential.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/elementwise.hpp"
#include "tensora/ops/reduce.hpp"
#include "tensora/tensor/factory.hpp"

#include <cstdio>

using namespace tensora;

namespace {

constexpr int    steps         = 4000;
constexpr Scalar learning_rate = static_cast<Scalar>(0.1);
constexpr Scalar target_loss   = static_cast<Scalar>(1e-3);

void descend(nn::Module& model, Scalar rate) {
    const autograd::NoGradGuard guard;
    for (nn::Parameter* parameter : model.parameters()) {
        const Tensor& gradient = parameter->grad();
        Tensor&       value    = parameter->value();
        for (Index i = 0; i < value.size(); ++i) {
            value.flat(i) -= rate * gradient.flat(i);
        }
    }
}

} // namespace

int main() {
    Rng rng(42);

    nn::Sequential model;
    model.emplace<nn::Linear>(2, 8, rng);
    model.emplace<nn::Tanh>();
    model.emplace<nn::Linear>(8, 1, rng);

    const Variable inputs  = Variable(from_data(Shape{4, 2}, {0, 0, 0, 1, 1, 0, 1, 1}));
    const Variable targets = Variable(from_data(Shape{4, 1}, {0, 1, 1, 0}));

    Scalar loss = 0;
    for (int step = 0; step < steps; ++step) {
        autograd::tape().clear();

        const Variable prediction = model.forward(inputs);
        const Variable objective  = ops::mean(ops::pow(ops::sub(prediction, targets), 2));

        objective.backward();
        descend(model, learning_rate);

        loss = objective.value().flat(0);
        if (loss < target_loss) {
            std::printf("converged at step %d with loss %.3e\n", step, static_cast<double>(loss));
            break;
        }
    }

    std::printf("final loss %.3e (tape nodes %zu, allocations %zu)\n", static_cast<double>(loss),
                autograd::tape().size(), autograd::tape().allocation_count());
    return loss < target_loss ? 0 : 1;
}
