#include "tensora_test.hpp"

#include "tensora/nn/activation.hpp"
#include "tensora/nn/linear.hpp"
#include "tensora/nn/sequential.hpp"
#include "tensora/ops/reduce.hpp"

#include <algorithm>
#include <set>

using namespace tensora;
using namespace tensora::nn;

namespace {

Rng& generator() {
    static Rng rng(7);
    return rng;
}

std::unique_ptr<Sequential> two_layer_mlp() {
    auto inner = std::make_unique<Sequential>();
    inner->emplace<Linear>(3, 4, generator());
    inner->emplace<ReLU>();

    auto outer = std::make_unique<Sequential>();
    outer->push(std::move(inner));
    outer->emplace<Linear>(4, 2, generator(), false);
    return outer;
}

std::vector<std::string> names_of(Module& module) {
    std::vector<std::string> names;
    for (const NamedParameter& named : module.named_parameters()) {
        names.push_back(named.name);
    }
    return names;
}

} // namespace

TENSORA_TEST(named_parameters_are_hierarchical_unique_and_complete) {
    autograd::tape().clear();

    const std::unique_ptr<Sequential> model = two_layer_mlp();
    const std::vector<std::string>    names = names_of(*model);

    const std::vector<std::string> expected{"0.0.weight", "0.0.bias", "1.weight"};
    TT_CHECK_EQ(names.size(), expected.size());
    for (const std::string& name : expected) {
        TT_CHECK(std::find(names.begin(), names.end(), name) != names.end());
    }
    TT_CHECK_EQ(std::set<std::string>(names.begin(), names.end()).size(), names.size());
}

TENSORA_TEST(parameters_reattach_after_the_tape_is_cleared) {
    const std::unique_ptr<Sequential> model = two_layer_mlp();
    const Tensor                      input = uniform(Shape{2, 3}, -1, 1, generator());

    for (int step = 0; step < 3; ++step) {
        autograd::tape().clear();
        ops::sum(model->forward(Variable(input))).backward();
        for (Parameter* parameter : model->parameters()) {
            TT_REQUIRE(parameter->has_grad());
        }
    }
}

TENSORA_TEST(zero_grad_clears_every_gradient_in_the_tree) {
    autograd::tape().clear();

    const std::unique_ptr<Sequential> model = two_layer_mlp();
    const Tensor                      input = uniform(Shape{2, 3}, -1, 1, generator());

    ops::sum(model->forward(Variable(input))).backward();
    model->zero_grad();
    for (Parameter* parameter : model->parameters()) {
        TT_CHECK(!parameter->has_grad());
    }
}

TENSORA_TEST(train_and_eval_propagate_through_children) {
    const std::unique_ptr<Sequential> model = two_layer_mlp();

    model->eval();
    TT_CHECK(!model->training());
    model->train();
    TT_CHECK(model->training());
}

TENSORA_TEST(a_parameter_without_a_gradient_reports_it_instead_of_lying) {
    autograd::tape().clear();

    Linear layer(2, 2, generator());
    TT_REQUIRE_THROWS(layer.weight().grad(), Error);
}
