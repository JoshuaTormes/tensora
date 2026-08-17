#include "tensora/nn/module.hpp"

#include <utility>

namespace tensora::nn {

void Parameter::attach() const {
    const std::size_t current = tape().generation();
    if (generation_ != current || node_ == no_node) {
        node_       = tape().leaf(value_.shape());
        generation_ = current;
    }
}

Variable Parameter::variable() const {
    attach();
    return Variable(value_, node_);
}

bool Parameter::has_grad() const {
    return generation_ == tape().generation() && tape().has_gradient(node_);
}

const Tensor& Parameter::grad() const {
    if (!has_grad()) {
        throw Error("parameter has no gradient in the current tape generation");
    }
    return tape().gradient(node_);
}

Tensor& Parameter::grad() {
    return const_cast<Tensor&>(std::as_const(*this).grad());
}

void Parameter::zero_grad() {
    if (generation_ == tape().generation()) {
        tape().reset_gradient(node_);
    }
}

Parameter& Module::register_parameter(std::string name, Tensor value) {
    parameters_.emplace_back(std::move(name), std::make_unique<Parameter>(std::move(value)));
    return *parameters_.back().second;
}

std::vector<Module*> Module::children() {
    std::vector<Module*> result;
    result.reserve(children_.size());
    for (auto& [name, child] : children_) {
        result.push_back(child.get());
    }
    return result;
}

void Module::adopt(std::string name, std::unique_ptr<Module> module) {
    children_.emplace_back(std::move(name), std::move(module));
}

std::vector<NamedParameter> Module::named_parameters(const std::string& prefix) {
    std::vector<NamedParameter> result;
    for (auto& [name, parameter] : parameters_) {
        result.push_back({prefix + name, parameter.get()});
    }
    for (auto& [name, child] : children_) {
        for (NamedParameter& named : child->named_parameters(prefix + name + ".")) {
            result.push_back(std::move(named));
        }
    }
    return result;
}

std::vector<Parameter*> Module::parameters() {
    std::vector<Parameter*> result;
    for (const NamedParameter& named : named_parameters()) {
        result.push_back(named.parameter);
    }
    return result;
}

void Module::zero_grad() {
    for (Parameter* parameter : parameters()) {
        parameter->zero_grad();
    }
}

void Module::train(bool mode) {
    training_ = mode;
    for (auto& [name, child] : children_) {
        child->train(mode);
    }
}

} // namespace tensora::nn
