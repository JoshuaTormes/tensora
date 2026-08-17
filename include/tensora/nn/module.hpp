#pragma once

#include "tensora/autograd/variable.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tensora::nn {

using autograd::NodeId;
using autograd::no_node;
using autograd::tape;
using autograd::Variable;

// A trainable tensor that outlives the graph built around it. The tape is
// cleared once per training step, so a Parameter re-attaches itself as a leaf
// whenever it notices a newer generation — callers never manage node ids.
class Parameter {
public:
    Parameter() = default;
    explicit Parameter(Tensor value) : value_(std::move(value)) {}

    const Tensor& value() const { return value_; }
    Tensor&       value() { return value_; }

    Variable variable() const;

    bool          has_grad() const;
    const Tensor& grad() const;
    Tensor&       grad();
    void          zero_grad();

private:
    void attach() const;

    Tensor              value_;
    mutable NodeId      node_       = no_node;
    mutable std::size_t generation_ = 0;
};

struct NamedParameter {
    std::string name;
    Parameter*  parameter;
};

// Base of every layer. Owning its parameters and children here is what makes
// recursive traversal, serialisation and optimiser wiring work for any future
// layer without that layer writing a line of bookkeeping.
class Module {
public:
    Module()          = default;
    virtual ~Module() = default;

    Module(const Module&)            = delete;
    Module& operator=(const Module&) = delete;

    virtual Variable forward(const Variable& input) = 0;

    Variable operator()(const Variable& input) { return forward(input); }

    std::vector<NamedParameter> named_parameters(const std::string& prefix = {});
    std::vector<Parameter*>     parameters();

    void zero_grad();

    void train(bool mode = true);
    void eval() { train(false); }
    bool training() const { return training_; }

protected:
    Parameter&           register_parameter(std::string name, Tensor value);
    std::vector<Module*> children();

    template <typename M>
    M& register_module(std::string name, std::unique_ptr<M> module) {
        M& reference = *module;
        adopt(std::move(name), std::unique_ptr<Module>(module.release()));
        return reference;
    }

private:
    void adopt(std::string name, std::unique_ptr<Module> module);

    std::vector<std::pair<std::string, std::unique_ptr<Parameter>>> parameters_;
    std::vector<std::pair<std::string, std::unique_ptr<Module>>>    children_;
    bool                                                            training_ = true;
};

} // namespace tensora::nn
