#pragma once

#include "tensora/nn/module.hpp"

namespace tensora::nn {

// Children are named by their position, so named_parameters() reads
// "0.weight", "1.0.bias", ... exactly like the structure that produced it.
class Sequential final : public Module {
public:
    Sequential() = default;

    template <typename... Layers>
    explicit Sequential(std::unique_ptr<Layers>... layers) {
        (push(std::move(layers)), ...);
    }

    template <typename M>
    M& push(std::unique_ptr<M> layer) {
        return register_module(std::to_string(size_++), std::move(layer));
    }

    template <typename M, typename... Args>
    M& emplace(Args&&... args) {
        return push(std::make_unique<M>(std::forward<Args>(args)...));
    }

    Variable forward(const Variable& input) override;

    std::size_t size() const { return size_; }

private:
    std::size_t size_ = 0;
};

} // namespace tensora::nn
