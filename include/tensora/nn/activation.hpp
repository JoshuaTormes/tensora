#pragma once

#include "tensora/nn/module.hpp"

namespace tensora::nn {

// Stateless wrappers so activations can sit inside Sequential like any layer.
#define TENSORA_ACTIVATION_MODULE(Name)                                                            \
    class Name final : public Module {                                                             \
    public:                                                                                        \
        Variable forward(const Variable& input) override;                                          \
    }

TENSORA_ACTIVATION_MODULE(ReLU);
TENSORA_ACTIVATION_MODULE(GELU);
TENSORA_ACTIVATION_MODULE(Sigmoid);
TENSORA_ACTIVATION_MODULE(Tanh);

#undef TENSORA_ACTIVATION_MODULE

} // namespace tensora::nn
