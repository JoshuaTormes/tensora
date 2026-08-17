#include "tensora/nn/sequential.hpp"

namespace tensora::nn {

Variable Sequential::forward(const Variable& input) {
    Variable value = input;
    for (Module* layer : children()) {
        value = layer->forward(value);
    }
    return value;
}

} // namespace tensora::nn
