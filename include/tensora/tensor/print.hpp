#pragma once

#include "tensora/tensor/tensor.hpp"

#include <iosfwd>
#include <string>

namespace tensora {

inline constexpr Index print_limit = 64;

std::string to_string(const Tensor& tensor, Index limit = print_limit);

std::ostream& operator<<(std::ostream& out, const Tensor& tensor);

} // namespace tensora
