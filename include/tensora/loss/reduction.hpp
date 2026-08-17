#pragma once

#include "tensora/autograd/variable.hpp"

namespace tensora::loss {

enum class Reduction { Mean, Sum };

Variable reduce(const Variable& elementwise, Reduction reduction);

} // namespace tensora::loss
