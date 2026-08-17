#include "tensora/tensor/print.hpp"

#include <algorithm>
#include <ostream>
#include <sstream>

namespace tensora {

std::string to_string(const Tensor& tensor, Index limit) {
    if (!tensor.defined()) {
        return "Tensor(undefined)";
    }

    std::ostringstream out;
    out.precision(6);
    out << "Tensor" << tensor.shape() << " [";

    const Index count = tensor.size();
    const Index shown = std::min(count, limit);
    for (Index i = 0; i < shown; ++i) {
        out << (i == 0 ? "" : ", ") << tensor.flat(i);
    }
    if (shown < count) {
        out << ", ... (" << count - shown << " more)";
    }
    out << "]";
    return out.str();
}

std::ostream& operator<<(std::ostream& out, const Tensor& tensor) { return out << to_string(tensor); }

} // namespace tensora
