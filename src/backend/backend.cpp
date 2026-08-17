#include "tensora/backend/backend.hpp"

#include "tensora/backend/reference.hpp"
#include "tensora/core/diagnostics.hpp"

namespace tensora::backend {

namespace {

std::unique_ptr<Backend>& slot() {
    static std::unique_ptr<Backend> active = std::make_unique<ReferenceBackend>();
    return active;
}

} // namespace

Backend& current() { return *slot(); }

void set(std::unique_ptr<Backend> backend) {
    if (backend == nullptr) {
        throw Error("backend::set requires a non-null backend");
    }
    slot() = std::move(backend);
}

} // namespace tensora::backend
