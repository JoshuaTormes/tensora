#include "tensora/backend/backend.hpp"

#include "tensora/backend/accelerate.hpp"
#include "tensora/backend/blocked.hpp"
#include "tensora/backend/reference.hpp"
#include "tensora/core/diagnostics.hpp"

namespace tensora::backend {

namespace {

// The fastest kernel the build has: the reference implementation exists to be
// the oracle in tests, not to be what a user accidentally trains on.
std::unique_ptr<Backend> make_default() {
#if TENSORA_HAS_ACCELERATE
    return std::make_unique<AccelerateBackend>();
#else
    return std::make_unique<BlockedBackend>();
#endif
}

std::unique_ptr<Backend>& slot() {
    static std::unique_ptr<Backend> active = make_default();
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
