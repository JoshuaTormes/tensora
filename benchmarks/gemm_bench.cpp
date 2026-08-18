#include "bench.hpp"

#include "tensora/backend/backend.hpp"
#include "tensora/backend/accelerate.hpp"
#include "tensora/backend/blocked.hpp"
#include "tensora/backend/reference.hpp"
#include "tensora/tensor/factory.hpp"
#include "tensora/tensor/random.hpp"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace tensora;

namespace {

// The reference backend is orders of magnitude slower; keeping it in the sweep
// is what makes the speedup claim a measurement instead of an extrapolation.
constexpr Index reference_limit = 1024;

std::vector<std::unique_ptr<backend::Backend>> backends() {
    std::vector<std::unique_ptr<backend::Backend>> all;
    all.push_back(std::make_unique<backend::ReferenceBackend>());
    all.push_back(std::make_unique<backend::BlockedBackend>(1));
    all.push_back(std::make_unique<backend::BlockedBackend>());
#if TENSORA_HAS_ACCELERATE
    all.push_back(std::make_unique<backend::AccelerateBackend>());
#endif
    return all;
}

std::string label(const backend::Backend& engine) {
    const auto* blocked = dynamic_cast<const backend::BlockedBackend*>(&engine);
    return blocked == nullptr ? engine.name()
                              : std::string(engine.name()) + " x" + std::to_string(blocked->threads());
}

void run(const backend::Backend& engine, Index size, Rng& rng) {
    const Tensor a = uniform(Shape({size, size}), -1, 1, rng);
    const Tensor b = uniform(Shape({size, size}), -1, 1, rng);
    Tensor       c = zeros(Shape({size, size}));

    const double flops = 2.0 * static_cast<double>(size) * static_cast<double>(size) *
                         static_cast<double>(size);
    const double seconds = bench::median_seconds([&] {
        engine.gemm(backend::Transpose::No, backend::Transpose::No, size, size, size, 1, a.data(),
                    size, b.data(), size, 0, c.data(), size);
    }, size >= 512 ? 3 : 5);

    bench::report(label(engine) + " gemm " + std::to_string(size) + "^3", seconds, flops);
}

} // namespace

int main() {
    Rng rng(7);
    for (const Index size : {Index{128}, Index{256}, Index{512}, Index{1024}}) {
        for (const std::unique_ptr<backend::Backend>& engine : backends()) {
            if (std::strcmp(engine->name(), "reference") == 0 && size > reference_limit) {
                continue;
            }
            run(*engine, size, rng);
        }
    }
    return 0;
}
