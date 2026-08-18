#include "tensora_test.hpp"

#include "tensora/backend/accelerate.hpp"
#include "tensora/backend/reference.hpp"
#include "tensora/tensor/random.hpp"

#include <vector>

using namespace tensora;
using namespace tensora::backend;

#if TENSORA_HAS_ACCELERATE

namespace {

const ReferenceBackend reference;
const AccelerateBackend accelerate;

std::vector<Scalar> random_matrix(Index count, Rng& rng) {
    std::vector<Scalar> values(static_cast<std::size_t>(count));
    for (Scalar& value : values) {
        value = rng.uniform(-1, 1);
    }
    return values;
}

} // namespace

TENSORA_TEST(accelerate_gemm_agrees_with_the_reference_in_every_transposition) {
    constexpr Index m = 23;
    constexpr Index n = 31;
    constexpr Index k = 17;

    Rng rng(17);
    for (const Transpose ta : {Transpose::No, Transpose::Yes}) {
        for (const Transpose tb : {Transpose::No, Transpose::Yes}) {
            const Index lda = ta == Transpose::Yes ? m : k;
            const Index ldb = tb == Transpose::Yes ? k : n;

            const std::vector<Scalar> a = random_matrix(m * k, rng);
            const std::vector<Scalar> b = random_matrix(k * n, rng);
            std::vector<Scalar>       expected = random_matrix(m * n, rng);
            std::vector<Scalar>       actual   = expected;

            reference.gemm(ta, tb, m, n, k, 2, a.data(), lda, b.data(), ldb,
                           static_cast<Scalar>(0.5), expected.data(), n);
            accelerate.gemm(ta, tb, m, n, k, 2, a.data(), lda, b.data(), ldb,
                            static_cast<Scalar>(0.5), actual.data(), n);

            for (std::size_t i = 0; i < expected.size(); ++i) {
                TT_CHECK_NEAR(actual[i], expected[i], 1e-4);
            }
        }
    }
}

TENSORA_TEST(accelerate_axpy_and_scal_match_the_reference) {
    Rng                       rng(19);
    const std::vector<Scalar> x        = random_matrix(64, rng);
    std::vector<Scalar>       expected = random_matrix(64, rng);
    std::vector<Scalar>       actual   = expected;

    reference.axpy(64, static_cast<Scalar>(0.25), x.data(), expected.data());
    accelerate.axpy(64, static_cast<Scalar>(0.25), x.data(), actual.data());

    reference.scal(64, static_cast<Scalar>(3), expected.data());
    accelerate.scal(64, static_cast<Scalar>(3), actual.data());

    for (std::size_t i = 0; i < expected.size(); ++i) {
        TT_CHECK_NEAR(actual[i], expected[i], 1e-5);
    }
}

#else

TENSORA_TEST(accelerate_is_not_part_of_this_build) { TT_CHECK(true); }

#endif
