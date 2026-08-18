#include "tensora_test.hpp"

#include "tensora/backend/blocked.hpp"
#include "tensora/backend/reference.hpp"
#include "tensora/tensor/random.hpp"

#include <vector>

using namespace tensora;
using namespace tensora::backend;

namespace {

const ReferenceBackend reference;

struct Problem {
    Index m;
    Index n;
    Index k;
};

// Sizes that are deliberately not multiples of the 8x8 micro-tile or of the
// cache blocks: partial tiles are where a hand-written kernel breaks.
const std::vector<Problem> problems = {{1, 1, 1},    {8, 8, 8},     {7, 5, 3},   {17, 19, 23},
                                       {64, 64, 64}, {65, 63, 129}, {200, 3, 300}, {1, 257, 511}};

std::vector<Scalar> random_matrix(Index rows, Index cols, Rng& rng) {
    std::vector<Scalar> values(static_cast<std::size_t>(rows * cols));
    for (Scalar& value : values) {
        value = rng.uniform(-1, 1);
    }
    return values;
}

// Runs one problem through both backends and returns the worst disagreement.
Scalar mismatch(const Backend& engine, const Problem& problem, Transpose ta, Transpose tb,
                Scalar alpha, Scalar beta, Rng& rng) {
    const bool  transposed_a = ta == Transpose::Yes;
    const bool  transposed_b = tb == Transpose::Yes;
    const Index lda          = transposed_a ? problem.m : problem.k;
    const Index ldb          = transposed_b ? problem.k : problem.n;

    const std::vector<Scalar> a =
        random_matrix(transposed_a ? problem.k : problem.m, lda, rng);
    const std::vector<Scalar> b =
        random_matrix(transposed_b ? problem.n : problem.k, ldb, rng);
    const std::vector<Scalar> c0 = random_matrix(problem.m, problem.n, rng);

    std::vector<Scalar> expected = c0;
    std::vector<Scalar> actual   = c0;
    reference.gemm(ta, tb, problem.m, problem.n, problem.k, alpha, a.data(), lda, b.data(), ldb,
                   beta, expected.data(), problem.n);
    engine.gemm(ta, tb, problem.m, problem.n, problem.k, alpha, a.data(), lda, b.data(), ldb, beta,
                actual.data(), problem.n);

    Scalar worst = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        worst = std::max(worst, std::abs(actual[i] - expected[i]));
    }
    return worst;
}

Rng& generator() {
    static Rng rng(101);
    return rng;
}

} // namespace

TENSORA_TEST(blocked_gemm_agrees_with_the_reference_on_ragged_shapes) {
    const BlockedBackend blocked;

    for (const Problem& problem : problems) {
        for (const Transpose ta : {Transpose::No, Transpose::Yes}) {
            for (const Transpose tb : {Transpose::No, Transpose::Yes}) {
                TT_CHECK_NEAR(mismatch(blocked, problem, ta, tb, 1, 0, generator()), 0, 1e-4);
            }
        }
    }
}

TENSORA_TEST(blocked_gemm_honours_alpha_and_beta) {
    const BlockedBackend blocked;

    for (const Problem& problem : problems) {
        TT_CHECK_NEAR(mismatch(blocked, problem, Transpose::No, Transpose::No,
                               static_cast<Scalar>(-0.5), static_cast<Scalar>(2.25), generator()),
                      0, 1e-4);
    }
}

// Every element of C is produced by exactly one thread in one k-order, so the
// thread count must not perturb a single bit.
TENSORA_TEST(the_thread_count_does_not_change_the_result) {
    constexpr Index size = 300;

    Rng                       rng(5);
    const std::vector<Scalar> a = random_matrix(size, size, rng);
    const std::vector<Scalar> b = random_matrix(size, size, rng);

    std::vector<Scalar> single(static_cast<std::size_t>(size * size), 0);
    std::vector<Scalar> many = single;

    BlockedBackend(1).gemm(Transpose::No, Transpose::No, size, size, size, 1, a.data(), size,
                           b.data(), size, 0, single.data(), size);
    BlockedBackend(8).gemm(Transpose::No, Transpose::No, size, size, size, 1, a.data(), size,
                           b.data(), size, 0, many.data(), size);

    TT_CHECK(single == many);
}

TENSORA_TEST(blocked_axpy_and_scal_match_the_reference) {
    const BlockedBackend blocked;

    Rng                       rng(13);
    const std::vector<Scalar> x = random_matrix(1, 37, rng);
    std::vector<Scalar>       expected = random_matrix(1, 37, rng);
    std::vector<Scalar>       actual   = expected;

    reference.axpy(37, static_cast<Scalar>(0.75), x.data(), expected.data());
    blocked.axpy(37, static_cast<Scalar>(0.75), x.data(), actual.data());
    TT_CHECK(actual == expected);

    reference.scal(37, static_cast<Scalar>(-2), expected.data());
    blocked.scal(37, static_cast<Scalar>(-2), actual.data());
    TT_CHECK(actual == expected);
}
