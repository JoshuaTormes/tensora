#include "tensora_test.hpp"

#include "tensora/backend/reference.hpp"
#include "tensora/core/diagnostics.hpp"

#include <memory>
#include <string>
#include <vector>

using namespace tensora;
using namespace tensora::backend;

namespace {

const ReferenceBackend reference;

// A = [[1,2,3],[4,5,6]] (2x3), B = [[7,8],[9,10],[11,12]] (3x2)
// A*B = [[58,64],[139,154]]
const std::vector<Scalar> a_2x3     = {1, 2, 3, 4, 5, 6};
const std::vector<Scalar> b_3x2     = {7, 8, 9, 10, 11, 12};
const std::vector<Scalar> a_t_3x2   = {1, 4, 2, 5, 3, 6};  // A transposed, stored 3x2
const std::vector<Scalar> b_t_2x3   = {7, 9, 11, 8, 10, 12}; // B transposed, stored 2x3

void check_product(::tensora::test::TestContext& tt_ctx, const std::vector<Scalar>& c) {
    TT_CHECK_NEAR(c[0], 58.0, 1e-4);
    TT_CHECK_NEAR(c[1], 64.0, 1e-4);
    TT_CHECK_NEAR(c[2], 139.0, 1e-4);
    TT_CHECK_NEAR(c[3], 154.0, 1e-4);
}

} // namespace

TENSORA_TEST(gemm_no_transpose) {
    std::vector<Scalar> c(4, 0);
    reference.gemm(Transpose::No, Transpose::No, 2, 2, 3, 1, a_2x3.data(), 3, b_3x2.data(), 2, 0,
                   c.data(), 2);
    check_product(tt_ctx, c);
}

TENSORA_TEST(gemm_transpose_a) {
    std::vector<Scalar> c(4, 0);
    reference.gemm(Transpose::Yes, Transpose::No, 2, 2, 3, 1, a_t_3x2.data(), 2, b_3x2.data(), 2, 0,
                   c.data(), 2);
    check_product(tt_ctx, c);
}

TENSORA_TEST(gemm_transpose_b) {
    std::vector<Scalar> c(4, 0);
    reference.gemm(Transpose::No, Transpose::Yes, 2, 2, 3, 1, a_2x3.data(), 3, b_t_2x3.data(), 3, 0,
                   c.data(), 2);
    check_product(tt_ctx, c);
}

TENSORA_TEST(gemm_transpose_both) {
    std::vector<Scalar> c(4, 0);
    reference.gemm(Transpose::Yes, Transpose::Yes, 2, 2, 3, 1, a_t_3x2.data(), 2, b_t_2x3.data(), 3,
                   0, c.data(), 2);
    check_product(tt_ctx, c);
}

TENSORA_TEST(gemm_honours_beta_on_the_incoming_c) {
    // Ignoring beta is the classic GEMM regression: it silently discards the
    // accumulator every caller relies on.
    std::vector<Scalar> c = {1, 1, 1, 1};
    reference.gemm(Transpose::No, Transpose::No, 2, 2, 3, 1, a_2x3.data(), 3, b_3x2.data(), 2, 2,
                   c.data(), 2);
    TT_CHECK_NEAR(c[0], 60.0, 1e-4);
    TT_CHECK_NEAR(c[3], 156.0, 1e-4);
}

TENSORA_TEST(gemm_honours_alpha) {
    std::vector<Scalar> c(4, 0);
    reference.gemm(Transpose::No, Transpose::No, 2, 2, 3, 2, a_2x3.data(), 3, b_3x2.data(), 2, 0,
                   c.data(), 2);
    TT_CHECK_NEAR(c[0], 116.0, 1e-4);
}

TENSORA_TEST(gemm_respects_leading_dimensions_larger_than_the_block) {
    // A 2x2 block living inside a 2x4 buffer: lda must skip the padding.
    const std::vector<Scalar> padded_a = {1, 2, 99, 99, 3, 4, 99, 99};
    const std::vector<Scalar> b        = {1, 0, 0, 1};
    std::vector<Scalar>       c(4, 0);
    reference.gemm(Transpose::No, Transpose::No, 2, 2, 2, 1, padded_a.data(), 4, b.data(), 2, 0,
                   c.data(), 2);
    TT_CHECK_NEAR(c[0], 1.0, 1e-6);
    TT_CHECK_NEAR(c[1], 2.0, 1e-6);
    TT_CHECK_NEAR(c[2], 3.0, 1e-6);
    TT_CHECK_NEAR(c[3], 4.0, 1e-6);
}

TENSORA_TEST(axpy_and_scal) {
    std::vector<Scalar> x = {1, 2, 3};
    std::vector<Scalar> y = {10, 20, 30};
    reference.axpy(3, 2, x.data(), y.data());
    TT_CHECK_NEAR(y[0], 12.0, 1e-6);
    TT_CHECK_NEAR(y[2], 36.0, 1e-6);

    reference.scal(3, 0.5, x.data());
    TT_CHECK_NEAR(x[1], 1.0, 1e-6);
}

TENSORA_TEST(the_active_backend_is_replaceable_and_never_null) {
    const std::string previous = current().name();
    TT_CHECK(!previous.empty());

    set(std::make_unique<ReferenceBackend>());
    TT_CHECK_EQ(std::string(current().name()), std::string("reference"));

    TT_REQUIRE_THROWS(set(nullptr), Error);
}
