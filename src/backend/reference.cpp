#include "tensora/backend/reference.hpp"

namespace tensora::backend {

void ReferenceBackend::gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n, Index k,
                            Scalar alpha, const Scalar* a, Index lda, const Scalar* b, Index ldb,
                            Scalar beta, Scalar* c, Index ldc) const {
    const bool ta = transpose_a == Transpose::Yes;
    const bool tb = transpose_b == Transpose::Yes;

    for (Index i = 0; i < m; ++i) {
        for (Index j = 0; j < n; ++j) {
            Scalar sum = 0;
            for (Index p = 0; p < k; ++p) {
                const Scalar av = ta ? a[p * lda + i] : a[i * lda + p];
                const Scalar bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                sum += av * bv;
            }
            Scalar& target = c[i * ldc + j];
            target         = alpha * sum + beta * target;
        }
    }
}

void ReferenceBackend::axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const {
    for (Index i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

void ReferenceBackend::scal(Index n, Scalar alpha, Scalar* x) const {
    for (Index i = 0; i < n; ++i) {
        x[i] *= alpha;
    }
}

} // namespace tensora::backend
