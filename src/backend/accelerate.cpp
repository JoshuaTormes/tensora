#include "tensora/backend/accelerate.hpp"

#if TENSORA_HAS_ACCELERATE

#include <Accelerate/Accelerate.h>

namespace tensora::backend {

namespace {

CBLAS_TRANSPOSE to_cblas(Transpose transpose) {
    return transpose == Transpose::Yes ? CblasTrans : CblasNoTrans;
}

} // namespace

void AccelerateBackend::gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n,
                             Index k, Scalar alpha, const Scalar* a, Index lda, const Scalar* b,
                             Index ldb, Scalar beta, Scalar* c, Index ldc) const {
#if TENSORA_DOUBLE_PRECISION
    cblas_dgemm
#else
    cblas_sgemm
#endif
        (CblasRowMajor, to_cblas(transpose_a), to_cblas(transpose_b), static_cast<int>(m),
         static_cast<int>(n), static_cast<int>(k), alpha, a, static_cast<int>(lda), b,
         static_cast<int>(ldb), beta, c, static_cast<int>(ldc));
}

void AccelerateBackend::axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const {
#if TENSORA_DOUBLE_PRECISION
    cblas_daxpy(static_cast<int>(n), alpha, x, 1, y, 1);
#else
    cblas_saxpy(static_cast<int>(n), alpha, x, 1, y, 1);
#endif
}

void AccelerateBackend::scal(Index n, Scalar alpha, Scalar* x) const {
#if TENSORA_DOUBLE_PRECISION
    cblas_dscal(static_cast<int>(n), alpha, x, 1);
#else
    cblas_sscal(static_cast<int>(n), alpha, x, 1);
#endif
}

} // namespace tensora::backend

#endif
