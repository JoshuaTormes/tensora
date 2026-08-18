#pragma once

#include "tensora/backend/backend.hpp"

#if TENSORA_HAS_ACCELERATE

namespace tensora::backend {

// Thin forwarder to Apple's BLAS. The Backend interface was shaped after BLAS
// precisely so this class has nothing to translate.
class AccelerateBackend final : public Backend {
public:
    const char* name() const override { return "accelerate"; }

    void gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n, Index k, Scalar alpha,
              const Scalar* a, Index lda, const Scalar* b, Index ldb, Scalar beta, Scalar* c,
              Index ldc) const override;

    void axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const override;
    void scal(Index n, Scalar alpha, Scalar* x) const override;
};

} // namespace tensora::backend

#endif
