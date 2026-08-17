#pragma once

#include "tensora/backend/backend.hpp"

namespace tensora::backend {

// Straight loops, no cleverness. This is the oracle every other backend is
// tested against, so readability outranks speed here by design.
class ReferenceBackend final : public Backend {
public:
    const char* name() const override { return "reference"; }

    void gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n, Index k, Scalar alpha,
              const Scalar* a, Index lda, const Scalar* b, Index ldb, Scalar beta, Scalar* c,
              Index ldc) const override;

    void axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const override;
    void scal(Index n, Scalar alpha, Scalar* x) const override;
};

} // namespace tensora::backend
