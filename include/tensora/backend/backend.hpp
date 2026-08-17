#pragma once

#include "tensora/core/scalar.hpp"

#include <memory>

namespace tensora::backend {

enum class Transpose { No, Yes };

// The expensive primitives, and only those. The signature deliberately mirrors
// BLAS so the Accelerate backend can forward without translating, and so the
// blocked backend has a shape worth tuning.
//
// All matrices are row-major; ld* is the distance between consecutive rows.
class Backend {
public:
    virtual ~Backend() = default;

    virtual const char* name() const = 0;

    // C := alpha * op(A) * op(B) + beta * C, with op(A) being m x k.
    virtual void gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n, Index k,
                      Scalar alpha, const Scalar* a, Index lda, const Scalar* b, Index ldb,
                      Scalar beta, Scalar* c, Index ldc) const = 0;

    // y := alpha * x + y
    virtual void axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const = 0;

    // x := alpha * x
    virtual void scal(Index n, Scalar alpha, Scalar* x) const = 0;
};

// Single point of selection: nothing outside ops/ ever asks which backend runs.
Backend& current();
void     set(std::unique_ptr<Backend> backend);

} // namespace tensora::backend
