#pragma once

#include "tensora/backend/backend.hpp"
#include "tensora/backend/thread_pool.hpp"

namespace tensora::backend {

// Cache-blocked GEMM: panels of A and B are packed into contiguous buffers, a
// register micro-kernel accumulates each tile, and the row blocks of C are
// spread over the thread pool. Same arithmetic as the reference backend, in a
// different order.
class BlockedBackend final : public Backend {
public:
    // threads == 0 asks the platform; 1 keeps everything on the calling thread.
    explicit BlockedBackend(unsigned threads = 0) : pool_(threads) {}

    const char* name() const override { return "blocked"; }

    void gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n, Index k, Scalar alpha,
              const Scalar* a, Index lda, const Scalar* b, Index ldb, Scalar beta, Scalar* c,
              Index ldc) const override;

    void axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const override;
    void scal(Index n, Scalar alpha, Scalar* x) const override;

    unsigned threads() const { return pool_.size(); }

private:
    mutable ThreadPool pool_;
};

} // namespace tensora::backend
