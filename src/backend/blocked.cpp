#include "tensora/backend/blocked.hpp"

#include <algorithm>
#include <vector>

#if defined(__ARM_NEON) && !TENSORA_DOUBLE_PRECISION
#include <arm_neon.h>
#define TENSORA_NEON_MICRO_KERNEL 1
#else
#define TENSORA_NEON_MICRO_KERNEL 0
#endif

namespace tensora::backend {

namespace {

// Block sizes for the M1: a KC x NC panel of B stays in L2 while a MC x KC
// panel of A stays in L1, and the micro-tile lives in registers.
constexpr Index mc = 192;
constexpr Index kc = 256;
constexpr Index nc = 512;
constexpr Index mr = 8;
constexpr Index nr = 8;

// Below this much work the thread pool costs more than the parallelism returns.
constexpr Index parallel_threshold = 128 * 128 * 128;

// Packed A is a run of mr-row slivers: [tile][depth][mr], so the micro-kernel
// walks memory forwards and never strides.
void pack_a(const Scalar* a, Index lda, bool transposed, Index rows, Index depth, Scalar* out) {
    for (Index tile = 0; tile < rows; tile += mr) {
        const Index height = std::min(mr, rows - tile);
        for (Index p = 0; p < depth; ++p) {
            for (Index i = 0; i < mr; ++i) {
                const Index row = tile + i;
                *out++ = i < height ? (transposed ? a[p * lda + row] : a[row * lda + p]) : 0;
            }
        }
    }
}

// Packed B mirrors it: [tile][depth][nr].
void pack_b(const Scalar* b, Index ldb, bool transposed, Index depth, Index cols, Scalar* out) {
    for (Index tile = 0; tile < cols; tile += nr) {
        const Index width = std::min(nr, cols - tile);
        for (Index p = 0; p < depth; ++p) {
            for (Index j = 0; j < nr; ++j) {
                const Index col = tile + j;
                *out++ = j < width ? (transposed ? b[col * ldb + p] : b[p * ldb + col]) : 0;
            }
        }
    }
}

#if TENSORA_NEON_MICRO_KERNEL

// 8x8 tile held in 16 vector registers: every packed pair of panels turns into
// two FMAs per row, and nothing spills between depth steps.
void micro_kernel(const Scalar* a, const Scalar* b, Index depth, Scalar* acc) {
    float32x4_t left[mr];
    float32x4_t right[mr];
    for (Index i = 0; i < mr; ++i) {
        left[i]  = vdupq_n_f32(0);
        right[i] = vdupq_n_f32(0);
    }
    for (Index p = 0; p < depth; ++p) {
        const float32x4_t b0 = vld1q_f32(b + p * nr);
        const float32x4_t b1 = vld1q_f32(b + p * nr + 4);
        const Scalar*     ap = a + p * mr;
        for (Index i = 0; i < mr; ++i) {
            left[i]  = vfmaq_n_f32(left[i], b0, ap[i]);
            right[i] = vfmaq_n_f32(right[i], b1, ap[i]);
        }
    }
    for (Index i = 0; i < mr; ++i) {
        vst1q_f32(acc + i * nr, left[i]);
        vst1q_f32(acc + i * nr + 4, right[i]);
    }
}

#else

void micro_kernel(const Scalar* a, const Scalar* b, Index depth, Scalar* acc) {
    for (Index i = 0; i < mr * nr; ++i) {
        acc[i] = 0;
    }
    for (Index p = 0; p < depth; ++p) {
        for (Index i = 0; i < mr; ++i) {
            const Scalar left = a[p * mr + i];
            for (Index j = 0; j < nr; ++j) {
                acc[i * nr + j] += left * b[p * nr + j];
            }
        }
    }
}

#endif

// One reusable buffer per role, per thread: a training loop calls gemm thousands
// of times and must not allocate on any of them.
template <int slot>
std::vector<Scalar>& scratch(std::size_t size) {
    thread_local std::vector<Scalar> buffer;
    if (buffer.size() < size) {
        buffer.resize(size);
    }
    return buffer;
}

void scale(Index m, Index n, Scalar beta, Scalar* c, Index ldc) {
    if (beta == 1) {
        return;
    }
    for (Index i = 0; i < m; ++i) {
        Scalar* row = c + i * ldc;
        for (Index j = 0; j < n; ++j) {
            row[j] = beta == 0 ? 0 : row[j] * beta;
        }
    }
}

} // namespace

void BlockedBackend::gemm(Transpose transpose_a, Transpose transpose_b, Index m, Index n, Index k,
                          Scalar alpha, const Scalar* a, Index lda, const Scalar* b, Index ldb,
                          Scalar beta, Scalar* c, Index ldc) const {
    // Applying beta up front turns the block loop into pure accumulation, so no
    // tile has to know whether it is the first to touch its slice of C.
    scale(m, n, beta, c, ldc);
    if (alpha == 0 || k == 0) {
        return;
    }

    const bool ta = transpose_a == Transpose::Yes;
    const bool tb = transpose_b == Transpose::Yes;

    for (Index jc = 0; jc < n; jc += nc) {
        const Index cols = std::min(nc, n - jc);
        for (Index pc = 0; pc < k; pc += kc) {
            const Index          depth = std::min(kc, k - pc);
            std::vector<Scalar>& packed_b =
                scratch<1>(static_cast<std::size_t>(((cols + nr - 1) / nr) * nr * depth));
            pack_b(tb ? b + jc * ldb + pc : b + pc * ldb + jc, ldb, tb, depth, cols,
                   packed_b.data());

            const Index blocks = (m + mc - 1) / mc;
            const ThreadPool::Range block = [&](Index first, Index last) {
                Scalar acc[mr * nr];
                for (Index index = first; index < last; ++index) {
                    const Index ic   = index * mc;
                    const Index rows = std::min(mc, m - ic);

                    std::vector<Scalar>& packed_a =
                        scratch<0>(static_cast<std::size_t>(((rows + mr - 1) / mr) * mr * depth));
                    pack_a(ta ? a + pc * lda + ic : a + ic * lda + pc, lda, ta, rows, depth,
                           packed_a.data());

                    for (Index i = 0; i < rows; i += mr) {
                        const Index height = std::min(mr, rows - i);
                        for (Index j = 0; j < cols; j += nr) {
                            const Index width = std::min(nr, cols - j);
                            micro_kernel(packed_a.data() + i * depth,
                                         packed_b.data() + (j / nr) * nr * depth, depth, acc);
                            for (Index ii = 0; ii < height; ++ii) {
                                Scalar* row = c + (ic + i + ii) * ldc + jc + j;
                                for (Index jj = 0; jj < width; ++jj) {
                                    row[jj] += alpha * acc[ii * nr + jj];
                                }
                            }
                        }
                    }
                }
            };

            // Row blocks of C are disjoint, so they need no synchronisation. Small
            // products stay inline: handing them to the pool costs more than it saves.
            if (blocks > 1 && m * n * k >= parallel_threshold) {
                pool_.parallel_for(blocks, block);
            } else {
                block(0, blocks);
            }
        }
    }
}

void BlockedBackend::axpy(Index n, Scalar alpha, const Scalar* x, Scalar* y) const {
    for (Index i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

void BlockedBackend::scal(Index n, Scalar alpha, Scalar* x) const {
    for (Index i = 0; i < n; ++i) {
        x[i] *= alpha;
    }
}

} // namespace tensora::backend
