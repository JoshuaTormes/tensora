#include "tensora/ops/matmul.hpp"

#include "tensora/backend/backend.hpp"

namespace tensora::ops {

namespace {

using backend::Transpose;

Index batch_count(const Shape& shape) {
    Index count = 1;
    for (std::size_t axis = 0; axis + 2 < shape.rank(); ++axis) {
        count *= shape[axis];
    }
    return count;
}

Shape with_matrix(const Shape& batch_source, Index rows, Index columns) {
    Shape shape;
    for (std::size_t axis = 0; axis + 2 < batch_source.rank(); ++axis) {
        shape.push_back(batch_source[axis]);
    }
    shape.push_back(rows);
    shape.push_back(columns);
    return shape;
}

void check_operands(const Shape& a, const Shape& b) {
    if (a.rank() < 2 || b.rank() < 2) {
        throw ShapeError("matmul needs rank >= 2, got " + a.to_string() + " and " + b.to_string());
    }
    if (a.rank() != b.rank()) {
        throw ShapeError("matmul batch ranks differ: " + a.to_string() + " and " + b.to_string());
    }
    for (std::size_t axis = 0; axis + 2 < a.rank(); ++axis) {
        if (a[axis] != b[axis]) {
            throw ShapeError("matmul batch dimensions differ: " + a.to_string() + " and " +
                             b.to_string());
        }
    }
    if (a[a.rank() - 1] != b[b.rank() - 2]) {
        throw ShapeError("matmul inner dimensions differ: " + a.to_string() + " and " +
                         b.to_string());
    }
}

// One gemm per batch slice. Every gradient path below routes through here, so
// the whole of matmul's backward runs on the same tuned kernel as its forward.
Tensor batched_gemm(const Tensor& a, Transpose transpose_a, const Tensor& b, Transpose transpose_b,
                    Index batches, Index m, Index n, Index k, const Shape& out_shape) {
    const Tensor lhs = a.contiguous();
    const Tensor rhs = b.contiguous();
    Tensor       out(out_shape);

    const Index lda   = transpose_a == Transpose::No ? k : m;
    const Index ldb   = transpose_b == Transpose::No ? n : k;
    const Index a_step = m * k;
    const Index b_step = k * n;
    const Index c_step = m * n;

    for (Index batch = 0; batch < batches; ++batch) {
        backend::current().gemm(transpose_a, transpose_b, m, n, k, 1, lhs.data() + batch * a_step,
                                lda, rhs.data() + batch * b_step, ldb, 0,
                                out.data() + batch * c_step, n);
    }
    return out;
}

} // namespace

Variable matmul(const Variable& a, const Variable& b) {
    check_operands(a.shape(), b.shape());

    const Shape& a_shape = a.shape();
    const Shape& b_shape = b.shape();
    const Index  m       = a_shape[a_shape.rank() - 2];
    const Index  k       = a_shape[a_shape.rank() - 1];
    const Index  n       = b_shape[b_shape.rank() - 1];
    const Index  batches = batch_count(a_shape);

    Tensor value = batched_gemm(a.value(), Transpose::No, b.value(), Transpose::No, batches, m, n, k,
                                with_matrix(a_shape, m, n));

    return make_binary(
        a, b, std::move(value),
        // dA = dC * B^T
        [batches, m, n, k](const Tensor& g, const Tensor& lhs, const Tensor& rhs) {
            return batched_gemm(g, Transpose::No, rhs, Transpose::Yes, batches, m, k, n,
                                lhs.shape());
        },
        // dB = A^T * dC
        [batches, m, n, k](const Tensor& g, const Tensor& lhs, const Tensor& rhs) {
            return batched_gemm(lhs, Transpose::Yes, g, Transpose::No, batches, k, n, m,
                                rhs.shape());
        });
}

} // namespace tensora::ops
