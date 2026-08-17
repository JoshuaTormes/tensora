#include "tensora/ops/matmul.hpp"

#include "tensora/backend/backend.hpp"

namespace tensora::ops {

namespace {

using backend::Transpose;

Dims batch_dims(const Shape& shape) {
    Dims batch;
    for (std::size_t axis = 0; axis + 2 < shape.rank(); ++axis) {
        batch.push_back(shape[axis]);
    }
    return batch;
}

// Rebuilds a shape from a batch prefix and a trailing matrix extent.
Shape with_matrix(const Shape& batch_source, Index rows, Index columns) {
    Shape shape = batch_dims(batch_source);
    shape.push_back(rows);
    shape.push_back(columns);
    return shape;
}

Shape matrix_shape(const Dims& batch, Index rows, Index columns) {
    Shape shape = batch;
    shape.push_back(rows);
    shape.push_back(columns);
    return shape;
}

// One gemm per batch slice. Every gradient path below routes through here, so
// the whole of matmul's backward runs on the same tuned kernel as its forward.
Tensor batched_gemm(const Tensor& a, Transpose transpose_a, const Tensor& b, Transpose transpose_b,
                    Index batches, Index m, Index n, Index k, const Shape& out_shape) {
    const Tensor lhs = a.contiguous();
    const Tensor rhs = b.contiguous();
    Tensor       out(out_shape);

    const Index lda    = transpose_a == Transpose::No ? k : m;
    const Index ldb    = transpose_b == Transpose::No ? n : k;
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
    const Shape& a_shape = a.shape();
    const Shape& b_shape = b.shape();

    if (a_shape.rank() < 2 || b_shape.rank() < 2) {
        throw ShapeError("matmul needs rank >= 2, got " + a_shape.to_string() + " and " +
                         b_shape.to_string());
    }
    if (a_shape[a_shape.rank() - 1] != b_shape[b_shape.rank() - 2]) {
        throw ShapeError("matmul inner dimensions differ: " + a_shape.to_string() + " and " +
                         b_shape.to_string());
    }

    const Index m = a_shape[a_shape.rank() - 2];
    const Index k = a_shape[a_shape.rank() - 1];
    const Index n = b_shape[b_shape.rank() - 1];

    // Batch dimensions broadcast, so one weight matrix serves a whole batch of
    // sequences without being materialised per element.
    const Dims  batch   = broadcast_shapes(batch_dims(a_shape), batch_dims(b_shape));
    const Shape a_full  = matrix_shape(batch, m, k);
    const Shape b_full  = matrix_shape(batch, k, n);
    const Index batches = numel(batch);

    Tensor value = batched_gemm(a.value().broadcast_to(a_full), Transpose::No,
                                b.value().broadcast_to(b_full), Transpose::No, batches, m, n, k,
                                matrix_shape(batch, m, n));

    return make_binary(
        a, b, std::move(value),
        // dA = dC * B^T
        [b_full, batches, m, n, k](const Tensor& g, const Tensor&, const Tensor& rhs) {
            return batched_gemm(g, Transpose::No, rhs.broadcast_to(b_full), Transpose::Yes, batches,
                                m, k, n, with_matrix(b_full, m, k));
        },
        // dB = A^T * dC
        [a_full, batches, m, n, k](const Tensor& g, const Tensor& lhs, const Tensor&) {
            return batched_gemm(lhs.broadcast_to(a_full), Transpose::Yes, g, Transpose::No, batches,
                                k, n, m, with_matrix(a_full, k, n));
        });
}

} // namespace tensora::ops
