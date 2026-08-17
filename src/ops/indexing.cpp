#include "tensora/ops/indexing.hpp"

namespace tensora::ops {

namespace {

Index row_of(const Tensor& indices, Index position, Index rows) {
    const auto row = static_cast<Index>(indices.flat(position));
    if (row < 0 || row >= rows) {
        throw IndexError("gather index " + std::to_string(row) + " out of range [0, " +
                         std::to_string(rows) + ")");
    }
    return row;
}

} // namespace

Variable gather(const Variable& table, const Tensor& indices) {
    const Shape& table_shape = table.shape();
    if (table_shape.rank() != 2) {
        throw ShapeError("gather expects a rank-2 table, got " + table_shape.to_string());
    }
    const Index rows  = table_shape[0];
    const Index width = table_shape[1];
    const Index count = indices.size();

    Shape out_shape = indices.shape();
    out_shape.push_back(width);

    const Tensor source = table.value().contiguous();
    Tensor       value(out_shape);
    for (Index i = 0; i < count; ++i) {
        const Scalar* src = source.data() + row_of(indices, i, rows) * width;
        Scalar*       dst = value.data() + i * width;
        for (Index j = 0; j < width; ++j) {
            dst[j] = src[j];
        }
    }

    if (!tape().recording() || !table.requires_grad()) {
        return Variable(std::move(value));
    }

    // Recorded by hand rather than through make_unary: the VJP needs neither the
    // table nor the output, only the index map.
    const NodeId input     = table.node();
    const Tensor index_map = indices.contiguous();

    const NodeId node = tape().record(
        out_shape, [input, table_shape, index_map, rows, width, count](const Tensor& g, Tape& t) {
            const Tensor grad = g.contiguous();
            Tensor       out(table_shape);
            for (Index i = 0; i < count; ++i) {
                Scalar*       dst = out.data() + row_of(index_map, i, rows) * width;
                const Scalar* src = grad.data() + i * width;
                for (Index j = 0; j < width; ++j) {
                    dst[j] += src[j];
                }
            }
            t.accumulate(input, out);
        });
    return Variable(std::move(value), node);
}

} // namespace tensora::ops
