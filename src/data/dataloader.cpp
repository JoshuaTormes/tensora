#include "tensora/data/dataloader.hpp"

#include "tensora/tensor/factory.hpp"

#include <numeric>

namespace tensora::data {

namespace {

Shape with_leading_axis(const Shape& item, Index count) {
    Shape shape{count};
    for (const Index extent : item) {
        shape.push_back(extent);
    }
    return shape;
}

void write_row(Tensor& destination, Index row, const Tensor& source) {
    const Index stride = source.size();
    Scalar*     out    = destination.data() + row * stride;
    for (Index i = 0; i < stride; ++i) {
        out[i] = source.flat(i);
    }
}

} // namespace

DataLoader::DataLoader(const Dataset& dataset, DataLoaderOptions options, Rng* rng)
    : dataset_(&dataset), options_(options), rng_(rng) {
    if (options_.batch_size <= 0) {
        throw Error("DataLoader batch_size must be positive");
    }
    if (options_.shuffle && rng_ == nullptr) {
        throw Error("DataLoader with shuffle enabled needs an Rng");
    }
    order_.resize(static_cast<std::size_t>(dataset.size()));
    std::iota(order_.begin(), order_.end(), Index{0});
}

Index DataLoader::batches() const {
    const Index total = dataset_->size();
    const Index full  = total / options_.batch_size;
    return options_.drop_last || total % options_.batch_size == 0 ? full : full + 1;
}

DataLoader::Iterator DataLoader::begin() {
    if (options_.shuffle) {
        for (std::size_t i = order_.size(); i > 1; --i) {
            std::swap(order_[i - 1], order_[rng_->index(i)]);
        }
    }
    return {this, 0};
}

Batch DataLoader::collate(Index batch) const {
    const Index first = batch * options_.batch_size;
    const Index count = std::min(options_.batch_size, dataset_->size() - first);

    const Sample head    = dataset_->get(order_[static_cast<std::size_t>(first)]);
    Tensor       inputs  = zeros(with_leading_axis(head.input.shape(), count));
    Tensor       targets = zeros(with_leading_axis(head.target.shape(), count));

    write_row(inputs, 0, head.input);
    write_row(targets, 0, head.target);
    for (Index row = 1; row < count; ++row) {
        const Sample sample = dataset_->get(order_[static_cast<std::size_t>(first + row)]);
        write_row(inputs, row, sample.input);
        write_row(targets, row, sample.target);
    }
    return {std::move(inputs), std::move(targets)};
}

} // namespace tensora::data
