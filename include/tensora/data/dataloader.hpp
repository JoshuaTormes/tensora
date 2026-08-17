#pragma once

#include "tensora/data/dataset.hpp"
#include "tensora/tensor/random.hpp"

#include <vector>

namespace tensora::data {

struct DataLoaderOptions {
    Index batch_size = 32;
    bool  shuffle    = false;
    bool  drop_last  = false;
};

// Turns any Dataset into batches. Shuffling is explicit and seeded: the order
// is recomputed once per traversal, in begin(), so an epoch is a range-for.
class DataLoader {
public:
    DataLoader(const Dataset& dataset, DataLoaderOptions options = {}, Rng* rng = nullptr);

    class Iterator {
    public:
        Batch     operator*() const { return loader_->collate(position_); }
        Iterator& operator++() {
            ++position_;
            return *this;
        }
        bool operator!=(const Iterator& other) const { return position_ != other.position_; }

    private:
        friend class DataLoader;
        Iterator(const DataLoader* loader, Index position) : loader_(loader), position_(position) {}

        const DataLoader* loader_;
        Index             position_;
    };

    Iterator begin();
    Iterator end() const { return {this, batches()}; }

    Index batches() const;
    Index batch_size() const { return options_.batch_size; }

    // Exposed so a run can be replayed, and so tests can assert the permutation.
    const std::vector<Index>& order() const { return order_; }

private:
    Batch collate(Index batch) const;

    const Dataset*     dataset_;
    DataLoaderOptions  options_;
    Rng*               rng_;
    std::vector<Index> order_;
};

} // namespace tensora::data
