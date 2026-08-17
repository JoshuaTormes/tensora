#include "tensora_test.hpp"

#include "tensora/data/dataloader.hpp"
#include "tensora/tensor/factory.hpp"

#include <algorithm>
#include <vector>

using namespace tensora;
using namespace tensora::data;

namespace {

// Inputs carry their own index, so a batch can be traced back to the examples
// it was built from.
TensorDataset counting_dataset(Index count, Index features = 3) {
    Tensor inputs(Shape{count, features});
    Tensor targets(Shape{count});
    for (Index i = 0; i < count; ++i) {
        for (Index f = 0; f < features; ++f) {
            inputs.data()[i * features + f] = static_cast<Scalar>(i * features + f);
        }
        targets.data()[i] = static_cast<Scalar>(i);
    }
    return {std::move(inputs), std::move(targets)};
}

std::vector<Index> visited_targets(DataLoader& loader) {
    std::vector<Index> seen;
    for (const Batch& batch : loader) {
        for (Index row = 0; row < batch.targets.extent(0); ++row) {
            seen.push_back(static_cast<Index>(batch.targets.flat(row)));
        }
    }
    return seen;
}

} // namespace

TENSORA_TEST(dataloader_batches_have_the_expected_shapes_and_contents) {
    const TensorDataset dataset = counting_dataset(6);
    DataLoader          loader(dataset, {.batch_size = 4});

    TT_CHECK_EQ(loader.batches(), 2);

    auto        iterator = loader.begin();
    const Batch first    = *iterator;
    TT_CHECK(first.inputs.shape() == Shape({4, 3}));
    TT_CHECK(first.targets.shape() == Shape({4}));
    TT_CHECK_NEAR(first.inputs.flat(5), 5, 1e-6);

    ++iterator;
    const Batch last = *iterator;
    TT_CHECK(last.inputs.shape() == Shape({2, 3}));
    TT_CHECK_NEAR(last.targets.flat(0), 4, 1e-6);
}

TENSORA_TEST(dataloader_drops_the_incomplete_batch_only_when_asked) {
    const TensorDataset dataset = counting_dataset(7);

    DataLoader keeping(dataset, {.batch_size = 3});
    TT_CHECK_EQ(keeping.batches(), 3);
    TT_CHECK_EQ(static_cast<Index>(visited_targets(keeping).size()), 7);

    DataLoader dropping(dataset, {.batch_size = 3, .drop_last = true});
    TT_CHECK_EQ(dropping.batches(), 2);
    TT_CHECK_EQ(static_cast<Index>(visited_targets(dropping).size()), 6);
}

TENSORA_TEST(every_example_appears_exactly_once_per_shuffled_epoch) {
    const TensorDataset dataset = counting_dataset(10);
    Rng                 rng(7);
    DataLoader          loader(dataset, {.batch_size = 4, .shuffle = true}, &rng);

    std::vector<Index> seen = visited_targets(loader);
    TT_CHECK_EQ(static_cast<Index>(seen.size()), 10);

    std::ranges::sort(seen);
    for (Index i = 0; i < 10; ++i) {
        TT_CHECK_EQ(seen[static_cast<std::size_t>(i)], i);
    }
}

TENSORA_TEST(the_same_seed_reproduces_the_same_permutation) {
    const TensorDataset dataset = counting_dataset(12);

    Rng        first_rng(2026);
    DataLoader first(dataset, {.batch_size = 5, .shuffle = true}, &first_rng);
    const std::vector<Index> first_order = visited_targets(first);

    Rng        second_rng(2026);
    DataLoader second(dataset, {.batch_size = 5, .shuffle = true}, &second_rng);
    TT_CHECK(visited_targets(second) == first_order);

    // A fresh epoch on the same loader keeps drawing new orders.
    TT_CHECK(visited_targets(first) != first_order);
}

TENSORA_TEST(dataloader_rejects_impossible_configurations) {
    const TensorDataset dataset = counting_dataset(4);
    TT_REQUIRE_THROWS(DataLoader(dataset, {.batch_size = 0}), Error);
    TT_REQUIRE_THROWS(DataLoader(dataset, {.batch_size = 2, .shuffle = true}), Error);
    TT_REQUIRE_THROWS(TensorDataset(zeros(Shape{4, 3}), zeros(Shape{5})), ShapeError);
}
