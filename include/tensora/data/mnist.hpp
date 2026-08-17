#pragma once

#include "tensora/data/dataset.hpp"

#include <filesystem>

namespace tensora::data {

struct MnistOptions {
    // Pixels are scaled to [0, 1] and then standardised with these constants,
    // which are the dataset's own statistics.
    Scalar mean   = static_cast<Scalar>(0.1307);
    Scalar stddev = static_cast<Scalar>(0.3081);
};

// Reads the uncompressed IDX pair written by examples/mnist_mlp/download.sh.
// Images come back flattened to (N, rows * cols) and labels to (N).
TensorDataset load_mnist(const std::filesystem::path& images, const std::filesystem::path& labels,
                         const MnistOptions& options = {});

} // namespace tensora::data
