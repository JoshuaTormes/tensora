// Full training loop on real data: 784 -> 256 -> 10 with ReLU, cross-entropy and
// Adam. Run examples/mnist_mlp/download.sh first, then pass the data directory
// as the first argument or set TENSORA_MNIST_DIR.

#include "tensora/data/dataloader.hpp"
#include "tensora/data/mnist.hpp"
#include "tensora/loss/cross_entropy.hpp"
#include "tensora/nn/activation.hpp"
#include "tensora/nn/linear.hpp"
#include "tensora/nn/sequential.hpp"
#include "tensora/optim/adam.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

using namespace tensora;

namespace {

constexpr int    epochs        = 8;
constexpr Index  batch_size    = 128;
constexpr Scalar learning_rate = static_cast<Scalar>(1e-3);
constexpr Scalar target_accuracy = static_cast<Scalar>(0.97);

std::filesystem::path data_directory(int argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    if (const char* from_environment = std::getenv("TENSORA_MNIST_DIR")) {
        return from_environment;
    }
    const char* home = std::getenv("HOME");
    return std::filesystem::path(home ? home : ".") / ".cache/tensora/mnist";
}

Index predicted_class(const Tensor& logits, Index row, Index classes) {
    Index best = 0;
    for (Index i = 1; i < classes; ++i) {
        if (logits.flat(row * classes + i) > logits.flat(row * classes + best)) {
            best = i;
        }
    }
    return best;
}

Scalar accuracy(nn::Module& model, data::DataLoader& loader) {
    const autograd::NoGradGuard guard;
    Index                       correct = 0;
    Index                       total   = 0;

    for (const data::Batch& batch : loader) {
        autograd::tape().clear();
        const Tensor logits  = model.forward(Variable(batch.inputs)).value();
        const Index  classes = logits.extent(1);
        for (Index row = 0; row < logits.extent(0); ++row) {
            correct += predicted_class(logits, row, classes) ==
                       static_cast<Index>(batch.targets.flat(row));
            ++total;
        }
    }
    return static_cast<Scalar>(correct) / static_cast<Scalar>(total);
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path directory = data_directory(argc, argv);
    if (!std::filesystem::exists(directory / "train-images-idx3-ubyte")) {
        std::fprintf(stderr, "MNIST not found in %s — run examples/mnist_mlp/download.sh\n",
                     directory.string().c_str());
        return 2;
    }

    const data::TensorDataset train = data::load_mnist(directory / "train-images-idx3-ubyte",
                                                       directory / "train-labels-idx1-ubyte");
    const data::TensorDataset test  = data::load_mnist(directory / "t10k-images-idx3-ubyte",
                                                       directory / "t10k-labels-idx1-ubyte");

    Rng rng(1337);
    data::DataLoader train_loader(train, {.batch_size = batch_size, .shuffle = true}, &rng);
    data::DataLoader test_loader(test, {.batch_size = 512});

    nn::Sequential model;
    model.emplace<nn::Linear>(784, 256, rng);
    model.emplace<nn::ReLU>();
    model.emplace<nn::Linear>(256, 10, rng);

    optim::Adam                     optimizer(model.parameters(), {.learning_rate = learning_rate});
    const loss::CrossEntropyLoss    criterion;

    Scalar best = 0;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        const auto started = std::chrono::steady_clock::now();

        Scalar running = 0;
        Index  seen    = 0;
        for (const data::Batch& batch : train_loader) {
            autograd::tape().clear();
            const Variable objective =
                criterion(model.forward(Variable(batch.inputs)), batch.targets);

            optimizer.zero_grad();
            objective.backward();
            optimizer.step();

            running += objective.value().flat(0);
            ++seen;
        }

        const Scalar score = accuracy(model, test_loader);
        best               = std::max(best, score);

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
        std::printf("epoch %2d  loss %.4f  test accuracy %.2f%%  (%.1fs)\n", epoch,
                    static_cast<double>(running / static_cast<Scalar>(seen)),
                    100.0 * static_cast<double>(score), elapsed.count());
        std::fflush(stdout);
    }

    std::printf("best test accuracy %.2f%% (target %.0f%%)\n", 100.0 * static_cast<double>(best),
                100.0 * static_cast<double>(target_accuracy));
    return best >= target_accuracy ? 0 : 1;
}
