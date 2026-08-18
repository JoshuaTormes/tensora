// Char-level Transformer trained end to end. Run download.sh first, then pass the
// corpus path as the first argument or set TENSORA_TEXT_DIR.

#include "tensora/data/dataloader.hpp"
#include "tensora/data/text.hpp"
#include "tensora/loss/cross_entropy.hpp"
#include "tensora/nn/language_model.hpp"
#include "tensora/optim/adam.hpp"
#include "tensora/optim/clip.hpp"
#include "tensora/optim/scheduler.hpp"
#include "tensora/ops/shape.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>

using namespace tensora;

namespace {

constexpr Index  context       = 64;
constexpr Index  batch_size    = 32;
constexpr Index  total_steps   = 3000;
constexpr Index  warmup_steps  = 100;
constexpr Index  report_every  = 100;
constexpr Scalar base_rate     = static_cast<Scalar>(3e-4);
constexpr Scalar max_grad_norm = 1;

std::filesystem::path corpus_path(int argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    if (const char* from_environment = std::getenv("TENSORA_TEXT_DIR")) {
        return std::filesystem::path(from_environment) / "shakespeare.txt";
    }
    const char* home = std::getenv("HOME");
    return std::filesystem::path(home ? home : ".") / ".cache/tensora/text/shakespeare.txt";
}

Variable sequence_loss(nn::TransformerLM& model, const data::Batch& batch, Index vocab) {
    const Index  rows   = batch.inputs.extent(0) * batch.inputs.extent(1);
    const Variable logits = model.logits(batch.inputs);
    return loss::cross_entropy(ops::reshape(logits, Shape({rows, vocab})),
                               batch.targets.contiguous().reshape(Shape{rows}));
}

Scalar validation_loss(nn::TransformerLM& model, data::DataLoader& loader, Index vocab) {
    const autograd::NoGradGuard guard;
    Scalar                      total = 0;
    Index                       seen  = 0;
    for (const data::Batch& batch : loader) {
        autograd::tape().clear();
        total += sequence_loss(model, batch, vocab).value().flat(0);
        if (++seen == 20) {
            break;
        }
    }
    return total / static_cast<Scalar>(seen);
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path path = corpus_path(argc, argv);
    if (!std::filesystem::exists(path)) {
        std::fprintf(stderr, "corpus not found at %s — run examples/mini_transformer/download.sh\n",
                     path.string().c_str());
        return 2;
    }

    const std::string          text       = data::read_text(path);
    const data::CharVocabulary vocabulary(text);
    const data::TextSplit      split =
        data::split_text(vocabulary.encode_all(text), context, static_cast<Scalar>(0.9));

    std::printf("corpus %zu characters, vocabulary %lld\n", text.size(),
                static_cast<long long>(vocabulary.size()));

    Rng rng(20260818);
    data::DataLoader train_loader(split.train, {.batch_size = batch_size, .shuffle = true}, &rng);
    data::DataLoader validation_loader(split.validation,
                                       {.batch_size = batch_size, .shuffle = true}, &rng);

    nn::TransformerLM model({.vocab_size = vocabulary.size(),
                             .context    = context,
                             .model_dim  = 128,
                             .layers     = 4,
                             .heads      = 4,
                             .dropout    = static_cast<Scalar>(0.1)},
                            rng);

    optim::AdamW optimizer(model.parameters(), {.learning_rate = base_rate, .weight_decay =
                                                    static_cast<Scalar>(0.01)});
    optim::CosineAnnealing schedule(optimizer, base_rate, static_cast<std::size_t>(warmup_steps),
                                    static_cast<std::size_t>(total_steps));

    Index step = 0;
    while (step < total_steps) {
        for (const data::Batch& batch : train_loader) {
            autograd::tape().clear();
            const Variable objective = sequence_loss(model, batch, vocabulary.size());

            optimizer.zero_grad();
            objective.backward();
            optim::clip_grad_norm(model.parameters(), max_grad_norm);
            optimizer.step();
            schedule.step();

            if (++step % report_every == 0) {
                model.eval();
                const Scalar held_out = validation_loss(model, validation_loader, vocabulary.size());
                model.train();
                std::printf("step %4lld  train %.4f  validation %.4f  lr %.2e\n",
                            static_cast<long long>(step),
                            static_cast<double>(objective.value().flat(0)),
                            static_cast<double>(held_out),
                            static_cast<double>(optimizer.learning_rate()));
                std::fflush(stdout);
            }
            if (step >= total_steps) {
                break;
            }
        }
    }

    model.eval();
    const std::vector<Index> produced =
        nn::generate(model, vocabulary.encode_all("The "), 400, rng,
                     {.temperature = static_cast<Scalar>(0.8), .top_k = 20});
    std::printf("\n--- sample ---\n%s\n", vocabulary.decode_all(produced).c_str());
    return 0;
}
