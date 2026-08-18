#include "tensora_test.hpp"

#include "tensora/nn/activation.hpp"
#include "tensora/nn/linear.hpp"
#include "tensora/nn/sequential.hpp"
#include "tensora/loss/mse.hpp"
#include "tensora/optim/sgd.hpp"
#include "tensora/serialize/state_dict.hpp"
#include "tensora/tensor/factory.hpp"

#include <filesystem>
#include <sstream>

using namespace tensora;

namespace {

Rng& generator() {
    static Rng rng(43);
    return rng;
}

std::unique_ptr<nn::Sequential> make_model() {
    auto model = std::make_unique<nn::Sequential>();
    model->emplace<nn::Linear>(4, 6, generator());
    model->emplace<nn::ReLU>();
    model->emplace<nn::Linear>(6, 3, generator());
    return model;
}

Tensor evaluate(nn::Module& model, const Tensor& input) {
    autograd::tape().clear();
    return model.forward(Variable(input)).value().clone();
}

std::string serialised(nn::Module& model) {
    std::ostringstream out(std::ios::binary);
    serialize::write(out, model.named_parameters());
    return out.str();
}

void load_from(nn::Module& model, const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary);
    serialize::read(in, model.named_parameters());
}

} // namespace

TENSORA_TEST(a_reloaded_model_reproduces_the_saved_one_bit_for_bit) {
    const auto  saved = make_model();
    const Tensor input = uniform(Shape({2, 4}), -1, 1, generator());
    const Tensor expected = evaluate(*saved, input);

    const std::string bytes = serialised(*saved);

    const auto restored = make_model();
    TT_CHECK(!(evaluate(*restored, input).flat(0) == expected.flat(0)));

    load_from(*restored, bytes);
    const Tensor actual = evaluate(*restored, input);

    TT_REQUIRE(actual.shape() == expected.shape());
    for (Index i = 0; i < expected.size(); ++i) {
        TT_CHECK(actual.flat(i) == expected.flat(i));
    }
}

TENSORA_TEST(a_checkpoint_survives_a_round_trip_through_the_filesystem) {
    const auto   saved = make_model();
    const Tensor input = uniform(Shape({1, 4}), -1, 1, generator());
    const Tensor expected = evaluate(*saved, input);

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "tensora_state_dict_test.bin";
    serialize::save(*saved, path);

    const auto restored = make_model();
    serialize::load(*restored, path);
    std::filesystem::remove(path);

    const Tensor actual = evaluate(*restored, input);
    for (Index i = 0; i < expected.size(); ++i) {
        TT_CHECK(actual.flat(i) == expected.flat(i));
    }
}

TENSORA_TEST(a_shape_mismatch_is_rejected_without_touching_the_model) {
    const auto saved  = make_model();
    const auto narrow = std::make_unique<nn::Sequential>();
    narrow->emplace<nn::Linear>(4, 6, generator());
    narrow->emplace<nn::ReLU>();
    narrow->emplace<nn::Linear>(6, 2, generator());

    const Tensor input   = uniform(Shape({1, 4}), -1, 1, generator());
    const Tensor before  = evaluate(*narrow, input);
    const std::string bytes = serialised(*saved);

    TT_REQUIRE_THROWS(load_from(*narrow, bytes), ShapeError);

    const Tensor after = evaluate(*narrow, input);
    for (Index i = 0; i < before.size(); ++i) {
        TT_CHECK(after.flat(i) == before.flat(i));
    }
}

TENSORA_TEST(a_checkpoint_for_another_module_is_rejected) {
    const auto saved = make_model();

    nn::Linear alone(4, 6, generator());
    TT_REQUIRE_THROWS(load_from(alone, serialised(*saved)), IoError);

    auto renamed = std::make_unique<nn::Sequential>();
    renamed->emplace<nn::Linear>(4, 6, generator());
    renamed->emplace<nn::Linear>(6, 3, generator());
    renamed->emplace<nn::Linear>(3, 3, generator());
    TT_REQUIRE_THROWS(load_from(*renamed, serialised(*saved)), IoError);
}

TENSORA_TEST(a_corrupt_or_truncated_file_is_rejected) {
    const auto        model = make_model();
    const std::string bytes = serialised(*model);

    TT_REQUIRE_THROWS(load_from(*model, "not a checkpoint at all"), IoError);
    TT_REQUIRE_THROWS(load_from(*model, bytes.substr(0, bytes.size() / 2)), IoError);

    std::string wrong_version = bytes;
    wrong_version[4]          = 9;
    TT_REQUIRE_THROWS(load_from(*model, wrong_version), IoError);

    std::string wrong_scalar = bytes;
    wrong_scalar[8]          = sizeof(Scalar) == 4 ? 8 : 4;
    TT_REQUIRE_THROWS(load_from(*model, wrong_scalar), IoError);
}

// What a checkpoint is actually for: stopping and resuming must be
// indistinguishable from never having stopped.
TENSORA_TEST(training_resumed_from_a_checkpoint_continues_at_the_same_loss) {
    const Tensor inputs  = uniform(Shape({8, 4}), -1, 1, generator());
    const Tensor targets = uniform(Shape({8, 3}), -1, 1, generator());

    const auto train = [&inputs, &targets](nn::Module& model, int steps) {
        optim::SGD optimizer(model.parameters(), {.learning_rate = static_cast<Scalar>(0.05)});
        Scalar     last = 0;
        for (int step = 0; step < steps; ++step) {
            autograd::tape().clear();
            Variable loss = loss::mse_loss(model.forward(Variable(inputs)), Variable(targets));
            last          = loss.value().flat(0);
            loss.backward();
            optimizer.step();
            optimizer.zero_grad();
        }
        return last;
    };

    const auto model = make_model();
    train(*model, 20);
    const std::string checkpoint = serialised(*model);
    const Scalar      uninterrupted = train(*model, 20);

    const auto resumed = make_model();
    load_from(*resumed, checkpoint);

    TT_CHECK(train(*resumed, 20) == uninterrupted);
}
