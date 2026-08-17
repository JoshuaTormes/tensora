#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/nn/transformer.hpp"
#include "tensora/ops/reduce.hpp"

#include <cmath>

using namespace tensora;
using namespace tensora::nn;

namespace {

Rng& generator() {
    static Rng rng(37);
    return rng;
}

} // namespace

TENSORA_TEST(a_transformer_block_preserves_its_input_shape) {
    autograd::tape().clear();

    TransformerBlock block(8, generator(), {.heads = 2});
    const Variable   out = block.forward(Variable(uniform(Shape({2, 5, 8}), -1, 1, generator())));

    TT_CHECK(out.shape() == Shape({2, 5, 8}));
}

TENSORA_TEST(block_parameters_are_named_after_the_structure_that_holds_them) {
    TransformerBlock block(8, generator(), {.heads = 2});

    bool has_attention_query = false;
    bool has_second_norm     = false;
    bool has_mlp_output      = false;
    for (const NamedParameter& named : block.named_parameters()) {
        has_attention_query |= named.name == "attention.query.weight";
        has_second_norm |= named.name == "norm2.bias";
        has_mlp_output |= named.name == "mlp.2.weight";
    }
    TT_CHECK(has_attention_query);
    TT_CHECK(has_second_norm);
    TT_CHECK(has_mlp_output);
}

TENSORA_TEST(the_block_stays_causal_end_to_end) {
    constexpr Index length    = 5;
    constexpr Index model_dim = 8;
    constexpr Index edited    = 2;

    TransformerBlock block(model_dim, generator(), {.heads = 2});
    Tensor           input = uniform(Shape({1, length, model_dim}), -1, 1, generator());

    autograd::tape().clear();
    const Tensor before = block.forward(Variable(input)).value().clone();

    for (Index i = 0; i < model_dim; ++i) {
        input.flat(edited * model_dim + i) += 3;
    }
    autograd::tape().clear();
    const Tensor after = block.forward(Variable(input)).value();

    for (Index position = 0; position < edited; ++position) {
        for (Index i = 0; i < model_dim; ++i) {
            TT_CHECK_NEAR(after.flat(position * model_dim + i),
                          before.flat(position * model_dim + i), 1e-5);
        }
    }
}

TENSORA_TEST(gradcheck_a_full_transformer_block) {
    TransformerBlock block(4, generator(), {.heads = 2});
    const Tensor     input = uniform(Shape({1, 3, 4}), -1, 1, generator());

    const Scalar error = test::gradcheck_parameters(block.parameters(), [&block, &input] {
        return ops::sum(block.forward(Variable(input)));
    });

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(dropout_is_the_identity_in_eval_and_keeps_the_mean_in_train) {
    autograd::tape().clear();

    Dropout       layer(static_cast<Scalar>(0.5), generator());
    const Tensor  input = ones(Shape({64, 64}));

    layer.eval();
    const Variable evaluated = layer.forward(Variable(input));
    for (Index i = 0; i < input.size(); ++i) {
        TT_CHECK_NEAR(evaluated.value().flat(i), 1, 1e-6);
    }

    layer.train();
    const Variable trained = layer.forward(Variable(input));
    Scalar         total   = 0;
    Index          zeros_seen = 0;
    for (Index i = 0; i < input.size(); ++i) {
        const Scalar value = trained.value().flat(i);
        TT_CHECK(value == 0 || std::abs(value - 2) < static_cast<Scalar>(1e-6));
        zeros_seen += value == 0;
        total += value;
    }
    // Inverted scaling keeps the expectation at 1 while roughly half is dropped.
    TT_CHECK_NEAR(total / static_cast<Scalar>(input.size()), 1, 0.05);
    TT_CHECK(zeros_seen > input.size() / 4 && zeros_seen < 3 * input.size() / 4);
}

TENSORA_TEST(dropout_rejects_a_probability_outside_its_domain) {
    TT_REQUIRE_THROWS(Dropout(1, generator()), Error);
    TT_REQUIRE_THROWS(Dropout(static_cast<Scalar>(-0.1), generator()), Error);
}
