#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/nn/embedding.hpp"
#include "tensora/ops/indexing.hpp"
#include "tensora/ops/reduce.hpp"

using namespace tensora;
using namespace tensora::nn;

namespace {

using Inputs = const std::vector<Variable>&;

Rng& generator() {
    static Rng rng(29);
    return rng;
}

} // namespace

TENSORA_TEST(embedding_returns_the_selected_rows_with_a_trailing_dim_axis) {
    autograd::tape().clear();

    Embedding    table(6, 3, generator());
    const Tensor tokens = from_data(Shape({2, 4}), {0, 1, 2, 3, 5, 5, 0, 4});
    const Variable out  = table.lookup(tokens);

    TT_CHECK(out.shape() == Shape({2, 4, 3}));

    const Tensor& weight = table.named_parameters().front().parameter->value();
    for (Index position = 0; position < tokens.size(); ++position) {
        const auto token = static_cast<Index>(tokens.flat(position));
        for (Index i = 0; i < 3; ++i) {
            TT_CHECK_NEAR(out.value().flat(position * 3 + i), weight.flat(token * 3 + i), 1e-6);
        }
    }
}

TENSORA_TEST(the_embedding_gradient_is_a_scatter_add) {
    autograd::tape().clear();

    Embedding  table(4, 2, generator());
    // Token 1 appears three times, token 3 once, tokens 0 and 2 never.
    ops::sum(table.lookup(from_data(Shape{4}, {1, 1, 3, 1}))).backward();

    const Tensor& gradient = table.named_parameters().front().parameter->grad();
    for (Index i = 0; i < 2; ++i) {
        TT_CHECK_NEAR(gradient.flat(0 * 2 + i), 0, 1e-6);
        TT_CHECK_NEAR(gradient.flat(1 * 2 + i), 3, 1e-6);
        TT_CHECK_NEAR(gradient.flat(2 * 2 + i), 0, 1e-6);
        TT_CHECK_NEAR(gradient.flat(3 * 2 + i), 1, 1e-6);
    }
}

TENSORA_TEST(gradcheck_embedding_table) {
    const Tensor tokens = from_data(Shape{5}, {2, 0, 3, 3, 1});
    const Scalar error  = test::gradcheck(
        [&tokens](Inputs v) { return ops::gather(v[0], tokens); },
        {uniform(Shape({4, 3}), -1, 1, generator())}, generator());

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(embedding_rejects_a_token_outside_the_vocabulary) {
    autograd::tape().clear();

    Embedding table(3, 2, generator());
    TT_REQUIRE_THROWS(table.lookup(from_data(Shape{2}, {0, 9})), IndexError);
}
