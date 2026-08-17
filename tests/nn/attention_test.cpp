#include "tensora_test.hpp"

#include "gradcheck/gradcheck.hpp"

#include "tensora/nn/attention.hpp"
#include "tensora/ops/reduce.hpp"

#include <cmath>
#include <vector>

using namespace tensora;
using namespace tensora::nn;

namespace {

using Inputs = const std::vector<Variable>&;

Rng& generator() {
    static Rng rng(31);
    return rng;
}

// softmax(q k^T / sqrt(d)) v, written out directly so the library version has
// something independent to agree with.
Tensor attention_by_hand(const Tensor& q, const Tensor& k, const Tensor& v) {
    const Index  length = q.extent(0);
    const Index  depth  = q.extent(1);
    const Scalar scale  = 1 / std::sqrt(static_cast<Scalar>(depth));

    Tensor out(Shape({length, depth}));
    for (Index row = 0; row < length; ++row) {
        std::vector<Scalar> weights(static_cast<std::size_t>(length));
        Scalar              peak = -std::numeric_limits<Scalar>::infinity();
        for (Index col = 0; col < length; ++col) {
            Scalar score = 0;
            for (Index i = 0; i < depth; ++i) {
                score += q.flat(row * depth + i) * k.flat(col * depth + i);
            }
            weights[static_cast<std::size_t>(col)] = score * scale;
            peak = std::max(peak, score * scale);
        }
        Scalar total = 0;
        for (Scalar& weight : weights) {
            weight = std::exp(weight - peak);
            total += weight;
        }
        for (Index i = 0; i < depth; ++i) {
            Scalar accumulated = 0;
            for (Index col = 0; col < length; ++col) {
                accumulated +=
                    weights[static_cast<std::size_t>(col)] / total * v.flat(col * depth + i);
            }
            out.data()[row * depth + i] = accumulated;
        }
    }
    return out;
}

} // namespace

TENSORA_TEST(attention_weights_form_a_distribution_on_every_row) {
    autograd::tape().clear();

    constexpr Index length = 5;
    const Attended  result = scaled_dot_product_attention(
        Variable(uniform(Shape({length, 4}), -2, 2, generator())),
        Variable(uniform(Shape({length, 4}), -2, 2, generator())),
        Variable(uniform(Shape({length, 4}), -2, 2, generator())));

    for (Index row = 0; row < length; ++row) {
        Scalar total = 0;
        for (Index col = 0; col < length; ++col) {
            const Scalar weight = result.weights.value().flat(row * length + col);
            TT_CHECK(weight >= 0);
            total += weight;
        }
        TT_CHECK_NEAR(total, 1, 1e-4);
    }
}

TENSORA_TEST(single_head_attention_matches_a_direct_implementation) {
    autograd::tape().clear();

    const Tensor q = uniform(Shape({4, 3}), -1, 1, generator());
    const Tensor k = uniform(Shape({4, 3}), -1, 1, generator());
    const Tensor v = uniform(Shape({4, 3}), -1, 1, generator());

    const Variable out      = scaled_dot_product_attention(Variable(q), Variable(k), Variable(v)).output;
    const Tensor   expected = attention_by_hand(q, k, v);

    for (Index i = 0; i < expected.size(); ++i) {
        TT_CHECK_NEAR(out.value().flat(i), expected.flat(i), 1e-5);
    }
}

TENSORA_TEST(the_causal_mask_blocks_every_future_position) {
    autograd::tape().clear();

    constexpr Index length = 4;
    const Tensor    mask   = causal_mask(length);
    const Attended  result = scaled_dot_product_attention(
        Variable(uniform(Shape({length, 3}), -2, 2, generator())),
        Variable(uniform(Shape({length, 3}), -2, 2, generator())),
        Variable(uniform(Shape({length, 3}), -2, 2, generator())), &mask);

    for (Index row = 0; row < length; ++row) {
        for (Index col = row + 1; col < length; ++col) {
            TT_CHECK_NEAR(result.weights.value().flat(row * length + col), 0, 1e-6);
        }
    }
}

// The bug this catches is future leakage: if the mask is off by one or applied
// after the softmax, editing a later token changes an earlier output.
TENSORA_TEST(editing_a_token_leaves_every_earlier_output_untouched) {
    constexpr Index length    = 6;
    constexpr Index model_dim = 8;
    constexpr Index edited    = 3;

    MultiHeadAttention attention(model_dim, 2, generator(), true);

    Tensor input = uniform(Shape({1, length, model_dim}), -1, 1, generator());

    autograd::tape().clear();
    const Tensor before = attention.forward(Variable(input)).value().clone();

    for (Index i = 0; i < model_dim; ++i) {
        input.flat(edited * model_dim + i) += 5;
    }
    autograd::tape().clear();
    const Tensor after = attention.forward(Variable(input)).value();

    for (Index position = 0; position < edited; ++position) {
        for (Index i = 0; i < model_dim; ++i) {
            TT_CHECK_NEAR(after.flat(position * model_dim + i),
                          before.flat(position * model_dim + i), 1e-5);
        }
    }
    // And the edited position itself must actually have moved, or the test above
    // would pass for a layer that ignores its input entirely.
    Scalar drift = 0;
    for (Index i = 0; i < model_dim; ++i) {
        drift += std::abs(after.flat(edited * model_dim + i) - before.flat(edited * model_dim + i));
    }
    TT_CHECK(drift > static_cast<Scalar>(1e-3));
}

TENSORA_TEST(gradcheck_scaled_dot_product_attention) {
    const Tensor mask  = causal_mask(4);
    const Scalar error = test::gradcheck(
        [&mask](Inputs v) { return scaled_dot_product_attention(v[0], v[1], v[2], &mask).output; },
        {uniform(Shape({4, 3}), -1, 1, generator()), uniform(Shape({4, 3}), -1, 1, generator()),
         uniform(Shape({4, 3}), -1, 1, generator())},
        generator());

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(gradcheck_multi_head_attention_parameters) {
    MultiHeadAttention attention(4, 2, generator(), true);
    const Tensor       input = uniform(Shape({2, 3, 4}), -1, 1, generator());

    const Scalar error = test::gradcheck_parameters(attention.parameters(), [&attention, &input] {
        return ops::sum(attention.forward(Variable(input)));
    });

    TT_CHECK_NEAR(error, 0, test::gradcheck_tolerance);
}

TENSORA_TEST(multi_head_attention_validates_its_geometry) {
    TT_REQUIRE_THROWS(MultiHeadAttention(6, 4, generator()), ShapeError);

    MultiHeadAttention attention(4, 2, generator());
    autograd::tape().clear();
    TT_REQUIRE_THROWS(attention.forward(Variable(zeros(Shape({2, 3})))), ShapeError);
}
