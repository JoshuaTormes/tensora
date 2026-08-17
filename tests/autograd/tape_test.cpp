#include "tensora_test.hpp"

#include "autograd/manual_ops.hpp"

using namespace tensora;
using namespace tensora::autograd;
using namespace tensora::testing;

TENSORA_TEST(reverse_sweep_matches_the_analytic_gradient) {
    tape().clear();

    // y = (a*b + a) * c  =>  dy/da = (b+1)*c, dy/db = a*c, dy/dc = a*b + a
    const Variable a = leaf(2);
    const Variable b = leaf(3);
    const Variable c = leaf(4);

    const Variable y = mul(add(mul(a, b), a), c);
    TT_CHECK_NEAR(y.value().flat(0), 32.0, 1e-6);

    y.backward();
    TT_CHECK_NEAR(a.grad().flat(0), 16.0, 1e-6);
    TT_CHECK_NEAR(b.grad().flat(0), 8.0, 1e-6);
    TT_CHECK_NEAR(c.grad().flat(0), 8.0, 1e-6);
}

TENSORA_TEST(repeated_use_of_a_value_accumulates_its_gradient) {
    tape().clear();

    // y = x*x. Assigning instead of accumulating would yield x, not 2x — this
    // is the single most common defect in a hand-written autodiff engine.
    const Variable x = leaf(5);
    const Variable y = mul(x, x);

    y.backward();
    TT_CHECK_NEAR(y.value().flat(0), 25.0, 1e-6);
    TT_CHECK_NEAR(x.grad().flat(0), 10.0, 1e-6);
}

TENSORA_TEST(diamond_graph_sums_both_paths) {
    tape().clear();

    // z = 3x, w = x*x, out = z + w  =>  d(out)/dx = 3 + 2x
    const Variable x   = leaf(4);
    const Variable z   = mul(x, leaf(3));
    const Variable w   = mul(x, x);
    const Variable out = add(z, w);

    out.backward();
    TT_CHECK_NEAR(out.value().flat(0), 28.0, 1e-6);
    TT_CHECK_NEAR(x.grad().flat(0), 11.0, 1e-6);
}

TENSORA_TEST(deep_chain_propagates_through_every_node) {
    tape().clear();

    // y = x^8 by repeated squaring => dy/dx = 8x^7; at x = 1 that is 8.
    Variable       x = leaf(1);
    const Variable a = mul(x, x);
    const Variable b = mul(a, a);
    const Variable y = mul(b, b);

    y.backward();
    TT_CHECK_NEAR(y.value().flat(0), 1.0, 1e-6);
    TT_CHECK_NEAR(x.grad().flat(0), 8.0, 1e-6);
}

TENSORA_TEST(gradients_flow_through_tensors_not_just_scalars) {
    tape().clear();

    const Variable x = Variable::parameter(from_data(Shape{2, 2}, {1, 2, 3, 4}));
    const Variable y = mul(x, x);

    y.backward();
    for (Index i = 0; i < x.size(); ++i) {
        TT_CHECK_NEAR(x.grad().flat(i), 2.0 * static_cast<double>(x.value().flat(i)), 1e-6);
    }
}

TENSORA_TEST(no_grad_guard_stops_the_tape_from_growing) {
    tape().clear();

    const Variable x    = leaf(2);
    const std::size_t before = tape().size();
    {
        const NoGradGuard guard;
        const Variable    y = mul(x, x);
        TT_CHECK(!y.requires_grad());
    }
    TT_CHECK_EQ(tape().size(), before);
    TT_CHECK(tape().recording());
}

TENSORA_TEST(no_grad_guard_restores_the_previous_state) {
    tape().set_recording(false);
    {
        const NoGradGuard guard;
    }
    TT_CHECK(!tape().recording());
    tape().set_recording(true);
}

TENSORA_TEST(steady_state_training_loop_stops_allocating_tape_nodes) {
    tape().clear();

    std::size_t settled = 0;
    for (int iteration = 0; iteration < 200; ++iteration) {
        tape().clear();
        const Variable x = leaf(2);
        const Variable w = leaf(3);
        const Variable y = add(mul(x, w), mul(x, x));
        y.backward();

        // The arena grows only while warming up; after that it is pure reuse.
        if (iteration == 10) {
            settled = tape().allocation_count();
        }
    }
    TT_CHECK(settled > 0);
    TT_CHECK_EQ(tape().allocation_count(), settled);
}

TENSORA_TEST(clear_resets_the_node_count) {
    tape().clear();
    const Variable x = leaf(1);
    (void)mul(x, x);
    TT_CHECK(tape().size() > 0);
    tape().clear();
    TT_CHECK_EQ(tape().size(), std::size_t{0});
}

TENSORA_TEST(backward_on_a_detached_value_is_an_error) {
    tape().clear();
    const Variable detached(zeros(Shape{1}));
    TT_CHECK(!detached.requires_grad());
    TT_REQUIRE_THROWS(detached.backward(), Error);
}

TENSORA_TEST(reading_a_gradient_before_backward_is_an_error) {
    tape().clear();
    const Variable x = leaf(1);
    TT_CHECK(!x.has_grad());
    TT_REQUIRE_THROWS(x.grad(), Error);
}
