#include "tensora_test.hpp"

#include "tensora/tensor/factory.hpp"

using namespace tensora;

TENSORA_TEST(same_seed_reproduces_the_same_sequence) {
    Rng a(42);
    Rng b(42);
    for (int i = 0; i < 32; ++i) {
        TT_CHECK_EQ(a.uniform(-1, 1), b.uniform(-1, 1));
    }
}

TENSORA_TEST(different_seeds_diverge) {
    Rng  a(1);
    Rng  b(2);
    bool any_different = false;
    for (int i = 0; i < 32; ++i) {
        any_different = any_different || a.uniform(-1, 1) != b.uniform(-1, 1);
    }
    TT_CHECK(any_different);
}

TENSORA_TEST(uniform_stays_inside_its_bounds) {
    Rng          rng(7);
    const Tensor t = uniform(Shape{1000}, Scalar{-2}, Scalar{3}, rng);
    for (Index i = 0; i < t.size(); ++i) {
        TT_CHECK(t.flat(i) >= Scalar{-2} && t.flat(i) <= Scalar{3});
    }
}

TENSORA_TEST(normal_matches_its_requested_moments) {
    Rng          rng(11);
    const Tensor t = normal(Shape{100000}, Scalar{1}, Scalar{2}, rng);

    double sum = 0;
    for (Index i = 0; i < t.size(); ++i) {
        sum += static_cast<double>(t.flat(i));
    }
    const double mean = sum / static_cast<double>(t.size());

    double squared = 0;
    for (Index i = 0; i < t.size(); ++i) {
        const double centred = static_cast<double>(t.flat(i)) - mean;
        squared += centred * centred;
    }
    const double variance = squared / static_cast<double>(t.size());

    TT_CHECK_NEAR(mean, 1.0, 0.05);
    TT_CHECK_NEAR(variance, 4.0, 0.2);
}

TENSORA_TEST(index_stays_in_range) {
    Rng rng(3);
    for (int i = 0; i < 100; ++i) {
        TT_CHECK(rng.index(5) < 5);
    }
}
