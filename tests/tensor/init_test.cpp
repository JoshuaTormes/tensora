#include "tensora_test.hpp"

#include "tensora/tensor/factory.hpp"
#include "tensora/tensor/init.hpp"

using namespace tensora;

namespace {

// Empirical variance about zero — the initialisers are zero-mean by
// construction, so this is exactly the quantity the theory predicts.
double variance_about_zero(const Tensor& t) {
    double squared = 0;
    for (Index i = 0; i < t.size(); ++i) {
        const double value = static_cast<double>(t.flat(i));
        squared += value * value;
    }
    return squared / static_cast<double>(t.size());
}

constexpr Index fan_in     = 200;
constexpr Index fan_out    = 300;
constexpr double relative  = 0.05;

} // namespace

TENSORA_TEST(fan_reads_the_last_two_extents) {
    const Fan fan = fan_of(Shape{7, 11});
    TT_CHECK_EQ(fan.in, 7);
    TT_CHECK_EQ(fan.out, 11);

    const Fan vector_fan = fan_of(Shape{5});
    TT_CHECK_EQ(vector_fan.in, 5);
    TT_CHECK_EQ(vector_fan.out, 5);

    TT_REQUIRE_THROWS(fan_of(Shape{}), ShapeError);
}

TENSORA_TEST(xavier_uniform_hits_its_target_variance) {
    Rng    rng(1);
    Tensor weight = zeros(Shape{fan_in, fan_out});
    xavier_uniform(weight, rng);

    const double expected = 2.0 / static_cast<double>(fan_in + fan_out);
    TT_CHECK_NEAR(variance_about_zero(weight), expected, expected * relative);
}

TENSORA_TEST(xavier_normal_hits_its_target_variance) {
    Rng    rng(2);
    Tensor weight = zeros(Shape{fan_in, fan_out});
    xavier_normal(weight, rng);

    const double expected = 2.0 / static_cast<double>(fan_in + fan_out);
    TT_CHECK_NEAR(variance_about_zero(weight), expected, expected * relative);
}

TENSORA_TEST(kaiming_uniform_hits_its_target_variance) {
    Rng    rng(3);
    Tensor weight = zeros(Shape{fan_in, fan_out});
    kaiming_uniform(weight, rng);

    const double expected = 2.0 / static_cast<double>(fan_in);
    TT_CHECK_NEAR(variance_about_zero(weight), expected, expected * relative);
}

TENSORA_TEST(kaiming_normal_hits_its_target_variance) {
    Rng    rng(4);
    Tensor weight = zeros(Shape{fan_in, fan_out});
    kaiming_normal(weight, rng);

    const double expected = 2.0 / static_cast<double>(fan_in);
    TT_CHECK_NEAR(variance_about_zero(weight), expected, expected * relative);
}
