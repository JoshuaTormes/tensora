#include "tensora_test.hpp"

// The aggregator has to compile on its own: it is the surface users include.
#include "tensora/tensora.hpp"

TENSORA_TEST(library_links_and_reports_version) {
    const tensora::Version v = tensora::version();
    TT_CHECK_EQ(v.major, 0);
    TT_CHECK_EQ(v.minor, 1);
    TT_CHECK_EQ(v.patch, 0);
    TT_CHECK(tensora::version_string() != nullptr);
}

TENSORA_TEST(the_aggregator_exposes_the_whole_surface) {
    const tensora::Tensor tensor = tensora::zeros(tensora::Shape({2, 2}));
    tensora::nn::Sequential model;
    tensora::Rng rng(1);
    model.emplace<tensora::nn::Linear>(2, 2, rng);

    tensora::autograd::tape().clear();
    const tensora::Variable out = model.forward(tensora::Variable(tensor));

    TT_CHECK(out.shape() == tensora::Shape({2, 2}));
    TT_CHECK(tensora::backend::current().name() != nullptr);
}

TENSORA_TEST(harness_reports_near_comparisons) {
    TT_CHECK_NEAR(0.1 + 0.2, 0.3, 1e-9);
    TT_CHECK(true);
}
