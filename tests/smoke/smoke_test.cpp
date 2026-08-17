#include "tensora_test.hpp"

#include "tensora/version.hpp"

TENSORA_TEST(library_links_and_reports_version) {
    const tensora::Version v = tensora::version();
    TT_CHECK_EQ(v.major, 0);
    TT_CHECK_EQ(v.minor, 1);
    TT_CHECK_EQ(v.patch, 0);
    TT_CHECK(tensora::version_string() != nullptr);
}

TENSORA_TEST(harness_reports_near_comparisons) {
    TT_CHECK_NEAR(0.1 + 0.2, 0.3, 1e-9);
    TT_CHECK(true);
}
