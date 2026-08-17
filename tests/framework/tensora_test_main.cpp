// =============================================================================
// tensora_test_main.cpp — runner shared by every test executable.
// =============================================================================

#include "tensora_test.hpp"

#include <cstdio>

int main() {
    using namespace tensora::test;

    const auto& cases  = registry().cases();
    int         failed = 0;

    for (const TestCase& tc : cases) {
        TestContext ctx;
        ctx.name = tc.name;
        std::printf("[ RUN  ] %s\n", tc.name);

        try {
            tc.fn(ctx);
        } catch (const AbortTest&) {
            // Already reported by TT_REQUIRE.
        } catch (const std::exception& e) {
            report_failure(ctx, tc.file, tc.line, std::string("unexpected exception: ") + e.what());
        } catch (...) {
            report_failure(ctx, tc.file, tc.line, "unexpected non-standard exception");
        }

        if (ctx.failed_checks == 0) {
            std::printf("[  OK  ] %s\n", tc.name);
        } else {
            std::printf("[ FAIL ] %s (%d failed checks)\n", tc.name, ctx.failed_checks);
            ++failed;
        }
    }

    std::printf("\n%zu tests, %d failed\n", cases.size(), failed);
    return failed == 0 ? 0 : 1;
}
