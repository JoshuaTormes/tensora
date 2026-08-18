// =============================================================================
// tensora_test_main.cpp — runner shared by every test executable.
// =============================================================================

#include "tensora_test.hpp"

#include "tensora/backend/accelerate.hpp"
#include "tensora/backend/blocked.hpp"
#include "tensora/backend/reference.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

// TENSORA_BACKEND lets CTest replay the whole suite under every backend, which
// is how the fast kernels stay pinned to the reference implementation. Unset
// means the library default.
bool select_backend() {
    const char* choice = std::getenv("TENSORA_BACKEND");
    if (choice == nullptr) {
        return true;
    }
    if (std::strcmp(choice, "reference") == 0) {
        tensora::backend::set(std::make_unique<tensora::backend::ReferenceBackend>());
        return true;
    }
    if (std::strcmp(choice, "blocked") == 0) {
        tensora::backend::set(std::make_unique<tensora::backend::BlockedBackend>());
        return true;
    }
    if (std::strcmp(choice, "blocked1") == 0) {
        tensora::backend::set(std::make_unique<tensora::backend::BlockedBackend>(1));
        return true;
    }
#if TENSORA_HAS_ACCELERATE
    if (std::strcmp(choice, "accelerate") == 0) {
        tensora::backend::set(std::make_unique<tensora::backend::AccelerateBackend>());
        return true;
    }
#endif
    std::printf("unknown TENSORA_BACKEND '%s'\n", choice);
    return false;
}

} // namespace

int main() {
    using namespace tensora::test;

    if (!select_backend()) {
        return 2;
    }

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
