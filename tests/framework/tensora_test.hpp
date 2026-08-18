#pragma once

// =============================================================================
// tensora_test.hpp — minimal, dependency-free test harness for Tensora.
//
// The project forbids heavy third-party test frameworks (spec R1.6), so this is
// a tiny self-contained one.
//
//     TENSORA_TEST(addition_works) {
//         TT_CHECK_EQ(2 + 2, 4);
//         TT_CHECK_NEAR(0.1 + 0.2, 0.3, 1e-9);
//         TT_REQUIRE(ptr != nullptr);   // aborts this test only
//     }
//
// Checks are non-fatal so one run surfaces as many problems as possible;
// TT_REQUIRE* abort the current test when continuing would be meaningless.
// Comparison macros copy their operands rather than bind references to them: a
// reference into a temporary would dangle before the comparison runs.
// =============================================================================

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace tensora::test {

// Thrown by TT_REQUIRE* to abort the current test only; caught by the runner.
struct AbortTest {};

struct TestContext {
    int         failed_checks = 0;
    const char* name          = "";
};

using TestFn = void (*)(TestContext&);

struct TestCase {
    const char* name;
    const char* file;
    int         line;
    TestFn      fn;
};

class Registry {
public:
    int add(const TestCase& tc) {
        cases_.push_back(tc);
        return 0;
    }
    const std::vector<TestCase>& cases() const { return cases_; }

private:
    std::vector<TestCase> cases_;
};

inline Registry& registry() {
    static Registry instance;
    return instance;
}

template <typename T>
std::string to_text(const T& value) {
    std::ostringstream out;
    out.precision(17);
    out << value;
    return out.str();
}

inline void report_failure(TestContext& ctx, const char* file, int line, const std::string& what) {
    ++ctx.failed_checks;
    std::printf("  [FAIL] %s:%d\n         %s\n", file, line, what.c_str());
}

template <typename A, typename B>
bool near(const A& a, const B& b, double tol) {
    const double diff = std::abs(static_cast<double>(a) - static_cast<double>(b));
    return std::isfinite(diff) && diff <= tol;
}

} // namespace tensora::test

#define TENSORA_TEST(test_name)                                                                    \
    static void test_name(::tensora::test::TestContext&);                                          \
    [[maybe_unused]] static const int test_name##_registered =                                     \
        ::tensora::test::registry().add({#test_name, __FILE__, __LINE__, &test_name});             \
    static void test_name([[maybe_unused]] ::tensora::test::TestContext& tt_ctx)

#define TT_CHECK(expr)                                                                             \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            ::tensora::test::report_failure(tt_ctx, __FILE__, __LINE__, "expected: " #expr);       \
        }                                                                                          \
    } while (false)

#define TT_CHECK_EQ(lhs, rhs)                                                                      \
    do {                                                                                           \
        const auto  tt_a = (lhs);                                                                  \
        const auto  tt_b = (rhs);                                                                  \
        if (!(tt_a == tt_b)) {                                                                     \
            ::tensora::test::report_failure(                                                       \
                tt_ctx, __FILE__, __LINE__,                                                        \
                #lhs " == " #rhs "  (got " + ::tensora::test::to_text(tt_a) + " vs " +             \
                    ::tensora::test::to_text(tt_b) + ")");                                         \
        }                                                                                          \
    } while (false)

#define TT_CHECK_NEAR(lhs, rhs, tol)                                                               \
    do {                                                                                           \
        const auto  tt_a = (lhs);                                                                  \
        const auto  tt_b = (rhs);                                                                  \
        if (!::tensora::test::near(tt_a, tt_b, (tol))) {                                           \
            ::tensora::test::report_failure(                                                       \
                tt_ctx, __FILE__, __LINE__,                                                        \
                #lhs " ~= " #rhs "  (got " + ::tensora::test::to_text(tt_a) + " vs " +             \
                    ::tensora::test::to_text(tt_b) + ", tol " + ::tensora::test::to_text(tol) +    \
                    ")");                                                                          \
        }                                                                                          \
    } while (false)

#define TT_REQUIRE(expr)                                                                           \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            ::tensora::test::report_failure(tt_ctx, __FILE__, __LINE__,                            \
                                            "required: " #expr);                                   \
            throw ::tensora::test::AbortTest{};                                                    \
        }                                                                                          \
    } while (false)

#define TT_REQUIRE_THROWS(expr, exception_type)                                                    \
    do {                                                                                           \
        bool tt_threw = false;                                                                     \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const exception_type&) {                                                          \
            tt_threw = true;                                                                       \
        }                                                                                          \
        if (!tt_threw) {                                                                           \
            ::tensora::test::report_failure(tt_ctx, __FILE__, __LINE__,                            \
                                            #expr " should throw " #exception_type);               \
        }                                                                                          \
    } while (false)
