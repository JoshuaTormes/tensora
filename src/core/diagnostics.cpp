#include "tensora/core/diagnostics.hpp"

#include <cstdio>
#include <cstdlib>

namespace tensora {

void assertion_failed(const char* expr, const char* file, int line, const char* msg) {
    std::fprintf(stderr, "tensora assertion failed: %s\n  at %s:%d\n  %s\n", expr, file, line, msg);
    std::abort();
}

} // namespace tensora
