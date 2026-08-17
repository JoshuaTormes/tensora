#pragma once

#include <stdexcept>
#include <string>

namespace tensora {

// Misuse of the public API throws; a broken internal invariant aborts. Keeping
// that line sharp is what makes TENSORA_ASSERT safe to compile out in release.
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ShapeError : public Error {
public:
    using Error::Error;
};

class IndexError : public Error {
public:
    using Error::Error;
};

class IoError : public Error {
public:
    using Error::Error;
};

[[noreturn]] void assertion_failed(const char* expr, const char* file, int line, const char* msg);

} // namespace tensora

#if TENSORA_DEBUG
#define TENSORA_ASSERT(expr, msg)                                                                  \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            ::tensora::assertion_failed(#expr, __FILE__, __LINE__, (msg));                         \
        }                                                                                          \
    } while (false)
#else
#define TENSORA_ASSERT(expr, msg) ((void)0)
#endif
