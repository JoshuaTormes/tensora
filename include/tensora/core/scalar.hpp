#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace tensora {

#if TENSORA_DOUBLE_PRECISION
using Scalar = double;
#else
using Scalar = float;
#endif

// Signed on purpose: strides go negative under reverse views, and mixing
// unsigned sizes into index arithmetic is where off-by-one bugs hide.
using Index = std::int64_t;

inline constexpr Scalar scalar_eps = std::numeric_limits<Scalar>::epsilon();

// Tolerance for "these two computations should agree" checks. Finite-difference
// gradient checking needs the double build to be meaningful (spec R11.2).
#if TENSORA_DOUBLE_PRECISION
inline constexpr double compare_tolerance = 1e-12;
#else
inline constexpr double compare_tolerance = 1e-5;
#endif

} // namespace tensora
