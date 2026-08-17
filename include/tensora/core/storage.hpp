#pragma once

#include "tensora/core/scalar.hpp"

#include <cstddef>

namespace tensora {

// 64 bytes: one cache line on Apple silicon and wide enough for any NEON or
// AVX-512 load the blocked backend will issue.
inline constexpr std::size_t storage_alignment = 64;

// Owns a flat, aligned buffer of Scalar. Move-only: sharing is a decision the
// Tensor makes explicitly through shared_ptr, never an accident of copying.
class Storage {
public:
    Storage() = default;
    explicit Storage(std::size_t count);
    ~Storage();

    Storage(const Storage&)            = delete;
    Storage& operator=(const Storage&) = delete;

    Storage(Storage&& other) noexcept;
    Storage& operator=(Storage&& other) noexcept;

    Scalar*       data() { return data_; }
    const Scalar* data() const { return data_; }
    std::size_t   size() const { return size_; }

    void fill(Scalar value);

private:
    void release() noexcept;

    Scalar*     data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace tensora
