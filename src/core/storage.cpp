#include "tensora/core/storage.hpp"

#include <algorithm>
#include <new>
#include <utility>

namespace tensora {

Storage::Storage(std::size_t count) : size_(count) {
    if (count == 0) {
        return;
    }
    data_ = static_cast<Scalar*>(
        ::operator new(count * sizeof(Scalar), std::align_val_t{storage_alignment}));
    std::fill_n(data_, count, Scalar{0});
}

Storage::~Storage() { release(); }

Storage::Storage(Storage&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

Storage& Storage::operator=(Storage&& other) noexcept {
    if (this != &other) {
        release();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void Storage::fill(Scalar value) { std::fill_n(data_, size_, value); }

void Storage::release() noexcept {
    if (data_ != nullptr) {
        ::operator delete(data_, std::align_val_t{storage_alignment});
        data_ = nullptr;
    }
    size_ = 0;
}

} // namespace tensora
