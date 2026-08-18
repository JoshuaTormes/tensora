#pragma once

#include "tensora/nn/module.hpp"

#include <filesystem>
#include <iosfwd>

namespace tensora::serialize {

// On-disk layout, little-endian throughout:
//
//   "TNSR" | version u32 | scalar bytes u32 | entry count u64
//   per entry: name length u32 | name | rank u32 | extents i64[rank] | data
//
// The scalar width is part of the header because a float checkpoint and a
// double build are a silent corruption waiting to happen, not a conversion.
inline constexpr std::uint32_t state_dict_version = 1;

void save(nn::Module& module, const std::filesystem::path& path);
void load(nn::Module& module, const std::filesystem::path& path);

void write(std::ostream& out, const std::vector<nn::NamedParameter>& parameters);

// Reads every entry and validates the whole set before touching a parameter, so
// a rejected file leaves the module exactly as it was.
void read(std::istream& in, const std::vector<nn::NamedParameter>& parameters);

} // namespace tensora::serialize
