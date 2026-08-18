#pragma once

#include "tensora/data/dataset.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tensora::data {

// Character-level vocabulary derived from the corpus itself: no fixed alphabet,
// no unknown token, and decoding is exact by construction.
class CharVocabulary {
public:
    explicit CharVocabulary(std::string_view corpus);

    Index size() const { return static_cast<Index>(symbols_.size()); }

    Index encode(char symbol) const;
    char  decode(Index token) const;

    std::vector<Index> encode_all(std::string_view text) const;
    std::string        decode_all(std::span<const Index> tokens) const;

private:
    std::vector<char>  symbols_;
    std::vector<Index> lookup_;
};

// Sliding windows over the token stream: the target is the input shifted by one,
// so a single forward pass supervises every position in the context at once.
class TextDataset final : public Dataset {
public:
    TextDataset(std::vector<Index> tokens, Index context);

    Index  size() const override;
    Sample get(Index index) const override;

    Index context() const { return context_; }

private:
    std::vector<Index> tokens_;
    Index              context_;
};

struct TextSplit {
    TextDataset train;
    TextDataset validation;
};

// Split by position rather than at random: validation must come from text the
// model has not seen, and shuffled windows would overlap the training ones.
TextSplit split_text(const std::vector<Index>& tokens, Index context, Scalar train_fraction);

std::string read_text(const std::filesystem::path& path);

} // namespace tensora::data
