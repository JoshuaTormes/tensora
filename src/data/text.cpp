#include "tensora/data/text.hpp"

#include "tensora/tensor/factory.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>

namespace tensora::data {

namespace {

constexpr std::size_t byte_values = 256;

std::size_t slot(char symbol) { return static_cast<unsigned char>(symbol); }

Tensor to_tensor(std::span<const Index> tokens) {
    Tensor out(Shape{static_cast<Index>(tokens.size())});
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        out.data()[i] = static_cast<Scalar>(tokens[i]);
    }
    return out;
}

} // namespace

CharVocabulary::CharVocabulary(std::string_view corpus) : lookup_(byte_values, -1) {
    if (corpus.empty()) {
        throw Error("cannot build a vocabulary from an empty corpus");
    }
    std::vector<bool> present(byte_values, false);
    for (const char symbol : corpus) {
        present[slot(symbol)] = true;
    }
    for (std::size_t byte = 0; byte < byte_values; ++byte) {
        if (present[byte]) {
            lookup_[byte] = static_cast<Index>(symbols_.size());
            symbols_.push_back(static_cast<char>(byte));
        }
    }
}

Index CharVocabulary::encode(char symbol) const {
    const Index token = lookup_[slot(symbol)];
    if (token < 0) {
        throw IndexError("character not present in the corpus vocabulary");
    }
    return token;
}

char CharVocabulary::decode(Index token) const {
    if (token < 0 || token >= size()) {
        throw IndexError("token " + std::to_string(token) + " outside the vocabulary");
    }
    return symbols_[static_cast<std::size_t>(token)];
}

std::vector<Index> CharVocabulary::encode_all(std::string_view text) const {
    std::vector<Index> tokens;
    tokens.reserve(text.size());
    for (const char symbol : text) {
        tokens.push_back(encode(symbol));
    }
    return tokens;
}

std::string CharVocabulary::decode_all(std::span<const Index> tokens) const {
    std::string text;
    text.reserve(tokens.size());
    for (const Index token : tokens) {
        text.push_back(decode(token));
    }
    return text;
}

TextDataset::TextDataset(std::vector<Index> tokens, Index context)
    : tokens_(std::move(tokens)), context_(context) {
    if (context <= 0) {
        throw Error("text context length must be positive");
    }
    if (static_cast<Index>(tokens_.size()) < context + 1) {
        throw Error("corpus is shorter than one context window plus its target");
    }
}

Index TextDataset::size() const {
    return static_cast<Index>(tokens_.size()) - context_;
}

Sample TextDataset::get(Index index) const {
    if (index < 0 || index >= size()) {
        throw IndexError("text window index out of range: " + std::to_string(index));
    }
    const std::span<const Index> window(tokens_);
    const auto                   at = static_cast<std::size_t>(index);
    return {to_tensor(window.subspan(at, static_cast<std::size_t>(context_))),
            to_tensor(window.subspan(at + 1, static_cast<std::size_t>(context_)))};
}

TextSplit split_text(const std::vector<Index>& tokens, Index context, Scalar train_fraction) {
    if (train_fraction <= 0 || train_fraction >= 1) {
        throw Error("train_fraction must lie strictly between 0 and 1");
    }
    const auto cut = static_cast<std::size_t>(static_cast<Scalar>(tokens.size()) * train_fraction);
    return {TextDataset({tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(cut)},
                        context),
            TextDataset({tokens.begin() + static_cast<std::ptrdiff_t>(cut), tokens.end()},
                        context)};
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw Error("cannot open text corpus: " + path.string());
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

} // namespace tensora::data
