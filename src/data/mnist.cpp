#include "tensora/data/mnist.hpp"

#include <cstdint>
#include <fstream>
#include <vector>

namespace tensora::data {

namespace {

constexpr std::uint32_t image_magic = 0x0803;
constexpr std::uint32_t label_magic = 0x0801;
constexpr std::size_t   header_word = 4;

std::vector<unsigned char> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw Error("cannot open IDX file: " + path.string());
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::uint32_t read_be32(const std::vector<unsigned char>& bytes, std::size_t word) {
    const std::size_t at = word * header_word;
    return static_cast<std::uint32_t>(bytes[at]) << 24 |
           static_cast<std::uint32_t>(bytes[at + 1]) << 16 |
           static_cast<std::uint32_t>(bytes[at + 2]) << 8 | static_cast<std::uint32_t>(bytes[at + 3]);
}

// The magic number encodes the element type in byte 2 and the rank in byte 3,
// so checking it also pins down how many header words follow.
const std::vector<unsigned char>& validate(const std::vector<unsigned char>& bytes,
                                           std::uint32_t expected, std::size_t words,
                                           const std::filesystem::path& path) {
    if (bytes.size() < words * header_word) {
        throw Error("truncated IDX header in " + path.string());
    }
    if (read_be32(bytes, 0) != expected) {
        throw Error("bad IDX magic number in " + path.string() + ": expected " +
                    std::to_string(expected) + ", got " + std::to_string(read_be32(bytes, 0)));
    }
    return bytes;
}

} // namespace

TensorDataset load_mnist(const std::filesystem::path& images, const std::filesystem::path& labels,
                         const MnistOptions& options) {
    const std::vector<unsigned char> image_bytes =
        validate(read_file(images), image_magic, 4, images);
    const std::vector<unsigned char> label_bytes =
        validate(read_file(labels), label_magic, 2, labels);

    const auto count  = static_cast<Index>(read_be32(image_bytes, 1));
    const auto rows   = static_cast<Index>(read_be32(image_bytes, 2));
    const auto cols   = static_cast<Index>(read_be32(image_bytes, 3));
    const auto pixels = rows * cols;

    if (static_cast<Index>(read_be32(label_bytes, 1)) != count) {
        throw ShapeError("IDX image and label counts differ: " + images.string() + " has " +
                         std::to_string(count) + ", " + labels.string() + " has " +
                         std::to_string(read_be32(label_bytes, 1)));
    }
    const std::size_t image_start = 4 * header_word;
    const std::size_t label_start = 2 * header_word;
    if (image_bytes.size() != image_start + static_cast<std::size_t>(count * pixels) ||
        label_bytes.size() != label_start + static_cast<std::size_t>(count)) {
        throw Error("IDX payload size does not match its header");
    }

    Tensor      inputs(Shape{count, pixels});
    Tensor      targets(Shape{count});
    const Scalar scale = 1 / (255 * options.stddev);

    Scalar* out = inputs.data();
    for (Index i = 0; i < count * pixels; ++i) {
        out[i] = static_cast<Scalar>(image_bytes[image_start + static_cast<std::size_t>(i)]) * scale -
                 options.mean / options.stddev;
    }
    for (Index i = 0; i < count; ++i) {
        targets.data()[i] = static_cast<Scalar>(label_bytes[label_start + static_cast<std::size_t>(i)]);
    }
    return {std::move(inputs), std::move(targets)};
}

} // namespace tensora::data
