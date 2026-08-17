#include "tensora_test.hpp"

#include "tensora/data/mnist.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace tensora;
using namespace tensora::data;

namespace {

void put_be32(std::vector<unsigned char>& bytes, std::uint32_t value) {
    bytes.push_back(static_cast<unsigned char>(value >> 24));
    bytes.push_back(static_cast<unsigned char>(value >> 16));
    bytes.push_back(static_cast<unsigned char>(value >> 8));
    bytes.push_back(static_cast<unsigned char>(value));
}

void write_bytes(const std::filesystem::path& path, const std::vector<unsigned char>& bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

// A two-image, 2x2 IDX pair: small enough to assert every value by hand.
struct Fixture {
    Fixture() {
        directory = std::filesystem::temp_directory_path() / "tensora_mnist_test";
        std::filesystem::create_directories(directory);
        images = directory / "images.idx";
        labels = directory / "labels.idx";

        std::vector<unsigned char> image_bytes;
        put_be32(image_bytes, 0x0803);
        put_be32(image_bytes, 2);
        put_be32(image_bytes, 2);
        put_be32(image_bytes, 2);
        for (const int pixel : {0, 255, 128, 0, 255, 255, 0, 0}) {
            image_bytes.push_back(static_cast<unsigned char>(pixel));
        }
        write_bytes(images, image_bytes);

        std::vector<unsigned char> label_bytes;
        put_be32(label_bytes, 0x0801);
        put_be32(label_bytes, 2);
        label_bytes.push_back(3);
        label_bytes.push_back(7);
        write_bytes(labels, label_bytes);
    }

    ~Fixture() { std::filesystem::remove_all(directory); }

    Fixture(const Fixture&)            = delete;
    Fixture& operator=(const Fixture&) = delete;

    std::filesystem::path directory;
    std::filesystem::path images;
    std::filesystem::path labels;
};

} // namespace

TENSORA_TEST(idx_reader_produces_flattened_normalised_examples) {
    const Fixture       fixture;
    const TensorDataset dataset = load_mnist(fixture.images, fixture.labels);

    TT_CHECK_EQ(dataset.size(), 2);
    TT_CHECK(dataset.inputs().shape() == Shape({2, 4}));
    TT_CHECK(dataset.targets().shape() == Shape({2}));

    const MnistOptions options;
    const Scalar       black = -options.mean / options.stddev;
    const Scalar       white = (1 - options.mean) / options.stddev;

    TT_CHECK_NEAR(dataset.inputs().flat(0), black, 1e-5);
    TT_CHECK_NEAR(dataset.inputs().flat(1), white, 1e-5);
    TT_CHECK_NEAR(dataset.targets().flat(0), 3, 1e-6);
    TT_CHECK_NEAR(dataset.targets().flat(1), 7, 1e-6);

    const Sample sample = dataset.get(1);
    TT_CHECK(sample.input.shape() == Shape({4}));
    TT_CHECK(sample.target.shape() == Shape({}));
    TT_CHECK_NEAR(sample.target.flat(0), 7, 1e-6);
}

TENSORA_TEST(idx_reader_rejects_a_bad_magic_number) {
    const Fixture fixture;
    TT_REQUIRE_THROWS(load_mnist(fixture.labels, fixture.labels), Error);
}

TENSORA_TEST(idx_reader_rejects_a_missing_file) {
    const Fixture fixture;
    TT_REQUIRE_THROWS(load_mnist(fixture.directory / "absent.idx", fixture.labels), Error);
}
