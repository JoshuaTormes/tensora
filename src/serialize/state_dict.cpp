#include "tensora/serialize/state_dict.hpp"

#include "tensora/core/diagnostics.hpp"

#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

namespace tensora::serialize {

namespace {

constexpr char magic[4] = {'T', 'N', 'S', 'R'};

template <typename T>
void put(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T get(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw IoError("checkpoint ended in the middle of an entry");
    }
    return value;
}

const nn::NamedParameter* find(const std::vector<nn::NamedParameter>& parameters,
                               const std::string& name) {
    for (const nn::NamedParameter& candidate : parameters) {
        if (candidate.name == name) {
            return &candidate;
        }
    }
    return nullptr;
}

} // namespace

void write(std::ostream& out, const std::vector<nn::NamedParameter>& parameters) {
    out.write(magic, sizeof(magic));
    put(out, state_dict_version);
    put(out, static_cast<std::uint32_t>(sizeof(Scalar)));
    put(out, static_cast<std::uint64_t>(parameters.size()));

    for (const nn::NamedParameter& entry : parameters) {
        const Tensor& value = entry.parameter->value();
        const Shape&  shape = value.shape();

        put(out, static_cast<std::uint32_t>(entry.name.size()));
        out.write(entry.name.data(), static_cast<std::streamsize>(entry.name.size()));
        put(out, static_cast<std::uint32_t>(shape.rank()));
        for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
            put(out, static_cast<std::int64_t>(shape[axis]));
        }

        const Tensor dense = value.contiguous();
        out.write(reinterpret_cast<const char*>(dense.data()),
                  static_cast<std::streamsize>(dense.size()) *
                      static_cast<std::streamsize>(sizeof(Scalar)));
    }
    if (!out) {
        throw IoError("failed to write the checkpoint");
    }
}

void read(std::istream& in, const std::vector<nn::NamedParameter>& parameters) {
    char header[sizeof(magic)] = {};
    in.read(header, sizeof(header));
    if (!in || std::memcmp(header, magic, sizeof(magic)) != 0) {
        throw IoError("not a tensora checkpoint");
    }

    const auto version = get<std::uint32_t>(in);
    if (version != state_dict_version) {
        throw IoError("checkpoint version " + std::to_string(version) + ", expected " +
                      std::to_string(state_dict_version));
    }
    const auto scalar_bytes = get<std::uint32_t>(in);
    if (scalar_bytes != sizeof(Scalar)) {
        throw IoError("checkpoint holds " + std::to_string(scalar_bytes) +
                      "-byte scalars, this build uses " + std::to_string(sizeof(Scalar)));
    }

    const auto count = get<std::uint64_t>(in);
    if (count != parameters.size()) {
        throw IoError("checkpoint has " + std::to_string(count) + " parameters, the module has " +
                      std::to_string(parameters.size()));
    }

    std::vector<std::pair<Tensor*, Tensor>> staged;
    staged.reserve(parameters.size());

    for (std::uint64_t entry = 0; entry < count; ++entry) {
        std::string name(get<std::uint32_t>(in), '\0');
        in.read(name.data(), static_cast<std::streamsize>(name.size()));
        if (!in) {
            throw IoError("checkpoint ended inside a parameter name");
        }

        Shape      shape;
        const auto rank = get<std::uint32_t>(in);
        for (std::uint32_t axis = 0; axis < rank; ++axis) {
            shape.push_back(static_cast<Index>(get<std::int64_t>(in)));
        }

        const nn::NamedParameter* target = find(parameters, name);
        if (target == nullptr) {
            throw IoError("checkpoint holds an unknown parameter '" + name + "'");
        }
        if (!(target->parameter->value().shape() == shape)) {
            throw ShapeError("parameter '" + name + "' expects " +
                             target->parameter->value().shape().to_string() + ", checkpoint has " +
                             shape.to_string());
        }

        Tensor value(shape);
        in.read(reinterpret_cast<char*>(value.data()),
                static_cast<std::streamsize>(value.size()) *
                    static_cast<std::streamsize>(sizeof(Scalar)));
        if (!in) {
            throw IoError("checkpoint ended inside the data of '" + name + "'");
        }
        staged.emplace_back(&target->parameter->value(), std::move(value));
    }

    for (auto& [destination, value] : staged) {
        destination->copy_from(value);
    }
}

void save(nn::Module& module, const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw IoError("cannot open " + path.string() + " for writing");
    }
    write(out, module.named_parameters());
}

void load(nn::Module& module, const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw IoError("cannot open " + path.string() + " for reading");
    }
    read(in, module.named_parameters());
}

} // namespace tensora::serialize
