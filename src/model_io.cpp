/**
 * @file model_io.cpp
 * @brief Implementation of versioned binary model persistence.
 */
#include "model_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ecg {
namespace {

constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kEndianMarker = 0x01020304u;
constexpr char kMagic[8] = {'E', 'C', 'G', 'M', 'L', 'M', 'D', '1'};
constexpr std::size_t kChecksumSize = 8;
constexpr std::size_t kMaxLayers = 16;
constexpr std::uint32_t kMaxDimension = 1000000u;

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<std::uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 8u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 16u) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 24u) & 0xFFu));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFu));
    }
}

void append_f32(std::vector<std::uint8_t>& out, float value) {
    static_assert(sizeof(float) == 4, "ECGML model format requires 32-bit float");
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(out, bits);
}

class Cursor {
public:
    Cursor(const std::vector<std::uint8_t>& data, std::size_t limit)
        : data_(data), limit_(limit) {}

    std::size_t offset() const { return offset_; }

    void require(std::size_t count, const char* what) const {
        if (count > limit_ - offset_) {
            throw std::runtime_error(std::string("model file truncated or corrupt: ") + what);
        }
    }

    std::uint32_t read_u32(const char* what) {
        require(4, what);
        const std::uint8_t* p = data_.data() + offset_;
        const std::uint32_t value = static_cast<std::uint32_t>(p[0]) |
                                    (static_cast<std::uint32_t>(p[1]) << 8u) |
                                    (static_cast<std::uint32_t>(p[2]) << 16u) |
                                    (static_cast<std::uint32_t>(p[3]) << 24u);
        offset_ += 4;
        return value;
    }

    std::uint64_t read_u64(const char* what) {
        require(8, what);
        std::uint64_t value = 0;
        for (int i = 0; i < 8; ++i) {
            value |= static_cast<std::uint64_t>(data_[offset_ + static_cast<std::size_t>(i)])
                     << (8 * i);
        }
        offset_ += 8;
        return value;
    }

    float read_f32(const char* what) {
        const std::uint32_t bits = read_u32(what);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value)) {
            throw std::runtime_error(std::string("model file contains non-finite value in ") + what);
        }
        return value;
    }

    void read_bytes(std::uint8_t* out, std::size_t count, const char* what) {
        require(count, what);
        std::memcpy(out, data_.data() + offset_, count);
        offset_ += count;
    }

private:
    const std::vector<std::uint8_t>& data_;
    std::size_t limit_;
    std::size_t offset_ = 0;
};

std::vector<std::uint8_t> read_all_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open model file: " + path);
    const std::streamoff end = in.tellg();
    if (end < 0) throw std::runtime_error("cannot determine model file size: " + path);
    const auto size = static_cast<std::size_t>(end);
    in.seekg(0, std::ios::beg);
    if (!in) throw std::runtime_error("cannot seek model file: " + path);
    std::vector<std::uint8_t> bytes(size);
    if (size > 0) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
        if (!in || static_cast<std::size_t>(in.gcount()) != size) {
            throw std::runtime_error("failed to read model file: " + path);
        }
    }
    return bytes;
}

}  // namespace

void save_model(const std::string& path, const MLP& model, const solidc::Scaler& scaler) {
    const std::vector<float> mean = scaler.mean_values();
    const std::vector<float> stddev = scaler.std_values();
    if (mean.size() != model.input_dim() || stddev.size() != model.input_dim()) {
        throw std::runtime_error("save_model: normalization feature count mismatch");
    }
    for (std::size_t i = 0; i < mean.size(); ++i) {
        if (!std::isfinite(mean[i]) || !std::isfinite(stddev[i]) || !(stddev[i] > 0.0f)) {
            throw std::runtime_error("save_model: invalid normalization parameters");
        }
    }
    if (model.layer_count() > kMaxLayers) {
        throw std::runtime_error("save_model: too many layers");
    }

    std::vector<std::uint8_t> out;
    out.reserve(64 + mean.size() * 8 + 4096);
    out.insert(out.end(), kMagic, kMagic + sizeof(kMagic));
    append_u32(out, kFormatVersion);
    append_u32(out, kEndianMarker);
    append_u32(out, static_cast<std::uint32_t>(model.layer_count()));
    append_u32(out, static_cast<std::uint32_t>(model.dims().size()));
    for (std::size_t d : model.dims()) {
        if (d == 0 || d > kMaxDimension) throw std::runtime_error("save_model: invalid dimension");
        append_u32(out, static_cast<std::uint32_t>(d));
    }
    for (float v : mean) append_f32(out, v);
    for (float v : stddev) append_f32(out, v);

    for (std::size_t l = 0; l < model.layer_count(); ++l) {
        const solidc::Matrix& w = model.weight(l);
        const solidc::Matrix& b = model.bias(l);
        if (!w.valid() || !b.valid() || w.rows() != model.dims()[l] ||
            w.cols() != model.dims()[l + 1] || b.rows() != 1 || b.cols() != model.dims()[l + 1]) {
            throw std::runtime_error("save_model: layer shape mismatch");
        }
        for (std::size_t i = 0; i < w.rows() * w.cols(); ++i) {
            if (!std::isfinite(w.data()[i])) throw std::runtime_error("save_model: non-finite weight");
            append_f32(out, w.data()[i]);
        }
        for (std::size_t i = 0; i < b.cols(); ++i) {
            if (!std::isfinite(b.data()[i])) throw std::runtime_error("save_model: non-finite bias");
            append_f32(out, b.data()[i]);
        }
    }

    const std::uint64_t checksum = fnv1a64(out.data(), out.size());
    append_u64(out, checksum);

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("cannot open model file for writing: " + path);
    file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!file) throw std::runtime_error("failed to write model file: " + path);
    file.close();
    if (!file) throw std::runtime_error("failed to close model file: " + path);
}

ModelArtifact load_model(const std::string& path) {
    const std::vector<std::uint8_t> bytes = read_all_bytes(path);
    if (bytes.size() < sizeof(kMagic) + 4 + 4 + 4 + 4 + kChecksumSize) {
        throw std::runtime_error("model file truncated: too small for header and checksum");
    }
    const std::size_t payload_size = bytes.size() - kChecksumSize;
    const std::uint8_t* checksum_ptr = bytes.data() + payload_size;
    std::uint64_t stored_checksum = 0;
    for (int i = 0; i < 8; ++i) {
        stored_checksum |= static_cast<std::uint64_t>(checksum_ptr[i]) << (8 * i);
    }
    const std::uint64_t actual_checksum = fnv1a64(bytes.data(), payload_size);
    if (stored_checksum != actual_checksum) {
        throw std::runtime_error("model file checksum mismatch");
    }

    Cursor cursor(bytes, payload_size);
    std::uint8_t magic[sizeof(kMagic)];
    cursor.read_bytes(magic, sizeof(magic), "magic");
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw std::runtime_error("model file has invalid magic bytes");
    }
    const std::uint32_t version = cursor.read_u32("format version");
    if (version != kFormatVersion) {
        throw std::runtime_error("unsupported model format version: " + std::to_string(version));
    }
    const std::uint32_t marker = cursor.read_u32("endianness marker");
    if (marker != kEndianMarker) {
        throw std::runtime_error("model file has unsupported endianness");
    }
    const std::uint32_t num_layers = cursor.read_u32("layer count");
    const std::uint32_t dims_count = cursor.read_u32("dimension count");
    if (num_layers == 0 || num_layers > kMaxLayers || dims_count != num_layers + 1) {
        throw std::runtime_error("model file has invalid layer/dimension count");
    }
    std::vector<std::size_t> dims(dims_count);
    for (std::uint32_t i = 0; i < dims_count; ++i) {
        const std::uint32_t d = cursor.read_u32("dimension");
        if (d == 0 || d > kMaxDimension) throw std::runtime_error("model file has invalid dimension");
        dims[i] = static_cast<std::size_t>(d);
    }
    const std::size_t input_dim = dims.front();
    const std::size_t output_dim = dims.back();

    std::vector<float> stddev(input_dim);
    std::vector<float> mean(input_dim);
    for (std::size_t i = 0; i < input_dim; ++i) mean[i] = cursor.read_f32("normalization mean");
    for (std::size_t i = 0; i < input_dim; ++i) {
        stddev[i] = cursor.read_f32("normalization stddev");
        if (!(stddev[i] > 0.0f)) {
            throw std::runtime_error("model file has invalid normalization stddev");
        }
    }

    MLP model(dims, 0, false);
    for (std::size_t l = 0; l < num_layers; ++l) {
        const std::size_t in_dim = dims[l];
        const std::size_t out_dim = dims[l + 1];
        if (in_dim > std::numeric_limits<std::size_t>::max() / out_dim) {
            throw std::runtime_error("model file dimensions overflow");
        }
        const std::size_t weight_count = in_dim * out_dim;
        cursor.require((weight_count + out_dim) * sizeof(float), "layer weights");
        solidc::Matrix w = solidc::Matrix::zeros(in_dim, out_dim);
        solidc::Matrix b = solidc::Matrix::zeros(1, out_dim);
        for (std::size_t i = 0; i < weight_count; ++i) w.data()[i] = cursor.read_f32("weight");
        for (std::size_t i = 0; i < out_dim; ++i) b.data()[i] = cursor.read_f32("bias");
        model.weight(l) = std::move(w);
        model.bias(l) = std::move(b);
    }
    if (cursor.offset() != payload_size) {
        throw std::runtime_error("model file has unexpected trailing data");
    }
    if (output_dim == 0) throw std::runtime_error("model file has zero output dimension");
    solidc::Scaler scaler = solidc::Scaler::from_params(mean, stddev);
    return ModelArtifact(std::move(model), std::move(scaler));
}

}  // namespace ecg
