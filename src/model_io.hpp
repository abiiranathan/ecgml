/**
 * @file model_io.hpp
 * @brief Versioned binary model persistence with explicit little-endian format,
 *        dimensions, normalization parameters, weights and FNV-1a checksum.
 */
#pragma once

#include "mlp.hpp"
#include "solidc_cpp.hpp"

#include <string>

namespace ecg {

/** @brief Loaded model together with its fitted normalization parameters. */
struct ModelArtifact {
    MLP mlp;
    solidc::Scaler scaler;

    ModelArtifact(MLP model, solidc::Scaler scaler_)
        : mlp(std::move(model)), scaler(std::move(scaler_)) {}
    ModelArtifact(ModelArtifact&&) noexcept = default;
    ModelArtifact& operator=(ModelArtifact&&) noexcept = default;
    ModelArtifact(const ModelArtifact&) = delete;
    ModelArtifact& operator=(const ModelArtifact&) = delete;
};

/**
 * @brief Saves @p model and @p scaler to a versioned binary file.
 *
 * Layout (all integers/floats explicitly little-endian):
 *   magic[8] = "ECGMLMD1"
 *   u32 format_version (=1)
 *   u32 endian_marker (=0x01020304)
 *   u32 num_layers
 *   u32 dims_count (=num_layers + 1)
 *   u32 dims[dims_count]
 *   f32 mean[input_dim]
 *   f32 stddev[input_dim]
 *   for each layer: f32 weights[in_dim*out_dim], f32 bias[out_dim]
 *   u64 FNV-1a checksum of all preceding bytes
 *
 * @throws std::runtime_error on invalid model/normalization values or I/O error.
 */
void save_model(const std::string& path, const MLP& model, const solidc::Scaler& scaler);

/**
 * @brief Loads and validates a model file written by save_model().
 *
 * Rejects bad magic, unsupported version/endianness, invalid dimensions,
 * non-finite values, invalid normalization stddev, checksum mismatch,
 * truncation, and trailing garbage.
 *
 * @throws std::runtime_error on validation or I/O error.
 */
ModelArtifact load_model(const std::string& path);

}  // namespace ecg
