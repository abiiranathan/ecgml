/**
 * @file ecg_data.hpp
 * @brief ECG heartbeat CSV loading, validation and stratified splitting.
 *
 * Dataset format (Kaggle ECG Heartbeat Categorization, MIT-BIH):
 * no header, each row contains 187 signal samples followed by a class label
 * 0..4 (N, S, V, F, Q) encoded as a float. Inference input may omit labels.
 */
#pragma once

#include "solidc_cpp.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ecg {

constexpr std::size_t kFeatureCount = 187;
constexpr std::size_t kClassCount = 5;

/** @brief Short class names indexed by label 0..4. */
inline constexpr std::array<const char*, kClassCount> kClassNames = {"N", "S", "V", "F", "Q"};

/** @brief Returns the short class name for a valid label, or "?" if invalid. */
const char* class_name(std::uint8_t label);

/** @brief Whether CSV input must contain labels or may omit them. */
enum class LabelPolicy {
    Required,       ///< Every row must have feature_count + 1 fields.
    Optional        ///< First data row determines labeled (N+1) vs unlabeled (N) layout.
};

/**
 * @struct Dataset
 * @brief Validated batch of ECG beats stored row-major in plain vectors.
 */
struct Dataset {
    std::size_t feature_count = kFeatureCount;
    std::size_t rows = 0;
    bool has_labels = false;
    std::vector<float> features;    ///< row-major [rows x feature_count]
    std::vector<std::uint8_t> labels;  ///< [rows] when has_labels is true
};

/**
 * @brief Loads and strictly validates a CSV file of ECG beats.
 *
 * Rejects blank rows, wrong field counts, non-numeric or non-finite feature
 * values, non-finite/non-integer/out-of-range labels, and inconsistent labeled
 * vs unlabeled layouts. All errors include the 1-based line number.
 *
 * @param path       CSV file path.
 * @param feature_count Expected number of signal columns.
 * @param policy     Whether labels are required or optional.
 * @return Validated dataset.
 * @throws std::runtime_error on I/O, format, or value errors.
 */
Dataset load_dataset_csv(const std::string& path, std::size_t feature_count, LabelPolicy policy);

/**
 * @struct StratifiedSplit
 * @brief Index lists into the source dataset for train and validation parts.
 */
struct StratifiedSplit {
    std::vector<std::size_t> train_indices;
    std::vector<std::size_t> validation_indices;
};

/**
 * @brief Deterministic class-stratified split of sample indices.
 *
 * Each class is shuffled independently with the seeded solidc RNG, then
 * round(count*validation_fraction) samples (clamped to keep at least one
 * training and one validation sample when count >= 2) are assigned to
 * validation. The resulting train/validation lists are shuffled and never
 * overlap.
 *
 * @param labels             Per-sample labels in [0, class_count).
 * @param validation_fraction Validation fraction in (0, 1).
 * @param seed               Deterministic RNG seed.
 * @param class_count        Number of classes.
 * @return Stratified index split.
 * @throws std::runtime_error on invalid labels/fraction.
 */
StratifiedSplit stratified_split(const std::vector<std::uint8_t>& labels, double validation_fraction,
                                 std::uint64_t seed, std::size_t class_count = kClassCount);

/**
 * @struct SubsetMatrices
 * @brief Dense solidc matrices and labels for a selected set of rows.
 */
struct SubsetMatrices {
    solidc::Matrix x;  ///< rows x feature_count
    solidc::Matrix y;  ///< rows x class_count one-hot targets
    std::vector<std::uint8_t> labels;
};

/**
 * @brief Builds dense FMat matrices and one-hot targets for row indices.
 * @param data       Source dataset.
 * @param indices    Row indices to extract.
 * @param class_count Number of classes for one-hot encoding.
 * @return Matrices copying the selected rows.
 * @throws std::runtime_error on invalid index/allocation failure.
 */
SubsetMatrices make_subset(const Dataset& data, const std::vector<std::size_t>& indices,
                           std::size_t class_count = kClassCount);

}  // namespace ecg
