/**
 * @file metrics.hpp
 * @brief Confusion matrix and per-class / macro classification metrics.
 */
#pragma once

#include "ecg_data.hpp"
#include "solidc_cpp.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <vector>

namespace ecg {

/** @brief 5x5 confusion matrix with rows = truth, columns = prediction. */
struct ConfusionMatrix {
    std::array<std::array<std::uint64_t, kClassCount>, kClassCount> counts{};

    /** @brief Records one sample; throws on invalid labels. */
    void add(std::uint8_t truth, std::uint8_t prediction);
};

/**
 * @brief Classification metrics for the 5 heartbeat classes.
 *
 * Accuracy is overall correct / total. Per-class precision = TP/(TP+FP),
 * recall = TP/(TP+FN), F1 = 2PR/(P+R), with 0 when a denominator is zero.
 * Macro metrics average per-class values over all kClassCount classes,
 * including classes with no support (documented convention).
 */
struct ClassificationMetrics {
    ConfusionMatrix confusion;
    double accuracy = 0.0;
    std::array<double, kClassCount> precision{};
    std::array<double, kClassCount> recall{};
    std::array<double, kClassCount> f1{};
    double macro_precision = 0.0;
    double macro_recall = 0.0;
    double macro_f1 = 0.0;
};

/** @brief Computes all metrics from a confusion matrix. */
ClassificationMetrics metrics_from_confusion(const ConfusionMatrix& matrix);

/** @brief Computes metrics from aligned truth and predicted label vectors. */
ClassificationMetrics compute_metrics(const std::vector<std::uint8_t>& truth,
                                      const std::vector<std::uint8_t>& prediction);

/** @brief Converts row-wise probabilities to argmax labels. */
std::vector<std::uint8_t> predict_labels(const solidc::Matrix& probabilities);

/** @brief Evaluates metrics directly from probabilities and true labels. */
ClassificationMetrics evaluate_probabilities(const solidc::Matrix& probabilities,
                                             const std::vector<std::uint8_t>& truth);

/** @brief Prints accuracy, per-class metrics, macro F1 and confusion matrix. */
void print_metrics(std::ostream& out, const ClassificationMetrics& metrics,
                   const char* heading = "Evaluation report");

}  // namespace ecg
