/**
 * @file metrics.hpp
 * @brief Confusion matrix, per-class / macro classification metrics, ranking,
 *        calibration, operating-threshold and bootstrap uncertainty reporting.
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
 * Accuracy is overall correct / total. Per-class precision (PPV) = TP/(TP+FP),
 * recall (sensitivity) = TP/(TP+FN), specificity = TN/(TN+FP),
 * NPV = TN/(TN+FN), F1 = 2PR/(P+R), with 0 when a denominator is zero.
 * Macro metrics average per-class values over all kClassCount classes,
 * including classes with no support (documented convention).
 */
struct ClassificationMetrics {
    ConfusionMatrix confusion;
    double accuracy = 0.0;
    std::array<std::uint64_t, kClassCount> support{};
    std::array<double, kClassCount> precision{};
    std::array<double, kClassCount> recall{};
    std::array<double, kClassCount> specificity{};
    std::array<double, kClassCount> npv{};
    std::array<double, kClassCount> f1{};
    double macro_precision = 0.0;
    double macro_recall = 0.0;
    double macro_specificity = 0.0;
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

/** @brief Default number of equal-width bins for top-label calibration. */
constexpr std::size_t kDefaultCalibrationBins = 10;

/** @brief One equal-width confidence bin for top-label reliability reporting. */
struct ReliabilityBin {
    std::uint64_t count = 0;
    double avg_confidence = 0.0;
    double accuracy = 0.0;
};

/**
 * @brief One-vs-rest ranking and probabilistic metrics.
 *
 * AUROC is computed with tied scores grouped into a single ROC point.
 * AUPRC is step-wise average precision (sum of precision * recall increments),
 * matching scikit-learn's average_precision_score rather than trapezoidal PR
 * interpolation. Undefined classes are reported as 0.0:
 * - AUROC: 0 if the class has no positives or no negatives.
 * - AUPRC: 0 if the class has no positives, 1 if it has no negatives.
 * Macro AUROC averages classes with both positive and negative support; macro
 * AUPRC averages classes with positive support.
 *
 * ECE is top-label expected calibration error over equal-width confidence bins
 * of max_c P(c|x). Brier is the multiclass mean squared error summed over
 * classes. Log loss floors true-class probability at 1e-12.
 */
struct ProbabilityMetrics {
    std::array<double, kClassCount> auroc{};
    std::array<double, kClassCount> auprc{};
    double macro_auroc = 0.0;
    double macro_auprc = 0.0;
    double log_loss = 0.0;
    double brier = 0.0;
    double ece = 0.0;
    std::vector<ReliabilityBin> reliability;
};

/**
 * @brief Computes ranking, calibration and probabilistic metrics.
 * @throws std::runtime_error on shape mismatch, invalid labels, non-finite or
 *         out-of-range probabilities, or zero calibration bins.
 */
ProbabilityMetrics evaluate_probability_metrics(
    const solidc::Matrix& probabilities, const std::vector<std::uint8_t>& truth,
    std::size_t calibration_bins = kDefaultCalibrationBins);

/**
 * @brief Binary one-vs-rest operating point at a probability threshold.
 *
 * A sample is called positive for class c when P(c|x) >= threshold.
 */
struct OperatingPoint {
    double threshold = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double specificity = 0.0;
    double npv = 0.0;
    double f1 = 0.0;
};

/**
 * @brief Selects one-vs-rest thresholds on validation probabilities.
 *
 * For each class, chooses the probability threshold maximizing binary F1 for
 * that class against the rest. Ties favor higher recall (lower threshold),
 * then the higher threshold encountered first while scanning scores
 * descending. Classes with no positive support get a default threshold of 0.5.
 * Use only on validation data, never on the held-out test set.
 */
std::array<double, kClassCount> select_class_thresholds(const solidc::Matrix& probabilities,
                                                        const std::vector<std::uint8_t>& truth);

/** @brief Evaluates one-vs-rest operating points at fixed thresholds. */
std::array<OperatingPoint, kClassCount> evaluate_class_thresholds(
    const solidc::Matrix& probabilities, const std::vector<std::uint8_t>& truth,
    const std::array<double, kClassCount>& thresholds);

/** @brief Percentile bootstrap confidence interval. */
struct ConfidenceInterval {
    double lower = 0.0;
    double upper = 0.0;
};

/**
 * @brief Row-level percentile bootstrap intervals for classification metrics.
 *
 * Resamples rows with replacement using solidc's FMatRng with a fixed seed.
 * Intervals are row-level and therefore do not capture patient/record
 * clustering; a group-aware bootstrap is required for patient-level
 * uncertainty.
 */
struct BootstrapMetrics {
    std::size_t iterations = 0;
    double confidence_level = 0.95;
    ConfidenceInterval accuracy{};
    ConfidenceInterval macro_f1{};
    std::array<ConfidenceInterval, kClassCount> precision{};
    std::array<ConfidenceInterval, kClassCount> recall{};
    std::array<ConfidenceInterval, kClassCount> f1{};
};

/**
 * @brief Computes deterministic bootstrap confidence intervals.
 * @param truth Truth labels.
 * @param prediction Predicted labels aligned with @p truth.
 * @param iterations Number of bootstrap resamples; 0 returns empty intervals.
 * @param seed Deterministic solidc RNG seed.
 * @param confidence_level Interval confidence level in (0, 1).
 * @throws std::runtime_error on mismatched/empty input or invalid level.
 */
BootstrapMetrics bootstrap_metrics(const std::vector<std::uint8_t>& truth,
                                   const std::vector<std::uint8_t>& prediction,
                                   std::size_t iterations, std::uint64_t seed,
                                   double confidence_level = 0.95);

/** @brief Prints accuracy, per-class metrics, macro F1 and confusion matrix. */
void print_metrics(std::ostream& out, const ClassificationMetrics& metrics,
                   const char* heading = "Evaluation report");

/** @brief Prints ranking, log loss, Brier score, ECE and reliability bins. */
void print_probability_metrics(std::ostream& out, const ProbabilityMetrics& metrics,
                               const char* heading = "Probability and calibration report");

/** @brief Prints validation-selected thresholds and test operating points. */
void print_threshold_report(std::ostream& out, const std::array<double, kClassCount>& thresholds,
                            const std::array<OperatingPoint, kClassCount>& points,
                            const char* heading = "One-vs-rest operating points");

/** @brief Prints bootstrap confidence intervals. */
void print_bootstrap_report(std::ostream& out, const BootstrapMetrics& bootstrap,
                            const char* heading = "Bootstrap confidence intervals");

}  // namespace ecg
