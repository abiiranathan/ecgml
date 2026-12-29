/**
 * @file metrics.cpp
 * @brief Implementation of classification metric calculations and reporting.
 */
#include "metrics.hpp"

#include <iomanip>
#include <stdexcept>
#include <string>

namespace ecg {

void ConfusionMatrix::add(std::uint8_t truth, std::uint8_t prediction) {
    if (truth >= kClassCount || prediction >= kClassCount) {
        throw std::runtime_error("ConfusionMatrix::add: label out of range");
    }
    counts[truth][prediction]++;
}

ClassificationMetrics metrics_from_confusion(const ConfusionMatrix& matrix) {
    ClassificationMetrics out;
    out.confusion = matrix;

    std::uint64_t total = 0;
    std::uint64_t correct = 0;
    for (std::size_t t = 0; t < kClassCount; ++t) {
        correct += matrix.counts[t][t];
        for (std::size_t p = 0; p < kClassCount; ++p) total += matrix.counts[t][p];
    }
    out.accuracy = total > 0 ? static_cast<double>(correct) / static_cast<double>(total) : 0.0;

    for (std::size_t c = 0; c < kClassCount; ++c) {
        const double tp = static_cast<double>(matrix.counts[c][c]);
        double fp = 0.0;
        double fn = 0.0;
        for (std::size_t k = 0; k < kClassCount; ++k) {
            if (k != c) {
                fp += static_cast<double>(matrix.counts[k][c]);
                fn += static_cast<double>(matrix.counts[c][k]);
            }
        }
        out.precision[c] = (tp + fp) > 0.0 ? tp / (tp + fp) : 0.0;
        out.recall[c] = (tp + fn) > 0.0 ? tp / (tp + fn) : 0.0;
        const double p_plus_r = out.precision[c] + out.recall[c];
        out.f1[c] = p_plus_r > 0.0 ? (2.0 * out.precision[c] * out.recall[c]) / p_plus_r : 0.0;
    }

    for (std::size_t c = 0; c < kClassCount; ++c) {
        out.macro_precision += out.precision[c];
        out.macro_recall += out.recall[c];
        out.macro_f1 += out.f1[c];
    }
    out.macro_precision /= static_cast<double>(kClassCount);
    out.macro_recall /= static_cast<double>(kClassCount);
    out.macro_f1 /= static_cast<double>(kClassCount);
    return out;
}

ClassificationMetrics compute_metrics(const std::vector<std::uint8_t>& truth,
                                      const std::vector<std::uint8_t>& prediction) {
    if (truth.size() != prediction.size()) {
        throw std::runtime_error("compute_metrics: size mismatch");
    }
    if (truth.empty()) throw std::runtime_error("compute_metrics: empty input");
    ConfusionMatrix matrix;
    for (std::size_t i = 0; i < truth.size(); ++i) matrix.add(truth[i], prediction[i]);
    return metrics_from_confusion(matrix);
}

std::vector<std::uint8_t> predict_labels(const solidc::Matrix& probabilities) {
    if (!probabilities.valid() || probabilities.cols() != kClassCount) {
        throw std::runtime_error("predict_labels: expected valid N x 5 probabilities");
    }
    std::vector<std::uint8_t> labels(probabilities.rows());
    for (std::size_t r = 0; r < probabilities.rows(); ++r) {
        std::size_t best = 0;
        float best_value = probabilities.at(r, 0);
        for (std::size_t c = 1; c < kClassCount; ++c) {
            const float value = probabilities.at(r, c);
            if (value > best_value) {
                best_value = value;
                best = c;
            }
        }
        labels[r] = static_cast<std::uint8_t>(best);
    }
    return labels;
}

ClassificationMetrics evaluate_probabilities(const solidc::Matrix& probabilities,
                                             const std::vector<std::uint8_t>& truth) {
    if (!probabilities.valid() || probabilities.rows() != truth.size()) {
        throw std::runtime_error("evaluate_probabilities: shape mismatch");
    }
    return compute_metrics(truth, predict_labels(probabilities));
}

void print_metrics(std::ostream& out, const ClassificationMetrics& metrics, const char* heading) {
    out << heading << "\n";
    out << std::fixed << std::setprecision(4);
    out << "  accuracy      : " << metrics.accuracy << "\n";
    out << "  macro precision: " << metrics.macro_precision << "\n";
    out << "  macro recall  : " << metrics.macro_recall << "\n";
    out << "  macro F1      : " << metrics.macro_f1 << "\n";
    out << "  per-class metrics:\n";
    out << "    class  precision   recall       f1\n";
    for (std::size_t c = 0; c < kClassCount; ++c) {
        out << "    " << std::setw(2) << c << " (" << class_name(static_cast<std::uint8_t>(c)) << ")"
            << std::setw(11) << metrics.precision[c] << std::setw(11) << metrics.recall[c]
            << std::setw(11) << metrics.f1[c] << "\n";
    }
    out << "  confusion matrix (rows=truth, cols=prediction):\n";
    out << "        ";
    for (std::size_t c = 0; c < kClassCount; ++c) {
        out << std::setw(8) << class_name(static_cast<std::uint8_t>(c));
    }
    out << "\n";
    for (std::size_t t = 0; t < kClassCount; ++t) {
        out << "    " << std::setw(2) << class_name(static_cast<std::uint8_t>(t)) << "  ";
        for (std::size_t p = 0; p < kClassCount; ++p) {
            out << std::setw(8) << metrics.confusion.counts[t][p];
        }
        out << "\n";
    }
}

}  // namespace ecg
