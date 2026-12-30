/**
 * @file metrics.cpp
 * @brief Implementation of classification, ranking, calibration, threshold and
 *        bootstrap metric calculations and reporting.
 */
#include "metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ecg {
namespace {

double safe_ratio(double numerator, double denominator) {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

void validate_labels(const std::vector<std::uint8_t>& truth, const char* what) {
    for (std::size_t i = 0; i < truth.size(); ++i) {
        if (truth[i] >= kClassCount) {
            throw std::runtime_error(std::string(what) + ": invalid label at row " +
                                     std::to_string(i));
        }
    }
}

void validate_probabilities(const solidc::Matrix& probabilities,
                            const std::vector<std::uint8_t>& truth, const char* what) {
    if (!probabilities.valid() || probabilities.cols() != kClassCount ||
        probabilities.rows() != truth.size()) {
        throw std::runtime_error(std::string(what) + ": expected valid N x 5 probabilities");
    }
    validate_labels(truth, what);
    for (std::size_t r = 0; r < probabilities.rows(); ++r) {
        for (std::size_t c = 0; c < kClassCount; ++c) {
            const float value = probabilities.at(r, c);
            if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
                throw std::runtime_error(std::string(what) + ": probability out of range at row " +
                                         std::to_string(r));
            }
        }
    }
}

struct ScoredLabel {
    float score = 0.0f;
    bool positive = false;
};

void binary_curve_metrics(const std::vector<ScoredLabel>& items, std::size_t positives,
                          double& auroc, double& auprc) {
    const std::size_t total = items.size();
    if (positives == 0) {
        auroc = 0.0;
        auprc = 0.0;
        return;
    }
    if (positives == total) {
        auroc = 0.0;
        auprc = 1.0;
        return;
    }
    const double pos = static_cast<double>(positives);
    const double neg = static_cast<double>(total - positives);

    double tp = 0.0;
    double fp = 0.0;
    double prev_fpr = 0.0;
    double prev_tpr = 0.0;
    double prev_recall = 0.0;
    double area = 0.0;
    double average_precision = 0.0;
    std::size_t i = 0;
    while (i < total) {
        std::size_t j = i;
        while (j < total && items[j].score == items[i].score) {
            if (items[j].positive) {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            ++j;
        }
        const double tpr = tp / pos;
        const double fpr = fp / neg;
        area += 0.5 * (fpr - prev_fpr) * (tpr + prev_tpr);
        const double precision = safe_ratio(tp, tp + fp);
        average_precision += (tpr - prev_recall) * precision;
        prev_fpr = fpr;
        prev_tpr = tpr;
        prev_recall = tpr;
        i = j;
    }
    auroc = std::clamp(area, 0.0, 1.0);
    auprc = std::clamp(average_precision, 0.0, 1.0);
}

double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    const double position = p * static_cast<double>(sorted.size() - 1);
    const std::size_t low = static_cast<std::size_t>(std::floor(position));
    const std::size_t high = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(low);
    return sorted[low] * (1.0 - fraction) + sorted[high] * fraction;
}

ConfidenceInterval interval_from_values(std::vector<double> values, double confidence_level) {
    if (values.empty()) return {};
    std::sort(values.begin(), values.end());
    const double alpha = 0.5 * (1.0 - confidence_level);
    return ConfidenceInterval{percentile(values, alpha), percentile(values, 1.0 - alpha)};
}

}  // namespace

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
        out.support[c] = 0;
        for (std::size_t k = 0; k < kClassCount; ++k) {
            out.support[c] += matrix.counts[c][k];
            if (k != c) {
                fp += static_cast<double>(matrix.counts[k][c]);
                fn += static_cast<double>(matrix.counts[c][k]);
            }
        }
        const double tn = static_cast<double>(total) - tp - fp - fn;
        out.precision[c] = safe_ratio(tp, tp + fp);
        out.recall[c] = safe_ratio(tp, tp + fn);
        out.specificity[c] = safe_ratio(tn, tn + fp);
        out.npv[c] = safe_ratio(tn, tn + fn);
        const double p_plus_r = out.precision[c] + out.recall[c];
        out.f1[c] = p_plus_r > 0.0 ? (2.0 * out.precision[c] * out.recall[c]) / p_plus_r : 0.0;
    }

    for (std::size_t c = 0; c < kClassCount; ++c) {
        out.macro_precision += out.precision[c];
        out.macro_recall += out.recall[c];
        out.macro_specificity += out.specificity[c];
        out.macro_f1 += out.f1[c];
    }
    const double class_count = static_cast<double>(kClassCount);
    out.macro_precision /= class_count;
    out.macro_recall /= class_count;
    out.macro_specificity /= class_count;
    out.macro_f1 /= class_count;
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

ProbabilityMetrics evaluate_probability_metrics(const solidc::Matrix& probabilities,
                                                const std::vector<std::uint8_t>& truth,
                                                std::size_t calibration_bins) {
    const char* what = "evaluate_probability_metrics";
    validate_probabilities(probabilities, truth, what);
    if (calibration_bins == 0) {
        throw std::runtime_error(std::string(what) + ": calibration_bins must be positive");
    }

    ProbabilityMetrics out;
    const std::size_t n = probabilities.rows();
    std::size_t auroc_defined = 0;
    std::size_t auprc_defined = 0;
    for (std::size_t c = 0; c < kClassCount; ++c) {
        std::vector<ScoredLabel> items;
        items.reserve(n);
        std::size_t positives = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const bool positive = truth[r] == c;
            if (positive) ++positives;
            items.push_back(ScoredLabel{probabilities.at(r, c), positive});
        }
        std::stable_sort(
            items.begin(), items.end(),
            [](const ScoredLabel& a, const ScoredLabel& b) { return a.score > b.score; });
        binary_curve_metrics(items, positives, out.auroc[c], out.auprc[c]);
        if (positives > 0 && positives < n) {
            out.macro_auroc += out.auroc[c];
            ++auroc_defined;
        }
        if (positives > 0) {
            out.macro_auprc += out.auprc[c];
            ++auprc_defined;
        }
    }
    out.macro_auroc =
        auroc_defined > 0 ? out.macro_auroc / static_cast<double>(auroc_defined) : 0.0;
    out.macro_auprc =
        auprc_defined > 0 ? out.macro_auprc / static_cast<double>(auprc_defined) : 0.0;

    out.reliability.assign(calibration_bins, ReliabilityBin{});
    std::vector<double> confidence_sum(calibration_bins, 0.0);
    std::vector<double> accuracy_sum(calibration_bins, 0.0);
    double log_loss_sum = 0.0;
    double brier_sum = 0.0;
    constexpr double kProbabilityFloor = 1e-12;
    const std::vector<std::uint8_t> predicted = predict_labels(probabilities);
    for (std::size_t r = 0; r < n; ++r) {
        float confidence = probabilities.at(r, 0);
        for (std::size_t c = 1; c < kClassCount; ++c) {
            confidence = std::max(confidence, probabilities.at(r, c));
        }
        const bool correct = predicted[r] == truth[r];
        const double confidence_d = static_cast<double>(confidence);
        std::size_t bin = static_cast<std::size_t>(
            std::floor(confidence_d * static_cast<double>(calibration_bins)));
        if (bin >= calibration_bins) bin = calibration_bins - 1;
        out.reliability[bin].count++;
        confidence_sum[bin] += confidence_d;
        if (correct) accuracy_sum[bin] += 1.0;

        const double true_probability =
            std::max(static_cast<double>(probabilities.at(r, truth[r])), kProbabilityFloor);
        log_loss_sum += -std::log(true_probability);
        for (std::size_t c = 0; c < kClassCount; ++c) {
            const double target = truth[r] == c ? 1.0 : 0.0;
            const double diff = static_cast<double>(probabilities.at(r, c)) - target;
            brier_sum += diff * diff;
        }
    }
    for (std::size_t b = 0; b < calibration_bins; ++b) {
        ReliabilityBin& bin = out.reliability[b];
        if (bin.count == 0) continue;
        const double count = static_cast<double>(bin.count);
        bin.avg_confidence = confidence_sum[b] / count;
        bin.accuracy = accuracy_sum[b] / count;
        out.ece += (count / static_cast<double>(n)) * std::fabs(bin.accuracy - bin.avg_confidence);
    }
    out.log_loss = log_loss_sum / static_cast<double>(n);
    out.brier = brier_sum / static_cast<double>(n);
    return out;
}

std::array<double, kClassCount> select_class_thresholds(const solidc::Matrix& probabilities,
                                                        const std::vector<std::uint8_t>& truth) {
    const char* what = "select_class_thresholds";
    validate_probabilities(probabilities, truth, what);
    const std::size_t n = probabilities.rows();
    std::array<double, kClassCount> thresholds{};
    thresholds.fill(0.5);
    for (std::size_t c = 0; c < kClassCount; ++c) {
        std::vector<ScoredLabel> items;
        items.reserve(n);
        std::size_t positives = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const bool positive = truth[r] == c;
            if (positive) ++positives;
            items.push_back(ScoredLabel{probabilities.at(r, c), positive});
        }
        if (positives == 0) continue;
        std::stable_sort(
            items.begin(), items.end(),
            [](const ScoredLabel& a, const ScoredLabel& b) { return a.score > b.score; });
        const double pos = static_cast<double>(positives);
        double tp = 0.0;
        double fp = 0.0;
        double best_f1 = -1.0;
        double best_recall = -1.0;
        double best_threshold = 0.5;
        std::size_t i = 0;
        while (i < n) {
            std::size_t j = i;
            while (j < n && items[j].score == items[i].score) {
                if (items[j].positive) {
                    tp += 1.0;
                } else {
                    fp += 1.0;
                }
                ++j;
            }
            const double recall = tp / pos;
            const double precision = safe_ratio(tp, tp + fp);
            const double f1 =
                precision + recall > 0.0 ? (2.0 * precision * recall) / (precision + recall) : 0.0;
            const bool better_f1 = f1 > best_f1 + 1e-12;
            const bool tied_f1 = std::fabs(f1 - best_f1) <= 1e-12;
            if (better_f1 || (tied_f1 && recall > best_recall + 1e-12)) {
                best_f1 = f1;
                best_recall = recall;
                best_threshold = static_cast<double>(items[i].score);
            }
            i = j;
        }
        thresholds[c] = best_threshold;
    }
    return thresholds;
}

std::array<OperatingPoint, kClassCount> evaluate_class_thresholds(
    const solidc::Matrix& probabilities, const std::vector<std::uint8_t>& truth,
    const std::array<double, kClassCount>& thresholds) {
    const char* what = "evaluate_class_thresholds";
    validate_probabilities(probabilities, truth, what);
    const std::size_t n = probabilities.rows();
    std::array<OperatingPoint, kClassCount> points{};
    for (std::size_t c = 0; c < kClassCount; ++c) {
        if (!std::isfinite(thresholds[c])) {
            throw std::runtime_error(std::string(what) + ": non-finite threshold");
        }
        double tp = 0.0;
        double fp = 0.0;
        double tn = 0.0;
        double fn = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            const bool called = static_cast<double>(probabilities.at(r, c)) >= thresholds[c];
            const bool actual = truth[r] == c;
            if (called && actual) {
                tp += 1.0;
            } else if (called) {
                fp += 1.0;
            } else if (actual) {
                fn += 1.0;
            } else {
                tn += 1.0;
            }
        }
        OperatingPoint& point = points[c];
        point.threshold = thresholds[c];
        point.precision = safe_ratio(tp, tp + fp);
        point.recall = safe_ratio(tp, tp + fn);
        point.specificity = safe_ratio(tn, tn + fp);
        point.npv = safe_ratio(tn, tn + fn);
        point.f1 = (point.precision + point.recall) > 0.0
                       ? (2.0 * point.precision * point.recall) / (point.precision + point.recall)
                       : 0.0;
    }
    return points;
}

BootstrapMetrics bootstrap_metrics(const std::vector<std::uint8_t>& truth,
                                   const std::vector<std::uint8_t>& prediction,
                                   std::size_t iterations, std::uint64_t seed,
                                   double confidence_level) {
    if (truth.size() != prediction.size()) {
        throw std::runtime_error("bootstrap_metrics: size mismatch");
    }
    if (truth.empty()) throw std::runtime_error("bootstrap_metrics: empty input");
    if (!(confidence_level > 0.0 && confidence_level < 1.0)) {
        throw std::runtime_error("bootstrap_metrics: confidence_level must be in (0,1)");
    }
    validate_labels(truth, "bootstrap_metrics");
    validate_labels(prediction, "bootstrap_metrics");

    BootstrapMetrics out;
    out.iterations = iterations;
    out.confidence_level = confidence_level;
    if (iterations == 0) return out;

    const std::size_t n = truth.size();
    const double n_float = static_cast<double>(n);
    std::vector<double> accuracy;
    std::vector<double> macro_f1;
    std::array<std::vector<double>, kClassCount> precision;
    std::array<std::vector<double>, kClassCount> recall;
    std::array<std::vector<double>, kClassCount> f1;
    accuracy.reserve(iterations);
    macro_f1.reserve(iterations);
    for (std::size_t c = 0; c < kClassCount; ++c) {
        precision[c].reserve(iterations);
        recall[c].reserve(iterations);
        f1[c].reserve(iterations);
    }

    FMatRng rng;
    fmat_rng_seed(&rng, seed);
    for (std::size_t b = 0; b < iterations; ++b) {
        ConfusionMatrix confusion;
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t index = static_cast<std::size_t>(fmat_rng_uniform(&rng) * n_float);
            if (index >= n) index = n - 1;
            confusion.add(truth[index], prediction[index]);
        }
        const ClassificationMetrics metrics = metrics_from_confusion(confusion);
        accuracy.push_back(metrics.accuracy);
        macro_f1.push_back(metrics.macro_f1);
        for (std::size_t c = 0; c < kClassCount; ++c) {
            precision[c].push_back(metrics.precision[c]);
            recall[c].push_back(metrics.recall[c]);
            f1[c].push_back(metrics.f1[c]);
        }
    }

    out.accuracy = interval_from_values(std::move(accuracy), confidence_level);
    out.macro_f1 = interval_from_values(std::move(macro_f1), confidence_level);
    for (std::size_t c = 0; c < kClassCount; ++c) {
        out.precision[c] = interval_from_values(std::move(precision[c]), confidence_level);
        out.recall[c] = interval_from_values(std::move(recall[c]), confidence_level);
        out.f1[c] = interval_from_values(std::move(f1[c]), confidence_level);
    }
    return out;
}

void print_metrics(std::ostream& out, const ClassificationMetrics& metrics, const char* heading) {
    out << heading << "\n";
    out << std::fixed << std::setprecision(4);
    out << "  accuracy      : " << metrics.accuracy << "\n";
    out << "  macro precision: " << metrics.macro_precision << "\n";
    out << "  macro recall  : " << metrics.macro_recall << "\n";
    out << "  macro specificity: " << metrics.macro_specificity << "\n";
    out << "  macro F1      : " << metrics.macro_f1 << "\n";
    out << "  per-class metrics:\n";
    out << "    class  support  precision   recall   specificity    npv       f1\n";
    for (std::size_t c = 0; c < kClassCount; ++c) {
        out << "    " << std::setw(2) << c << " (" << class_name(static_cast<std::uint8_t>(c))
            << ")" << std::setw(10) << metrics.support[c] << std::setw(11) << metrics.precision[c]
            << std::setw(10) << metrics.recall[c] << std::setw(13) << metrics.specificity[c]
            << std::setw(11) << metrics.npv[c] << std::setw(11) << metrics.f1[c] << "\n";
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

void print_probability_metrics(std::ostream& out, const ProbabilityMetrics& metrics,
                               const char* heading) {
    out << heading << "\n";
    out << std::fixed << std::setprecision(4);
    out << "  per-class one-vs-rest ranking:\n";
    out << "    class      auroc      auprc\n";
    for (std::size_t c = 0; c < kClassCount; ++c) {
        out << "    " << std::setw(2) << c << " (" << class_name(static_cast<std::uint8_t>(c))
            << ")" << std::setw(11) << metrics.auroc[c] << std::setw(11) << metrics.auprc[c]
            << "\n";
    }
    out << "  macro AUROC   : " << metrics.macro_auroc << "\n";
    out << "  macro AUPRC   : " << metrics.macro_auprc << "\n";
    out << "  log loss      : " << metrics.log_loss << "\n";
    out << "  Brier score   : " << metrics.brier << "\n";
    out << "  ECE (top-label): " << metrics.ece << "\n";
    out << "  reliability (top-label, " << metrics.reliability.size() << " equal-width bins):\n";
    out << "    bin  range             n   avg_conf   accuracy\n";
    const double width = 1.0 / static_cast<double>(metrics.reliability.size());
    for (std::size_t b = 0; b < metrics.reliability.size(); ++b) {
        const double low = width * static_cast<double>(b);
        const double high = width * static_cast<double>(b + 1);
        out << "    " << std::setw(3) << b << "  [" << std::setw(4) << low << ", " << std::setw(4)
            << high << (b + 1 == metrics.reliability.size() ? "]" : ")") << std::setw(8)
            << metrics.reliability[b].count << std::setw(11)
            << metrics.reliability[b].avg_confidence << std::setw(11)
            << metrics.reliability[b].accuracy << "\n";
    }
}

void print_threshold_report(std::ostream& out, const std::array<double, kClassCount>& thresholds,
                            const std::array<OperatingPoint, kClassCount>& points,
                            const char* heading) {
    out << heading << "\n";
    out << std::fixed << std::setprecision(4);
    out << "    class  threshold  precision   recall   specificity    npv       f1\n";
    for (std::size_t c = 0; c < kClassCount; ++c) {
        const OperatingPoint& point = points[c];
        out << "    " << std::setw(2) << c << " (" << class_name(static_cast<std::uint8_t>(c))
            << ")" << std::setw(11) << thresholds[c] << std::setw(11) << point.precision
            << std::setw(9) << point.recall << std::setw(13) << point.specificity << std::setw(11)
            << point.npv << std::setw(11) << point.f1 << "\n";
    }
}

void print_bootstrap_report(std::ostream& out, const BootstrapMetrics& bootstrap,
                            const char* heading) {
    out << heading << "\n";
    out << "  row-level percentile bootstrap, " << bootstrap.iterations << " resamples, "
        << std::fixed << std::setprecision(2) << (bootstrap.confidence_level * 100.0) << "% CI:\n";
    out << std::fixed << std::setprecision(4);
    out << "    accuracy      : [" << bootstrap.accuracy.lower << ", " << bootstrap.accuracy.upper
        << "]\n";
    out << "    macro F1      : [" << bootstrap.macro_f1.lower << ", " << bootstrap.macro_f1.upper
        << "]\n";
    out << "    class  precision CI        recall CI          F1 CI\n";
    for (std::size_t c = 0; c < kClassCount; ++c) {
        out << "    " << std::setw(2) << c << " (" << class_name(static_cast<std::uint8_t>(c))
            << ")  [" << bootstrap.precision[c].lower << ", " << bootstrap.precision[c].upper
            << "]  [" << bootstrap.recall[c].lower << ", " << bootstrap.recall[c].upper << "]  ["
            << bootstrap.f1[c].lower << ", " << bootstrap.f1[c].upper << "]\n";
    }
}

}  // namespace ecg
