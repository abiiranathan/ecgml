/**
 * @file ecg_infer.cpp
 * @brief Command-line inference tool for a saved ECG heartbeat model.
 */
#include "ecg_data.hpp"
#include "metrics.hpp"
#include "model_io.hpp"
#include "solidc_cpp.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string model_path;
    std::string input_csv;
    std::size_t limit = 0;  // 0 = all rows
    std::size_t bootstrap_iters = 1000;
    std::uint64_t bootstrap_seed = 12345;
    std::size_t calibration_bins = 10;
};

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " --model MODEL --input CSV [--limit N] [options]\n"
        << "  CSV rows contain 187 signal values; an optional 188th label is accepted.\n"
        << "  --limit N             print probabilities for at most N rows (default: all).\n"
        << "  --bootstrap-iters N   bootstrap resamples for CIs, 0 disables (default: 1000).\n"
        << "  --bootstrap-seed N    deterministic bootstrap seed (default: 12345).\n"
        << "  --calibration-bins N  equal-width reliability bins (default: 10).\n";
}

std::size_t parse_size(const std::string& text, const char* flag) {
    std::size_t pos = 0;
    const unsigned long long value = std::stoull(text, &pos);
    if (pos != text.size()) throw std::invalid_argument(std::string("invalid value for ") + flag);
    return static_cast<std::size_t>(value);
}

Options parse_options(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--model") {
            opts.model_path = value("--model");
        } else if (arg == "--input") {
            opts.input_csv = value("--input");
        } else if (arg == "--limit") {
            opts.limit = parse_size(value("--limit"), "--limit");
        } else if (arg == "--bootstrap-iters") {
            opts.bootstrap_iters = parse_size(value("--bootstrap-iters"), "--bootstrap-iters");
        } else if (arg == "--bootstrap-seed") {
            opts.bootstrap_seed = static_cast<std::uint64_t>(
                parse_size(value("--bootstrap-seed"), "--bootstrap-seed"));
        } else if (arg == "--calibration-bins") {
            opts.calibration_bins = parse_size(value("--calibration-bins"), "--calibration-bins");
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }
    if (opts.model_path.empty()) throw std::invalid_argument("--model is required");
    if (opts.input_csv.empty()) throw std::invalid_argument("--input is required");
    if (opts.calibration_bins == 0) {
        throw std::invalid_argument("--calibration-bins must be positive");
    }
    return opts;
}

solidc::Matrix require_matrix(FMat raw, const char* what) {
    solidc::Matrix result(raw);
    if (!result.valid()) throw std::runtime_error(std::string(what) + " failed");
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            print_usage(argv[0]);
            return 0;
        }
    }

    try {
        const Options opts = parse_options(argc, argv);
        ecg::ModelArtifact model = ecg::load_model(opts.model_path);
        if (model.mlp.output_dim() != ecg::kClassCount ||
            model.mlp.input_dim() != ecg::kFeatureCount) {
            throw std::runtime_error(
                "model dimensions do not match ECG 187-feature 5-class format");
        }

        const ecg::Dataset data =
            ecg::load_dataset_csv(opts.input_csv, ecg::kFeatureCount, ecg::LabelPolicy::Optional);
        solidc::Matrix raw_view =
            solidc::Matrix::view(data.rows, ecg::kFeatureCount, data.features.data());
        solidc::Matrix normalized = model.scaler.transform(raw_view);
        solidc::Matrix logits = model.mlp.forward_logits(normalized);
        solidc::Matrix probs = require_matrix(fmat_softmax_rows(logits.get()), "softmax");
        const std::vector<std::uint8_t> predicted = ecg::predict_labels(probs);

        const std::size_t rows_to_print =
            opts.limit == 0 ? data.rows : std::min(opts.limit, data.rows);
        std::cout << std::fixed << std::setprecision(6);
        for (std::size_t r = 0; r < rows_to_print; ++r) {
            std::cout << "row " << r << ":";
            for (std::size_t c = 0; c < ecg::kClassCount; ++c) {
                std::cout << " P(" << ecg::class_name(static_cast<std::uint8_t>(c))
                          << ")=" << probs.at(r, c);
            }
            std::cout << " -> " << ecg::class_name(predicted[r]);
            if (data.has_labels) {
                const std::uint8_t truth = data.labels[r];
                std::cout << " true=" << ecg::class_name(truth)
                          << (truth == predicted[r] ? " correct" : " WRONG");
            }
            std::cout << "\n";
        }

        if (data.has_labels) {
            const ecg::ClassificationMetrics metrics =
                ecg::evaluate_probabilities(probs, data.labels);
            const ecg::ProbabilityMetrics probability_metrics =
                ecg::evaluate_probability_metrics(probs, data.labels, opts.calibration_bins);
            std::cout << "\n";
            ecg::print_metrics(std::cout, metrics, "Inference evaluation");
            ecg::print_probability_metrics(std::cout, probability_metrics,
                                           "Inference probability/calibration report");
            if (opts.bootstrap_iters > 0) {
                const ecg::BootstrapMetrics bootstrap = ecg::bootstrap_metrics(
                    data.labels, predicted, opts.bootstrap_iters, opts.bootstrap_seed);
                ecg::print_bootstrap_report(std::cout, bootstrap,
                                            "Inference bootstrap uncertainty");
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
