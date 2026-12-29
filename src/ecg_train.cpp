/**
 * @file ecg_train.cpp
 * @brief Command-line trainer for the ECG heartbeat classifier.
 */
#include "benchmark.hpp"
#include "ecg_data.hpp"
#include "loss.hpp"
#include "metrics.hpp"
#include "mlp.hpp"
#include "model_io.hpp"
#include "solidc_cpp.hpp"
#include "train.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum class LossModeCli { Unweighted, Weighted, Both };

struct Options {
    std::string train_csv = "data/mitbih_train.csv";
    std::string test_csv = "data/mitbih_test.csv";
    std::string model_out = "ecg_model.bin";
    int epochs = 30;
    float learning_rate = 1e-3f;
    float weight_decay = 1e-4f;
    int batch_size = 128;
    int patience = 7;
    double min_delta = 1e-4;
    double validation_fraction = 0.10;
    std::uint64_t seed = 42;
    LossModeCli loss_mode = LossModeCli::Both;
    std::size_t benchmark_single_iters = 2000;
    std::size_t benchmark_batch_iters = 20;
};

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --train PATH           training CSV (default: data/mitbih_train.csv)\n"
              << "  --test PATH            test CSV (default: data/mitbih_test.csv)\n"
              << "  --model-out PATH       output model file (default: ecg_model.bin)\n"
              << "  --epochs N             max epochs (default: 30)\n"
              << "  --lr F                 Adam learning rate (default: 0.001)\n"
              << "  --weight-decay F       L2 weight decay (default: 0.0001)\n"
              << "  --batch-size N         mini-batch size (default: 128)\n"
              << "  --patience N           early-stop patience (default: 7)\n"
              << "  --min-delta F          minimum macro-F1 improvement (default: 0.0001)\n"
              << "  --validation-fraction F validation fraction (default: 0.10)\n"
              << "  --seed N               deterministic seed (default: 42)\n"
              << "  --loss-mode MODE       unweighted | weighted | both (default: both)\n"
              << "  --benchmark-iters N    single-beat benchmark iterations (default: 2000)\n"
              << "  --benchmark-batch-iters N batch benchmark iterations (default: 20)\n"
              << "  --help                 show this message\n";
}

std::size_t parse_size(const std::string& text, const char* flag) {
    std::size_t pos = 0;
    const unsigned long long value = std::stoull(text, &pos);
    if (pos != text.size()) throw std::invalid_argument(std::string("invalid value for ") + flag);
    return static_cast<std::size_t>(value);
}

float parse_float(const std::string& text, const char* flag) {
    std::size_t pos = 0;
    const float value = std::stof(text, &pos);
    if (pos != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument(std::string("invalid value for ") + flag);
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--train") {
            opts.train_csv = value("--train");
        } else if (arg == "--test") {
            opts.test_csv = value("--test");
        } else if (arg == "--model-out") {
            opts.model_out = value("--model-out");
        } else if (arg == "--epochs") {
            opts.epochs = static_cast<int>(parse_size(value("--epochs"), "--epochs"));
        } else if (arg == "--lr") {
            opts.learning_rate = parse_float(value("--lr"), "--lr");
        } else if (arg == "--weight-decay") {
            opts.weight_decay = parse_float(value("--weight-decay"), "--weight-decay");
        } else if (arg == "--batch-size") {
            opts.batch_size = static_cast<int>(parse_size(value("--batch-size"), "--batch-size"));
        } else if (arg == "--patience") {
            opts.patience = static_cast<int>(parse_size(value("--patience"), "--patience"));
        } else if (arg == "--min-delta") {
            opts.min_delta = static_cast<double>(parse_float(value("--min-delta"), "--min-delta"));
        } else if (arg == "--validation-fraction") {
            opts.validation_fraction =
                static_cast<double>(parse_float(value("--validation-fraction"), "--validation-fraction"));
        } else if (arg == "--seed") {
            opts.seed = static_cast<std::uint64_t>(parse_size(value("--seed"), "--seed"));
        } else if (arg == "--loss-mode") {
            const std::string mode = value("--loss-mode");
            if (mode == "unweighted") {
                opts.loss_mode = LossModeCli::Unweighted;
            } else if (mode == "weighted") {
                opts.loss_mode = LossModeCli::Weighted;
            } else if (mode == "both") {
                opts.loss_mode = LossModeCli::Both;
            } else {
                throw std::invalid_argument("--loss-mode must be unweighted, weighted or both");
            }
        } else if (arg == "--benchmark-iters") {
            opts.benchmark_single_iters =
                parse_size(value("--benchmark-iters"), "--benchmark-iters");
        } else if (arg == "--benchmark-batch-iters") {
            opts.benchmark_batch_iters =
                parse_size(value("--benchmark-batch-iters"), "--benchmark-batch-iters");
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }
    if (opts.epochs <= 0 || opts.batch_size <= 0 || opts.patience <= 0 ||
        opts.benchmark_single_iters == 0 || opts.benchmark_batch_iters == 0) {
        throw std::invalid_argument("epochs, batch-size, patience and benchmark iterations must be positive");
    }
    if (!(opts.learning_rate > 0.0f) || opts.weight_decay < 0.0f || opts.min_delta < 0.0) {
        throw std::invalid_argument("lr must be positive and weight-decay/min-delta non-negative");
    }
    if (!(opts.validation_fraction > 0.0 && opts.validation_fraction < 1.0)) {
        throw std::invalid_argument("--validation-fraction must be in (0,1)");
    }
    return opts;
}

std::string candidate_name(const char* architecture, ecg::LossWeighting weighting) {
    return std::string(architecture) + "/" + ecg::loss_weighting_name(weighting);
}

struct Candidate {
    std::string name;
    ecg::LossWeighting weighting = ecg::LossWeighting::Unweighted;
    ecg::TrainingResult run;
    double test_macro_f1 = 0.0;
    double test_accuracy = 0.0;
};

std::vector<ecg::LossWeighting> selected_weightings(LossModeCli mode) {
    if (mode == LossModeCli::Unweighted) return {ecg::LossWeighting::Unweighted};
    if (mode == LossModeCli::Weighted) return {ecg::LossWeighting::Weighted};
    return {ecg::LossWeighting::Unweighted, ecg::LossWeighting::Weighted};
}

void print_class_counts(const char* label, const std::vector<std::uint8_t>& labels) {
    std::array<std::size_t, ecg::kClassCount> counts{};
    for (std::uint8_t y : labels) counts[y]++;
    std::cout << label << ":";
    for (std::size_t c = 0; c < ecg::kClassCount; ++c) {
        std::cout << " " << ecg::class_name(static_cast<std::uint8_t>(c)) << "=" << counts[c];
    }
    std::cout << "\n";
}

double median_epoch_seconds(const ecg::TrainingResult& run) {
    if (run.history.empty()) return 0.0;
    std::vector<double> times;
    times.reserve(run.history.size());
    for (const ecg::EpochRecord& record : run.history) times.push_back(record.seconds);
    std::sort(times.begin(), times.end());
    const std::size_t n = times.size();
    return (n % 2 == 1) ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
}

ecg::TrainingResult run_training(const std::string& arch, std::vector<std::size_t> dims,
                                 ecg::LossWeighting weighting,
                                 const std::vector<float>& class_weights,
                                 solidc::Matrix& train_x, solidc::Matrix& train_y,
                                 const solidc::Matrix& val_x, const solidc::Matrix& val_y,
                                 const std::vector<std::uint8_t>& val_labels,
                                 const Options& opts) {
    ecg::TrainConfig config;
    config.epochs = opts.epochs;
    config.learning_rate = opts.learning_rate;
    config.weight_decay = opts.weight_decay;
    config.batch_size = opts.batch_size;
    config.patience = opts.patience;
    config.min_delta = opts.min_delta;
    config.seed = opts.seed;
    ecg::MLP model(std::move(dims), config.seed);
    std::cout << "\nTraining " << arch << " [" << ecg::loss_weighting_name(weighting)
              << "] ...\n";
    ecg::TrainingResult result = ecg::train_model(
        std::move(model), weighting, class_weights, train_x, train_y, val_x, val_y, val_labels,
        config);
    std::cout << "  epochs run=" << result.history.size()
              << " best_epoch=" << result.best_epoch
              << " best_val_macro_f1=" << std::fixed << std::setprecision(4)
              << result.best_validation_macro_f1
              << " best_val_acc=" << result.best_validation_accuracy
              << " total_s=" << std::setprecision(3) << result.total_seconds
              << " median_epoch_ms=" << std::setprecision(3)
              << (median_epoch_seconds(result) * 1e3) << "\n";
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
        std::cout << "ECG heartbeat classifier (solidc C++20)\n";
        std::cout << "-------------------------------------\n";

        ecg::Dataset train_data =
            ecg::load_dataset_csv(opts.train_csv, ecg::kFeatureCount, ecg::LabelPolicy::Required);
        print_class_counts("Training file classes", train_data.labels);

        const ecg::StratifiedSplit split = ecg::stratified_split(
            train_data.labels, opts.validation_fraction, opts.seed, ecg::kClassCount);
        ecg::SubsetMatrices train = ecg::make_subset(train_data, split.train_indices);
        ecg::SubsetMatrices val = ecg::make_subset(train_data, split.validation_indices);
        print_class_counts("Train split classes", train.labels);
        print_class_counts("Validation split classes", val.labels);
        std::cout << "Split sizes: train=" << train.x.rows() << " val=" << val.x.rows() << "\n";
        train_data.features.clear();
        train_data.features.shrink_to_fit();
        train_data.labels.clear();
        train_data.labels.shrink_to_fit();

        const std::vector<float> class_weights =
            ecg::balanced_class_weights(train.labels, ecg::kClassCount);
        std::cout << "Balanced class weights (N/S/V/F/Q):";
        for (float w : class_weights) std::cout << " " << std::fixed << std::setprecision(4) << w;
        std::cout << "\n";

        solidc::Scaler scaler;
        scaler.fit(train.x);
        std::size_t constant_columns = 0;
        for (std::size_t c = 0; c < ecg::kFeatureCount; ++c) {
            bool constant = true;
            const float first = train.x.at(0, c);
            for (std::size_t r = 1; r < train.x.rows(); ++r) {
                if (train.x.at(r, c) != first) {
                    constant = false;
                    break;
                }
            }
            if (constant) ++constant_columns;
        }
        std::cout << "Normalization fitted on training split only; constant columns="
                  << constant_columns << " (std forced to 1)\n";
        train.x = scaler.transform(train.x);
        val.x = scaler.transform(val.x);

        const std::vector<ecg::LossWeighting> weightings = selected_weightings(opts.loss_mode);
        std::vector<Candidate> candidates;
        candidates.reserve(weightings.size() * 2);

        // Requirement: baseline first, then the MLP.
        for (ecg::LossWeighting weighting : weightings) {
            ecg::TrainingResult run =
                run_training("baseline-softmax-regression",
                             {ecg::kFeatureCount, ecg::kClassCount}, weighting, class_weights,
                             train.x, train.y, val.x, val.y, val.labels, opts);
            candidates.push_back(Candidate{candidate_name("baseline", weighting), weighting,
                                           std::move(run), 0.0, 0.0});
        }
        for (ecg::LossWeighting weighting : weightings) {
            ecg::TrainingResult run =
                run_training("mlp-187-64-32-5", {ecg::kFeatureCount, 64, 32, ecg::kClassCount},
                             weighting, class_weights, train.x, train.y, val.x, val.y, val.labels,
                             opts);
            candidates.push_back(Candidate{candidate_name("mlp", weighting), weighting,
                                           std::move(run), 0.0, 0.0});
        }

        std::size_t best_index = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            if (candidates[i].run.best_validation_macro_f1 >
                    candidates[best_index].run.best_validation_macro_f1 + 1e-12 ||
                (std::fabs(candidates[i].run.best_validation_macro_f1 -
                           candidates[best_index].run.best_validation_macro_f1) <= 1e-12 &&
                 candidates[i].run.best_validation_accuracy >
                     candidates[best_index].run.best_validation_accuracy)) {
                best_index = i;
            }
        }

        const Candidate& best = candidates[best_index];
        ecg::save_model(opts.model_out, best.run.model, scaler);
        std::cout << "\nSelected model: " << best.name
                  << " (best validation macro F1=" << std::fixed << std::setprecision(4)
                  << best.run.best_validation_macro_f1 << ")\n";
        std::cout << "Saved model to " << opts.model_out << "\n";

        // Test set is loaded only after model selection is fixed.
        ecg::Dataset test_data =
            ecg::load_dataset_csv(opts.test_csv, ecg::kFeatureCount, ecg::LabelPolicy::Required);
        print_class_counts("Test file classes", test_data.labels);
        std::vector<std::size_t> test_indices(test_data.rows);
        std::iota(test_indices.begin(), test_indices.end(), 0);
        ecg::SubsetMatrices test = ecg::make_subset(test_data, test_indices);
        test.x = scaler.transform(test.x);

        for (Candidate& candidate : candidates) {
            solidc::Matrix logits = candidate.run.model.forward_logits(test.x);
            const std::vector<float> weights_for_loss =
                candidate.weighting == ecg::LossWeighting::Weighted ? class_weights
                                                                     : std::vector<float>{};
            const float test_loss = ecg::cross_entropy_loss(logits, test.y, candidate.weighting,
                                                            weights_for_loss);
            solidc::Matrix probs(fmat_softmax_rows(logits.get()));
            if (!probs.valid()) throw std::runtime_error("failed to compute test probabilities");
            const ecg::ClassificationMetrics metrics =
                ecg::evaluate_probabilities(probs, test.labels);
            candidate.test_macro_f1 = metrics.macro_f1;
            candidate.test_accuracy = metrics.accuracy;
            std::cout << "test " << candidate.name << " loss=" << std::fixed
                      << std::setprecision(4) << test_loss << " acc=" << metrics.accuracy
                      << " macro_f1=" << metrics.macro_f1 << "\n";
        }

        std::cout << "\nComparison (validation-selected model: " << best.name << ")\n";
        std::cout << "  candidate               best_epoch  val_macro_f1  val_acc  test_macro_f1  "
                     "test_acc  median_epoch_ms\n";
        for (const Candidate& candidate : candidates) {
            std::cout << "  " << std::left << std::setw(23) << candidate.name << std::right
                      << std::setw(9) << candidate.run.best_epoch << std::setw(14)
                      << std::fixed << std::setprecision(4)
                      << candidate.run.best_validation_macro_f1 << std::setw(10)
                      << candidate.run.best_validation_accuracy << std::setw(14)
                      << candidate.test_macro_f1 << std::setw(10) << candidate.test_accuracy
                      << std::setw(16) << (median_epoch_seconds(candidate.run) * 1e3) << "\n";
        }

        const Candidate& selected = candidates[best_index];
        solidc::Matrix selected_logits = selected.run.model.forward_logits(test.x);
        solidc::Matrix selected_probs(fmat_softmax_rows(selected_logits.get()));
        if (!selected_probs.valid()) throw std::runtime_error("failed to compute selected probs");
        const ecg::ClassificationMetrics final_metrics =
            ecg::evaluate_probabilities(selected_probs, test.labels);
        std::cout << "\n";
        ecg::print_metrics(std::cout, final_metrics, "Final held-out test report");

        std::size_t batch_rows = std::min<std::size_t>(1024, test.x.rows());
        solidc::Matrix single_view = solidc::Matrix::view(1, ecg::kFeatureCount, test.x.data());
        solidc::Matrix batch_view =
            solidc::Matrix::view(batch_rows, ecg::kFeatureCount, test.x.data());
        const ecg::BenchmarkResult bench = ecg::benchmark_inference(
            selected.run.model, single_view, batch_view, opts.benchmark_single_iters,
            opts.benchmark_batch_iters);
        std::cout << "\nInference benchmark (Release build recommended)\n";
        std::cout << "  single-beat median : " << std::fixed << std::setprecision(2)
                  << (bench.single_median_ns / 1e3) << " us\n";
        std::cout << "  single-beat p99    : " << (bench.single_p99_ns / 1e3) << " us\n";
        std::cout << "  batch size         : " << bench.batch_size << "\n";
        std::cout << "  batch latency      : " << bench.batch_latency_ms << " ms\n";
        std::cout << "  batch throughput   : " << std::setprecision(1)
                  << bench.batch_throughput_samples_per_sec << " samples/sec\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
