/**
 * @file test_ecgml.cpp
 * @brief Unit and small integration tests for the ECGML project.
 *
 * Covers CSV validation, stratified splitting, wrapper copy semantics,
 * normalization with zero-variance columns, metrics, model persistence
 * corruption checks, finite-difference gradients, and an overfit test.
 */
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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void report_failure(const char* file, int line, const std::string& message) {
    std::cerr << "[FAIL] " << file << ":" << line << ": " << message << "\n";
    ++g_failures;
}

#define CHECK(cond)                                             \
    do {                                                        \
        ++g_checks;                                             \
        if (!(cond)) report_failure(__FILE__, __LINE__, #cond); \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                                      \
    do {                                                                                       \
        ++g_checks;                                                                            \
        const double a_ = static_cast<double>(actual);                                         \
        const double e_ = static_cast<double>(expected);                                       \
        if (!(std::fabs(a_ - e_) <= (tol))) {                                                  \
            std::ostringstream oss_;                                                           \
            oss_ << #actual << " = " << a_ << ", expected " << e_ << " (tol " << (tol) << ")"; \
            report_failure(__FILE__, __LINE__, oss_.str());                                    \
        }                                                                                      \
    } while (0)

#define EXPECT_THROW(stmt, needle)                                                               \
    do {                                                                                         \
        ++g_checks;                                                                              \
        bool thrown_ = false;                                                                    \
        std::string message_;                                                                    \
        try {                                                                                    \
            stmt;                                                                                \
        } catch (const std::exception& e_) {                                                     \
            thrown_ = true;                                                                      \
            message_ = e_.what();                                                                \
        }                                                                                        \
        if (!thrown_) {                                                                          \
            report_failure(__FILE__, __LINE__, std::string("expected exception for: ") + #stmt); \
        } else if (message_.find(needle) == std::string::npos) {                                 \
            report_failure(                                                                      \
                __FILE__, __LINE__,                                                              \
                "exception message '" + message_ + "' missing '" + std::string(needle) + "'");   \
        }                                                                                        \
    } while (0)

std::filesystem::path test_temp_path(const std::string& stem, const std::string& ext) {
    static int counter = 0;
    ++counter;
    const auto dir = std::filesystem::temp_directory_path() / "ecgml_tests";
    std::filesystem::create_directories(dir);
    return dir / (stem + "_" + std::to_string(counter) + ext);
}

struct TempFile {
    std::filesystem::path path;
    TempFile(const std::string& stem, const std::string& ext = ".csv")
        : path(test_temp_path(stem, ext)) {}
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

void write_text(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("write_text: cannot open " + path.string());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!out) throw std::runtime_error("write_text: failed writing " + path.string());
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("read_bytes: cannot open " + path.string());
    const auto size = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    std::vector<std::uint8_t> data(size);
    if (size > 0) {
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
        if (!in) throw std::runtime_error("read_bytes: failed reading " + path.string());
    }
    return data;
}

void write_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("write_bytes: cannot open " + path.string());
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("write_bytes: failed writing " + path.string());
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<std::uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

void fix_checksum(std::vector<std::uint8_t>& bytes) {
    if (bytes.size() < 8) return;
    const std::size_t payload = bytes.size() - 8;
    const std::uint64_t checksum = fnv1a64(bytes.data(), payload);
    for (int i = 0; i < 8; ++i) {
        bytes[payload + static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>((checksum >> (8 * i)) & 0xFFu);
    }
}

std::string make_row4(float a, float b, float c, float d, float label) {
    std::ostringstream out;
    out << std::setprecision(9) << a << "," << b << "," << c << "," << d << "," << label << "\n";
    return out.str();
}

void test_csv_parsing() {
    {
        TempFile file("valid_labels");
        write_text(file.path, make_row4(0.1f, 0.2f, 0.3f, 0.4f, 0.0f) +
                                  make_row4(1.0f, 2.0f, 3.0f, 4.0f, 4.0f) +
                                  make_row4(-1.0f, -2.0f, -3.0f, -4.0f, 2.0f));
        ecg::Dataset data =
            ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required);
        CHECK(data.rows == 3);
        CHECK(data.feature_count == 4);
        CHECK(data.has_labels);
        CHECK(data.features.size() == 12);
        CHECK(data.labels.size() == 3);
        CHECK_NEAR(data.features[0], 0.1f, 1e-6);
        CHECK_NEAR(data.features[5], 2.0f, 1e-6);
        CHECK_NEAR(data.features[8], -1.0f, 1e-6);
        CHECK(data.labels[0] == 0 && data.labels[1] == 4 && data.labels[2] == 2);
    }
    {
        TempFile file("valid_unlabeled");
        write_text(file.path, "0.1,0.2,0.3,0.4\n1,2,3,4\n");
        ecg::Dataset data =
            ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Optional);
        CHECK(data.rows == 2);
        CHECK(!data.has_labels);
        CHECK(data.labels.empty());
    }
    {
        TempFile file("bad_fields");
        write_text(file.path, "0.1,0.2,0.3,0.4,0.0\n0.1,0.2,0.3\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 2");
    }
    {
        TempFile file("bad_nan");
        write_text(file.path, make_row4(0.1f, 0.2f, 0.3f, 0.4f, 0.0f) +
                                  make_row4(std::numeric_limits<float>::quiet_NaN(), 2, 3, 4, 1));
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 2");
    }
    {
        TempFile file("bad_inf");
        write_text(file.path, "0.1,0.2,0.3,inf,0.0\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 1");
    }
    {
        TempFile file("bad_label_range");
        write_text(file.path, "0.1,0.2,0.3,0.4,0.0\n0.1,0.2,0.3,0.4,5.0\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 2");
    }
    {
        TempFile file("bad_label_frac");
        write_text(file.path, "0.1,0.2,0.3,0.4,1.5\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 1");
    }
    {
        TempFile file("bad_label_negative");
        write_text(file.path, "0.1,0.2,0.3,0.4,-1.0\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 1");
    }
    {
        TempFile file("bad_label_nan");
        write_text(file.path, "0.1,0.2,0.3,0.4,nan\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 1");
    }
    {
        TempFile file("empty_field");
        write_text(file.path, "0.1,,0.3,0.4,0.0\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 1");
    }
    {
        TempFile file("blank_line");
        write_text(file.path, "0.1,0.2,0.3,0.4,0.0\n\n0.1,0.2,0.3,0.4,0.0\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "line 2");
    }
    {
        TempFile file("inconsistent_layout");
        write_text(file.path, "0.1,0.2,0.3,0.4\n0.1,0.2,0.3,0.4,0.0\n");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Optional),
                     "line 2");
    }
    {
        TempFile file("empty_file");
        write_text(file.path, "");
        EXPECT_THROW(ecg::load_dataset_csv(file.path.string(), 4, ecg::LabelPolicy::Required),
                     "no data rows");
    }
    {
        EXPECT_THROW(
            ecg::load_dataset_csv("/nonexistent/ecgml_missing.csv", 4, ecg::LabelPolicy::Required),
            "cannot open");
    }
}

void test_split() {
    std::vector<std::uint8_t> labels;
    for (std::uint8_t c = 0; c < 5; ++c) {
        for (int i = 0; i < 20; ++i) labels.push_back(c);
    }
    const ecg::StratifiedSplit a = ecg::stratified_split(labels, 0.10, 123);
    const ecg::StratifiedSplit b = ecg::stratified_split(labels, 0.10, 123);
    CHECK(a.train_indices == b.train_indices);
    CHECK(a.validation_indices == b.validation_indices);
    CHECK(a.train_indices.size() + a.validation_indices.size() == labels.size());
    CHECK(a.validation_indices.size() == 10);

    std::vector<bool> seen(labels.size(), false);
    std::array<std::size_t, 5> val_counts{};
    for (std::size_t idx : a.train_indices) {
        CHECK(idx < labels.size());
        CHECK(!seen[idx]);
        seen[idx] = true;
    }
    for (std::size_t idx : a.validation_indices) {
        CHECK(idx < labels.size());
        CHECK(!seen[idx]);
        seen[idx] = true;
        val_counts[labels[idx]]++;
    }
    for (std::size_t c = 0; c < 5; ++c) CHECK(val_counts[c] == 2);

    const ecg::StratifiedSplit c = ecg::stratified_split(labels, 0.10, 999);
    CHECK(!(a.train_indices == c.train_indices && a.validation_indices == c.validation_indices));

    std::vector<std::uint8_t> single_class = {0, 1, 2, 3, 4};
    const ecg::StratifiedSplit small = ecg::stratified_split(single_class, 0.10, 7);
    CHECK(small.validation_indices.empty());
    CHECK(small.train_indices.size() == 5);

    EXPECT_THROW(ecg::stratified_split(labels, 0.0, 1), "validation_fraction");
    EXPECT_THROW(ecg::stratified_split(labels, 1.0, 1), "validation_fraction");
    std::vector<std::uint8_t> bad = {0, 7};
    EXPECT_THROW(ecg::stratified_split(bad, 0.1, 1), "invalid label");
}

void test_wrapper_and_scaler() {
    // Empty copies must work.
    solidc::Matrix empty;
    CHECK(empty.empty());
    solidc::Matrix empty_copy(empty);
    CHECK(empty_copy.empty());
    solidc::Matrix empty_assigned = solidc::Matrix::zeros(1, 1);
    empty_assigned = empty;
    CHECK(empty_assigned.empty());

    // Deep copy semantics and self-assignment.
    std::vector<float> values = {1, 2, 3, 4};
    solidc::Matrix original = solidc::Matrix::from_vector(2, 2, values);
    solidc::Matrix copy(original);
    CHECK(copy.valid() && copy.rows() == 2 && copy.cols() == 2);
    CHECK_NEAR(copy.at(0, 0), 1.0f, 0.0);
    copy.set(0, 0, 99.0f);
    CHECK_NEAR(original.at(0, 0), 1.0f, 0.0);
    solidc::Matrix assigned = solidc::Matrix::zeros(1, 1);
    assigned = original;
    CHECK_NEAR(assigned.at(1, 1), 4.0f, 0.0);
    assigned = assigned;
    CHECK_NEAR(assigned.at(1, 1), 4.0f, 0.0);
    solidc::Matrix moved = std::move(copy);
    CHECK(moved.valid());
    CHECK(copy.empty());

    // View copy is a deep owning copy; view destructor must not free backing.
    std::vector<float> backing = {1, 2, 3, 4};
    {
        solidc::Matrix view = solidc::Matrix::view(2, 2, backing.data());
        CHECK(view.valid());
        CHECK(!view.owns_data());
        solidc::Matrix deep(view);
        CHECK(deep.owns_data());
        deep.set(0, 1, 7.0f);
        CHECK_NEAR(backing[1], 2.0f, 0.0);
    }
    CHECK_NEAR(backing[0], 1.0f, 0.0);

    // Scaler with a constant/zero-variance column.
    std::vector<float> x_values = {
        1, 5, 10, 2, 5, 20, 3, 5, 30, 4, 5, 40,
    };
    solidc::Matrix x = solidc::Matrix::from_vector(4, 3, x_values);
    solidc::Scaler scaler;
    scaler.fit(x);
    const std::vector<float> means = scaler.mean_values();
    const std::vector<float> stds = scaler.std_values();
    CHECK_NEAR(means[1], 5.0f, 1e-6);
    CHECK_NEAR(stds[1], 1.0f, 1e-6);
    solidc::Matrix z = scaler.transform(x);
    CHECK_NEAR(z.at(0, 1), 0.0f, 1e-6);
    CHECK_NEAR(z.at(3, 1), 0.0f, 1e-6);
    solidc::Matrix roundtrip = solidc::Scaler::from_params(means, stds).transform(x);
    for (std::size_t i = 0; i < 12; ++i) CHECK_NEAR(roundtrip.data()[i], z.data()[i], 1e-5);

    solidc::Scaler copied = scaler;
    CHECK(copied.mean_values() == means);
    const std::vector<float> bad_mean = {1.0f};
    const std::vector<float> bad_std = {0.0f};
    EXPECT_THROW(solidc::Scaler::from_params(bad_mean, bad_std), "invalid parameters");
}

void test_metrics() {
    ecg::ConfusionMatrix cm;
    ecg::ConfusionMatrix known;
    known.counts[0][0] = 8;
    known.counts[1][0] = 2;  // class 1 misclassified as 0
    known.counts[0][1] = 2;  // class 0 misclassified as 1
    known.counts[1][1] = 5;
    const ecg::ClassificationMetrics m = ecg::metrics_from_confusion(known);
    CHECK_NEAR(m.accuracy, 13.0 / 17.0, 1e-9);
    CHECK(m.support[0] == 10 && m.support[1] == 7 && m.support[2] == 0);
    CHECK_NEAR(m.precision[0], 8.0 / 10.0, 1e-9);
    CHECK_NEAR(m.recall[0], 8.0 / 10.0, 1e-9);
    CHECK_NEAR(m.specificity[0], 5.0 / 7.0, 1e-9);
    CHECK_NEAR(m.npv[0], 5.0 / 7.0, 1e-9);
    CHECK_NEAR(m.f1[0], 0.8, 1e-9);
    CHECK_NEAR(m.precision[1], 5.0 / 7.0, 1e-9);
    CHECK_NEAR(m.recall[1], 5.0 / 7.0, 1e-9);
    CHECK_NEAR(m.specificity[1], 8.0 / 10.0, 1e-9);
    CHECK_NEAR(m.npv[1], 8.0 / 10.0, 1e-9);
    CHECK_NEAR(m.f1[1], 5.0 / 7.0, 1e-9);
    CHECK_NEAR(m.macro_f1, (0.8 + 5.0 / 7.0) / 5.0, 1e-9);
    CHECK_NEAR(m.macro_specificity, (5.0 / 7.0 + 0.8 + 1.0 + 1.0 + 1.0) / 5.0, 1e-9);
    CHECK(m.precision[2] == 0.0 && m.recall[2] == 0.0 && m.f1[2] == 0.0);

    const std::vector<std::uint8_t> truth = {0, 0, 1, 1, 2};
    const std::vector<std::uint8_t> pred = {0, 1, 1, 1, 2};
    const ecg::ClassificationMetrics m2 = ecg::compute_metrics(truth, pred);
    CHECK_NEAR(m2.accuracy, 4.0 / 5.0, 1e-9);
    CHECK(m2.confusion.counts[0][0] == 1 && m2.confusion.counts[0][1] == 1);
    CHECK(m2.confusion.counts[1][1] == 2 && m2.confusion.counts[2][2] == 1);

    std::vector<float> probs = {0.8f, 0.1f, 0.05f, 0.03f, 0.02f, 0.1f, 0.7f, 0.1f, 0.05f, 0.05f};
    solidc::Matrix prob_mat = solidc::Matrix::from_vector(2, 5, probs);
    const std::vector<std::uint8_t> predicted = ecg::predict_labels(prob_mat);
    CHECK(predicted[0] == 0 && predicted[1] == 1);
    const std::vector<std::uint8_t> truth2 = {0, 0};
    const ecg::ClassificationMetrics m3 = ecg::evaluate_probabilities(prob_mat, truth2);
    CHECK_NEAR(m3.accuracy, 0.5, 1e-9);
    EXPECT_THROW(ecg::compute_metrics(truth, {0, 1}), "size mismatch");
    EXPECT_THROW(cm.add(5, 0), "label out of range");
}

void test_extended_metrics() {
    // Four samples with non-perfect class-0 separation and perfect class-1
    // separation; classes 2..4 have no support.
    const std::vector<float> probs = {
        0.7f, 0.3f, 0.0f, 0.0f, 0.0f, 0.4f, 0.6f, 0.0f, 0.0f, 0.0f,
        0.6f, 0.4f, 0.0f, 0.0f, 0.0f, 0.2f, 0.8f, 0.0f, 0.0f, 0.0f,
    };
    solidc::Matrix prob_mat = solidc::Matrix::from_vector(4, 5, probs);
    const std::vector<std::uint8_t> truth = {0, 0, 1, 1};
    const ecg::ProbabilityMetrics pm = ecg::evaluate_probability_metrics(prob_mat, truth, 2);
    CHECK_NEAR(pm.auroc[0], 0.75, 1e-9);
    CHECK_NEAR(pm.auprc[0], 5.0 / 6.0, 1e-9);
    CHECK_NEAR(pm.auroc[1], 0.75, 1e-9);
    CHECK_NEAR(pm.auprc[1], 5.0 / 6.0, 1e-9);
    CHECK(pm.auroc[2] == 0.0 && pm.auprc[2] == 0.0);
    CHECK_NEAR(pm.macro_auroc, 0.75, 1e-9);
    CHECK_NEAR(pm.macro_auprc, 5.0 / 6.0, 1e-9);
    const double expected_log_loss =
        -(std::log(0.7) + std::log(0.4) + std::log(0.4) + std::log(0.8)) / 4.0;
    CHECK_NEAR(pm.log_loss, expected_log_loss, 1e-6);
    CHECK_NEAR(pm.brier, 0.425, 1e-6);
    CHECK_NEAR(pm.ece, 0.175, 1e-6);
    CHECK(pm.reliability.size() == 2);
    CHECK(pm.reliability[0].count == 0);
    CHECK(pm.reliability[1].count == 4);
    CHECK_NEAR(pm.reliability[1].avg_confidence, 0.675, 1e-6);
    CHECK_NEAR(pm.reliability[1].accuracy, 0.5, 1e-9);

    const std::array<double, ecg::kClassCount> thresholds =
        ecg::select_class_thresholds(prob_mat, truth);
    CHECK_NEAR(thresholds[0], 0.4, 1e-6);
    CHECK_NEAR(thresholds[1], 0.4, 1e-6);
    CHECK_NEAR(thresholds[2], 0.5, 1e-9);
    const std::array<ecg::OperatingPoint, ecg::kClassCount> points =
        ecg::evaluate_class_thresholds(prob_mat, truth, thresholds);
    CHECK_NEAR(points[0].precision, 2.0 / 3.0, 1e-6);
    CHECK_NEAR(points[0].recall, 1.0, 1e-9);
    CHECK_NEAR(points[0].specificity, 0.5, 1e-9);
    CHECK_NEAR(points[0].npv, 1.0, 1e-9);
    CHECK_NEAR(points[0].f1, 0.8, 1e-6);
    CHECK_NEAR(points[1].precision, 2.0 / 3.0, 1e-6);
    CHECK_NEAR(points[1].recall, 1.0, 1e-9);
    CHECK_NEAR(points[1].specificity, 0.5, 1e-9);
    CHECK_NEAR(points[1].f1, 0.8, 1e-6);
    CHECK(points[2].precision == 0.0 && points[2].recall == 0.0 && points[2].f1 == 0.0);
    CHECK_NEAR(points[2].specificity, 1.0, 1e-9);
    CHECK_NEAR(points[2].npv, 1.0, 1e-9);

    // Bootstrap: all-correct has degenerate [1, 1] intervals, and repeated
    // calls with the same seed are deterministic.
    std::vector<std::uint8_t> all_truth;
    for (int repeat = 0; repeat < 20; ++repeat) {
        for (std::uint8_t c = 0; c < 5; ++c) all_truth.push_back(c);
    }
    const ecg::BootstrapMetrics perfect = ecg::bootstrap_metrics(all_truth, all_truth, 50, 7);
    CHECK(perfect.iterations == 50);
    CHECK_NEAR(perfect.accuracy.lower, 1.0, 1e-12);
    CHECK_NEAR(perfect.accuracy.upper, 1.0, 1e-12);
    CHECK_NEAR(perfect.macro_f1.lower, 1.0, 1e-12);
    CHECK_NEAR(perfect.macro_f1.upper, 1.0, 1e-12);
    CHECK_NEAR(perfect.recall[3].lower, 1.0, 1e-12);
    const std::vector<std::uint8_t> mixed_truth = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
    const std::vector<std::uint8_t> mixed_pred = {0, 1, 1, 1, 2, 0, 3, 3, 4, 2};
    const ecg::BootstrapMetrics b1 = ecg::bootstrap_metrics(mixed_truth, mixed_pred, 200, 99);
    const ecg::BootstrapMetrics b2 = ecg::bootstrap_metrics(mixed_truth, mixed_pred, 200, 99);
    CHECK(b1.accuracy.lower == b2.accuracy.lower && b1.accuracy.upper == b2.accuracy.upper);
    CHECK(b1.macro_f1.lower == b2.macro_f1.lower && b1.macro_f1.upper == b2.macro_f1.upper);
    CHECK(b1.accuracy.lower >= 0.0 && b1.accuracy.lower <= b1.accuracy.upper);
    CHECK(b1.accuracy.upper <= 1.0);
    const ecg::BootstrapMetrics disabled = ecg::bootstrap_metrics(mixed_truth, mixed_pred, 0, 99);
    CHECK(disabled.iterations == 0);
    CHECK(disabled.accuracy.lower == 0.0 && disabled.accuracy.upper == 0.0);

    const std::vector<float> bad_probs = {1.2f, 0.0f, 0.0f, 0.0f, 0.0f};
    solidc::Matrix bad_mat = solidc::Matrix::from_vector(1, 5, bad_probs);
    EXPECT_THROW(ecg::evaluate_probability_metrics(bad_mat, {0}), "out of range");
    EXPECT_THROW(ecg::evaluate_probability_metrics(prob_mat, truth, 0), "calibration_bins");
    EXPECT_THROW(ecg::bootstrap_metrics(mixed_truth, {0, 1}, 10, 1), "size mismatch");
    EXPECT_THROW(ecg::bootstrap_metrics(mixed_truth, mixed_pred, 10, 1, 1.0), "confidence_level");
}

void test_group_split() {
    {
        TempFile file("groups", ".txt");
        write_text(file.path, "100\n101\n102\n");
        const std::vector<std::string> ids = ecg::load_group_ids(file.path.string(), 3);
        CHECK(ids.size() == 3 && ids[0] == "100" && ids[2] == "102");
        EXPECT_THROW(ecg::load_group_ids(file.path.string(), 2), "expected 2 group ids");
    }
    {
        TempFile file("groups_blank", ".txt");
        write_text(file.path, "100\n\n102\n");
        EXPECT_THROW(ecg::load_group_ids(file.path.string(), 3), "line 2");
    }

    std::vector<std::uint8_t> labels;
    std::vector<std::string> groups;
    for (std::size_t g = 0; g < 10; ++g) {
        for (std::size_t k = 0; k < 6; ++k) {
            labels.push_back(static_cast<std::uint8_t>((g + k) % 5));
            groups.push_back("record_" + std::to_string(g));
        }
    }
    const ecg::StratifiedSplit a = ecg::grouped_stratified_split(labels, groups, 0.20, 123);
    const ecg::StratifiedSplit b = ecg::grouped_stratified_split(labels, groups, 0.20, 123);
    CHECK(a.train_indices == b.train_indices);
    CHECK(a.validation_indices == b.validation_indices);
    CHECK(!a.train_indices.empty() && !a.validation_indices.empty());
    CHECK(a.train_indices.size() + a.validation_indices.size() == labels.size());
    std::vector<bool> seen(labels.size(), false);
    for (std::size_t index : a.train_indices) {
        CHECK(index < labels.size() && !seen[index]);
        seen[index] = true;
    }
    for (std::size_t index : a.validation_indices) {
        CHECK(index < labels.size() && !seen[index]);
        seen[index] = true;
    }
    std::vector<bool> train_seen(labels.size(), false);
    std::vector<bool> val_seen(labels.size(), false);
    for (std::size_t index : a.train_indices) train_seen[index] = true;
    for (std::size_t index : a.validation_indices) val_seen[index] = true;
    for (std::size_t g = 0; g < 10; ++g) {
        bool in_train = false;
        bool in_val = false;
        for (std::size_t k = 0; k < 6; ++k) {
            const std::size_t row = g * 6 + k;
            in_train = in_train || train_seen[row];
            in_val = in_val || val_seen[row];
        }
        CHECK(in_train != in_val);
    }

    const std::vector<std::uint8_t> two_labels = {0, 0, 1, 1};
    const std::vector<std::string> two_groups = {"a", "a", "b", "b"};
    const ecg::StratifiedSplit two = ecg::grouped_stratified_split(two_labels, two_groups, 0.5, 5);
    CHECK(two.train_indices.size() == 2 && two.validation_indices.size() == 2);

    const std::vector<std::uint8_t> one_labels = {0, 1};
    const std::vector<std::string> one_group = {"only", "only"};
    const ecg::StratifiedSplit one = ecg::grouped_stratified_split(one_labels, one_group, 0.5, 5);
    CHECK(one.train_indices.size() == 2 && one.validation_indices.empty());

    EXPECT_THROW(ecg::grouped_stratified_split(labels, {"a"}, 0.2, 1), "size mismatch");
    EXPECT_THROW(ecg::grouped_stratified_split(two_labels, {"a", "", "b", "b"}, 0.5, 1),
                 "empty group id");
    EXPECT_THROW(ecg::grouped_stratified_split({0, 8}, {"a", "b"}, 0.5, 1), "invalid label");
    EXPECT_THROW(ecg::grouped_stratified_split(labels, groups, 0.0, 1), "validation_fraction");
}

void test_model_io() {
    TempFile file("model", ".bin");
    ecg::MLP model({4, 6, 3}, 77, true);
    const std::vector<float> mean = {0.1f, -0.2f, 0.3f, 0.4f};
    const std::vector<float> stddev = {1.1f, 0.9f, 2.0f, 0.5f};
    solidc::Scaler scaler = solidc::Scaler::from_params(mean, stddev);
    ecg::save_model(file.path.string(), model, scaler);

    ecg::ModelArtifact loaded = ecg::load_model(file.path.string());
    CHECK(loaded.mlp.dims() == model.dims());
    CHECK(loaded.scaler.mean_values() == mean);
    CHECK(loaded.scaler.std_values() == stddev);
    for (std::size_t l = 0; l < model.layer_count(); ++l) {
        CHECK(loaded.mlp.weight(l).rows() == model.weight(l).rows());
        CHECK(loaded.mlp.weight(l).cols() == model.weight(l).cols());
        for (std::size_t i = 0; i < model.weight(l).rows() * model.weight(l).cols(); ++i) {
            CHECK_NEAR(loaded.mlp.weight(l).data()[i], model.weight(l).data()[i], 0.0);
        }
        for (std::size_t i = 0; i < model.bias(l).cols(); ++i) {
            CHECK_NEAR(loaded.mlp.bias(l).data()[i], model.bias(l).data()[i], 0.0);
        }
    }
    std::vector<float> input_values = {0.5f, -1.0f, 0.25f, 2.0f, 1.0f, 0.0f, -0.5f, 0.75f};
    solidc::Matrix input = solidc::Matrix::from_vector(2, 4, input_values);
    solidc::Matrix p_orig = model.predict_probs(input);
    solidc::Matrix p_loaded = loaded.mlp.predict_probs(input);
    for (std::size_t i = 0; i < p_orig.rows() * p_orig.cols(); ++i) {
        CHECK_NEAR(p_loaded.data()[i], p_orig.data()[i], 1e-6);
    }

    const std::vector<std::uint8_t> original = read_bytes(file.path);
    {
        TempFile bad("bad_checksum", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes[bytes.size() / 2] ^= 0x01u;
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "checksum");
    }
    {
        TempFile bad("truncated", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes.pop_back();
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "checksum");
    }
    {
        TempFile bad("trailing", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes.push_back(0x42u);
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "checksum");
    }
    {
        TempFile bad("bad_magic", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes[0] = 'X';
        fix_checksum(bytes);
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "magic");
    }
    {
        TempFile bad("bad_version", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes[8] = 9;
        fix_checksum(bytes);
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "version");
    }
    {
        TempFile bad("bad_endian", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes[12] ^= 0xFFu;
        fix_checksum(bytes);
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "endianness");
    }
    {
        TempFile bad("bad_header", ".bin");
        std::vector<std::uint8_t> bytes = original;
        bytes.resize(10);
        write_bytes(bad.path, bytes);
        EXPECT_THROW(ecg::load_model(bad.path.string()), "truncated");
    }
}

void test_gradient_check() {
    ecg::MLP model({4, 5, 3}, 2024, true);
    std::vector<float> x_values = {
        0.2f,  -0.4f, 0.7f,  0.1f,  -0.3f, 0.5f, 0.2f, -0.6f, 0.8f,  0.1f,
        -0.2f, 0.4f,  -0.7f, -0.1f, 0.3f,  0.5f, 0.0f, 0.6f,  -0.5f, 0.2f,
    };
    std::vector<float> y_values = {
        1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0,
    };
    solidc::Matrix x = solidc::Matrix::from_vector(5, 4, x_values);
    solidc::Matrix y = solidc::Matrix::from_vector(5, 3, y_values);
    const std::vector<float> class_weights = {1.0f, 1.5f, 0.5f};

    for (const ecg::LossWeighting weighting :
         {ecg::LossWeighting::Unweighted, ecg::LossWeighting::Weighted}) {
        const ecg::ForwardCache cache = model.forward(x);
        ecg::LossAndGrad analytic =
            ecg::cross_entropy_loss_and_grad(cache.logits, y, weighting, class_weights);
        const std::vector<ecg::LayerGradients> grads =
            model.compute_gradients(x, cache, analytic.grad);
        const float h = 1e-3f;

        for (std::size_t l = 0; l < model.layer_count(); ++l) {
            solidc::Matrix& w = model.weight(l);
            for (std::size_t i = 0; i < w.rows(); ++i) {
                for (std::size_t j = 0; j < w.cols(); ++j) {
                    const float original = w.at(i, j);
                    w.set(i, j, original + h);
                    const float plus = ecg::cross_entropy_loss(model.forward(x).logits, y,
                                                               weighting, class_weights);
                    w.set(i, j, original - h);
                    const float minus = ecg::cross_entropy_loss(model.forward(x).logits, y,
                                                                weighting, class_weights);
                    w.set(i, j, original);
                    const float numeric = (plus - minus) / (2.0f * h);
                    const float analytic_value = grads[l].weight.at(i, j);
                    CHECK_NEAR(analytic_value, numeric, 5e-3f * std::max(1.0f, std::fabs(numeric)));
                }
            }
            solidc::Matrix& b = model.bias(l);
            for (std::size_t j = 0; j < b.cols(); ++j) {
                const float original = b.at(0, j);
                b.set(0, j, original + h);
                const float plus =
                    ecg::cross_entropy_loss(model.forward(x).logits, y, weighting, class_weights);
                b.set(0, j, original - h);
                const float minus =
                    ecg::cross_entropy_loss(model.forward(x).logits, y, weighting, class_weights);
                b.set(0, j, original);
                const float numeric = (plus - minus) / (2.0f * h);
                const float analytic_value = grads[l].bias.at(0, j);
                CHECK_NEAR(analytic_value, numeric, 5e-3f * std::max(1.0f, std::fabs(numeric)));
            }
        }
    }
}

void test_overfit() {
    constexpr std::size_t samples_per_class = 4;
    const std::size_t n = samples_per_class * ecg::kClassCount;
    std::vector<float> x_values(n * ecg::kFeatureCount);
    std::vector<float> y_values(n * ecg::kClassCount, 0.0f);
    std::vector<std::uint8_t> labels(n);
    for (std::size_t c = 0; c < ecg::kClassCount; ++c) {
        for (std::size_t k = 0; k < samples_per_class; ++k) {
            const std::size_t row = c * samples_per_class + k;
            labels[row] = static_cast<std::uint8_t>(c);
            y_values[row * ecg::kClassCount + c] = 1.0f;
            for (std::size_t f = 0; f < ecg::kFeatureCount; ++f) {
                const float base = std::sin(static_cast<float>(f) * (0.11f + 0.07f * c)) +
                                   0.35f * static_cast<float>(c);
                x_values[row * ecg::kFeatureCount + f] =
                    base + 0.01f * static_cast<float>(k) * std::cos(static_cast<float>(f));
            }
        }
    }
    solidc::Matrix train_x = solidc::Matrix::from_vector(n, ecg::kFeatureCount, x_values);
    solidc::Matrix train_y = solidc::Matrix::from_vector(n, ecg::kClassCount, y_values);
    solidc::Matrix val_x = train_x;
    solidc::Matrix val_y = train_y;

    ecg::MLP model({ecg::kFeatureCount, 64, 32, ecg::kClassCount}, 99, true);
    ecg::TrainConfig config;
    config.epochs = 200;
    config.learning_rate = 1e-2f;
    config.weight_decay = 0.0f;
    config.batch_size = static_cast<int>(n);
    config.patience = 30;
    config.min_delta = 0.0;
    config.seed = 99;
    ecg::TrainingResult run = ecg::train_model(std::move(model), ecg::LossWeighting::Unweighted, {},
                                               train_x, train_y, val_x, val_y, labels, config);
    // val_x/val_y are an untouched copy of the small balanced batch.
    const ecg::ClassificationMetrics metrics =
        ecg::evaluate_probabilities(run.model.predict_probs(val_x), labels);
    CHECK(metrics.accuracy >= 0.999);
    CHECK(run.best_validation_macro_f1 >= 0.999);
}

}  // namespace

int main() {
    try {
        test_csv_parsing();
        test_split();
        test_wrapper_and_scaler();
        test_metrics();
        test_extended_metrics();
        test_group_split();
        test_model_io();
        test_gradient_check();
        test_overfit();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] unexpected exception: " << e.what() << "\n";
        return 2;
    }
    std::cout << "ecgml_tests: " << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
