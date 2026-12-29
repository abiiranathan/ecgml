/**
 * @file benchmark.cpp
 * @brief Implementation of inference latency/throughput benchmark.
 */
#include "benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ecg {
namespace {

std::int64_t now_since(const xtime_t& start) {
    xtime_t now;
    if (xtime_now(&now) != XTIME_OK) throw std::runtime_error("benchmark: xtime_now failed");
    int64_t nanos = 0;
    if (xtime_diff_nanos(&now, &start, &nanos) != XTIME_OK || nanos < 0) {
        throw std::runtime_error("benchmark: xtime_diff_nanos failed");
    }
    return nanos;
}

}  // namespace

BenchmarkResult benchmark_inference(const MLP& model, const solidc::Matrix& single_input,
                                    const solidc::Matrix& batch_input,
                                    std::size_t single_iterations, std::size_t batch_iterations) {
    if (!single_input.valid() || single_input.rows() != 1 ||
        single_input.cols() != model.input_dim()) {
        throw std::runtime_error("benchmark_inference: invalid single-beat input");
    }
    if (!batch_input.valid() || batch_input.cols() != model.input_dim() || batch_input.rows() == 0) {
        throw std::runtime_error("benchmark_inference: invalid batch input");
    }
    if (single_iterations == 0 || batch_iterations == 0) {
        throw std::runtime_error("benchmark_inference: iteration counts must be positive");
    }

    BenchmarkResult result;
    result.single_iterations = single_iterations;
    result.batch_iterations = batch_iterations;
    result.batch_size = batch_input.rows();

    volatile float sink = 0.0f;
    std::vector<double> single_ns;
    single_ns.reserve(single_iterations);
    for (std::size_t i = 0; i < single_iterations; ++i) {
        xtime_t start;
        if (xtime_now(&start) != XTIME_OK) throw std::runtime_error("benchmark: xtime_now failed");
        solidc::Matrix probs = model.predict_probs(single_input);
        const int64_t nanos = now_since(start);
        sink = sink + probs.at(0, 0);
        single_ns.push_back(static_cast<double>(nanos));
    }
    std::sort(single_ns.begin(), single_ns.end());
    const std::size_t n = single_ns.size();
    result.single_median_ns = (n % 2 == 1) ? single_ns[n / 2]
                                           : 0.5 * (single_ns[n / 2 - 1] + single_ns[n / 2]);
    const std::size_t p99_index = static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(n))) - 1;
    result.single_p99_ns = single_ns[std::min(p99_index, n - 1)];

    xtime_t batch_start;
    if (xtime_now(&batch_start) != XTIME_OK) {
        throw std::runtime_error("benchmark: xtime_now failed");
    }
    for (std::size_t i = 0; i < batch_iterations; ++i) {
        solidc::Matrix probs = model.predict_probs(batch_input);
        sink = sink + probs.at(0, 0);
    }
    const int64_t batch_ns = now_since(batch_start);
    const double total_seconds = static_cast<double>(batch_ns) / 1e9;
    if (!(total_seconds > 0.0)) {
        throw std::runtime_error("benchmark: non-positive batch timing");
    }
    result.batch_latency_ms = (static_cast<double>(batch_ns) / 1e6) /
                              static_cast<double>(batch_iterations);
    result.batch_throughput_samples_per_sec =
        (static_cast<double>(batch_input.rows()) * static_cast<double>(batch_iterations)) /
        total_seconds;
    (void)sink;
    return result;
}

}  // namespace ecg
