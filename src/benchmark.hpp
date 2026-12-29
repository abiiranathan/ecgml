/**
 * @file benchmark.hpp
 * @brief Single-beat latency and batch throughput measurements for a model.
 */
#pragma once

#include "mlp.hpp"
#include "solidc_cpp.hpp"

#include <cstddef>

namespace ecg {

/** @brief Inference benchmark statistics (nanoseconds / throughput). */
struct BenchmarkResult {
    double single_median_ns = 0.0;                 ///< median single-beat latency
    double single_p99_ns = 0.0;                    ///< 99th percentile single-beat latency
    double batch_latency_ms = 0.0;                 ///< mean latency per batch
    double batch_throughput_samples_per_sec = 0.0; ///< samples/sec over batch runs
    std::size_t single_iterations = 0;
    std::size_t batch_iterations = 0;
    std::size_t batch_size = 0;
};

/**
 * @brief Measures `predict_probs()` single-beat latency and batch throughput.
 *
 * Single-beat latency is measured per call on a 1-row normalized input; p99 is
 * computed from the sorted measured samples via nearest-rank ceil(0.99*n)-1.
 * Batch throughput measures repeated calls on a batch of rows. Both include
 * matrix multiplication, ReLU, output logits and softmax allocation cost.
 *
 * @param model           Trained model.
 * @param single_input    1 x input_dim normalized beat.
 * @param batch_input     N x input_dim normalized beats (N >= 1).
 * @param single_iterations Number of timed single-beat calls (> 0).
 * @param batch_iterations  Number of timed batch calls (> 0).
 * @throws std::runtime_error on invalid input/timing failure.
 */
BenchmarkResult benchmark_inference(const MLP& model, const solidc::Matrix& single_input,
                                    const solidc::Matrix& batch_input,
                                    std::size_t single_iterations = 2000,
                                    std::size_t batch_iterations = 20);

}  // namespace ecg
