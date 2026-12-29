/**
 * @file loss.hpp
 * @brief Unweighted and class-weighted softmax cross-entropy helpers.
 *
 * The unweighted path delegates directly to solidc's logit cross-entropy and
 * gradient APIs. Class-weighted cross-entropy is a small project helper because
 * solidc does not provide sample/class-weighted variants.
 */
#pragma once

#include "solidc_cpp.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ecg {

/** @brief Selects unweighted or class-weighted cross-entropy. */
enum class LossWeighting {
    Unweighted,
    Weighted
};

/** @brief Human-readable name for a loss weighting mode. */
const char* loss_weighting_name(LossWeighting weighting);

/**
 * @brief Computes balanced class weights @c N/(C*count_c).
 *
 * Classes with zero training samples receive weight 0. For present classes the
 * frequency-weighted mean weight over samples is 1, so the weighted loss is on
 * the same scale as the unweighted mean loss.
 *
 * @throws std::runtime_error on invalid labels or empty input.
 */
std::vector<float> balanced_class_weights(const std::vector<std::uint8_t>& labels,
                                          std::size_t class_count);

/** @brief Result of a loss + logit-gradient computation. */
struct LossAndGrad {
    float loss = 0.0f;
    solidc::Matrix grad;  ///< gradient with respect to logits (N x classes)
};

/**
 * @brief Computes softmax cross-entropy loss and its logit gradient.
 *
 * Shapes: @p logits and @p onehot are both N x C matrices. The returned loss is
 * the mean over N samples. For Weighted mode each sample's loss and gradient
 * row are multiplied by @c class_weights[label], using class_weights from
 * balanced_class_weights(). All return values are validated.
 *
 * @throws std::runtime_error on invalid shapes, non-finite values, invalid
 *         class weights, or allocation failure.
 */
LossAndGrad cross_entropy_loss_and_grad(const solidc::Matrix& logits,
                                        const solidc::Matrix& onehot, LossWeighting weighting,
                                        const std::vector<float>& class_weights);

/**
 * @brief Computes softmax cross-entropy loss without materializing gradients.
 * @throws std::runtime_error on invalid input or non-finite result.
 */
float cross_entropy_loss(const solidc::Matrix& logits, const solidc::Matrix& onehot,
                         LossWeighting weighting, const std::vector<float>& class_weights);

}  // namespace ecg
