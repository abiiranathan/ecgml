/**
 * @file loss.cpp
 * @brief Implementation of unweighted and class-weighted cross-entropy.
 */
#include "loss.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ecg {
namespace {

constexpr float kLogEps = 1e-12f;

void validate_logits_and_targets(const solidc::Matrix& logits, const solidc::Matrix& onehot) {
    if (!logits.valid() || !onehot.valid()) {
        throw std::runtime_error("cross-entropy: invalid logits or targets");
    }
    if (logits.rows() != onehot.rows() || logits.cols() != onehot.cols()) {
        throw std::runtime_error("cross-entropy: shape mismatch");
    }
    if (logits.rows() == 0 || logits.cols() == 0) {
        throw std::runtime_error("cross-entropy: empty matrix");
    }
}

void validate_class_weights(const std::vector<float>& weights, std::size_t class_count) {
    if (weights.size() != class_count) {
        throw std::runtime_error("weighted cross-entropy: class weight count mismatch");
    }
    for (float w : weights) {
        if (!std::isfinite(w) || w < 0.0f) {
            throw std::runtime_error("weighted cross-entropy: invalid class weight");
        }
    }
}

std::size_t label_index(const solidc::Matrix& onehot, std::size_t row) {
    std::size_t best = 0;
    float best_value = onehot.at(row, 0);
    for (std::size_t c = 1; c < onehot.cols(); ++c) {
        const float value = onehot.at(row, c);
        if (value > best_value) {
            best_value = value;
            best = c;
        }
    }
    return best;
}

float weighted_loss_impl(const solidc::Matrix& logits, const solidc::Matrix& onehot,
                         const std::vector<float>& class_weights) {
    validate_logits_and_targets(logits, onehot);
    validate_class_weights(class_weights, logits.cols());
    solidc::Matrix probs(fmat_softmax_rows(logits.get()));
    if (!probs.valid()) throw std::runtime_error("weighted cross-entropy: softmax failed");

    double total = 0.0;
    for (std::size_t r = 0; r < logits.rows(); ++r) {
        const std::size_t target = label_index(onehot, r);
        const float probability = probs.at(r, target);
        const float clamped = probability > kLogEps ? probability : kLogEps;
        total -= static_cast<double>(class_weights[target]) * std::log(static_cast<double>(clamped));
    }
    const float result = static_cast<float>(total / static_cast<double>(logits.rows()));
    if (!std::isfinite(result)) throw std::runtime_error("weighted cross-entropy: non-finite loss");
    return result;
}

}  // namespace

const char* loss_weighting_name(LossWeighting weighting) {
    return weighting == LossWeighting::Weighted ? "weighted" : "unweighted";
}

std::vector<float> balanced_class_weights(const std::vector<std::uint8_t>& labels,
                                          std::size_t class_count) {
    if (labels.empty()) throw std::runtime_error("balanced_class_weights: empty labels");
    if (class_count == 0) throw std::runtime_error("balanced_class_weights: class_count is zero");
    std::vector<std::size_t> counts(class_count, 0);
    for (std::uint8_t label : labels) {
        if (label >= class_count) throw std::runtime_error("balanced_class_weights: invalid label");
        counts[label]++;
    }
    const double total = static_cast<double>(labels.size());
    std::vector<float> weights(class_count, 0.0f);
    for (std::size_t c = 0; c < class_count; ++c) {
        if (counts[c] == 0) continue;
        weights[c] = static_cast<float>(total /
                                        (static_cast<double>(class_count) * static_cast<double>(counts[c])));
        if (!std::isfinite(weights[c])) {
            throw std::runtime_error("balanced_class_weights: non-finite weight");
        }
    }
    return weights;
}

float cross_entropy_loss(const solidc::Matrix& logits, const solidc::Matrix& onehot,
                         LossWeighting weighting, const std::vector<float>& class_weights) {
    if (weighting == LossWeighting::Weighted) {
        return weighted_loss_impl(logits, onehot, class_weights);
    }
    validate_logits_and_targets(logits, onehot);
    const float loss = fmat_cross_entropy_logits(logits.get(), onehot.get());
    if (!(loss >= 0.0f) || !std::isfinite(loss)) {
        throw std::runtime_error("cross-entropy: solidc fmat_cross_entropy_logits failed");
    }
    if (!fmat_is_finite(logits.get()) || !fmat_is_finite(onehot.get())) {
        throw std::runtime_error("cross-entropy: non-finite input");
    }
    return loss;
}

LossAndGrad cross_entropy_loss_and_grad(const solidc::Matrix& logits,
                                        const solidc::Matrix& onehot, LossWeighting weighting,
                                        const std::vector<float>& class_weights) {
    if (weighting == LossWeighting::Weighted) {
        validate_logits_and_targets(logits, onehot);
        validate_class_weights(class_weights, logits.cols());
        LossAndGrad result;
        result.loss = weighted_loss_impl(logits, onehot, class_weights);

        solidc::Matrix probs(fmat_softmax_rows(logits.get()));
        if (!probs.valid()) throw std::runtime_error("weighted cross-entropy: softmax failed");
        solidc::Matrix grad = solidc::Matrix::zeros(logits.rows(), logits.cols());
        const float inv_n = 1.0f / static_cast<float>(logits.rows());
        for (std::size_t r = 0; r < logits.rows(); ++r) {
            const std::size_t target = label_index(onehot, r);
            const float weight = class_weights[target] * inv_n;
            for (std::size_t c = 0; c < logits.cols(); ++c) {
                const float g = weight * (probs.at(r, c) - onehot.at(r, c));
                if (!std::isfinite(g)) throw std::runtime_error("weighted cross-entropy: non-finite gradient");
                grad.set(r, c, g);
            }
        }
        result.grad = std::move(grad);
        return result;
    }

    validate_logits_and_targets(logits, onehot);
    const float loss = fmat_cross_entropy_logits(logits.get(), onehot.get());
    if (!(loss >= 0.0f) || !std::isfinite(loss)) {
        throw std::runtime_error("cross-entropy: solidc fmat_cross_entropy_logits failed");
    }
    FMat raw_grad{0, 0, nullptr};
    if (!fmat_cross_entropy_logits_grad(logits.get(), onehot.get(), &raw_grad)) {
        fmat_destroy(&raw_grad);
        throw std::runtime_error("cross-entropy: solidc fmat_cross_entropy_logits_grad failed");
    }
    if (!fmat_valid(&raw_grad) || !fmat_is_finite(&raw_grad)) {
        fmat_destroy(&raw_grad);
        throw std::runtime_error("cross-entropy: invalid gradient from solidc");
    }
    LossAndGrad result;
    result.loss = loss;
    result.grad = solidc::Matrix(raw_grad);
    return result;
}

}  // namespace ecg
