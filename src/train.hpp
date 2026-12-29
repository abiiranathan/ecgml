/**
 * @file train.hpp
 * @brief Mini-batch Adam training with early stopping on validation macro F1.
 */
#pragma once

#include "loss.hpp"
#include "metrics.hpp"
#include "mlp.hpp"
#include "solidc_cpp.hpp"

#include <cstdint>
#include <vector>

namespace ecg {

/** @brief Training hyperparameters and scheduling configuration. */
struct TrainConfig {
    int epochs = 30;
    float learning_rate = 1e-3f;
    float weight_decay = 1e-4f;
    int batch_size = 128;
    int patience = 7;
    double min_delta = 1e-4;
    std::uint64_t seed = 42;
};

/** @brief Metrics and timing recorded for one training epoch. */
struct EpochRecord {
    int epoch = 0;
    float train_loss = 0.0f;
    float validation_loss = 0.0f;
    double validation_macro_f1 = 0.0;
    double validation_accuracy = 0.0;
    double seconds = 0.0;
};

/** @brief Output of a training run including restored best weights. */
struct TrainingResult {
    MLP model;
    LossWeighting weighting = LossWeighting::Unweighted;
    std::vector<EpochRecord> history;
    double best_validation_macro_f1 = -1.0;
    double best_validation_accuracy = 0.0;
    float best_validation_loss = 0.0f;
    int best_epoch = 0;
    double total_seconds = 0.0;
};

/**
 * @brief Trains an MLP with mini-batch Adam, shuffling each epoch.
 *
 * Training matrices are shuffled in place every epoch using solidc's
 * fmat_shuffle_rows(). Mini-batch inputs are zero-copy Matrix views into the
 * shuffled matrix. Gradients are computed by solidc / project helpers, weight
 * decay is added to weight gradients, and Adam updates each layer.
 *
 * After each epoch the model is evaluated on the validation split with the
 * selected loss weighting and macro F1. The best weights are copied whenever
 * validation macro F1 improves by more than @c min_delta; training stops when
 * no improvement occurs for @c patience consecutive epochs. The best weights
 * are restored into the returned model.
 *
 * @param model        Initialized network (moved in; returned with best weights).
 * @param weighting    Unweighted or class-weighted cross-entropy.
 * @param class_weights Balanced weights for Weighted mode (empty for Unweighted).
 * @param train_x      Normalized training features (N x input_dim), shuffled.
 * @param train_y      Training one-hot targets (N x classes), shuffled in sync.
 * @param val_x        Normalized validation features.
 * @param val_y        Validation one-hot targets.
 * @param val_labels   Validation labels (for macro-F1 early stopping).
 * @param config       Hyperparameters.
 * @return Training history and best model.
 * @throws std::runtime_error on invalid shapes/arguments/allocation failure.
 */
TrainingResult train_model(MLP model, LossWeighting weighting,
                           const std::vector<float>& class_weights, solidc::Matrix& train_x,
                           solidc::Matrix& train_y, const solidc::Matrix& val_x,
                           const solidc::Matrix& val_y,
                           const std::vector<std::uint8_t>& val_labels, const TrainConfig& config);

}  // namespace ecg
