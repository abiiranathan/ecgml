/**
 * @file train.cpp
 * @brief Implementation of mini-batch Adam training with early stopping.
 */
#include "train.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ecg {
namespace {

solidc::Matrix checked_matrix(FMat raw, const char* what) {
    solidc::Matrix result(raw);
    if (!result.valid()) throw std::runtime_error(std::string(what) + ": allocation failed");
    return result;
}

}  // namespace

TrainingResult train_model(MLP model, LossWeighting weighting,
                           const std::vector<float>& class_weights, solidc::Matrix& train_x,
                           solidc::Matrix& train_y, const solidc::Matrix& val_x,
                           const solidc::Matrix& val_y,
                           const std::vector<std::uint8_t>& val_labels, const TrainConfig& config) {
    if (!train_x.valid() || !train_y.valid() || !val_x.valid() || !val_y.valid()) {
        throw std::runtime_error("train_model: invalid training/validation matrices");
    }
    if (train_x.rows() != train_y.rows() || val_x.rows() != val_y.rows() ||
        val_x.rows() != val_labels.size()) {
        throw std::runtime_error("train_model: row count mismatch");
    }
    if (train_x.cols() != model.input_dim() || val_x.cols() != model.input_dim() ||
        train_y.cols() != model.output_dim() || val_y.cols() != model.output_dim()) {
        throw std::runtime_error("train_model: feature/class dimension mismatch");
    }
    if (config.epochs <= 0 || config.batch_size <= 0 || config.patience <= 0) {
        throw std::runtime_error("train_model: epochs, batch_size and patience must be positive");
    }
    if (!(config.learning_rate > 0.0f) || config.weight_decay < 0.0f || config.min_delta < 0.0) {
        throw std::runtime_error("train_model: invalid optimizer hyperparameters");
    }
    if (weighting == LossWeighting::Weighted && class_weights.size() != model.output_dim()) {
        throw std::runtime_error("train_model: weighted loss requires class weights");
    }

    const std::size_t layers = model.layer_count();
    std::vector<solidc::Adam> adam_w;
    std::vector<solidc::Adam> adam_b;
    adam_w.reserve(layers);
    adam_b.reserve(layers);
    for (std::size_t l = 0; l < layers; ++l) {
        adam_w.emplace_back();
        adam_b.emplace_back();
        adam_w.back().init(model.weight(l).rows(), model.weight(l).cols());
        adam_b.back().init(model.bias(l).rows(), model.bias(l).cols());
    }

    FMatRng shuffle_rng;
    fmat_rng_seed(&shuffle_rng, config.seed);

    std::vector<solidc::Matrix> best_weights;
    std::vector<solidc::Matrix> best_biases;
    best_weights.reserve(layers);
    best_biases.reserve(layers);
    for (std::size_t l = 0; l < layers; ++l) {
        best_weights.push_back(model.weight(l));
        best_biases.push_back(model.bias(l));
    }

    TrainingResult result{std::move(model), weighting, {}, -1.0, 0.0, 0.0f, 0, 0.0};
    int epochs_without_improvement = 0;
    const std::size_t n_train = train_x.rows();

    for (int epoch = 1; epoch <= config.epochs; ++epoch) {
        xtime_t epoch_start;
        if (xtime_now(&epoch_start) != XTIME_OK) {
            throw std::runtime_error("train_model: xtime_now failed");
        }

        if (!fmat_shuffle_rows(train_x.get(), train_y.get(), &shuffle_rng)) {
            throw std::runtime_error("train_model: fmat_shuffle_rows failed");
        }

        double epoch_loss_sum = 0.0;
        for (std::size_t start = 0; start < n_train; start += static_cast<std::size_t>(config.batch_size)) {
            const std::size_t count =
                std::min(static_cast<std::size_t>(config.batch_size), n_train - start);
            solidc::Matrix batch_x = solidc::Matrix::view(
                count, train_x.cols(), train_x.data() + (start * train_x.cols()));
            solidc::Matrix batch_y = solidc::Matrix::view(
                count, train_y.cols(), train_y.data() + (start * train_y.cols()));

            ForwardCache cache = result.model.forward(batch_x);
            LossAndGrad loss_grad =
                cross_entropy_loss_and_grad(cache.logits, batch_y, weighting, class_weights);
            epoch_loss_sum += static_cast<double>(loss_grad.loss) * static_cast<double>(count);

            std::vector<LayerGradients> grads =
                result.model.compute_gradients(batch_x, cache, loss_grad.grad);
            for (std::size_t l = 0; l < layers; ++l) {
                if (config.weight_decay > 0.0f) {
                    if (!fmat_axpy_ip(grads[l].weight.get(), config.weight_decay,
                                      result.model.weight(l).get())) {
                        throw std::runtime_error("train_model: weight decay failed");
                    }
                }
                adam_w[l].step(result.model.weight(l), grads[l].weight, config.learning_rate);
                adam_b[l].step(result.model.bias(l), grads[l].bias, config.learning_rate);
            }
        }

        const float train_loss = static_cast<float>(epoch_loss_sum / static_cast<double>(n_train));
        if (!std::isfinite(train_loss)) throw std::runtime_error("train_model: non-finite training loss");

        solidc::Matrix val_logits = result.model.forward_logits(val_x);
        const float val_loss = cross_entropy_loss(val_logits, val_y, weighting, class_weights);
        solidc::Matrix val_probs = checked_matrix(fmat_softmax_rows(val_logits.get()),
                                                  "train_model validation softmax");
        const ClassificationMetrics val_metrics = evaluate_probabilities(val_probs, val_labels);

        xtime_t epoch_end;
        if (xtime_now(&epoch_end) != XTIME_OK) {
            throw std::runtime_error("train_model: xtime_now failed");
        }
        int64_t nanos = 0;
        if (xtime_diff_nanos(&epoch_end, &epoch_start, &nanos) != XTIME_OK || nanos < 0) {
            throw std::runtime_error("train_model: xtime_diff_nanos failed");
        }
        const double seconds = static_cast<double>(nanos) / 1e9;

        EpochRecord record{epoch, train_loss, val_loss, val_metrics.macro_f1,
                           val_metrics.accuracy, seconds};
        result.history.push_back(record);
        result.total_seconds += seconds;

        const bool improved = val_metrics.macro_f1 > result.best_validation_macro_f1 + config.min_delta;
        if (improved) {
            result.best_validation_macro_f1 = val_metrics.macro_f1;
            result.best_validation_accuracy = val_metrics.accuracy;
            result.best_validation_loss = val_loss;
            result.best_epoch = epoch;
            epochs_without_improvement = 0;
            for (std::size_t l = 0; l < layers; ++l) {
                best_weights[l] = result.model.weight(l);
                best_biases[l] = result.model.bias(l);
            }
        } else {
            ++epochs_without_improvement;
        }

        if (epochs_without_improvement >= config.patience) break;
    }

    if (result.best_epoch == 0) {
        // Only possible if the first validation macro-F1 was not greater than
        // min_delta above -1; keep the final weights as best fallback.
        result.best_validation_macro_f1 = result.history.back().validation_macro_f1;
        result.best_validation_accuracy = result.history.back().validation_accuracy;
        result.best_validation_loss = result.history.back().validation_loss;
        result.best_epoch = result.history.back().epoch;
    } else {
        for (std::size_t l = 0; l < layers; ++l) {
            result.model.weight(l) = std::move(best_weights[l]);
            result.model.bias(l) = std::move(best_biases[l]);
        }
    }
    return result;
}

}  // namespace ecg
