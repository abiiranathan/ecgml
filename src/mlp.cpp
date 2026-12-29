/**
 * @file mlp.cpp
 * @brief Implementation of the solidc-backed MLP.
 */
#include "mlp.hpp"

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

MLP::MLP(std::vector<std::size_t> dims, std::uint64_t seed, bool initialize_weights) : dims_(std::move(dims)) {
    if (dims_.size() < 2) throw std::runtime_error("MLP: need at least input and output dimensions");
    for (std::size_t d : dims_) {
        if (d == 0) throw std::runtime_error("MLP: layer dimension must be positive");
    }
    const std::size_t layers = layer_count();
    weights_.reserve(layers);
    biases_.reserve(layers);
    FMatRng rng;
    fmat_rng_seed(&rng, seed);

    for (std::size_t l = 0; l < layers; ++l) {
        const std::size_t in_dim = dims_[l];
        const std::size_t out_dim = dims_[l + 1];
        weights_.push_back(solidc::Matrix::zeros(in_dim, out_dim));
        biases_.push_back(solidc::Matrix::zeros(1, out_dim));
    }

    if (!initialize_weights) return;

    for (std::size_t l = 0; l < layers; ++l) {
        const std::size_t in_dim = dims_[l];
        const std::size_t out_dim = dims_[l + 1];
        const bool hidden = l + 1 < layers;
        if (hidden) {
            if (!fmat_he_init(weights_[l].get(), in_dim, &rng)) {
                throw std::runtime_error("MLP: He initialization failed");
            }
        } else {
            if (!fmat_xavier_init(weights_[l].get(), in_dim, out_dim, &rng)) {
                throw std::runtime_error("MLP: Xavier initialization failed");
            }
        }
    }
}

void MLP::validate_layer(std::size_t layer) const {
    if (layer >= layer_count()) throw std::out_of_range("MLP: layer index out of range");
}

const solidc::Matrix& MLP::weight(std::size_t layer) const {
    validate_layer(layer);
    return weights_[layer];
}

const solidc::Matrix& MLP::bias(std::size_t layer) const {
    validate_layer(layer);
    return biases_[layer];
}

solidc::Matrix& MLP::weight(std::size_t layer) {
    validate_layer(layer);
    return weights_[layer];
}

solidc::Matrix& MLP::bias(std::size_t layer) {
    validate_layer(layer);
    return biases_[layer];
}

ForwardCache MLP::forward(const solidc::Matrix& x) const {
    if (!x.valid() || x.cols() != input_dim() || x.rows() == 0) {
        throw std::runtime_error("MLP::forward: invalid input shape");
    }
    ForwardCache cache;
    cache.hidden_activations.reserve(layer_count() > 0 ? layer_count() - 1 : 0);

    const solidc::Matrix* input = &x;
    for (std::size_t l = 0; l < layer_count(); ++l) {
        solidc::Matrix z = checked_matrix(fmat_mul(input->get(), weights_[l].get()), "MLP::forward matmul");
        if (!fmat_add_row_vector(z.get(), biases_[l].get())) {
            throw std::runtime_error("MLP::forward: bias add failed");
        }
        if (l + 1 < layer_count()) {
            if (!fmat_relu_ip(z.get())) throw std::runtime_error("MLP::forward: relu failed");
            cache.hidden_activations.push_back(std::move(z));
            input = &cache.hidden_activations.back();
        } else {
            cache.logits = std::move(z);
        }
    }
    return cache;
}

solidc::Matrix MLP::forward_logits(const solidc::Matrix& x) const {
    if (!x.valid() || x.cols() != input_dim() || x.rows() == 0) {
        throw std::runtime_error("MLP::forward_logits: invalid input shape");
    }
    const solidc::Matrix* input = &x;
    solidc::Matrix buffered;
    for (std::size_t l = 0; l < layer_count(); ++l) {
        solidc::Matrix z = checked_matrix(fmat_mul(input->get(), weights_[l].get()),
                                          "MLP::forward_logits matmul");
        if (!fmat_add_row_vector(z.get(), biases_[l].get())) {
            throw std::runtime_error("MLP::forward_logits: bias add failed");
        }
        if (l + 1 < layer_count()) {
            if (!fmat_relu_ip(z.get())) throw std::runtime_error("MLP::forward_logits: relu failed");
            buffered = std::move(z);
            input = &buffered;
        } else {
            return z;
        }
    }
    throw std::runtime_error("MLP::forward_logits: internal error");
}

solidc::Matrix MLP::predict_probs(const solidc::Matrix& x) const {
    solidc::Matrix logits = forward_logits(x);
    return checked_matrix(fmat_softmax_rows(logits.get()), "MLP::predict_probs softmax");
}

std::vector<LayerGradients> MLP::compute_gradients(const solidc::Matrix& x,
                                                   const ForwardCache& cache,
                                                   const solidc::Matrix& dlogits) const {
    if (!x.valid() || x.cols() != input_dim()) {
        throw std::runtime_error("MLP::compute_gradients: invalid input");
    }
    if (!dlogits.valid() || dlogits.rows() != x.rows() || dlogits.cols() != output_dim()) {
        throw std::runtime_error("MLP::compute_gradients: invalid logit gradient shape");
    }
    if (cache.hidden_activations.size() + 1 != layer_count()) {
        throw std::runtime_error("MLP::compute_gradients: cache does not match model");
    }

    std::vector<LayerGradients> grads(layer_count());
    solidc::Matrix delta = dlogits;

    for (std::size_t l = layer_count(); l-- > 0;) {
        const solidc::Matrix& layer_input =
            (l == 0) ? x : cache.hidden_activations[l - 1];
        grads[l].weight = checked_matrix(fmat_mul_ta(layer_input.get(), delta.get()),
                                         "MLP::compute_gradients dW");
        grads[l].bias = checked_matrix(fmat_sum_cols(delta.get()), "MLP::compute_gradients db");

        if (l > 0) {
            solidc::Matrix dprev = checked_matrix(
                fmat_mul_tb(delta.get(), weights_[l].get()), "MLP::compute_gradients dprev");
            const solidc::Matrix& activation = cache.hidden_activations[l - 1];
            const std::size_t count = dprev.rows() * dprev.cols();
            float* grad_data = dprev.data();
            const float* activation_data = activation.data();
            for (std::size_t i = 0; i < count; ++i) {
                if (activation_data[i] <= 0.0f) grad_data[i] = 0.0f;
            }
            delta = std::move(dprev);
        }
    }
    return grads;
}

}  // namespace ecg
