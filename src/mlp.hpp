/**
 * @file mlp.hpp
 * @brief Fully connected softmax classifier / MLP built on solidc FMat.
 *
 * A model is described by layer dimensions, e.g.:
 *   - softmax regression baseline: {187, 5}
 *   - ECG MLP: {187, 64, 32, 5}
 * Every hidden layer uses ReLU; the output layer produces logits for softmax.
 * All matrix math goes through solidc (fmat_mul, fmat_mul_ta, fmat_mul_tb,
 * fmat_add_row_vector, fmat_relu_ip, fmat_softmax_rows, ...).
 */
#pragma once

#include "solidc_cpp.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ecg {

/** @brief Cached activations from a forward pass, used by backpropagation. */
struct ForwardCache {
    std::vector<solidc::Matrix> hidden_activations;  ///< post-ReLU hidden outputs
    solidc::Matrix logits;                           ///< N x classes output logits
};

/** @brief Gradients for one linear layer, matching weight and bias shapes. */
struct LayerGradients {
    solidc::Matrix weight;
    solidc::Matrix bias;
};

/**
 * @brief Fully connected network with ReLU hidden layers and linear logits.
 */
class MLP {
public:
    /**
     * @brief Builds a network with layer dimensions @p dims.
     *
     * @param dims Layer sizes from input to output (at least 2 entries).
     * @param seed RNG seed for weight initialization.
     * @param initialize_weights If true, initializes hidden layers with He
     *        initialization and output layer with Xavier; if false leaves
     *        weights/biases zeroed for loading from disk or tests.
     * @throws std::runtime_error on invalid dims/allocation failure.
     */
    explicit MLP(std::vector<std::size_t> dims, std::uint64_t seed = 0,
                 bool initialize_weights = true);

    const std::vector<std::size_t>& dims() const { return dims_; }
    std::size_t input_dim() const { return dims_.front(); }
    std::size_t output_dim() const { return dims_.back(); }
    std::size_t layer_count() const { return dims_.size() - 1; }

    /** @brief Access layer parameter matrices (rows=in_dim, cols=out_dim). */
    const solidc::Matrix& weight(std::size_t layer) const;
    const solidc::Matrix& bias(std::size_t layer) const;
    solidc::Matrix& weight(std::size_t layer);
    solidc::Matrix& bias(std::size_t layer);

    /**
     * @brief Forward pass returning logits and cached hidden activations.
     * @throws std::runtime_error on shape mismatch/allocation failure.
     */
    ForwardCache forward(const solidc::Matrix& x) const;

    /**
     * @brief Forward pass returning only logits (no training cache).
     * @throws std::runtime_error on shape mismatch/allocation failure.
     */
    solidc::Matrix forward_logits(const solidc::Matrix& x) const;

    /**
     * @brief Computes probability matrix = row-wise softmax of logits.
     * @throws std::runtime_error on invalid input/allocation failure.
     */
    solidc::Matrix predict_probs(const solidc::Matrix& x) const;

    /**
     * @brief Backpropagates logit gradients to every layer's weight and bias.
     *
     * @param x Input batch used in forward().
     * @param cache Cache returned by forward(x).
     * @param dlogits Gradient of loss with respect to logits (N x classes).
     * @return Parameter gradients for each layer in forward order.
     * @throws std::runtime_error on shape mismatch/allocation failure.
     */
    std::vector<LayerGradients> compute_gradients(const solidc::Matrix& x,
                                                  const ForwardCache& cache,
                                                  const solidc::Matrix& dlogits) const;

private:
    void validate_layer(std::size_t layer) const;

    std::vector<std::size_t> dims_;
    std::vector<solidc::Matrix> weights_;
    std::vector<solidc::Matrix> biases_;
};

}  // namespace ecg
