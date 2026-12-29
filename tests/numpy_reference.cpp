/**
 * @file numpy_reference.cpp
 * @brief Test-only helper that runs one fixed tiny MLP using solidc and emits
 *        forward, loss, gradient and one Adam step values for NumPy comparison.
 */
#include "loss.hpp"
#include "mlp.hpp"
#include "solidc_cpp.hpp"

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> read_floats(std::ifstream& in, std::size_t count, const char* what) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        double v = 0.0;
        if (!(in >> v) || !std::isfinite(v)) {
            throw std::runtime_error(std::string("numpy_reference: invalid ") + what);
        }
        values[i] = static_cast<float>(v);
    }
    return values;
}

void write_section(std::ostream& out, const char* name, const std::vector<float>& values) {
    out << name;
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (float v : values) out << " " << v;
    out << "\n";
}

std::vector<float> flatten_params(const ecg::MLP& model) {
    std::vector<float> values;
    for (std::size_t l = 0; l < model.layer_count(); ++l) {
        const solidc::Matrix& w = model.weight(l);
        const solidc::Matrix& b = model.bias(l);
        values.insert(values.end(), w.data(), w.data() + (w.rows() * w.cols()));
        values.insert(values.end(), b.data(), b.data() + b.cols());
    }
    return values;
}

std::vector<float> flatten_grads(const std::vector<ecg::LayerGradients>& grads) {
    std::vector<float> values;
    for (const ecg::LayerGradients& g : grads) {
        values.insert(values.end(), g.weight.data(), g.weight.data() + (g.weight.rows() * g.weight.cols()));
        values.insert(values.end(), g.bias.data(), g.bias.data() + g.bias.cols());
    }
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: numpy_reference INPUT OUTPUT\n";
        return 2;
    }
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error("numpy_reference: cannot open input");
        std::size_t in_dim = 0;
        std::size_t hidden_dim = 0;
        std::size_t out_dim = 0;
        std::size_t samples = 0;
        double lr_d = 0.0;
        double beta1_d = 0.0;
        double beta2_d = 0.0;
        double eps_d = 0.0;
        double wd_d = 0.0;
        if (!(in >> in_dim >> hidden_dim >> out_dim >> samples >> lr_d >> beta1_d >> beta2_d >>
              eps_d >> wd_d)) {
            throw std::runtime_error("numpy_reference: invalid header");
        }
        const float lr = static_cast<float>(lr_d);
        const float weight_decay = static_cast<float>(wd_d);

        std::vector<float> w0 = read_floats(in, in_dim * hidden_dim, "W0");
        std::vector<float> b0 = read_floats(in, hidden_dim, "b0");
        std::vector<float> w1 = read_floats(in, hidden_dim * out_dim, "W1");
        std::vector<float> b1 = read_floats(in, out_dim, "b1");
        std::vector<float> mean = read_floats(in, in_dim, "mean");
        std::vector<float> stddev = read_floats(in, in_dim, "stddev");
        std::vector<float> x_values = read_floats(in, samples * in_dim, "X");
        std::vector<float> y_values = read_floats(in, samples * out_dim, "Y");
        std::vector<float> class_weights = read_floats(in, out_dim, "class_weights");

        std::string extra;
        if (in >> extra) throw std::runtime_error("numpy_reference: trailing input tokens");

        ecg::MLP model({in_dim, hidden_dim, out_dim}, 0, false);
        model.weight(0) = solidc::Matrix::from_vector(in_dim, hidden_dim, w0);
        model.bias(0) = solidc::Matrix::from_vector(1, hidden_dim, b0);
        model.weight(1) = solidc::Matrix::from_vector(hidden_dim, out_dim, w1);
        model.bias(1) = solidc::Matrix::from_vector(1, out_dim, b1);

        solidc::Matrix x_raw = solidc::Matrix::from_vector(samples, in_dim, x_values);
        solidc::Matrix y = solidc::Matrix::from_vector(samples, out_dim, y_values);
        solidc::Scaler scaler = solidc::Scaler::from_params(mean, stddev);
        solidc::Matrix x = scaler.transform(x_raw);

        const ecg::ForwardCache cache = model.forward(x);
        ecg::LossAndGrad unweighted =
            ecg::cross_entropy_loss_and_grad(cache.logits, y, ecg::LossWeighting::Unweighted, {});
        ecg::LossAndGrad weighted =
            ecg::cross_entropy_loss_and_grad(cache.logits, y, ecg::LossWeighting::Weighted,
                                               class_weights);
        std::vector<ecg::LayerGradients> grads_unweighted =
            model.compute_gradients(x, cache, unweighted.grad);
        std::vector<ecg::LayerGradients> grads_weighted =
            model.compute_gradients(x, cache, weighted.grad);

        solidc::Matrix probs(fmat_softmax_rows(cache.logits.get()));
        if (!probs.valid()) throw std::runtime_error("numpy_reference: softmax failed");

        // One Adam step on the unweighted gradient including weight decay on
        // weight matrices (matching ecg::train_model).
        ecg::MLP stepped = model;
        std::vector<ecg::LayerGradients> step_grads = grads_unweighted;
        std::vector<solidc::Adam> adam_w;
        std::vector<solidc::Adam> adam_b;
        for (std::size_t l = 0; l < model.layer_count(); ++l) {
            if (weight_decay > 0.0f &&
                !fmat_axpy_ip(step_grads[l].weight.get(), weight_decay,
                              stepped.weight(l).get())) {
                throw std::runtime_error("numpy_reference: weight decay failed");
            }
            adam_w.emplace_back();
            adam_b.emplace_back();
            adam_w.back().set_hyperparameters(static_cast<float>(beta1_d),
                                              static_cast<float>(beta2_d),
                                              static_cast<float>(eps_d));
            adam_b.back().set_hyperparameters(static_cast<float>(beta1_d),
                                              static_cast<float>(beta2_d),
                                              static_cast<float>(eps_d));
            adam_w.back().init(stepped.weight(l).rows(), stepped.weight(l).cols());
            adam_b.back().init(stepped.bias(l).rows(), stepped.bias(l).cols());
            adam_w.back().step(stepped.weight(l), step_grads[l].weight, lr);
            adam_b.back().step(stepped.bias(l), step_grads[l].bias, lr);
        }

        std::ofstream out(argv[2]);
        if (!out) throw std::runtime_error("numpy_reference: cannot open output");
        write_section(out, "X_NORM", std::vector<float>(x.data(), x.data() + (x.rows() * x.cols())));
        write_section(out, "LOGITS",
                      std::vector<float>(cache.logits.data(),
                                         cache.logits.data() + (cache.logits.rows() * cache.logits.cols())));
        write_section(out, "PROBS",
                      std::vector<float>(probs.data(), probs.data() + (probs.rows() * probs.cols())));
        write_section(out, "GRAD_UNWEIGHTED", flatten_grads(grads_unweighted));
        write_section(out, "GRAD_WEIGHTED", flatten_grads(grads_weighted));
        write_section(out, "ADAM_STEP", flatten_params(stepped));
        out << "LOSS_UNWEIGHTED " << std::setprecision(std::numeric_limits<float>::max_digits10)
            << unweighted.loss << "\n";
        out << "LOSS_WEIGHTED " << std::setprecision(std::numeric_limits<float>::max_digits10)
            << weighted.loss << "\n";
        if (!out) throw std::runtime_error("numpy_reference: failed writing output");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "numpy_reference error: " << e.what() << "\n";
        return 1;
    }
}
