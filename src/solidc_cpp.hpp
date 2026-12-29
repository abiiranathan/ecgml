/**
 * @file solidc_cpp.hpp
 * @brief C++20 RAII wrappers around the installed solidc C11 math library.
 *
 * solidc headers are C11 headers with extern "C" guards and use portable
 * __restrict instead of the C-only restrict keyword, so no per-project C++
 * compatibility shims are required. Reinstall solidc headers after pulling
 * the latest solidc source.
 *
 * Ownership rules for Matrix and Scaler:
 * - Constructors take ownership unless created with Matrix::view().
 * - Copy operations perform deep copies and throw std::runtime_error when the
 *   underlying fmat_copy allocation fails. Copy assignment provides the strong
 *   exception guarantee: on failure the destination is unchanged.
 * - Copying an empty Matrix succeeds and produces another empty Matrix.
 * - Move operations transfer ownership without allocation.
 */
#pragma once

#include <solidc/linear_alg.h>
#include <solidc/xtime.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace solidc {

/** @brief Throws std::runtime_error with a descriptive message. */
[[noreturn]] inline void fail(const std::string& message) { throw std::runtime_error(message); }

/**
 * @brief Owning RAII wrapper around solidc's row-major float matrix FMat.
 *
 * A default-constructed Matrix is empty. Matrix::view() creates a non-owning
 * view over an existing contiguous row-major buffer (used for zero-copy
 * mini-batches). Copies of a view are deep owning copies; assigning to a view
 * never frees the borrowed data.
 */
class Matrix {
public:
    Matrix() : m_{0, 0, nullptr}, owns_(true) {}

    /**
     * @brief Adopts an existing FMat allocation.
     * @param raw FMat returned by a solidc factory; ownership is transferred.
     */
    explicit Matrix(FMat raw) : m_(raw), owns_(true) {}

    ~Matrix() {
        if (owns_) fmat_destroy(&m_);
    }

    /**
     * @brief Deep-copy constructor.
     * @throws std::runtime_error if source is non-empty and fmat_copy fails.
     *         Copying an empty Matrix always succeeds without allocating.
     */
    Matrix(const Matrix& other) : m_{0, 0, nullptr}, owns_(true) {
        if (!fmat_valid(&other.m_)) return;
        FMat copy = fmat_copy(&other.m_);
        if (!fmat_valid(&copy)) {
            fmat_destroy(&copy);
            fail("Matrix copy constructor: fmat_copy allocation failed");
        }
        m_ = copy;
    }

    /** @brief Move constructor (no allocation, source becomes empty). */
    Matrix(Matrix&& other) noexcept : m_(other.m_), owns_(other.owns_) {
        other.m_ = FMat{0, 0, nullptr};
        other.owns_ = false;
    }

    /**
     * @brief Deep-copy assignment with strong exception guarantee.
     * @throws std::runtime_error if source is non-empty and fmat_copy fails;
     *         the destination is left unchanged in that case.
     */
    Matrix& operator=(const Matrix& other) {
        if (this == &other) return *this;
        if (!fmat_valid(&other.m_)) {
            if (owns_) fmat_destroy(&m_);
            m_ = FMat{0, 0, nullptr};
            owns_ = true;
            return *this;
        }
        FMat copy = fmat_copy(&other.m_);
        if (!fmat_valid(&copy)) {
            fmat_destroy(&copy);
            fail("Matrix copy assignment: fmat_copy allocation failed");
        }
        if (owns_) fmat_destroy(&m_);
        m_ = copy;
        owns_ = true;
        return *this;
    }

    /** @brief Move assignment (frees owned destination, steals source). */
    Matrix& operator=(Matrix&& other) noexcept {
        if (this != &other) {
            if (owns_) fmat_destroy(&m_);
            m_ = other.m_;
            owns_ = other.owns_;
            other.m_ = FMat{0, 0, nullptr};
            other.owns_ = false;
        }
        return *this;
    }

    /**
     * @brief Allocates a zero-initialized rows x cols owning matrix.
     * @throws std::runtime_error on invalid dimensions or allocation failure.
     */
    static Matrix zeros(std::size_t rows, std::size_t cols) {
        if (rows == 0 || cols == 0) fail("Matrix::zeros: dimensions must be positive");
        if (rows > std::numeric_limits<std::size_t>::max() / cols) {
            fail("Matrix::zeros: size overflow");
        }
        Matrix result(fmat_create(rows, cols));
        result.require_valid("Matrix::zeros");
        return result;
    }

    /**
     * @brief Builds an owning matrix from row-major values.
     * @throws std::runtime_error on invalid shape or allocation failure.
     */
    static Matrix from_vector(std::size_t rows, std::size_t cols, const std::vector<float>& values) {
        if (rows == 0 || cols == 0 || rows > std::numeric_limits<std::size_t>::max() / cols ||
            rows * cols != values.size()) {
            fail("Matrix::from_vector: size mismatch");
        }
        Matrix result(fmat_from_array(rows, cols, values.data()));
        result.require_valid("Matrix::from_vector");
        return result;
    }

    /**
     * @brief Creates a non-owning read-only view over contiguous row-major data.
     *
     * The caller must keep the backing buffer alive for the lifetime of the view
     * and must not call owning mutators on views that exceed the backing block.
     * Used for zero-copy mini-batch slices of shuffled training matrices.
     */
    static Matrix view(std::size_t rows, std::size_t cols, const float* data) {
        if (rows == 0 || cols == 0 || data == nullptr) {
            fail("Matrix::view: invalid dimensions or null data");
        }
        Matrix result;
        result.m_ = FMat{rows, cols, const_cast<float*>(data)};
        result.owns_ = false;
        return result;
    }

    FMat* get() { return &m_; }
    const FMat* get() const { return &m_; }
    FMat& raw() { return m_; }
    const FMat& raw() const { return m_; }

    std::size_t rows() const { return m_.rows; }
    std::size_t cols() const { return m_.cols; }
    float* data() { return m_.data; }
    const float* data() const { return m_.data; }
    bool valid() const { return fmat_valid(&m_); }
    bool empty() const { return !fmat_valid(&m_); }
    bool owns_data() const { return owns_; }

    float at(std::size_t r, std::size_t c) const { return fmat_get(&m_, r, c); }
    void set(std::size_t r, std::size_t c, float v) { fmat_set(&m_, r, c, v); }

private:
    void require_valid(const char* what) const {
        if (!valid()) fail(std::string(what) + ": allocation failed");
    }

    FMat m_;
    bool owns_;
};

/**
 * @brief Deep-copies a raw solidc FMat into an owning Matrix or throws.
 * @throws std::runtime_error if @p raw is valid but allocation fails.
 */
inline Matrix copy_fmat(const FMat& raw) {
    if (!fmat_valid(&raw)) return Matrix();
    FMat copy = fmat_copy(&raw);
    if (!fmat_valid(&copy)) {
        fmat_destroy(&copy);
        fail("copy_fmat: fmat_copy allocation failed");
    }
    return Matrix(copy);
}

/**
 * @brief RAII wrapper around solidc's FMatScaler (per-feature z-score).
 *
 * Fits mean/population-std on training data; constant columns get std=1.0 as
 * implemented by fmat_scaler_fit(), avoiding division by zero. Supports
 * explicit serialization of mean/std parameters for model files.
 */
class Scaler {
public:
    Scaler() : s_{} {
        s_.mean = FMat{0, 0, nullptr};
        s_.std = FMat{0, 0, nullptr};
    }

    ~Scaler() { fmat_scaler_destroy(&s_); }

    Scaler(const Scaler& other) : s_{} {
        s_.mean = FMat{0, 0, nullptr};
        s_.std = FMat{0, 0, nullptr};
        FMat mean_copy = fmat_copy(&other.s_.mean);
        if (fmat_valid(&other.s_.mean) && !fmat_valid(&mean_copy)) {
            fmat_destroy(&mean_copy);
            fail("Scaler copy: mean allocation failed");
        }
        FMat std_copy = fmat_copy(&other.s_.std);
        if (fmat_valid(&other.s_.std) && !fmat_valid(&std_copy)) {
            fmat_destroy(&mean_copy);
            fmat_destroy(&std_copy);
            fail("Scaler copy: std allocation failed");
        }
        s_.mean = mean_copy;
        s_.std = std_copy;
    }

    Scaler& operator=(const Scaler& other) {
        if (this == &other) return *this;
        FMat mean_copy = fmat_copy(&other.s_.mean);
        if (fmat_valid(&other.s_.mean) && !fmat_valid(&mean_copy)) {
            fmat_destroy(&mean_copy);
            fail("Scaler copy assignment: mean allocation failed");
        }
        FMat std_copy = fmat_copy(&other.s_.std);
        if (fmat_valid(&other.s_.std) && !fmat_valid(&std_copy)) {
            fmat_destroy(&mean_copy);
            fmat_destroy(&std_copy);
            fail("Scaler copy assignment: std allocation failed");
        }
        fmat_scaler_destroy(&s_);
        s_.mean = mean_copy;
        s_.std = std_copy;
        return *this;
    }

    Scaler(Scaler&& other) noexcept : s_(other.s_) {
        other.s_.mean = FMat{0, 0, nullptr};
        other.s_.std = FMat{0, 0, nullptr};
    }

    Scaler& operator=(Scaler&& other) noexcept {
        if (this != &other) {
            fmat_scaler_destroy(&s_);
            s_ = other.s_;
            other.s_.mean = FMat{0, 0, nullptr};
            other.s_.std = FMat{0, 0, nullptr};
        }
        return *this;
    }

    /** @brief Fits mean/std on @p x; throws on failure. */
    void fit(const Matrix& x) {
        if (!fmat_scaler_fit(x.get(), &s_)) fail("Scaler::fit failed");
    }

    /** @brief Applies z-score transform and returns a new Matrix. */
    Matrix transform(const Matrix& x) const {
        FMat raw = fmat_scaler_transform(&s_, x.get());
        if (!fmat_valid(&raw)) {
            fmat_destroy(&raw);
            fail("Scaler::transform failed");
        }
        return Matrix(raw);
    }

    /** @brief Returns the fitted mean values (1 x features) as a vector. */
    std::vector<float> mean_values() const {
        if (!fmat_valid(&s_.mean)) fail("Scaler mean is empty");
        std::vector<float> out(s_.mean.cols);
        for (std::size_t c = 0; c < out.size(); ++c) out[c] = fmat_get(&s_.mean, 0, c);
        return out;
    }

    /** @brief Returns the fitted std values (1 x features) as a vector. */
    std::vector<float> std_values() const {
        if (!fmat_valid(&s_.std)) fail("Scaler std is empty");
        std::vector<float> out(s_.std.cols);
        for (std::size_t c = 0; c < out.size(); ++c) out[c] = fmat_get(&s_.std, 0, c);
        return out;
    }

    /**
     * @brief Builds a Scaler from serialized mean and std vectors.
     * @throws std::runtime_error on mismatch/invalid values/allocation failure.
     */
    static Scaler from_params(const std::vector<float>& mean, const std::vector<float>& stddev) {
        if (mean.empty() || mean.size() != stddev.size()) {
            fail("Scaler::from_params: mean/stddev size mismatch");
        }
        for (std::size_t i = 0; i < mean.size(); ++i) {
            if (!std::isfinite(mean[i]) || !std::isfinite(stddev[i]) || !(stddev[i] > 0.0f)) {
                fail("Scaler::from_params: non-finite or invalid parameters");
            }
        }
        Scaler result;
        FMat mean_mat = fmat_from_array(1, mean.size(), mean.data());
        if (!fmat_valid(&mean_mat)) {
            fmat_destroy(&mean_mat);
            fail("Scaler::from_params: mean allocation failed");
        }
        FMat std_mat = fmat_from_array(1, stddev.size(), stddev.data());
        if (!fmat_valid(&std_mat)) {
            fmat_destroy(&mean_mat);
            fmat_destroy(&std_mat);
            fail("Scaler::from_params: std allocation failed");
        }
        result.s_.mean = mean_mat;
        result.s_.std = std_mat;
        return result;
    }

    const FMatScaler* get() const { return &s_; }

private:
    FMatScaler s_;
};

/**
 * @brief RAII wrapper around solidc's FMatAdam optimizer state.
 */
class Adam {
public:
    Adam() : state_{} {}
    ~Adam() { fmat_adam_destroy(&state_); }
    Adam(const Adam&) = delete;
    Adam& operator=(const Adam&) = delete;

    Adam(Adam&& other) noexcept : state_(other.state_) {
        other.state_ = FMatAdam{};
    }

    Adam& operator=(Adam&& other) noexcept {
        if (this != &other) {
            fmat_adam_destroy(&state_);
            state_ = other.state_;
            other.state_ = FMatAdam{};
        }
        return *this;
    }

    /** @brief Initializes moment buffers for a rows x cols parameter tensor. */
    void init(std::size_t rows, std::size_t cols) {
        if (!fmat_adam_init(&state_, rows, cols)) fail("Adam init failed");
    }

    /** @brief Applies one Adam step to @p param using @p grad. */
    void step(Matrix& param, const Matrix& grad, float lr) {
        if (!fmat_adam_step(&state_, param.get(), grad.get(), lr)) fail("Adam step failed");
    }

    /** @brief Overrides Adam beta1, beta2 and epsilon (validated). */
    void set_hyperparameters(float beta1, float beta2, float epsilon) {
        if (!(beta1 >= 0.0f && beta1 < 1.0f) || !(beta2 >= 0.0f && beta2 < 1.0f) ||
            !(epsilon > 0.0f)) {
            fail("Adam::set_hyperparameters: invalid hyperparameters");
        }
        state_.beta1 = beta1;
        state_.beta2 = beta2;
        state_.eps = epsilon;
    }

private:
    FMatAdam state_;
};

}  // namespace solidc
