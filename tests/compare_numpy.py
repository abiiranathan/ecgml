#!/usr/bin/env python3
"""Compare C++ solidc forward/loss/gradients/Adam against NumPy.

This test-only script builds a deterministic tiny MLP (4 -> 5 -> 3), writes
identical weights/inputs to a temporary text file, invokes the C++
numpy_reference helper, and checks:
  - normalized input
  - forward logits and softmax probabilities
  - unweighted and class-weighted cross-entropy losses
  - logit gradients/parameter gradients for both losses
  - one Adam step (including weight decay on weight matrices)

Stated tolerances (float32 C++ vs float64 NumPy, rounding order differences):
  forward / normalized input: rtol=2e-5, atol=2e-5
  loss:                       rtol=2e-5, atol=2e-5
  gradients:                  rtol=2e-4, atol=2e-4
  one Adam step:              rtol=2e-4, atol=2e-4
"""
import os
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ImportError:
    print("SKIP: numpy is not installed; install numpy to run the comparison")
    sys.exit(77)

TOLERANCES = {
    "X_NORM": (2e-5, 2e-5),
    "LOGITS": (2e-5, 2e-5),
    "PROBS": (2e-5, 2e-5),
    "LOSS_UNWEIGHTED": (2e-5, 2e-5),
    "LOSS_WEIGHTED": (2e-5, 2e-5),
    "GRAD_UNWEIGHTED": (2e-4, 2e-4),
    "GRAD_WEIGHTED": (2e-4, 2e-4),
    "ADAM_STEP": (2e-4, 2e-4),
}


def fmt(values):
    return " ".join(f"{float(v):.9g}" for v in np.ravel(values))


def parse_output(path):
    sections = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            name = parts[0]
            vals = [float(v) for v in parts[1:]]
            sections[name] = np.array(vals, dtype=np.float64)
    return sections


def main():
    if len(sys.argv) != 2:
        print("usage: compare_numpy.py PATH_TO_numpy_reference")
        return 2
    helper = sys.argv[1]
    if not os.path.exists(helper):
        print(f"FAIL: helper not found: {helper}")
        return 1

    rng = np.random.default_rng(20241229)
    in_dim, hidden_dim, out_dim, samples = 4, 5, 3, 6
    lr, beta1, beta2, eps, weight_decay = 0.01, 0.9, 0.999, 1e-8, 1e-4

    w0 = (rng.standard_normal((in_dim, hidden_dim)) * 0.5).astype(np.float32)
    b0 = (rng.standard_normal(hidden_dim) * 0.1).astype(np.float32)
    w1 = (rng.standard_normal((hidden_dim, out_dim)) * 0.4).astype(np.float32)
    b1 = (rng.standard_normal(out_dim) * 0.1).astype(np.float32)
    mean = (rng.standard_normal(in_dim) * 0.3).astype(np.float32)
    stddev = (0.5 + rng.random(in_dim)).astype(np.float32)
    x = rng.standard_normal((samples, in_dim)).astype(np.float32)
    labels = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    y = np.eye(out_dim, dtype=np.float32)[labels]
    class_weights = np.array([1.0, 1.5, 0.5], dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="ecgml_numpy_") as tmp:
        inp = os.path.join(tmp, "input.txt")
        outp = os.path.join(tmp, "output.txt")
        with open(inp, "w", encoding="utf-8") as f:
            f.write(f"{in_dim} {hidden_dim} {out_dim} {samples} "
                    f"{lr:.9g} {beta1:.9g} {beta2:.9g} {eps:.9g} {weight_decay:.9g}\n")
            for arr in (w0, b0, w1, b1, mean, stddev, x, y, class_weights):
                f.write(fmt(arr) + "\n")
        proc = subprocess.run([helper, inp, outp], capture_output=True, text=True)
        if proc.returncode != 0:
            print("FAIL: C++ helper failed:")
            print(proc.stdout)
            print(proc.stderr)
            return 1
        sec = parse_output(outp)

    # NumPy reference (promote the same float32 values to float64 for math).
    w0d, b0d = w0.astype(np.float64), b0.astype(np.float64)
    w1d, b1d = w1.astype(np.float64), b1.astype(np.float64)
    mean_d, std_d = mean.astype(np.float64), stddev.astype(np.float64)
    xd, yd = x.astype(np.float64), y.astype(np.float64)
    cw = class_weights.astype(np.float64)

    x_norm = (xd - mean_d) / std_d
    z1 = x_norm @ w0d + b0d
    a1 = np.maximum(z1, 0.0)
    logits = a1 @ w1d + b1d
    logits_shift = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    sum_exp = exp_logits.sum(axis=1, keepdims=True)
    probs = exp_logits / sum_exp
    log_probs = logits_shift - np.log(sum_exp)

    loss_unweighted = float(np.mean(-np.sum(yd * log_probs, axis=1)))
    grad_logits = (probs - yd) / samples
    dw1 = a1.T @ grad_logits
    db1 = grad_logits.sum(axis=0)
    da1 = grad_logits @ w1d.T
    dz1 = da1 * (z1 > 0.0)
    dw0 = x_norm.T @ dz1
    db0 = dz1.sum(axis=0)
    grad_unweighted = np.concatenate([dw0.ravel(), db0, dw1.ravel(), db1])

    row_weights = cw[labels]
    loss_weighted = float(np.mean(-row_weights * np.sum(yd * log_probs, axis=1)))
    grad_logits_w = ((probs - yd) * row_weights[:, None]) / samples
    dw1_w = a1.T @ grad_logits_w
    db1_w = grad_logits_w.sum(axis=0)
    da1_w = grad_logits_w @ w1d.T
    dz1_w = da1_w * (z1 > 0.0)
    dw0_w = x_norm.T @ dz1_w
    db0_w = dz1_w.sum(axis=0)
    grad_weighted = np.concatenate([dw0_w.ravel(), db0_w, dw1_w.ravel(), db1_w])

    # One Adam step from identical initial weights, using unweighted gradient
    # with weight decay added to weight gradients (not biases). m=v=0, t=1.
    g_w0 = dw0 + weight_decay * w0d
    g_b0 = db0
    g_w1 = dw1 + weight_decay * w1d
    g_b1 = db1
    bc1 = 1.0 - beta1
    bc2 = 1.0 - beta2

    def adam_update(param, grad):
        m = (1.0 - beta1) * grad
        v = (1.0 - beta2) * (grad * grad)
        m_hat = m / bc1
        v_hat = v / bc2
        return param - lr * m_hat / (np.sqrt(v_hat) + eps)

    new_w0 = adam_update(w0d, g_w0)
    new_b0 = adam_update(b0d, g_b0)
    new_w1 = adam_update(w1d, g_w1)
    new_b1 = adam_update(b1d, g_b1)
    adam_step = np.concatenate([new_w0.ravel(), new_b0, new_w1.ravel(), new_b1])

    expected = {
        "X_NORM": x_norm.ravel(),
        "LOGITS": logits.ravel(),
        "PROBS": probs.ravel(),
        "LOSS_UNWEIGHTED": np.array([loss_unweighted]),
        "LOSS_WEIGHTED": np.array([loss_weighted]),
        "GRAD_UNWEIGHTED": grad_unweighted,
        "GRAD_WEIGHTED": grad_weighted,
        "ADAM_STEP": adam_step,
    }

    failed = False
    for name, exp in expected.items():
        if name not in sec:
            print(f"FAIL: missing output section {name}")
            failed = True
            continue
        got = sec[name]
        if got.shape != exp.shape:
            print(f"FAIL: {name} shape {got.shape} != {exp.shape}")
            failed = True
            continue
        rtol, atol = TOLERANCES[name]
        ok = np.allclose(got, exp, rtol=rtol, atol=atol)
        max_abs = float(np.max(np.abs(got - exp))) if got.size else 0.0
        max_rel = float(np.max(np.abs(got - exp) / np.maximum(np.abs(exp), 1e-12))) if got.size else 0.0
        print(f"{name:16s} {'OK' if ok else 'FAIL'}  max_abs={max_abs:.3e}  max_rel={max_rel:.3e}  "
              f"rtol={rtol:g} atol={atol:g}")
        if not ok:
            failed = True

    if failed:
        print("FAIL: NumPy comparison failed")
        return 1
    print("PASS: C++ solidc matches NumPy reference within stated tolerances")
    return 0


if __name__ == "__main__":
    sys.exit(main())
