# ECG Heartbeat Classifier (C++20 + solidc)

A complete CPU-only ECG heartbeat classifier written in C++20 on top of the installed **solidc** C11 math/linear-algebra library. The project uses solidc as an external CMake package (`find_package(solidc CONFIG REQUIRED)` → `solidc::solidc`) and exercises its FMat matrix math, scaler, neural-network primitives, Adam optimizer, RNG and timing utilities on a real workload.

## Dataset

Download the Kaggle dataset **[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)** (`shayanfazeli/heartbeat`) and place the two CSV files in `data/`:

```text
data/mitbih_train.csv
data/mitbih_test.csv
```

Format expected by the loader:

- No header row.
- Each row has **187 signal values** followed by a **label 0–4** written as a float.
- Labels: `0 = N`, `1 = S`, `2 = V`, `3 = F`, `4 = Q`.
- Rows are strictly validated: blank rows, wrong field counts, non-numeric/non-finite features, non-finite/non-integer/out-of-range labels, and inconsistent labeled/unlabeled layouts are rejected with the 1-based line number.

The dataset files are **not bundled** in this repository (`.gitignore` excludes them). If `data/mitbih_train.csv` or `data/mitbih_test.csv` is missing, `ecg_train` prints an error and exits rather than fabricating results. The Kaggle PTBDB files (`ptbdb_normal.csv`, `ptbdb_abnormal.csv`) are a different binary task and are not used by this 5-class pipeline.

The Kaggle CSVs contain beats but no patient/record IDs. To enable the group-disjoint split and patient-leakage check, provide sidecar files that have one group/record identifier per line in the same row order as the dataset CSV (`--train-groups PATH` and optionally `--test-groups PATH`). Without them, the default split is beat-level random and the trainer prints a leakage warning.

## Build

Requirements:

- C++20 compiler (GCC/Clang/MSVC)
- CMake 3.16+
- Installed solidc with CMake package files (for example `/usr/local/lib/cmake/solidc/solidcConfig.cmake`)
- Python 3 with NumPy only for the optional NumPy comparison test

```bash
cmake -S ~/Code/C/ecgml -B ~/Code/C/ecgml/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/Code/C/ecgml/build -j
```

Warning flags: `-Wall -Wextra -Werror` (GCC/Clang) or `/W4 /WX` (MSVC) are applied to the core library and tests.

Sanitizer build:

```bash
cmake -S ~/Code/C/ecgml -B ~/Code/C/ecgml/build-asan \
      -DCMAKE_BUILD_TYPE=Debug -DECGML_SANITIZE=ON
cmake --build ~/Code/C/ecgml/build-asan -j
ctest --test-dir ~/Code/C/ecgml/build-asan --output-on-failure
```

The Code uses portable standard C++ and the installed solidc headers with target support for Linux, macOS and Windows.

## Training: `ecg_train`

```bash
~/Code/C/ecgml/build/ecg_train [options]
```

Options (all configurable):

```text
--train PATH             training CSV (default: data/mitbih_train.csv)
--test PATH              test CSV (default: data/mitbih_test.csv)
--train-groups PATH      optional one-group-id-per-row sidecar for --train
--test-groups PATH       optional one-group-id-per-row sidecar for --test
--model-out PATH         model output file (default: ecg_model.bin)
--epochs N               max epochs (default: 30)
--lr F                   Adam learning rate (default: 0.001)
--weight-decay F         L2 weight decay (default: 0.0001)
--batch-size N           mini-batch size (default: 128)
--patience N             early-stop patience (default: 7)
--min-delta F            minimum validation macro-F1 improvement (default: 0.0001)
--validation-fraction F  stratified validation fraction (default: 0.10)
--seed N                 deterministic seed (default: 42)
--loss-mode MODE         unweighted | weighted | both (default: both)
--benchmark-iters N      single-beat benchmark iterations (default: 2000)
--benchmark-batch-iters N batch benchmark iterations (default: 20)
--bootstrap-iters N      bootstrap resamples for CIs, 0 disables (default: 1000)
--bootstrap-seed N       deterministic bootstrap seed (default: 12345)
--calibration-bins N     equal-width reliability bins (default: 10)
--help
```

Training pipeline:

1. Load and validate `mitbih_train.csv`.
2. Deterministic **90/10 train/validation split** (`stratified_split` by default, seeded with solidc's `FMatRng`). With `--train-groups PATH`, use `grouped_stratified_split` instead: whole groups (patient/record IDs) are assigned to train or validation without splitting any group across the boundary. Group counts and `shared_groups=0` are printed. If `--test-groups PATH` is also given, the trainer reports how many groups/records are shared between train and test; otherwise it warns that patient independence cannot be verified.
3. Fit per-feature z-score normalization **on the training portion only** using solidc's `FMatScaler`; constant/zero-variance columns get `std = 1` as implemented by `fmat_scaler_fit`, avoiding division by zero. The normalization mean/std are stored in the model file.
4. Compute balanced class weights `N / (C * count_c)` when weighted loss is requested.
5. Train a **softmax regression baseline** (`187 → 5`) first, then an **MLP** (`187 → 64 → 32 → 5` with ReLU hidden layers, He initialization for hidden layers, Xavier for output).
6. Mini-batch Adam (default batch 128), shuffling train x/y together with `fmat_shuffle_rows` every epoch. Weight decay is added to weight gradients only (not biases). Mini-batches are zero-copy `Matrix::view` slices into the shuffled matrices; solidc in-place APIs are reused where available.
7. After each epoch, evaluate on validation using the selected loss mode and **macro F1**. Keep the best weights whenever macro F1 improves by more than `--min-delta`; stop after `--patience` epochs without improvement and restore the best weights.
8. Compare unweighted and class-weighted cross-entropy runs in a table (baseline and MLP). The model with the best **validation** macro F1 is selected and saved.
9. On validation only, select one-vs-rest probability thresholds that maximize binary F1 per class (`select_class_thresholds`). These thresholds are applied to test operating points; they do not change the argmax confusion matrix.
10. Only after selection and threshold fitting are fixed, load `mitbih_test.csv` and run final held-out evaluation for every candidate and the full report for the selected model. The test file is never used for training, model selection, threshold selection, or calibration fitting.

### Report

`ecg_train` prints:

- Per-class support, precision/PPV, recall/sensitivity, specificity, NPV, F1, macro precision/recall/specificity/F1, accuracy and the 5×5 confusion matrix
- Probability/calibration report: per-class one-vs-rest AUROC and AUPRC, macro AUROC/AUPRC, log loss, multiclass Brier score, top-label ECE and reliability bins
- Validation-selected one-vs-rest F1 thresholds with test precision/recall/specificity/NPV/F1 at those thresholds
- Deterministic row-level 95% percentile bootstrap confidence intervals for accuracy, macro F1 and per-class precision/recall/F1 (`--bootstrap-iters`, `--bootstrap-seed`)
- Validation/test comparison table for unweighted and weighted runs
- Training time per epoch (median epoch milliseconds) and total training time
- Inference benchmark for the selected model:
  - single-beat median latency and p99 latency (µs)
  - batch latency (ms) and batch throughput (samples/sec)
  - benchmark includes normalization-free `predict_probs` (matmul, ReLU, output logits, softmax allocation); timings are best measured in a Release build

## Inference: `ecg_infer`

```bash
~/Code/C/ecgml/build/ecg_infer --model ecg_model.bin --input data/mitbih_test.csv [--limit N]
```

- Loads a model file (rejects bad magic/version/endianness/dimensions/checksum/truncation).
- Input CSV rows may have 187 signal values (labels omitted) **or** 188 values with an optional label.
- Prints per-row class probabilities `P(N), P(S), P(V), P(F), P(Q)` and predicted class; if labels are present, prints true label/correctness and the full evaluation report (per-class specificity/NPV, AUROC/AUPRC, calibration, bootstrap CIs). Options: `--bootstrap-iters`, `--bootstrap-seed`, `--calibration-bins`.

## Model file format

All integers and IEEE-754 float32 values are written explicitly **little-endian**:

```text
magic[8]        = "ECGMLMD1"
u32 format      = 1
u32 endian      = 0x01020304  (little-endian marker)
u32 num_layers
u32 dims_count  = num_layers + 1
u32 dims[dims_count]
f32 mean[input_dim]
f32 stddev[input_dim]
for each layer:
    f32 weights[in_dim * out_dim]   (row-major, rows=in_dim, cols=out_dim)
    f32 bias[out_dim]
u64 checksum    = FNV-1a 64-bit over all preceding bytes
```

The loader validates magic, version, endianness marker, layer/dimension limits, finite values, positive stddev, checksum, exact payload length (no truncation/trailing garbage), and shapes before constructing the model.

## Tests

```bash
cmake -S ~/Code/C/ecgml -B ~/Code/C/ecgml/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/Code/C/ecgml/build -j
ctest --test-dir ~/Code/C/ecgml/build --output-on-failure
```

Tests cover:

- **CSV parsing**: valid labeled/unlabeled data, malformed rows, non-finite values, invalid labels, blank lines, inconsistent layouts, line numbers in error messages
- **Stratified splitting**: determinism, no overlap, per-class 90/10 proportions, edge/small classes
- **Group-aware splitting**: group-ID sidecar loading/errors, determinism, complete partition, no row overlap, whole-group integrity, edge single/two-group cases
- **Wrapper semantics**: deep-copy, self-assignment, empty-matrix copy, non-owning views, copy allocation failure handling
- **Normalization**: constant/zero-variance column handling (`std=1`, transformed constant → 0)
- **Metrics**: precision/recall/specificity/NPV/F1/macro metrics/accuracy/confusion matrix and edge cases
- **Extended evaluation**: hand-checked AUROC/AUPRC, log loss, Brier, ECE/reliability bins, validation-selected thresholds, operating points, deterministic bootstrap intervals and invalid-input checks
- **Model persistence**: exact roundtrip, corrupted checksum, truncated files, bad magic/version/endianness, trailing bytes
- **Finite-difference gradient checks** on a tiny `4 → 5 → 3` MLP for both unweighted and class-weighted cross-entropy
- **Overfit test** on a small balanced synthetic batch using the `187 → 64 → 32 → 5` MLP
- **NumPy comparison** (test-only script `tests/compare_numpy.py`): compares normalized input, logits, softmax probabilities, unweighted/weighted loss, gradients for both losses, and one Adam step from identical weights/inputs. Tolerances are stated at the top of the script (`rtol=2e-5, atol=2e-5` for forward/loss; `rtol=2e-4, atol=2e-4` for gradients/Adam). If NumPy is unavailable the script exits with CTest skip code 77.

The tests do not require the Kaggle files; they use temporary synthetic CSV/tensor fixtures.

## solidc allocation-failure fix + regression reproducer

While testing allocation failure behavior we found and reported a missing-null-check bug in solidc:

- `fmat_sum_cols()`, `fmat_sum_rows()`, `fmat_argmax_rows()`, `fmat_hadamard()` and `fmat_identity()` called `fmat_create()` and then wrote to `result.data` without checking whether allocation returned NULL.
- The bug has been **fixed in the solidc source headers** (`include/linear_alg.h`): each now returns an invalid FMat when `fmat_create()` fails. `fmat_pca()` was also given an explicit `fmat_copy()` allocation check.
- `ecgml` assumes the fixed behavior and calls solidc's `fmat_sum_cols()` directly (the returned FMat is validated by the RAII `checked_matrix` wrapper); the temporary workaround helper was removed. Reinstall the solidc headers to pick up the fix before building.
- Regression reproducer: `reproducers/fmat_alloc_checks.cpp`. It interposes `calloc`, creates valid inputs, forces the next allocation to fail, and verifies all five fixed functions return an invalid FMat without crashing: expected **PASS, exit 0** with fixed headers (it crashed with exit 139 before the fix).

Build/run the reproducer (Linux, after reinstalling fixed headers):

```bash
cmake -S ~/Code/C/ecgml -B ~/Code/C/ecgml/build-repro \
      -DECGML_BUILD_TESTS=OFF -DECGML_BUILD_REPRODUCERS=ON
cmake --build ~/Code/C/ecgml/build-repro --target fmat_alloc_checks_repro
~/Code/C/ecgml/build-repro/fmat_alloc_checks_repro   # PASS after reinstalling fixed headers
```

## C++ compatibility notes

The needed fixes were applied directly to the solidc source tree rather than per-project wrappers:

1. `include/linear_alg.h` now uses portable `__restrict` instead of the C-only `restrict` keyword, so the headers compile as C++ without a `restrict` macro shim.
2. `include/xtime.h` now contains its own `extern "C"` guard.

`src/solidc_cpp.hpp` therefore includes the solidc headers directly with no compatibility shims. Reinstall solidc headers after these source changes so system-wide consumers receive them.

## Verification status (actually run)

- Release build with `-Wall -Wextra -Werror`: successful
- `ctest` (Release): **2/2** executed tests passed (`ecgml_tests`, `wrapper_copy_failure`); `numpy_compare` skipped because NumPy is not installed in this environment
- `ecgml_tests`: **582 checks, 0 failures** (includes new group-split and extended-evaluation tests)
- ASan+UBSan build (`-DECGML_SANITIZE=ON`): `ecgml_tests` passed; `ecg_infer` run on `data/mitbih_test.csv` with leak detection enabled exited 0 with no sanitizer errors
- Real-data full training run (default options, `--model-out /tmp/opencode/eval_full_model.bin`, 30 max epochs, 50.5 s total): validation-selected `mlp/unweighted`; held-out test accuracy **0.9761**, macro F1 **0.8765**, macro AUROC **0.9850**, macro AUPRC **0.9071**, top-label ECE **0.0027**, accuracy 95% bootstrap CI **[0.9740, 0.9781]**, macro-F1 CI **[0.8616, 0.8888]**
- Grouped-split CLI (`--train-groups`, `--test-groups`) and leakage check were exercised with synthetic 47-group sidecar IDs (not patient IDs): 42 train groups / 5 validation groups, `shared_groups=0`, `Group leakage check: 0 shared groups`. Real patient-independent results still require record IDs from the original PhysioNet WFDB data.
- `reproducers/fmat_alloc_checks.cpp`: verified against fixed solidc source headers returns `valid=0` for all five functions and exits 0; against the old installed headers it crashes with exit 139 until solidc is reinstalled

## Important limitations / disclaimer

- **The default split is not patient-independent.** The Kaggle-derived heartbeat rows have no record IDs and are split randomly at the beat level within each class, so beats from the same patient/record can appear in both train and validation/test sets. Use `--train-groups` and `--test-groups` with record IDs recovered from the original PhysioNet MIT-BIH WFDB files and verify the printed `Group leakage check` reports disjoint groups. Even with grouped validation, the bootstrap intervals are row-level and do not capture patient clustering.
- **Evaluation reporting is more informative but still not a diagnosis.** AUROC/AUPRC, calibration, thresholds and confidence intervals on this clean, pre-segmented, single-lead beat benchmark do not establish clinical utility. External multi-center validation, rhythm context, multi-lead input, noise/quality handling, prospective evaluation and regulatory review are still required.
- **This is not a diagnostic tool.** It is a technical demonstration of solidc-based C++ numerical computing only; it must not be used for clinical decisions.
