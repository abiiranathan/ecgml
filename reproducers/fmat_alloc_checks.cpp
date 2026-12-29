/**
 * @file fmat_alloc_checks.cpp
 * @brief Regression reproducer for solidc allocation-failure checks in FMat.
 *
 * Previously the installed solidc headers had missing null checks in
 * fmat_sum_cols(), fmat_sum_rows(), fmat_argmax_rows(), fmat_hadamard() and
 * fmat_identity(): they called fmat_create() and then wrote to the returned
 * FMat::data without checking for NULL. The solidc source has been fixed so
 * these functions return an invalid FMat on allocation failure.
 *
 * This reproducer overrides calloc() in the executable, creates a valid input
 * matrix while allocation succeeds, then forces the next calloc() to fail and
 * verifies each function returns an invalid matrix without crashing.
 *
 * Expected fixed behavior: prints PASS and exits 0. Against unfixed headers it
 * crashes with exit code 139 (segfault) in unoptimized builds (-O0).
 *
 * Build against fixed source headers (Linux example):
 *   g++ -std=gnu++20 -O0 -I<path-containing-solidc-dir> \
 *       reproducers/fmat_alloc_checks.cpp -o /tmp/fmat_alloc_checks_repro
 *   /tmp/fmat_alloc_checks_repro   # PASS exit 0 after solidc fix/reinstall
 */
#include <solidc/linear_alg.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {
bool g_fail_calloc = false;
}

extern "C" void* calloc(std::size_t count, std::size_t size) {
    if (g_fail_calloc) {
        g_fail_calloc = false;
        return nullptr;
    }
    const std::size_t total = count * size;
    void* ptr = std::malloc(total);
    if (ptr != nullptr && total > 0) std::memset(ptr, 0, total);
    return ptr;
}

int main() {
    FMat a = fmat_create(2, 3);
    FMat b = fmat_create(2, 3);
    if (!fmat_valid(&a) || !fmat_valid(&b)) {
        std::cerr << "setup allocation failed\n";
        return 2;
    }

    bool ok = true;
    auto check_invalid = [&](const char* name, FMat result) {
        const bool valid = fmat_valid(&result) != 0;
        std::cout << name << ": returned valid=" << (valid ? 1 : 0) << "\n";
        if (valid) ok = false;
        fmat_destroy(&result);
    };

    g_fail_calloc = true;
    check_invalid("fmat_sum_cols", fmat_sum_cols(&a));
    g_fail_calloc = true;
    check_invalid("fmat_sum_rows", fmat_sum_rows(&a));
    g_fail_calloc = true;
    check_invalid("fmat_argmax_rows", fmat_argmax_rows(&a));
    g_fail_calloc = true;
    check_invalid("fmat_hadamard", fmat_hadamard(&a, &b));
    g_fail_calloc = true;
    check_invalid("fmat_identity", fmat_identity(3));

    fmat_destroy(&a);
    fmat_destroy(&b);
    if (!ok) {
        std::cerr << "FAIL: expected invalid FMat on forced allocation failure\n";
        return 1;
    }
    std::cout << "PASS: all fixed FMat functions returned invalid matrix without crashing\n";
    return 0;
}
