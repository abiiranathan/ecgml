/**
 * @file wrapper_copy_failure.cpp
 * @brief Verifies Matrix copy failure semantics using forced calloc failure.
 */
#include "solidc_cpp.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
bool g_fail_calloc = false;
int g_failures = 0;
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

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << "\n";
        ++g_failures;
    }
}

}  // namespace

int main() {
    try {
        const std::vector<float> source_values = {1, 2, 3, 4};
        const std::vector<float> dest_values = {9, 8, 7, 6};
        solidc::Matrix source = solidc::Matrix::from_vector(2, 2, source_values);
        solidc::Matrix dest = solidc::Matrix::from_vector(2, 2, dest_values);

        // Copy construction failure throws.
        g_fail_calloc = true;
        bool threw_ctor = false;
        try {
            solidc::Matrix bad_copy(source);
            (void)bad_copy;
        } catch (const std::exception&) {
            threw_ctor = true;
        }
        check(threw_ctor, "copy constructor must throw on fmat_copy allocation failure");
        check(!g_fail_calloc, "forced allocation failure was not consumed by copy ctor");
        check(source.valid() && source.at(1, 1) == 4.0f, "source unchanged after failed copy ctor");

        // Copy assignment failure throws and leaves destination unchanged.
        g_fail_calloc = true;
        bool threw_assign = false;
        try {
            dest = source;
        } catch (const std::exception&) {
            threw_assign = true;
        }
        check(threw_assign, "copy assignment must throw on fmat_copy allocation failure");
        check(dest.valid(), "destination must remain valid after failed copy assignment");
        check(dest.at(0, 0) == 9.0f && dest.at(1, 1) == 6.0f,
              "destination data must remain unchanged after failed copy assignment");
        check(source.valid() && source.at(0, 0) == 1.0f, "source unchanged after failed copy assign");

        // Copying an empty Matrix must work for construction and assignment.
        solidc::Matrix empty;
        solidc::Matrix empty_copy(empty);
        check(empty_copy.empty(), "copy construction of empty Matrix must succeed");
        solidc::Matrix assigned = solidc::Matrix::zeros(1, 1);
        assigned = empty;
        check(assigned.empty(), "copy assignment from empty Matrix must succeed");
        assigned = assigned;
        check(assigned.empty(), "self-assignment of empty Matrix must succeed");
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 2;
    }
    if (g_failures != 0) return 1;
    std::cout << "wrapper_copy_failure: PASS\n";
    return 0;
}
