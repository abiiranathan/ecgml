cmake_minimum_required(VERSION 3.16)
project(ecgml LANGUAGES CXX)

if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ECGML_BUILD_TESTS "Build ECGML unit/integration tests" ON)
option(ECGML_BUILD_REPRODUCERS "Build standalone solidc bug reproducers" OFF)
option(ECGML_SANITIZE "Build with AddressSanitizer and UBSan" OFF)

if(ECGML_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "ECGML_SANITIZE is intended for GCC/Clang")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

find_package(solidc CONFIG REQUIRED)

add_library(ecgml_core STATIC
    src/benchmark.cpp
    src/ecg_data.cpp
    src/loss.cpp
    src/metrics.cpp
    src/mlp.cpp
    src/model_io.cpp
    src/train.cpp
)
target_include_directories(ecgml_core PUBLIC src)
target_link_libraries(ecgml_core PUBLIC solidc::solidc)

if(MSVC)
    target_compile_options(ecgml_core PUBLIC /W4 /WX)
else()
    target_compile_options(ecgml_core PUBLIC -Wall -Wextra -Werror)
endif()

add_executable(ecg_train src/ecg_train.cpp)
target_link_libraries(ecg_train PRIVATE ecgml_core)

add_executable(ecg_infer src/ecg_infer.cpp)
target_link_libraries(ecg_infer PRIVATE ecgml_core)

if(ECGML_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter)

    add_executable(ecgml_tests tests/test_ecgml.cpp)
    target_link_libraries(ecgml_tests PRIVATE ecgml_core)
    add_test(NAME ecgml_tests COMMAND ecgml_tests)

    if(NOT ECGML_SANITIZE AND NOT WIN32)
        add_executable(wrapper_copy_failure tests/wrapper_copy_failure.cpp)
        target_include_directories(wrapper_copy_failure PRIVATE src)
        target_link_libraries(wrapper_copy_failure PRIVATE solidc::solidc)
        add_test(NAME wrapper_copy_failure COMMAND wrapper_copy_failure)
    endif()

    add_executable(numpy_reference tests/numpy_reference.cpp)
    target_link_libraries(numpy_reference PRIVATE ecgml_core)

    if(Python3_Interpreter_FOUND)
        add_test(NAME numpy_compare
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_numpy.py
                         $<TARGET_FILE:numpy_reference>)
        set_tests_properties(numpy_compare PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(ECGML_BUILD_REPRODUCERS)
    if(WIN32)
        message(WARNING "ECGML_BUILD_REPRODUCERS reproducer is Linux-oriented and skipped on Windows")
    else()
        add_executable(fmat_alloc_checks_repro reproducers/fmat_alloc_checks.cpp)
        target_link_libraries(fmat_alloc_checks_repro PRIVATE solidc::solidc)
        if(MSVC)
            target_compile_options(fmat_alloc_checks_repro PRIVATE /W4 /WX)
        else()
            # Keep the reproducer unoptimized so the compiler cannot elide the
            # undefined null write inside solidc's fmat_sum_cols().
            target_compile_options(fmat_alloc_checks_repro PRIVATE
                -Wall -Wextra -Werror -O0
            )
        endif()
    endif()
endif()

install(TARGETS ecg_train ecg_infer RUNTIME DESTINATION bin)
