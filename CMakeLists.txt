# =============================================================================
# Tensora — neural network library from scratch (C++23)
# Root build script. Owned by F00 (Bootstrap).
# =============================================================================
cmake_minimum_required(VERSION 3.20)

project(tensora
    VERSION 0.1.0
    DESCRIPTION "Tensora — a from-scratch neural network library"
    LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR
        "In-source builds are not allowed. Run cmake from a separate build "
        "directory, e.g.:\n  cmake -S . -B build")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# -----------------------------------------------------------------------------
# Options
# -----------------------------------------------------------------------------
option(TENSORA_USE_DOUBLE        "Use double precision for Scalar (gradcheck)" OFF)
option(TENSORA_BUILD_TESTS       "Build the test suite"                        ON)
option(TENSORA_BUILD_BENCHMARKS  "Build the benchmarks"                        OFF)
option(TENSORA_BUILD_EXAMPLES    "Build the example programs"                  ON)
option(TENSORA_WARNINGS_AS_ERRORS "Treat compiler warnings as errors"          OFF)
option(TENSORA_USE_ACCELERATE    "Enable the Accelerate (cblas) backend"       OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(TensoraWarnings)
include(TensoraTest)
include(CTest)

# -----------------------------------------------------------------------------
# Core library target
#
# Later phases append their own sources via target_sources() from src/, keeping
# file ownership strictly per-phase.
# -----------------------------------------------------------------------------
add_library(tensora src/version.cpp)
add_library(tensora::tensora ALIAS tensora)

target_include_directories(tensora
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_features(tensora PUBLIC cxx_std_23)
tensora_set_warnings(tensora)

if(TENSORA_USE_DOUBLE)
    target_compile_definitions(tensora PUBLIC TENSORA_DOUBLE_PRECISION=1)
else()
    target_compile_definitions(tensora PUBLIC TENSORA_DOUBLE_PRECISION=0)
endif()

target_compile_definitions(tensora PUBLIC $<$<CONFIG:Debug>:TENSORA_DEBUG=1>)

find_package(Threads REQUIRED)
target_link_libraries(tensora PUBLIC Threads::Threads)

if(TENSORA_USE_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(tensora PUBLIC ${ACCELERATE_FRAMEWORK})
    target_compile_definitions(tensora PUBLIC TENSORA_HAS_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
else()
    target_compile_definitions(tensora PUBLIC TENSORA_HAS_ACCELERATE=0)
endif()

add_subdirectory(src)

# -----------------------------------------------------------------------------
# Subdirectories (gated by options)
# -----------------------------------------------------------------------------
if(TENSORA_BUILD_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(TENSORA_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(TENSORA_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

message(STATUS "")
message(STATUS "Tensora ${PROJECT_VERSION} configured:")
message(STATUS "  Build type .......... ${CMAKE_BUILD_TYPE}")
message(STATUS "  Double precision .... ${TENSORA_USE_DOUBLE}")
message(STATUS "  Tests ............... ${TENSORA_BUILD_TESTS}")
message(STATUS "  Benchmarks .......... ${TENSORA_BUILD_BENCHMARKS}")
message(STATUS "  Examples ............ ${TENSORA_BUILD_EXAMPLES}")
message(STATUS "  Accelerate .......... ${TENSORA_USE_ACCELERATE}")
message(STATUS "  Warnings as errors .. ${TENSORA_WARNINGS_AS_ERRORS}")
message(STATUS "")
