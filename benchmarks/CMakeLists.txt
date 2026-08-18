# =============================================================================
# benchmarks/CMakeLists.txt — measurements that justify every optimisation.
# =============================================================================

function(tensora_add_benchmark name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${name} PRIVATE tensora::tensora)
    tensora_set_warnings(${name})
endfunction()

tensora_add_benchmark(gemm_bench gemm_bench.cpp)

tensora_add_benchmark(train_step_bench train_step_bench.cpp)
