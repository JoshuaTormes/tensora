# =============================================================================
# examples/CMakeLists.txt — runnable programs that double as end-to-end proofs.
# =============================================================================

function(tensora_add_example name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE tensora::tensora)
    tensora_set_warnings(${name})
endfunction()

tensora_add_example(xor xor/main.cpp)

tensora_add_example(mnist_mlp mnist_mlp/main.cpp)

tensora_add_example(mini_transformer mini_transformer/main.cpp)
