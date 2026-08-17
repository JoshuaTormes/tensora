# =============================================================================
# src/CMakeLists.txt — each phase appends its own sources to the core target.
# =============================================================================

target_sources(tensora PRIVATE
    # F01 Core
    core/diagnostics.cpp
    core/shape.cpp
    core/broadcast.cpp
    core/storage.cpp

    # F02 Tensor
    tensor/tensor.cpp
    tensor/factory.cpp
    tensor/random.cpp
    tensor/init.cpp
    tensor/print.cpp

    # F03 Backend
    backend/backend.cpp
    backend/reference.cpp

    # F04 Autograd
    autograd/tape.cpp
    autograd/variable.cpp
)
