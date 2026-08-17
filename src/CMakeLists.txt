# =============================================================================
# src/CMakeLists.txt — each phase appends its own sources to the core target.
# =============================================================================

target_sources(tensora PRIVATE
    # F01 Core
    core/diagnostics.cpp
    core/shape.cpp
    core/broadcast.cpp
    core/storage.cpp
)
