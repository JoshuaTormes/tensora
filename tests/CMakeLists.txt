# =============================================================================
# tests/CMakeLists.txt — one suite per module; each phase adds its own.
# =============================================================================

# F00 Bootstrap
tensora_add_test(smoke_test smoke/smoke_test.cpp)

# F01 Core
tensora_add_test(core_shape_test core/shape_test.cpp)
tensora_add_test(core_broadcast_test core/broadcast_test.cpp)
tensora_add_test(core_storage_test core/storage_test.cpp)
