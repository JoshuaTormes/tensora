# =============================================================================
# TensoraTest.cmake — declares a test executable using the in-house harness.
#
#   tensora_add_test(<name> <source> [<source> ...])
# =============================================================================

set(TENSORA_TEST_FRAMEWORK_DIR "${CMAKE_CURRENT_LIST_DIR}/../tests/framework"
    CACHE INTERNAL "Tensora test harness directory")

function(tensora_add_test name)
    set(_sources ${ARGN})
    if(NOT _sources)
        message(FATAL_ERROR "tensora_add_test(${name}) requires at least one source file")
    endif()

    add_executable(${name}
        ${_sources}
        "${TENSORA_TEST_FRAMEWORK_DIR}/tensora_test_main.cpp"
    )
    target_include_directories(${name} PRIVATE
        "${TENSORA_TEST_FRAMEWORK_DIR}"
        "${CMAKE_SOURCE_DIR}/tests"
    )
    target_link_libraries(${name} PRIVATE tensora::tensora)
    tensora_set_warnings(${name})

    add_test(NAME ${name} COMMAND ${name})

    # The default run exercises the optimised kernels; the replay pins them to the
    # reference implementation, so any disagreement fails instead of drifting.
    add_test(NAME ${name}_reference COMMAND ${name})
    set_tests_properties(${name}_reference PROPERTIES ENVIRONMENT "TENSORA_BACKEND=reference")

    if(TENSORA_USE_ACCELERATE)
        add_test(NAME ${name}_blocked COMMAND ${name})
        set_tests_properties(${name}_blocked PROPERTIES ENVIRONMENT "TENSORA_BACKEND=blocked")
    endif()
endfunction()
