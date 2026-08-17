# =============================================================================
# TensoraWarnings.cmake — one strict warning set, applied to every target.
# =============================================================================

function(tensora_set_warnings target)
    set(_flags
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wsign-conversion
        -Wnon-virtual-dtor
        -Wold-style-cast
        -Wcast-align
        -Wunused
        -Woverloaded-virtual
        -Wdouble-promotion
        -Wformat=2
    )

    if(TENSORA_WARNINGS_AS_ERRORS)
        list(APPEND _flags -Werror)
    endif()

    target_compile_options(${target} PRIVATE ${_flags})
endfunction()
