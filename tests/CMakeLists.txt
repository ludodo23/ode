find_package(Catch2 3 REQUIRED)

file(GLOB ODE_TEST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp"
)

add_executable(ode_tests ${ODE_TEST_SOURCES})

target_link_libraries(ode_tests PRIVATE
    ode
    Catch2::Catch2WithMain
)

target_compile_definitions(ode_tests PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>
)

# ─── Flags optionnels ────────────────────────────────────────────────────────
if(ENABLE_ASAN OR ENABLE_COVERAGE OR ENABLE_PERF)
    # These options use GNU-style flags, not the clang-cl/MSVC command line.
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
       OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        message(FATAL_ERROR
            "ENABLE_ASAN, ENABLE_COVERAGE, and ENABLE_PERF require GCC or "
            "Clang with a GNU-style command line (detected: "
            "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_FRONTEND_VARIANT})."
        )
    endif()
    target_compile_options(ode_tests PRIVATE -g)
endif()

if(ENABLE_ASAN)
    target_compile_options(ode_tests PRIVATE -fsanitize=address)
    target_link_options(ode_tests PRIVATE -fsanitize=address)
endif()

if(ENABLE_COVERAGE)
    target_compile_options(ode_tests PRIVATE --coverage -O0)
    target_link_options(ode_tests PRIVATE --coverage)
endif()

if(ENABLE_PERF)
    target_compile_options(ode_tests PRIVATE -fno-omit-frame-pointer)
endif()

# ─── CTest + Catch2 ──────────────────────────────────────────────────────────
include(Catch)
catch_discover_tests(ode_tests)