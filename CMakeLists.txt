cmake_minimum_required(VERSION 3.20)

file(STRINGS "${CMAKE_SOURCE_DIR}/VERSION" PROJECT_VERSION)

project(ode VERSION ${PROJECT_VERSION} LANGUAGES  CXX)

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in"
    "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    @ONLY
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ─── Options ─────────────────────────────────────────────────────────────────
option(ENABLE_ASAN     "Enable AddressSanitizer" OFF)
option(ENABLE_COVERAGE "Enable coverage"         OFF)
option(ENABLE_PERF     "Enable perf-friendly flags" OFF)

# ─── Lib header-only ─────────────────────────────────────────────────────────
add_library(ode INTERFACE)
target_include_directories(ode INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(ode INTERFACE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

# ─── Tests ───────────────────────────────────────────────────────────────────
option(ODE_WITH_EIGEN "Enable Eigen-based implicit solvers" OFF)
if(ODE_WITH_EIGEN)
    find_package(Eigen3 3.4 REQUIRED)
    target_link_libraries(ode INTERFACE Eigen3::Eigen)
    target_compile_definitions(ode INTERFACE ODE_WITH_EIGEN=1)
endif()

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()