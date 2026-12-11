cmake_minimum_required(VERSION 3.14)
project(sumi VERSION 2.0.0 LANGUAGES C CXX)

# ==============================================================================
# 1. Library Definition (The Upstream Target)
# ==============================================================================
# Define 'sumi' as an Interface library (Header-only)
add_library(sumi INTERFACE)

# Define where headers are located
target_include_directories(sumi INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Enforce C++17 Standard for any project using Sumi
target_compile_features(sumi INTERFACE cxx_std_17)

# Optional: Add compiler warnings if this is the main project
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    if(MSVC)
        target_compile_options(sumi INTERFACE /W4)
    else()
        target_compile_options(sumi INTERFACE -Wall -Wextra -Wpedantic)
    endif()
endif()

# ==============================================================================
# 2. Testing Configuration (Only builds if this is the main project)
# ==============================================================================
option(SUMI_BUILD_TESTS "Build the test suite" ON)
option(SUMI_BUILD_METAL_TEST "Compile the Metal backend smoke shader (requires Xcode Metal toolchain)" OFF)
option(SUMI_SANITIZE_UNDEFINED "Build tests with -fsanitize=undefined" OFF)

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME AND SUMI_BUILD_TESTS)
    enable_testing()

    # Tests use always-active CHECK macros (tests/check.h), so they stay
    # meaningful even in Release builds where assert() is compiled out.
    # The C++ suite is built with the v2 strict gate flags.
    set(SUMI_TEST_SOURCES
        tests/sumi_core_test.cpp
        tests/sumi_clip_test.cpp
        tests/sumi_simd_test.cpp
        tests/sumi_types_test.cpp
        tests/sumi_noise_test.cpp
        tests/sumi_v2_cpp_test.cpp
        tests/sumi_fields_cpp_test.cpp
        tests/test_cpp17.cpp
    )
    foreach(test_source IN LISTS SUMI_TEST_SOURCES)
        get_filename_component(test_name ${test_source} NAME_WE)
        add_executable(${test_name} ${test_source})
        target_link_libraries(${test_name} PRIVATE sumi)
        if(NOT MSVC)
            target_compile_options(${test_name} PRIVATE
                -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
            target_compile_definitions(${test_name} PRIVATE SUMI_NO_IOSTREAM=1)
            if(SUMI_SANITIZE_UNDEFINED)
                target_compile_options(${test_name} PRIVATE -fsanitize=undefined -fno-sanitize-recover=all)
                target_link_options(${test_name} PRIVATE -fsanitize=undefined)
            endif()
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    # Same SIMD/linear-algebra suite with the intrinsics paths disabled, to
    # verify the portable fallback produces identical results.
    add_executable(sumi_scalar_test tests/sumi_simd_test.cpp)
    target_link_libraries(sumi_scalar_test PRIVATE sumi)
    target_compile_definitions(sumi_scalar_test PRIVATE SUMI_DISABLE_SIMD)
    add_test(NAME sumi_scalar_test COMMAND sumi_scalar_test)

    # C99 cores (sumi_c.h, sumi_pack.h, sumi_geom.h, sumi_f64.h): strict
    # ISO C99 gate, built with native SIMD and with SUMI_FORCE_SCALAR=1 for
    # SIMD-vs-scalar parity on the same machine.
    foreach(c_test sumi_c_test sumi_c_scalar_test sumi_v2_test sumi_v2_scalar_test sumi_fields_test sumi_fields_scalar_test test_c99 test_c99_scalar)
        if(c_test MATCHES "^sumi_c_")
            set(c_source tests/sumi_c_test.c)
        elseif(c_test MATCHES "^sumi_v2_")
            set(c_source tests/sumi_v2_test.c)
        elseif(c_test MATCHES "^sumi_fields_")
            set(c_source tests/sumi_fields_test.c)
        else()
            set(c_source tests/test_c99.c)
        endif()
        add_executable(${c_test} ${c_source})
        target_link_libraries(${c_test} PRIVATE sumi)
        set_target_properties(${c_test} PROPERTIES
            C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
        if(MSVC)
            target_compile_options(${c_test} PRIVATE /W4 /WX)
        else()
            target_compile_options(${c_test} PRIVATE -Wall -Wextra -Werror -pedantic)
            target_link_libraries(${c_test} PRIVATE m)
        endif()
        add_test(NAME ${c_test} COMMAND ${c_test})
    endforeach()
    target_compile_definitions(sumi_c_scalar_test PRIVATE SUMI_FORCE_SCALAR=1)
    target_compile_definitions(sumi_v2_scalar_test PRIVATE SUMI_FORCE_SCALAR=1)
    target_compile_definitions(sumi_fields_scalar_test PRIVATE SUMI_FORCE_SCALAR=1)
    target_compile_definitions(test_c99_scalar PRIVATE SUMI_FORCE_SCALAR=1)

    if(SUMI_BUILD_METAL_TEST)
        add_test(NAME MetalBackendCompile
            COMMAND xcrun metal -c
                    -I ${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/sumi_metal_test.metal
                    -o ${CMAKE_CURRENT_BINARY_DIR}/sumi_metal_test.air)
    endif()
endif()

# ==============================================================================
# 3. Installation Logic (For system-wide or vcpkg use)
# ==============================================================================
include(GNUInstallDirs)

install(TARGETS sumi
    EXPORT sumiTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY include/sumi DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT sumiTargets
    FILE sumiConfig.cmake
    NAMESPACE sumi::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sumi
)
