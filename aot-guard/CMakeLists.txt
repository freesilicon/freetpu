cmake_minimum_required(VERSION 3.16)

project(freetpu_aot_guard
    VERSION 0.2.0
    DESCRIPTION "Clean-room C11/C++17 5-input AOT cache key guard and <4 MiB SRAM subgraph partitioner for FreeTPU"
    LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FREETPU_AOT_GUARD_BUILD_TESTS "Build the freetpu-aot-guard test suite" ON)

add_library(freetpu_aot_guard STATIC
    src/sha256.c
    src/aot_cache_guard.c
    src/sram_partitioner.c
)

add_library(freetpu::aot_guard ALIAS freetpu_aot_guard)

target_include_directories(freetpu_aot_guard
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(freetpu_aot_guard PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Werror -Wpedantic>
    )
endif()

if(FREETPU_AOT_GUARD_BUILD_TESTS)
    enable_testing()
    add_executable(test_aot_guard tests/test_aot_guard.cpp)
    target_link_libraries(test_aot_guard PRIVATE freetpu_aot_guard)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test_aot_guard PRIVATE
            -Wall -Wextra -Werror -Wpedantic
        )
    endif()
    add_test(NAME freetpu_aot_guard_tests COMMAND test_aot_guard)

    add_executable(test_aot_guard_no_exceptions tests/test_aot_guard.cpp)
    target_link_libraries(test_aot_guard_no_exceptions PRIVATE freetpu_aot_guard)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test_aot_guard_no_exceptions PRIVATE
            -fno-exceptions -Wall -Wextra -Werror -Wpedantic
        )
    endif()
    add_test(NAME freetpu_aot_guard_no_exceptions_tests
             COMMAND test_aot_guard_no_exceptions)
endif()
