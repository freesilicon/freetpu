cmake_minimum_required(VERSION 3.16)
project(freetile LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(freetile STATIC
    src/tile_ir.cpp
    src/select_tree_lut.cpp
    src/mosaic_emitter.cpp
    src/buenos_emitter.cpp
    src/buenos_splines.cpp
    src/flash_attn_planner.cpp
    src/malibu_profile.cpp
    src/edgetpu_packets.cpp
    src/edgetpu_gemm_packets.cpp
    src/gemm_stream.cpp
)
target_include_directories(freetile PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(freetile PRIVATE -Wall -Wextra -Wpedantic -Werror)

enable_testing()
add_executable(test_freetile
    tests/test_freetile.cpp
)
target_link_libraries(test_freetile PRIVATE freetile)
target_compile_options(test_freetile PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME freetile_unit_tests COMMAND test_freetile)

add_executable(test_splines_and_flash_attn
    tests/test_splines_and_flash_attn.cpp
)
target_link_libraries(test_splines_and_flash_attn PRIVATE freetile)
target_compile_options(test_splines_and_flash_attn PRIVATE
    -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)
add_test(NAME freetile_splines_flash_attn_tests COMMAND test_splines_and_flash_attn)

add_executable(test_select_tree_lut
    tests/test_select_tree_lut.cpp
)
target_link_libraries(test_select_tree_lut PRIVATE freetile)
target_compile_options(test_select_tree_lut PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME freetile_select_tree_lut_tests COMMAND test_select_tree_lut)

add_executable(test_malibu_target
    tests/test_malibu_target.cpp
)
target_link_libraries(test_malibu_target PRIVATE freetile)
target_compile_options(test_malibu_target PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME freetile_malibu_target_tests COMMAND test_malibu_target)

add_executable(test_edgetpu_packets
    tests/test_edgetpu_packets.cpp
)
target_link_libraries(test_edgetpu_packets PRIVATE freetile)
target_compile_options(test_edgetpu_packets PRIVATE
    -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)
add_test(NAME freetile_edgetpu_packet_tests COMMAND test_edgetpu_packets)

add_executable(test_edgetpu_gemm
    tests/test_edgetpu_gemm.cpp
)
target_link_libraries(test_edgetpu_gemm PRIVATE freetile)
target_compile_options(test_edgetpu_gemm PRIVATE
    -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)
add_test(NAME freetile_edgetpu_gemm_tests COMMAND test_edgetpu_gemm)

add_executable(test_moe_loop
    tests/test_moe_loop.cpp
)
target_link_libraries(test_moe_loop PRIVATE freetile)
target_compile_options(test_moe_loop PRIVATE
    -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)
add_test(NAME freetile_moe_loop_tests COMMAND test_moe_loop)

option(FREETILE_BUILD_BUENOS_PARITY_TEST "Build bit-exact parity test against sibling libfreetpu" ON)
option(FREETILE_BUILD_DIGITAL_TWIN "Build freetile-twin digital twin library, CLI, and tests" ON)

if((FREETILE_BUILD_BUENOS_PARITY_TEST OR FREETILE_BUILD_DIGITAL_TWIN)
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/CMakeLists.txt")
    set(FREETPU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu"
        "${CMAKE_CURRENT_BINARY_DIR}/freetpu_ref"
        EXCLUDE_FROM_ALL
    )

    if(FREETILE_BUILD_BUENOS_PARITY_TEST)
        add_executable(test_buenos_parity
            tests/test_buenos_parity.cpp
        )
        target_link_libraries(test_buenos_parity PRIVATE freetile freetpu)
        target_include_directories(test_buenos_parity SYSTEM PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/src/abi"
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/include/freetpu"
        )
        target_compile_options(test_buenos_parity PRIVATE -Wall -Wextra -Wpedantic -Werror)
        add_test(NAME freetile_buenos_parity_tests COMMAND test_buenos_parity)
    endif()

    if(FREETILE_BUILD_DIGITAL_TWIN)
        add_library(freetile_twin STATIC
            src/twin.cpp
        )
        target_link_libraries(freetile_twin PUBLIC freetile PRIVATE freetpu)
        target_include_directories(freetile_twin PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
        )
        target_include_directories(freetile_twin SYSTEM PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/src/abi"
            "${CMAKE_CURRENT_SOURCE_DIR}/../libfreetpu/include/freetpu"
        )
        target_compile_options(freetile_twin PRIVATE
            -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)

        add_executable(freetile-twin
            tools/freetile_twin_cli.cpp
        )
        target_link_libraries(freetile-twin PRIVATE freetile_twin freetile freetpu)
        target_compile_options(freetile-twin PRIVATE
            -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)

        add_executable(test_freetile_twin
            tests/test_freetile_twin.cpp
        )
        target_link_libraries(test_freetile_twin PRIVATE freetile_twin freetile freetpu)
        target_compile_options(test_freetile_twin PRIVATE
            -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti)
        add_test(NAME freetile_twin_tests COMMAND test_freetile_twin)
    endif()
endif()
