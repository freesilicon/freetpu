set(FREETPU_DIR "" CACHE PATH "ggml-edgetpu: path to libfreetpu root or install prefix")
option(GGML_EDGETPU_ALLOW_MOCK_SHIM "Allow built-in mock shim when libfreetpu is not found" OFF)

if (NOT FREETPU_DIR)
    if (DEFINED ENV{FREETPU_DIR} AND NOT "$ENV{FREETPU_DIR}" STREQUAL "")
        set(FREETPU_DIR "$ENV{FREETPU_DIR}")
    else()
        get_filename_component(_freetpu_default "${CMAKE_CURRENT_LIST_DIR}/../../../../../libfreetpu" ABSOLUTE)
        get_filename_component(_freetpu_sibling "${CMAKE_CURRENT_LIST_DIR}/../libfreetpu" ABSOLUTE)
        if (EXISTS "${_freetpu_default}/include/freetpu.h")
            set(FREETPU_DIR "${_freetpu_default}")
        elseif (EXISTS "${_freetpu_sibling}/include/freetpu.h")
            set(FREETPU_DIR "${_freetpu_sibling}")
        endif()
    endif()
endif()

set(_freetpu_target "")
set(_freetpu_lib "")
set(_freetpu_inc "")

if (FREETPU_DIR)
    if (ANDROID)
        set(_freetpu_candidates
            "${FREETPU_DIR}/build/android-arm64/libfreetpu.a"
            "${FREETPU_DIR}/lib/android-arm64/libfreetpu.a"
            "${FREETPU_DIR}/build/libfreetpu.a")
    else()
        set(_freetpu_candidates
            "${FREETPU_DIR}/build/linux-arm64/libfreetpu.a"
            "${FREETPU_DIR}/build/host/libfreetpu.a"
            "${FREETPU_DIR}/lib/linux-arm64/libfreetpu.a"
            "${FREETPU_DIR}/lib/host/libfreetpu.a"
            "${FREETPU_DIR}/lib/aarch64-linux-gnu/libfreetpu.a"
            "${FREETPU_DIR}/lib/libfreetpu.a"
            "${FREETPU_DIR}/lib64/libfreetpu.a"
            "${FREETPU_DIR}/build/libfreetpu.a")
    endif()
    foreach(_cand IN LISTS _freetpu_candidates)
        if (EXISTS "${_cand}")
            set(_freetpu_lib "${_cand}")
            break()
        endif()
    endforeach()
    if (EXISTS "${FREETPU_DIR}/include/freetpu.h")
        set(_freetpu_inc "${FREETPU_DIR}/include")
    endif()
endif()

if (NOT _freetpu_lib AND NOT ANDROID)
    find_package(freetpu CONFIG QUIET)
    if (TARGET freetpu::freetpu)
        set(_freetpu_target freetpu::freetpu)
    else()
        find_library(_freetpu_sys_lib NAMES freetpu
            PATHS /usr /usr/local
            PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu)
        find_path(_freetpu_sys_inc NAMES freetpu.h
            PATHS /usr /usr/local
            PATH_SUFFIXES include)
        if (_freetpu_sys_lib AND _freetpu_sys_inc)
            set(_freetpu_lib "${_freetpu_sys_lib}")
            set(_freetpu_inc "${_freetpu_sys_inc}")
        endif()
    endif()
endif()

set(GGML_EDGETPU_SOURCES ggml-edgetpu.cpp)

if (_freetpu_target)
    message(STATUS "ggml-edgetpu: linking installed CMake target ${_freetpu_target}")
elseif (_freetpu_lib)
    message(STATUS "ggml-edgetpu: linking libfreetpu library: ${_freetpu_lib}")
elseif (GGML_EDGETPU_ALLOW_MOCK_SHIM)
    message(STATUS "ggml-edgetpu: libfreetpu not found; compiling built-in mock shim (GGML_EDGETPU_ALLOW_MOCK_SHIM=ON)")
    list(APPEND GGML_EDGETPU_SOURCES openbuenos_shim.c)
else()
    message(FATAL_ERROR "ggml-edgetpu: libfreetpu not found (install omamobile-freetpu, set -DFREETPU_DIR=<path>, or pass -DGGML_EDGETPU_ALLOW_MOCK_SHIM=ON)")
endif()

ggml_add_backend_library(ggml-edgetpu ${GGML_EDGETPU_SOURCES})

if (_freetpu_target)
    target_link_libraries(ggml-edgetpu PRIVATE ${_freetpu_target})
    target_compile_definitions(ggml-edgetpu PRIVATE GGML_EDGETPU_LINKED_LIBOPENBUENOS=1)
elseif (_freetpu_lib)
    if (NOT _freetpu_inc)
        message(FATAL_ERROR "ggml-edgetpu: freetpu.h not found alongside ${_freetpu_lib} (set -DFREETPU_DIR=<path>)")
    endif()
    target_include_directories(ggml-edgetpu PRIVATE "${_freetpu_inc}")
    target_link_libraries(ggml-edgetpu PRIVATE "${_freetpu_lib}")
    target_compile_definitions(ggml-edgetpu PRIVATE GGML_EDGETPU_LINKED_LIBOPENBUENOS=1)
else()
    if (_freetpu_inc)
        target_include_directories(ggml-edgetpu PRIVATE "${_freetpu_inc}")
    elseif (FREETPU_DIR AND EXISTS "${FREETPU_DIR}/include/freetpu.h")
        target_include_directories(ggml-edgetpu PRIVATE "${FREETPU_DIR}/include")
    else()
        message(FATAL_ERROR "ggml-edgetpu: freetpu.h not found for mock shim (set -DFREETPU_DIR=<path>)")
    endif()
    target_compile_definitions(ggml-edgetpu PRIVATE GGML_EDGETPU_LINKED_LIBOPENBUENOS=0)
endif()

if (NOT WIN32)
    target_link_libraries(ggml-edgetpu PRIVATE m)
    if (NOT ANDROID)
        find_package(Threads REQUIRED)
        target_link_libraries(ggml-edgetpu PRIVATE Threads::Threads)
    endif()
endif()
