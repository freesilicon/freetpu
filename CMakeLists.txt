cmake_minimum_required(VERSION 3.18)

# Parse version directly from libfreetpu/include/freetpu.h (single source of truth).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/libfreetpu/include/freetpu.h" _freetpu_ver_lines
  REGEX "^#define FREETPU_API_VERSION_(MAJOR|MINOR|PATCH)[ \t]+[0-9]+u?$")
foreach(_line IN LISTS _freetpu_ver_lines)
  if(_line MATCHES "FREETPU_API_VERSION_MAJOR[ \t]+([0-9]+)")
    set(_freetpu_ver_major "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "FREETPU_API_VERSION_MINOR[ \t]+([0-9]+)")
    set(_freetpu_ver_minor "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "FREETPU_API_VERSION_PATCH[ \t]+([0-9]+)")
    set(_freetpu_ver_patch "${CMAKE_MATCH_1}")
  endif()
endforeach()
if(NOT DEFINED _freetpu_ver_major OR NOT DEFINED _freetpu_ver_minor OR NOT DEFINED _freetpu_ver_patch)
  message(FATAL_ERROR "Failed to parse FREETPU_API_VERSION_* from libfreetpu/include/freetpu.h")
endif()

project(freetpu
  VERSION "${_freetpu_ver_major}.${_freetpu_ver_minor}.${_freetpu_ver_patch}"
  LANGUAGES C CXX
)

option(FREETPU_BUILD_EXAMPLES "Build FreeTPU C11 examples" ON)

include(CTest)

# Add libfreetpu directly (do not add_subdirectory(freetile) before it, so
# libfreetpu embeds the FreeTile BUENOS_A0 emitter objects into libfreetpu.a).
add_subdirectory(libfreetpu)

if(FREETPU_BUILD_EXAMPLES AND NOT ANDROID)
  add_executable(freetpu_example_minimal_gemm examples/minimal_gemm.c)
  target_link_libraries(freetpu_example_minimal_gemm PRIVATE freetpu::freetpu)
  set_target_properties(freetpu_example_minimal_gemm PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  if(BUILD_TESTING)
    add_test(NAME freetpu_example_minimal_gemm COMMAND freetpu_example_minimal_gemm)
  endif()
endif()
