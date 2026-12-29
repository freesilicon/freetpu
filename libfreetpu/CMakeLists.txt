cmake_minimum_required(VERSION 3.18)

# Parse version directly from include/freetpu.h (single source of truth).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/freetpu.h" _libfreetpu_ver_lines
  REGEX "^#define FREETPU_API_VERSION_(MAJOR|MINOR|PATCH)[ \t]+[0-9]+u?$")
foreach(_line IN LISTS _libfreetpu_ver_lines)
  if(_line MATCHES "FREETPU_API_VERSION_MAJOR[ \t]+([0-9]+)")
    set(_libfreetpu_ver_major "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "FREETPU_API_VERSION_MINOR[ \t]+([0-9]+)")
    set(_libfreetpu_ver_minor "${CMAKE_MATCH_1}")
  elseif(_line MATCHES "FREETPU_API_VERSION_PATCH[ \t]+([0-9]+)")
    set(_libfreetpu_ver_patch "${CMAKE_MATCH_1}")
  endif()
endforeach()
if(NOT DEFINED _libfreetpu_ver_major OR NOT DEFINED _libfreetpu_ver_minor OR NOT DEFINED _libfreetpu_ver_patch)
  message(FATAL_ERROR "Failed to parse FREETPU_API_VERSION_* from include/freetpu.h")
endif()

project(freetpu
  VERSION "${_libfreetpu_ver_major}.${_libfreetpu_ver_minor}.${_libfreetpu_ver_patch}"
  LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(FREETPU_BUILD_TESTS "Build libfreetpu self-test / host unit test binaries" ON)
option(FREETPU_INSTALL_SELFTEST "Install freetpu_selftest and tpu_soc_probe utilities" ON)
option(FREETPU_WERROR "Treat compiler warnings as errors" OFF)
option(FREETPU_ENABLE_FREETILE "Wire clean-room FreeTile BUENOS_A0 VLIW/DGC0 emitter into libfreetpu" ON)
option(FREETPU_FREETILE_DEFAULT_ON "Default FREETPU_FREETILE to enabled unless overridden by env" OFF)
option(FREETPU_ENABLE_SOUTHBOUND "Build the opt-in dlopen transport through the phone's libedgetpu_litert.so" OFF)

set(FREETPU_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(FREETPU_COMPILE_FLAGS -Wall -Wextra -Wpedantic -fno-exceptions -fno-rtti)
if (FREETPU_WERROR)
  list(APPEND FREETPU_COMPILE_FLAGS -Werror)
endif()

set(FREETPU_SOURCES
  src/freetpu_sha256.cpp
  src/freetpu_dgc0.cpp
  src/freetpu_buffer_pool.cpp
  src/freetpu_worker_pool.cpp
  src/freetpu_target.cpp
  src/freetpu_device.cpp
  src/freetpu_graph.cpp
  src/freetpu_freetile_bridge.cpp
  src/freetpu_quant_unpack.cpp
  src/freetpu_gemm_emitter.cpp
  src/freetpu_gemm.cpp
)

if (FREETPU_ENABLE_SOUTHBOUND)
  list(APPEND FREETPU_SOURCES
    src/freetpu_southbound.cpp
    src/freetpu_southbound_container.cpp
  )
endif()

set(_freetpu_use_freetile OFF)
if (FREETPU_ENABLE_FREETILE)
  if (NOT EXISTS "${FREETPU_ROOT}/freetile/include/freetile/buenos_emitter.hpp")
    message(FATAL_ERROR
      "FREETPU_ENABLE_FREETILE=ON but ${FREETPU_ROOT}/freetile/include/freetile/buenos_emitter.hpp was not found. "
      "Check out the full freetpu repository or pass -DFREETPU_ENABLE_FREETILE=OFF explicitly.")
  endif()
  set(_freetpu_use_freetile ON)
  if (NOT TARGET freetile)
    list(APPEND FREETPU_SOURCES
      ${FREETPU_ROOT}/freetile/src/tile_ir.cpp
      ${FREETPU_ROOT}/freetile/src/buenos_emitter.cpp
      ${FREETPU_ROOT}/freetile/src/buenos_splines.cpp
      ${FREETPU_ROOT}/freetile/src/edgetpu_packets.cpp
      ${FREETPU_ROOT}/freetile/src/edgetpu_gemm_packets.cpp
      ${FREETPU_ROOT}/freetile/src/gemm_stream.cpp
    )
  endif()
endif()

add_library(freetpu STATIC ${FREETPU_SOURCES})
add_library(freetpu::freetpu ALIAS freetpu)
set_target_properties(freetpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(freetpu PUBLIC cxx_std_17)
target_compile_options(freetpu PRIVATE ${FREETPU_COMPILE_FLAGS})

if (FREETPU_ENABLE_SOUTHBOUND)
  target_compile_definitions(freetpu PRIVATE FREETPU_WITH_SOUTHBOUND=1)
else()
  target_compile_definitions(freetpu PRIVATE FREETPU_WITH_SOUTHBOUND=0)
endif()

if (_freetpu_use_freetile)
  target_compile_definitions(freetpu PRIVATE FREETPU_WITH_FREETILE=1)
  if (FREETPU_FREETILE_DEFAULT_ON)
    target_compile_definitions(freetpu PRIVATE FREETPU_FREETILE_DEFAULT_ON_VAL=1)
  else()
    target_compile_definitions(freetpu PRIVATE FREETPU_FREETILE_DEFAULT_ON_VAL=0)
  endif()
  if (TARGET freetile)
    target_link_libraries(freetpu PRIVATE $<BUILD_INTERFACE:freetile>)
  endif()
else()
  target_compile_definitions(freetpu PRIVATE FREETPU_WITH_FREETILE=0 FREETPU_FREETILE_DEFAULT_ON_VAL=0)
endif()

target_include_directories(freetpu
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/freetpu>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/abi>
    $<BUILD_INTERFACE:${FREETPU_ROOT}/freetile/include>
)

if (UNIX AND NOT APPLE)
  target_link_libraries(freetpu PUBLIC m)
  if (NOT ANDROID)
    find_package(Threads REQUIRED)
    target_link_libraries(freetpu PUBLIC Threads::Threads)
    set(FREETPU_PKGCONFIG_LIBS_PRIVATE "-lstdc++ -lm -pthread")
  else()
    set(FREETPU_PKGCONFIG_LIBS_PRIVATE "-lstdc++ -lm")
  endif()
elseif (APPLE)
  target_link_libraries(freetpu PUBLIC m)
  set(FREETPU_PKGCONFIG_LIBS_PRIVATE "-lc++ -lm")
else()
  set(FREETPU_PKGCONFIG_LIBS_PRIVATE "")
endif()

if (FREETPU_ENABLE_SOUTHBOUND AND CMAKE_DL_LIBS)
  target_link_libraries(freetpu PUBLIC ${CMAKE_DL_LIBS})
  foreach(_lib IN LISTS CMAKE_DL_LIBS)
    if (NOT _lib MATCHES "^[-/]")  # a bare name, not a flag or a path
      string(PREPEND _lib "-l")
    endif()
    string(APPEND FREETPU_PKGCONFIG_LIBS_PRIVATE " ${_lib}")
  endforeach()
endif()

if (FREETPU_BUILD_TESTS)
  set(_freetpu_test_includes
    ${CMAKE_CURRENT_SOURCE_DIR}/include/freetpu
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/abi
  )

  add_executable(freetpu_selftest tests/freetpu_selftest.cpp)
  target_link_libraries(freetpu_selftest PRIVATE freetpu)
  target_include_directories(freetpu_selftest PRIVATE ${_freetpu_test_includes})
  target_compile_features(freetpu_selftest PRIVATE cxx_std_17)
  target_compile_options(freetpu_selftest PRIVATE ${FREETPU_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(freetpu_selftest PRIVATE -fPIE)
    target_link_options(freetpu_selftest PRIVATE -pie -static-libstdc++ -Wl,--as-needed -Wl,-z,max-page-size=16384)
  elseif (UNIX AND NOT APPLE AND FREETPU_INSTALL_SELFTEST)
    install(TARGETS freetpu_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  add_executable(tpu_soc_probe tests/tpu_soc_probe.cpp)
  target_link_libraries(tpu_soc_probe PRIVATE freetpu)
  target_include_directories(tpu_soc_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/freetpu)
  target_compile_features(tpu_soc_probe PRIVATE cxx_std_17)
  target_compile_options(tpu_soc_probe PRIVATE ${FREETPU_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(tpu_soc_probe PRIVATE -fPIE)
    target_link_options(tpu_soc_probe PRIVATE -pie -static-libstdc++ -Wl,--as-needed -Wl,-z,max-page-size=16384)
  elseif (UNIX AND NOT APPLE AND FREETPU_INSTALL_SELFTEST)
    install(TARGETS tpu_soc_probe RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  add_executable(gxp_malibu_probe tests/gxp_malibu_probe.cpp)
  target_link_libraries(gxp_malibu_probe PRIVATE freetpu)
  target_include_directories(gxp_malibu_probe PRIVATE ${_freetpu_test_includes})
  target_compile_features(gxp_malibu_probe PRIVATE cxx_std_17)
  target_compile_options(gxp_malibu_probe PRIVATE ${FREETPU_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(gxp_malibu_probe PRIVATE -fPIE)
    target_link_options(gxp_malibu_probe PRIVATE -pie -static-libstdc++ -Wl,--as-needed -Wl,-z,max-page-size=16384)
  elseif (UNIX AND NOT APPLE AND FREETPU_INSTALL_SELFTEST)
    install(TARGETS gxp_malibu_probe RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  if (ANDROID)
    add_executable(malibu_w8a16_oracle tests/malibu_w8a16_oracle.cpp)
    target_link_libraries(malibu_w8a16_oracle PRIVATE freetpu)
    target_compile_options(malibu_w8a16_oracle PRIVATE ${FREETPU_COMPILE_FLAGS} -fPIE)
    target_link_options(malibu_w8a16_oracle PRIVATE -pie -static-libstdc++ -Wl,--as-needed -Wl,-z,max-page-size=16384)

    add_executable(tensor_g6_q8_oracle tests/tensor_g6_q8_oracle.cpp)
    target_link_libraries(tensor_g6_q8_oracle PRIVATE freetpu)
    target_compile_options(tensor_g6_q8_oracle PRIVATE ${FREETPU_COMPILE_FLAGS} -fPIE)
    target_link_options(tensor_g6_q8_oracle PRIVATE -pie -static-libstdc++ -Wl,--as-needed -Wl,-z,max-page-size=16384)
  else()
    enable_testing()

    add_executable(freetpu_host_test tests/freetpu_host_test.cpp)
    target_link_libraries(freetpu_host_test PRIVATE freetpu)
    target_include_directories(freetpu_host_test PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_host_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_host_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_host_test COMMAND freetpu_host_test)
    add_test(NAME tpu_soc_probe_mock COMMAND tpu_soc_probe --mock)
    add_test(NAME gxp_malibu_probe_mock COMMAND gxp_malibu_probe --mock --json)

    add_executable(freetpu_malibu_test tests/freetpu_malibu_test.cpp)
    target_link_libraries(freetpu_malibu_test PRIVATE freetpu)
    target_include_directories(freetpu_malibu_test PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_malibu_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_malibu_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_malibu_test COMMAND freetpu_malibu_test)

    if (FREETPU_ENABLE_SOUTHBOUND)
  target_compile_definitions(freetpu PRIVATE FREETPU_WITH_SOUTHBOUND=1)
else()
  target_compile_definitions(freetpu PRIVATE FREETPU_WITH_SOUTHBOUND=0)
endif()

if (_freetpu_use_freetile)
      add_executable(freetpu_malibu_multicore_test tests/freetpu_malibu_multicore_test.cpp)
      target_link_libraries(freetpu_malibu_multicore_test PRIVATE freetpu)
      target_include_directories(freetpu_malibu_multicore_test PRIVATE
        ${_freetpu_test_includes}
        ${FREETPU_ROOT}/freetile/include
      )
      target_compile_features(freetpu_malibu_multicore_test PRIVATE cxx_std_17)
      target_compile_options(freetpu_malibu_multicore_test PRIVATE ${FREETPU_COMPILE_FLAGS})
      add_test(NAME freetpu_malibu_multicore_test COMMAND freetpu_malibu_multicore_test)
    endif()

    add_executable(freetpu_adversarial_test tests/freetpu_adversarial_test.cpp)
    target_link_libraries(freetpu_adversarial_test PRIVATE freetpu)
    target_include_directories(freetpu_adversarial_test PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_adversarial_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_adversarial_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_adversarial_test COMMAND freetpu_adversarial_test)

    add_executable(freetpu_quant_unpack_test tests/freetpu_quant_unpack_test.cpp)
    target_link_libraries(freetpu_quant_unpack_test PRIVATE freetpu)
    target_include_directories(freetpu_quant_unpack_test PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_quant_unpack_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_quant_unpack_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_quant_unpack_test COMMAND freetpu_quant_unpack_test)

    add_executable(freetpu_pool_guards_test tests/freetpu_pool_guards_test.cpp)
    target_link_libraries(freetpu_pool_guards_test PRIVATE freetpu)
    target_include_directories(freetpu_pool_guards_test PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_pool_guards_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_pool_guards_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_pool_guards_test COMMAND freetpu_pool_guards_test)

    # Compiles the transport and container builder so both are tested with
    # FREETPU_ENABLE_SOUTHBOUND=OFF too, and tests full freetpu_context_create
    # SouthBound wiring when FREETPU_ENABLE_SOUTHBOUND=ON.
    find_package(Threads REQUIRED)
    add_library(freetpu_fake_southbound MODULE tests/fake_southbound.cpp)
    target_compile_features(freetpu_fake_southbound PRIVATE cxx_std_17)
    target_compile_options(freetpu_fake_southbound PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_library(freetpu_fake_southbound_no_annotate MODULE tests/fake_southbound.cpp)
    target_compile_features(freetpu_fake_southbound_no_annotate PRIVATE cxx_std_17)
    target_compile_options(freetpu_fake_southbound_no_annotate PRIVATE ${FREETPU_COMPILE_FLAGS})
    target_compile_definitions(freetpu_fake_southbound_no_annotate PRIVATE FAKE_WITHOUT_ANNOTATE)
    if (FREETPU_ENABLE_SOUTHBOUND)
      add_executable(freetpu_southbound_test tests/freetpu_southbound_test.cpp)
      target_compile_definitions(freetpu_southbound_test PRIVATE
        FREETPU_WITH_SOUTHBOUND=1
        FREETPU_TEST_WITH_SOUTHBOUND_CTX=1
      )
    else()
      add_executable(freetpu_southbound_test
        tests/freetpu_southbound_test.cpp
        src/freetpu_southbound.cpp
        src/freetpu_southbound_container.cpp
      )
      target_compile_definitions(freetpu_southbound_test PRIVATE
        FREETPU_WITH_SOUTHBOUND=0
        FREETPU_TEST_WITH_SOUTHBOUND_CTX=0
      )
    endif()
    target_link_libraries(freetpu_southbound_test PRIVATE freetpu Threads::Threads ${CMAKE_DL_LIBS})
    target_include_directories(freetpu_southbound_test PRIVATE ${_freetpu_test_includes} include)
    target_compile_features(freetpu_southbound_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_southbound_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_southbound_test
      COMMAND freetpu_southbound_test $<TARGET_FILE:freetpu_fake_southbound>
        $<TARGET_FILE:freetpu_fake_southbound_no_annotate>)

    add_executable(freetpu_runtime_conformance_test tests/freetpu_runtime_conformance_test.cpp)
    target_link_libraries(freetpu_runtime_conformance_test PRIVATE freetpu)
    target_include_directories(freetpu_runtime_conformance_test PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_runtime_conformance_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_runtime_conformance_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_runtime_conformance_test COMMAND freetpu_runtime_conformance_test)

    add_executable(freetpu_kv_breakeven tests/freetpu_kv_breakeven.cpp)
    target_link_libraries(freetpu_kv_breakeven PRIVATE freetpu)
    target_include_directories(freetpu_kv_breakeven PRIVATE ${_freetpu_test_includes})
    target_compile_features(freetpu_kv_breakeven PRIVATE cxx_std_17)
    target_compile_options(freetpu_kv_breakeven PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_kv_breakeven_mock COMMAND freetpu_kv_breakeven --mock --smoke --negative-control --json)
  endif()
endif()

install(TARGETS freetpu
  EXPORT freetpuTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/freetpu.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES include/freetpu/edgetpu_buenos_uapi.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/freetpu
)
install(EXPORT freetpuTargets
  FILE freetpuTargets.cmake
  NAMESPACE freetpu::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freetpu
)
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/freetpuConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/freetpuConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freetpu
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/freetpuConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/freetpuConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/freetpuConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freetpu
)
file(RELATIVE_PATH FREETPU_PC_PREFIX_REL "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
string(REGEX REPLACE "/$" "" FREETPU_PC_PREFIX_REL "${FREETPU_PC_PREFIX_REL}")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/freetpu.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/freetpu.pc
  @ONLY
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/freetpu.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
