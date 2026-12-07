cmake_minimum_required(VERSION 3.18)
project(freetpu VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(FREETPU_BUILD_TESTS "Build libfreetpu self-test / host unit test binaries" ON)
option(FREETPU_INSTALL_SELFTEST "Install freetpu_selftest and tpu_soc_probe utilities" ON)
option(FREETPU_WERROR "Treat compiler warnings as errors" ON)
option(FREETPU_ENABLE_FREETILE "Wire clean-room FreeTile BUENOS_A0 VLIW/DGC0 emitter into libfreetpu" ON)
option(FREETPU_FREETILE_DEFAULT_ON "Default FREETPU_FREETILE to enabled unless overridden by env" OFF)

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
  src/freetpu_device.cpp
  src/freetpu_graph.cpp
  src/freetpu_freetile_bridge.cpp
  src/freetpu_quant_unpack.cpp
  src/freetpu_gemm_emitter.cpp
  src/freetpu_gemm.cpp
)

set(_freetpu_use_freetile OFF)
if (FREETPU_ENABLE_FREETILE AND EXISTS "${FREETPU_ROOT}/freetile/include/freetile/buenos_emitter.hpp")
  set(_freetpu_use_freetile ON)
  if (NOT TARGET freetile)
    list(APPEND FREETPU_SOURCES
      ${FREETPU_ROOT}/freetile/src/tile_ir.cpp
      ${FREETPU_ROOT}/freetile/src/buenos_emitter.cpp
    )
  endif()
endif()

add_library(freetpu STATIC ${FREETPU_SOURCES})
add_library(freetpu::freetpu ALIAS freetpu)
set_target_properties(freetpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(freetpu PUBLIC cxx_std_17)
target_compile_options(freetpu PRIVATE ${FREETPU_COMPILE_FLAGS})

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
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${FREETPU_ROOT}/freetile/include>
    $<BUILD_INTERFACE:${FREETPU_ROOT}/docs/baremetal-vii>
    $<BUILD_INTERFACE:${FREETPU_ROOT}/docs/kernel-abi>
)

if (UNIX AND NOT APPLE)
  target_link_libraries(freetpu PUBLIC m)
  if (NOT ANDROID)
    find_package(Threads REQUIRED)
    target_link_libraries(freetpu PUBLIC Threads::Threads)
  endif()
elseif (APPLE)
  target_link_libraries(freetpu PUBLIC m)
endif()

if (FREETPU_BUILD_TESTS)
  add_executable(freetpu_selftest tests/freetpu_selftest.cpp)
  target_link_libraries(freetpu_selftest PRIVATE freetpu)
  target_include_directories(freetpu_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${FREETPU_ROOT}/docs/baremetal-vii
    ${FREETPU_ROOT}/docs/kernel-abi
  )
  target_compile_features(freetpu_selftest PRIVATE cxx_std_17)
  target_compile_options(freetpu_selftest PRIVATE ${FREETPU_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(freetpu_selftest PRIVATE -fPIE)
    target_link_options(freetpu_selftest PRIVATE -pie -static-libstdc++ -Wl,--as-needed)
  elseif (UNIX AND NOT APPLE AND FREETPU_INSTALL_SELFTEST)
    install(TARGETS freetpu_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  add_executable(tpu_soc_probe tests/tpu_soc_probe.cpp)
  target_link_libraries(tpu_soc_probe PRIVATE freetpu)
  target_include_directories(tpu_soc_probe PRIVATE
    ${FREETPU_ROOT}/docs/kernel-abi
  )
  target_compile_features(tpu_soc_probe PRIVATE cxx_std_17)
  target_compile_options(tpu_soc_probe PRIVATE ${FREETPU_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(tpu_soc_probe PRIVATE -fPIE)
    target_link_options(tpu_soc_probe PRIVATE -pie -static-libstdc++ -Wl,--as-needed)
  elseif (UNIX AND NOT APPLE AND FREETPU_INSTALL_SELFTEST)
    install(TARGETS tpu_soc_probe RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  if (NOT ANDROID)
    add_executable(freetpu_host_test tests/freetpu_host_test.cpp)
    target_link_libraries(freetpu_host_test PRIVATE freetpu)
    target_include_directories(freetpu_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(freetpu_host_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_host_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    enable_testing()
    add_test(NAME freetpu_host_test COMMAND freetpu_host_test)
    add_test(NAME tpu_soc_probe_mock COMMAND tpu_soc_probe --mock)

    add_executable(freetpu_adversarial_test tests/freetpu_adversarial_test.cpp)
    target_link_libraries(freetpu_adversarial_test PRIVATE freetpu)
    target_include_directories(freetpu_adversarial_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(freetpu_adversarial_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_adversarial_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_adversarial_test COMMAND freetpu_adversarial_test)

    add_executable(freetpu_quant_unpack_test tests/freetpu_quant_unpack_test.cpp)
    target_link_libraries(freetpu_quant_unpack_test PRIVATE freetpu)
    target_include_directories(freetpu_quant_unpack_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(freetpu_quant_unpack_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_quant_unpack_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_quant_unpack_test COMMAND freetpu_quant_unpack_test)

    add_executable(freetpu_pool_guards_test tests/freetpu_pool_guards_test.cpp)
    target_link_libraries(freetpu_pool_guards_test PRIVATE freetpu)
    target_include_directories(freetpu_pool_guards_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(freetpu_pool_guards_test PRIVATE cxx_std_17)
    target_compile_options(freetpu_pool_guards_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME freetpu_pool_guards_test COMMAND freetpu_pool_guards_test)

    add_executable(freetpu_kv_breakeven tests/freetpu_kv_breakeven.cpp)
    target_link_libraries(freetpu_kv_breakeven PRIVATE freetpu)
    target_include_directories(freetpu_kv_breakeven PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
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
install(FILES ${FREETPU_ROOT}/docs/kernel-abi/edgetpu_buenos_uapi.h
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
