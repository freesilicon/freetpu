cmake_minimum_required(VERSION 3.18)
project(freetpu VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(FREETPU_BUILD_TESTS "Build libfreetpu self-test / host unit test binaries" ON)
option(FREETPU_INSTALL_SELFTEST "Install openbuenos_selftest and tpu_soc_probe utilities" ON)
option(FREETPU_WERROR "Treat compiler warnings as errors" ON)
option(FREETPU_ENABLE_FREETILE "Wire clean-room FreeTile BUENOS_A0 VLIW/DGC0 emitter into libfreetpu" ON)
option(FREETPU_FREETILE_DEFAULT_ON "Default OPENBUENOS_FREETILE to enabled unless overridden by env" OFF)

set(FREETPU_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(FREETPU_COMPILE_FLAGS -Wall -Wextra -Wpedantic -fno-exceptions -fno-rtti)
if (FREETPU_WERROR)
  list(APPEND FREETPU_COMPILE_FLAGS -Werror)
endif()

set(FREETPU_SOURCES
  src/ob_sha256.cpp
  src/ob_dgc0.cpp
  src/ob_buffer_pool.cpp
  src/ob_worker_pool.cpp
  src/ob_device.cpp
  src/ob_graph.cpp
  src/ob_freetile_bridge.cpp
  src/ob_quant_unpack.cpp
  src/ob_gemm_emitter.cpp
  src/ob_gemm.cpp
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
  target_compile_definitions(freetpu PRIVATE OPENBUENOS_WITH_FREETILE=1)
  if (FREETPU_FREETILE_DEFAULT_ON)
    target_compile_definitions(freetpu PRIVATE OPENBUENOS_FREETILE_DEFAULT_ON_VAL=1)
  else()
    target_compile_definitions(freetpu PRIVATE OPENBUENOS_FREETILE_DEFAULT_ON_VAL=0)
  endif()
  if (TARGET freetile)
    target_link_libraries(freetpu PRIVATE $<BUILD_INTERFACE:freetile>)
  endif()
else()
  target_compile_definitions(freetpu PRIVATE OPENBUENOS_WITH_FREETILE=0 OPENBUENOS_FREETILE_DEFAULT_ON_VAL=0)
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
  add_executable(openbuenos_selftest tests/openbuenos_selftest.cpp)
  target_link_libraries(openbuenos_selftest PRIVATE freetpu)
  target_include_directories(openbuenos_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${FREETPU_ROOT}/docs/baremetal-vii
    ${FREETPU_ROOT}/docs/kernel-abi
  )
  target_compile_features(openbuenos_selftest PRIVATE cxx_std_17)
  target_compile_options(openbuenos_selftest PRIVATE ${FREETPU_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(openbuenos_selftest PRIVATE -fPIE)
    target_link_options(openbuenos_selftest PRIVATE -pie -static-libstdc++ -Wl,--as-needed)
  elseif (UNIX AND NOT APPLE AND FREETPU_INSTALL_SELFTEST)
    install(TARGETS openbuenos_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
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
    add_executable(openbuenos_host_test tests/openbuenos_host_test.cpp)
    target_link_libraries(openbuenos_host_test PRIVATE freetpu)
    target_include_directories(openbuenos_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(openbuenos_host_test PRIVATE cxx_std_17)
    target_compile_options(openbuenos_host_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    enable_testing()
    add_test(NAME openbuenos_host_test COMMAND openbuenos_host_test)
    add_test(NAME tpu_soc_probe_mock COMMAND tpu_soc_probe --mock)

    add_executable(openbuenos_adversarial_test tests/openbuenos_adversarial_test.cpp)
    target_link_libraries(openbuenos_adversarial_test PRIVATE freetpu)
    target_include_directories(openbuenos_adversarial_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(openbuenos_adversarial_test PRIVATE cxx_std_17)
    target_compile_options(openbuenos_adversarial_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME openbuenos_adversarial_test COMMAND openbuenos_adversarial_test)

    add_executable(ob_quant_unpack_test tests/ob_quant_unpack_test.cpp)
    target_link_libraries(ob_quant_unpack_test PRIVATE freetpu)
    target_include_directories(ob_quant_unpack_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(ob_quant_unpack_test PRIVATE cxx_std_17)
    target_compile_options(ob_quant_unpack_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME ob_quant_unpack_test COMMAND ob_quant_unpack_test)

    add_executable(openbuenos_pool_guards_test tests/openbuenos_pool_guards_test.cpp)
    target_link_libraries(openbuenos_pool_guards_test PRIVATE freetpu)
    target_include_directories(openbuenos_pool_guards_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${FREETPU_ROOT}/docs/baremetal-vii
      ${FREETPU_ROOT}/docs/kernel-abi
    )
    target_compile_features(openbuenos_pool_guards_test PRIVATE cxx_std_17)
    target_compile_options(openbuenos_pool_guards_test PRIVATE ${FREETPU_COMPILE_FLAGS})
    add_test(NAME openbuenos_pool_guards_test COMMAND openbuenos_pool_guards_test)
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
