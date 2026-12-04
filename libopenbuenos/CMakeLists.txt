cmake_minimum_required(VERSION 3.18)
project(openbuenos VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(OPENBUENOS_BUILD_TESTS "Build libopenbuenos self-test / host unit test binaries" ON)
option(OPENBUENOS_INSTALL_SELFTEST "Install openbuenos_selftest utility" ON)
option(OPENBUENOS_WERROR "Treat compiler warnings as errors" ON)
option(OPENBUENOS_ENABLE_FREETILE "Wire clean-room FreeTile BUENOS_A0 VLIW/DGC0 emitter into libopenbuenos" ON)
option(OPENBUENOS_FREETILE_DEFAULT_ON "Default OPENBUENOS_FREETILE to enabled unless overridden by env" OFF)

set(OPENBUENOS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(OPENBUENOS_COMPILE_FLAGS -Wall -Wextra -Wpedantic -fno-exceptions -fno-rtti)
if (OPENBUENOS_WERROR)
  list(APPEND OPENBUENOS_COMPILE_FLAGS -Werror)
endif()

set(OPENBUENOS_SOURCES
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

set(_ob_use_freetile OFF)
if (OPENBUENOS_ENABLE_FREETILE AND EXISTS "${OPENBUENOS_ROOT}/freetile/include/freetile/buenos_emitter.hpp")
  set(_ob_use_freetile ON)
  if (NOT TARGET freetile)
    list(APPEND OPENBUENOS_SOURCES
      ${OPENBUENOS_ROOT}/freetile/src/tile_ir.cpp
      ${OPENBUENOS_ROOT}/freetile/src/buenos_emitter.cpp
    )
  endif()
endif()

add_library(openbuenos_obj OBJECT ${OPENBUENOS_SOURCES})
set_target_properties(openbuenos_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(openbuenos_obj PUBLIC cxx_std_17)
target_compile_options(openbuenos_obj PRIVATE ${OPENBUENOS_COMPILE_FLAGS})

if (_ob_use_freetile)
  target_compile_definitions(openbuenos_obj PRIVATE OPENBUENOS_WITH_FREETILE=1)
  if (OPENBUENOS_FREETILE_DEFAULT_ON)
    target_compile_definitions(openbuenos_obj PRIVATE OPENBUENOS_FREETILE_DEFAULT_ON_VAL=1)
  else()
    target_compile_definitions(openbuenos_obj PRIVATE OPENBUENOS_FREETILE_DEFAULT_ON_VAL=0)
  endif()
  if (TARGET freetile)
    target_link_libraries(openbuenos_obj PRIVATE $<BUILD_INTERFACE:freetile>)
  endif()
else()
  target_compile_definitions(openbuenos_obj PRIVATE OPENBUENOS_WITH_FREETILE=0 OPENBUENOS_FREETILE_DEFAULT_ON_VAL=0)
endif()

target_include_directories(openbuenos_obj
  PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${OPENBUENOS_ROOT}/freetile/include>
    $<BUILD_INTERFACE:${OPENBUENOS_ROOT}/docs/baremetal-vii>
    $<BUILD_INTERFACE:${OPENBUENOS_ROOT}/docs/kernel-abi>
)

add_library(openbuenos STATIC $<TARGET_OBJECTS:openbuenos_obj>)
add_library(openbuenos::openbuenos ALIAS openbuenos)

add_library(freetpu STATIC $<TARGET_OBJECTS:openbuenos_obj>)
add_library(freetpu::freetpu ALIAS freetpu)

foreach(_ob_target IN ITEMS openbuenos freetpu)
  set_target_properties(${_ob_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(${_ob_target} PUBLIC cxx_std_17)
  if (_ob_use_freetile AND TARGET freetile)
    target_link_libraries(${_ob_target} PRIVATE $<BUILD_INTERFACE:freetile>)
  endif()
  target_include_directories(${_ob_target}
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  if (UNIX AND NOT APPLE)
    target_link_libraries(${_ob_target} PUBLIC m)
    if (NOT ANDROID)
      find_package(Threads REQUIRED)
      target_link_libraries(${_ob_target} PUBLIC Threads::Threads)
    endif()
  elseif (APPLE)
    target_link_libraries(${_ob_target} PUBLIC m)
  endif()
endforeach()

if (OPENBUENOS_BUILD_TESTS)
  add_executable(openbuenos_selftest tests/openbuenos_selftest.cpp)
  target_link_libraries(openbuenos_selftest PRIVATE openbuenos)
  target_include_directories(openbuenos_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OPENBUENOS_ROOT}/docs/baremetal-vii
    ${OPENBUENOS_ROOT}/docs/kernel-abi
  )
  target_compile_features(openbuenos_selftest PRIVATE cxx_std_17)
  target_compile_options(openbuenos_selftest PRIVATE ${OPENBUENOS_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(openbuenos_selftest PRIVATE -fPIE)
    target_link_options(openbuenos_selftest PRIVATE -pie -static-libstdc++ -Wl,--as-needed)
  elseif (UNIX AND NOT APPLE AND OPENBUENOS_INSTALL_SELFTEST)
    install(TARGETS openbuenos_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  add_executable(tpu_soc_probe tests/tpu_soc_probe.cpp)
  target_link_libraries(tpu_soc_probe PRIVATE openbuenos)
  target_include_directories(tpu_soc_probe PRIVATE
    ${OPENBUENOS_ROOT}/docs/kernel-abi
  )
  target_compile_features(tpu_soc_probe PRIVATE cxx_std_17)
  target_compile_options(tpu_soc_probe PRIVATE ${OPENBUENOS_COMPILE_FLAGS})
  if (ANDROID)
    target_compile_options(tpu_soc_probe PRIVATE -fPIE)
    target_link_options(tpu_soc_probe PRIVATE -pie -static-libstdc++ -Wl,--as-needed)
  elseif (UNIX AND NOT APPLE AND OPENBUENOS_INSTALL_SELFTEST)
    install(TARGETS tpu_soc_probe RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  if (NOT ANDROID)
    add_executable(openbuenos_host_test tests/openbuenos_host_test.cpp)
    target_link_libraries(openbuenos_host_test PRIVATE openbuenos)
    target_include_directories(openbuenos_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OPENBUENOS_ROOT}/docs/baremetal-vii
      ${OPENBUENOS_ROOT}/docs/kernel-abi
    )
    target_compile_features(openbuenos_host_test PRIVATE cxx_std_17)
    target_compile_options(openbuenos_host_test PRIVATE ${OPENBUENOS_COMPILE_FLAGS})
    enable_testing()
    add_test(NAME openbuenos_host_test COMMAND openbuenos_host_test)
    add_test(NAME tpu_soc_probe_mock COMMAND tpu_soc_probe --mock)

    add_executable(openbuenos_adversarial_test tests/openbuenos_adversarial_test.cpp)
    target_link_libraries(openbuenos_adversarial_test PRIVATE openbuenos)
    target_include_directories(openbuenos_adversarial_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OPENBUENOS_ROOT}/docs/baremetal-vii
      ${OPENBUENOS_ROOT}/docs/kernel-abi
    )
    target_compile_features(openbuenos_adversarial_test PRIVATE cxx_std_17)
    target_compile_options(openbuenos_adversarial_test PRIVATE ${OPENBUENOS_COMPILE_FLAGS})
    add_test(NAME openbuenos_adversarial_test COMMAND openbuenos_adversarial_test)

    add_executable(ob_quant_unpack_test tests/ob_quant_unpack_test.cpp)
    target_link_libraries(ob_quant_unpack_test PRIVATE openbuenos)
    target_include_directories(ob_quant_unpack_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OPENBUENOS_ROOT}/docs/baremetal-vii
      ${OPENBUENOS_ROOT}/docs/kernel-abi
    )
    target_compile_features(ob_quant_unpack_test PRIVATE cxx_std_17)
    target_compile_options(ob_quant_unpack_test PRIVATE ${OPENBUENOS_COMPILE_FLAGS})
    add_test(NAME ob_quant_unpack_test COMMAND ob_quant_unpack_test)

    add_executable(openbuenos_pool_guards_test tests/openbuenos_pool_guards_test.cpp)
    target_link_libraries(openbuenos_pool_guards_test PRIVATE openbuenos)
    target_include_directories(openbuenos_pool_guards_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OPENBUENOS_ROOT}/docs/baremetal-vii
      ${OPENBUENOS_ROOT}/docs/kernel-abi
    )
    target_compile_features(openbuenos_pool_guards_test PRIVATE cxx_std_17)
    target_compile_options(openbuenos_pool_guards_test PRIVATE ${OPENBUENOS_COMPILE_FLAGS})
    add_test(NAME openbuenos_pool_guards_test COMMAND openbuenos_pool_guards_test)
  endif()
endif()

install(TARGETS openbuenos
  EXPORT openbuenosTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(TARGETS freetpu
  EXPORT freetpuTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/openbuenos.h include/freetpu.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES ${OPENBUENOS_ROOT}/docs/kernel-abi/edgetpu_buenos_uapi.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/freetpu
)
install(EXPORT openbuenosTargets
  FILE openbuenosTargets.cmake
  NAMESPACE openbuenos::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/openbuenos
)
install(EXPORT freetpuTargets
  FILE freetpuTargets.cmake
  NAMESPACE freetpu::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freetpu
)
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/openbuenosConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/openbuenosConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/openbuenos
)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/openbuenosConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/openbuenosConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/openbuenosConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/openbuenos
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
