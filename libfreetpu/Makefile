NDK_BIN     ?= /opt/homebrew/share/android-commandlinetools/ndk/26.1.10909125/toolchains/llvm/prebuilt/darwin-x86_64/bin
ANDROID_CC  ?= $(NDK_BIN)/aarch64-linux-android34-clang
ANDROID_CXX ?= $(NDK_BIN)/aarch64-linux-android34-clang++
ANDROID_AR  ?= $(NDK_BIN)/llvm-ar
READELF     ?= $(NDK_BIN)/llvm-readelf
NM          ?= $(NDK_BIN)/llvm-nm

HOST_CC  ?= clang
HOST_CXX ?= clang++
HOST_AR  ?= ar

THIS_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT     := $(abspath $(THIS_DIR)/..)

INCS := -I$(THIS_DIR)/include -I$(THIS_DIR)/include/freetpu -I$(THIS_DIR)/src -I$(THIS_DIR)/src/abi -I$(ROOT)/freetile/include
COMMON_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti -DFREETPU_WITH_FREETILE=1 -DFREETPU_FREETILE_DEFAULT_ON_VAL=0 $(INCS)
ANDROID_CXXFLAGS := $(COMMON_CXXFLAGS) -fPIE
ANDROID_LDFLAGS  := -pie -static-libstdc++ -Wl,--as-needed -lm
HOST_CXXFLAGS    := $(COMMON_CXXFLAGS)
HOST_LDFLAGS     := -lm -lpthread

SRCS := \
	$(THIS_DIR)/src/freetpu_sha256.cpp \
	$(THIS_DIR)/src/freetpu_dgc0.cpp \
	$(THIS_DIR)/src/freetpu_buffer_pool.cpp \
	$(THIS_DIR)/src/freetpu_worker_pool.cpp \
	$(THIS_DIR)/src/freetpu_target.cpp \
	$(THIS_DIR)/src/freetpu_device.cpp \
	$(THIS_DIR)/src/freetpu_graph.cpp \
	$(THIS_DIR)/src/freetpu_freetile_bridge.cpp \
	$(THIS_DIR)/src/freetpu_quant_unpack.cpp \
	$(THIS_DIR)/src/freetpu_gemm_emitter.cpp \
	$(THIS_DIR)/src/freetpu_gemm.cpp

FREETILE_SRCS := \
	$(ROOT)/freetile/src/tile_ir.cpp \
	$(ROOT)/freetile/src/buenos_emitter.cpp \
	$(ROOT)/freetile/src/buenos_splines.cpp \
	$(ROOT)/freetile/src/edgetpu_packets.cpp \
	$(ROOT)/freetile/src/edgetpu_gemm_packets.cpp \
	$(ROOT)/freetile/src/gemm_stream.cpp

HDRS := \
	$(THIS_DIR)/include/freetpu.h \
	$(THIS_DIR)/src/freetpu_internal.h \
	$(THIS_DIR)/src/freetpu_transport.h \
	$(THIS_DIR)/src/freetpu_quant_unpack.hpp \
	$(ROOT)/freetile/include/freetile/tile_ir.hpp \
	$(ROOT)/freetile/include/freetile/buenos_emitter.hpp \
	$(ROOT)/freetile/include/freetile/buenos_splines.hpp \
	$(ROOT)/freetile/include/freetile/edgetpu_packets.hpp \
	$(ROOT)/freetile/include/freetile/edgetpu_gemm_packets.hpp \
	$(ROOT)/freetile/include/freetile/gemm_stream.hpp \
	$(ROOT)/freetile/src/bit_codec.hpp \
	$(THIS_DIR)/src/abi/litebuf_vii_wire.h \
	$(THIS_DIR)/src/abi/malibu_hw_defs.h \
	$(THIS_DIR)/src/abi/gxp_laguna_uapi.h \
	$(THIS_DIR)/src/abi/gxp_malibu_uapi.h \
	$(THIS_DIR)/include/freetpu/edgetpu_buenos_uapi.h

HOST_DIR    := $(THIS_DIR)/build/host
ANDROID_DIR := $(THIS_DIR)/build/android-arm64

HOST_OBJS    := $(patsubst $(THIS_DIR)/src/%.cpp,$(HOST_DIR)/obj/%.o,$(SRCS)) \
                $(patsubst $(ROOT)/freetile/src/%.cpp,$(HOST_DIR)/obj/freetile_%.o,$(FREETILE_SRCS))
ANDROID_OBJS := $(patsubst $(THIS_DIR)/src/%.cpp,$(ANDROID_DIR)/obj/%.o,$(SRCS)) \
                $(patsubst $(ROOT)/freetile/src/%.cpp,$(ANDROID_DIR)/obj/freetile_%.o,$(FREETILE_SRCS))

HOST_LIB          := $(HOST_DIR)/libfreetpu.a
HOST_TEST         := $(HOST_DIR)/freetpu_host_test
QUANT_TEST        := $(HOST_DIR)/freetpu_quant_unpack_test
POOL_GUARDS_TEST  := $(HOST_DIR)/freetpu_pool_guards_test
RUNTIME_CONF_TEST := $(HOST_DIR)/freetpu_runtime_conformance_test
MALIBU_TEST       := $(HOST_DIR)/freetpu_malibu_test
MULTICORE_TEST    := $(HOST_DIR)/freetpu_malibu_multicore_test
ANDROID_LIB       := $(ANDROID_DIR)/libfreetpu.a
ANDROID_TEST      := $(ANDROID_DIR)/freetpu_selftest
ANDROID_TPU_PROBE := $(ANDROID_DIR)/tpu_soc_probe
ANDROID_GXP_PROBE := $(ANDROID_DIR)/gxp_malibu_probe

.PHONY: all host android test verify-header verify-header-host verify-android verify clean

all: host android

host: $(HOST_LIB) $(HOST_TEST) $(QUANT_TEST) $(POOL_GUARDS_TEST) $(RUNTIME_CONF_TEST) $(MALIBU_TEST) $(MULTICORE_TEST)

android: $(ANDROID_LIB) $(ANDROID_TEST) $(ANDROID_TPU_PROBE) $(ANDROID_GXP_PROBE)

$(HOST_DIR)/obj/%.o: $(THIS_DIR)/src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) -c $< -o $@

$(HOST_DIR)/obj/freetile_%.o: $(ROOT)/freetile/src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) -c $< -o $@

$(HOST_LIB): $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(HOST_AR) rcs $@ $(HOST_OBJS)

$(HOST_TEST): $(THIS_DIR)/tests/freetpu_host_test.cpp $(HOST_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< $(HOST_LIB) -o $@ $(HOST_LDFLAGS)

$(QUANT_TEST): $(THIS_DIR)/tests/freetpu_quant_unpack_test.cpp $(HOST_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< $(HOST_LIB) -o $@ $(HOST_LDFLAGS)

$(POOL_GUARDS_TEST): $(THIS_DIR)/tests/freetpu_pool_guards_test.cpp $(HOST_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< $(HOST_LIB) -o $@ $(HOST_LDFLAGS)

$(RUNTIME_CONF_TEST): $(THIS_DIR)/tests/freetpu_runtime_conformance_test.cpp $(HOST_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< $(HOST_LIB) -o $@ $(HOST_LDFLAGS)

$(MALIBU_TEST): $(THIS_DIR)/tests/freetpu_malibu_test.cpp $(HOST_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< $(HOST_LIB) -o $@ $(HOST_LDFLAGS)

$(MULTICORE_TEST): $(THIS_DIR)/tests/freetpu_malibu_multicore_test.cpp $(THIS_DIR)/tests/malibu_stream_model.hpp $(HOST_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< $(HOST_LIB) -o $@ $(HOST_LDFLAGS)

$(ANDROID_DIR)/obj/%.o: $(THIS_DIR)/src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) -c $< -o $@

$(ANDROID_DIR)/obj/freetile_%.o: $(ROOT)/freetile/src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) -c $< -o $@

$(ANDROID_LIB): $(ANDROID_OBJS)
	@mkdir -p $(dir $@)
	$(ANDROID_AR) rcs $@ $(ANDROID_OBJS)

$(ANDROID_TEST): $(THIS_DIR)/tests/freetpu_selftest.cpp $(ANDROID_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) $< $(ANDROID_LIB) -o $@ $(ANDROID_LDFLAGS)

$(ANDROID_TPU_PROBE): $(THIS_DIR)/tests/tpu_soc_probe.cpp $(ANDROID_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) $< $(ANDROID_LIB) -o $@ $(ANDROID_LDFLAGS)

$(ANDROID_GXP_PROBE): $(THIS_DIR)/tests/gxp_malibu_probe.cpp $(ANDROID_LIB) $(HDRS)
	@mkdir -p $(dir $@)
	$(ANDROID_CXX) $(ANDROID_CXXFLAGS) $< $(ANDROID_LIB) -o $@ $(ANDROID_LDFLAGS)

test: $(HOST_TEST) $(QUANT_TEST) $(POOL_GUARDS_TEST) $(RUNTIME_CONF_TEST) $(MALIBU_TEST) $(MULTICORE_TEST)
	$(HOST_TEST)
	$(QUANT_TEST)
	$(POOL_GUARDS_TEST)
	$(RUNTIME_CONF_TEST)
	$(MALIBU_TEST)
	$(MULTICORE_TEST)

verify-header-host: $(THIS_DIR)/include/freetpu.h
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror $<
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror $<

verify-header: $(THIS_DIR)/include/freetpu.h verify-header-host
	$(ANDROID_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror $<
	$(ANDROID_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror $<
	$(ANDROID_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/src/abi $(THIS_DIR)/src/abi/gxp_malibu_uapi.h
	$(ANDROID_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -I$(THIS_DIR)/src/abi $(THIS_DIR)/src/abi/gxp_malibu_uapi.h

verify-android: $(ANDROID_TEST) $(ANDROID_TPU_PROBE) $(ANDROID_GXP_PROBE) $(ANDROID_LIB)
	for bin in $(ANDROID_TEST) $(ANDROID_TPU_PROBE) $(ANDROID_GXP_PROBE); do \
		file "$$bin"; \
		$(READELF) -d "$$bin"; \
		! $(READELF) -d "$$bin" | grep -iE 'lib(log|tachyon|edgetpu|darwinn|gxp|tflite|tensorflow)|/vendor/'; \
		! $(NM) -u "$$bin" | grep -E '\bdlopen\b|\bdlsym\b|\bdlclose\b|\bdlerror\b'; \
	done

verify: verify-header test verify-android

clean:
	rm -rf $(THIS_DIR)/build
