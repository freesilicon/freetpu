HOST_CC  ?= clang
HOST_CXX ?= clang++
HOST_AR  ?= ar

THIS_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT     := $(abspath $(THIS_DIR)/..)
FREETPU_DIR   := $(ROOT)/libfreetpu
FREETPU_LIB   := $(FREETPU_DIR)/build/host/libfreetpu.a

BUILD_DIR    := $(THIS_DIR)/build/host
ROOT_BIN_DIR := $(ROOT)/build

INCS := -I$(THIS_DIR)/include
FREETPU_INCS := \
	-I$(FREETPU_DIR)/include \
	-I$(FREETPU_DIR)/src \
	-I$(ROOT)/libfreetpu/src/abi \
	-I$(ROOT)/libfreetpu/include/freetpu

CXXFLAGS_BASE  := -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror $(INCS)
CXXFLAGS_NOEXC := $(CXXFLAGS_BASE) -fno-exceptions -fno-rtti
LDFLAGS        := -lm -lpthread

CORE_SRCS := \
	$(THIS_DIR)/src/tile_ir.cpp \
	$(THIS_DIR)/src/select_tree_lut.cpp \
	$(THIS_DIR)/src/mosaic_emitter.cpp \
	$(THIS_DIR)/src/buenos_emitter.cpp \
	$(THIS_DIR)/src/buenos_splines.cpp \
	$(THIS_DIR)/src/flash_attn_planner.cpp \
	$(THIS_DIR)/src/malibu_profile.cpp \
	$(THIS_DIR)/src/edgetpu_packets.cpp \
	$(THIS_DIR)/src/edgetpu_gemm_packets.cpp \
	$(THIS_DIR)/src/gemm_stream.cpp

CORE_HDRS := \
	$(THIS_DIR)/include/freetile/tile_ir.hpp \
	$(THIS_DIR)/include/freetile/select_tree_lut.hpp \
	$(THIS_DIR)/include/freetile/mosaic_emitter.hpp \
	$(THIS_DIR)/include/freetile/buenos_emitter.hpp \
	$(THIS_DIR)/include/freetile/buenos_splines.hpp \
	$(THIS_DIR)/include/freetile/flash_attn_planner.hpp \
	$(THIS_DIR)/include/freetile/malibu_profile.hpp \
	$(THIS_DIR)/include/freetile/edgetpu_packets.hpp \
	$(THIS_DIR)/include/freetile/edgetpu_gemm_packets.hpp \
	$(THIS_DIR)/include/freetile/gemm_stream.hpp \
	$(THIS_DIR)/src/bit_codec.hpp

TWIN_HDR := $(THIS_DIR)/include/freetile/twin.h
TWIN_SRC := $(THIS_DIR)/src/twin.cpp

CORE_OBJS := $(patsubst $(THIS_DIR)/src/%.cpp,$(BUILD_DIR)/obj/%.o,$(CORE_SRCS))
TWIN_OBJ  := $(BUILD_DIR)/obj/twin.o

FREETILE_LIB      := $(BUILD_DIR)/libfreetile.a
FREETILE_TWIN_LIB := $(BUILD_DIR)/libfreetile_twin.a

TWIN_CLI          := $(BUILD_DIR)/freetile-twin
ROOT_TWIN_CLI     := $(ROOT_BIN_DIR)/freetile-twin

TEST_FREETILE     := $(BUILD_DIR)/test_freetile
TEST_SPLINES      := $(BUILD_DIR)/test_splines_and_flash_attn
TEST_PARITY       := $(BUILD_DIR)/test_buenos_parity
TEST_TWIN         := $(BUILD_DIR)/test_freetile_twin
TEST_SELECT_TREE  := $(BUILD_DIR)/test_select_tree_lut
TEST_PACKETS      := $(BUILD_DIR)/test_edgetpu_packets
TEST_GEMM         := $(BUILD_DIR)/test_edgetpu_gemm

.PHONY: all host twin test verify-header clean freetpu-host

all: host

host: $(FREETILE_LIB) $(FREETILE_TWIN_LIB) $(TWIN_CLI) $(ROOT_TWIN_CLI) \
      $(TEST_FREETILE) $(TEST_SPLINES) $(TEST_PARITY) $(TEST_TWIN) $(TEST_SELECT_TREE) $(TEST_PACKETS) $(TEST_GEMM)

twin: $(TWIN_CLI) $(ROOT_TWIN_CLI)

freetpu-host:
	$(MAKE) -C $(FREETPU_DIR) host

$(FREETPU_LIB): freetpu-host

$(BUILD_DIR)/obj/%.o: $(THIS_DIR)/src/%.cpp $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_BASE) -c $< -o $@

$(TWIN_OBJ): $(TWIN_SRC) $(TWIN_HDR) $(CORE_HDRS) $(FREETPU_LIB)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_NOEXC) $(FREETPU_INCS) -c $< -o $@

$(FREETILE_LIB): $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(HOST_AR) rcs $@ $(CORE_OBJS)

$(FREETILE_TWIN_LIB): $(TWIN_OBJ)
	@mkdir -p $(dir $@)
	$(HOST_AR) rcs $@ $(TWIN_OBJ)

$(TWIN_CLI): $(THIS_DIR)/tools/freetile_twin_cli.cpp $(TWIN_HDR) $(FREETILE_TWIN_LIB) $(FREETILE_LIB) $(FREETPU_LIB)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_NOEXC) $< $(FREETILE_TWIN_LIB) $(FREETILE_LIB) $(FREETPU_LIB) -o $@ $(LDFLAGS)

$(ROOT_TWIN_CLI): $(TWIN_CLI)
	@mkdir -p $(dir $@)
	cp -f $(TWIN_CLI) $(ROOT_TWIN_CLI)
	chmod +x $(ROOT_TWIN_CLI)

$(TEST_FREETILE): $(THIS_DIR)/tests/test_freetile.cpp $(FREETILE_LIB) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_BASE) $< $(FREETILE_LIB) -o $@ $(LDFLAGS)

$(TEST_SPLINES): $(THIS_DIR)/tests/test_splines_and_flash_attn.cpp $(FREETILE_LIB) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_NOEXC) $< $(FREETILE_LIB) -o $@ $(LDFLAGS)

$(TEST_PARITY): $(THIS_DIR)/tests/test_buenos_parity.cpp $(FREETILE_LIB) $(FREETPU_LIB) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_BASE) $(FREETPU_INCS) $< $(FREETILE_LIB) $(FREETPU_LIB) -o $@ $(LDFLAGS)

$(TEST_TWIN): $(THIS_DIR)/tests/test_freetile_twin.cpp $(TWIN_HDR) $(FREETILE_TWIN_LIB) $(FREETILE_LIB) $(FREETPU_LIB)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_NOEXC) $< $(FREETILE_TWIN_LIB) $(FREETILE_LIB) $(FREETPU_LIB) -o $@ $(LDFLAGS)

$(TEST_SELECT_TREE): $(THIS_DIR)/tests/test_select_tree_lut.cpp $(FREETILE_LIB) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_BASE) $< $(FREETILE_LIB) -o $@ $(LDFLAGS)

$(TEST_PACKETS): $(THIS_DIR)/tests/test_edgetpu_packets.cpp $(FREETILE_LIB) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_NOEXC) $< $(FREETILE_LIB) -o $@ $(LDFLAGS)

$(TEST_GEMM): $(THIS_DIR)/tests/test_edgetpu_gemm.cpp $(FREETILE_LIB) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(HOST_CXX) $(CXXFLAGS_NOEXC) $< $(FREETILE_LIB) -o $@ $(LDFLAGS)

verify-header: $(TWIN_HDR)
	$(HOST_CC) -x c -std=c11 -fsyntax-only -Wall -Wextra -Wpedantic -Werror $<
	$(HOST_CXX) -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Wpedantic -Werror $<

test: verify-header $(TEST_FREETILE) $(TEST_SPLINES) $(TEST_PARITY) $(TEST_TWIN) $(TEST_SELECT_TREE) $(TEST_PACKETS) $(TEST_GEMM) $(ROOT_TWIN_CLI)
	$(TEST_FREETILE)
	$(TEST_SPLINES)
	$(TEST_PARITY)
	$(TEST_TWIN)
	$(TEST_SELECT_TREE)
	$(TEST_PACKETS)
	$(TEST_GEMM)

clean:
	rm -rf $(THIS_DIR)/build $(ROOT_TWIN_CLI)
