ifeq ($(origin CC),default)
CC := clang
endif
ifeq ($(origin CXX),default)
CXX := clang++
endif
ifeq ($(origin AR),default)
ifeq ($(shell uname -s),Darwin)
AR := /usr/bin/ar
else
AR := ar
endif
endif

CFLAGS ?= -O2
CXXFLAGS ?= -O2

C11_FLAGS := -std=c11 -Wall -Wextra -Werror -Wpedantic -Iinclude $(CFLAGS)
CXX17_FLAGS := -std=c++17 -Wall -Wextra -Werror -Wpedantic -Iinclude $(CXXFLAGS)
CXX17_NOEXC_FLAGS := -std=c++17 -fno-exceptions -Wall -Wextra -Werror -Wpedantic -Iinclude $(CXXFLAGS)

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj
LIB := $(BUILD_DIR)/libfreetpu_aot_guard.a
TEST_BIN := $(BUILD_DIR)/test_aot_guard
SMOKE_NOEXC_BIN := $(BUILD_DIR)/smoke_no_exceptions

C_SRCS := src/sha256.c src/aot_cache_guard.c src/sram_partitioner.c
C_OBJS := $(OBJ_DIR)/sha256.o $(OBJ_DIR)/aot_cache_guard.o $(OBJ_DIR)/sram_partitioner.o

.PHONY: all test smoke-no-exceptions clean

all: $(LIB) $(TEST_BIN) $(SMOKE_NOEXC_BIN)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/sha256.o: src/sha256.c include/freetpu/aot_cache_guard.h | $(OBJ_DIR)
	$(CC) $(C11_FLAGS) -c src/sha256.c -o $@

$(OBJ_DIR)/aot_cache_guard.o: src/aot_cache_guard.c include/freetpu/aot_cache_guard.h | $(OBJ_DIR)
	$(CC) $(C11_FLAGS) -c src/aot_cache_guard.c -o $@

$(OBJ_DIR)/sram_partitioner.o: src/sram_partitioner.c include/freetpu/sram_partitioner.h | $(OBJ_DIR)
	$(CC) $(C11_FLAGS) -c src/sram_partitioner.c -o $@

$(LIB): $(C_OBJS)
	$(AR) rcs $@ $(C_OBJS)

$(TEST_BIN): tests/test_aot_guard.cpp $(LIB) include/freetpu/aot_guard.hpp include/freetpu/aot_cache_guard.h include/freetpu/sram_partitioner.h
	$(CXX) $(CXX17_FLAGS) tests/test_aot_guard.cpp $(LIB) -o $@

$(SMOKE_NOEXC_BIN): $(LIB) include/freetpu/aot_guard.hpp include/freetpu/aot_cache_guard.h include/freetpu/sram_partitioner.h
	printf '%s\n' \
		'#include "freetpu/aot_guard.hpp"' \
		'#include <cstdint>' \
		'#include <vector>' \
		'int main() {' \
		'    std::vector<uint8_t> g{1, 2, 3}, w{4, 5, 6};' \
		'    freetpu::CompileOptions opts{2U, 100, 1U, "smoke"};' \
		'    auto k = freetpu::AotCacheGuard::compute_key_from_buffers(g, w, "edgetpu-compiler-1.0", "tensor-g6-v1", opts);' \
		'    freetpu::SramPartitioner p(FTPU_DEFAULT_SRAM_BUDGET_BYTES, true);' \
		'    auto plan = p.partition(freetpu::Span<const freetpu::OpSpec>{});' \
		'    return (k.ok() && plan.ok()) ? 0 : 1;' \
		'}' \
		| $(CXX) $(CXX17_NOEXC_FLAGS) -x c++ - -x none $(LIB) -o $@

smoke-no-exceptions: $(SMOKE_NOEXC_BIN)
	./$(SMOKE_NOEXC_BIN)

test: $(TEST_BIN) smoke-no-exceptions
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
