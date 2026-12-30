# Shared by the demo and test programs. Set CUDA_INCLUDE to the folder of a CUDA 12.x cuda.h.
COMMON := $(dir $(lastword $(MAKEFILE_LIST)))
CUDA_INCLUDE ?= /usr/local/cuda/include
CLANG ?= clang
CFLAGS ?= -O2 -g
# No fused operations on the host, so that every compiler gives the same numbers.
BASE_CFLAGS := -std=gnu11 -Wall -Wextra -ffp-contract=off -I$(COMMON) -isystem $(CUDA_INCLUDE)
PTXFLAGS := --target=nvptx64-nvidia-cuda -march=sm_60 -nogpulib -O3 -ffp-contract=off -fno-unroll-loops -Wall -Wextra

# An empty library with only the calls Regraft supports. Linking against it needs no driver, and
# fails if a program uses any other call.
build/stub/libcuda.so.1: $(COMMON)cuda_calls.txt
	@mkdir -p $(@D)
	sed 's/.*/void &(void) {}/' $< | $(CC) -shared -fPIC -Wl,-soname,libcuda.so.1 -x c - -o $@

# $(call program,NAME,SOURCES,PTX)
define program
build/$(1): $(2) $(3) $(COMMON)gpu.h $(COMMON)embed.S build/stub/libcuda.so.1
	$$(CC) $$(CFLAGS) $$(BASE_CFLAGS) -DPTX_FILE='"$(3)"' $(2) $(COMMON)embed.S build/stub/libcuda.so.1 -o $$@
endef

.PHONY: clean
clean:
	rm -rf build
