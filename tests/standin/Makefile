# Builds the CPU stand-in as build/libcuda.so.1. The CUDA header is needed, the SDK and a GPU are not.
CUDA_INCLUDE ?= /usr/local/cuda/include
all: build/libcuda.so.1 build/libnvidia-ml.so.1 build/ptx2c.py
build/libcuda.so.1: driver.c
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra -fvisibility=hidden -shared -fPIC -isystem $(CUDA_INCLUDE) $< -o $@ -ldl -lpthread
build/libnvidia-ml.so.1: build/libcuda.so.1
	ln -sf libcuda.so.1 $@
build/ptx2c.py: ptx2c.py
	@mkdir -p build
	rm -f build/*.so && cp $< $@
clean:
	rm -rf build
.PHONY: all clean
