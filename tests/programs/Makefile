all: build/vary build/stress build/timing/libcuda.so.1
include ../../demo/common/build.mk
$(eval $(call program,vary,vary.c,vary.ptx))
$(eval $(call program,stress,stress.c,stress.ptx))

build/timing/libcuda.so.1: timing.c
	@mkdir -p $(@D)
	$(CC) -O2 -Wall -Wextra -shared -fPIC -isystem $(CUDA_INCLUDE) $< -o $@ -ldl

# vary.ptx is written by hand. stress.ptx is committed, so only a change to its source needs clang.
.PHONY: all ptx
ptx:
	$(CLANG) $(PTXFLAGS) -S -x c stress_kernels.c -o stress.ptx
