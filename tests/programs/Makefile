all: build/vary build/stress
include ../../demo/common/build.mk
$(eval $(call program,vary,vary.c,vary.ptx))
$(eval $(call program,stress,stress.c,stress.ptx))

# vary.ptx is written by hand. stress.ptx is committed, so only a change to its source needs clang.
.PHONY: all ptx
ptx:
	$(CLANG) $(PTXFLAGS) -S -x c stress_kernels.c -o stress.ptx
