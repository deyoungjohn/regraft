all: build/transformer
include ../common/build.mk
$(eval $(call program,transformer,transformer.c,kernels.ptx))

# kernels.ptx is committed, so only a change to kernels.c needs clang (18 was used).
.PHONY: all ptx
ptx:
	$(CLANG) $(PTXFLAGS) -S -x c kernels.c -o kernels.ptx
