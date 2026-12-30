# Demo programs

Programs here call only the CUDA functions exported in `shim/src/lib.rs`, are compiled with a **CUDA 12.x header**, and load their kernels as PTX text.

- At most 5 million parameters and 24 to 40 MB of GPU memory.
- No single kernel may run longer than 2 s (`PROTOCOL.md` section 6).
- Kernels must give the same answer every run. The one that varies on purpose belongs in `tests/`.
- No `.global` variables, `malloc` or `printf` in kernels (`PROTOCOL.md` section 3).
