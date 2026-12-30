# Demo programs

Programs here call only the CUDA functions exported in `shim/src/lib.rs`, are compiled with a **CUDA 12.x header**, and load their kernels as PTX text.

- At most 5 million parameters and 24 to 40 MB of GPU memory.
- No single kernel may run longer than 2 s (`PROTOCOL.md` section 6).
- Kernels must give the same answer every run. The one that varies on purpose belongs in `tests/`.
- No `.global` variables, `malloc` or `printf` in kernels (`PROTOCOL.md` section 3).

## Transformer

`transformer/` trains a small character model on sums such as `37+48=85`, prints the loss, and writes the final weights as raw 32-bit floats.

```
cd transformer
make CUDA_INCLUDE=/folder/with/cuda.h
./build/transformer --out weights.bin --steps 1000
```

Building needs a C compiler and `cuda.h` from CUDA 12.x, but no SDK, driver or GPU. The header is in NVIDIA's `nvidia-cuda-runtime-cu12` package on PyPI. Which library the program uses is decided when it starts: NVIDIA's, or Regraft's if `LD_LIBRARY_PATH` names a folder where it is installed as `libcuda.so.1`.

`./check_repeat.sh` trains twice and compares the weights byte for byte. Run it with NVIDIA's own driver before testing Regraft.

| Option | Default | |
| --- | --- | --- |
| `--out FILE` | | Where the final weights go. Required |
| `--steps N`, `--log-every N`, `--seed N` | 1000, 10, 1 | The loss is read from the GPU only when it is printed |
| `--layers`, `--width`, `--heads`, `--context`, `--batch` | 4, 160, 5, 64, 6 | 1.26 million parameters, 37.6 MB of GPU memory |
| `--data FILE` | Generated sums | Train on this text instead, as 7-bit characters |
| `--times FILE` | | One line for each printed loss: step, steps since the last line, milliseconds |

**Why the bytes repeat.** Each output number is computed by one thread in a fixed order, with no atomics. The kernels use only operations that IEEE 754 rounds in one way (`+ * / fma sqrt`), and build `exp` and `log` from those.

**Kernels** are written in C in `kernels.c`. `kernels.ptx` is made from it with plain clang (`make ptx`) and is committed, so building the demo does not need clang.

**Call list.** The build links against an empty library made from `common/cuda_calls.txt`, which holds only the calls Regraft supports. A program that uses any other call does not link.

## Second program: patched tinygrad

`tinygrad/train` trains a small convolutional network on noisy pictures of digits, which it draws itself from a fixed seed. It prints the loss and writes the final weights, like the transformer.

The network runs on [tinygrad](https://github.com/tinygrad/tinygrad) 0.10.0, a machine learning framework that we did not write. It is under the [MIT licence](https://github.com/tinygrad/tinygrad/blob/master/LICENSE).

**It is not unmodified tinygrad.** `setup.sh` installs exactly version 0.10.0 from PyPI into `build/` and applies `cuda.patch`. The patch changes only how tinygrad talks to CUDA, in places where it used calls that Regraft does not support:

| tinygrad 0.10.0 | With our patch |
| --- | --- |
| Kernel arguments in one packed buffer (`extra`) | One pointer for each argument (`kernelParams`) |
| Copies to the GPU through pinned host memory, without waiting | `cuMemcpyHtoD_v2` |
| Asks the driver for the GPU generation | Takes it from `CUDA_ARCH`, `sm_75` by default. It must not be newer than the GPU |
| Asks NVIDIA's compiler library for its version, even for PTX | Does not ask |
| Prints the driver's text for an error | Prints the error number |
| Searches the system for the CUDA library | Loads `libcuda.so.1`, so `LD_LIBRARY_PATH` decides |

```
cd tinygrad
./setup.sh
./train --out weights.bin --steps 500
```

It needs Python 3.10 or later, `pip` and `patch`. `train` sets `CUDA=1 PTX=1 JIT=2` and turns `DEBUG` and `BEAM` off, because other settings use more calls. Its kernels use approximate instructions such as `rcp.approx`, so expect the same bytes only on the same GPU model and driver.
