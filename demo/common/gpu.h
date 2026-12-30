// Small helpers shared by the demo and test programs.
#ifndef REGRAFT_GPU_H
#define REGRAFT_GPU_H

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

// Other major versions may give the same source different symbol names.
#if CUDA_VERSION / 1000 != 12
#error "Build with a CUDA 12.x header"
#endif

// Exit codes, so that a test can tell a GPU error from a mistake in the program itself.
enum { EXIT_USAGE = 2, EXIT_CUDA = 3 };

// Regraft does not support cuGetErrorName, so print the number.
static inline void gpu_check(CUresult result, const char *call, const char *file, int line) {
    if (result == CUDA_SUCCESS) return;
    fflush(stdout);
    fprintf(stderr, "%s:%d: CUDA error %d from %s\n", file, line, (int)result, call);
    exit(EXIT_CUDA);
}
#define GPU(call) gpu_check((call), #call, __FILE__, __LINE__)

// Run a kernel over at least `threads` threads. Each argument is passed by address.
#define LAUNCH(kernel, threads, ...)                                                                       \
    do {                                                                                                   \
        void *args_[] = {__VA_ARGS__};                                                                     \
        GPU(cuLaunchKernel((kernel), ((threads) + 255) / 256, 1, 1, 256, 1, 1, 0, gpu_stream, args_, NULL)); \
    } while (0)

static CUcontext gpu_context;
static CUstream gpu_stream;

static inline void gpu_open(void) {
    CUdevice device;
    int count;
    GPU(cuInit(0));
    GPU(cuDeviceGetCount(&count));
    if (count < 1) {
        fprintf(stderr, "no GPU\n");
        exit(EXIT_CUDA);
    }
    GPU(cuDeviceGet(&device, 0));
    GPU(cuCtxCreate(&gpu_context, 0, device));
    GPU(cuStreamCreate(&gpu_stream, 0));

    char name[256];
    int version;
    GPU(cuDeviceGetName(name, sizeof name, device));
    GPU(cuDriverGetVersion(&version));
    printf("gpu: %s, CUDA %d.%d\n", name, version / 1000, version % 1000 / 10);
}

static inline void gpu_close(void) {
    GPU(cuStreamDestroy(gpu_stream));
    GPU(cuCtxDestroy(gpu_context));
}

#endif
