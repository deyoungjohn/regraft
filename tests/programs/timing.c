// A libcuda.so.1 that passes the calls Regraft supports on to NVIDIA's, and measures two of them: how
// long each module takes to load, and how long each kernel runs. PROTOCOL.md limits them to 5 s and 2 s.
//
// Set TIMING_LIBCUDA to the path of the real library. A program that needs any other call cannot run on
// it. It waits after every launch, so it says nothing about the speed of the whole program.

#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void *real(const char *name) {
    static void *library;
    if (!library) {
        const char *path = getenv("TIMING_LIBCUDA");
        library = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        if (!library) {
            fprintf(stderr, "timing: set TIMING_LIBCUDA to the real libcuda.so.1: %s\n", path ? dlerror() : "not set");
            exit(2);
        }
    }
    void *f = dlsym(library, name);
    if (!f) {
        fprintf(stderr, "timing: no %s\n", name);
        exit(2);
    }
    return f;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static struct { int count; double total, longest; } loads, launches;

#define MEASURED(kind, started)                                 \
    do {                                                        \
        double ms = now_ms() - (started);                       \
        kind.count++, kind.total += ms;                         \
        if (ms > kind.longest) kind.longest = ms;               \
    } while (0)

__attribute__((destructor)) static void report(void) {
    fprintf(stderr, "timing: %d modules loaded in %.1f ms, longest %.1f ms (limit 5000)\n", loads.count, loads.total, loads.longest);
    fprintf(stderr, "timing: %d kernels ran for %.1f ms, longest %.1f ms (limit 2000)\n", launches.count, launches.total, launches.longest);
}

#define PASS(name, types, args) \
    CUresult name types { static __typeof__(&name) f; if (!f) f = real(#name); return f args; }

PASS(cuInit, (unsigned a), (a))
PASS(cuDriverGetVersion, (int *a), (a))
PASS(cuDeviceGetCount, (int *a), (a))
PASS(cuDeviceGet, (CUdevice *a, int b), (a, b))
PASS(cuDeviceGetName, (char *a, int b, CUdevice c), (a, b, c))
PASS(cuCtxCreate_v2, (CUcontext *a, unsigned b, CUdevice c), (a, b, c))
PASS(cuCtxSetCurrent, (CUcontext a), (a))
PASS(cuCtxDestroy_v2, (CUcontext a), (a))
PASS(cuMemAlloc_v2, (CUdeviceptr *a, size_t b), (a, b))
PASS(cuMemFree_v2, (CUdeviceptr a), (a))
PASS(cuMemsetD8_v2, (CUdeviceptr a, unsigned char b, size_t c), (a, b, c))
PASS(cuMemsetD32_v2, (CUdeviceptr a, unsigned b, size_t c), (a, b, c))
PASS(cuMemcpyHtoD_v2, (CUdeviceptr a, const void *b, size_t c), (a, b, c))
PASS(cuMemcpyDtoH_v2, (void *a, CUdeviceptr b, size_t c), (a, b, c))
PASS(cuMemcpyDtoD_v2, (CUdeviceptr a, CUdeviceptr b, size_t c), (a, b, c))
PASS(cuModuleGetFunction, (CUfunction *a, CUmodule b, const char *c), (a, b, c))
PASS(cuModuleUnload, (CUmodule a), (a))
PASS(cuCtxSynchronize, (void), ())
PASS(cuStreamCreate, (CUstream *a, unsigned b), (a, b))
PASS(cuStreamSynchronize, (CUstream a), (a))
PASS(cuStreamDestroy_v2, (CUstream a), (a))

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    static __typeof__(&cuModuleLoadData) f;
    if (!f) f = real("cuModuleLoadData");
    double started = now_ms();
    CUresult result = f(module, image);
    MEASURED(loads, started);
    return result;
}

CUresult cuLaunchKernel(CUfunction k, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned shared, CUstream stream, void **params, void **extra) {
    static __typeof__(&cuLaunchKernel) f;
    if (!f) f = real("cuLaunchKernel");
    CUresult result = cuCtxSynchronize();
    double started = now_ms();
    if (!result) result = f(k, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
    if (!result) result = cuCtxSynchronize();
    MEASURED(launches, started);
    return result;
}
