// A stand-in for NVIDIA's driver that runs PTX on the CPU, for developing tests without a GPU.
//
// It says nothing about real CUDA. It also has the driver calls that a GPU server needs, and the one
// NVML call, so that the same file can stand in for libcuda.so.1 and libnvidia-ml.so.1.

#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define EXPORT __attribute__((visibility("default")))

typedef struct { uint32_t tid[3], ntid[3], ctaid[3], nctaid[3]; } Thread;

typedef struct {
    const char *name;
    // Runs one thread until it ends (0) or reaches a barrier (the phase to go on with).
    int (*run)(const uint8_t *args, const Thread *, uint8_t *shared, void *state, int phase);
    uint32_t size, count;
    const uint32_t (*params)[2];
    uint32_t shared, state;  // bytes for each block and for each thread
} Kernel;

struct CUmod_st { void *library; const Kernel *kernels; };

static __thread int have_context;
static int initialized;

// Setup

EXPORT CUresult cuInit(unsigned flags) { initialized = 1; return flags ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS; }
EXPORT CUresult cuDriverGetVersion(int *version) { *version = 12080; return CUDA_SUCCESS; }
EXPORT CUresult cuDeviceGetCount(int *count) { *count = 1; return initialized ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED; }
EXPORT CUresult cuDeviceGet(CUdevice *device, int i) { *device = 0; return i ? CUDA_ERROR_INVALID_DEVICE : CUDA_SUCCESS; }
EXPORT CUresult cuDeviceGetName(char *name, int len, CUdevice device) {
    (void)device;
    snprintf(name, len, "CPU stand-in");
    return CUDA_SUCCESS;
}
EXPORT CUresult cuCtxCreate_v2(CUcontext *context, unsigned flags, CUdevice device) {
    (void)flags, (void)device;
    *context = (CUcontext)&initialized;
    have_context = 1;
    return CUDA_SUCCESS;
}
EXPORT CUresult cuCtxSetCurrent(CUcontext context) { have_context = context != NULL; return CUDA_SUCCESS; }
EXPORT CUresult cuCtxDestroy_v2(CUcontext context) { (void)context; have_context = 0; return CUDA_SUCCESS; }
EXPORT int nvmlInit_v2(void) { return 0; }
EXPORT int nvmlInit(void) { return 0; }
EXPORT int nvmlShutdown(void) { return 0; }
EXPORT int nvmlSystemGetDriverVersion(char *version, unsigned len) { snprintf(version, len, "0.0-standin"); return 0; }

// Memory. GPU addresses are host addresses here.

EXPORT CUresult cuMemAlloc_v2(CUdeviceptr *p, size_t size) {
    if (!have_context) return CUDA_ERROR_INVALID_CONTEXT;
    void *at = NULL;
    if (!size || posix_memalign(&at, 512, size)) return CUDA_ERROR_INVALID_VALUE;
    memset(at, 0xA5, size);  // new GPU memory holds whatever was there before
    *p = (CUdeviceptr)at;
    return CUDA_SUCCESS;
}
EXPORT CUresult cuMemFree_v2(CUdeviceptr p) { free((void *)p); return CUDA_SUCCESS; }
EXPORT CUresult cuMemsetD8_v2(CUdeviceptr p, unsigned char v, size_t n) { memset((void *)p, v, n); return CUDA_SUCCESS; }
EXPORT CUresult cuMemsetD32_v2(CUdeviceptr p, unsigned v, size_t n) {
    for (size_t i = 0; i < n; i++) ((uint32_t *)p)[i] = v;
    return CUDA_SUCCESS;
}
EXPORT CUresult cuMemsetD8Async(CUdeviceptr p, unsigned char v, size_t n, CUstream s) { (void)s; return cuMemsetD8_v2(p, v, n); }
EXPORT CUresult cuMemsetD32Async(CUdeviceptr p, unsigned v, size_t n, CUstream s) { (void)s; return cuMemsetD32_v2(p, v, n); }
EXPORT CUresult cuMemcpyHtoD_v2(CUdeviceptr to, const void *from, size_t n) { memcpy((void *)to, from, n); return CUDA_SUCCESS; }
EXPORT CUresult cuMemcpyDtoH_v2(void *to, CUdeviceptr from, size_t n) { memcpy(to, (void *)from, n); return CUDA_SUCCESS; }
EXPORT CUresult cuMemcpyDtoD_v2(CUdeviceptr to, CUdeviceptr from, size_t n) {
    memcpy((void *)to, (void *)from, n);
    return CUDA_SUCCESS;
}

EXPORT CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr to, CUdeviceptr from, size_t n, CUstream s) {
    (void)s;
    return cuMemcpyDtoD_v2(to, from, n);
}

EXPORT CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr to, const void *from, size_t n, CUstream s) {
    (void)s;
    return cuMemcpyHtoD_v2(to, from, n);
}
EXPORT CUresult cuMemcpyDtoHAsync_v2(void *to, CUdeviceptr from, size_t n, CUstream s) {
    (void)s;
    return cuMemcpyDtoH_v2(to, from, n);
}

// Pinned host memory

EXPORT CUresult cuMemHostAlloc(void **p, size_t size, unsigned f) {
    (void)f;
    if (!have_context) return CUDA_ERROR_INVALID_CONTEXT;
    return size && !posix_memalign(p, 4096, size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
EXPORT CUresult cuMemAllocHost_v2(void **p, size_t size) { return cuMemHostAlloc(p, size, 0); }
EXPORT CUresult cuMemFreeHost(void *p) { free(p); return CUDA_SUCCESS; }

// Memory at a fixed address

EXPORT CUresult cuMemGetAllocationGranularity(size_t *size, const CUmemAllocationProp *prop, CUmemAllocationGranularity_flags f) {
    (void)prop, (void)f;
    *size = 2 << 20;
    return CUDA_SUCCESS;
}
EXPORT CUresult cuMemAddressReserve(CUdeviceptr *p, size_t size, size_t align, CUdeviceptr wanted, unsigned long long f) {
    (void)align, (void)f;
    void *at = mmap((void *)wanted, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    *p = (CUdeviceptr)at;
    return at == MAP_FAILED ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
}
EXPORT CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p, unsigned long long f) {
    (void)size, (void)p, (void)f;
    *h = 1;
    return CUDA_SUCCESS;
}
EXPORT CUresult cuMemMap(CUdeviceptr p, size_t size, size_t offset, CUmemGenericAllocationHandle h, unsigned long long f) {
    (void)offset, (void)h, (void)f;
    memset((void *)p, 0xA5, size);
    return CUDA_SUCCESS;
}
EXPORT CUresult cuMemSetAccess(CUdeviceptr p, size_t size, const CUmemAccessDesc *d, size_t n) {
    (void)p, (void)size, (void)d, (void)n;
    return CUDA_SUCCESS;
}

EXPORT CUresult cuMemUnmap(CUdeviceptr p, size_t size) { (void)p, (void)size; return CUDA_SUCCESS; }
EXPORT CUresult cuMemRelease(CUmemGenericAllocationHandle h) { (void)h; return CUDA_SUCCESS; }
EXPORT CUresult cuMemAddressFree(CUdeviceptr p, size_t size) {
    return munmap((void *)p, size) ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

// Programs

// Translate the PTX, compile it and load it. The result is kept in a folder, named by its contents.
EXPORT CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    if (!have_context) return CUDA_ERROR_INVALID_CONTEXT;
    uint64_t hash = 0xcbf29ce484222325u;
    for (const char *p = image; *p; p++) hash = (hash ^ (unsigned char)*p) * 0x100000001b3u;
    Dl_info self;
    dladdr(&initialized, &self);  // not a function: another library may have replaced it
    char dir[1024], path[1100], temp[1200], command[8192];
    snprintf(dir, sizeof dir, "%s", self.dli_fname);
    *strrchr(dir, '/') = 0;
    snprintf(path, sizeof path, "%s/%016lx.so", dir, (unsigned long)hash);
    if (access(path, R_OK)) {
        snprintf(temp, sizeof temp, "%s.%d", path, (int)getpid());
        // The caller may have pointed LD_LIBRARY_PATH at Regraft or at this file.
        snprintf(command, sizeof command,
                 "unset LD_LIBRARY_PATH LD_PRELOAD; set -e; python3 '%s/ptx2c.py' > '%s.c'; "
                 "cc -O3 -march=native -fno-math-errno -ffp-contract=off -fwrapv -w -shared -fPIC '%s.c' -o '%s' -lm; rm '%s.c'",
                 dir, temp, temp, temp, temp);
        FILE *f = popen(command, "w");
        fputs(image, f);
        if (pclose(f) || rename(temp, path)) return CUDA_ERROR_INVALID_PTX;
    }
    CUmodule m = malloc(sizeof *m);
    m->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!m->library) return CUDA_ERROR_INVALID_PTX;
    m->kernels = dlsym(m->library, "standin_kernels");
    *module = m;
    return CUDA_SUCCESS;
}
EXPORT CUresult cuModuleGetFunction(CUfunction *f, CUmodule m, const char *name) {
    for (const Kernel *k = m->kernels; k->name; k++)
        if (!strcmp(k->name, name)) return *f = (CUfunction)k, CUDA_SUCCESS;
    return CUDA_ERROR_NOT_FOUND;
}
EXPORT CUresult cuModuleUnload(CUmodule m) { free(m); return CUDA_SUCCESS; }
EXPORT CUresult cuModuleGetFunctionCount(unsigned *count, CUmodule m) {
    for (*count = 0; m->kernels[*count].name; ++*count);
    return CUDA_SUCCESS;
}
EXPORT CUresult cuModuleEnumerateFunctions(CUfunction *f, unsigned n, CUmodule m) {
    for (unsigned i = 0; i < n; i++) f[i] = (CUfunction)&m->kernels[i];
    return CUDA_SUCCESS;
}
EXPORT CUresult cuFuncGetName(const char **name, CUfunction f) { *name = ((const Kernel *)f)->name; return CUDA_SUCCESS; }
EXPORT CUresult cuFuncGetParamInfo(CUfunction f, size_t i, size_t *offset, size_t *size) {
    const Kernel *k = (const Kernel *)f;
    if (i >= k->count) return CUDA_ERROR_INVALID_VALUE;
    *offset = k->params[i][0], *size = k->params[i][1];
    return CUDA_SUCCESS;
}

typedef struct { const Kernel *k; const uint8_t *args; const uint32_t *grid, *block; uint64_t next, blocks; } Job;

static void *run_blocks(void *arg) {
    Job *job = arg;
    Thread t;
    memcpy(t.ntid, job->block, 12), memcpy(t.nctaid, job->grid, 12);
    enum { CHUNK = 8 };
    const uint32_t threads = t.ntid[0] * t.ntid[1] * t.ntid[2], step = (job->k->state + 15) / 16 * 16;
    uint8_t *shared = malloc(job->k->shared + 1), *state = malloc((size_t)threads * step + 1);
    int *phase = malloc(threads * sizeof *phase);
    for (uint64_t b; (b = __atomic_fetch_add(&job->next, CHUNK, __ATOMIC_RELAXED)) < job->blocks;)
        for (uint64_t i = b; i < b + CHUNK && i < job->blocks; i++) {
            t.ctaid[0] = i % job->grid[0], t.ctaid[1] = i / job->grid[0] % job->grid[1];
            t.ctaid[2] = i / job->grid[0] / job->grid[1];
            memset(shared, 0xA5, job->k->shared);
            memset(phase, 0, threads * sizeof *phase);
            for (int first = 1, waiting = 1; waiting; first = 0) {
                waiting = 0;
                for (uint32_t n = 0; n < threads; n++) {
                    if (!first && !phase[n]) continue;
                    t.tid[0] = n % t.ntid[0], t.tid[1] = n / t.ntid[0] % t.ntid[1], t.tid[2] = n / t.ntid[0] / t.ntid[1];
                    phase[n] = job->k->run(job->args, &t, shared, state + (size_t)n * step, phase[n]);
                    waiting |= phase[n];
                }
            }
        }
    free(shared), free(state), free(phase);
    return NULL;
}

EXPORT CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                               unsigned shared, CUstream stream, void **params, void **extra) {
    (void)shared, (void)stream;
    const Kernel *k = (const Kernel *)f;
    uint32_t grid[3] = {gx, gy, gz}, block[3] = {bx, by, bz};
    uint8_t *args = calloc(1, k->size + 1);
    if (params) {
        for (uint32_t i = 0; i < k->count; i++) memcpy(args + k->params[i][0], params[i], k->params[i][1]);
    } else if (extra) {  // CU_LAUNCH_PARAM_BUFFER_POINTER, pointer, CU_LAUNCH_PARAM_BUFFER_SIZE, size
        memcpy(args, extra[1], *(size_t *)extra[3]);
    }
    Job job = {k, args, grid, block, 0, (uint64_t)gx * gy * gz};
    pthread_t helper;
    int helped = job.blocks > 16 && !pthread_create(&helper, NULL, run_blocks, &job);
    run_blocks(&job);
    if (helped) pthread_join(helper, NULL);
    free(args);
    return CUDA_SUCCESS;
}

// Waiting. Every call above finishes its work before it returns.

EXPORT CUresult cuCtxSynchronize(void) { return CUDA_SUCCESS; }
EXPORT CUresult cuStreamCreate(CUstream *s, unsigned f) { (void)f; *s = (CUstream)&initialized; return CUDA_SUCCESS; }
EXPORT CUresult cuStreamSynchronize(CUstream s) { (void)s; return CUDA_SUCCESS; }
EXPORT CUresult cuStreamQuery(CUstream s) { (void)s; return CUDA_SUCCESS; }
EXPORT CUresult cuStreamDestroy_v2(CUstream s) { (void)s; return CUDA_SUCCESS; }
EXPORT CUresult cuEventCreate(CUevent *e, unsigned f) { (void)f; *e = (CUevent)&initialized; return CUDA_SUCCESS; }
EXPORT CUresult cuEventRecord(CUevent e, CUstream s) { (void)e, (void)s; return CUDA_SUCCESS; }
EXPORT CUresult cuEventQuery(CUevent e) { (void)e; return CUDA_SUCCESS; }
EXPORT CUresult cuEventSynchronize(CUevent e) { (void)e; return CUDA_SUCCESS; }
EXPORT CUresult cuEventDestroy_v2(CUevent e) { (void)e; return CUDA_SUCCESS; }
