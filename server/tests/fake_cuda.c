/* Fake libcuda.so.1 and libnvidia-ml.so.1 for testing regraft-server without a physical GPU.
 *
 * Simulates an ordered single-stream GPU worker with:
 *   - Per-op CUevent completion tracking (cuEventRecord / cuEventQuery)
 *   - Pinned host memory tracking (cuMemAllocHost_v2 / cuMemFreeHost):
 *     cuMemcpyHtoDAsync_v2 blocks for the stream if given pageable memory, matching NVIDIA's
 *     documented sync behavior, and enqueues asynchronously when given pinned memory.
 *   - Faulting kernel error propagation on stream and context.
 *   - Optional address-miss simulation via MOCK_WRONG_ADDR_FILE.
 *
 * Build:
 *   gcc -shared -fPIC -O2 -pthread server/tests/fake_cuda.c -o /tmp/fake_gpu/libcuda.so.1
 *   ln -sf libcuda.so.1 /tmp/fake_gpu/libnvidia-ml.so.1
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint32_t CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void* CUcontext;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUmodule;
typedef void* CUfunction;
typedef uint64_t CUmemGenericAllocationHandle;

#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1
#define CUDA_ERROR_OUT_OF_MEMORY 2
#define CUDA_ERROR_INVALID_IMAGE 200
#define CUDA_ERROR_NOT_READY 600
#define CUDA_ERROR_ILLEGAL_ADDRESS 700

#define ARENA_BASE 0x300000000000ULL

static uint8_t* g_arena = NULL;
static size_t g_arena_len = 0;

/* Pinned host memory registry */
#define MAX_PINNED 128
typedef struct {
    uintptr_t start;
    size_t len;
    int in_use;
} PinnedRegion;
static PinnedRegion g_pinned[MAX_PINNED];

/* Ordered async stream queue */
typedef enum {
    OP_MEMSET8 = 1,
    OP_MEMSET32 = 2,
    OP_HTOD = 3,
    OP_DTOD = 4,
    OP_ADD = 5,
    OP_SLEEP = 6,
    OP_FAULT = 7,
} OpKind;

typedef struct OpNode {
    uint64_t seq;
    OpKind kind;
    CUdeviceptr dst;
    CUdeviceptr src;
    size_t len;
    uint32_t u32_a;
    uint32_t u32_b;
    const void* host_ptr;
    struct OpNode* next;
} OpNode;

typedef struct {
    uint64_t target_seq;
} FakeEvent;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_cv_done = PTHREAD_COND_INITIALIZER;
static OpNode* g_head = NULL;
static OpNode* g_tail = NULL;
static uint64_t g_enqueued_seq = 0;
static uint64_t g_completed_seq = 0;
static CUresult g_stream_err = CUDA_SUCCESS;
static int g_worker_started = 0;

typedef struct {
    const char* name;
    int kind; /* 1 = alpha_add, 2 = zebra_slow, 3 = fault_k */
} FakeFunc;

static FakeFunc g_funcs[3] = {
    {"zebra_slow", 2},
    {"alpha_add", 1},
    {"fault_k", 3},
};

static uint8_t* ptr_to_host(CUdeviceptr p, size_t len) {
    if (!g_arena || p < ARENA_BASE) return NULL;
    size_t off = (size_t)(p - ARENA_BASE);
    if (off + len > g_arena_len) return NULL;
    return g_arena + off;
}

static int is_pinned_locked(const void* ptr, size_t len) {
    uintptr_t a = (uintptr_t)ptr;
    for (int i = 0; i < MAX_PINNED; i++) {
        if (g_pinned[i].in_use && a >= g_pinned[i].start && (a - g_pinned[i].start) + len <= g_pinned[i].len) {
            return 1;
        }
    }
    return 0;
}

static void* stream_worker(void* arg) {
    (void)arg;
    pthread_mutex_lock(&g_mu);
    for (;;) {
        while (g_head == NULL) {
            pthread_cond_wait(&g_cv_work, &g_mu);
        }
        OpNode* op = g_head;
        g_head = op->next;
        if (g_head == NULL) g_tail = NULL;
        CUresult cur_err = g_stream_err;
        pthread_mutex_unlock(&g_mu);

        CUresult err = cur_err;
        if (err == CUDA_SUCCESS) {
            switch (op->kind) {
                case OP_MEMSET8: {
                    uint8_t* h = ptr_to_host(op->dst, op->len);
                    if (!h) err = CUDA_ERROR_ILLEGAL_ADDRESS;
                    else memset(h, (unsigned char)op->u32_a, op->len);
                    break;
                }
                case OP_MEMSET32: {
                    uint8_t* h = ptr_to_host(op->dst, op->len * 4);
                    if (!h) err = CUDA_ERROR_ILLEGAL_ADDRESS;
                    else {
                        uint32_t* p = (uint32_t*)h;
                        for (size_t i = 0; i < op->len; i++) p[i] = op->u32_a;
                    }
                    break;
                }
                case OP_HTOD: {
                    uint8_t* h = ptr_to_host(op->dst, op->len);
                    if (!h) err = CUDA_ERROR_ILLEGAL_ADDRESS;
                    else memcpy(h, op->host_ptr, op->len);
                    break;
                }
                case OP_DTOD: {
                    uint8_t* hd = ptr_to_host(op->dst, op->len);
                    uint8_t* hs = ptr_to_host(op->src, op->len);
                    if (!hd || !hs) err = CUDA_ERROR_ILLEGAL_ADDRESS;
                    else memcpy(hd, hs, op->len);
                    break;
                }
                case OP_ADD: {
                    uint32_t* buf = (uint32_t*)ptr_to_host(op->dst, (size_t)op->u32_b * 4);
                    if (!buf) err = CUDA_ERROR_ILLEGAL_ADDRESS;
                    else {
                        for (uint32_t i = 0; i < op->u32_b; i++) buf[i] += op->u32_a;
                    }
                    break;
                }
                case OP_SLEEP: {
                    usleep((useconds_t)op->u32_a * 1000);
                    break;
                }
                case OP_FAULT: {
                    err = CUDA_ERROR_ILLEGAL_ADDRESS;
                    break;
                }
            }
        }

        pthread_mutex_lock(&g_mu);
        if (err != CUDA_SUCCESS && g_stream_err == CUDA_SUCCESS) {
            g_stream_err = err;
        }
        g_completed_seq = op->seq;
        pthread_cond_broadcast(&g_cv_done);
        free(op);
    }
    return NULL;
}

static void ensure_worker_locked(void) {
    if (!g_worker_started) {
        g_worker_started = 1;
        pthread_t th;
        pthread_create(&th, NULL, stream_worker, NULL);
        pthread_detach(th);
    }
}

static void wait_idle_locked(void) {
    while (g_completed_seq < g_enqueued_seq) {
        pthread_cond_wait(&g_cv_done, &g_mu);
    }
}

static CUresult enqueue_op(OpNode* op) {
    pthread_mutex_lock(&g_mu);
    ensure_worker_locked();
    if (g_stream_err != CUDA_SUCCESS) {
        CUresult err = g_stream_err;
        pthread_mutex_unlock(&g_mu);
        free(op);
        return err;
    }
    op->seq = ++g_enqueued_seq;
    op->next = NULL;
    if (g_tail) g_tail->next = op;
    else g_head = op;
    g_tail = op;
    pthread_cond_signal(&g_cv_work);
    pthread_mutex_unlock(&g_mu);
    return CUDA_SUCCESS;
}

CUresult cuInit(unsigned int flags) { (void)flags; return CUDA_SUCCESS; }

CUresult cuDriverGetVersion(int* ver) {
    const char* env = getenv("MOCK_CUDA_VERSION");
    *ver = env ? atoi(env) : 12040;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int* count) {
    const char* env = getenv("MOCK_DEV_COUNT");
    *count = env ? atoi(env) : 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice* dev, int ordinal) { *dev = ordinal; return CUDA_SUCCESS; }

CUresult cuDeviceGetName(char* name, int len, CUdevice dev) {
    (void)dev;
    snprintf(name, (size_t)len, "Fake T4 GPU");
    return CUDA_SUCCESS;
}

CUresult cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    (void)flags; (void)dev;
    *pctx = (CUcontext)0x1;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void) {
    pthread_mutex_lock(&g_mu);
    wait_idle_locked();
    CUresult err = g_stream_err;
    pthread_mutex_unlock(&g_mu);
    return err;
}

CUresult cuStreamCreate(CUstream* phStream, unsigned int flags) {
    (void)flags;
    *phStream = (CUstream)0x2;
    return CUDA_SUCCESS;
}

CUresult cuStreamSynchronize(CUstream hStream) {
    (void)hStream;
    return cuCtxSynchronize();
}

CUresult cuStreamQuery(CUstream hStream) {
    (void)hStream;
    pthread_mutex_lock(&g_mu);
    CUresult res;
    if (g_stream_err != CUDA_SUCCESS) res = g_stream_err;
    else if (g_completed_seq < g_enqueued_seq) res = CUDA_ERROR_NOT_READY;
    else res = CUDA_SUCCESS;
    pthread_mutex_unlock(&g_mu);
    return res;
}

CUresult cuEventCreate(CUevent* phEvent, unsigned int flags) {
    (void)flags;
    pthread_mutex_lock(&g_mu);
    CUresult err = g_stream_err;
    pthread_mutex_unlock(&g_mu);
    if (err != CUDA_SUCCESS) return err;
    FakeEvent* ev = (FakeEvent*)calloc(1, sizeof(FakeEvent));
    if (!ev) return CUDA_ERROR_OUT_OF_MEMORY;
    *phEvent = (CUevent)ev;
    return CUDA_SUCCESS;
}

CUresult cuEventDestroy_v2(CUevent hEvent) {
    free(hEvent);
    return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    (void)hStream;
    FakeEvent* ev = (FakeEvent*)hEvent;
    if (!ev) return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_mu);
    if (g_stream_err != CUDA_SUCCESS) {
        CUresult err = g_stream_err;
        pthread_mutex_unlock(&g_mu);
        return err;
    }
    ev->target_seq = g_enqueued_seq;
    pthread_mutex_unlock(&g_mu);
    return CUDA_SUCCESS;
}

CUresult cuEventQuery(CUevent hEvent) {
    FakeEvent* ev = (FakeEvent*)hEvent;
    if (!ev) return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_mu);
    CUresult res;
    if (g_stream_err != CUDA_SUCCESS) res = g_stream_err;
    else if (g_completed_seq < ev->target_seq) res = CUDA_ERROR_NOT_READY;
    else res = CUDA_SUCCESS;
    pthread_mutex_unlock(&g_mu);
    return res;
}

CUresult cuMemAllocHost_v2(void** pp, size_t bytesize) {
    pthread_mutex_lock(&g_mu);
    if (g_stream_err != CUDA_SUCCESS) {
        CUresult err = g_stream_err;
        pthread_mutex_unlock(&g_mu);
        return err;
    }
    pthread_mutex_unlock(&g_mu);

    void* p = malloc(bytesize);
    if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < MAX_PINNED; i++) {
        if (!g_pinned[i].in_use) {
            g_pinned[i].start = (uintptr_t)p;
            g_pinned[i].len = bytesize;
            g_pinned[i].in_use = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
    *pp = p;
    return CUDA_SUCCESS;
}

CUresult cuMemFreeHost(void* p) {
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < MAX_PINNED; i++) {
        if (g_pinned[i].in_use && g_pinned[i].start == (uintptr_t)p) {
            g_pinned[i].in_use = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
    free(p);
    return CUDA_SUCCESS;
}

CUresult cuMemGetAllocationGranularity(size_t* granularity, const void* prop, unsigned int option) {
    (void)prop; (void)option;
    *granularity = 2 * 1024 * 1024;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags) {
    const char* slow = getenv("MOCK_SETUP_MS");
    if (slow) usleep(atoi(slow) * 1000);
    (void)size; (void)alignment; (void)flags;
    const char* fail_file = getenv("MOCK_WRONG_ADDR_FILE");
    if (fail_file) {
        FILE* f = fopen(fail_file, "r+");
        if (f) {
            int n = 0;
            if (fscanf(f, "%d", &n) == 1 && n > 0) {
                rewind(f);
                fprintf(f, "%d\n", n - 1);
                fclose(f);
                *ptr = addr + 0x10000000ULL;
                return CUDA_SUCCESS;
            }
            fclose(f);
        }
    }
    *ptr = addr;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) { (void)ptr; (void)size; return CUDA_SUCCESS; }

CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const void* prop, unsigned long long flags) {
    (void)prop; (void)flags;
    g_arena = (uint8_t*)malloc(size);
    if (!g_arena) return CUDA_ERROR_OUT_OF_MEMORY;
    memset(g_arena, 0xCC, size);
    g_arena_len = size;
    *handle = 1;
    return CUDA_SUCCESS;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags) {
    (void)ptr; (void)size; (void)offset; (void)handle; (void)flags;
    return CUDA_SUCCESS;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const void* desc, size_t count) {
    (void)ptr; (void)size; (void)desc; (void)count;
    return CUDA_SUCCESS;
}

CUresult cuMemsetD8_v2(CUdeviceptr dst, unsigned char uc, size_t n) {
    uint8_t* h = ptr_to_host(dst, n);
    if (!h) return CUDA_ERROR_INVALID_VALUE;
    memset(h, uc, n);
    return CUDA_SUCCESS;
}

CUresult cuMemsetD8Async(CUdeviceptr dst, unsigned char uc, size_t n, CUstream s) {
    (void)s;
    OpNode* op = (OpNode*)calloc(1, sizeof(OpNode));
    if (!op) return CUDA_ERROR_OUT_OF_MEMORY;
    op->kind = OP_MEMSET8;
    op->dst = dst;
    op->u32_a = uc;
    op->len = n;
    return enqueue_op(op);
}

CUresult cuMemsetD32Async(CUdeviceptr dst, unsigned int ui, size_t count, CUstream s) {
    (void)s;
    OpNode* op = (OpNode*)calloc(1, sizeof(OpNode));
    if (!op) return CUDA_ERROR_OUT_OF_MEMORY;
    op->kind = OP_MEMSET32;
    op->dst = dst;
    op->u32_a = ui;
    op->len = count;
    return enqueue_op(op);
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void* src, size_t n, CUstream s) {
    (void)s;
    pthread_mutex_lock(&g_mu);
    int pinned = is_pinned_locked(src, n);
    if (!pinned) {
        /* Reproduce NVIDIA's documented behavior: pageable HtoD may block waiting for stream. */
        wait_idle_locked();
        CUresult err = g_stream_err;
        pthread_mutex_unlock(&g_mu);
        if (err != CUDA_SUCCESS) return err;
        uint8_t* h = ptr_to_host(dst, n);
        if (!h) return CUDA_ERROR_ILLEGAL_ADDRESS;
        memcpy(h, src, n);
        return CUDA_SUCCESS;
    }
    pthread_mutex_unlock(&g_mu);

    OpNode* op = (OpNode*)calloc(1, sizeof(OpNode));
    if (!op) return CUDA_ERROR_OUT_OF_MEMORY;
    op->kind = OP_HTOD;
    op->dst = dst;
    op->host_ptr = src;
    op->len = n;
    return enqueue_op(op);
}

CUresult cuMemcpyDtoH_v2(void* dst, CUdeviceptr src, size_t n) {
    pthread_mutex_lock(&g_mu);
    wait_idle_locked();
    CUresult err = g_stream_err;
    pthread_mutex_unlock(&g_mu);
    if (err != CUDA_SUCCESS) return err;
    uint8_t* h = ptr_to_host(src, n);
    if (!h) return CUDA_ERROR_INVALID_VALUE;
    memcpy(dst, h, n);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
    (void)s;
    OpNode* op = (OpNode*)calloc(1, sizeof(OpNode));
    if (!op) return CUDA_ERROR_OUT_OF_MEMORY;
    op->kind = OP_DTOD;
    op->dst = dst;
    op->src = src;
    op->len = n;
    return enqueue_op(op);
}

CUresult cuModuleLoadData(CUmodule* mod, const void* image) {
    pthread_mutex_lock(&g_mu);
    wait_idle_locked();
    CUresult err = g_stream_err;
    pthread_mutex_unlock(&g_mu);
    if (err != CUDA_SUCCESS) return err;

    const char* ptx = (const char*)image;
    if (strstr(ptx, "TRIGGER_CUDA_LOAD_ERR") != NULL) {
        return CUDA_ERROR_INVALID_IMAGE;
    }
    *mod = (CUmodule)0x10;
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule mod) { (void)mod; return CUDA_SUCCESS; }

CUresult cuModuleGetFunctionCount(unsigned int* count, CUmodule mod) {
    (void)mod;
    *count = 3;
    return CUDA_SUCCESS;
}

CUresult cuModuleEnumerateFunctions(CUfunction* funcs, unsigned int num, CUmodule mod) {
    (void)mod;
    for (unsigned int i = 0; i < num && i < 3; i++) {
        funcs[i] = (CUfunction)&g_funcs[i];
    }
    return CUDA_SUCCESS;
}

CUresult cuFuncGetName(const char** name, CUfunction f) {
    FakeFunc* mf = (FakeFunc*)f;
    *name = mf->name;
    return CUDA_SUCCESS;
}

CUresult cuFuncGetParamInfo(CUfunction f, size_t idx, size_t* off, size_t* sz) {
    FakeFunc* mf = (FakeFunc*)f;
    if (mf->kind == 1) { /* alpha_add(u64 ptr, u32 add_val, u32 count) */
        if (idx == 0) { *off = 0; *sz = 8; return CUDA_SUCCESS; }
        if (idx == 1) { *off = 8; *sz = 4; return CUDA_SUCCESS; }
        if (idx == 2) { *off = 12; *sz = 4; return CUDA_SUCCESS; }
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (mf->kind == 2) { /* zebra_slow(u32 millis) */
        if (idx == 0) { *off = 0; *sz = 4; return CUDA_SUCCESS; }
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuLaunchKernel(
    CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shared, CUstream s,
    void** kernelParams, void** extra
) {
    (void)gx; (void)gy; (void)gz; (void)by; (void)bz; (void)shared; (void)s; (void)extra;
    pthread_mutex_lock(&g_mu);
    CUresult sticky = g_stream_err;
    pthread_mutex_unlock(&g_mu);
    if (sticky != CUDA_SUCCESS) return sticky;
    if (bx > 1024) return CUDA_ERROR_INVALID_VALUE;

    FakeFunc* mf = (FakeFunc*)f;
    OpNode* op = (OpNode*)calloc(1, sizeof(OpNode));
    if (!op) return CUDA_ERROR_OUT_OF_MEMORY;
    if (mf->kind == 1) {
        op->kind = OP_ADD;
        op->dst = *(uint64_t*)kernelParams[0];
        op->u32_a = *(uint32_t*)kernelParams[1];
        op->u32_b = *(uint32_t*)kernelParams[2];
    } else if (mf->kind == 2) {
        op->kind = OP_SLEEP;
        op->u32_a = *(uint32_t*)kernelParams[0];
    } else if (mf->kind == 3) {
        op->kind = OP_FAULT;
    } else {
        free(op);
        return CUDA_ERROR_INVALID_VALUE;
    }
    return enqueue_op(op);
}

unsigned int nvmlInit_v2(void) { return 0; }
unsigned int nvmlShutdown(void) { return 0; }
unsigned int nvmlSystemGetDriverVersion(char* version, unsigned int length) {
    snprintf(version, length, "580.82.07");
    return 0;
}
