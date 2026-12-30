// Makes random but valid calls and prints a hash of everything it reads.
//
// Two runs with the same seed must print the same lines on the same GPU and driver, with or without
// Regraft. It aims at what a log of calls can get wrong: sizes round 1 MiB, unaligned ranges, freed and
// reused memory, modules that come and go, argument layouts, grid shapes, and host memory that the
// program overwrites as soon as a call returns.
//
// usage: stress SEED STEPS

#include "gpu.h"

#include <stdint.h>
#include <string.h>

extern const char kernels_ptx[];

enum { BUFFERS = 24, MODULES = 3, LARGEST = 6 << 20 };

static uint64_t random_state;

static uint64_t next_random(void) {  // SplitMix64
    uint64_t z = random_state += 0x9E3779B97F4A7C15u;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
}

static size_t below(size_t n) { return next_random() % n; }

// Small sizes are as likely as large ones. Sizes next to a power of two come up often.
static size_t some_size(size_t most) {
    size_t n = (size_t)1 << below(24);
    n = below(3) ? n + below(n) : n + below(3) - 1;
    return n < 1 ? 1 : n > most ? most : n;
}

static struct { CUdeviceptr at; size_t size; } buffer[BUFFERS];
static struct { CUmodule module; CUfunction stir, shape, pack; uint32_t factor; } module[MODULES];
static unsigned char *scratch;

static void fill_scratch(size_t n) {
    uint64_t x = next_random();
    for (size_t i = 0; i < n; i += 8, x = x * 6364136223846793005u + 1442695040888963407u) memcpy(scratch + i, &x, 8);
}

static void upload(CUdeviceptr to, size_t n) {
    fill_scratch(n);
    GPU(cuMemcpyHtoD(to, scratch, n));
    memset(scratch, 0xEE, n);  // the call must have taken its own copy
}

// Every byte is written before anything reads it, because new memory may hold anything.
static void open_buffer(int i) {
    buffer[i].size = some_size(LARGEST);
    GPU(cuMemAlloc(&buffer[i].at, buffer[i].size));
    if (below(2)) upload(buffer[i].at, buffer[i].size);
    else GPU(cuMemsetD8(buffer[i].at, (unsigned char)next_random(), buffer[i].size));
}

// Each load is a different program: the constant 1000003 in `stir` changes.
static void open_module(int i) {
    char *text = strdup(kernels_ptx), number[8];
    module[i].factor = 1000001 + 2 * below(4000000);
    snprintf(number, sizeof number, "%07u", module[i].factor);
    int found = 0;
    for (char *p = text; (p = strstr(p, "1000003")); p += 7) memcpy(p, number, 7), found++;
    if (!found) {
        fprintf(stderr, "stress.ptx lacks the constant to change\n");
        exit(EXIT_USAGE);
    }
    GPU(cuModuleLoadData(&module[i].module, text));
    memset(text, ' ', strlen(text));
    free(text);
    GPU(cuModuleGetFunction(&module[i].stir, module[i].module, "stir"));
    GPU(cuModuleGetFunction(&module[i].shape, module[i].module, "shape"));
    GPU(cuModuleGetFunction(&module[i].pack, module[i].module, "pack"));
}

static uint64_t hash(const unsigned char *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325u;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3u;
    return h;
}

static uint64_t read_back(CUdeviceptr from, size_t n) {
    memset(scratch, 0x11, n);
    GPU(cuMemcpyDtoH(scratch, from, n));
    return hash(scratch, n);
}

// A random part of a buffer
static size_t part(int i, CUdeviceptr *at) {
    size_t n = some_size(buffer[i].size), skip = below(buffer[i].size - n + 1);
    *at = buffer[i].at + skip;
    return n;
}

static void launch(void) {
    int m = below(MODULES), i = below(BUFFERS), j = below(BUFFERS);
    CUdeviceptr out = buffer[i].at, in = buffer[j].at;
    uint32_t n_out = buffer[i].size / 4, n_in = buffer[j].size / 4;
    switch (below(4)) {
        case 0: {  // every index of the grid and the block
            uint32_t g[3], b[3], total = 1;
            for (int k = 0; k < 3; k++) g[k] = 1 + below(5), b[k] = 1 + below(5), total *= g[k] * b[k];
            if (total > n_out) return;
            void *args[] = {&out};
            GPU(cuLaunchKernel(module[m].shape, g[0], g[1], g[2], b[0], b[1], b[2], 0, gpu_stream, args, NULL));
            return;
        }
        case 1: {  // arguments of different sizes, with gaps between them
            if (buffer[i].size < 32) return;
            unsigned char a = next_random();
            unsigned short c = next_random();
            uint64_t d = next_random();
            uint32_t e = next_random();
            void *args[] = {&a, &out, &c, &d, &e};
            GPU(cuLaunchKernel(module[m].pack, 1, 1, 1, 1, 1, 1, 0, below(2) ? gpu_stream : 0, args, NULL));
            a = c = d = e = 0, out = 0;
            return;
        }
        default: {  // each output depends on two inputs, unless both are the same memory
            if (i == j || !n_out || !n_in) return;
            uint32_t salt = next_random();
            LAUNCH(module[m].stir, n_out, &out, &in, &n_out, &n_in, &salt);
            salt = n_in = n_out = 0, in = out = 0;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: stress SEED STEPS\n");
        return EXIT_USAGE;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    random_state = strtoull(argv[1], NULL, 10);
    int steps = atoi(argv[2]);
    scratch = malloc(LARGEST + 8);
    gpu_open();
    for (int i = 0; i < MODULES; i++) open_module(i);
    for (int i = 0; i < BUFFERS; i++) open_buffer(i);

    for (int step = 1; step <= steps; step++) {
        for (int calls = below(12); calls >= 0; calls--) {
            int i = below(BUFFERS), j = below(BUFFERS);
            CUdeviceptr at, from;
            size_t n;
            switch (below(16)) {
                case 0:
                    GPU(cuMemFree(buffer[i].at));
                    open_buffer(i);
                    break;
                case 1:
                    n = part(i, &at);
                    GPU(cuMemsetD8(at, (unsigned char)next_random(), n));
                    break;
                case 2:
                    if ((n = buffer[i].size / 4)) GPU(cuMemsetD32(buffer[i].at, (unsigned)next_random(), 1 + below(n)));
                    break;
                case 3:
                case 4:
                    n = part(i, &at);
                    upload(at, n);
                    break;
                case 5:
                case 6:
                    if (i == j) break;
                    n = part(i, &at);
                    if (n > buffer[j].size) n = buffer[j].size;
                    from = buffer[j].at + below(buffer[j].size - n + 1);
                    GPU(cuMemcpyDtoD(at, from, n));
                    break;
                case 7:
                    if (below(8)) break;
                    j = below(MODULES);
                    GPU(cuModuleUnload(module[j].module));
                    open_module(j);
                    break;
                case 8:
                    GPU(below(2) ? cuCtxSynchronize() : cuStreamSynchronize(gpu_stream));
                    break;
                default:
                    launch();
            }
        }
        CUdeviceptr at;
        size_t n = part(below(BUFFERS), &at);
        printf("step %d read %016llx\n", step, (unsigned long long)read_back(at, n));
    }
    // Everything counts in the end, not only what was read on the way.
    for (int i = 0; i < BUFFERS; i++) {
        printf("buffer %d of %zu bytes: %016llx\n", i, buffer[i].size,
               (unsigned long long)read_back(buffer[i].at, buffer[i].size));
        GPU(cuMemFree(buffer[i].at));
    }
    for (int i = 0; i < MODULES; i++) GPU(cuModuleUnload(module[i].module));
    gpu_close();
    printf("done\n");
    return 0;
}
