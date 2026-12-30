// A small CUDA program for deploy/virtax/check.sh. It keeps one number in GPU memory, and ten times a second it
// reads that back, writes a new one and counts in /tmp/probe. It exits when a call fails or a number is wrong.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static void *lib;

static void *find(const char *name) {
    void *f = dlsym(lib, name);
    if (f) return f;
    fprintf(stderr, "probe: %s\n", dlerror());
    exit(1);
}

static void ok(const char *what, int result) {
    if (!result) return;
    fprintf(stderr, "probe: %s returned %d\n", what, result);
    exit(1);
}

int main(void) {
    lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "probe: %s\n", dlerror());
        return 1;
    }
    int (*init)(unsigned) = find("cuInit");
    int (*create)(void **, unsigned, int) = find("cuCtxCreate_v2");
    int (*alloc)(unsigned long long *, size_t) = find("cuMemAlloc_v2");
    int (*fill)(unsigned long long, unsigned, size_t) = find("cuMemsetD32_v2");
    int (*fetch)(void *, unsigned long long, size_t) = find("cuMemcpyDtoH_v2");

    void *context;
    unsigned long long gpu;
    ok("cuInit", init(0));
    ok("cuCtxCreate", create(&context, 0, 0));
    ok("cuMemAlloc", alloc(&gpu, 8));
    ok("cuMemsetD32", fill(gpu, 0x5245, 1));
    ok("cuMemsetD32", fill(gpu + 4, 0, 1));
    for (unsigned count = 0;; count++) {
        unsigned got[2];
        ok("cuMemcpyDtoH", fetch(got, gpu, sizeof got));
        if (got[0] != 0x5245 || got[1] != count) {
            fprintf(stderr, "probe: read %x and %u, expected 5245 and %u\n", got[0], got[1], count);
            return 1;
        }
        ok("cuMemsetD32", fill(gpu + 4, count + 1, 1));
        FILE *file = fopen("/tmp/probe.new", "w");
        if (!file || fprintf(file, "%u\n", count) < 0 || fclose(file) || rename("/tmp/probe.new", "/tmp/probe")) {
            perror("probe: /tmp/probe");
            return 1;
        }
        usleep(100000);
    }
}
