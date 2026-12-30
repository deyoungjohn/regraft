// Runs one kernel again and again and prints what it computed each time.
// After a rebuild, `vary` cannot give the values already printed, so Regraft must stop.
//
// usage: vary vary|steady ROUNDS PAUSE_MS

#include "gpu.h"

#include <unistd.h>

extern const char kernels_ptx[];

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: vary vary|steady ROUNDS PAUSE_MS\n");
        return EXIT_USAGE;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    gpu_open();
    CUmodule module;
    CUfunction kernel;
    CUdeviceptr state;
    GPU(cuModuleLoadData(&module, kernels_ptx));
    GPU(cuModuleGetFunction(&kernel, module, argv[1]));
    GPU(cuMemAlloc(&state, 8));
    GPU(cuMemsetD8(state, 0, 8));
    int rounds = atoi(argv[2]), pause = atoi(argv[3]);
    for (int i = 1; i <= rounds; i++) {
        unsigned long long value;
        void *args[] = {&state};
        GPU(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, gpu_stream, args, NULL));
        GPU(cuMemcpyDtoH(&value, state, 8));
        printf("step %d value %016llx\n", i, value);
        usleep(pause * 1000);
    }
    GPU(cuMemFree(state));
    GPU(cuModuleUnload(module));
    gpu_close();
    printf("done\n");
    return 0;
}
