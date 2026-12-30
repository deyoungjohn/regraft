// Loads libcuda.so.1 by name, as a CUDA program would, starts it and stays. It needs no GPU server.
// deploy/virtax/check.sh uses it to see that the shim is installed and hears Virtax's hooks.
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    int (*init)(unsigned) = lib ? (int (*)(unsigned))dlsym(lib, "cuInit") : NULL;
    if (!init) {
        fprintf(stderr, "probe: %s\n", dlerror());
        return 1;
    }
    int result = init(0);
    printf("probe: cuInit returned %d\n", result);
    fflush(stdout);
    while (result == 0) pause();
    return 1;
}
