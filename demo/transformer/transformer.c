// Trains a small transformer that predicts the next character, on the CUDA driver API alone.
//
// Two runs with the same options on the same GPU and driver write the same bytes to --out.

#include "gpu.h"

#include <stdint.h>
#include <string.h>
#include <time.h>

extern const char kernels_ptx[];

typedef unsigned int u32;

enum { VOCAB = 128 };

static struct {
    u32 layers, width, heads, context, batch, steps, seed, log_every;
    const char *out, *data, *times;
} opt = {.layers = 4, .width = 160, .heads = 5, .context = 64, .batch = 6, .steps = 1000, .seed = 1, .log_every = 10};

static void usage(void) {
    fprintf(stderr, "usage: transformer --out FILE [--steps N] [--log-every N] [--seed N] [--data FILE] [--times FILE]\n"
                    "                   [--layers N] [--width N] [--heads N] [--context N] [--batch N]\n");
    exit(EXIT_USAGE);
}

static void parse(int argc, char **argv) {
    struct { const char *name; u32 *number; const char **text; } known[] = {
        {"--layers", &opt.layers, 0},   {"--width", &opt.width, 0}, {"--heads", &opt.heads, 0},
        {"--context", &opt.context, 0}, {"--batch", &opt.batch, 0}, {"--steps", &opt.steps, 0},
        {"--seed", &opt.seed, 0},       {"--log-every", &opt.log_every, 0},
        {"--out", 0, &opt.out},         {"--data", 0, &opt.data},   {"--times", 0, &opt.times},
    };
    for (int i = 1; i < argc; i += 2) {
        size_t k = 0;
        while (k < sizeof known / sizeof *known && strcmp(argv[i], known[k].name)) k++;
        if (k == sizeof known / sizeof *known || i + 1 == argc) usage();
        if (known[k].text) {
            *known[k].text = argv[i + 1];
            continue;
        }
        char *end;
        unsigned long n = strtoul(argv[i + 1], &end, 10);
        if (*end || end == argv[i + 1] || n == 0 || n > 10000000) usage();
        *known[k].number = (u32)n;
    }
    if (!opt.out || opt.width % opt.heads) usage();
}

static uint64_t random_state;

static uint64_t next_random(void) {  // SplitMix64
    uint64_t z = random_state += 0x9E3779B97F4A7C15u;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static FILE *open_file(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) {
        perror(path);
        exit(EXIT_USAGE);
    }
    return f;
}

static void close_file(FILE *f, const char *path) {
    if (ferror(f) | fclose(f)) {
        fprintf(stderr, "%s: write failed\n", path);
        exit(EXIT_USAGE);
    }
}

// Training text

static unsigned char *text;
static size_t text_len;

static void load_text(void) {
    if (opt.data) {
        FILE *f = open_file(opt.data, "rb");
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        rewind(f);
        text = malloc(size > 0 ? size : 1);
        text_len = fread(text, 1, size > 0 ? size : 0, f);
        fclose(f);
        for (size_t i = 0; i < text_len; i++) text[i] &= VOCAB - 1;
    } else {
        // Sums, such as "37+48=85". The model has to learn the format first, then to add.
        size_t space = 1 << 18;
        text = malloc(space);
        while (text_len + 32 < space) {
            u32 a = next_random() % 100, b = next_random() % 100;
            text_len += sprintf((char *)text + text_len, "%u+%u=%u\n", a, b, a + b);
        }
    }
    if (text_len < opt.context + 2) {
        fprintf(stderr, "the training text is too short\n");
        exit(EXIT_USAGE);
    }
}

// GPU memory

static size_t gpu_bytes;

static CUdeviceptr gpu_alloc(size_t bytes) {
    CUdeviceptr p;
    GPU(cuMemAlloc(&p, bytes));
    gpu_bytes += bytes;
    return p;
}

static CUdeviceptr floats(size_t count) { return gpu_alloc(count * 4); }

typedef struct {
    CUdeviceptr norm1, qkv, mix, norm2, up, down;
} Weights;

typedef struct {
    CUdeviceptr x1, n1, inv1, qkv, att, mix, x2, n2, inv2, hidden;
} Activations;

static CUmodule module;

static CUfunction kernel(const char *name) {
    CUfunction f;
    GPU(cuModuleGetFunction(&f, module, name));
    return f;
}

static CUfunction k_matmul, k_embed, k_embed_token_back, k_embed_position_back, k_norm, k_norm_back, k_norm_gain_back,
    k_attention_weights, k_attention_mix, k_attention_scores_back, k_attention_qkv_back, k_add, k_relu, k_relu_back,
    k_cross_entropy, k_adam;

static void load_kernels(void) {
    GPU(cuModuleLoadData(&module, kernels_ptx));
#define K(name) k_##name = kernel(#name)
    K(matmul), K(embed), K(embed_token_back), K(embed_position_back), K(norm), K(norm_back), K(norm_gain_back);
    K(attention_weights), K(attention_mix), K(attention_scores_back), K(attention_qkv_back);
    K(add), K(relu), K(relu_back), K(cross_entropy), K(adam);
#undef K
}

static void matmul(CUdeviceptr out, CUdeviceptr a, CUdeviceptr b, u32 rows, u32 cols, u32 inner, u32 a_row, u32 a_step,
                   u32 b_step, u32 b_col) {
    u32 add = 0;
    LAUNCH(k_matmul, rows * cols, &out, &a, &b, &rows, &cols, &inner, &a_row, &a_step, &b_step, &b_col, &add);
}

static u32 tokens;

// out = in * w, for a w of n by k
static void linear(CUdeviceptr out, CUdeviceptr in, CUdeviceptr w, u32 n, u32 k) {
    matmul(out, in, w, tokens, k, n, n, 1, k, 1);
}

// din = dout * transposed w
static void linear_back(CUdeviceptr din, CUdeviceptr dout, CUdeviceptr w, u32 n, u32 k) {
    matmul(din, dout, w, tokens, n, k, k, 1, 1, k);
}

// dw = transposed in * dout
static void linear_weight_back(CUdeviceptr dw, CUdeviceptr in, CUdeviceptr dout, u32 n, u32 k) {
    matmul(dw, in, dout, n, k, tokens, 1, n, k, 1);
}

static void norm(CUdeviceptr n, CUdeviceptr inv, CUdeviceptr x, CUdeviceptr gain) {
    LAUNCH(k_norm, tokens, &n, &inv, &x, &gain, &tokens, &opt.width);
}

static void norm_back(CUdeviceptr dx, CUdeviceptr dgain, CUdeviceptr dn, CUdeviceptr inv, CUdeviceptr x,
                      CUdeviceptr gain) {
    LAUNCH(k_norm_gain_back, opt.width, &dgain, &dn, &inv, &x, &tokens, &opt.width);
    LAUNCH(k_norm_back, tokens, &dx, &dn, &inv, &x, &gain, &tokens, &opt.width);
}

int main(int argc, char **argv) {
    parse(argc, argv);
    setvbuf(stdout, NULL, _IOLBF, 0);
    random_state = opt.seed;
    load_text();
    gpu_open();
    load_kernels();

    u32 d = opt.width, up = 4 * d, d3 = 3 * d, vocab = VOCAB;
    tokens = opt.batch * opt.context;

    // All weights are in one block, so that Adam is one launch and the result is one read.
    const size_t per_layer = 2 * (size_t)d + d * d3 + d * d + 2 * (size_t)d * up;
    const size_t count = (size_t)(vocab + opt.context + 1) * d + opt.layers * per_layer;
    if (count > 5000000) {
        fprintf(stderr, "the model has %zu parameters, more than 5 million\n", count);
        return EXIT_USAGE;
    }
    CUdeviceptr weights = floats(count), grads = floats(count), moment1 = floats(count), moment2 = floats(count);
    GPU(cuMemsetD32(moment1, 0, count));
    GPU(cuMemsetD8(moment2, 0, count * 4));

    // The gradient of a weight is at the same place in `grads`.
    const CUdeviceptr to_grad = grads - weights;
    CUdeviceptr token_table = weights, position_table = token_table + 4ull * vocab * d,
                last_gain = position_table + 4ull * opt.context * d, next = last_gain + 4ull * d;
    Weights *w = calloc(opt.layers, sizeof *w);
    Activations *a = calloc(opt.layers, sizeof *a);
    const size_t row = (size_t)tokens * d, att_size = (size_t)tokens * opt.heads * opt.context;
    for (u32 l = 0; l < opt.layers; l++) {
        w[l].norm1 = next, next += 4ull * d;
        w[l].norm2 = next, next += 4ull * d;
        w[l].qkv = next, next += 4ull * d * d3;
        w[l].mix = next, next += 4ull * d * d;
        w[l].up = next, next += 4ull * d * up;
        w[l].down = next, next += 4ull * up * d;
        a[l] = (Activations){floats(row),      floats(row), floats(tokens), floats(3 * row), floats(att_size),
                             floats(row),      floats(row), floats(row),    floats(tokens),  floats(4 * row)};
    }
    CUdeviceptr x_last = floats(row), n_last = floats(row), inv_last = floats(tokens);
    CUdeviceptr logits = floats((size_t)tokens * vocab), loss = floats(tokens);
    CUdeviceptr part = floats(row), dx = floats(row), dn = floats(row), dqkv = floats(3 * row);
    CUdeviceptr dscore = floats(att_size), dhidden = floats(4 * row);
    CUdeviceptr ids = gpu_alloc(4ull * tokens), targets = gpu_alloc(4ull * tokens);

    // Uniform start values. Gains start at 1, and the layers that write to the residual start small.
    float *host = malloc(count * 4);
    for (size_t i = 0; i < count; i++) host[i] = (float)(int)(next_random() >> 40) / 8388608.0f - 1.0f;
#define SCALE(at, n, f) \
    for (size_t i = ((at) - weights) / 4, e = i + (n); i < e; i++) host[i] = (f) == 0 ? 1.0f : host[i] * (f)
    SCALE(token_table, (size_t)(vocab + opt.context) * d, 0.05f);
    SCALE(last_gain, d, 0);
    for (u32 l = 0; l < opt.layers; l++) {
        SCALE(w[l].norm1, 2 * (size_t)d, 0);
        SCALE(w[l].qkv, (size_t)d * d3, 0.1f);
        SCALE(w[l].mix, (size_t)d * d, 0.02f);
        SCALE(w[l].up, (size_t)d * up, 0.1f);
        SCALE(w[l].down, (size_t)up * d, 0.02f);
    }
#undef SCALE
    GPU(cuMemcpyHtoD(weights, host, count * 4));

    printf("model: %u layers, width %u, %u heads, %zu parameters\n", opt.layers, d, opt.heads, count);
    printf("gpu memory: %.1f MB\n", gpu_bytes / 1e6);

    u32 *batch = malloc(8ull * tokens);
    float *losses = malloc(4ull * tokens);
    FILE *times = opt.times ? open_file(opt.times, "w") : NULL;
    double power1 = 1, power2 = 1, since = now_ms();
    u32 measured = 0;

    for (u32 step = 1; step <= opt.steps; step++) {
        for (u32 b = 0; b < opt.batch; b++) {
            size_t at = next_random() % (text_len - opt.context);
            for (u32 i = 0; i < opt.context; i++) {
                batch[b * opt.context + i] = text[at + i];
                batch[tokens + b * opt.context + i] = text[at + i + 1];
            }
        }
        GPU(cuMemcpyHtoD(ids, batch, 4ull * tokens));
        GPU(cuMemcpyHtoD(targets, batch + tokens, 4ull * tokens));

        // Forward
        u32 size = (u32)row, size4 = 4 * size, att_threads = tokens * opt.heads;
        LAUNCH(k_embed, size, &a[0].x1, &token_table, &position_table, &ids,
               &tokens, &opt.context, &d);
        for (u32 l = 0; l < opt.layers; l++) {
            CUdeviceptr after = l + 1 < opt.layers ? a[l + 1].x1 : x_last;
            norm(a[l].n1, a[l].inv1, a[l].x1, w[l].norm1);
            linear(a[l].qkv, a[l].n1, w[l].qkv, d, d3);
            LAUNCH(k_attention_weights, att_threads, &a[l].att, &a[l].qkv, &opt.batch, &opt.heads, &opt.context, &d);
            LAUNCH(k_attention_mix, size, &a[l].mix, &a[l].att, &a[l].qkv, &opt.batch, &opt.heads, &opt.context, &d);
            linear(part, a[l].mix, w[l].mix, d, d);
            LAUNCH(k_add, size, &a[l].x2, &a[l].x1, &part, &size);

            norm(a[l].n2, a[l].inv2, a[l].x2, w[l].norm2);
            linear(a[l].hidden, a[l].n2, w[l].up, d, up);
            LAUNCH(k_relu, size4, &a[l].hidden, &size4);
            linear(part, a[l].hidden, w[l].down, up, d);
            LAUNCH(k_add, size, &after, &a[l].x2, &part, &size);
        }
        norm(n_last, inv_last, x_last, last_gain);
        linear_back(logits, n_last, token_table, vocab, d);  // the token table is also the output layer
        LAUNCH(k_cross_entropy, tokens, &loss, &logits, &targets, &tokens, &vocab);

        // Backward. `dx` is the gradient of the residual stream.
        GPU(cuMemsetD8(dx, 0, 4 * row));
        linear_weight_back(token_table + to_grad, logits, n_last, vocab, d);
        linear(dn, logits, token_table, vocab, d);
        norm_back(dx, last_gain + to_grad, dn, inv_last, x_last, last_gain);
        for (u32 l = opt.layers; l-- > 0;) {
            linear_weight_back(w[l].down + to_grad, a[l].hidden, dx, up, d);
            linear_back(dhidden, dx, w[l].down, up, d);
            LAUNCH(k_relu_back, size4, &dhidden, &a[l].hidden, &size4);
            linear_weight_back(w[l].up + to_grad, a[l].n2, dhidden, d, up);
            linear_back(dn, dhidden, w[l].up, d, up);
            norm_back(dx, w[l].norm2 + to_grad, dn, a[l].inv2, a[l].x2, w[l].norm2);

            linear_weight_back(w[l].mix + to_grad, a[l].mix, dx, d, d);
            linear_back(part, dx, w[l].mix, d, d);
            LAUNCH(k_attention_scores_back, att_threads, &dscore, &a[l].att, &a[l].qkv, &part, &opt.batch, &opt.heads,
                   &opt.context, &d);
            LAUNCH(k_attention_qkv_back, 3 * size, &dqkv, &dscore, &a[l].att, &a[l].qkv, &part, &opt.batch, &opt.heads,
                   &opt.context, &d);
            linear_weight_back(w[l].qkv + to_grad, a[l].n1, dqkv, d, d3);
            linear_back(dn, dqkv, w[l].qkv, d, d3);
            norm_back(dx, w[l].norm1 + to_grad, dn, a[l].inv1, a[l].x1, w[l].norm1);
        }
        LAUNCH(k_embed_token_back, vocab * d, &(CUdeviceptr){token_table + to_grad}, &dx, &ids, &vocab, &tokens, &d);
        LAUNCH(k_embed_position_back, opt.context * d, &(CUdeviceptr){position_table + to_grad}, &dx, &tokens,
               &opt.context, &d);

        // Adam, with a short warm-up
        power1 *= 0.9f, power2 *= 0.99f;
        float rate = (float)(1e-3 * (step < 100 ? step / 100.0 : 1.0) / (1 - power1)), fix2 = (float)(1 / (1 - power2));
        u32 all = (u32)count;
        LAUNCH(k_adam, all, &weights, &grads, &moment1, &moment2, &all, &rate, &fix2);
        measured++;

        if (step % opt.log_every == 0 || step == 1 || step == opt.steps) {
            GPU(cuMemcpyDtoH(losses, loss, 4ull * tokens));
            double sum = 0;
            for (u32 i = 0; i < tokens; i++) sum += losses[i];
            printf("step %u loss %.6f\n", step, sum / tokens);
            if (times) {
                double t = now_ms();
                fprintf(times, "%u %u %.3f\n", step, measured, t - since);
                fflush(times);
                since = t;
                measured = 0;
            }
        }
    }

    GPU(cuStreamSynchronize(gpu_stream));
    GPU(cuMemcpyDtoH(host, weights, count * 4));
    FILE *out = open_file(opt.out, "wb");
    fwrite(host, 4, count, out);
    close_file(out, opt.out);
    if (times) close_file(times, opt.times);
    GPU(cuModuleUnload(module));
    gpu_close();
    printf("done: %zu bytes written\n", count * 4);
    return 0;
}
