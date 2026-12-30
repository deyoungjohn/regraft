// GPU kernels of the transformer. `make ptx` turns this file into kernels.ptx.
//
// The result must be the same bytes on every run, so:
// - every output element is computed by one thread, in a fixed order, without atomics;
// - only +, *, /, fma and sqrt are used, which IEEE 754 rounds in exactly one way. exp and log are
//   built from them below, not taken from the GPU's approximate instructions.

#define KERNEL __attribute__((nvptx_kernel)) void
#define G __attribute__((address_space(1)))

typedef unsigned int u32;

static inline u32 thread_index(void) {
    return __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x();
}

static inline float fma_(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

static inline float from_bits(u32 u) {
    union { u32 u; float f; } x = {.u = u};
    return x.f;
}

static inline u32 to_bits(float f) {
    union { float f; u32 u; } x = {.f = f};
    return x.u;
}

// e^x for x <= 0. Returns 0 below the range of normal numbers.
static inline float exp_neg(float x) {
    if (!(x > -87.0f)) return 0.0f;
    int n = (int)(x * 1.44269504f - 0.5f);
    float r = fma_((float)n, -0.693145752f, x);
    r = fma_((float)n, -1.42860677e-6f, r);
    float p = 1.0f / 720;
    p = fma_(p, r, 1.0f / 120);
    p = fma_(p, r, 1.0f / 24);
    p = fma_(p, r, 1.0f / 6);
    p = fma_(p, r, 0.5f);
    p = fma_(p, r, 1.0f);
    p = fma_(p, r, 1.0f);
    return p * from_bits((u32)(n + 127) << 23);
}

// Natural logarithm of a normal number x >= 1.
static inline float log_pos(float x) {
    u32 bits = to_bits(x);
    int e = (int)(bits >> 23) - 127;
    float m = from_bits((bits & 0x7FFFFF) | 0x3F800000);
    if (m > 1.41421356f) {
        m = m * 0.5f;
        e = e + 1;
    }
    float s = (m - 1.0f) / (m + 1.0f), z = s * s;
    float p = 1.0f / 9;
    p = fma_(p, z, 1.0f / 7);
    p = fma_(p, z, 1.0f / 5);
    p = fma_(p, z, 1.0f / 3);
    p = fma_(p, z, 1.0f);
    return fma_((float)e, 0.693147181f, 2.0f * s * p);
}

// out[i,j] = sum over l of a[i*a_row + l*a_step] * b[l*b_step + j*b_col], plus out[i,j] if `add`.
// The strides also give the products with a transposed matrix that the backward pass needs.
KERNEL matmul(G float *out, const G float *a, const G float *b, u32 rows, u32 cols, u32 inner, u32 a_row,
              u32 a_step, u32 b_step, u32 b_col, u32 add) {
    u32 t = thread_index();
    if (t >= rows * cols) return;
    u32 i = t / cols, j = t % cols;
    float sum = add ? out[t] : 0.0f;
    for (u32 l = 0; l < inner; l++) sum = fma_(a[i * a_row + l * a_step], b[l * b_step + j * b_col], sum);
    out[t] = sum;
}

// x = token embedding + position embedding
KERNEL embed(G float *x, const G float *tok, const G float *pos, const G u32 *ids, u32 tokens, u32 context,
             u32 width) {
    u32 t = thread_index();
    if (t >= tokens * width) return;
    u32 i = t / width, c = t % width;
    x[t] = tok[ids[i] * width + c] + pos[(i % context) * width + c];
}

KERNEL embed_token_back(G float *dtok, const G float *dx, const G u32 *ids, u32 vocab, u32 tokens, u32 width) {
    u32 t = thread_index();
    if (t >= vocab * width) return;
    u32 v = t / width, c = t % width;
    float sum = dtok[t];
    for (u32 i = 0; i < tokens; i++)
        if (ids[i] == v) sum += dx[i * width + c];
    dtok[t] = sum;
}

KERNEL embed_position_back(G float *dpos, const G float *dx, u32 tokens, u32 context, u32 width) {
    u32 t = thread_index();
    if (t >= context * width) return;
    float sum = 0.0f;
    for (u32 i = t; i < tokens * width; i += context * width) sum += dx[i];
    dpos[t] = sum;
}

// n = gain * x / rms(x), for each token. `inv` keeps 1 / rms for the backward pass.
KERNEL norm(G float *n, G float *inv, const G float *x, const G float *gain, u32 tokens, u32 width) {
    u32 t = thread_index();
    if (t >= tokens) return;
    x += t * width;
    n += t * width;
    float sum = 0.0f;
    for (u32 c = 0; c < width; c++) sum = fma_(x[c], x[c], sum);
    float r = 1.0f / __builtin_sqrtf(sum / (float)width + 1e-6f);
    inv[t] = r;
    for (u32 c = 0; c < width; c++) n[c] = gain[c] * x[c] * r;
}

// Adds to dx, because the input of a norm also goes round it.
KERNEL norm_back(G float *dx, const G float *dn, const G float *inv, const G float *x, const G float *gain,
                 u32 tokens, u32 width) {
    u32 t = thread_index();
    if (t >= tokens) return;
    x += t * width;
    dn += t * width;
    dx += t * width;
    float r = inv[t], dot = 0.0f;
    for (u32 c = 0; c < width; c++) dot = fma_(x[c], gain[c] * dn[c], dot);
    float shared = dot * r * r * r / (float)width;
    for (u32 c = 0; c < width; c++) dx[c] = dx[c] + (gain[c] * dn[c] * r - x[c] * shared);
}

KERNEL norm_gain_back(G float *dgain, const G float *dn, const G float *inv, const G float *x, u32 tokens,
                      u32 width) {
    u32 c = thread_index();
    if (c >= width) return;
    float sum = 0.0f;
    for (u32 i = 0; i < tokens; i++) sum = fma_(dn[i * width + c], x[i * width + c] * inv[i], sum);
    dgain[c] = sum;
}

// Attention. `qkv` holds queries, keys and values side by side: tokens * (3 * width).
// `att` holds weights by sequence, head, query and key.

KERNEL attention_weights(G float *att, const G float *qkv, u32 sequences, u32 heads, u32 context, u32 width) {
    u32 t = thread_index();
    if (t >= sequences * heads * context) return;
    u32 i = t % context, h = t / context % heads, s = t / context / heads;
    u32 size = width / heads;
    float scale = 1.0f / __builtin_sqrtf((float)size);
    const G float *seq = qkv + s * context * 3 * width + h * size;
    const G float *q = seq + i * 3 * width;
    att += t * context;
    float top = -3.0e38f;
    for (u32 j = 0; j <= i; j++) {
        const G float *k = seq + j * 3 * width + width;
        float dot = 0.0f;
        for (u32 c = 0; c < size; c++) dot = fma_(q[c], k[c], dot);
        dot = dot * scale;
        att[j] = dot;
        if (dot > top) top = dot;
    }
    float sum = 0.0f;
    for (u32 j = 0; j <= i; j++) {
        float e = exp_neg(att[j] - top);
        att[j] = e;
        sum += e;
    }
    for (u32 j = 0; j < context; j++) att[j] = j <= i ? att[j] / sum : 0.0f;
}

KERNEL attention_mix(G float *out, const G float *att, const G float *qkv, u32 sequences, u32 heads, u32 context,
                     u32 width) {
    u32 t = thread_index();
    if (t >= sequences * context * width) return;
    u32 c = t % width, i = t / width % context, s = t / width / context;
    att += ((s * heads + c / (width / heads)) * context + i) * context;
    const G float *v = qkv + s * context * 3 * width + 2 * width + c;
    float sum = 0.0f;
    for (u32 j = 0; j <= i; j++) sum = fma_(att[j], v[j * 3 * width], sum);
    out[t] = sum;
}

// Gradient of the attention scores before softmax, already times the scale.
KERNEL attention_scores_back(G float *dscore, const G float *att, const G float *qkv, const G float *dout,
                             u32 sequences, u32 heads, u32 context, u32 width) {
    u32 t = thread_index();
    if (t >= sequences * heads * context) return;
    u32 i = t % context, h = t / context % heads, s = t / context / heads;
    u32 size = width / heads;
    float scale = 1.0f / __builtin_sqrtf((float)size);
    const G float *v = qkv + s * context * 3 * width + 2 * width + h * size;
    dout += (s * context + i) * width + h * size;
    att += t * context;
    dscore += t * context;
    float mean = 0.0f;
    for (u32 j = 0; j <= i; j++) {
        float dot = 0.0f;
        for (u32 c = 0; c < size; c++) dot = fma_(dout[c], v[j * 3 * width + c], dot);
        dscore[j] = dot;
        mean = fma_(att[j], dot, mean);
    }
    for (u32 j = 0; j < context; j++) dscore[j] = j <= i ? att[j] * (dscore[j] - mean) * scale : 0.0f;
}

KERNEL attention_qkv_back(G float *dqkv, const G float *dscore, const G float *att, const G float *qkv,
                          const G float *dout, u32 sequences, u32 heads, u32 context, u32 width) {
    u32 t = thread_index();
    if (t >= sequences * context * 3 * width) return;
    u32 c = t % width, part = t / width % 3, i = t / width / 3 % context, s = t / width / 3 / context;
    u32 plane = (s * heads + c / (width / heads)) * context * context;
    const G float *seq = qkv + s * context * 3 * width + c;
    float sum = 0.0f;
    if (part == 0) {
        for (u32 j = 0; j <= i; j++) sum = fma_(dscore[plane + i * context + j], seq[j * 3 * width + width], sum);
    } else if (part == 1) {
        for (u32 j = i; j < context; j++) sum = fma_(dscore[plane + j * context + i], seq[j * 3 * width], sum);
    } else {
        dout += s * context * width + c;
        for (u32 j = i; j < context; j++) sum = fma_(att[plane + j * context + i], dout[j * width], sum);
    }
    dqkv[t] = sum;
}

KERNEL add(G float *out, const G float *a, const G float *b, u32 count) {
    u32 t = thread_index();
    if (t < count) out[t] = a[t] + b[t];
}

KERNEL relu(G float *x, u32 count) {
    u32 t = thread_index();
    if (t < count && !(x[t] > 0.0f)) x[t] = 0.0f;
}

KERNEL relu_back(G float *dx, const G float *y, u32 count) {
    u32 t = thread_index();
    if (t < count && !(y[t] > 0.0f)) dx[t] = 0.0f;
}

// Loss of each token. Replaces the logits with their gradient for the mean loss.
KERNEL cross_entropy(G float *loss, G float *logits, const G u32 *targets, u32 tokens, u32 vocab) {
    u32 t = thread_index();
    if (t >= tokens) return;
    logits += t * vocab;
    u32 y = targets[t];
    float top = logits[0], sum = 0.0f;
    for (u32 v = 1; v < vocab; v++)
        if (logits[v] > top) top = logits[v];
    float below = top - logits[y];
    for (u32 v = 0; v < vocab; v++) {
        float e = exp_neg(logits[v] - top);
        logits[v] = e;
        sum += e;
    }
    loss[t] = below + log_pos(sum);
    for (u32 v = 0; v < vocab; v++) logits[v] = (logits[v] / sum - (v == y ? 1.0f : 0.0f)) / (float)tokens;
}

// `rate` already includes Adam's correction of the first moment, `fix2` is that of the second.
KERNEL adam(G float *p, const G float *g, G float *m, G float *v, u32 count, float rate, float fix2) {
    u32 t = thread_index();
    if (t >= count) return;
    float mt = fma_(0.9f, m[t], 0.1f * g[t]);
    float vt = fma_(0.99f, v[t], 0.01f * g[t] * g[t]);
    m[t] = mt;
    v[t] = vt;
    p[t] = p[t] - rate * mt / (__builtin_sqrtf(vt * fix2) + 1e-8f);
}
