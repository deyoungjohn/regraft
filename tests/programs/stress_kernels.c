// Kernels of stress.c. `make ptx` turns this file into stress.ptx.

#define KERNEL __attribute__((nvptx_kernel)) void
#define G __attribute__((address_space(1)))
#define ID(name, axis) __nvvm_read_ptx_sreg_##name##_##axis()

typedef unsigned int u32;
typedef unsigned long long u64;

// stress.c replaces the number 1000003 in the PTX text, so it must stay visible there.
KERNEL stir(G u32 *out, const G u32 *in, u32 n_out, u32 n_in, u32 salt) {
    u32 i = ID(ctaid, x) * ID(ntid, x) + ID(tid, x);
    if (i >= n_out) return;
    out[i] = out[i] * 1000003u + (in[i % n_in] ^ (i + salt));
}

KERNEL shape(G u32 *out) {
    u32 x = ID(ctaid, x) * ID(ntid, x) + ID(tid, x), nx = ID(nctaid, x) * ID(ntid, x);
    u32 y = ID(ctaid, y) * ID(ntid, y) + ID(tid, y), ny = ID(nctaid, y) * ID(ntid, y);
    u32 z = ID(ctaid, z) * ID(ntid, z) + ID(tid, z);
    out[(z * ny + y) * nx + x] = ID(ctaid, x) | ID(ctaid, y) << 4 | ID(ctaid, z) << 8 | ID(tid, x) << 12 |
                                 ID(tid, y) << 16 | ID(tid, z) << 20;
}

// Buffers are aligned to 256 bytes, so 8-byte writes are safe.
KERNEL pack(unsigned char a, G u64 *out, unsigned short c, u64 d, u32 e) {
    out[0] = a;
    out[1] = c;
    out[2] = d;
    out[3] = e;
}
