#pragma once
// Shared index math for the CUDA kernel and its CPU emulation. No CUDA headers required.
#ifdef __CUDACC__
#define RI_KQ_INLINE __device__ __forceinline__
#else
#define RI_KQ_INLINE inline
#endif
namespace ri_kq {
RI_KQ_INLINE unsigned panel_bytes(unsigned type) { return type == 6 ? 1680 : type == 5 ? 1440 : 1184; }
RI_KQ_INLINE int code(const unsigned char* b, unsigned row, unsigned col, unsigned type) {
    const unsigned g = col / 4, p = col % 4;
    const unsigned nib = type == 6 ? 144 : 160;
    const unsigned v = b[nib + (g / 2) * 32 + row * 4 + p];
    int q = (g & 1) ? int(v >> 4) : int(v & 15);
    if (type == 5) q |= ((b[1184 + (g / 8) * 32 + row * 4 + p] >> (g % 8)) & 1) << 4;
    if (type == 6) q |= ((b[1168 + (g / 4) * 32 + row * 4 + p] >> (2 * (g % 4))) & 3) << 4;
    return q;
}
RI_KQ_INLINE unsigned load4(const unsigned char* p) {
#ifdef __CUDACC__
    return *reinterpret_cast<const unsigned*>(p); // packed vectors are four-byte aligned
#else
    return unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
#endif
}
RI_KQ_INLINE unsigned code4(const unsigned char* b, unsigned row, unsigned group, unsigned type) {
    const unsigned nib = type == 6 ? 144 : 160;
    unsigned q = (load4(b + nib + (group / 2) * 32 + row * 4) >> ((group & 1) * 4)) & 0x0f0f0f0fu;
    if (type == 5) q |= ((load4(b + 1184 + (group / 8) * 32 + row * 4) >> (group % 8)) & 0x01010101u) << 4;
    if (type == 6) q |= ((load4(b + 1168 + (group / 4) * 32 + row * 4) >> (2 * (group % 4))) & 0x03030303u) << 4;
    return q;
}
RI_KQ_INLINE int scale(const unsigned char* b, unsigned row, unsigned col, unsigned type) {
    return type == 6 ? int(static_cast<signed char>(b[16 + (col / 16) * 8 + row]))
                     : int(b[32 + (col / 32) * 8 + row]);
}
}
#undef RI_KQ_INLINE
