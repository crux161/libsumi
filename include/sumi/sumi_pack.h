/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_pack.h
 * @brief C99 GPU packing & quantization: IEEE binary16, snorm/unorm vectors,
 *        RGB9E5 / R11G11B10F shared-exponent floats, octahedral normals,
 *        smallest-3 quaternion compression, and Morton codes.
 *
 * Strict ISO C99 (also valid C++17). No heap, stdio, OS headers, or
 * compiler-specific _Float16: binary16 is handled with bit-exact software
 * round-to-nearest-even, including zeros, subnormals, infinities and NaNs.
 */

#ifndef SUMI_PACK_H
#define SUMI_PACK_H

#include "sumi_c.h"

/* =================================================================================================
 * Bit-cast helpers (memcpy: strict-aliasing clean in C and C++)
 * ================================================================================================= */

SUMI_INLINE uint32_t sumi_f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
SUMI_INLINE float sumi_bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* =================================================================================================
 * IEEE-754 binary16 (round-to-nearest-even)
 * ================================================================================================= */

SUMI_INLINE uint16_t sumi_f32_to_f16(float f) {
    uint32_t x = sumi_f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t rawExp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    int32_t exp = (int32_t)rawExp - 127 + 15;

    if (rawExp == 0xFFu) {
        /* Inf / NaN: keep NaN non-zero (quiet bit set). */
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u); /* overflow -> infinity */
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign; /* underflow -> +/- zero */
        mant |= 0x800000u; /* restore implicit leading 1 */
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t roundBit = (mant >> (shift - 1)) & 1u;
        uint32_t sticky = (mant & ((1u << (shift - 1)) - 1u)) ? 1u : 0u;
        uint32_t sub = mant >> shift;
        sub += roundBit & (sticky | (sub & 1u)); /* ties to even */
        return (uint16_t)(sign | sub);
    }
    uint32_t roundBit = (mant >> 12) & 1u;
    uint32_t sticky = (mant & 0xFFFu) ? 1u : 0u;
    uint32_t h = ((uint32_t)exp << 10) | (mant >> 13);
    h += roundBit & (sticky | (h & 1u)); /* carry into exponent is intentional */
    return (uint16_t)(sign | h);
}

SUMI_INLINE float sumi_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 113; /* 127 - 15 + 1: normalize the subnormal */
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return sumi_bits_f32(out);
}

/* =================================================================================================
 * snorm / unorm vector packing (component 0 in the low bits)
 * ================================================================================================= */

SUMI_INLINE uint32_t sumi_pack_unorm8x4(sumi_vec4 v) {
    v = sumi_vec4_clamp(v, 0.0f, 1.0f);
    uint32_t x = (uint32_t)roundf(v.x * 255.0f);
    uint32_t y = (uint32_t)roundf(v.y * 255.0f);
    uint32_t z = (uint32_t)roundf(v.z * 255.0f);
    uint32_t w = (uint32_t)roundf(v.w * 255.0f);
    return x | (y << 8) | (z << 16) | (w << 24);
}
SUMI_INLINE sumi_vec4 sumi_unpack_unorm8x4(uint32_t p) {
    return sumi_vec4_scale(sumi_vec4_make((float)(p & 0xFFu), (float)((p >> 8) & 0xFFu),
                                          (float)((p >> 16) & 0xFFu), (float)((p >> 24) & 0xFFu)),
                           1.0f / 255.0f);
}
SUMI_INLINE uint32_t sumi_pack_snorm8x4(sumi_vec4 v) {
    v = sumi_vec4_clamp(v, -1.0f, 1.0f);
    uint32_t x = (uint32_t)((int32_t)roundf(v.x * 127.0f) & 0xFF);
    uint32_t y = (uint32_t)((int32_t)roundf(v.y * 127.0f) & 0xFF);
    uint32_t z = (uint32_t)((int32_t)roundf(v.z * 127.0f) & 0xFF);
    uint32_t w = (uint32_t)((int32_t)roundf(v.w * 127.0f) & 0xFF);
    return x | (y << 8) | (z << 16) | (w << 24);
}
SUMI_INLINE sumi_vec4 sumi_unpack_snorm8x4(uint32_t p) {
    /* defined sign extension, no implementation-defined casts */
    float x = (float)(((int32_t)((p & 0xFFu) ^ 0x80u)) - 128);
    float y = (float)(((int32_t)(((p >> 8) & 0xFFu) ^ 0x80u)) - 128);
    float z = (float)(((int32_t)(((p >> 16) & 0xFFu) ^ 0x80u)) - 128);
    float w = (float)(((int32_t)(((p >> 24) & 0xFFu) ^ 0x80u)) - 128);
    return sumi_vec4_clamp(sumi_vec4_scale(sumi_vec4_make(x, y, z, w), 1.0f / 127.0f), -1.0f, 1.0f);
}
SUMI_INLINE uint32_t sumi_pack_unorm16x2(sumi_vec2 v) {
    v = sumi_vec2_clamp(v, 0.0f, 1.0f);
    uint32_t x = (uint32_t)roundf(v.x * 65535.0f);
    uint32_t y = (uint32_t)roundf(v.y * 65535.0f);
    return x | (y << 16);
}
SUMI_INLINE sumi_vec2 sumi_unpack_unorm16x2(uint32_t p) {
    return sumi_vec2_scale(sumi_vec2_make((float)(p & 0xFFFFu), (float)(p >> 16)), 1.0f / 65535.0f);
}
SUMI_INLINE uint32_t sumi_pack_snorm16x2(sumi_vec2 v) {
    v = sumi_vec2_clamp(v, -1.0f, 1.0f);
    uint32_t x = (uint32_t)((int32_t)roundf(v.x * 32767.0f) & 0xFFFF);
    uint32_t y = (uint32_t)((int32_t)roundf(v.y * 32767.0f) & 0xFFFF);
    return x | (y << 16);
}
SUMI_INLINE sumi_vec2 sumi_unpack_snorm16x2(uint32_t p) {
    float x = (float)(((int32_t)((p & 0xFFFFu) ^ 0x8000u)) - 32768);
    float y = (float)(((int32_t)((p >> 16) ^ 0x8000u)) - 32768);
    return sumi_vec2_clamp(sumi_vec2_scale(sumi_vec2_make(x, y), 1.0f / 32767.0f), -1.0f, 1.0f);
}
SUMI_INLINE uint32_t sumi_pack_f16x2(sumi_vec2 v) {
    return (uint32_t)sumi_f32_to_f16(v.x) | ((uint32_t)sumi_f32_to_f16(v.y) << 16);
}
SUMI_INLINE sumi_vec2 sumi_unpack_f16x2(uint32_t p) {
    return sumi_vec2_make(sumi_f16_to_f32((uint16_t)(p & 0xFFFFu)), sumi_f16_to_f32((uint16_t)(p >> 16)));
}

/* =================================================================================================
 * RGB9E5 shared exponent (VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
 * =================================================================================================
 * value_c = mantissa_c * 2^(exp - 24), mantissa 9 bits, shared exponent 5 bits
 * (bits 27-31). No sign / inf / NaN: negatives clamp to 0, overflow to 65408. */

SUMI_INLINE uint32_t sumi_pack_rgb9e5(sumi_vec3 v) {
    float r = sumi_maxf(v.x, 0.0f);
    float g = sumi_maxf(v.y, 0.0f);
    float b = sumi_maxf(v.z, 0.0f);
    float maxc = sumi_maxf(r, sumi_maxf(g, b));
    if (!(maxc > 0.0f)) return 0u; /* also catches NaN */
    if (maxc > 65408.0f) {
        maxc = 65408.0f;
        r = sumi_minf(r, maxc); g = sumi_minf(g, maxc); b = sumi_minf(b, maxc);
    }
    int e;
    frexpf(maxc, &e); /* maxc = m * 2^e, m in [0.5, 1) */
    int be = e + 15;
    if (be < 0) be = 0;
    if (be > 31) be = 31;
    float scale = ldexpf(1.0f, 24 - be);
    uint32_t mr = (uint32_t)sumi_clampf(roundf(r * scale), 0.0f, 511.0f);
    uint32_t mg = (uint32_t)sumi_clampf(roundf(g * scale), 0.0f, 511.0f);
    uint32_t mb = (uint32_t)sumi_clampf(roundf(b * scale), 0.0f, 511.0f);
    return mr | (mg << 9) | (mb << 18) | ((uint32_t)be << 27);
}
SUMI_INLINE sumi_vec3 sumi_unpack_rgb9e5(uint32_t p) {
    int be = (int)(p >> 27);
    float scale = ldexpf(1.0f, be - 24);
    return sumi_vec3_make((float)(p & 0x1FFu) * scale,
                          (float)((p >> 9) & 0x1FFu) * scale,
                          (float)((p >> 18) & 0x1FFu) * scale);
}

/* =================================================================================================
 * R11G11B10_FLOAT (VK_FORMAT_B10G11R11_UFLOAT_PACK32)
 * =================================================================================================
 * R/G: 6-bit mantissa + 5-bit exponent (bias 15). B: 5-bit mantissa.
 * No sign / inf / NaN. Max R/G = 65024, max B = 64512. */

SUMI_INLINE uint32_t sumi__f32_to_f11(float f) {
    if (!(f > 0.0f)) return 0u;
    if (f > 65024.0f) f = 65024.0f;
    int e;
    float m = frexpf(f, &e);
    int be = e + 14; /* unbiased exp = e-1, biased = e-1+15 */
    if (be <= 0) {
        return (uint32_t)sumi_clampf(roundf(ldexpf(f, 20)), 0.0f, 63.0f);
    }
    uint32_t mant = (uint32_t)roundf((m * 2.0f - 1.0f) * 64.0f);
    if (mant == 64u) { mant = 0u; be++; }
    if (be >= 31) { be = 31; mant = 63u; }
    return ((uint32_t)be << 6) | mant;
}
SUMI_INLINE uint32_t sumi__f32_to_f10(float f) {
    if (!(f > 0.0f)) return 0u;
    if (f > 64512.0f) f = 64512.0f;
    int e;
    float m = frexpf(f, &e);
    int be = e + 14;
    if (be <= 0) {
        return (uint32_t)sumi_clampf(roundf(ldexpf(f, 19)), 0.0f, 31.0f);
    }
    uint32_t mant = (uint32_t)roundf((m * 2.0f - 1.0f) * 32.0f);
    if (mant == 32u) { mant = 0u; be++; }
    if (be >= 31) { be = 31; mant = 31u; }
    return ((uint32_t)be << 5) | mant;
}
SUMI_INLINE float sumi__f11_to_f32(uint32_t b) {
    uint32_t be = b >> 6;
    uint32_t mant = b & 63u;
    if (be == 0u) return ldexpf((float)mant, -20);
    return ldexpf((float)(64u + mant), (int)be - 21);
}
SUMI_INLINE float sumi__f10_to_f32(uint32_t b) {
    uint32_t be = b >> 5;
    uint32_t mant = b & 31u;
    if (be == 0u) return ldexpf((float)mant, -19);
    return ldexpf((float)(32u + mant), (int)be - 20);
}
SUMI_INLINE uint32_t sumi_pack_r11g11b10f(sumi_vec3 v) {
    return sumi__f32_to_f11(v.x) | (sumi__f32_to_f11(v.y) << 11) | (sumi__f32_to_f10(v.z) << 22);
}
SUMI_INLINE sumi_vec3 sumi_unpack_r11g11b10f(uint32_t p) {
    return sumi_vec3_make(sumi__f11_to_f32(p & 0x7FFu),
                          sumi__f11_to_f32((p >> 11) & 0x7FFu),
                          sumi__f10_to_f32((p >> 22) & 0x3FFu));
}

/* =================================================================================================
 * Octahedral unit-vector encoding (Cigolle et al. 2014)
 * =================================================================================================
 * Input must be unit length. Encoded point lies in [-1,1]^2. */

SUMI_INLINE sumi_vec2 sumi__sign_not_zero2(sumi_vec2 v) {
    return sumi_vec2_make(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
}
SUMI_INLINE sumi_vec2 sumi_oct_encode(sumi_vec3 n) {
    float l1 = fabsf(n.x) + fabsf(n.y) + fabsf(n.z);
    sumi_vec2 p = sumi_vec2_scale(sumi_vec2_make(n.x, n.y), 1.0f / l1);
    if (n.z < 0.0f) {
        sumi_vec2 w = sumi_vec2_make(1.0f - fabsf(p.y), 1.0f - fabsf(p.x));
        p = sumi_vec2_mul(w, sumi__sign_not_zero2(p));
    }
    return p;
}
SUMI_INLINE sumi_vec3 sumi_oct_decode(sumi_vec2 e) {
    sumi_vec3 n = sumi_vec3_make(e.x, e.y, 1.0f - fabsf(e.x) - fabsf(e.y));
    if (n.z < 0.0f) {
        sumi_vec2 w = sumi_vec2_make(1.0f - fabsf(n.y), 1.0f - fabsf(n.x));
        sumi_vec2 s = sumi__sign_not_zero2(sumi_vec2_make(n.x, n.y));
        n.x = w.x * s.x;
        n.y = w.y * s.y;
    }
    return sumi_vec3_normalize(n);
}
/* 16-bit quantized octahedral normal in a uint32 (two unorm16). */
SUMI_INLINE uint32_t sumi_oct_pack16(sumi_vec3 n) {
    sumi_vec2 e = sumi_oct_encode(n);
    uint32_t x = (uint32_t)sumi_clampf(roundf((e.x * 0.5f + 0.5f) * 65535.0f), 0.0f, 65535.0f);
    uint32_t y = (uint32_t)sumi_clampf(roundf((e.y * 0.5f + 0.5f) * 65535.0f), 0.0f, 65535.0f);
    return x | (y << 16);
}
SUMI_INLINE sumi_vec3 sumi_oct_unpack16(uint32_t p) {
    float x = (float)(p & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
    float y = (float)(p >> 16) * (2.0f / 65535.0f) - 1.0f;
    return sumi_oct_decode(sumi_vec2_make(x, y));
}

/* =================================================================================================
 * Smallest-3 quaternion compression (50 bits + sign bit in a uint64)
 * =================================================================================================
 * Layout: bits 0-1 = index of the dropped (largest-magnitude) component,
 * bits 2-49 = the other three components as int16 (x * 32767), in order,
 * bit 50 = sign of the dropped component.
 * The input is canonicalized to w >= 0 (q and -q are the same rotation), so
 * the w >= 0 convention survives the round trip exactly; the dropped
 * component is reconstructed as +/-sqrt(1 - sum(stored^2)). Max error < 1e-4. */

SUMI_INLINE uint64_t sumi_quat_pack_smallest3_u64(sumi_quat q) {
    q = sumi_quat_normalize(q);
    if (q.w < 0.0f) q = sumi_quat_scale(q, -1.0f);
    float c[4] = { q.x, q.y, q.z, q.w };
    if (c[3] == 0.0f) {
        /* w == 0 (180 deg): deterministic tie-break, make largest positive */
        int lg = 0;
        for (int i = 1; i < 3; ++i) if (fabsf(c[i]) > fabsf(c[lg])) lg = i;
        if (c[lg] < 0.0f) { c[0] = -c[0]; c[1] = -c[1]; c[2] = -c[2]; }
    }
    int largest = 0;
    for (int i = 1; i < 4; ++i) if (fabsf(c[i]) > fabsf(c[largest])) largest = i;
    uint64_t out = (uint64_t)largest;
    if (c[largest] < 0.0f) out |= (uint64_t)1 << 50;
    int shift = 2;
    for (int i = 0; i < 4; ++i) {
        if (i == largest) continue;
        int32_t s = (int32_t)sumi_clampf(roundf(c[i] * 32767.0f), -32767.0f, 32767.0f);
        out |= (uint64_t)(uint16_t)s << shift;
        shift += 16;
    }
    return out;
}
SUMI_INLINE sumi_quat sumi_quat_unpack_smallest3_u64(uint64_t p) {
    int largest = (int)(p & 3u);
    int negative = (int)((p >> 50) & 1u);
    float c[4];
    int shift = 2;
    for (int i = 0; i < 4; ++i) {
        if (i == largest) { c[i] = 0.0f; continue; }
        uint32_t u = (uint32_t)((p >> shift) & 0xFFFFu);
        int32_t s = (int32_t)(u ^ 0x8000u) - 32768;
        c[i] = (float)s / 32767.0f;
        shift += 16;
    }
    float d = c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
    float dropped = sqrtf(sumi_maxf(0.0f, 1.0f - d));
    c[largest] = negative ? -dropped : dropped;
    return sumi_quat_xyzw(c[0], c[1], c[2], c[3]);
}

/* =================================================================================================
 * Morton codes (bit interleaving)
 * ================================================================================================= */

SUMI_INLINE uint32_t sumi__morton_part1by1(uint32_t x) {
    x &= 0x0000FFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}
SUMI_INLINE uint32_t sumi__morton_compact1by1(uint32_t x) {
    x &= 0x55555555u;
    x = (x ^ (x >> 1)) & 0x33333333u;
    x = (x ^ (x >> 2)) & 0x0F0F0F0Fu;
    x = (x ^ (x >> 4)) & 0x00FF00FFu;
    x = (x ^ (x >> 8)) & 0x0000FFFFu;
    return x;
}
SUMI_INLINE uint32_t sumi_morton2_encode(uint16_t x, uint16_t y) {
    return sumi__morton_part1by1(x) | (sumi__morton_part1by1(y) << 1);
}
SUMI_INLINE void sumi_morton2_decode(uint32_t m, uint16_t * SUMI_RESTRICT x, uint16_t * SUMI_RESTRICT y) {
    *x = (uint16_t)sumi__morton_compact1by1(m);
    *y = (uint16_t)sumi__morton_compact1by1(m >> 1);
}

SUMI_INLINE uint32_t sumi__morton_part1by2(uint32_t x) {
    x &= 0x000003FFu;
    x = (x | (x << 16)) & 0x030000FFu;
    x = (x | (x << 8)) & 0x0300F00Fu;
    x = (x | (x << 4)) & 0x030C30C3u;
    x = (x | (x << 2)) & 0x09249249u;
    return x;
}
SUMI_INLINE uint32_t sumi__morton_compact1by2(uint32_t x) {
    x &= 0x09249249u;
    x = (x ^ (x >> 2)) & 0x030C30C3u;
    x = (x ^ (x >> 4)) & 0x0300F00Fu;
    x = (x ^ (x >> 8)) & 0x030000FFu;
    x = (x ^ (x >> 16)) & 0x000003FFu;
    return x;
}
/* 3D with 10-bit coordinates (x,y,z < 1024) in a uint32. */
SUMI_INLINE uint32_t sumi_morton3_encode10(uint16_t x, uint16_t y, uint16_t z) {
    return sumi__morton_part1by2(x) | (sumi__morton_part1by2(y) << 1) | (sumi__morton_part1by2(z) << 2);
}
SUMI_INLINE void sumi_morton3_decode10(uint32_t m, uint16_t * SUMI_RESTRICT x, uint16_t * SUMI_RESTRICT y, uint16_t * SUMI_RESTRICT z) {
    *x = (uint16_t)sumi__morton_compact1by2(m);
    *y = (uint16_t)sumi__morton_compact1by2(m >> 1);
    *z = (uint16_t)sumi__morton_compact1by2(m >> 2);
}

SUMI_INLINE uint64_t sumi__morton_part1by2_64(uint64_t x) {
    x &= 0x001FFFFFu;
    x = (x | (x << 32)) & 0x1F00000000FFFFu;
    x = (x | (x << 16)) & 0x1F0000FF0000FFu;
    x = (x | (x << 8)) & 0x100F00F00F00F00Fu;
    x = (x | (x << 4)) & 0x10C30C30C30C30C3u;
    x = (x | (x << 2)) & 0x1249249249249249u;
    return x;
}
SUMI_INLINE uint64_t sumi__morton_compact1by2_64(uint64_t x) {
    x &= 0x1249249249249249u;
    x = (x ^ (x >> 2)) & 0x10C30C30C30C30C3u;
    x = (x ^ (x >> 4)) & 0x100F00F00F00F00Fu;
    x = (x ^ (x >> 8)) & 0x1F0000FF0000FFu;
    x = (x ^ (x >> 16)) & 0x1F00000000FFFFu;
    x = (x ^ (x >> 32)) & 0x001FFFFFu;
    return x;
}
/* 3D with 21-bit coordinates (x,y,z < 2^21) in a uint64. */
SUMI_INLINE uint64_t sumi_morton3_encode21(uint32_t x, uint32_t y, uint32_t z) {
    return sumi__morton_part1by2_64(x) | (sumi__morton_part1by2_64(y) << 1) | (sumi__morton_part1by2_64(z) << 2);
}
SUMI_INLINE void sumi_morton3_decode21(uint64_t m, uint32_t * SUMI_RESTRICT x, uint32_t * SUMI_RESTRICT y, uint32_t * SUMI_RESTRICT z) {
    *x = (uint32_t)sumi__morton_compact1by2_64(m);
    *y = (uint32_t)sumi__morton_compact1by2_64(m >> 1);
    *z = (uint32_t)sumi__morton_compact1by2_64(m >> 2);
}

#endif /* SUMI_PACK_H */
