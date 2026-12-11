/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_fields.h
 * @brief C99 procedural field & sampling layer: deterministic PCG integer
 *        hashes, gradient Perlin (2/3/4D) with analytic derivatives, simplex
 *        (2/3D), tileable Worley/Perlin, FBM, divergence-free curl noise
 *        (Bridson et al. 2007), limited tricubic grid sampling, splines, and
 *        QMC sequences (Van der Corput, Halton, R2, Sobol, Cranley-Patterson).
 *
 * Strict ISO C99 (also valid C++17). Zero allocations, zero OS headers,
 * deterministic across platforms: all randomness comes from integer hashes
 * (no float-fract hashes), so results are bit-identical on CPU/CUDA and do
 * not drift at large coordinates (tested at 1e6).
 *
 * Grid layout for samplers: row-major x-fastest, index = x + nx*(y + ny*z).
 * Clamped samplers map uvw in [0,1] to [0, n-1]; periodic samplers map to
 * [0, n) with wraparound.
 */

#ifndef SUMI_FIELDS_H
#define SUMI_FIELDS_H

#include "sumi_c.h"
#include <string.h> /* memcpy: aliasing-clean bit casts */
#include <math.h>

/* =================================================================================================
 * Deterministic integer hashes (PCG family, O'Neill 2014)
 * ================================================================================================= */

SUMI_INLINE uint32_t sumi__f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* PCG XSH-RR output permutation applied to an LCG-stepped state. */
SUMI_INLINE uint32_t sumi_hash_u32(uint32_t x) {
    uint32_t state = x * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
/* PCG2D/3D/4D: chained PCG mixing (order-sensitive, seed-friendly). */
SUMI_INLINE uint32_t sumi_hash_uvec2(sumi_uvec2 v) {
    uint32_t h = sumi_hash_u32(v.x ^ 0x9E3779B9u);
    return sumi_hash_u32(h ^ v.y);
}
SUMI_INLINE uint32_t sumi_hash_uvec3(sumi_uvec3 v) {
    uint32_t h = sumi_hash_u32(v.x ^ 0x9E3779B9u);
    h = sumi_hash_u32(h ^ v.y);
    return sumi_hash_u32(h ^ v.z);
}
SUMI_INLINE uint32_t sumi_hash_uvec4(sumi_uvec4 v) {
    uint32_t h = sumi_hash_u32(v.x ^ 0x9E3779B9u);
    h = sumi_hash_u32(h ^ v.y);
    h = sumi_hash_u32(h ^ v.z);
    return sumi_hash_u32(h ^ v.w);
}
/* Seeded float hashes in [0,1). Float inputs are hashed by bit pattern, so
 * quality does not drift at large world coordinates. Top 24 bits -> float
 * keeps every result exactly representable. */
SUMI_INLINE float sumi_hash_f32(float x, uint32_t seed) {
    uint32_t h = sumi_hash_u32(sumi__f32_bits(x) ^ seed);
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}
SUMI_INLINE float sumi_hash_vec2(sumi_vec2 p, uint32_t seed) {
    sumi_uvec2 u = { sumi__f32_bits(p.x), sumi__f32_bits(p.y) };
    uint32_t h = sumi_hash_u32(sumi_hash_uvec2(u) ^ seed);
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}
SUMI_INLINE float sumi_hash_vec3(sumi_vec3 p, uint32_t seed) {
    sumi_uvec3 u = { sumi__f32_bits(p.x), sumi__f32_bits(p.y), sumi__f32_bits(p.z) };
    uint32_t h = sumi_hash_u32(sumi_hash_uvec3(u) ^ seed);
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}
SUMI_INLINE float sumi_hash_vec4(sumi_vec4 p, uint32_t seed) {
    sumi_uvec4 u = { sumi__f32_bits(p.x), sumi__f32_bits(p.y), sumi__f32_bits(p.z), sumi__f32_bits(p.w) };
    uint32_t h = sumi_hash_u32(sumi_hash_uvec4(u) ^ seed);
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

/* =================================================================================================
 * Internals: fade, gradients, lattice hashing
 * ================================================================================================= */

/* Quintic fade 6t^5 - 15t^4 + 10t^3 (C2 at cell boundaries). */
SUMI_INLINE float sumi__fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
SUMI_INLINE float sumi__fade_d(float t) { return 30.0f * t * t * (t * (t - 2.0f) + 1.0f); }
SUMI_INLINE double sumi__fade_d64(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
SUMI_INLINE double sumi__fade_d64_d(double t) { return 30.0 * t * t * (t * (t - 2.0) + 1.0); }

SUMI_INLINE int32_t sumi__imod(int32_t a, int32_t b) { return ((a % b) + b) % b; }

/* 8 gradient directions for 2D (axis + diagonal). */
SUMI_INLINE sumi_vec2 sumi__grad2(uint32_t h) {
    static const float g[8][2] = {
        { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 },
        { 1, 1 }, { -1, 1 }, { 1, -1 }, { -1, -1 }
    };
    uint32_t i = h & 7u;
    return sumi_vec2_make(g[i][0], g[i][1]);
}
/* 12 gradient directions for 3D (cube edges, classic improved Perlin). */
SUMI_INLINE sumi_vec3 sumi__grad3(uint32_t h) {
    static const float g[12][3] = {
        { 1, 1, 0 }, { -1, 1, 0 }, { 1, -1, 0 }, { -1, -1, 0 },
        { 1, 0, 1 }, { -1, 0, 1 }, { 1, 0, -1 }, { -1, 0, -1 },
        { 0, 1, 1 }, { 0, -1, 1 }, { 0, 1, -1 }, { 0, -1, -1 }
    };
    uint32_t i = h % 12u;
    return sumi_vec3_make(g[i][0], g[i][1], g[i][2]);
}
/* 32 gradient directions for 4D: one zero component, three +/-1. */
SUMI_INLINE sumi_vec4 sumi__grad4(uint32_t h) {
    uint32_t zero = (h >> 3) & 3u;
    float c[4];
    uint32_t bit = 0;
    for (int i = 0; i < 4; ++i) {
        if ((uint32_t)i == zero) { c[i] = 0.0f; }
        else { c[i] = (h & (1u << bit)) ? -1.0f : 1.0f; bit++; }
    }
    return sumi_vec4_make(c[0], c[1], c[2], c[3]);
}

SUMI_INLINE uint32_t sumi__lattice2(int32_t x, int32_t y, uint32_t seed) {
    sumi_uvec2 u = { (uint32_t)x, (uint32_t)y };
    return sumi_hash_u32(sumi_hash_uvec2(u) ^ seed);
}
SUMI_INLINE uint32_t sumi__lattice3(int32_t x, int32_t y, int32_t z, uint32_t seed) {
    sumi_uvec3 u = { (uint32_t)x, (uint32_t)y, (uint32_t)z };
    return sumi_hash_u32(sumi_hash_uvec3(u) ^ seed);
}
SUMI_INLINE uint32_t sumi__lattice4(int32_t x, int32_t y, int32_t z, int32_t w, uint32_t seed) {
    sumi_uvec4 u = { (uint32_t)x, (uint32_t)y, (uint32_t)z, (uint32_t)w };
    return sumi_hash_u32(sumi_hash_uvec4(u) ^ seed);
}

/* =================================================================================================
 * Gradient Perlin noise (true gradient noise) with quintic fade
 * =================================================================================================
 * perlin2_deriv returns (value, d/dx, d/dy); perlin3_deriv returns
 * (value, d/dx, d/dy, d/dz). Derivatives are analytic (fade' + gradient
 * terms), not finite differences. */

SUMI_INLINE sumi_vec3 sumi_perlin2_deriv(sumi_vec2 p, uint32_t seed) {
    float fx = floorf(p.x), fy = floorf(p.y);
    int32_t ix = (int32_t)fx, iy = (int32_t)fy;
    float x = p.x - fx, y = p.y - fy;
    float u = sumi__fade(x), v = sumi__fade(y);
    float du = sumi__fade_d(x), dv = sumi__fade_d(y);

    sumi_vec2 g00 = sumi__grad2(sumi__lattice2(ix,     iy,     seed));
    sumi_vec2 g10 = sumi__grad2(sumi__lattice2(ix + 1, iy,     seed));
    sumi_vec2 g01 = sumi__grad2(sumi__lattice2(ix,     iy + 1, seed));
    sumi_vec2 g11 = sumi__grad2(sumi__lattice2(ix + 1, iy + 1, seed));

    float n00 = g00.x * x       + g00.y * y;
    float n10 = g10.x * (x - 1) + g10.y * y;
    float n01 = g01.x * x       + g01.y * (y - 1);
    float n11 = g11.x * (x - 1) + g11.y * (y - 1);

    float nx0 = n00 + u * (n10 - n00);
    float nx1 = n01 + u * (n11 - n01);
    float val = nx0 + v * (nx1 - nx0);

    float gx0 = g00.x + u * (g10.x - g00.x);
    float gx1 = g01.x + u * (g11.x - g01.x);
    float gy0 = g00.y + u * (g10.y - g00.y);
    float gy1 = g01.y + u * (g11.y - g01.y);

    float dx = du * ((1.0f - v) * (n10 - n00) + v * (n11 - n01)) + (gx0 + v * (gx1 - gx0));
    float dy = dv * ((1.0f - u) * (n01 - n00) + u * (n11 - n10)) + (gy0 + v * (gy1 - gy0));
    return sumi_vec3_make(val, dx, dy);
}
SUMI_INLINE float sumi_perlin2(sumi_vec2 p, uint32_t seed) { return sumi_perlin2_deriv(p, seed).x; }

/* Internal 3D core; period components > 0 wrap the lattice (tileable). */
SUMI_INLINE sumi_vec4 sumi__perlin3_core(sumi_vec3 p, uint32_t seed, sumi_ivec3 period) {
    float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    int32_t ix = (int32_t)fx, iy = (int32_t)fy, iz = (int32_t)fz;
    float x = p.x - fx, y = p.y - fy, z = p.z - fz;
    float u = sumi__fade(x), v = sumi__fade(y), w = sumi__fade(z);
    float du = sumi__fade_d(x), dv = sumi__fade_d(y), dw = sumi__fade_d(z);

    int32_t x0 = ix, x1 = ix + 1, y0 = iy, y1 = iy + 1, z0 = iz, z1 = iz + 1;
    if (period.x > 0) { x0 = sumi__imod(x0, period.x); x1 = sumi__imod(x1, period.x); }
    if (period.y > 0) { y0 = sumi__imod(y0, period.y); y1 = sumi__imod(y1, period.y); }
    if (period.z > 0) { z0 = sumi__imod(z0, period.z); z1 = sumi__imod(z1, period.z); }

    sumi_vec3 g000 = sumi__grad3(sumi__lattice3(x0, y0, z0, seed));
    sumi_vec3 g100 = sumi__grad3(sumi__lattice3(x1, y0, z0, seed));
    sumi_vec3 g010 = sumi__grad3(sumi__lattice3(x0, y1, z0, seed));
    sumi_vec3 g110 = sumi__grad3(sumi__lattice3(x1, y1, z0, seed));
    sumi_vec3 g001 = sumi__grad3(sumi__lattice3(x0, y0, z1, seed));
    sumi_vec3 g101 = sumi__grad3(sumi__lattice3(x1, y0, z1, seed));
    sumi_vec3 g011 = sumi__grad3(sumi__lattice3(x0, y1, z1, seed));
    sumi_vec3 g111 = sumi__grad3(sumi__lattice3(x1, y1, z1, seed));

    float xm1 = x - 1.0f, ym1 = y - 1.0f, zm1 = z - 1.0f;
    float n000 = g000.x * x    + g000.y * y    + g000.z * z;
    float n100 = g100.x * xm1  + g100.y * y    + g100.z * z;
    float n010 = g010.x * x    + g010.y * ym1  + g010.z * z;
    float n110 = g110.x * xm1  + g110.y * ym1  + g110.z * z;
    float n001 = g001.x * x    + g001.y * y    + g001.z * zm1;
    float n101 = g101.x * xm1  + g101.y * y    + g101.z * zm1;
    float n011 = g011.x * x    + g011.y * ym1  + g011.z * zm1;
    float n111 = g111.x * xm1  + g111.y * ym1  + g111.z * zm1;

    float nx00 = n000 + u * (n100 - n000);
    float nx10 = n010 + u * (n110 - n010);
    float nx01 = n001 + u * (n101 - n001);
    float nx11 = n011 + u * (n111 - n011);
    float nxy0 = nx00 + v * (nx10 - nx00);
    float nxy1 = nx01 + v * (nx11 - nx01);
    float val = nxy0 + w * (nxy1 - nxy0);

    /* d(val)/du at fixed v,w */
    float dval_du = (1.0f - v) * ((1.0f - w) * (n100 - n000) + w * (n101 - n001))
                  + v * ((1.0f - w) * (n110 - n010) + w * (n111 - n011));
    float dval_dv = (1.0f - u) * ((1.0f - w) * (n010 - n000) + w * (n011 - n001))
                  + u * ((1.0f - w) * (n110 - n100) + w * (n111 - n101));
    float dval_dw = (1.0f - u) * ((1.0f - v) * (n001 - n000) + v * (n011 - n010))
                  + u * ((1.0f - v) * (n101 - n100) + v * (n111 - n110));

    /* explicit gradient-part trilinear mixes */
    float gx00 = g000.x + u * (g100.x - g000.x);
    float gx10 = g010.x + u * (g110.x - g010.x);
    float gx01 = g001.x + u * (g101.x - g001.x);
    float gx11 = g011.x + u * (g111.x - g011.x);
    float gxy0 = gx00 + v * (gx10 - gx00);
    float gxy1 = gx01 + v * (gx11 - gx01);
    float ex = gxy0 + w * (gxy1 - gxy0);

    float gy00 = g000.y + u * (g100.y - g000.y);
    float gy10 = g010.y + u * (g110.y - g010.y);
    float gy01 = g001.y + u * (g101.y - g001.y);
    float gy11 = g011.y + u * (g111.y - g011.y);
    float gyx0 = gy00 + v * (gy10 - gy00);
    float gyx1 = gy01 + v * (gy11 - gy01);
    float ey = gyx0 + w * (gyx1 - gyx0);

    float gz00 = g000.z + u * (g100.z - g000.z);
    float gz10 = g010.z + u * (g110.z - g010.z);
    float gz01 = g001.z + u * (g101.z - g001.z);
    float gz11 = g011.z + u * (g111.z - g011.z);
    float gzx0 = gz00 + v * (gz10 - gz00);
    float gzx1 = gz01 + v * (gz11 - gz01);
    float ez = gzx0 + w * (gzx1 - gzx0);

    return sumi_vec4_make(val, du * dval_du + ex, dv * dval_dv + ey, dw * dval_dw + ez);
}
SUMI_INLINE sumi_vec4 sumi_perlin3_deriv(sumi_vec3 p, uint32_t seed) {
    sumi_ivec3 no_period = { 0, 0, 0 };
    return sumi__perlin3_core(p, seed, no_period);
}
SUMI_INLINE float sumi_perlin3(sumi_vec3 p, uint32_t seed) { return sumi_perlin3_deriv(p, seed).x; }

SUMI_INLINE float sumi_perlin4(sumi_vec4 p, uint32_t seed) {
    float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z), fw = floorf(p.w);
    int32_t ix = (int32_t)fx, iy = (int32_t)fy, iz = (int32_t)fz, iw = (int32_t)fw;
    float x = p.x - fx, y = p.y - fy, z = p.z - fz, w = p.w - fw;
    float u = sumi__fade(x), v = sumi__fade(y), s = sumi__fade(z), t = sumi__fade(w);

    float n[16];
    for (int c = 0; c < 16; ++c) {
        int32_t cx = ix + (c & 1), cy = iy + ((c >> 1) & 1);
        int32_t cz = iz + ((c >> 2) & 1), cw = iw + ((c >> 3) & 1);
        sumi_vec4 g = sumi__grad4(sumi__lattice4(cx, cy, cz, cw, seed));
        n[c] = g.x * (x - (float)(c & 1)) + g.y * (y - (float)((c >> 1) & 1))
             + g.z * (z - (float)((c >> 2) & 1)) + g.w * (w - (float)((c >> 3) & 1));
    }
    /* separable quadrilinear blend */
    float a[8];
    for (int i = 0; i < 8; ++i) a[i] = n[2 * i] + u * (n[2 * i + 1] - n[2 * i]);
    float b[4];
    for (int i = 0; i < 4; ++i) b[i] = a[2 * i] + v * (a[2 * i + 1] - a[2 * i]);
    float c2[2];
    for (int i = 0; i < 2; ++i) c2[i] = b[2 * i] + s * (b[2 * i + 1] - b[2 * i]);
    return c2[0] + t * (c2[1] - c2[0]);
}

/* =================================================================================================
 * Simplex noise (clean-room, seeded)
 * ================================================================================================= */

SUMI_INLINE float sumi_simplex2(sumi_vec2 p, uint32_t seed) {
    const float F2 = 0.3660254037844386f;  /* (sqrt(3)-1)/2 */
    const float G2 = 0.21132486540518713f; /* (3-sqrt(3))/6 */
    float sk = (p.x + p.y) * F2;
    int32_t i = (int32_t)floorf(p.x + sk), j = (int32_t)floorf(p.y + sk);
    float t = (float)(i + j) * G2;
    float x0 = p.x - ((float)i - t), y0 = p.y - ((float)j - t);
    int32_t i1 = x0 > y0 ? 1 : 0, j1 = 1 - i1;
    float x1 = x0 - (float)i1 + G2, y1 = y0 - (float)j1 + G2;
    float x2 = x0 - 1.0f + 2.0f * G2, y2 = y0 - 1.0f + 2.0f * G2;

    sumi_vec2 g0 = sumi__grad2(sumi__lattice2(i, j, seed));
    sumi_vec2 g1 = sumi__grad2(sumi__lattice2(i + i1, j + j1, seed));
    sumi_vec2 g2 = sumi__grad2(sumi__lattice2(i + 1, j + 1, seed));

    float n = 0.0f;
    float t0 = 0.5f - x0 * x0 - y0 * y0;
    if (t0 > 0.0f) { t0 *= t0; n += t0 * t0 * (g0.x * x0 + g0.y * y0); }
    float t1 = 0.5f - x1 * x1 - y1 * y1;
    if (t1 > 0.0f) { t1 *= t1; n += t1 * t1 * (g1.x * x1 + g1.y * y1); }
    float t2 = 0.5f - x2 * x2 - y2 * y2;
    if (t2 > 0.0f) { t2 *= t2; n += t2 * t2 * (g2.x * x2 + g2.y * y2); }
    return 70.0f * n;
}

SUMI_INLINE float sumi_simplex3(sumi_vec3 p, uint32_t seed) {
    const float F3 = 1.0f / 3.0f, G3 = 1.0f / 6.0f;
    float sk = (p.x + p.y + p.z) * F3;
    int32_t i = (int32_t)floorf(p.x + sk), j = (int32_t)floorf(p.y + sk), k = (int32_t)floorf(p.z + sk);
    float t = (float)(i + j + k) * G3;
    float x0 = p.x - ((float)i - t), y0 = p.y - ((float)j - t), z0 = p.z - ((float)k - t);

    int32_t i1, j1, k1, i2, j2, k2;
    if (x0 >= y0) {
        if (y0 >= z0)      { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
        else if (x0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1; }
        else               { i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1; }
    } else {
        if (y0 < z0)       { i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1; }
        else if (x0 < z0)  { i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1; }
        else               { i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
    }
    float x1 = x0 - (float)i1 + G3, y1 = y0 - (float)j1 + G3, z1 = z0 - (float)k1 + G3;
    float x2 = x0 - (float)i2 + 2.0f * G3, y2 = y0 - (float)j2 + 2.0f * G3, z2 = z0 - (float)k2 + 2.0f * G3;
    float x3 = x0 - 1.0f + 3.0f * G3, y3 = y0 - 1.0f + 3.0f * G3, z3 = z0 - 1.0f + 3.0f * G3;

    sumi_vec3 g0 = sumi__grad3(sumi__lattice3(i, j, k, seed));
    sumi_vec3 g1 = sumi__grad3(sumi__lattice3(i + i1, j + j1, k + k1, seed));
    sumi_vec3 g2 = sumi__grad3(sumi__lattice3(i + i2, j + j2, k + k2, seed));
    sumi_vec3 g3 = sumi__grad3(sumi__lattice3(i + 1, j + 1, k + 1, seed));

    float n = 0.0f;
    float t0 = 0.6f - x0 * x0 - y0 * y0 - z0 * z0;
    if (t0 > 0.0f) { t0 *= t0; n += t0 * t0 * (g0.x * x0 + g0.y * y0 + g0.z * z0); }
    float t1 = 0.6f - x1 * x1 - y1 * y1 - z1 * z1;
    if (t1 > 0.0f) { t1 *= t1; n += t1 * t1 * (g1.x * x1 + g1.y * y1 + g1.z * z1); }
    float t2 = 0.6f - x2 * x2 - y2 * y2 - z2 * z2;
    if (t2 > 0.0f) { t2 *= t2; n += t2 * t2 * (g2.x * x2 + g2.y * y2 + g2.z * z2); }
    float t3 = 0.6f - x3 * x3 - y3 * y3 - z3 * z3;
    if (t3 > 0.0f) { t3 *= t3; n += t3 * t3 * (g3.x * x3 + g3.y * y3 + g3.z * z3); }
    return 32.0f * n;
}

/* =================================================================================================
 * Tileable noise (seamless volumes)
 * ================================================================================================= */

/* Tileable gradient Perlin: lattice coordinates wrap mod period (>0). */
SUMI_INLINE float sumi_perlin3_tileable(sumi_vec3 p, sumi_ivec3 period, uint32_t seed) {
    return sumi__perlin3_core(p, seed, period).x;
}

/* Tileable 3D Worley: one feature point per cell, cell hashes wrapped mod
 * period. Returns (F1, F2) distances. */
SUMI_INLINE sumi_vec2 sumi_worley3_tileable(sumi_vec3 p, sumi_ivec3 period, uint32_t seed) {
    int32_t bx = (int32_t)floorf(p.x), by = (int32_t)floorf(p.y), bz = (int32_t)floorf(p.z);
    float f1 = INFINITY, f2 = INFINITY;
    for (int32_t dz = -1; dz <= 1; ++dz)
        for (int32_t dy = -1; dy <= 1; ++dy)
            for (int32_t dx = -1; dx <= 1; ++dx) {
                int32_t cx = bx + dx, cy = by + dy, cz = bz + dz;
                int32_t wx = sumi__imod(cx, period.x);
                int32_t wy = sumi__imod(cy, period.y);
                int32_t wz = sumi__imod(cz, period.z);
                uint32_t h = sumi__lattice3(wx, wy, wz, seed);
                float ox = (float)(h & 0xFFu) * (1.0f / 255.0f);
                float oy = (float)((h >> 8) & 0xFFu) * (1.0f / 255.0f);
                float oz = (float)((h >> 16) & 0xFFu) * (1.0f / 255.0f);
                float ddx = (float)cx + ox - p.x;
                float ddy = (float)cy + oy - p.y;
                float ddz = (float)cz + oz - p.z;
                float d = sqrtf(ddx * ddx + ddy * ddy + ddz * ddz);
                if (d < f1) { f2 = f1; f1 = d; }
                else if (d < f2) { f2 = d; }
            }
    return sumi_vec2_make(f1, f2);
}

/* =================================================================================================
 * FBM helpers (explicit octaves / lacunarity / gain / seed)
 * ================================================================================================= */

SUMI_INLINE float sumi_fbm2_perlin(sumi_vec2 p, int octaves, float lacunarity, float gain, uint32_t seed) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * sumi_perlin2(sumi_vec2_scale(p, freq), seed ^ (uint32_t)o * 0x9E3779B9u);
        freq *= lacunarity;
        amp *= gain;
    }
    return sum;
}
SUMI_INLINE float sumi_fbm3_perlin(sumi_vec3 p, int octaves, float lacunarity, float gain, uint32_t seed) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * sumi_perlin3(sumi_vec3_scale(p, freq), seed ^ (uint32_t)o * 0x9E3779B9u);
        freq *= lacunarity;
        amp *= gain;
    }
    return sum;
}
/* Tileable Worley FBM. Lacunarity should be an integer (2 typical) so each
 * octave's period stays integral and the result remains seamless. */
SUMI_INLINE float sumi_fbm3_worley_tileable(sumi_vec3 p, sumi_ivec3 period, int octaves,
                                            float lacunarity, float gain, uint32_t seed) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        sumi_ivec3 po = {
            (int32_t)((float)period.x * freq + 0.5f),
            (int32_t)((float)period.y * freq + 0.5f),
            (int32_t)((float)period.z * freq + 0.5f)
        };
        sum += amp * sumi_worley3_tileable(sumi_vec3_scale(p, freq), po, seed ^ (uint32_t)o * 0x9E3779B9u).x;
        freq *= lacunarity;
        amp *= gain;
    }
    return sum;
}

/* =================================================================================================
 * Curl noise (Bridson et al. 2007) — divergence-free by construction
 * =================================================================================================
 * Velocity = curl(Psi) with Psi a 3-component seeded gradient-Perlin vector
 * potential. Derivatives are analytic (double-precision internal evaluation),
 * so discrete divergence is ~0 without finite-difference noise amplification.
 * The potential amplitude is 1/16 so float output rounding stays well below
 * the 1e-4 divergence budget at h=1e-3; scale the returned velocity freely. */

/* Double-precision Perlin3 value+derivatives: out = (val, dx, dy, dz). */
SUMI_INLINE void sumi__perlin3_d(const double p[3], uint32_t seed, double out[4]) {
    double fx = floor(p[0]), fy = floor(p[1]), fz = floor(p[2]);
    int32_t ix = (int32_t)fx, iy = (int32_t)fy, iz = (int32_t)fz;
    double x = p[0] - fx, y = p[1] - fy, z = p[2] - fz;
    double u = sumi__fade_d64(x), v = sumi__fade_d64(y), w = sumi__fade_d64(z);
    double du = sumi__fade_d64_d(x), dv = sumi__fade_d64_d(y), dw = sumi__fade_d64_d(z);

    double g[8][3];
    double n[8];
    for (int c = 0; c < 8; ++c) {
        int32_t cx = ix + (c & 1), cy = iy + ((c >> 1) & 1), cz = iz + ((c >> 2) & 1);
        sumi_vec3 gr = sumi__grad3(sumi__lattice3(cx, cy, cz, seed));
        g[c][0] = gr.x; g[c][1] = gr.y; g[c][2] = gr.z;
        n[c] = gr.x * (x - (double)(c & 1)) + gr.y * (y - (double)((c >> 1) & 1))
             + gr.z * (z - (double)((c >> 2) & 1));
    }
    double a[4], b[2];
    for (int i = 0; i < 4; ++i) a[i] = n[2 * i] + u * (n[2 * i + 1] - n[2 * i]);
    for (int i = 0; i < 2; ++i) b[i] = a[2 * i] + v * (a[2 * i + 1] - a[2 * i]);
    out[0] = b[0] + w * (b[1] - b[0]);

    double dval_du = (1.0 - v) * ((1.0 - w) * (n[1] - n[0]) + w * (n[5] - n[4]))
                   + v * ((1.0 - w) * (n[3] - n[2]) + w * (n[7] - n[6]));
    double dval_dv = (1.0 - u) * ((1.0 - w) * (n[2] - n[0]) + w * (n[6] - n[4]))
                   + u * ((1.0 - w) * (n[3] - n[1]) + w * (n[7] - n[5]));
    double dval_dw = (1.0 - u) * ((1.0 - v) * (n[4] - n[0]) + v * (n[6] - n[2]))
                   + u * ((1.0 - v) * (n[5] - n[1]) + v * (n[7] - n[3]));

    for (int axis = 0; axis < 3; ++axis) {
        double ga[4], gb[2];
        for (int i = 0; i < 4; ++i) ga[i] = g[2 * i][axis] + u * (g[2 * i + 1][axis] - g[2 * i][axis]);
        for (int i = 0; i < 2; ++i) gb[i] = ga[2 * i] + v * (ga[2 * i + 1] - ga[2 * i]);
        double e = gb[0] + w * (gb[1] - gb[0]);
        double dd = axis == 0 ? du : (axis == 1 ? dv : dw);
        double dvv = axis == 0 ? dval_du : (axis == 1 ? dval_dv : dval_dw);
        out[1 + axis] = dd * dvv + e;
    }
}

/* Uncorrelated potentials: distinct seeds AND spatial offsets.
 * out_curl = (curl x,y,z); out_pot = (psi1, psi2, psi3). Amplitude 1/16. */
SUMI_INLINE void sumi__curl3_d(const double p[3], uint32_t seed, double out_curl[3], double out_pot[3]) {
    const double off1[3] = { 17.31, 91.73, 43.17 };
    const double off2[3] = { 53.97, 27.53, 78.29 };
    const double off3[3] = { 8.13, 64.71, 32.93 };
    double p1[3], p2[3], p3[3], a[4], b[4], c[4];
    for (int i = 0; i < 3; ++i) {
        p1[i] = p[i] + off1[i];
        p2[i] = p[i] + off2[i];
        p3[i] = p[i] + off3[i];
    }
    sumi__perlin3_d(p1, seed ^ 0x1234567u, a);
    sumi__perlin3_d(p2, seed ^ 0x89ABCDEFu, b);
    sumi__perlin3_d(p3, seed ^ 0xFEDCBA98u, c);
    const double A = 0.0625;
    out_pot[0] = A * a[0]; out_pot[1] = A * b[0]; out_pot[2] = A * c[0];
    out_curl[0] = A * (c[2] - b[3]); /* dpsi3/dy - dpsi2/dz */
    out_curl[1] = A * (a[3] - c[1]); /* dpsi1/dz - dpsi3/dx */
    out_curl[2] = A * (b[1] - a[2]); /* dpsi2/dx - dpsi1/dy */
}

SUMI_INLINE sumi_vec3 sumi_curl3(sumi_vec3 p, uint32_t seed) {
    double pd[3] = { (double)p.x, (double)p.y, (double)p.z };
    double curl[3], pot[3];
    sumi__curl3_d(pd, seed, curl, pot);
    return sumi_vec3_make((float)curl[0], (float)curl[1], (float)curl[2]);
}

/* Boundary-aware curl: the potential is ramped to zero within ramp_dist of
 * an SDF boundary, keeping flow tangential to obstacles.
 *   vel = w(s) * curl(Psi) + grad(w) x Psi,  w = smoothstep(0, ramp_dist, s)
 * Divergence stays ~0 when sdf_grad is a conservative (true gradient) field:
 * div(w curl Psi + grad w x Psi) = grad w . curl Psi - grad w . curl Psi = 0. */
SUMI_INLINE sumi_vec3 sumi_curl3_bounded(sumi_vec3 p, float sdf_val, sumi_vec3 sdf_grad,
                                         float ramp_dist, uint32_t seed) {
    if (ramp_dist <= 1.0e-12f) return sumi_curl3(p, seed);
    double pd[3] = { (double)p.x, (double)p.y, (double)p.z };
    double curl[3], pot[3];
    sumi__curl3_d(pd, seed, curl, pot);
    float t = sumi_clampf(sdf_val / ramp_dist, 0.0f, 1.0f);
    float w = t * t * (3.0f - 2.0f * t);
    float dw = 6.0f * t * (1.0f - t) / ramp_dist; /* d(w)/d(sdf); 0 outside the ramp */
    sumi_vec3 gw = sumi_vec3_scale(sdf_grad, dw);
    sumi_vec3 psi = sumi_vec3_make((float)pot[0], (float)pot[1], (float)pot[2]);
    sumi_vec3 c = sumi_vec3_make((float)curl[0], (float)curl[1], (float)curl[2]);
    return sumi_vec3_add(sumi_vec3_scale(c, w), sumi_vec3_cross(gw, psi));
}

/* =================================================================================================
 * Grid interpolation
 * =================================================================================================
 * grid index = x + nx*(y + ny*z). */

SUMI_INLINE float sumi__grid_get(const float* grid, int nx, int ny, int x, int y, int z) {
    return grid[x + nx * (y + ny * z)];
}

/* Ghost-point fetch with sequential linear extrapolation outside the grid
 * (z, then y, then x). Linear extrapolation (not index duplication) keeps
 * Catmull-Rom exact on linear fields at the boundaries. */
SUMI_INLINE float sumi__grid_z_ext(const float* grid, int nx, int ny, int nz, int x, int y, int z) {
    int cz = z < 0 ? 0 : (z > nz - 1 ? nz - 1 : z);
    int oz = z - cz;
    if (oz == 0) return sumi__grid_get(grid, nx, ny, x, y, cz);
    int in = oz > 0 ? cz - 1 : cz + 1;
    in = in < 0 ? 0 : (in > nz - 1 ? nz - 1 : in);
    float v0 = sumi__grid_get(grid, nx, ny, x, y, cz);
    float vin = sumi__grid_get(grid, nx, ny, x, y, in);
    float d = oz > 0 ? (v0 - vin) : (vin - v0); /* +z derivative at the boundary */
    return v0 + (float)oz * d;
}
SUMI_INLINE float sumi__grid_y_ext(const float* grid, int nx, int ny, int nz, int x, int y, int z) {
    int cy = y < 0 ? 0 : (y > ny - 1 ? ny - 1 : y);
    int oy = y - cy;
    if (oy == 0) return sumi__grid_z_ext(grid, nx, ny, nz, x, cy, z);
    int in = oy > 0 ? cy - 1 : cy + 1;
    in = in < 0 ? 0 : (in > ny - 1 ? ny - 1 : in);
    float v0 = sumi__grid_z_ext(grid, nx, ny, nz, x, cy, z);
    float vin = sumi__grid_z_ext(grid, nx, ny, nz, x, in, z);
    float d = oy > 0 ? (v0 - vin) : (vin - v0);
    return v0 + (float)oy * d;
}
SUMI_INLINE float sumi__grid_get_ext(const float* grid, int nx, int ny, int nz, int x, int y, int z) {
    int cx = x < 0 ? 0 : (x > nx - 1 ? nx - 1 : x);
    int ox = x - cx;
    if (ox == 0) return sumi__grid_y_ext(grid, nx, ny, nz, cx, y, z);
    int in = ox > 0 ? cx - 1 : cx + 1;
    in = in < 0 ? 0 : (in > nx - 1 ? nx - 1 : in);
    float v0 = sumi__grid_y_ext(grid, nx, ny, nz, cx, y, z);
    float vin = sumi__grid_y_ext(grid, nx, ny, nz, in, y, z);
    float d = ox > 0 ? (v0 - vin) : (vin - v0);
    return v0 + (float)ox * d;
}

SUMI_INLINE float sumi_sample_trilinear_clamped(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) {
    float gx = sumi_clampf(uvw.x, 0.0f, 1.0f) * (float)(nx - 1);
    float gy = sumi_clampf(uvw.y, 0.0f, 1.0f) * (float)(ny - 1);
    float gz = sumi_clampf(uvw.z, 0.0f, 1.0f) * (float)(nz - 1);
    int x0 = (int)gx, y0 = (int)gy, z0 = (int)gz;
    if (x0 > nx - 1) x0 = nx - 1;
    if (y0 > ny - 1) y0 = ny - 1;
    if (z0 > nz - 1) z0 = nz - 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (z0 < 0) z0 = 0;
    int x1 = x0 + 1 > nx - 1 ? nx - 1 : x0 + 1;
    int y1 = y0 + 1 > ny - 1 ? ny - 1 : y0 + 1;
    int z1 = z0 + 1 > nz - 1 ? nz - 1 : z0 + 1;
    float fx = gx - (float)x0, fy = gy - (float)y0, fz = gz - (float)z0;
    float c000 = sumi__grid_get(grid, nx, ny, x0, y0, z0);
    float c100 = sumi__grid_get(grid, nx, ny, x1, y0, z0);
    float c010 = sumi__grid_get(grid, nx, ny, x0, y1, z0);
    float c110 = sumi__grid_get(grid, nx, ny, x1, y1, z0);
    float c001 = sumi__grid_get(grid, nx, ny, x0, y0, z1);
    float c101 = sumi__grid_get(grid, nx, ny, x1, y0, z1);
    float c011 = sumi__grid_get(grid, nx, ny, x0, y1, z1);
    float c111 = sumi__grid_get(grid, nx, ny, x1, y1, z1);
    float x00 = c000 + fx * (c100 - c000);
    float x10 = c010 + fx * (c110 - c010);
    float x01 = c001 + fx * (c101 - c001);
    float x11 = c011 + fx * (c111 - c011);
    float y0v = x00 + fy * (x10 - x00);
    float y1v = x01 + fy * (x11 - x01);
    return y0v + fz * (y1v - y0v);
}
SUMI_INLINE float sumi_sample_trilinear_periodic(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) {
    float gx = uvw.x * (float)nx, gy = uvw.y * (float)ny, gz = uvw.z * (float)nz;
    int x0 = sumi__imod((int)floorf(gx), nx), x1 = sumi__imod(x0 + 1, nx);
    int y0 = sumi__imod((int)floorf(gy), ny), y1 = sumi__imod(y0 + 1, ny);
    int z0 = sumi__imod((int)floorf(gz), nz), z1 = sumi__imod(z0 + 1, nz);
    float fx = gx - floorf(gx), fy = gy - floorf(gy), fz = gz - floorf(gz);
    float c000 = sumi__grid_get(grid, nx, ny, x0, y0, z0);
    float c100 = sumi__grid_get(grid, nx, ny, x1, y0, z0);
    float c010 = sumi__grid_get(grid, nx, ny, x0, y1, z0);
    float c110 = sumi__grid_get(grid, nx, ny, x1, y1, z0);
    float c001 = sumi__grid_get(grid, nx, ny, x0, y0, z1);
    float c101 = sumi__grid_get(grid, nx, ny, x1, y0, z1);
    float c011 = sumi__grid_get(grid, nx, ny, x0, y1, z1);
    float c111 = sumi__grid_get(grid, nx, ny, x1, y1, z1);
    float x00 = c000 + fx * (c100 - c000);
    float x10 = c010 + fx * (c110 - c010);
    float x01 = c001 + fx * (c101 - c001);
    float x11 = c011 + fx * (c111 - c011);
    float y0v = x00 + fy * (x10 - x00);
    float y1v = x01 + fy * (x11 - x01);
    return y0v + fz * (y1v - y0v);
}
SUMI_INLINE float sumi_sample_trilinear(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) {
    return sumi_sample_trilinear_clamped(grid, nx, ny, nz, uvw);
}

/* Catmull-Rom / cubic Hermite splines (1D and 3D). */
SUMI_INLINE float sumi_catmull_rom(float p0, float p1, float p2, float p3, float t) {
    return 0.5f * ((2.0f * p1) + (-p0 + p2) * t
         + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t * t
         + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t * t * t);
}
SUMI_INLINE float sumi_hermite(float p0, float m0, float p1, float m1, float t) {
    float t2 = t * t, t3 = t2 * t;
    return (2.0f * t3 - 3.0f * t2 + 1.0f) * p0 + (t3 - 2.0f * t2 + t) * m0
         + (-2.0f * t3 + 3.0f * t2) * p1 + (t3 - t2) * m1;
}
SUMI_INLINE sumi_vec3 sumi_catmull_rom3(sumi_vec3 p0, sumi_vec3 p1, sumi_vec3 p2, sumi_vec3 p3, float t) {
    return sumi_vec3_make(sumi_catmull_rom(p0.x, p1.x, p2.x, p3.x, t),
                          sumi_catmull_rom(p0.y, p1.y, p2.y, p3.y, t),
                          sumi_catmull_rom(p0.z, p1.z, p2.z, p3.z, t));
}
SUMI_INLINE sumi_vec3 sumi_hermite3(sumi_vec3 p0, sumi_vec3 m0, sumi_vec3 p1, sumi_vec3 m1, float t) {
    return sumi_vec3_make(sumi_hermite(p0.x, m0.x, p1.x, m1.x, t),
                          sumi_hermite(p0.y, m0.y, p1.y, m1.y, t),
                          sumi_hermite(p0.z, m0.z, p1.z, m1.z, t));
}

/* Limited tricubic (Catmull-Rom, separable 4x4x4) with min/max clamping to
 * the containing 2x2x2 cell: nonnegative fields never overshoot and no new
 * extrema are created at discontinuities. */
SUMI_INLINE float sumi_sample_tricubic_clamped(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) {
    float gx = sumi_clampf(uvw.x, 0.0f, 1.0f) * (float)(nx - 1);
    float gy = sumi_clampf(uvw.y, 0.0f, 1.0f) * (float)(ny - 1);
    float gz = sumi_clampf(uvw.z, 0.0f, 1.0f) * (float)(nz - 1);
    int x1 = (int)gx, y1 = (int)gy, z1 = (int)gz;
    if (x1 > nx - 1) x1 = nx - 1;
    if (y1 > ny - 1) y1 = ny - 1;
    if (z1 > nz - 1) z1 = nz - 1;
    float tx = gx - (float)x1, ty = gy - (float)y1, tz = gz - (float)z1;

    int xs[4], ys[4], zs[4];
    for (int k = 0; k < 4; ++k) {
        xs[k] = x1 - 1 + k;
        ys[k] = y1 - 1 + k;
        zs[k] = z1 - 1 + k;
    }
    /* 4 z-slices -> 4 y-rows -> cubic in x, then y, then z.
     * Ghost points use linear extrapolation (sumi__grid_get_ext). */
    float cz[4];
    for (int kz = 0; kz < 4; ++kz) {
        float cy[4];
        for (int ky = 0; ky < 4; ++ky) {
            float r0 = sumi__grid_get_ext(grid, nx, ny, nz, xs[0], ys[ky], zs[kz]);
            float r1 = sumi__grid_get_ext(grid, nx, ny, nz, xs[1], ys[ky], zs[kz]);
            float r2 = sumi__grid_get_ext(grid, nx, ny, nz, xs[2], ys[ky], zs[kz]);
            float r3 = sumi__grid_get_ext(grid, nx, ny, nz, xs[3], ys[ky], zs[kz]);
            cy[ky] = sumi_catmull_rom(r0, r1, r2, r3, tx);
        }
        cz[kz] = sumi_catmull_rom(cy[0], cy[1], cy[2], cy[3], ty);
    }
    float val = sumi_catmull_rom(cz[0], cz[1], cz[2], cz[3], tz);

    /* limiter: clamp to the containing cell's 8 corner values */
    int xa = x1, xb = x1 + 1 > nx - 1 ? nx - 1 : x1 + 1;
    int ya = y1, yb = y1 + 1 > ny - 1 ? ny - 1 : y1 + 1;
    int za = z1, zb = z1 + 1 > nz - 1 ? nz - 1 : z1 + 1;
    float lo = INFINITY, hi = -INFINITY;
    for (int z = za; z <= zb; ++z)
        for (int y = ya; y <= yb; ++y)
            for (int x = xa; x <= xb; ++x) {
                float c = sumi__grid_get(grid, nx, ny, x, y, z);
                lo = sumi_minf(lo, c);
                hi = sumi_maxf(hi, c);
            }
    return sumi_clampf(val, lo, hi);
}

/* =================================================================================================
 * Quasi-Monte Carlo / low-discrepancy sequences
 * ================================================================================================= */

/* Van der Corput base 2 (32-bit bit reversal). */
SUMI_INLINE float sumi_radical_inverse_base2(uint32_t index) {
    uint32_t b = index;
    b = (b << 16) | (b >> 16);
    b = ((b & 0x55555555u) << 1) | ((b & 0xAAAAAAAAu) >> 1);
    b = ((b & 0x33333333u) << 2) | ((b & 0xCCCCCCCCu) >> 2);
    b = ((b & 0x0F0F0F0Fu) << 4) | ((b & 0xF0F0F0F0u) >> 4);
    b = ((b & 0x00FF00FFu) << 8) | ((b & 0xFF00FF00u) >> 8);
    return (float)b * 2.3283064365386963e-10f; /* 1/2^32 */
}
SUMI_INLINE float sumi_halton(uint32_t index, uint32_t base) {
    double f = 1.0, r = 0.0;
    uint32_t i = index;
    while (i > 0u) {
        f /= (double)base;
        r += f * (double)(i % base);
        i /= base;
    }
    return (float)r;
}
/* Halton(2,3) — standard TAA jitter pair. */
SUMI_INLINE sumi_vec2 sumi_halton23(uint32_t index) {
    return sumi_vec2_make(sumi_radical_inverse_base2(index), sumi_halton(index, 3));
}
/* Roberts R2 plastic-constant sequence (low-discrepancy 2D). */
SUMI_INLINE sumi_vec2 sumi_r2_seq(uint32_t index) {
    const double a1 = 0.7548776662466927; /* 1/rho, rho = plastic constant */
    const double a2 = 0.5698402909980532; /* 1/rho^2 */
    double x = 0.5 + (double)index * a1;
    double y = 0.5 + (double)index * a2;
    return sumi_vec2_make((float)(x - floor(x)), (float)(y - floor(y)));
}

/* Sobol dimensions 2 and 3 with Joe-Kuo direction numbers
 * (new-joe-kuo-6.2100: dim2 s=1,a=0,m=[1]; dim3 s=2,a=1,m=[1,1]).
 * Point = XOR of direction numbers for the set bits of the index. */
SUMI_INLINE float sumi_sobol2(uint32_t index) {
    uint32_t v[32];
    v[0] = 0x80000000u;
    for (int i = 1; i < 32; ++i) v[i] = v[i - 1] ^ (v[i - 1] >> 1);
    uint32_t x = 0;
    for (int j = 0; j < 32; ++j) if ((index >> j) & 1u) x ^= v[j];
    return (float)x * 2.3283064365386963e-10f;
}
SUMI_INLINE float sumi_sobol3(uint32_t index) {
    uint32_t v[32];
    v[0] = 0x80000000u;
    v[1] = 0x40000000u;
    for (int i = 2; i < 32; ++i) v[i] = v[i - 2] ^ (v[i - 2] >> 2) ^ v[i - 1];
    uint32_t x = 0;
    for (int j = 0; j < 32; ++j) if ((index >> j) & 1u) x ^= v[j];
    return (float)x * 2.3283064365386963e-10f;
}
/* Cranley-Patterson rotation: frac(point + shift) per component. */
SUMI_INLINE sumi_vec2 sumi_cranley_patterson2(sumi_vec2 point, sumi_vec2 shift) {
    return sumi_vec2_make(sumi_fractf(point.x + shift.x), sumi_fractf(point.y + shift.y));
}
SUMI_INLINE sumi_vec3 sumi_cranley_patterson3(sumi_vec3 point, sumi_vec3 shift) {
    return sumi_vec3_make(sumi_fractf(point.x + shift.x), sumi_fractf(point.y + shift.y),
                          sumi_fractf(point.z + shift.z));
}

/* =================================================================================================
 * C++ overloads (namespace sumi)
 * ================================================================================================= */

#ifdef __cplusplus
namespace sumi {

inline float perlin2(sumi_vec2 p, uint32_t seed = 0) { return sumi_perlin2(p, seed); }
inline float perlin3(sumi_vec3 p, uint32_t seed = 0) { return sumi_perlin3(p, seed); }
inline float perlin4(sumi_vec4 p, uint32_t seed = 0) { return sumi_perlin4(p, seed); }
inline sumi_vec3 perlin2_deriv(sumi_vec2 p, uint32_t seed = 0) { return sumi_perlin2_deriv(p, seed); }
inline sumi_vec4 perlin3_deriv(sumi_vec3 p, uint32_t seed = 0) { return sumi_perlin3_deriv(p, seed); }
inline float simplex2(sumi_vec2 p, uint32_t seed = 0) { return sumi_simplex2(p, seed); }
inline float simplex3(sumi_vec3 p, uint32_t seed = 0) { return sumi_simplex3(p, seed); }
inline sumi_vec2 worley3_tileable(sumi_vec3 p, sumi_ivec3 period, uint32_t seed = 0) { return sumi_worley3_tileable(p, period, seed); }
inline float perlin3_tileable(sumi_vec3 p, sumi_ivec3 period, uint32_t seed = 0) { return sumi_perlin3_tileable(p, period, seed); }
inline float fbm2_perlin(sumi_vec2 p, int octaves, float lacunarity, float gain, uint32_t seed = 0) { return sumi_fbm2_perlin(p, octaves, lacunarity, gain, seed); }
inline float fbm3_perlin(sumi_vec3 p, int octaves, float lacunarity, float gain, uint32_t seed = 0) { return sumi_fbm3_perlin(p, octaves, lacunarity, gain, seed); }
inline float fbm3_worley_tileable(sumi_vec3 p, sumi_ivec3 period, int octaves, float lacunarity, float gain, uint32_t seed = 0) { return sumi_fbm3_worley_tileable(p, period, octaves, lacunarity, gain, seed); }
inline sumi_vec3 curl3(sumi_vec3 p, uint32_t seed = 0) { return sumi_curl3(p, seed); }
inline sumi_vec3 curl3_bounded(sumi_vec3 p, float sdf_val, sumi_vec3 sdf_grad, float ramp_dist, uint32_t seed = 0) { return sumi_curl3_bounded(p, sdf_val, sdf_grad, ramp_dist, seed); }
inline float sample_trilinear(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) { return sumi_sample_trilinear(grid, nx, ny, nz, uvw); }
inline float sample_trilinear_periodic(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) { return sumi_sample_trilinear_periodic(grid, nx, ny, nz, uvw); }
inline float sample_tricubic_clamped(const float* grid, int nx, int ny, int nz, sumi_vec3 uvw) { return sumi_sample_tricubic_clamped(grid, nx, ny, nz, uvw); }
inline float catmull_rom(float p0, float p1, float p2, float p3, float t) { return sumi_catmull_rom(p0, p1, p2, p3, t); }
inline float hermite(float p0, float m0, float p1, float m1, float t) { return sumi_hermite(p0, m0, p1, m1, t); }
inline float radical_inverse_base2(uint32_t i) { return sumi_radical_inverse_base2(i); }
inline float halton(uint32_t i, uint32_t base) { return sumi_halton(i, base); }
inline float sobol2(uint32_t i) { return sumi_sobol2(i); }
inline float sobol3(uint32_t i) { return sumi_sobol3(i); }
inline sumi_vec2 cranley_patterson2(sumi_vec2 p, sumi_vec2 s) { return sumi_cranley_patterson2(p, s); }
inline sumi_vec3 cranley_patterson3(sumi_vec3 p, sumi_vec3 s) { return sumi_cranley_patterson3(p, s); }

#ifdef SUMI_HPP
/* Overloads on the ergonomic sumi::vec types (available when included via
 * sumi.h / sumi_noise.h). */
inline float perlin2(vec2 p, uint32_t seed = 0) { return sumi_perlin2(detail::to_c(p), seed); }
inline float perlin3(vec3 p, uint32_t seed = 0) { return sumi_perlin3(detail::to_c(p), seed); }
inline float perlin4(vec4 p, uint32_t seed = 0) { return sumi_perlin4(detail::to_c(p), seed); }
inline vec3 perlin2_deriv(vec2 p, uint32_t seed = 0) { return detail::from_c(sumi_perlin2_deriv(detail::to_c(p), seed)); }
inline vec4 perlin3_deriv(vec3 p, uint32_t seed = 0) { return detail::from_c(sumi_perlin3_deriv(detail::to_c(p), seed)); }
inline float simplex2(vec2 p, uint32_t seed = 0) { return sumi_simplex2(detail::to_c(p), seed); }
inline float simplex3(vec3 p, uint32_t seed = 0) { return sumi_simplex3(detail::to_c(p), seed); }
inline vec2 worley3_tileable(vec3 p, ivec3 period, uint32_t seed = 0) {
    sumi_ivec3 per = { period.x, period.y, period.z };
    return detail::from_c(sumi_worley3_tileable(detail::to_c(p), per, seed));
}
inline float perlin3_tileable(vec3 p, ivec3 period, uint32_t seed = 0) {
    sumi_ivec3 per = { period.x, period.y, period.z };
    return sumi_perlin3_tileable(detail::to_c(p), per, seed);
}
inline float fbm2_perlin(vec2 p, int octaves, float lacunarity, float gain, uint32_t seed = 0) { return sumi_fbm2_perlin(detail::to_c(p), octaves, lacunarity, gain, seed); }
inline float fbm3_perlin(vec3 p, int octaves, float lacunarity, float gain, uint32_t seed = 0) { return sumi_fbm3_perlin(detail::to_c(p), octaves, lacunarity, gain, seed); }
inline vec3 curl3(vec3 p, uint32_t seed = 0) { return detail::from_c(sumi_curl3(detail::to_c(p), seed)); }
inline vec3 curl3_bounded(vec3 p, float sdf_val, vec3 sdf_grad, float ramp_dist, uint32_t seed = 0) {
    return detail::from_c(sumi_curl3_bounded(detail::to_c(p), sdf_val, detail::to_c(sdf_grad), ramp_dist, seed));
}
inline float sample_trilinear(const float* grid, int nx, int ny, int nz, vec3 uvw) { return sumi_sample_trilinear(grid, nx, ny, nz, detail::to_c(uvw)); }
inline float sample_trilinear_periodic(const float* grid, int nx, int ny, int nz, vec3 uvw) { return sumi_sample_trilinear_periodic(grid, nx, ny, nz, detail::to_c(uvw)); }
inline float sample_tricubic_clamped(const float* grid, int nx, int ny, int nz, vec3 uvw) { return sumi_sample_tricubic_clamped(grid, nx, ny, nz, detail::to_c(uvw)); }
inline vec3 catmull_rom(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) { return detail::from_c(sumi_catmull_rom3(detail::to_c(p0), detail::to_c(p1), detail::to_c(p2), detail::to_c(p3), t)); }
inline vec3 hermite(vec3 p0, vec3 m0, vec3 p1, vec3 m1, float t) { return detail::from_c(sumi_hermite3(detail::to_c(p0), detail::to_c(m0), detail::to_c(p1), detail::to_c(m1), t)); }
inline vec2 halton23(uint32_t i) { return detail::from_c(sumi_halton23(i)); }
inline vec2 r2_seq(uint32_t i) { return detail::from_c(sumi_r2_seq(i)); }
inline vec2 cranley_patterson2(vec2 p, vec2 s) { return detail::from_c(sumi_cranley_patterson2(detail::to_c(p), detail::to_c(s))); }
inline vec3 cranley_patterson3(vec3 p, vec3 s) { return detail::from_c(sumi_cranley_patterson3(detail::to_c(p), detail::to_c(s))); }
#endif /* SUMI_HPP */

} // namespace sumi
#endif /* __cplusplus */

#endif /* SUMI_FIELDS_H */
