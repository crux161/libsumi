/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_c.h
 * @brief Sumi v2 pure C99 POD math core for the SAGE engine boundary.
 *
 * Strict ISO C99: no anonymous structs/unions, no _Generic, no VLAs, no GNU
 * extensions, no heap, no stdio, no OS headers, no runtime CPUID probes.
 * SIMD (AArch64 NEON / x86 SSE2) is selected at compile time and can be
 * disabled with SUMI_FORCE_SCALAR=1 for parity testing.
 *
 * Naming: scalar helpers use an `f` suffix (sumi_clampf); type-specific
 * operations are prefixed (sumi_vec3_dot, sumi_mat4_inverse, sumi_quat_slerp).
 * Matrices are column-major (cols[column][row]). Quaternions store (x,y,z,w)
 * for direct glTF / Jolt / GPU-buffer compatibility; use sumi_quat_wxyz when
 * converting from w-first sources.
 */

#ifndef SUMI_C_H
#define SUMI_C_H

/* Bilingual header: strict ISO C99 for the SAGE boundary, and C++17 for
 * sumi.h delegation (one shared SIMD implementation). No compound literals,
 * no anonymous unions, no _Generic — constructs valid in both languages. */

#include "sumi_platform.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h> /* memcpy: aliasing-clean SIMD loads/stores */
#include <math.h>

#define SUMI_C_PI 3.14159265358979323846f
#define SUMI_C_EPSILON 1.192092896e-07f

/* =================================================================================================
 * POD types
 * ================================================================================================= */

typedef struct sumi_bvec2 { bool x, y; } sumi_bvec2;
typedef struct sumi_bvec3 { bool x, y, z; } sumi_bvec3;
typedef struct sumi_bvec4 { bool x, y, z, w; } sumi_bvec4;

typedef struct sumi_ivec2 { int32_t x, y; } sumi_ivec2;
typedef struct sumi_ivec3 { int32_t x, y, z; } sumi_ivec3;
typedef struct sumi_ivec4 { int32_t x, y, z, w; } sumi_ivec4;

typedef struct sumi_uvec2 { uint32_t x, y; } sumi_uvec2;
typedef struct sumi_uvec3 { uint32_t x, y, z; } sumi_uvec3;
typedef struct sumi_uvec4 { uint32_t x, y, z, w; } sumi_uvec4;

typedef struct sumi_vec2 { float x, y; } sumi_vec2;
typedef struct sumi_vec3 { float x, y, z; } sumi_vec3;
typedef struct sumi_vec4 { float x, y, z, w; } sumi_vec4;

typedef struct sumi_mat2 { sumi_vec2 cols[2]; } sumi_mat2;
typedef struct sumi_mat3 { sumi_vec3 cols[3]; } sumi_mat3;
typedef struct sumi_mat4 { sumi_vec4 cols[4]; } sumi_mat4;

/* (x, y, z, w) order: scalar part LAST. */
typedef struct sumi_quat { float x, y, z, w; } sumi_quat;

/* Unit dual quaternion: real = rotation, dual = 0.5 * t * real.
 * Named sumi_dualquat to keep sumi_dualquat free for the double-precision
 * quaternion in sumi_f64.h. */
typedef struct sumi_dualquat { sumi_quat real, dual; } sumi_dualquat;

/* Component-wise constructors (valid in C99 and C++; no compound literals). */
SUMI_INLINE sumi_vec2 sumi_vec2_make(float x, float y) { sumi_vec2 v = { x, y }; return v; }
SUMI_INLINE sumi_vec3 sumi_vec3_make(float x, float y, float z) { sumi_vec3 v = { x, y, z }; return v; }
SUMI_INLINE sumi_vec4 sumi_vec4_make(float x, float y, float z, float w) { sumi_vec4 v = { x, y, z, w }; return v; }

/* =================================================================================================
 * Scalar math (GLSL-aligned)
 * ================================================================================================= */

SUMI_INLINE float sumi_radians(float d) { return d * (SUMI_C_PI / 180.0f); }
SUMI_INLINE float sumi_degrees(float r) { return r * (180.0f / SUMI_C_PI); }
SUMI_INLINE float sumi_minf(float a, float b) { return a < b ? a : b; }
SUMI_INLINE float sumi_maxf(float a, float b) { return a > b ? a : b; }
SUMI_INLINE float sumi_clampf(float x, float lo, float hi) { return sumi_minf(sumi_maxf(x, lo), hi); }
SUMI_INLINE float sumi_saturatef(float x) { return sumi_clampf(x, 0.0f, 1.0f); }
SUMI_INLINE float sumi_mixf(float a, float b, float t) { return a * (1.0f - t) + b * t; }
SUMI_INLINE float sumi_stepf(float edge, float x) { return x < edge ? 0.0f : 1.0f; }
SUMI_INLINE float sumi_smoothstepf(float e0, float e1, float x) {
    float t = sumi_clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
SUMI_INLINE float sumi_fractf(float x) { return x - floorf(x); }
SUMI_INLINE float sumi_modf(float x, float y) { return x - y * floorf(x / y); }
SUMI_INLINE float sumi_fmaf(float a, float b, float c) { return fmaf(a, b, c); }
SUMI_INLINE float sumi_absf(float x) { return fabsf(x); }
SUMI_INLINE float sumi_signf(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }

/* =================================================================================================
 * Vector operation generators (C99 variadic macros; no _Generic)
 * ================================================================================================= */

#define SUMI_C_Z2(...)
#define SUMI_C_Z3(...) __VA_ARGS__
#define SUMI_C_Z4(...) __VA_ARGS__
#define SUMI_C_W2(...)
#define SUMI_C_W3(...)
#define SUMI_C_W4(...) __VA_ARGS__

#define SUMI_C_DEF_SPLAT(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_splat(float s) { \
        VT r; r.x = s; r.y = s; \
        SUMI_C_Z##N(r.z = s;) SUMI_C_W##N(r.w = s;) \
        return r; \
    }

#define SUMI_C_DEF_BINOP(N, VT, NAME, OP) \
    SUMI_INLINE VT sumi_vec##N##_##NAME(VT a, VT b) { \
        VT r; r.x = a.x OP b.x; r.y = a.y OP b.y; \
        SUMI_C_Z##N(r.z = a.z OP b.z;) SUMI_C_W##N(r.w = a.w OP b.w;) \
        return r; \
    }

#define SUMI_C_DEF_SOP(N, VT, NAME, OP) \
    SUMI_INLINE VT sumi_vec##N##_##NAME(VT a, float s) { \
        VT r; r.x = a.x OP s; r.y = a.y OP s; \
        SUMI_C_Z##N(r.z = a.z OP s;) SUMI_C_W##N(r.w = a.w OP s;) \
        return r; \
    }

#define SUMI_C_DEF_UNOP(N, VT, NAME, FN) \
    SUMI_INLINE VT sumi_vec##N##_##NAME(VT a) { \
        VT r; r.x = FN(a.x); r.y = FN(a.y); \
        SUMI_C_Z##N(r.z = FN(a.z);) SUMI_C_W##N(r.w = FN(a.w);) \
        return r; \
    }

#define SUMI_C_DEF_FN2(N, VT, NAME, FN) \
    SUMI_INLINE VT sumi_vec##N##_##NAME(VT a, VT b) { \
        VT r; r.x = FN(a.x, b.x); r.y = FN(a.y, b.y); \
        SUMI_C_Z##N(r.z = FN(a.z, b.z);) SUMI_C_W##N(r.w = FN(a.w, b.w);) \
        return r; \
    }

#define SUMI_C_DEF_FMA(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_fma(VT a, VT b, VT c) { \
        VT r; r.x = sumi_fmaf(a.x, b.x, c.x); r.y = sumi_fmaf(a.y, b.y, c.y); \
        SUMI_C_Z##N(r.z = sumi_fmaf(a.z, b.z, c.z);) SUMI_C_W##N(r.w = sumi_fmaf(a.w, b.w, c.w);) \
        return r; \
    }

#define SUMI_C_DEF_CLAMP(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_clamp(VT a, float lo, float hi) { \
        VT r; r.x = sumi_clampf(a.x, lo, hi); r.y = sumi_clampf(a.y, lo, hi); \
        SUMI_C_Z##N(r.z = sumi_clampf(a.z, lo, hi);) SUMI_C_W##N(r.w = sumi_clampf(a.w, lo, hi);) \
        return r; \
    }

#define SUMI_C_DEF_MIX(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_mix(VT a, VT b, float t) { \
        VT r; r.x = sumi_mixf(a.x, b.x, t); r.y = sumi_mixf(a.y, b.y, t); \
        SUMI_C_Z##N(r.z = sumi_mixf(a.z, b.z, t);) SUMI_C_W##N(r.w = sumi_mixf(a.w, b.w, t);) \
        return r; \
    }

#define SUMI_C_DEF_STEP(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_step(float edge, VT a) { \
        VT r; r.x = sumi_stepf(edge, a.x); r.y = sumi_stepf(edge, a.y); \
        SUMI_C_Z##N(r.z = sumi_stepf(edge, a.z);) SUMI_C_W##N(r.w = sumi_stepf(edge, a.w);) \
        return r; \
    }

#define SUMI_C_DEF_SMOOTHSTEP(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_smoothstep(float e0, float e1, VT a) { \
        VT r; r.x = sumi_smoothstepf(e0, e1, a.x); r.y = sumi_smoothstepf(e0, e1, a.y); \
        SUMI_C_Z##N(r.z = sumi_smoothstepf(e0, e1, a.z);) SUMI_C_W##N(r.w = sumi_smoothstepf(e0, e1, a.w);) \
        return r; \
    }

#define SUMI_C_DEF_CMP(N, VT, BT, NAME, OP) \
    SUMI_INLINE BT sumi_vec##N##_##NAME(VT a, VT b) { \
        BT r; r.x = a.x OP b.x; r.y = a.y OP b.y; \
        SUMI_C_Z##N(r.z = a.z OP b.z;) SUMI_C_W##N(r.w = a.w OP b.w;) \
        return r; \
    }

#define SUMI_C_DEF_DOT(N, VT, EXTRA) \
    SUMI_INLINE float sumi_vec##N##_dot(VT a, VT b) { \
        return a.x * b.x + a.y * b.y EXTRA; \
    }

#define SUMI_C_DEF_LENGTH(N, VT) \
    SUMI_INLINE float sumi_vec##N##_length(VT a) { return sqrtf(sumi_vec##N##_dot(a, a)); } \
    SUMI_INLINE float sumi_vec##N##_distance(VT a, VT b) { return sumi_vec##N##_length(sumi_vec##N##_sub(a, b)); } \
    SUMI_INLINE VT sumi_vec##N##_normalize(VT a) { \
        float l = sumi_vec##N##_length(a); \
        return l > SUMI_C_EPSILON ? sumi_vec##N##_scale(a, 1.0f / l) : sumi_vec##N##_splat(0.0f); \
    }

#define SUMI_C_DEF_GEOM(N, VT) \
    SUMI_INLINE VT sumi_vec##N##_reflect(VT i, VT n) { \
        return sumi_vec##N##_sub(i, sumi_vec##N##_scale(n, 2.0f * sumi_vec##N##_dot(n, i))); \
    } \
    SUMI_INLINE VT sumi_vec##N##_faceforward(VT n, VT i, VT nref) { \
        return sumi_vec##N##_dot(nref, i) < 0.0f ? n : sumi_vec##N##_neg(n); \
    } \
    SUMI_INLINE VT sumi_vec##N##_refract(VT i, VT n, float eta) { \
        float d = sumi_vec##N##_dot(n, i); \
        float k = 1.0f - eta * eta * (1.0f - d * d); \
        if (k < 0.0f) return sumi_vec##N##_splat(0.0f); \
        return sumi_vec##N##_sub(sumi_vec##N##_scale(i, eta), \
                                 sumi_vec##N##_scale(n, eta * d + sqrtf(k))); \
    }

#define SUMI_C_DEF_VEC_FAMILY(N, VT, BT, DOT_EXTRA) \
    SUMI_C_DEF_SPLAT(N, VT) \
    SUMI_C_DEF_BINOP(N, VT, add, +) \
    SUMI_C_DEF_BINOP(N, VT, sub, -) \
    SUMI_C_DEF_BINOP(N, VT, div, /) \
    SUMI_C_DEF_SOP(N, VT, add_s, +) \
    SUMI_C_DEF_SOP(N, VT, sub_s, -) \
    SUMI_C_DEF_SOP(N, VT, scale, *) \
    SUMI_C_DEF_SOP(N, VT, div_s, /) \
    SUMI_INLINE VT sumi_vec##N##_neg(VT a) { return sumi_vec##N##_scale(a, -1.0f); } \
    SUMI_C_DEF_UNOP(N, VT, abs, sumi_absf) \
    SUMI_C_DEF_UNOP(N, VT, sign, sumi_signf) \
    SUMI_C_DEF_UNOP(N, VT, fract, sumi_fractf) \
    SUMI_C_DEF_UNOP(N, VT, floor, floorf) \
    SUMI_C_DEF_UNOP(N, VT, ceil, ceilf) \
    SUMI_C_DEF_FN2(N, VT, min, sumi_minf) \
    SUMI_C_DEF_FN2(N, VT, max, sumi_maxf) \
    SUMI_C_DEF_FN2(N, VT, mod, sumi_modf) \
    SUMI_C_DEF_FMA(N, VT) \
    SUMI_C_DEF_CLAMP(N, VT) \
    SUMI_C_DEF_MIX(N, VT) \
    SUMI_C_DEF_STEP(N, VT) \
    SUMI_C_DEF_SMOOTHSTEP(N, VT) \
    SUMI_C_DEF_CMP(N, VT, BT, less, <) \
    SUMI_C_DEF_CMP(N, VT, BT, less_equal, <=) \
    SUMI_C_DEF_CMP(N, VT, BT, greater, >) \
    SUMI_C_DEF_CMP(N, VT, BT, greater_equal, >=) \
    SUMI_C_DEF_CMP(N, VT, BT, equal, ==) \
    SUMI_C_DEF_CMP(N, VT, BT, not_equal, !=) \
    SUMI_C_DEF_DOT(N, VT, DOT_EXTRA) \
    SUMI_C_DEF_LENGTH(N, VT) \
    SUMI_C_DEF_GEOM(N, VT)

SUMI_C_DEF_VEC_FAMILY(2, sumi_vec2, sumi_bvec2, )
SUMI_C_DEF_VEC_FAMILY(3, sumi_vec3, sumi_bvec3, + a.z * b.z)
SUMI_C_DEF_VEC_FAMILY(4, sumi_vec4, sumi_bvec4, + a.z * b.z + a.w * b.w)

SUMI_C_DEF_BINOP(2, sumi_vec2, mul, *)
SUMI_C_DEF_BINOP(3, sumi_vec3, mul, *)
/* sumi_vec4_mul is SIMD-dispatched; defined with the mat4 SIMD section. */

SUMI_INLINE sumi_vec3 sumi_vec3_cross(sumi_vec3 a, sumi_vec3 b) {
    sumi_vec3 r = { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
    return r;
}

/* Boolean reductions */
SUMI_INLINE bool sumi_bvec2_all(sumi_bvec2 v) { return v.x && v.y; }
SUMI_INLINE bool sumi_bvec3_all(sumi_bvec3 v) { return v.x && v.y && v.z; }
SUMI_INLINE bool sumi_bvec4_all(sumi_bvec4 v) { return v.x && v.y && v.z && v.w; }
SUMI_INLINE bool sumi_bvec2_any(sumi_bvec2 v) { return v.x || v.y; }
SUMI_INLINE bool sumi_bvec3_any(sumi_bvec3 v) { return v.x || v.y || v.z; }
SUMI_INLINE bool sumi_bvec4_any(sumi_bvec4 v) { return v.x || v.y || v.z || v.w; }
SUMI_INLINE sumi_bvec2 sumi_bvec2_not(sumi_bvec2 v) { sumi_bvec2 r = { !v.x, !v.y }; return r; }
SUMI_INLINE sumi_bvec3 sumi_bvec3_not(sumi_bvec3 v) { sumi_bvec3 r = { !v.x, !v.y, !v.z }; return r; }
SUMI_INLINE sumi_bvec4 sumi_bvec4_not(sumi_bvec4 v) { sumi_bvec4 r = { !v.x, !v.y, !v.z, !v.w }; return r; }

/* =================================================================================================
 * Integer vectors (grids, clusters, lattice work)
 * ================================================================================================= */

#define SUMI_C_DEF_ISPLAT(N, VT, ST) \
    SUMI_INLINE VT sumi_ivec##N##_splat(ST s) { \
        VT r; r.x = s; r.y = s; \
        SUMI_C_Z##N(r.z = s;) SUMI_C_W##N(r.w = s;) \
        return r; \
    }

#define SUMI_C_DEF_IBINOP(N, VT, NAME, OP) \
    SUMI_INLINE VT sumi_ivec##N##_##NAME(VT a, VT b) { \
        VT r; r.x = a.x OP b.x; r.y = a.y OP b.y; \
        SUMI_C_Z##N(r.z = a.z OP b.z;) SUMI_C_W##N(r.w = a.w OP b.w;) \
        return r; \
    }

#define SUMI_C_DEF_ISOP(N, VT, ST, NAME, OP) \
    SUMI_INLINE VT sumi_ivec##N##_##NAME(VT a, ST s) { \
        VT r; r.x = a.x OP s; r.y = a.y OP s; \
        SUMI_C_Z##N(r.z = a.z OP s;) SUMI_C_W##N(r.w = a.w OP s;) \
        return r; \
    }

#define SUMI_C_DEF_IFAMILY(N, VT, ST) \
    SUMI_C_DEF_ISPLAT(N, VT, ST) \
    SUMI_C_DEF_IBINOP(N, VT, add, +) \
    SUMI_C_DEF_IBINOP(N, VT, sub, -) \
    SUMI_C_DEF_IBINOP(N, VT, mul, *) \
    SUMI_C_DEF_ISOP(N, VT, ST, scale, *) \
    SUMI_INLINE VT sumi_ivec##N##_neg(VT a) { return sumi_ivec##N##_scale(a, (ST)-1); } \
    SUMI_INLINE VT sumi_ivec##N##_min(VT a, VT b) { \
        VT r; r.x = a.x < b.x ? a.x : b.x; r.y = a.y < b.y ? a.y : b.y; \
        SUMI_C_Z##N(r.z = a.z < b.z ? a.z : b.z;) SUMI_C_W##N(r.w = a.w < b.w ? a.w : b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_ivec##N##_max(VT a, VT b) { \
        VT r; r.x = a.x > b.x ? a.x : b.x; r.y = a.y > b.y ? a.y : b.y; \
        SUMI_C_Z##N(r.z = a.z > b.z ? a.z : b.z;) SUMI_C_W##N(r.w = a.w > b.w ? a.w : b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_ivec##N##_clamp(VT a, ST lo, ST hi) { \
        return sumi_ivec##N##_min(sumi_ivec##N##_max(a, sumi_ivec##N##_splat(lo)), sumi_ivec##N##_splat(hi)); \
    }

SUMI_C_DEF_IFAMILY(2, sumi_ivec2, int32_t)
SUMI_C_DEF_IFAMILY(3, sumi_ivec3, int32_t)
SUMI_C_DEF_IFAMILY(4, sumi_ivec4, int32_t)

#define SUMI_C_DEF_UFAMILY(N, VT) \
    SUMI_INLINE VT sumi_uvec##N##_splat(uint32_t s) { \
        VT r; r.x = s; r.y = s; \
        SUMI_C_Z##N(r.z = s;) SUMI_C_W##N(r.w = s;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_add(VT a, VT b) { \
        VT r; r.x = a.x + b.x; r.y = a.y + b.y; \
        SUMI_C_Z##N(r.z = a.z + b.z;) SUMI_C_W##N(r.w = a.w + b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_sub(VT a, VT b) { \
        VT r; r.x = a.x - b.x; r.y = a.y - b.y; \
        SUMI_C_Z##N(r.z = a.z - b.z;) SUMI_C_W##N(r.w = a.w - b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_mul(VT a, VT b) { \
        VT r; r.x = a.x * b.x; r.y = a.y * b.y; \
        SUMI_C_Z##N(r.z = a.z * b.z;) SUMI_C_W##N(r.w = a.w * b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_scale(VT a, uint32_t s) { \
        VT r; r.x = a.x * s; r.y = a.y * s; \
        SUMI_C_Z##N(r.z = a.z * s;) SUMI_C_W##N(r.w = a.w * s;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_min(VT a, VT b) { \
        VT r; r.x = a.x < b.x ? a.x : b.x; r.y = a.y < b.y ? a.y : b.y; \
        SUMI_C_Z##N(r.z = a.z < b.z ? a.z : b.z;) SUMI_C_W##N(r.w = a.w < b.w ? a.w : b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_max(VT a, VT b) { \
        VT r; r.x = a.x > b.x ? a.x : b.x; r.y = a.y > b.y ? a.y : b.y; \
        SUMI_C_Z##N(r.z = a.z > b.z ? a.z : b.z;) SUMI_C_W##N(r.w = a.w > b.w ? a.w : b.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_uvec##N##_clamp(VT a, uint32_t lo, uint32_t hi) { \
        return sumi_uvec##N##_min(sumi_uvec##N##_max(a, sumi_uvec##N##_splat(lo)), sumi_uvec##N##_splat(hi)); \
    }

SUMI_C_DEF_UFAMILY(2, sumi_uvec2)
SUMI_C_DEF_UFAMILY(3, sumi_uvec3)
SUMI_C_DEF_UFAMILY(4, sumi_uvec4)

/* Float <-> integer conversions (truncation toward zero, GLSL-style). */
#define SUMI_C_DEF_F2I(N, VT, IT) \
    SUMI_INLINE IT sumi_ivec##N##_from_vec##N(VT v) { \
        IT r; r.x = (int32_t)v.x; r.y = (int32_t)v.y; \
        SUMI_C_Z##N(r.z = (int32_t)v.z;) SUMI_C_W##N(r.w = (int32_t)v.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_vec##N##_from_ivec##N(IT v) { \
        VT r; r.x = (float)v.x; r.y = (float)v.y; \
        SUMI_C_Z##N(r.z = (float)v.z;) SUMI_C_W##N(r.w = (float)v.w;) \
        return r; \
    } \
    SUMI_INLINE sumi_uvec##N sumi_uvec##N##_from_vec##N(VT v) { \
        sumi_uvec##N r; r.x = (uint32_t)(int32_t)v.x; r.y = (uint32_t)(int32_t)v.y; \
        SUMI_C_Z##N(r.z = (uint32_t)(int32_t)v.z;) SUMI_C_W##N(r.w = (uint32_t)(int32_t)v.w;) \
        return r; \
    } \
    SUMI_INLINE VT sumi_vec##N##_from_uvec##N(sumi_uvec##N v) { \
        VT r; r.x = (float)v.x; r.y = (float)v.y; \
        SUMI_C_Z##N(r.z = (float)v.z;) SUMI_C_W##N(r.w = (float)v.w;) \
        return r; \
    }

SUMI_C_DEF_F2I(2, sumi_vec2, sumi_ivec2)
SUMI_C_DEF_F2I(3, sumi_vec3, sumi_ivec3)
SUMI_C_DEF_F2I(4, sumi_vec4, sumi_ivec4)

/* =================================================================================================
 * mat2 / mat3
 * ================================================================================================= */

SUMI_INLINE sumi_mat2 sumi_mat2_identity(void) {
    sumi_mat2 r;
    r.cols[0] = sumi_vec2_make( 1.0f, 0.0f );
    r.cols[1] = sumi_vec2_make( 0.0f, 1.0f );
    return r;
}
SUMI_INLINE sumi_mat2 sumi_mat2_from_cols(sumi_vec2 c0, sumi_vec2 c1) {
    sumi_mat2 r; r.cols[0] = c0; r.cols[1] = c1; return r;
}
SUMI_INLINE sumi_mat2 sumi_mat2_mul(sumi_mat2 a, sumi_mat2 b) {
    return sumi_mat2_from_cols(
        sumi_vec2_add(sumi_vec2_scale(a.cols[0], b.cols[0].x), sumi_vec2_scale(a.cols[1], b.cols[0].y)),
        sumi_vec2_add(sumi_vec2_scale(a.cols[0], b.cols[1].x), sumi_vec2_scale(a.cols[1], b.cols[1].y)));
}
SUMI_INLINE sumi_vec2 sumi_mat2_mul_vec2(sumi_mat2 a, sumi_vec2 v) {
    return sumi_vec2_add(sumi_vec2_scale(a.cols[0], v.x), sumi_vec2_scale(a.cols[1], v.y));
}
SUMI_INLINE sumi_mat2 sumi_mat2_transpose(sumi_mat2 m) {
    return sumi_mat2_from_cols(
        sumi_vec2_make( m.cols[0].x, m.cols[1].x ),
        sumi_vec2_make( m.cols[0].y, m.cols[1].y ));
}
SUMI_INLINE float sumi_mat2_determinant(sumi_mat2 m) {
    return m.cols[0].x * m.cols[1].y - m.cols[1].x * m.cols[0].y;
}
SUMI_INLINE sumi_mat2 sumi_mat2_inverse(sumi_mat2 m) {
    float det = sumi_mat2_determinant(m);
    sumi_mat2 r;
    if (fabsf(det) <= SUMI_C_EPSILON) {
        r.cols[0] = sumi_vec2_splat(0.0f); r.cols[1] = sumi_vec2_splat(0.0f);
        return r;
    }
    float inv = 1.0f / det;
    r.cols[0] = sumi_vec2_make(  m.cols[1].y * inv, -m.cols[0].y * inv );
    r.cols[1] = sumi_vec2_make( -m.cols[1].x * inv,  m.cols[0].x * inv );
    return r;
}

SUMI_INLINE sumi_mat3 sumi_mat3_identity(void) {
    sumi_mat3 r;
    r.cols[0] = sumi_vec3_make( 1.0f, 0.0f, 0.0f );
    r.cols[1] = sumi_vec3_make( 0.0f, 1.0f, 0.0f );
    r.cols[2] = sumi_vec3_make( 0.0f, 0.0f, 1.0f );
    return r;
}
SUMI_INLINE sumi_mat3 sumi_mat3_from_cols(sumi_vec3 c0, sumi_vec3 c1, sumi_vec3 c2) {
    sumi_mat3 r; r.cols[0] = c0; r.cols[1] = c1; r.cols[2] = c2; return r;
}
SUMI_INLINE sumi_mat3 sumi_mat3_mul(sumi_mat3 a, sumi_mat3 b) {
    sumi_mat3 r;
    for (int i = 0; i < 3; ++i) {
        r.cols[i] = sumi_vec3_add(sumi_vec3_add(
            sumi_vec3_scale(a.cols[0], b.cols[i].x),
            sumi_vec3_scale(a.cols[1], b.cols[i].y)),
            sumi_vec3_scale(a.cols[2], b.cols[i].z));
    }
    return r;
}
SUMI_INLINE sumi_vec3 sumi_mat3_mul_vec3(sumi_mat3 a, sumi_vec3 v) {
    return sumi_vec3_add(sumi_vec3_add(
        sumi_vec3_scale(a.cols[0], v.x), sumi_vec3_scale(a.cols[1], v.y)),
        sumi_vec3_scale(a.cols[2], v.z));
}
SUMI_INLINE sumi_mat3 sumi_mat3_transpose(sumi_mat3 m) {
    sumi_mat3 r;
    r.cols[0] = sumi_vec3_make( m.cols[0].x, m.cols[1].x, m.cols[2].x );
    r.cols[1] = sumi_vec3_make( m.cols[0].y, m.cols[1].y, m.cols[2].y );
    r.cols[2] = sumi_vec3_make( m.cols[0].z, m.cols[1].z, m.cols[2].z );
    return r;
}
SUMI_INLINE float sumi_mat3_determinant(sumi_mat3 m) {
    return m.cols[0].x * (m.cols[1].y * m.cols[2].z - m.cols[2].y * m.cols[1].z)
         - m.cols[1].x * (m.cols[0].y * m.cols[2].z - m.cols[2].y * m.cols[0].z)
         + m.cols[2].x * (m.cols[0].y * m.cols[1].z - m.cols[1].y * m.cols[0].z);
}
SUMI_INLINE sumi_mat3 sumi_mat3_inverse(sumi_mat3 m) {
    float det = sumi_mat3_determinant(m);
    sumi_mat3 r;
    if (fabsf(det) <= SUMI_C_EPSILON) {
        r.cols[0] = sumi_vec3_splat(0.0f);
        r.cols[1] = sumi_vec3_splat(0.0f);
        r.cols[2] = sumi_vec3_splat(0.0f);
        return r;
    }
    float inv = 1.0f / det;
    r.cols[0].x =  (m.cols[1].y * m.cols[2].z - m.cols[2].y * m.cols[1].z) * inv;
    r.cols[0].y = -(m.cols[0].y * m.cols[2].z - m.cols[2].y * m.cols[0].z) * inv;
    r.cols[0].z =  (m.cols[0].y * m.cols[1].z - m.cols[1].y * m.cols[0].z) * inv;
    r.cols[1].x = -(m.cols[1].x * m.cols[2].z - m.cols[2].x * m.cols[1].z) * inv;
    r.cols[1].y =  (m.cols[0].x * m.cols[2].z - m.cols[2].x * m.cols[0].z) * inv;
    r.cols[1].z = -(m.cols[0].x * m.cols[1].z - m.cols[1].x * m.cols[0].z) * inv;
    r.cols[2].x =  (m.cols[1].x * m.cols[2].y - m.cols[2].x * m.cols[1].y) * inv;
    r.cols[2].y = -(m.cols[0].x * m.cols[2].y - m.cols[2].x * m.cols[0].y) * inv;
    r.cols[2].z =  (m.cols[0].x * m.cols[1].y - m.cols[1].x * m.cols[0].y) * inv;
    return r;
}

/* =================================================================================================
 * Quaternions — (x, y, z, w) storage
 * ================================================================================================= */

SUMI_INLINE sumi_quat sumi_quat_identity(void) { sumi_quat r = { 0.0f, 0.0f, 0.0f, 1.0f }; return r; }
SUMI_INLINE sumi_quat sumi_quat_xyzw(float x, float y, float z, float w) { sumi_quat r = { x, y, z, w }; return r; }
SUMI_INLINE sumi_quat sumi_quat_wxyz(float w, float x, float y, float z) { sumi_quat r = { x, y, z, w }; return r; }

SUMI_INLINE float sumi_quat_dot(sumi_quat a, sumi_quat b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
SUMI_INLINE float sumi_quat_length(sumi_quat q) { return sqrtf(sumi_quat_dot(q, q)); }
SUMI_INLINE sumi_quat sumi_quat_scale(sumi_quat q, float s) {
    sumi_quat r = { q.x * s, q.y * s, q.z * s, q.w * s }; return r;
}
SUMI_INLINE sumi_quat sumi_quat_normalize(sumi_quat q) {
    float l = sumi_quat_length(q);
    return l > SUMI_C_EPSILON ? sumi_quat_scale(q, 1.0f / l) : sumi_quat_identity();
}
SUMI_INLINE sumi_quat sumi_quat_conjugate(sumi_quat q) {
    sumi_quat r = { -q.x, -q.y, -q.z, q.w }; return r;
}
SUMI_INLINE sumi_quat sumi_quat_inverse(sumi_quat q) {
    float d = sumi_quat_dot(q, q);
    return d > SUMI_C_EPSILON ? sumi_quat_scale(sumi_quat_conjugate(q), 1.0f / d) : sumi_quat_identity();
}
/* Hamilton product: (a * b) rotates by b first, then a. */
SUMI_INLINE sumi_quat sumi_quat_mul(sumi_quat a, sumi_quat b) {
    sumi_quat r = {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
    return r;
}
SUMI_INLINE sumi_vec3 sumi_quat_rotate_vec3(sumi_quat q, sumi_vec3 v) {
    sumi_vec3 qv = { q.x, q.y, q.z };
    sumi_vec3 t = sumi_vec3_scale(sumi_vec3_cross(qv, v), 2.0f);
    return sumi_vec3_add(sumi_vec3_add(v, sumi_vec3_scale(t, q.w)), sumi_vec3_cross(qv, t));
}
SUMI_INLINE sumi_quat sumi_quat_from_axis_angle(float angle, sumi_vec3 axis) {
    sumi_vec3 n = sumi_vec3_normalize(axis);
    float s = sinf(angle * 0.5f);
    return sumi_quat_xyzw(n.x * s, n.y * s, n.z * s, cosf(angle * 0.5f));
}
/* Rotation matrix (column-major sumi_mat3) -> quaternion. Shepperd's method. */
SUMI_INLINE sumi_quat sumi_quat_from_mat3(sumi_mat3 m) {
    float m00 = m.cols[0].x, m11 = m.cols[1].y, m22 = m.cols[2].z;
    float trace = m00 + m11 + m22;
    sumi_quat q;
    if (trace > 0.0f) {
        float s = sqrtf(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m.cols[1].z - m.cols[2].y) / s;
        q.y = (m.cols[2].x - m.cols[0].z) / s;
        q.z = (m.cols[0].y - m.cols[1].x) / s;
    } else if (m00 > m11 && m00 > m22) {
        float s = sqrtf(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m.cols[1].z - m.cols[2].y) / s;
        q.x = 0.25f * s;
        q.y = (m.cols[1].x + m.cols[0].y) / s;
        q.z = (m.cols[2].x + m.cols[0].z) / s;
    } else if (m11 > m22) {
        float s = sqrtf(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m.cols[2].x - m.cols[0].z) / s;
        q.x = (m.cols[1].x + m.cols[0].y) / s;
        q.y = 0.25f * s;
        q.z = (m.cols[2].y + m.cols[1].z) / s;
    } else {
        float s = sqrtf(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m.cols[0].y - m.cols[1].x) / s;
        q.x = (m.cols[2].x + m.cols[0].z) / s;
        q.y = (m.cols[2].y + m.cols[1].z) / s;
        q.z = 0.25f * s;
    }
    return sumi_quat_normalize(q);
}
SUMI_INLINE sumi_mat3 sumi_quat_to_mat3(sumi_quat q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float x2 = x + x, y2 = y + y, z2 = z + z;
    float xx = x * x2, yy = y * y2, zz = z * z2;
    float xy = x * y2, xz = x * z2, yz = y * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;
    return sumi_mat3_from_cols(
        sumi_vec3_make( 1.0f - (yy + zz), xy + wz, xz - wy ),
        sumi_vec3_make( xy - wz, 1.0f - (xx + zz), yz + wx ),
        sumi_vec3_make( xz + wy, yz - wx, 1.0f - (xx + yy) ));
}
SUMI_INLINE sumi_mat4 sumi_quat_to_mat4(sumi_quat q); /* defined after sumi_mat4 helpers */

/* Shortest-arc rotation taking unit vector a to unit vector b. */
SUMI_INLINE sumi_quat sumi_quat_from_to(sumi_vec3 a, sumi_vec3 b) {
    float d = sumi_vec3_dot(a, b);
    if (d >= 1.0f - SUMI_C_EPSILON) return sumi_quat_identity();
    if (d <= -1.0f + SUMI_C_EPSILON) {
        /* Antiparallel: rotate 180 degrees about any axis orthogonal to a. */
        sumi_vec3 h = (fabsf(a.x) < 0.57735026919f)
            ? sumi_vec3_make( 1.0f, 0.0f, 0.0f )
            : ((fabsf(a.y) < 0.57735026919f)
                ? sumi_vec3_make( 0.0f, 1.0f, 0.0f )
                : sumi_vec3_make( 0.0f, 0.0f, 1.0f ));
        sumi_vec3 axis = sumi_vec3_normalize(sumi_vec3_cross(a, h));
        return sumi_quat_xyzw(axis.x, axis.y, axis.z, 0.0f);
    }
    sumi_vec3 c = sumi_vec3_cross(a, b);
    float s = sqrtf((1.0f + d) * 2.0f);
    float inv = 1.0f / s;
    return sumi_quat_normalize(sumi_quat_xyzw(c.x * inv, c.y * inv, c.z * inv, s * 0.5f));
}
/* Rotation whose +Z axis points along `forward` (left-handed look convention,
 * matching Unity's Quaternion.LookRotation). `up` is a hint, re-orthogonalized. */
SUMI_INLINE sumi_quat sumi_quat_look_rotation(sumi_vec3 forward, sumi_vec3 up) {
    sumi_vec3 z = sumi_vec3_normalize(forward);
    sumi_vec3 x = sumi_vec3_cross(up, z);
    if (sumi_vec3_length(x) <= SUMI_C_EPSILON) {
        /* up parallel to forward: pick a different hint */
        sumi_vec3 alt = (fabsf(z.y) < 0.999f)
            ? sumi_vec3_make( 0.0f, 1.0f, 0.0f )
            : sumi_vec3_make( 1.0f, 0.0f, 0.0f );
        x = sumi_vec3_cross(alt, z);
    }
    x = sumi_vec3_normalize(x);
    sumi_vec3 y = sumi_vec3_cross(z, x);
    return sumi_quat_from_mat3(sumi_mat3_from_cols(x, y, z));
}
SUMI_INLINE sumi_quat sumi_quat_nlerp(sumi_quat a, sumi_quat b, float t) {
    float d = sumi_quat_dot(a, b);
    sumi_quat bb = d < 0.0f ? sumi_quat_scale(b, -1.0f) : b;
    sumi_quat r = {
        sumi_mixf(a.x, bb.x, t), sumi_mixf(a.y, bb.y, t),
        sumi_mixf(a.z, bb.z, t), sumi_mixf(a.w, bb.w, t)
    };
    return sumi_quat_normalize(r);
}
SUMI_INLINE sumi_quat sumi_quat_slerp(sumi_quat a, sumi_quat b, float t) {
    float d = sumi_quat_dot(a, b);
    sumi_quat bb = b;
    if (d < 0.0f) { bb = sumi_quat_scale(b, -1.0f); d = -d; }
    if (d > 1.0f - SUMI_C_EPSILON) return sumi_quat_nlerp(a, bb, t);
    float theta = acosf(sumi_clampf(d, -1.0f, 1.0f));
    float sinT = sinf(theta);
    float wa = sinf((1.0f - t) * theta) / sinT;
    float wb = sinf(t * theta) / sinT;
    sumi_quat r = {
        a.x * wa + bb.x * wb, a.y * wa + bb.y * wb,
        a.z * wa + bb.z * wb, a.w * wa + bb.w * wb
    };
    return sumi_quat_normalize(r);
}
/* Swing-twist decomposition about `axis` (unit): q = swing * twist. */
SUMI_INLINE void sumi_quat_swing_twist(sumi_quat q, sumi_vec3 axis,
                                       sumi_quat * SUMI_RESTRICT swing,
                                       sumi_quat * SUMI_RESTRICT twist) {
    sumi_vec3 qv = { q.x, q.y, q.z };
    float d = sumi_vec3_dot(qv, axis);
    sumi_vec3 p = sumi_vec3_scale(axis, d);
    sumi_quat tw = sumi_quat_xyzw(p.x, p.y, p.z, q.w);
    float l = sumi_quat_length(tw);
    tw = l > SUMI_C_EPSILON ? sumi_quat_scale(tw, 1.0f / l) : sumi_quat_identity();
    *twist = tw;
    *swing = sumi_quat_mul(q, sumi_quat_conjugate(tw));
}

/* =================================================================================================
 * mat4 — basics
 * ================================================================================================= */

SUMI_INLINE sumi_mat4 sumi_mat4_zero(void) {
    sumi_mat4 m;
    for (int i = 0; i < 4; ++i) m.cols[i] = sumi_vec4_splat(0.0f);
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_identity(void) {
    sumi_mat4 m = sumi_mat4_zero();
    m.cols[0].x = 1.0f; m.cols[1].y = 1.0f; m.cols[2].z = 1.0f; m.cols[3].w = 1.0f;
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_from_cols(sumi_vec4 c0, sumi_vec4 c1, sumi_vec4 c2, sumi_vec4 c3) {
    sumi_mat4 m; m.cols[0] = c0; m.cols[1] = c1; m.cols[2] = c2; m.cols[3] = c3; return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_scale(sumi_mat4 m, float s) {
    for (int i = 0; i < 4; ++i) m.cols[i] = sumi_vec4_scale(m.cols[i], s);
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_add(sumi_mat4 a, sumi_mat4 b) {
    sumi_mat4 m;
    for (int i = 0; i < 4; ++i) m.cols[i] = sumi_vec4_add(a.cols[i], b.cols[i]);
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_sub(sumi_mat4 a, sumi_mat4 b) {
    sumi_mat4 m;
    for (int i = 0; i < 4; ++i) m.cols[i] = sumi_vec4_sub(a.cols[i], b.cols[i]);
    return m;
}

SUMI_INLINE sumi_mat4 sumi_quat_to_mat4(sumi_quat q) {
    sumi_mat3 r = sumi_quat_to_mat3(q);
    sumi_mat4 m;
    m.cols[0] = sumi_vec4_make( r.cols[0].x, r.cols[0].y, r.cols[0].z, 0.0f );
    m.cols[1] = sumi_vec4_make( r.cols[1].x, r.cols[1].y, r.cols[1].z, 0.0f );
    m.cols[2] = sumi_vec4_make( r.cols[2].x, r.cols[2].y, r.cols[2].z, 0.0f );
    m.cols[3] = sumi_vec4_make( 0.0f, 0.0f, 0.0f, 1.0f );
    return m;
}

/* =================================================================================================
 * SIMD primitives (compile-time selected; SUMI_FORCE_SCALAR disables)
 * =================================================================================================
 * The cofactor inverse below is expressed once against these primitives.
 * Minors: for column pair (a,b), L = (m0,m1,m2,0) and H = (m5,-m4,m3,0)
 * where mIJ = a[I]*b[J] - a[J]*b[I] over row pairs (01,02,03,12,13,23).
 */

#if SUMI_SIMD_NEON

typedef float32x4_t sumi__sv;

SUMI_INLINE sumi__sv sumi__ld4(const void* p) { sumi__sv v; memcpy(&v, p, 16); return v; }
SUMI_INLINE void sumi__st4(void* p, sumi__sv v) { memcpy(p, &v, 16); }
SUMI_INLINE sumi__sv sumi__ext1(sumi__sv v) { return vextq_f32(v, v, 1); }
SUMI_INLINE sumi__sv sumi__bcast0(sumi__sv v) { return vdupq_laneq_f32(v, 0); }
SUMI_INLINE sumi__sv sumi__zero3(sumi__sv v) { return vsetq_lane_f32(0.0f, v, 3); }
SUMI_INLINE float sumi__extract(sumi__sv v) { return vgetq_lane_f32(v, 0); }
SUMI_INLINE sumi__sv sumi__loadf(const float* p) { return vld1q_f32(p); }
SUMI_INLINE sumi__sv sumi__add(sumi__sv a, sumi__sv b) { return vaddq_f32(a, b); }
SUMI_INLINE sumi__sv sumi__sub(sumi__sv a, sumi__sv b) { return vsubq_f32(a, b); }
SUMI_INLINE sumi__sv sumi__mul(sumi__sv a, sumi__sv b) { return vmulq_f32(a, b); }
SUMI_INLINE sumi__sv sumi__vscale(sumi__sv a, float s) { return vmulq_n_f32(a, s); }

/* Rotate only lanes 0-2 (lane 3 preserved): yzx = (y,z,x,w), zxy = (z,x,y,w). */
SUMI_INLINE sumi__sv sumi__yzx(sumi__sv v) {
    sumi__sv r = vextq_f32(v, v, 1);
    r = vsetq_lane_f32(vgetq_lane_f32(v, 0), r, 2);
    r = vsetq_lane_f32(vgetq_lane_f32(v, 3), r, 3);
    return r;
}
SUMI_INLINE sumi__sv sumi__zxy(sumi__sv v) {
    sumi__sv r = vextq_f32(v, v, 2);
    r = vsetq_lane_f32(vgetq_lane_f32(v, 0), r, 1);
    r = vsetq_lane_f32(vgetq_lane_f32(v, 1), r, 2);
    r = vsetq_lane_f32(vgetq_lane_f32(v, 3), r, 3);
    return r;
}
SUMI_INLINE sumi__sv sumi__cross3(sumi__sv u, sumi__sv v) {
    return vsubq_f32(vmulq_f32(sumi__yzx(u), sumi__zxy(v)),
                     vmulq_f32(sumi__zxy(u), sumi__yzx(v)));
}
/* Broadcast sum of lanes 0-2; lane 3 of both inputs must be zero. */
SUMI_INLINE sumi__sv sumi__dot3b(sumi__sv a, sumi__sv b) {
    sumi__sv p = vmulq_f32(a, b);
    sumi__sv s = vpaddq_f32(p, p);
    return vpaddq_f32(s, s);
}
SUMI_INLINE sumi__sv sumi__fswz(sumi__sv c) { /* (x, z, w, 0) */
    sumi__sv r = vsetq_lane_f32(vgetq_lane_f32(c, 2), c, 1);
    r = vsetq_lane_f32(vgetq_lane_f32(c, 3), r, 2);
    return vsetq_lane_f32(0.0f, r, 3);
}
SUMI_INLINE sumi__sv sumi__gswz(sumi__sv c) { /* (x, y, w, 0) */
    sumi__sv r = vsetq_lane_f32(vgetq_lane_f32(c, 3), c, 2);
    return vsetq_lane_f32(0.0f, r, 3);
}
SUMI_INLINE sumi__sv sumi__assemble(sumi__sv a, sumi__sv b, sumi__sv c, sumi__sv d) {
    sumi__sv ab = vzipq_f32(a, b).val[0];
    sumi__sv cd = vzipq_f32(c, d).val[0];
    return vcombine_f32(vget_low_f32(ab), vget_low_f32(cd));
}
SUMI_INLINE sumi__sv sumi__sign13(sumi__sv v) { /* * (1,-1,1,-1) */
    static const float s[4] = { 1.0f, -1.0f, 1.0f, -1.0f };
    return vmulq_f32(v, vld1q_f32(s));
}

#elif SUMI_SIMD_SSE

typedef __m128 sumi__sv;

SUMI_INLINE sumi__sv sumi__ld4(const void* p) { sumi__sv v; memcpy(&v, p, 16); return v; }
SUMI_INLINE void sumi__st4(void* p, sumi__sv v) { memcpy(p, &v, 16); }
SUMI_INLINE sumi__sv sumi__ext1(sumi__sv v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 3, 2, 1)); }
SUMI_INLINE sumi__sv sumi__bcast0(sumi__sv v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 0, 0, 0)); }
SUMI_INLINE sumi__sv sumi__zero3(sumi__sv v) {
    return _mm_and_ps(v, _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)));
}
SUMI_INLINE float sumi__extract(sumi__sv v) { return _mm_cvtss_f32(v); }
SUMI_INLINE sumi__sv sumi__loadf(const float* p) { sumi__sv v; memcpy(&v, p, 16); return v; }
SUMI_INLINE sumi__sv sumi__add(sumi__sv a, sumi__sv b) { return _mm_add_ps(a, b); }
SUMI_INLINE sumi__sv sumi__sub(sumi__sv a, sumi__sv b) { return _mm_sub_ps(a, b); }
SUMI_INLINE sumi__sv sumi__mul(sumi__sv a, sumi__sv b) { return _mm_mul_ps(a, b); }
SUMI_INLINE sumi__sv sumi__vscale(sumi__sv a, float s) { return _mm_mul_ps(a, _mm_set1_ps(s)); }
SUMI_INLINE sumi__sv sumi__yzx(sumi__sv v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 0, 2, 1)); }
SUMI_INLINE sumi__sv sumi__zxy(sumi__sv v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 1, 0, 2)); }
SUMI_INLINE sumi__sv sumi__cross3(sumi__sv u, sumi__sv v) {
    return _mm_sub_ps(_mm_mul_ps(sumi__yzx(u), sumi__zxy(v)),
                      _mm_mul_ps(sumi__zxy(u), sumi__yzx(v)));
}
SUMI_INLINE sumi__sv sumi__dot3b(sumi__sv a, sumi__sv b) {
    sumi__sv p = _mm_mul_ps(a, b);
    sumi__sv s = _mm_add_ps(p, _mm_movehl_ps(p, p));
    s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_shuffle_ps(s, s, _MM_SHUFFLE(0, 0, 0, 0));
}
SUMI_INLINE sumi__sv sumi__fswz(sumi__sv c) { /* (x, z, w, 0) */
    return sumi__zero3(_mm_shuffle_ps(c, c, _MM_SHUFFLE(3, 3, 2, 0)));
}
SUMI_INLINE sumi__sv sumi__gswz(sumi__sv c) { /* (x, y, w, 0) */
    return sumi__zero3(_mm_shuffle_ps(c, c, _MM_SHUFFLE(3, 3, 1, 0)));
}
SUMI_INLINE sumi__sv sumi__assemble(sumi__sv a, sumi__sv b, sumi__sv c, sumi__sv d) {
    return _mm_movelh_ps(_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d));
}
SUMI_INLINE sumi__sv sumi__sign13(sumi__sv v) {
    return _mm_mul_ps(v, _mm_set_ps(-1.0f, 1.0f, -1.0f, 1.0f));
}

#endif /* SIMD ISA */

/* =================================================================================================
 * mat4 — multiply / transform / transpose (SIMD + scalar fallback)
 * ================================================================================================= */

SUMI_INLINE sumi_mat4 sumi_mat4_mul(sumi_mat4 a, sumi_mat4 b) {
#if SUMI_SIMD_NEON
    sumi__sv c0 = sumi__ld4(&a.cols[0]), c1 = sumi__ld4(&a.cols[1]);
    sumi__sv c2 = sumi__ld4(&a.cols[2]), c3 = sumi__ld4(&a.cols[3]);
    sumi_mat4 r;
    for (int i = 0; i < 4; ++i) {
        sumi__sv bi = sumi__ld4(&b.cols[i]);
        sumi__sv acc = vmulq_laneq_f32(c0, bi, 0);
        acc = vmlaq_laneq_f32(acc, c1, bi, 1);
        acc = vmlaq_laneq_f32(acc, c2, bi, 2);
        acc = vmlaq_laneq_f32(acc, c3, bi, 3);
        sumi__st4(&r.cols[i], acc);
    }
    return r;
#elif SUMI_SIMD_SSE
    sumi__sv c0 = sumi__ld4(&a.cols[0]), c1 = sumi__ld4(&a.cols[1]);
    sumi__sv c2 = sumi__ld4(&a.cols[2]), c3 = sumi__ld4(&a.cols[3]);
    sumi_mat4 r;
    for (int i = 0; i < 4; ++i) {
        sumi__sv bi = sumi__ld4(&b.cols[i]);
        sumi__sv acc = _mm_mul_ps(c0, _mm_shuffle_ps(bi, bi, _MM_SHUFFLE(0, 0, 0, 0)));
        acc = _mm_add_ps(acc, _mm_mul_ps(c1, _mm_shuffle_ps(bi, bi, _MM_SHUFFLE(1, 1, 1, 1))));
        acc = _mm_add_ps(acc, _mm_mul_ps(c2, _mm_shuffle_ps(bi, bi, _MM_SHUFFLE(2, 2, 2, 2))));
        acc = _mm_add_ps(acc, _mm_mul_ps(c3, _mm_shuffle_ps(bi, bi, _MM_SHUFFLE(3, 3, 3, 3))));
        sumi__st4(&r.cols[i], acc);
    }
    return r;
#else
    sumi_mat4 r;
    for (int i = 0; i < 4; ++i) {
        r.cols[i] = sumi_vec4_add(sumi_vec4_add(
            sumi_vec4_scale(a.cols[0], b.cols[i].x),
            sumi_vec4_scale(a.cols[1], b.cols[i].y)),
            sumi_vec4_add(
            sumi_vec4_scale(a.cols[2], b.cols[i].z),
            sumi_vec4_scale(a.cols[3], b.cols[i].w)));
    }
    return r;
#endif
}

SUMI_INLINE sumi_vec4 sumi_mat4_mul_vec4(sumi_mat4 a, sumi_vec4 v) {
#if SUMI_SIMD_NEON
    sumi__sv c0 = sumi__ld4(&a.cols[0]), c1 = sumi__ld4(&a.cols[1]);
    sumi__sv c2 = sumi__ld4(&a.cols[2]), c3 = sumi__ld4(&a.cols[3]);
    sumi__sv vv = sumi__ld4(&v);
    sumi__sv acc = vmulq_laneq_f32(c0, vv, 0);
    acc = vmlaq_laneq_f32(acc, c1, vv, 1);
    acc = vmlaq_laneq_f32(acc, c2, vv, 2);
    acc = vmlaq_laneq_f32(acc, c3, vv, 3);
    sumi_vec4 r; sumi__st4(&r, acc); return r;
#elif SUMI_SIMD_SSE
    sumi__sv c0 = sumi__ld4(&a.cols[0]), c1 = sumi__ld4(&a.cols[1]);
    sumi__sv c2 = sumi__ld4(&a.cols[2]), c3 = sumi__ld4(&a.cols[3]);
    sumi__sv vv = sumi__ld4(&v);
    sumi__sv acc = _mm_mul_ps(c0, _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(0, 0, 0, 0)));
    acc = _mm_add_ps(acc, _mm_mul_ps(c1, _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(1, 1, 1, 1))));
    acc = _mm_add_ps(acc, _mm_mul_ps(c2, _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(2, 2, 2, 2))));
    acc = _mm_add_ps(acc, _mm_mul_ps(c3, _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(3, 3, 3, 3))));
    sumi_vec4 r; sumi__st4(&r, acc); return r;
#else
    return sumi_vec4_add(sumi_vec4_add(
        sumi_vec4_scale(a.cols[0], v.x), sumi_vec4_scale(a.cols[1], v.y)),
        sumi_vec4_add(sumi_vec4_scale(a.cols[2], v.z), sumi_vec4_scale(a.cols[3], v.w)));
#endif
}

SUMI_INLINE sumi_vec4 sumi_vec4_mul(sumi_vec4 a, sumi_vec4 b) {
#if SUMI_SIMD_NEON
    sumi_vec4 r; sumi__st4(&r, vmulq_f32(sumi__ld4(&a), sumi__ld4(&b))); return r;
#elif SUMI_SIMD_SSE
    sumi_vec4 r; sumi__st4(&r, _mm_mul_ps(sumi__ld4(&a), sumi__ld4(&b))); return r;
#else
    sumi_vec4 r = { a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w }; return r;
#endif
}

SUMI_INLINE sumi_mat4 sumi_mat4_transpose(sumi_mat4 m) {
#if SUMI_SIMD_NEON
    sumi__sv c0 = sumi__ld4(&m.cols[0]), c1 = sumi__ld4(&m.cols[1]);
    sumi__sv c2 = sumi__ld4(&m.cols[2]), c3 = sumi__ld4(&m.cols[3]);
    float32x4x2_t t0 = vtrnq_f32(c0, c1);
    float32x4x2_t t1 = vtrnq_f32(c2, c3);
    sumi_mat4 r;
    sumi__st4(&r.cols[0], vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])));
    sumi__st4(&r.cols[1], vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1])));
    sumi__st4(&r.cols[2], vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])));
    sumi__st4(&r.cols[3], vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1])));
    return r;
#elif SUMI_SIMD_SSE
    sumi__sv c0 = sumi__ld4(&m.cols[0]), c1 = sumi__ld4(&m.cols[1]);
    sumi__sv c2 = sumi__ld4(&m.cols[2]), c3 = sumi__ld4(&m.cols[3]);
    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
    sumi_mat4 r;
    sumi__st4(&r.cols[0], c0);
    sumi__st4(&r.cols[1], c1);
    sumi__st4(&r.cols[2], c2);
    sumi__st4(&r.cols[3], c3);
    return r;
#else
    sumi_mat4 r;
    r.cols[0] = sumi_vec4_make( m.cols[0].x, m.cols[1].x, m.cols[2].x, m.cols[3].x );
    r.cols[1] = sumi_vec4_make( m.cols[0].y, m.cols[1].y, m.cols[2].y, m.cols[3].y );
    r.cols[2] = sumi_vec4_make( m.cols[0].z, m.cols[1].z, m.cols[2].z, m.cols[3].z );
    r.cols[3] = sumi_vec4_make( m.cols[0].w, m.cols[1].w, m.cols[2].w, m.cols[3].w );
    return r;
#endif
}

/* =================================================================================================
 * mat4 — determinant and cofactor inverse
 * =================================================================================================
 * aRC = m.cols[R][C] (column R, row C). b00..b05 are the 2x2 minors of columns
 * (0,1), b06..b11 of columns (2,3), ordered by row pair (01,02,03,12,13,23).
 * No pivoting, no elimination loops. Singular matrices return the zero matrix;
 * the singularity epsilon scales with the matrix magnitude (Hadamard bound).
 */

SUMI_INLINE float sumi_mat4_determinant(sumi_mat4 m) {
    float a00 = m.cols[0].x, a01 = m.cols[0].y, a02 = m.cols[0].z, a03 = m.cols[0].w;
    float a10 = m.cols[1].x, a11 = m.cols[1].y, a12 = m.cols[1].z, a13 = m.cols[1].w;
    float a20 = m.cols[2].x, a21 = m.cols[2].y, a22 = m.cols[2].z, a23 = m.cols[2].w;
    float a30 = m.cols[3].x, a31 = m.cols[3].y, a32 = m.cols[3].z, a33 = m.cols[3].w;

    float b00 = a00 * a11 - a01 * a10;
    float b01 = a00 * a12 - a02 * a10;
    float b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11;
    float b04 = a01 * a13 - a03 * a11;
    float b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30;
    float b07 = a20 * a32 - a22 * a30;
    float b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31;
    float b10 = a21 * a33 - a23 * a31;
    float b11 = a22 * a33 - a23 * a32;

    return b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
}

/* Scale-aware singularity bound shared by all inverse paths. */
SUMI_INLINE bool sumi__mat4_singular(sumi_mat4 m, float det) {
    float mag = 1.0f;
    for (int i = 0; i < 4; ++i) {
        float mx = sumi_maxf(sumi_maxf(fabsf(m.cols[i].x), fabsf(m.cols[i].y)),
                             sumi_maxf(fabsf(m.cols[i].z), fabsf(m.cols[i].w)));
        mag *= mx;
    }
    return fabsf(det) <= SUMI_C_EPSILON * mag;
}

#if SUMI_SIMD_NEON || SUMI_SIMD_SSE

/* SIMD cofactor inverse. L/H hold the packed minors of column pairs (0,1) and
 * (2,3); the adjugate columns are 3-term dot products of element swizzles with
 * minor triples, all lane-3-zeroed so dot3b sums exactly lanes 0-2. */
SUMI_INLINE sumi_mat4 sumi_mat4_inverse(sumi_mat4 m) {
    sumi__sv c0 = sumi__ld4(&m.cols[0]), c1 = sumi__ld4(&m.cols[1]);
    sumi__sv c2 = sumi__ld4(&m.cols[2]), c3 = sumi__ld4(&m.cols[3]);

    sumi__sv e0 = sumi__ext1(c0), e1 = sumi__ext1(c1);
    sumi__sv e2 = sumi__ext1(c2), e3 = sumi__ext1(c3);

    sumi__sv Ls = sumi__zero3(sumi__sub(sumi__mul(sumi__bcast0(c0), e1),
                                        sumi__mul(sumi__bcast0(c1), e0)));
    sumi__sv Hs = sumi__zero3(sumi__cross3(e0, e1));
    sumi__sv Lt = sumi__zero3(sumi__sub(sumi__mul(sumi__bcast0(c2), e3),
                                        sumi__mul(sumi__bcast0(c3), e2)));
    sumi__sv Ht = sumi__zero3(sumi__cross3(e2, e3));

    float det = sumi__extract(sumi__add(sumi__dot3b(Ls, Ht), sumi__dot3b(Hs, Lt)));
    if (sumi__mat4_singular(m, det)) return sumi_mat4_zero();
    float invDet = 1.0f / det;

    /* Unpack minors to scalars: L = (m0,m1,m2), H = (m5,-m4,m3). */
    float ls[4], hs[4], lt[4], ht[4];
    sumi__st4(ls, Ls); sumi__st4(hs, Hs);
    sumi__st4(lt, Lt); sumi__st4(ht, Ht);
    float s[6] = { ls[0], ls[1], ls[2], hs[2], -hs[1], hs[0] };
    float t[6] = { lt[0], lt[1], lt[2], ht[2], -ht[1], ht[0] };

    /* Minor triples for adjugate columns 1..3 (column 0 uses H directly). */
    float Ks[4] = { -s[5], s[2], -s[1], 0.0f };
    float Kt[4] = { -t[5], t[2], -t[1], 0.0f };
    float Js[4] = {  s[4], -s[2], s[0], 0.0f };
    float Jt[4] = {  t[4], -t[2], t[0], 0.0f };
    float Is[4] = { -s[3], s[1], -s[0], 0.0f };
    float It[4] = { -t[3], t[1], -t[0], 0.0f };
    sumi__sv vKs = sumi__loadf(Ks), vKt = sumi__loadf(Kt);
    sumi__sv vJs = sumi__loadf(Js), vJt = sumi__loadf(Jt);
    sumi__sv vIs = sumi__loadf(Is), vIt = sumi__loadf(It);

    sumi__sv f0 = sumi__fswz(c0), f1 = sumi__fswz(c1), f2 = sumi__fswz(c2), f3 = sumi__fswz(c3);
    sumi__sv g0 = sumi__gswz(c0), g1 = sumi__gswz(c1), g2 = sumi__gswz(c2), g3 = sumi__gswz(c3);
    sumi__sv h0 = sumi__zero3(c0), h1 = sumi__zero3(c1), h2 = sumi__zero3(c2), h3 = sumi__zero3(c3);

    sumi_mat4 r;
    sumi__sv col;
    col = sumi__assemble(sumi__dot3b(e1, Ht), sumi__dot3b(e0, Ht),
                         sumi__dot3b(e3, Hs), sumi__dot3b(e2, Hs));
    sumi__st4(&r.cols[0], sumi__vscale(sumi__sign13(col), invDet));
    col = sumi__assemble(sumi__dot3b(f1, vKt), sumi__dot3b(f0, vKt),
                         sumi__dot3b(f3, vKs), sumi__dot3b(f2, vKs));
    sumi__st4(&r.cols[1], sumi__vscale(sumi__sign13(col), invDet));
    col = sumi__assemble(sumi__dot3b(g1, vJt), sumi__dot3b(g0, vJt),
                         sumi__dot3b(g3, vJs), sumi__dot3b(g2, vJs));
    sumi__st4(&r.cols[2], sumi__vscale(sumi__sign13(col), invDet));
    col = sumi__assemble(sumi__dot3b(h1, vIt), sumi__dot3b(h0, vIt),
                         sumi__dot3b(h3, vIs), sumi__dot3b(h2, vIs));
    sumi__st4(&r.cols[3], sumi__vscale(sumi__sign13(col), invDet));
    return r;
}

#else /* scalar fallback */

SUMI_INLINE sumi_mat4 sumi_mat4_inverse(sumi_mat4 m) {
    float a00 = m.cols[0].x, a01 = m.cols[0].y, a02 = m.cols[0].z, a03 = m.cols[0].w;
    float a10 = m.cols[1].x, a11 = m.cols[1].y, a12 = m.cols[1].z, a13 = m.cols[1].w;
    float a20 = m.cols[2].x, a21 = m.cols[2].y, a22 = m.cols[2].z, a23 = m.cols[2].w;
    float a30 = m.cols[3].x, a31 = m.cols[3].y, a32 = m.cols[3].z, a33 = m.cols[3].w;

    float b00 = a00 * a11 - a01 * a10;
    float b01 = a00 * a12 - a02 * a10;
    float b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11;
    float b04 = a01 * a13 - a03 * a11;
    float b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30;
    float b07 = a20 * a32 - a22 * a30;
    float b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31;
    float b10 = a21 * a33 - a23 * a31;
    float b11 = a22 * a33 - a23 * a32;

    float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (sumi__mat4_singular(m, det)) return sumi_mat4_zero();
    float inv = 1.0f / det;

    sumi_mat4 r;
    r.cols[0].x = ( a11 * b11 - a12 * b10 + a13 * b09) * inv;
    r.cols[0].y = (-a01 * b11 + a02 * b10 - a03 * b09) * inv;
    r.cols[0].z = ( a31 * b05 - a32 * b04 + a33 * b03) * inv;
    r.cols[0].w = (-a21 * b05 + a22 * b04 - a23 * b03) * inv;

    r.cols[1].x = (-a10 * b11 + a12 * b08 - a13 * b07) * inv;
    r.cols[1].y = ( a00 * b11 - a02 * b08 + a03 * b07) * inv;
    r.cols[1].z = (-a30 * b05 + a32 * b02 - a33 * b01) * inv;
    r.cols[1].w = ( a20 * b05 - a22 * b02 + a23 * b01) * inv;

    r.cols[2].x = ( a10 * b10 - a11 * b08 + a13 * b06) * inv;
    r.cols[2].y = (-a00 * b10 + a01 * b08 - a03 * b06) * inv;
    r.cols[2].z = ( a30 * b04 - a31 * b02 + a33 * b00) * inv;
    r.cols[2].w = (-a20 * b04 + a21 * b02 - a23 * b00) * inv;

    r.cols[3].x = (-a10 * b09 + a11 * b07 - a12 * b06) * inv;
    r.cols[3].y = ( a00 * b09 - a01 * b07 + a02 * b06) * inv;
    r.cols[3].z = (-a30 * b03 + a31 * b01 - a32 * b00) * inv;
    r.cols[3].w = ( a20 * b03 - a21 * b01 + a22 * b00) * inv;
    return r;
}

#endif /* SIMD inverse */

/* =================================================================================================
 * mat4 — fast transform inverses
 * =================================================================================================
 * inverse_rigid: orthonormal rotation + translation, bottom row [0 0 0 1].
 * inverse_affine: invertible 3x3 (scale/shear allowed) + translation.
 * Both assume their preconditions; no validation is performed.
 */

SUMI_INLINE sumi_mat4 sumi_mat4_inverse_rigid(sumi_mat4 m) {
    sumi_mat4 r = sumi_mat4_identity();
    r.cols[0].x = m.cols[0].x; r.cols[0].y = m.cols[1].x; r.cols[0].z = m.cols[2].x;
    r.cols[1].x = m.cols[0].y; r.cols[1].y = m.cols[1].y; r.cols[1].z = m.cols[2].y;
    r.cols[2].x = m.cols[0].z; r.cols[2].y = m.cols[1].z; r.cols[2].z = m.cols[2].z;
    float tx = m.cols[3].x, ty = m.cols[3].y, tz = m.cols[3].z;
    r.cols[3].x = -(m.cols[0].x * tx + m.cols[0].y * ty + m.cols[0].z * tz);
    r.cols[3].y = -(m.cols[1].x * tx + m.cols[1].y * ty + m.cols[1].z * tz);
    r.cols[3].z = -(m.cols[2].x * tx + m.cols[2].y * ty + m.cols[2].z * tz);
    return r;
}

SUMI_INLINE sumi_mat4 sumi_mat4_inverse_affine(sumi_mat4 m) {
    sumi_mat3 a = sumi_mat3_from_cols(
        sumi_vec3_make( m.cols[0].x, m.cols[0].y, m.cols[0].z ),
        sumi_vec3_make( m.cols[1].x, m.cols[1].y, m.cols[1].z ),
        sumi_vec3_make( m.cols[2].x, m.cols[2].y, m.cols[2].z ));
    sumi_mat3 ia = sumi_mat3_inverse(a);
    sumi_vec3 t = { m.cols[3].x, m.cols[3].y, m.cols[3].z };
    sumi_vec3 nt = sumi_vec3_neg(sumi_mat3_mul_vec3(ia, t));
    sumi_mat4 r;
    r.cols[0] = sumi_vec4_make( ia.cols[0].x, ia.cols[0].y, ia.cols[0].z, 0.0f );
    r.cols[1] = sumi_vec4_make( ia.cols[1].x, ia.cols[1].y, ia.cols[1].z, 0.0f );
    r.cols[2] = sumi_vec4_make( ia.cols[2].x, ia.cols[2].y, ia.cols[2].z, 0.0f );
    r.cols[3] = sumi_vec4_make( nt.x, nt.y, nt.z, 1.0f );
    return r;
}

/* =================================================================================================
 * TRS compose / decompose
 * ================================================================================================= */

SUMI_INLINE sumi_mat4 sumi_mat4_from_trs(sumi_vec3 t, sumi_quat r, sumi_vec3 s) {
    sumi_mat3 rot = sumi_quat_to_mat3(r);
    sumi_mat4 m;
    m.cols[0] = sumi_vec4_make( rot.cols[0].x * s.x, rot.cols[0].y * s.x, rot.cols[0].z * s.x, 0.0f );
    m.cols[1] = sumi_vec4_make( rot.cols[1].x * s.y, rot.cols[1].y * s.y, rot.cols[1].z * s.y, 0.0f );
    m.cols[2] = sumi_vec4_make( rot.cols[2].x * s.z, rot.cols[2].y * s.z, rot.cols[2].z * s.z, 0.0f );
    m.cols[3] = sumi_vec4_make( t.x, t.y, t.z, 1.0f );
    return m;
}
/* Assumes no shear. Returns false for degenerate (zero-scale) columns.
 * A negative upper-3x3 determinant flips the X scale (mirrored transforms). */
SUMI_INLINE bool sumi_mat4_decompose_trs(sumi_mat4 m,
                                         sumi_vec3 * SUMI_RESTRICT t,
                                         sumi_quat * SUMI_RESTRICT r,
                                         sumi_vec3 * SUMI_RESTRICT s) {
    *t = sumi_vec3_make( m.cols[3].x, m.cols[3].y, m.cols[3].z );
    sumi_vec3 c0 = { m.cols[0].x, m.cols[0].y, m.cols[0].z };
    sumi_vec3 c1 = { m.cols[1].x, m.cols[1].y, m.cols[1].z };
    sumi_vec3 c2 = { m.cols[2].x, m.cols[2].y, m.cols[2].z };
    float sx = sumi_vec3_length(c0), sy = sumi_vec3_length(c1), sz = sumi_vec3_length(c2);
    if (sx <= SUMI_C_EPSILON || sy <= SUMI_C_EPSILON || sz <= SUMI_C_EPSILON) return false;
    if (sumi_mat3_determinant(sumi_mat3_from_cols(c0, c1, c2)) < 0.0f) sx = -sx;
    *s = sumi_vec3_make( sx, sy, sz );
    sumi_mat3 rot = sumi_mat3_from_cols(
        sumi_vec3_scale(c0, 1.0f / sx),
        sumi_vec3_scale(c1, 1.0f / sy),
        sumi_vec3_scale(c2, 1.0f / sz));
    *r = sumi_quat_from_mat3(rot);
    return true;
}

/* =================================================================================================
 * Orthonormal basis — Duff et al. 2017, branchless
 * =================================================================================================
 * n must be unit length. Produces tangent/bitangent with (t, b, n) right-handed. */

SUMI_INLINE void sumi_onb_duff(sumi_vec3 n, sumi_vec3 * SUMI_RESTRICT t, sumi_vec3 * SUMI_RESTRICT b) {
    float sg = copysignf(1.0f, n.z);
    float a = -1.0f / (sg + n.z);
    float bb = n.x * n.y * a;
    *t = sumi_vec3_make( 1.0f + sg * n.x * n.x * a, sg * bb, -sg * n.x );
    *b = sumi_vec3_make( bb, sg + n.y * n.y * a, -n.y );
}

/* =================================================================================================
 * Dual quaternions (unit: real = rotation, dual = 0.5 * t * real)
 * ================================================================================================= */

SUMI_INLINE sumi_dualquat sumi_dualquat_identity(void) {
    sumi_dualquat d;
    d.real = sumi_quat_identity();
    d.dual = sumi_quat_xyzw(0.0f, 0.0f, 0.0f, 0.0f);
    return d;
}
SUMI_INLINE sumi_dualquat sumi_dualquat_from_rt(sumi_quat r, sumi_vec3 t) {
    sumi_dualquat d;
    d.real = r; /* assumed unit */
    sumi_quat tq = sumi_quat_xyzw(t.x, t.y, t.z, 0.0f);
    d.dual = sumi_quat_scale(sumi_quat_mul(tq, r), 0.5f);
    return d;
}
SUMI_INLINE sumi_dualquat sumi_dualquat_normalize(sumi_dualquat d) {
    float n = sumi_quat_length(d.real);
    if (n <= SUMI_C_EPSILON) return sumi_dualquat_identity();
    float inv = 1.0f / n;
    d.real = sumi_quat_scale(d.real, inv);
    d.dual = sumi_quat_scale(d.dual, inv);
    /* Re-enforce the unit-DQ constraint dot(real, dual) = 0. */
    float corr = sumi_quat_dot(d.real, d.dual);
    d.dual = sumi_quat_xyzw(d.dual.x - d.real.x * corr, d.dual.y - d.real.y * corr,
                            d.dual.z - d.real.z * corr, d.dual.w - d.real.w * corr);
    return d;
}
SUMI_INLINE sumi_vec3 sumi_dualquat_transform_vector(sumi_dualquat d, sumi_vec3 v) {
    return sumi_quat_rotate_vec3(d.real, v);
}
SUMI_INLINE sumi_vec3 sumi_dualquat_transform_point(sumi_dualquat d, sumi_vec3 v) {
    sumi_quat tq = sumi_quat_scale(sumi_quat_mul(d.dual, sumi_quat_conjugate(d.real)), 2.0f);
    sumi_vec3 t = { tq.x, tq.y, tq.z };
    return sumi_vec3_add(sumi_quat_rotate_vec3(d.real, v), t);
}

/* =================================================================================================
 * Clip-space projections (explicit conventions)
 * =================================================================================================
 * RH: eye looks down -Z, clip.w = -z. NO: [-1,1] depth (OpenGL).
 * ZO: [0,1] depth (Vulkan/Metal). rev_z: near -> 1, far -> 0.
 */

SUMI_INLINE sumi_mat4 sumi_mat4_perspective_rh_no(float fovy, float aspect, float zNear, float zFar) {
    float th = tanf(fovy * 0.5f);
    sumi_mat4 r = sumi_mat4_zero();
    r.cols[0].x = 1.0f / (aspect * th);
    r.cols[1].y = 1.0f / th;
    r.cols[2].z = -(zFar + zNear) / (zFar - zNear);
    r.cols[2].w = -1.0f;
    r.cols[3].z = -(2.0f * zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_INLINE sumi_mat4 sumi_mat4_perspective_rh_zo(float fovy, float aspect, float zNear, float zFar) {
    float th = tanf(fovy * 0.5f);
    sumi_mat4 r = sumi_mat4_zero();
    r.cols[0].x = 1.0f / (aspect * th);
    r.cols[1].y = 1.0f / th;
    r.cols[2].z = -zFar / (zFar - zNear);
    r.cols[2].w = -1.0f;
    r.cols[3].z = -(zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_INLINE sumi_mat4 sumi_mat4_perspective_rh_rev_z(float fovy, float aspect, float zNear, float zFar) {
    float th = tanf(fovy * 0.5f);
    sumi_mat4 r = sumi_mat4_zero();
    r.cols[0].x = 1.0f / (aspect * th);
    r.cols[1].y = 1.0f / th;
    r.cols[2].z = zNear / (zFar - zNear);
    r.cols[2].w = -1.0f;
    r.cols[3].z = (zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_INLINE sumi_mat4 sumi_mat4_perspective_rh_rev_z_inf(float fovy, float aspect, float zNear) {
    float th = tanf(fovy * 0.5f);
    sumi_mat4 r = sumi_mat4_zero();
    r.cols[0].x = 1.0f / (aspect * th);
    r.cols[1].y = 1.0f / th;
    r.cols[2].z = 0.0f;
    r.cols[2].w = -1.0f;
    r.cols[3].z = zNear;
    return r;
}
SUMI_INLINE sumi_mat4 sumi_mat4_ortho_rh_no(float l, float r, float b, float t, float zNear, float zFar) {
    sumi_mat4 m = sumi_mat4_identity();
    m.cols[0].x = 2.0f / (r - l);
    m.cols[1].y = 2.0f / (t - b);
    m.cols[2].z = -2.0f / (zFar - zNear);
    m.cols[3].x = -(r + l) / (r - l);
    m.cols[3].y = -(t + b) / (t - b);
    m.cols[3].z = -(zFar + zNear) / (zFar - zNear);
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_ortho_rh_zo(float l, float r, float b, float t, float zNear, float zFar) {
    sumi_mat4 m = sumi_mat4_identity();
    m.cols[0].x = 2.0f / (r - l);
    m.cols[1].y = 2.0f / (t - b);
    m.cols[2].z = -1.0f / (zFar - zNear);
    m.cols[3].x = -(r + l) / (r - l);
    m.cols[3].y = -(t + b) / (t - b);
    m.cols[3].z = -zNear / (zFar - zNear);
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_look_at_rh(sumi_vec3 eye, sumi_vec3 center, sumi_vec3 up) {
    sumi_vec3 f = sumi_vec3_normalize(sumi_vec3_sub(center, eye));
    sumi_vec3 s = sumi_vec3_normalize(sumi_vec3_cross(f, up));
    sumi_vec3 u = sumi_vec3_cross(s, f);
    sumi_mat4 m = sumi_mat4_identity();
    m.cols[0].x = s.x;  m.cols[1].x = s.y;  m.cols[2].x = s.z;
    m.cols[0].y = u.x;  m.cols[1].y = u.y;  m.cols[2].y = u.z;
    m.cols[0].z = -f.x; m.cols[1].z = -f.y; m.cols[2].z = -f.z;
    m.cols[3].x = -sumi_vec3_dot(s, eye);
    m.cols[3].y = -sumi_vec3_dot(u, eye);
    m.cols[3].z = sumi_vec3_dot(f, eye);
    return m;
}
SUMI_INLINE sumi_mat4 sumi_mat4_look_at_lh(sumi_vec3 eye, sumi_vec3 center, sumi_vec3 up) {
    sumi_vec3 f = sumi_vec3_normalize(sumi_vec3_sub(center, eye));
    sumi_vec3 s = sumi_vec3_normalize(sumi_vec3_cross(up, f));
    sumi_vec3 u = sumi_vec3_cross(f, s);
    sumi_mat4 m = sumi_mat4_identity();
    m.cols[0].x = s.x; m.cols[1].x = s.y; m.cols[2].x = s.z;
    m.cols[0].y = u.x; m.cols[1].y = u.y; m.cols[2].y = u.z;
    m.cols[0].z = f.x; m.cols[1].z = f.y; m.cols[2].z = f.z;
    m.cols[3].x = -sumi_vec3_dot(s, eye);
    m.cols[3].y = -sumi_vec3_dot(u, eye);
    m.cols[3].z = -sumi_vec3_dot(f, eye);
    return m;
}

#endif /* SUMI_C_H */
