/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_f64.h
 * @brief C99 double-precision & large-world math: sumi_dvec2/3/4, sumi_dmat3/4,
 *        sumi_dquat (x,y,z,w order), and camera-relative rebasing helpers that
 *        subtract origins in double before narrowing to float (no jitter at
 *        1e7-meter world coordinates).
 *
 * Strict ISO C99 (also valid C++17). Not available on Metal: MSL and Apple
 * GPUs have no double precision. When included from C++, namespace sumi
 * wrappers are provided (the canonical home of sumi::dvec/dmat/dquat;
 * sumi_double.h is a compatibility shim over this header).
 */

#ifndef SUMI_F64_H
#define SUMI_F64_H

#if !defined(__METAL_VERSION__)

#include "sumi_c.h"
#include <math.h>

#ifndef SUMI_DEPSILON
#define SUMI_DEPSILON 2.220446049250313e-16
#endif

/* =================================================================================================
 * C POD types
 * ================================================================================================= */

typedef struct sumi_dvec2 { double x, y; } sumi_dvec2;
typedef struct sumi_dvec3 { double x, y, z; } sumi_dvec3;
typedef struct sumi_dvec4 { double x, y, z, w; } sumi_dvec4;
typedef struct sumi_dmat3 { sumi_dvec3 cols[3]; } sumi_dmat3;
typedef struct sumi_dmat4 { sumi_dvec4 cols[4]; } sumi_dmat4;
/* (x, y, z, w) order, matching sumi_quat. */
typedef struct sumi_dquat { double x, y, z, w; } sumi_dquat;

SUMI_INLINE sumi_dvec2 sumi_dvec2_make(double x, double y) { sumi_dvec2 v = { x, y }; return v; }
SUMI_INLINE sumi_dvec3 sumi_dvec3_make(double x, double y, double z) { sumi_dvec3 v = { x, y, z }; return v; }
SUMI_INLINE sumi_dvec4 sumi_dvec4_make(double x, double y, double z, double w) { sumi_dvec4 v = { x, y, z, w }; return v; }

/* =================================================================================================
 * C double vector ops (generators reuse the SUMI_C_Z/W component macros)
 * ================================================================================================= */

#define SUMI_F64_BINOP(N, NAME, OP) \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_##NAME(sumi_dvec##N a, sumi_dvec##N b) { \
        sumi_dvec##N r; r.x = a.x OP b.x; r.y = a.y OP b.y; \
        SUMI_C_Z##N(r.z = a.z OP b.z;) SUMI_C_W##N(r.w = a.w OP b.w;) \
        return r; \
    }
#define SUMI_F64_SOP(N, NAME, OP) \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_##NAME(sumi_dvec##N a, double s) { \
        sumi_dvec##N r; r.x = a.x OP s; r.y = a.y OP s; \
        SUMI_C_Z##N(r.z = a.z OP s;) SUMI_C_W##N(r.w = a.w OP s;) \
        return r; \
    }
#define SUMI_F64_DOT(N, EXTRA) \
    SUMI_INLINE double sumi_dvec##N##_dot(sumi_dvec##N a, sumi_dvec##N b) { \
        return a.x * b.x + a.y * b.y EXTRA; \
    }
#define SUMI_F64_LEN(N) \
    SUMI_INLINE double sumi_dvec##N##_length(sumi_dvec##N a) { return sqrt(sumi_dvec##N##_dot(a, a)); } \
    SUMI_INLINE double sumi_dvec##N##_distance(sumi_dvec##N a, sumi_dvec##N b) { \
        return sumi_dvec##N##_length(sumi_dvec##N##_sub(a, b)); \
    } \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_normalize(sumi_dvec##N a) { \
        double l = sumi_dvec##N##_length(a); \
        return l > SUMI_DEPSILON ? sumi_dvec##N##_scale(a, 1.0 / l) : sumi_dvec##N##_splat(0.0); \
    }
#define SUMI_F64_FAMILY(N) \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_splat(double s) { \
        sumi_dvec##N r; r.x = s; r.y = s; \
        SUMI_C_Z##N(r.z = s;) SUMI_C_W##N(r.w = s;) \
        return r; \
    } \
    SUMI_F64_BINOP(N, add, +) \
    SUMI_F64_BINOP(N, sub, -) \
    SUMI_F64_BINOP(N, mul, *) \
    SUMI_F64_BINOP(N, div, /) \
    SUMI_F64_SOP(N, scale, *) \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_neg(sumi_dvec##N a) { return sumi_dvec##N##_scale(a, -1.0); } \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_min(sumi_dvec##N a, sumi_dvec##N b) { \
        sumi_dvec##N r; r.x = a.x < b.x ? a.x : b.x; r.y = a.y < b.y ? a.y : b.y; \
        SUMI_C_Z##N(r.z = a.z < b.z ? a.z : b.z;) SUMI_C_W##N(r.w = a.w < b.w ? a.w : b.w;) \
        return r; \
    } \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_max(sumi_dvec##N a, sumi_dvec##N b) { \
        sumi_dvec##N r; r.x = a.x > b.x ? a.x : b.x; r.y = a.y > b.y ? a.y : b.y; \
        SUMI_C_Z##N(r.z = a.z > b.z ? a.z : b.z;) SUMI_C_W##N(r.w = a.w > b.w ? a.w : b.w;) \
        return r; \
    } \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_clamp(sumi_dvec##N a, double lo, double hi) { \
        return sumi_dvec##N##_min(sumi_dvec##N##_max(a, sumi_dvec##N##_splat(lo)), sumi_dvec##N##_splat(hi)); \
    } \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_mix(sumi_dvec##N a, sumi_dvec##N b, double t) { \
        return sumi_dvec##N##_add(sumi_dvec##N##_scale(a, 1.0 - t), sumi_dvec##N##_scale(b, t)); \
    } \
    SUMI_INLINE sumi_dvec##N sumi_dvec##N##_abs(sumi_dvec##N a) { \
        sumi_dvec##N r; r.x = fabs(a.x); r.y = fabs(a.y); \
        SUMI_C_Z##N(r.z = fabs(a.z);) SUMI_C_W##N(r.w = fabs(a.w);) \
        return r; \
    }

SUMI_F64_FAMILY(2)
SUMI_F64_FAMILY(3)
SUMI_F64_FAMILY(4)
SUMI_F64_DOT(2, )
SUMI_F64_DOT(3, + a.z * b.z)
SUMI_F64_DOT(4, + a.z * b.z + a.w * b.w)
SUMI_F64_LEN(2)
SUMI_F64_LEN(3)
SUMI_F64_LEN(4)

SUMI_INLINE sumi_dvec3 sumi_dvec3_cross(sumi_dvec3 a, sumi_dvec3 b) {
    return sumi_dvec3_make(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

/* =================================================================================================
 * C double matrices (column-major, cofactor inverses)
 * ================================================================================================= */

SUMI_INLINE sumi_dmat3 sumi_dmat3_identity(void) {
    sumi_dmat3 m;
    m.cols[0] = sumi_dvec3_make(1, 0, 0);
    m.cols[1] = sumi_dvec3_make(0, 1, 0);
    m.cols[2] = sumi_dvec3_make(0, 0, 1);
    return m;
}
SUMI_INLINE sumi_dmat3 sumi_dmat3_from_cols(sumi_dvec3 c0, sumi_dvec3 c1, sumi_dvec3 c2) {
    sumi_dmat3 m; m.cols[0] = c0; m.cols[1] = c1; m.cols[2] = c2; return m;
}
SUMI_INLINE sumi_dmat3 sumi_dmat3_mul(sumi_dmat3 a, sumi_dmat3 b) {
    sumi_dmat3 r;
    for (int i = 0; i < 3; ++i) {
        r.cols[i] = sumi_dvec3_add(sumi_dvec3_add(
            sumi_dvec3_scale(a.cols[0], b.cols[i].x),
            sumi_dvec3_scale(a.cols[1], b.cols[i].y)),
            sumi_dvec3_scale(a.cols[2], b.cols[i].z));
    }
    return r;
}
SUMI_INLINE sumi_dvec3 sumi_dmat3_mul_vec3(sumi_dmat3 a, sumi_dvec3 v) {
    return sumi_dvec3_add(sumi_dvec3_add(
        sumi_dvec3_scale(a.cols[0], v.x), sumi_dvec3_scale(a.cols[1], v.y)),
        sumi_dvec3_scale(a.cols[2], v.z));
}
SUMI_INLINE sumi_dmat3 sumi_dmat3_transpose(sumi_dmat3 m) {
    return sumi_dmat3_from_cols(
        sumi_dvec3_make(m.cols[0].x, m.cols[1].x, m.cols[2].x),
        sumi_dvec3_make(m.cols[0].y, m.cols[1].y, m.cols[2].y),
        sumi_dvec3_make(m.cols[0].z, m.cols[1].z, m.cols[2].z));
}
SUMI_INLINE double sumi_dmat3_determinant(sumi_dmat3 m) {
    return m.cols[0].x * (m.cols[1].y * m.cols[2].z - m.cols[2].y * m.cols[1].z)
         - m.cols[1].x * (m.cols[0].y * m.cols[2].z - m.cols[2].y * m.cols[0].z)
         + m.cols[2].x * (m.cols[0].y * m.cols[1].z - m.cols[1].y * m.cols[0].z);
}
SUMI_INLINE sumi_dmat3 sumi_dmat3_inverse(sumi_dmat3 m) {
    double det = sumi_dmat3_determinant(m);
    sumi_dmat3 r;
    if (fabs(det) <= SUMI_DEPSILON) {
        r.cols[0] = sumi_dvec3_splat(0); r.cols[1] = sumi_dvec3_splat(0); r.cols[2] = sumi_dvec3_splat(0);
        return r;
    }
    double inv = 1.0 / det;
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

SUMI_INLINE sumi_dmat4 sumi_dmat4_identity(void) {
    sumi_dmat4 m;
    m.cols[0] = sumi_dvec4_make(1, 0, 0, 0);
    m.cols[1] = sumi_dvec4_make(0, 1, 0, 0);
    m.cols[2] = sumi_dvec4_make(0, 0, 1, 0);
    m.cols[3] = sumi_dvec4_make(0, 0, 0, 1);
    return m;
}
SUMI_INLINE sumi_dmat4 sumi_dmat4_from_cols(sumi_dvec4 c0, sumi_dvec4 c1, sumi_dvec4 c2, sumi_dvec4 c3) {
    sumi_dmat4 m; m.cols[0] = c0; m.cols[1] = c1; m.cols[2] = c2; m.cols[3] = c3; return m;
}
SUMI_INLINE sumi_dmat4 sumi_dmat4_mul(sumi_dmat4 a, sumi_dmat4 b) {
    sumi_dmat4 r;
    for (int i = 0; i < 4; ++i) {
        r.cols[i] = sumi_dvec4_add(sumi_dvec4_add(
            sumi_dvec4_scale(a.cols[0], b.cols[i].x),
            sumi_dvec4_scale(a.cols[1], b.cols[i].y)),
            sumi_dvec4_add(
            sumi_dvec4_scale(a.cols[2], b.cols[i].z),
            sumi_dvec4_scale(a.cols[3], b.cols[i].w)));
    }
    return r;
}
SUMI_INLINE sumi_dvec4 sumi_dmat4_mul_vec4(sumi_dmat4 a, sumi_dvec4 v) {
    return sumi_dvec4_add(sumi_dvec4_add(
        sumi_dvec4_scale(a.cols[0], v.x), sumi_dvec4_scale(a.cols[1], v.y)),
        sumi_dvec4_add(sumi_dvec4_scale(a.cols[2], v.z), sumi_dvec4_scale(a.cols[3], v.w)));
}
SUMI_INLINE sumi_dmat4 sumi_dmat4_transpose(sumi_dmat4 m) {
    return sumi_dmat4_from_cols(
        sumi_dvec4_make(m.cols[0].x, m.cols[1].x, m.cols[2].x, m.cols[3].x),
        sumi_dvec4_make(m.cols[0].y, m.cols[1].y, m.cols[2].y, m.cols[3].y),
        sumi_dvec4_make(m.cols[0].z, m.cols[1].z, m.cols[2].z, m.cols[3].z),
        sumi_dvec4_make(m.cols[0].w, m.cols[1].w, m.cols[2].w, m.cols[3].w));
}
/* Cofactor minors shared by determinant and inverse (aRC = cols[R][C]). */
#define SUMI_F64_DMAT4_MINORS(m) \
    double a00 = m.cols[0].x, a01 = m.cols[0].y, a02 = m.cols[0].z, a03 = m.cols[0].w; \
    double a10 = m.cols[1].x, a11 = m.cols[1].y, a12 = m.cols[1].z, a13 = m.cols[1].w; \
    double a20 = m.cols[2].x, a21 = m.cols[2].y, a22 = m.cols[2].z, a23 = m.cols[2].w; \
    double a30 = m.cols[3].x, a31 = m.cols[3].y, a32 = m.cols[3].z, a33 = m.cols[3].w; \
    double b00 = a00 * a11 - a01 * a10; \
    double b01 = a00 * a12 - a02 * a10; \
    double b02 = a00 * a13 - a03 * a10; \
    double b03 = a01 * a12 - a02 * a11; \
    double b04 = a01 * a13 - a03 * a11; \
    double b05 = a02 * a13 - a03 * a12; \
    double b06 = a20 * a31 - a21 * a30; \
    double b07 = a20 * a32 - a22 * a30; \
    double b08 = a20 * a33 - a23 * a30; \
    double b09 = a21 * a32 - a22 * a31; \
    double b10 = a21 * a33 - a23 * a31; \
    double b11 = a22 * a33 - a23 * a32; \
    double det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;

SUMI_INLINE double sumi_dmat4_determinant(sumi_dmat4 m) {
    SUMI_F64_DMAT4_MINORS(m)
    return det;
}
SUMI_INLINE sumi_dmat4 sumi_dmat4_inverse(sumi_dmat4 m) {
    SUMI_F64_DMAT4_MINORS(m)
    sumi_dmat4 r;
    /* scale-aware singularity bound (Hadamard), as in the float core */
    double mag = 1.0;
    for (int i = 0; i < 4; ++i) {
        double mx = fabs(m.cols[i].x);
        double my = fabs(m.cols[i].y);
        double mz = fabs(m.cols[i].z);
        double mw = fabs(m.cols[i].w);
        mx = mx > my ? mx : my;
        mz = mz > mw ? mz : mw;
        mx = mx > mz ? mx : mz;
        mag *= mx;
    }
    if (fabs(det) <= SUMI_DEPSILON * mag) {
        r.cols[0] = sumi_dvec4_splat(0); r.cols[1] = sumi_dvec4_splat(0);
        r.cols[2] = sumi_dvec4_splat(0); r.cols[3] = sumi_dvec4_splat(0);
        return r;
    }
    double inv = 1.0 / det;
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

/* =================================================================================================
 * C double quaternion (x, y, z, w)
 * ================================================================================================= */

SUMI_INLINE sumi_dquat sumi_dquat_identity(void) { sumi_dquat q = { 0, 0, 0, 1 }; return q; }
SUMI_INLINE sumi_dquat sumi_dquat_xyzw(double x, double y, double z, double w) { sumi_dquat q = { x, y, z, w }; return q; }
SUMI_INLINE sumi_dquat sumi_dquat_wxyz(double w, double x, double y, double z) { sumi_dquat q = { x, y, z, w }; return q; }
SUMI_INLINE double sumi_dquat_dot(sumi_dquat a, sumi_dquat b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
SUMI_INLINE double sumi_dquat_length(sumi_dquat q) { return sqrt(sumi_dquat_dot(q, q)); }
SUMI_INLINE sumi_dquat sumi_dquat_scale(sumi_dquat q, double s) {
    sumi_dquat r = { q.x * s, q.y * s, q.z * s, q.w * s }; return r;
}
SUMI_INLINE sumi_dquat sumi_dquat_normalize(sumi_dquat q) {
    double l = sumi_dquat_length(q);
    return l > SUMI_DEPSILON ? sumi_dquat_scale(q, 1.0 / l) : sumi_dquat_identity();
}
SUMI_INLINE sumi_dquat sumi_dquat_conjugate(sumi_dquat q) {
    sumi_dquat r = { -q.x, -q.y, -q.z, q.w }; return r;
}
SUMI_INLINE sumi_dquat sumi_dquat_inverse(sumi_dquat q) {
    double d = sumi_dquat_dot(q, q);
    return d > SUMI_DEPSILON ? sumi_dquat_scale(sumi_dquat_conjugate(q), 1.0 / d) : sumi_dquat_identity();
}
SUMI_INLINE sumi_dquat sumi_dquat_mul(sumi_dquat a, sumi_dquat b) {
    sumi_dquat r = {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
    return r;
}
SUMI_INLINE sumi_dvec3 sumi_dquat_rotate_vec3(sumi_dquat q, sumi_dvec3 v) {
    sumi_dvec3 qv = sumi_dvec3_make(q.x, q.y, q.z);
    sumi_dvec3 t = sumi_dvec3_scale(sumi_dvec3_cross(qv, v), 2.0);
    return sumi_dvec3_add(sumi_dvec3_add(v, sumi_dvec3_scale(t, q.w)), sumi_dvec3_cross(qv, t));
}
SUMI_INLINE sumi_dquat sumi_dquat_from_axis_angle(double angle, sumi_dvec3 axis) {
    sumi_dvec3 n = sumi_dvec3_normalize(axis);
    double s = sin(angle * 0.5);
    return sumi_dquat_xyzw(n.x * s, n.y * s, n.z * s, cos(angle * 0.5));
}
SUMI_INLINE sumi_dmat3 sumi_dquat_to_mat3(sumi_dquat q) {
    double x = q.x, y = q.y, z = q.z, w = q.w;
    double x2 = x + x, y2 = y + y, z2 = z + z;
    double xx = x * x2, yy = y * y2, zz = z * z2;
    double xy = x * y2, xz = x * z2, yz = y * z2;
    double wx = w * x2, wy = w * y2, wz = w * z2;
    return sumi_dmat3_from_cols(
        sumi_dvec3_make(1.0 - (yy + zz), xy + wz, xz - wy),
        sumi_dvec3_make(xy - wz, 1.0 - (xx + zz), yz + wx),
        sumi_dvec3_make(xz + wy, yz - wx, 1.0 - (xx + yy)));
}
SUMI_INLINE sumi_dmat4 sumi_dquat_to_mat4(sumi_dquat q) {
    sumi_dmat3 r = sumi_dquat_to_mat3(q);
    return sumi_dmat4_from_cols(
        sumi_dvec4_make(r.cols[0].x, r.cols[0].y, r.cols[0].z, 0),
        sumi_dvec4_make(r.cols[1].x, r.cols[1].y, r.cols[1].z, 0),
        sumi_dvec4_make(r.cols[2].x, r.cols[2].y, r.cols[2].z, 0),
        sumi_dvec4_make(0, 0, 0, 1));
}
SUMI_INLINE sumi_dquat sumi_dquat_from_mat3(sumi_dmat3 m) {
    double m00 = m.cols[0].x, m11 = m.cols[1].y, m22 = m.cols[2].z;
    double trace = m00 + m11 + m22;
    sumi_dquat q;
    if (trace > 0.0) {
        double s = sqrt(trace + 1.0) * 2.0;
        q.w = 0.25 * s;
        q.x = (m.cols[1].z - m.cols[2].y) / s;
        q.y = (m.cols[2].x - m.cols[0].z) / s;
        q.z = (m.cols[0].y - m.cols[1].x) / s;
    } else if (m00 > m11 && m00 > m22) {
        double s = sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q.w = (m.cols[1].z - m.cols[2].y) / s;
        q.x = 0.25 * s;
        q.y = (m.cols[1].x + m.cols[0].y) / s;
        q.z = (m.cols[2].x + m.cols[0].z) / s;
    } else if (m11 > m22) {
        double s = sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q.w = (m.cols[2].x - m.cols[0].z) / s;
        q.x = (m.cols[1].x + m.cols[0].y) / s;
        q.y = 0.25 * s;
        q.z = (m.cols[2].y + m.cols[1].z) / s;
    } else {
        double s = sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q.w = (m.cols[0].y - m.cols[1].x) / s;
        q.x = (m.cols[2].x + m.cols[0].z) / s;
        q.y = (m.cols[2].y + m.cols[1].z) / s;
        q.z = 0.25 * s;
    }
    return sumi_dquat_normalize(q);
}
SUMI_INLINE sumi_dquat sumi_dquat_nlerp(sumi_dquat a, sumi_dquat b, double t) {
    double d = sumi_dquat_dot(a, b);
    sumi_dquat bb = d < 0.0 ? sumi_dquat_scale(b, -1.0) : b;
    sumi_dquat r = {
        a.x + (bb.x - a.x) * t, a.y + (bb.y - a.y) * t,
        a.z + (bb.z - a.z) * t, a.w + (bb.w - a.w) * t
    };
    return sumi_dquat_normalize(r);
}
SUMI_INLINE sumi_dquat sumi_dquat_slerp(sumi_dquat a, sumi_dquat b, double t) {
    double d = sumi_dquat_dot(a, b);
    sumi_dquat bb = b;
    if (d < 0.0) { bb = sumi_dquat_scale(b, -1.0); d = -d; }
    if (d > 1.0 - SUMI_DEPSILON) return sumi_dquat_nlerp(a, bb, t);
    double theta = acos(d < -1.0 ? -1.0 : (d > 1.0 ? 1.0 : d));
    double sinT = sin(theta);
    double wa = sin((1.0 - t) * theta) / sinT;
    double wb = sin(t * theta) / sinT;
    sumi_dquat r = {
        a.x * wa + bb.x * wb, a.y * wa + bb.y * wb,
        a.z * wa + bb.z * wb, a.w * wa + bb.w * wb
    };
    return sumi_dquat_normalize(r);
}

/* =================================================================================================
 * Large-world camera-relative rebasing
 * =================================================================================================
 * Subtract the origin in double, then narrow to float: at 1e7-meter world
 * coordinates the relative result keeps full float precision (no jitter). */

SUMI_INLINE sumi_vec3 sumi_dvec3_to_rel_f32(sumi_dvec3 world_pos, sumi_dvec3 origin) {
    return sumi_vec3_make((float)(world_pos.x - origin.x),
                          (float)(world_pos.y - origin.y),
                          (float)(world_pos.z - origin.z));
}
SUMI_INLINE sumi_mat4 sumi_dmat4_to_rel_mat4(sumi_dmat4 world_xform, sumi_dvec3 origin) {
    sumi_mat4 r;
    r.cols[0] = sumi_vec4_make((float)world_xform.cols[0].x, (float)world_xform.cols[0].y,
                               (float)world_xform.cols[0].z, (float)world_xform.cols[0].w);
    r.cols[1] = sumi_vec4_make((float)world_xform.cols[1].x, (float)world_xform.cols[1].y,
                               (float)world_xform.cols[1].z, (float)world_xform.cols[1].w);
    r.cols[2] = sumi_vec4_make((float)world_xform.cols[2].x, (float)world_xform.cols[2].y,
                               (float)world_xform.cols[2].z, (float)world_xform.cols[2].w);
    r.cols[3] = sumi_vec4_make((float)(world_xform.cols[3].x - origin.x),
                               (float)(world_xform.cols[3].y - origin.y),
                               (float)(world_xform.cols[3].z - origin.z),
                               (float)world_xform.cols[3].w);
    return r;
}

#ifdef __cplusplus
#include <cmath>
namespace sumi {


// =================================================================================================
// Double vectors
// =================================================================================================

struct dvec2 {
    double x, y;

    SUMI_CTX dvec2() : x(0.0), y(0.0) {}
    SUMI_CTX explicit dvec2(double s) : x(s), y(s) {}
    SUMI_CTX dvec2(double _x, double _y) : x(_x), y(_y) {}
#ifdef SUMI_HPP
    SUMI_CTX dvec2(const vec2& v) : x(double(v.x)), y(double(v.y)) {}
#endif

    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }

#ifdef SUMI_HPP
    SUMI_CTX explicit operator vec2() const { return vec2(float(x), float(y)); }
#endif

    SUMI_CTX dvec2 operator-() const { return dvec2(-x, -y); }
    SUMI_CTX dvec2 operator+(const dvec2& v) const { return dvec2(x+v.x, y+v.y); }
    SUMI_CTX dvec2 operator-(const dvec2& v) const { return dvec2(x-v.x, y-v.y); }
    SUMI_CTX dvec2 operator*(const dvec2& v) const { return dvec2(x*v.x, y*v.y); }
    SUMI_CTX dvec2 operator/(const dvec2& v) const { return dvec2(x/v.x, y/v.y); }
    SUMI_CTX dvec2 operator+(double s) const { return dvec2(x+s, y+s); }
    SUMI_CTX dvec2 operator-(double s) const { return dvec2(x-s, y-s); }
    SUMI_CTX dvec2 operator*(double s) const { return dvec2(x*s, y*s); }
    SUMI_CTX dvec2 operator/(double s) const { return dvec2(x/s, y/s); }
    SUMI_CTX bool operator==(const dvec2& v) const { return x == v.x && y == v.y; }
    SUMI_CTX bool operator!=(const dvec2& v) const { return !(*this == v); }

    SUMI_CTX dvec2& operator+=(const dvec2& v) { x+=v.x; y+=v.y; return *this; }
    SUMI_CTX dvec2& operator-=(const dvec2& v) { x-=v.x; y-=v.y; return *this; }
    SUMI_CTX dvec2& operator*=(const dvec2& v) { x*=v.x; y*=v.y; return *this; }
    SUMI_CTX dvec2& operator/=(const dvec2& v) { x/=v.x; y/=v.y; return *this; }
    SUMI_CTX dvec2& operator+=(double s) { x+=s; y+=s; return *this; }
    SUMI_CTX dvec2& operator-=(double s) { x-=s; y-=s; return *this; }
    SUMI_CTX dvec2& operator*=(double s) { x*=s; y*=s; return *this; }
    SUMI_CTX dvec2& operator/=(double s) { x/=s; y/=s; return *this; }

    SUMI_CTX dvec2 xy() const { return dvec2(x, y); }
    SUMI_CTX dvec2 yx() const { return dvec2(y, x); }
};

struct dvec3 {
    double x, y, z;

    SUMI_CTX dvec3() : x(0.0), y(0.0), z(0.0) {}
    SUMI_CTX explicit dvec3(double s) : x(s), y(s), z(s) {}
    SUMI_CTX dvec3(double _x, double _y, double _z) : x(_x), y(_y), z(_z) {}
#ifdef SUMI_HPP
    SUMI_CTX dvec3(const vec3& v) : x(double(v.x)), y(double(v.y)), z(double(v.z)) {}
#endif
    SUMI_CTX dvec3(const dvec2& v, double _z) : x(v.x), y(v.y), z(_z) {}
    SUMI_CTX dvec3(double _x, const dvec2& v) : x(_x), y(v.x), z(v.y) {}

    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }

#ifdef SUMI_HPP
    SUMI_CTX explicit operator vec3() const { return vec3(float(x), float(y), float(z)); }
#endif

    SUMI_CTX dvec3 operator-() const { return dvec3(-x, -y, -z); }
    SUMI_CTX dvec3 operator+(const dvec3& v) const { return dvec3(x+v.x, y+v.y, z+v.z); }
    SUMI_CTX dvec3 operator-(const dvec3& v) const { return dvec3(x-v.x, y-v.y, z-v.z); }
    SUMI_CTX dvec3 operator*(const dvec3& v) const { return dvec3(x*v.x, y*v.y, z*v.z); }
    SUMI_CTX dvec3 operator/(const dvec3& v) const { return dvec3(x/v.x, y/v.y, z/v.z); }
    SUMI_CTX dvec3 operator+(double s) const { return dvec3(x+s, y+s, z+s); }
    SUMI_CTX dvec3 operator-(double s) const { return dvec3(x-s, y-s, z-s); }
    SUMI_CTX dvec3 operator*(double s) const { return dvec3(x*s, y*s, z*s); }
    SUMI_CTX dvec3 operator/(double s) const { return dvec3(x/s, y/s, z/s); }
    SUMI_CTX bool operator==(const dvec3& v) const { return x == v.x && y == v.y && z == v.z; }
    SUMI_CTX bool operator!=(const dvec3& v) const { return !(*this == v); }

    SUMI_CTX dvec3& operator+=(const dvec3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    SUMI_CTX dvec3& operator-=(const dvec3& v) { x-=v.x; y-=v.y; z-=v.z; return *this; }
    SUMI_CTX dvec3& operator*=(const dvec3& v) { x*=v.x; y*=v.y; z*=v.z; return *this; }
    SUMI_CTX dvec3& operator/=(const dvec3& v) { x/=v.x; y/=v.y; z/=v.z; return *this; }
    SUMI_CTX dvec3& operator+=(double s) { x+=s; y+=s; z+=s; return *this; }
    SUMI_CTX dvec3& operator-=(double s) { x-=s; y-=s; z-=s; return *this; }
    SUMI_CTX dvec3& operator*=(double s) { x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX dvec3& operator/=(double s) { x/=s; y/=s; z/=s; return *this; }

    SUMI_CTX dvec2 xy() const { return dvec2(x, y); }
    SUMI_CTX dvec2 xz() const { return dvec2(x, z); }
    SUMI_CTX dvec2 yz() const { return dvec2(y, z); }
    SUMI_CTX dvec3 xyz() const { return dvec3(x, y, z); }
    SUMI_CTX dvec3 zyx() const { return dvec3(z, y, x); }
};

struct dvec4 {
    double x, y, z, w;

    SUMI_CTX dvec4() : x(0.0), y(0.0), z(0.0), w(0.0) {}
    SUMI_CTX explicit dvec4(double s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX dvec4(double _x, double _y, double _z, double _w) : x(_x), y(_y), z(_z), w(_w) {}
#ifdef SUMI_HPP
    SUMI_CTX dvec4(const vec4& v) : x(double(v.x)), y(double(v.y)), z(double(v.z)), w(double(v.w)) {}
#endif
    SUMI_CTX dvec4(const dvec3& v, double _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX dvec4(double _x, const dvec3& v) : x(_x), y(v.x), z(v.y), w(v.z) {}
    SUMI_CTX dvec4(const dvec2& v, double _z, double _w) : x(v.x), y(v.y), z(_z), w(_w) {}
    SUMI_CTX dvec4(double _x, double _y, const dvec2& v) : x(_x), y(_y), z(v.x), w(v.y) {}
    SUMI_CTX dvec4(const dvec2& xy, const dvec2& zw) : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}

    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }

#ifdef SUMI_HPP
    SUMI_CTX explicit operator vec4() const { return vec4(float(x), float(y), float(z), float(w)); }
#endif

    SUMI_CTX dvec4 operator-() const { return dvec4(-x, -y, -z, -w); }
    SUMI_CTX dvec4 operator+(const dvec4& v) const { return dvec4(x+v.x, y+v.y, z+v.z, w+v.w); }
    SUMI_CTX dvec4 operator-(const dvec4& v) const { return dvec4(x-v.x, y-v.y, z-v.z, w-v.w); }
    SUMI_CTX dvec4 operator*(const dvec4& v) const { return dvec4(x*v.x, y*v.y, z*v.z, w*v.w); }
    SUMI_CTX dvec4 operator/(const dvec4& v) const { return dvec4(x/v.x, y/v.y, z/v.z, w/v.w); }
    SUMI_CTX dvec4 operator+(double s) const { return dvec4(x+s, y+s, z+s, w+s); }
    SUMI_CTX dvec4 operator-(double s) const { return dvec4(x-s, y-s, z-s, w-s); }
    SUMI_CTX dvec4 operator*(double s) const { return dvec4(x*s, y*s, z*s, w*s); }
    SUMI_CTX dvec4 operator/(double s) const { return dvec4(x/s, y/s, z/s, w/s); }
    SUMI_CTX bool operator==(const dvec4& v) const { return x == v.x && y == v.y && z == v.z && w == v.w; }
    SUMI_CTX bool operator!=(const dvec4& v) const { return !(*this == v); }

    SUMI_CTX dvec4& operator+=(const dvec4& v) { x+=v.x; y+=v.y; z+=v.z; w+=v.w; return *this; }
    SUMI_CTX dvec4& operator-=(const dvec4& v) { x-=v.x; y-=v.y; z-=v.z; w-=v.w; return *this; }
    SUMI_CTX dvec4& operator*=(const dvec4& v) { x*=v.x; y*=v.y; z*=v.z; w*=v.w; return *this; }
    SUMI_CTX dvec4& operator/=(const dvec4& v) { x/=v.x; y/=v.y; z/=v.z; w/=v.w; return *this; }
    SUMI_CTX dvec4& operator+=(double s) { x+=s; y+=s; z+=s; w+=s; return *this; }
    SUMI_CTX dvec4& operator-=(double s) { x-=s; y-=s; z-=s; w-=s; return *this; }
    SUMI_CTX dvec4& operator*=(double s) { x*=s; y*=s; z*=s; w*=s; return *this; }
    SUMI_CTX dvec4& operator/=(double s) { x/=s; y/=s; z/=s; w/=s; return *this; }

    SUMI_CTX dvec3 xyz() const { return dvec3(x, y, z); }
    SUMI_CTX dvec2 xy() const { return dvec2(x, y); }
    SUMI_CTX dvec2 zw() const { return dvec2(z, w); }
};

inline SUMI_CTX dvec2 operator*(double s, const dvec2& v) { return v * s; }
inline SUMI_CTX dvec3 operator*(double s, const dvec3& v) { return v * s; }
inline SUMI_CTX dvec4 operator*(double s, const dvec4& v) { return v * s; }
inline SUMI_CTX dvec2 operator+(double s, const dvec2& v) { return v + s; }
inline SUMI_CTX dvec3 operator+(double s, const dvec3& v) { return v + s; }
inline SUMI_CTX dvec4 operator+(double s, const dvec4& v) { return v + s; }
inline SUMI_CTX dvec2 operator-(double s, const dvec2& v) { return dvec2(s-v.x, s-v.y); }
inline SUMI_CTX dvec3 operator-(double s, const dvec3& v) { return dvec3(s-v.x, s-v.y, s-v.z); }
inline SUMI_CTX dvec4 operator-(double s, const dvec4& v) { return dvec4(s-v.x, s-v.y, s-v.z, s-v.w); }
inline SUMI_CTX dvec2 operator/(double s, const dvec2& v) { return dvec2(s/v.x, s/v.y); }
inline SUMI_CTX dvec3 operator/(double s, const dvec3& v) { return dvec3(s/v.x, s/v.y, s/v.z); }
inline SUMI_CTX dvec4 operator/(double s, const dvec4& v) { return dvec4(s/v.x, s/v.y, s/v.z, s/v.w); }

// =================================================================================================
// Double scalar math
// =================================================================================================

SUMI_CTX inline double radians(double d) { return d * (3.14159265358979323846 / 180.0); }
SUMI_CTX inline double degrees(double r) { return r * (180.0 / 3.14159265358979323846); }
SUMI_CTX inline double min(double a, double b) { return (a < b) ? a : b; }
SUMI_CTX inline double max(double a, double b) { return (a > b) ? a : b; }
SUMI_CTX inline double clamp(double x, double lo, double hi) { return min(max(x, lo), hi); }
SUMI_CTX inline double mix(double x, double y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline double step(double edge, double x) { return x < edge ? 0.0 : 1.0; }
SUMI_CTX inline double smoothstep(double e0, double e1, double x) {
    double t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
SUMI_CTX inline double floor(double x) { return std::floor(x); }
SUMI_CTX inline double trunc(double x) { return std::trunc(x); }
SUMI_CTX inline double round(double x) { return std::round(x); }
SUMI_CTX inline double ceil(double x) { return std::ceil(x); }
SUMI_CTX inline double fract(double x) { return x - floor(x); }
SUMI_CTX inline double mod(double x, double y) { return x - y * floor(x / y); }
SUMI_CTX inline double fma(double a, double b, double c) { return std::fma(a, b, c); }
SUMI_CTX inline double abs(double x) { return std::fabs(x); }
SUMI_CTX inline double sign(double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); }
SUMI_CTX inline double sin(double x) { return std::sin(x); }
SUMI_CTX inline double cos(double x) { return std::cos(x); }
SUMI_CTX inline double tan(double x) { return std::tan(x); }
SUMI_CTX inline double asin(double x) { return std::asin(x); }
SUMI_CTX inline double acos(double x) { return std::acos(x); }
SUMI_CTX inline double atan(double x) { return std::atan(x); }
SUMI_CTX inline double atan(double y, double x) { return std::atan2(y, x); }
SUMI_CTX inline double sqrt(double x) { return std::sqrt(x); }
SUMI_CTX inline double inversesqrt(double x) { return 1.0 / sqrt(x); }
SUMI_CTX inline double exp(double x) { return std::exp(x); }
SUMI_CTX inline double exp2(double x) { return std::exp2(x); }
SUMI_CTX inline double pow(double x, double y) { return std::pow(x, y); }
SUMI_CTX inline double log(double x) { return std::log(x); }
SUMI_CTX inline double log2(double x) { return std::log2(x); }

// =================================================================================================
// Double vector math
// =================================================================================================

#define DEFINE_DVEC_OP1(func_name, op_call) \
    SUMI_CTX inline dvec2 func_name(const dvec2& v) { return dvec2(op_call(v.x), op_call(v.y)); } \
    SUMI_CTX inline dvec3 func_name(const dvec3& v) { return dvec3(op_call(v.x), op_call(v.y), op_call(v.z)); } \
    SUMI_CTX inline dvec4 func_name(const dvec4& v) { return dvec4(op_call(v.x), op_call(v.y), op_call(v.z), op_call(v.w)); }

#define DEFINE_DVEC_OP2(func_name, op_call) \
    SUMI_CTX inline dvec2 func_name(const dvec2& a, const dvec2& b) { return dvec2(op_call(a.x,b.x), op_call(a.y,b.y)); } \
    SUMI_CTX inline dvec3 func_name(const dvec3& a, const dvec3& b) { return dvec3(op_call(a.x,b.x), op_call(a.y,b.y), op_call(a.z,b.z)); } \
    SUMI_CTX inline dvec4 func_name(const dvec4& a, const dvec4& b) { return dvec4(op_call(a.x,b.x), op_call(a.y,b.y), op_call(a.z,b.z), op_call(a.w,b.w)); }

#define DEFINE_DVEC_OP2_SCALAR(func_name, op_call) \
    SUMI_CTX inline dvec2 func_name(const dvec2& a, double b) { return dvec2(op_call(a.x,b), op_call(a.y,b)); } \
    SUMI_CTX inline dvec3 func_name(const dvec3& a, double b) { return dvec3(op_call(a.x,b), op_call(a.y,b), op_call(a.z,b)); } \
    SUMI_CTX inline dvec4 func_name(const dvec4& a, double b) { return dvec4(op_call(a.x,b), op_call(a.y,b), op_call(a.z,b), op_call(a.w,b)); }

DEFINE_DVEC_OP1(floor, floor)
DEFINE_DVEC_OP1(trunc, trunc)
DEFINE_DVEC_OP1(round, round)
DEFINE_DVEC_OP1(ceil, ceil)
DEFINE_DVEC_OP1(fract, fract)
DEFINE_DVEC_OP1(abs, abs)
DEFINE_DVEC_OP1(sign, sign)
DEFINE_DVEC_OP1(sin, sin)
DEFINE_DVEC_OP1(cos, cos)
DEFINE_DVEC_OP1(tan, tan)
DEFINE_DVEC_OP1(asin, asin)
DEFINE_DVEC_OP1(acos, acos)
DEFINE_DVEC_OP1(atan, atan)
DEFINE_DVEC_OP1(sqrt, sqrt)
DEFINE_DVEC_OP1(inversesqrt, inversesqrt)
DEFINE_DVEC_OP1(exp, exp)
DEFINE_DVEC_OP1(exp2, exp2)
DEFINE_DVEC_OP1(log, log)
DEFINE_DVEC_OP1(log2, log2)

DEFINE_DVEC_OP2(min, min)
DEFINE_DVEC_OP2(max, max)
DEFINE_DVEC_OP2(mod, mod)
DEFINE_DVEC_OP2(pow, pow)
DEFINE_DVEC_OP2(atan, atan)

DEFINE_DVEC_OP2_SCALAR(min, min)
DEFINE_DVEC_OP2_SCALAR(max, max)
DEFINE_DVEC_OP2_SCALAR(mod, mod)
DEFINE_DVEC_OP2_SCALAR(pow, pow)

SUMI_CTX inline dvec2 clamp(const dvec2& v, double lo, double hi) { return dvec2(clamp(v.x, lo, hi), clamp(v.y, lo, hi)); }
SUMI_CTX inline dvec3 clamp(const dvec3& v, double lo, double hi) { return dvec3(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi)); }
SUMI_CTX inline dvec4 clamp(const dvec4& v, double lo, double hi) { return dvec4(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi), clamp(v.w, lo, hi)); }
SUMI_CTX inline dvec2 clamp(const dvec2& v, const dvec2& lo, const dvec2& hi) { return dvec2(clamp(v.x, lo.x, hi.x), clamp(v.y, lo.y, hi.y)); }
SUMI_CTX inline dvec3 clamp(const dvec3& v, const dvec3& lo, const dvec3& hi) { return dvec3(clamp(v.x, lo.x, hi.x), clamp(v.y, lo.y, hi.y), clamp(v.z, lo.z, hi.z)); }
SUMI_CTX inline dvec4 clamp(const dvec4& v, const dvec4& lo, const dvec4& hi) { return dvec4(clamp(v.x, lo.x, hi.x), clamp(v.y, lo.y, hi.y), clamp(v.z, lo.z, hi.z), clamp(v.w, lo.w, hi.w)); }

SUMI_CTX inline dvec2 mix(const dvec2& x, const dvec2& y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline dvec3 mix(const dvec3& x, const dvec3& y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline dvec4 mix(const dvec4& x, const dvec4& y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline dvec2 mix(const dvec2& x, const dvec2& y, const dvec2& a) { return x * (dvec2(1.0) - a) + y * a; }
SUMI_CTX inline dvec3 mix(const dvec3& x, const dvec3& y, const dvec3& a) { return x * (dvec3(1.0) - a) + y * a; }
SUMI_CTX inline dvec4 mix(const dvec4& x, const dvec4& y, const dvec4& a) { return x * (dvec4(1.0) - a) + y * a; }

SUMI_CTX inline dvec2 step(double edge, const dvec2& x) { return dvec2(step(edge, x.x), step(edge, x.y)); }
SUMI_CTX inline dvec3 step(double edge, const dvec3& x) { return dvec3(step(edge, x.x), step(edge, x.y), step(edge, x.z)); }
SUMI_CTX inline dvec4 step(double edge, const dvec4& x) { return dvec4(step(edge, x.x), step(edge, x.y), step(edge, x.z), step(edge, x.w)); }
SUMI_CTX inline dvec2 step(const dvec2& edge, const dvec2& x) { return dvec2(step(edge.x, x.x), step(edge.y, x.y)); }
SUMI_CTX inline dvec3 step(const dvec3& edge, const dvec3& x) { return dvec3(step(edge.x, x.x), step(edge.y, x.y), step(edge.z, x.z)); }
SUMI_CTX inline dvec4 step(const dvec4& edge, const dvec4& x) { return dvec4(step(edge.x, x.x), step(edge.y, x.y), step(edge.z, x.z), step(edge.w, x.w)); }

SUMI_CTX inline dvec2 smoothstep(double e0, double e1, const dvec2& x) { return dvec2(smoothstep(e0, e1, x.x), smoothstep(e0, e1, x.y)); }
SUMI_CTX inline dvec3 smoothstep(double e0, double e1, const dvec3& x) { return dvec3(smoothstep(e0, e1, x.x), smoothstep(e0, e1, x.y), smoothstep(e0, e1, x.z)); }
SUMI_CTX inline dvec4 smoothstep(double e0, double e1, const dvec4& x) { return dvec4(smoothstep(e0, e1, x.x), smoothstep(e0, e1, x.y), smoothstep(e0, e1, x.z), smoothstep(e0, e1, x.w)); }

SUMI_CTX inline dvec2 fma(const dvec2& a, const dvec2& b, const dvec2& c) { return dvec2(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y)); }
SUMI_CTX inline dvec3 fma(const dvec3& a, const dvec3& b, const dvec3& c) { return dvec3(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z)); }
SUMI_CTX inline dvec4 fma(const dvec4& a, const dvec4& b, const dvec4& c) { return dvec4(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w)); }

// Geometric functions
SUMI_CTX inline double dot(const dvec2& a, const dvec2& b) { return a.x*b.x + a.y*b.y; }
SUMI_CTX inline double dot(const dvec3& a, const dvec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
SUMI_CTX inline double dot(const dvec4& a, const dvec4& b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }

SUMI_CTX inline dvec3 cross(const dvec3& a, const dvec3& b) {
    return dvec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}

SUMI_CTX inline double length(const dvec2& v) { return sqrt(dot(v, v)); }
SUMI_CTX inline double length(const dvec3& v) { return sqrt(dot(v, v)); }
SUMI_CTX inline double length(const dvec4& v) { return sqrt(dot(v, v)); }

SUMI_CTX inline double distance(const dvec2& a, const dvec2& b) { return length(a - b); }
SUMI_CTX inline double distance(const dvec3& a, const dvec3& b) { return length(a - b); }
SUMI_CTX inline double distance(const dvec4& a, const dvec4& b) { return length(a - b); }

SUMI_CTX inline dvec2 normalize(const dvec2& v) { double l = length(v); return l > SUMI_DEPSILON ? v / l : dvec2(0.0); }
SUMI_CTX inline dvec3 normalize(const dvec3& v) { double l = length(v); return l > SUMI_DEPSILON ? v / l : dvec3(0.0); }
SUMI_CTX inline dvec4 normalize(const dvec4& v) { double l = length(v); return l > SUMI_DEPSILON ? v / l : dvec4(0.0); }

SUMI_CTX inline dvec3 faceforward(const dvec3& N, const dvec3& I, const dvec3& Nref) {
    return dot(Nref, I) < 0.0 ? N : -N;
}
SUMI_CTX inline dvec3 reflect(const dvec3& I, const dvec3& N) {
    return I - 2.0 * dot(N, I) * N;
}
SUMI_CTX inline dvec3 refract(const dvec3& I, const dvec3& N, double eta) {
    double d = dot(N, I);
    double k = 1.0 - eta * eta * (1.0 - d * d);
    if (k < 0.0) return dvec3(0.0);
    return eta * I - (eta * d + sqrt(k)) * N;
}

// =================================================================================================
// Double matrices (column-major)
// =================================================================================================

struct dmat2 {
    dvec2 cols[2];
    SUMI_CTX dmat2() { cols[0] = dvec2(1,0); cols[1] = dvec2(0,1); }
    SUMI_CTX explicit dmat2(double s) { cols[0] = dvec2(s,0); cols[1] = dvec2(0,s); }
    SUMI_CTX dmat2(const dvec2& c0, const dvec2& c1) { cols[0] = c0; cols[1] = c1; }
    SUMI_CTX dmat2(double x0, double y0, double x1, double y1) {
        cols[0] = dvec2(x0,y0); cols[1] = dvec2(x1,y1);
    }
#ifdef SUMI_HPP
    SUMI_CTX dmat2(const mat2& m) { cols[0] = dvec2(m[0]); cols[1] = dvec2(m[1]); }
#endif

    SUMI_CTX dvec2& operator[](int i) { return cols[i]; }
    SUMI_CTX const dvec2& operator[](int i) const { return cols[i]; }

    SUMI_CTX dmat2 operator+(const dmat2& m) const { return dmat2(cols[0]+m[0], cols[1]+m[1]); }
    SUMI_CTX dmat2 operator-(const dmat2& m) const { return dmat2(cols[0]-m[0], cols[1]-m[1]); }
    SUMI_CTX dmat2 operator*(double s) const { return dmat2(cols[0]*s, cols[1]*s); }
    SUMI_CTX dmat2 operator/(double s) const { return dmat2(cols[0]/s, cols[1]/s); }
    SUMI_CTX bool operator==(const dmat2& m) const { return cols[0] == m[0] && cols[1] == m[1]; }
    SUMI_CTX bool operator!=(const dmat2& m) const { return !(*this == m); }

    SUMI_CTX dmat2 operator*(const dmat2& m) const {
        return dmat2(cols[0]*m[0].x + cols[1]*m[0].y,
                     cols[0]*m[1].x + cols[1]*m[1].y);
    }
    SUMI_CTX dvec2 operator*(const dvec2& v) const { return dvec2(cols[0]*v.x + cols[1]*v.y); }
};

struct dmat3 {
    dvec3 cols[3];
    SUMI_CTX dmat3() { cols[0] = dvec3(1,0,0); cols[1] = dvec3(0,1,0); cols[2] = dvec3(0,0,1); }
    SUMI_CTX explicit dmat3(double s) { cols[0] = dvec3(s,0,0); cols[1] = dvec3(0,s,0); cols[2] = dvec3(0,0,s); }
    SUMI_CTX dmat3(const dvec3& c0, const dvec3& c1, const dvec3& c2) { cols[0] = c0; cols[1] = c1; cols[2] = c2; }
    SUMI_CTX dmat3(double x0, double y0, double z0,
                   double x1, double y1, double z1,
                   double x2, double y2, double z2) {
        cols[0] = dvec3(x0,y0,z0); cols[1] = dvec3(x1,y1,z1); cols[2] = dvec3(x2,y2,z2);
    }
#ifdef SUMI_HPP
    SUMI_CTX dmat3(const mat3& m) { cols[0] = dvec3(m[0]); cols[1] = dvec3(m[1]); cols[2] = dvec3(m[2]); }
#endif

    SUMI_CTX dvec3& operator[](int i) { return cols[i]; }
    SUMI_CTX const dvec3& operator[](int i) const { return cols[i]; }

    SUMI_CTX dmat3 operator+(const dmat3& m) const { return dmat3(cols[0]+m[0], cols[1]+m[1], cols[2]+m[2]); }
    SUMI_CTX dmat3 operator-(const dmat3& m) const { return dmat3(cols[0]-m[0], cols[1]-m[1], cols[2]-m[2]); }
    SUMI_CTX dmat3 operator*(double s) const { return dmat3(cols[0]*s, cols[1]*s, cols[2]*s); }
    SUMI_CTX dmat3 operator/(double s) const { return dmat3(cols[0]/s, cols[1]/s, cols[2]/s); }
    SUMI_CTX bool operator==(const dmat3& m) const { return cols[0] == m[0] && cols[1] == m[1] && cols[2] == m[2]; }
    SUMI_CTX bool operator!=(const dmat3& m) const { return !(*this == m); }

    SUMI_CTX dmat3 operator*(const dmat3& m) const {
        return dmat3(cols[0]*m[0].x + cols[1]*m[0].y + cols[2]*m[0].z,
                     cols[0]*m[1].x + cols[1]*m[1].y + cols[2]*m[1].z,
                     cols[0]*m[2].x + cols[1]*m[2].y + cols[2]*m[2].z);
    }
    SUMI_CTX dvec3 operator*(const dvec3& v) const { return dvec3(cols[0]*v.x + cols[1]*v.y + cols[2]*v.z); }
};

struct dmat4 {
    dvec4 cols[4];
    SUMI_CTX dmat4() {
        cols[0]=dvec4(1,0,0,0); cols[1]=dvec4(0,1,0,0); cols[2]=dvec4(0,0,1,0); cols[3]=dvec4(0,0,0,1);
    }
    SUMI_CTX explicit dmat4(double s) {
        cols[0]=dvec4(s,0,0,0); cols[1]=dvec4(0,s,0,0); cols[2]=dvec4(0,0,s,0); cols[3]=dvec4(0,0,0,s);
    }
    SUMI_CTX dmat4(const dvec4& c0, const dvec4& c1, const dvec4& c2, const dvec4& c3) {
        cols[0]=c0; cols[1]=c1; cols[2]=c2; cols[3]=c3;
    }
    SUMI_CTX dmat4(double x0, double y0, double z0, double w0,
                   double x1, double y1, double z1, double w1,
                   double x2, double y2, double z2, double w2,
                   double x3, double y3, double z3, double w3) {
        cols[0] = dvec4(x0,y0,z0,w0); cols[1] = dvec4(x1,y1,z1,w1);
        cols[2] = dvec4(x2,y2,z2,w2); cols[3] = dvec4(x3,y3,z3,w3);
    }
#ifdef SUMI_HPP
    SUMI_CTX dmat4(const mat4& m) {
        cols[0] = dvec4(m[0]); cols[1] = dvec4(m[1]); cols[2] = dvec4(m[2]); cols[3] = dvec4(m[3]);
    }
#endif

    SUMI_CTX dvec4& operator[](int i) { return cols[i]; }
    SUMI_CTX const dvec4& operator[](int i) const { return cols[i]; }

    SUMI_CTX dmat4 operator+(const dmat4& m) const { return dmat4(cols[0]+m[0], cols[1]+m[1], cols[2]+m[2], cols[3]+m[3]); }
    SUMI_CTX dmat4 operator-(const dmat4& m) const { return dmat4(cols[0]-m[0], cols[1]-m[1], cols[2]-m[2], cols[3]-m[3]); }
    SUMI_CTX dmat4 operator*(double s) const { return dmat4(cols[0]*s, cols[1]*s, cols[2]*s, cols[3]*s); }
    SUMI_CTX dmat4 operator/(double s) const { return dmat4(cols[0]/s, cols[1]/s, cols[2]/s, cols[3]/s); }
    SUMI_CTX bool operator==(const dmat4& m) const { return cols[0] == m[0] && cols[1] == m[1] && cols[2] == m[2] && cols[3] == m[3]; }
    SUMI_CTX bool operator!=(const dmat4& m) const { return !(*this == m); }

    SUMI_CTX dmat4 operator*(const dmat4& m) const {
        return dmat4(cols[0]*m[0].x + cols[1]*m[0].y + cols[2]*m[0].z + cols[3]*m[0].w,
                     cols[0]*m[1].x + cols[1]*m[1].y + cols[2]*m[1].z + cols[3]*m[1].w,
                     cols[0]*m[2].x + cols[1]*m[2].y + cols[2]*m[2].z + cols[3]*m[2].w,
                     cols[0]*m[3].x + cols[1]*m[3].y + cols[2]*m[3].z + cols[3]*m[3].w);
    }
    SUMI_CTX dvec4 operator*(const dvec4& v) const {
        return dvec4(cols[0]*v.x + cols[1]*v.y + cols[2]*v.z + cols[3]*v.w);
    }
};

inline SUMI_CTX dmat2 operator*(double s, const dmat2& m) { return m * s; }
inline SUMI_CTX dmat3 operator*(double s, const dmat3& m) { return m * s; }
inline SUMI_CTX dmat4 operator*(double s, const dmat4& m) { return m * s; }

SUMI_CTX inline dmat2 transpose(const dmat2& m) {
    return dmat2(m[0][0], m[1][0], m[0][1], m[1][1]);
}
SUMI_CTX inline dmat3 transpose(const dmat3& m) {
    return dmat3(
        m[0][0], m[1][0], m[2][0],
        m[0][1], m[1][1], m[2][1],
        m[0][2], m[1][2], m[2][2]
    );
}
SUMI_CTX inline dmat4 transpose(const dmat4& m) {
    return dmat4(
        m[0][0], m[1][0], m[2][0], m[3][0],
        m[0][1], m[1][1], m[2][1], m[3][1],
        m[0][2], m[1][2], m[2][2], m[3][2],
        m[0][3], m[1][3], m[2][3], m[3][3]
    );
}

SUMI_CTX inline double determinant(const dmat2& m) {
    return m[0][0] * m[1][1] - m[1][0] * m[0][1];
}

SUMI_CTX inline double determinant(const dmat3& m) {
    double a00 = m[0][0], a01 = m[1][0], a02 = m[2][0];
    double a10 = m[0][1], a11 = m[1][1], a12 = m[2][1];
    double a20 = m[0][2], a21 = m[1][2], a22 = m[2][2];
    return a00 * (a11 * a22 - a12 * a21)
         - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20);
}

SUMI_CTX inline double determinant(const dmat4& m) {
    double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    double a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];

    double b00 = a00 * a11 - a01 * a10;
    double b01 = a00 * a12 - a02 * a10;
    double b02 = a00 * a13 - a03 * a10;
    double b03 = a01 * a12 - a02 * a11;
    double b04 = a01 * a13 - a03 * a11;
    double b05 = a02 * a13 - a03 * a12;
    double b06 = a20 * a31 - a21 * a30;
    double b07 = a20 * a32 - a22 * a30;
    double b08 = a20 * a33 - a23 * a30;
    double b09 = a21 * a32 - a22 * a31;
    double b10 = a21 * a33 - a23 * a31;
    double b11 = a22 * a33 - a23 * a32;

    return b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
}

SUMI_CTX inline dmat2 inverse(const dmat2& m) {
    double det = determinant(m);
    if (abs(det) <= SUMI_DEPSILON) return dmat2(0.0);
    double invDet = 1.0 / det;
    return dmat2(
         m[1][1] * invDet, -m[0][1] * invDet,
        -m[1][0] * invDet,  m[0][0] * invDet
    );
}

SUMI_CTX inline dmat3 inverse(const dmat3& m) {
    double det = determinant(m);
    if (abs(det) <= SUMI_DEPSILON) return dmat3(0.0);
    double invDet = 1.0 / det;
    dmat3 r(0.0);
    r[0][0] =  (m[1][1] * m[2][2] - m[2][1] * m[1][2]) * invDet;
    r[0][1] = -(m[0][1] * m[2][2] - m[2][1] * m[0][2]) * invDet;
    r[0][2] =  (m[0][1] * m[1][2] - m[1][1] * m[0][2]) * invDet;
    r[1][0] = -(m[1][0] * m[2][2] - m[2][0] * m[1][2]) * invDet;
    r[1][1] =  (m[0][0] * m[2][2] - m[2][0] * m[0][2]) * invDet;
    r[1][2] = -(m[0][0] * m[1][2] - m[1][0] * m[0][2]) * invDet;
    r[2][0] =  (m[1][0] * m[2][1] - m[2][0] * m[1][1]) * invDet;
    r[2][1] = -(m[0][0] * m[2][1] - m[2][0] * m[0][1]) * invDet;
    r[2][2] =  (m[0][0] * m[1][1] - m[1][0] * m[0][1]) * invDet;
    return r;
}

SUMI_CTX inline dmat4 inverse(const dmat4& m) {
    double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    double a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];

    double b00 = a00 * a11 - a01 * a10;
    double b01 = a00 * a12 - a02 * a10;
    double b02 = a00 * a13 - a03 * a10;
    double b03 = a01 * a12 - a02 * a11;
    double b04 = a01 * a13 - a03 * a11;
    double b05 = a02 * a13 - a03 * a12;
    double b06 = a20 * a31 - a21 * a30;
    double b07 = a20 * a32 - a22 * a30;
    double b08 = a20 * a33 - a23 * a30;
    double b09 = a21 * a32 - a22 * a31;
    double b10 = a21 * a33 - a23 * a31;
    double b11 = a22 * a33 - a23 * a32;

    double det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    // Scale-aware singularity test (see inverse(mat4) in sumi.h).
    double m0 = max(max(abs(a00), abs(a01)), max(abs(a02), abs(a03)));
    double m1 = max(max(abs(a10), abs(a11)), max(abs(a12), abs(a13)));
    double m2 = max(max(abs(a20), abs(a21)), max(abs(a22), abs(a23)));
    double m3 = max(max(abs(a30), abs(a31)), max(abs(a32), abs(a33)));
    if (abs(det) <= SUMI_DEPSILON * (m0 * m1 * m2 * m3)) return dmat4(0.0);
    double invDet = 1.0 / det;

    dmat4 r;
    r[0][0] = ( a11 * b11 - a12 * b10 + a13 * b09) * invDet;
    r[0][1] = (-a01 * b11 + a02 * b10 - a03 * b09) * invDet;
    r[0][2] = ( a31 * b05 - a32 * b04 + a33 * b03) * invDet;
    r[0][3] = (-a21 * b05 + a22 * b04 - a23 * b03) * invDet;

    r[1][0] = (-a10 * b11 + a12 * b08 - a13 * b07) * invDet;
    r[1][1] = ( a00 * b11 - a02 * b08 + a03 * b07) * invDet;
    r[1][2] = (-a30 * b05 + a32 * b02 - a33 * b01) * invDet;
    r[1][3] = ( a20 * b05 - a22 * b02 + a23 * b01) * invDet;

    r[2][0] = ( a10 * b10 - a11 * b08 + a13 * b06) * invDet;
    r[2][1] = (-a00 * b10 + a01 * b08 - a03 * b06) * invDet;
    r[2][2] = ( a30 * b04 - a31 * b02 + a33 * b00) * invDet;
    r[2][3] = (-a20 * b04 + a21 * b02 - a23 * b00) * invDet;

    r[3][0] = (-a10 * b09 + a11 * b07 - a12 * b06) * invDet;
    r[3][1] = ( a00 * b09 - a01 * b07 + a02 * b06) * invDet;
    r[3][2] = (-a30 * b03 + a31 * b01 - a32 * b00) * invDet;
    r[3][3] = ( a20 * b03 - a21 * b01 + a22 * b00) * invDet;
    return r;
}

// Narrowing conversion back to single precision.
#ifdef SUMI_HPP
SUMI_CTX inline mat4 toMat4(const dmat4& m) {
    return mat4(vec4(m[0]), vec4(m[1]), vec4(m[2]), vec4(m[3]));
}
#endif

// Double transform builders
SUMI_CTX inline dmat4 translate(const dmat4& m, const dvec3& v) {
    dmat4 r = m;
    r[3] = m[0]*v.x + m[1]*v.y + m[2]*v.z + m[3];
    return r;
}
SUMI_CTX inline dmat4 translate(const dvec3& v) { return translate(dmat4(1.0), v); }

SUMI_CTX inline dmat4 scale(const dmat4& m, const dvec3& v) {
    dmat4 r;
    r[0] = m[0] * v.x;
    r[1] = m[1] * v.y;
    r[2] = m[2] * v.z;
    r[3] = m[3];
    return r;
}
SUMI_CTX inline dmat4 scale(const dvec3& v) { return scale(dmat4(1.0), v); }

SUMI_CTX inline dmat4 rotate(const dmat4& m, double angle, const dvec3& axis) {
    double c = cos(angle);
    double s = sin(angle);
    dvec3 a = normalize(axis);
    dvec3 temp = a * (1.0 - c);

    dmat4 R;
    R[0][0] = c + temp.x * a.x;
    R[0][1] = temp.x * a.y + s * a.z;
    R[0][2] = temp.x * a.z - s * a.y;
    R[1][0] = temp.y * a.x - s * a.z;
    R[1][1] = c + temp.y * a.y;
    R[1][2] = temp.y * a.z + s * a.x;
    R[2][0] = temp.z * a.x + s * a.y;
    R[2][1] = temp.z * a.y - s * a.x;
    R[2][2] = c + temp.z * a.z;
    return m * R;
}
SUMI_CTX inline dmat4 rotate(double angle, const dvec3& axis) { return rotate(dmat4(1.0), angle, axis); }

// =================================================================================================
// Double quaternion (w, x, y, z layout, same convention as quat)
// =================================================================================================

struct dquat {
    double w, x, y, z;

    SUMI_CTX dquat() : w(1.0), x(0.0), y(0.0), z(0.0) {}
    SUMI_CTX explicit dquat(double s) : w(s), x(0.0), y(0.0), z(0.0) {}
    SUMI_CTX dquat(double _w, double _x, double _y, double _z) : w(_w), x(_x), y(_y), z(_z) {}
    SUMI_CTX dquat(double _w, const dvec3& v) : w(_w), x(v.x), y(v.y), z(v.z) {}
#ifdef SUMI_HPP
    SUMI_CTX dquat(const quat& q) : w(double(q.w)), x(double(q.x)), y(double(q.y)), z(double(q.z)) {}
#endif

    // Index order matches storage: 0 -> w, 1 -> x, 2 -> y, 3 -> z.
    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return x; case 2: return y; case 3: return z; default: return w; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return x; case 2: return y; case 3: return z; default: return w; } }

    SUMI_CTX dquat operator-() const { return dquat(-w, -x, -y, -z); }
    SUMI_CTX dquat operator+(const dquat& q) const { return dquat(w+q.w, x+q.x, y+q.y, z+q.z); }
    SUMI_CTX dquat operator-(const dquat& q) const { return dquat(w-q.w, x-q.x, y-q.y, z-q.z); }
    SUMI_CTX dquat operator*(double s) const { return dquat(w*s, x*s, y*s, z*s); }
    SUMI_CTX dquat operator/(double s) const { return dquat(w/s, x/s, y/s, z/s); }
    SUMI_CTX dquat& operator+=(const dquat& q) { w+=q.w; x+=q.x; y+=q.y; z+=q.z; return *this; }
    SUMI_CTX dquat& operator-=(const dquat& q) { w-=q.w; x-=q.x; y-=q.y; z-=q.z; return *this; }
    SUMI_CTX dquat& operator*=(double s) { w*=s; x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX dquat& operator/=(double s) { w/=s; x/=s; y/=s; z/=s; return *this; }
    SUMI_CTX bool operator==(const dquat& q) const { return w == q.w && x == q.x && y == q.y && z == q.z; }
    SUMI_CTX bool operator!=(const dquat& q) const { return !(*this == q); }

    SUMI_CTX dquat operator*(const dquat& q) const {
        return dquat(
            w*q.w - x*q.x - y*q.y - z*q.z,
            w*q.x + x*q.w + y*q.z - z*q.y,
            w*q.y - x*q.z + y*q.w + z*q.x,
            w*q.z + x*q.y - y*q.x + z*q.w
        );
    }
    SUMI_CTX dquat& operator*=(const dquat& q) { *this = *this * q; return *this; }
};

inline SUMI_CTX dquat operator*(double s, const dquat& q) { return q * s; }

SUMI_CTX inline double dot(const dquat& a, const dquat& b) {
    return a.w*b.w + a.x*b.x + a.y*b.y + a.z*b.z;
}
SUMI_CTX inline double length(const dquat& q) { return sqrt(dot(q, q)); }
SUMI_CTX inline dquat normalize(const dquat& q) {
    double l = length(q);
    return l > SUMI_DEPSILON ? q / l : dquat();
}
SUMI_CTX inline dquat conjugate(const dquat& q) { return dquat(q.w, -q.x, -q.y, -q.z); }
SUMI_CTX inline dquat inverse(const dquat& q) {
    double d = dot(q, q);
    return d > SUMI_DEPSILON ? conjugate(q) / d : dquat();
}
SUMI_CTX inline dquat angleAxis(double angle, const dvec3& axis) {
    dvec3 n = normalize(axis);
    double halfAngle = angle * 0.5;
    double s = sin(halfAngle);
    return dquat(cos(halfAngle), n.x * s, n.y * s, n.z * s);
}
SUMI_CTX inline double angle(const dquat& q) {
    dquat n = normalize(q);
    return 2.0 * acos(clamp(n.w, -1.0, 1.0));
}
SUMI_CTX inline dvec3 axis(const dquat& q) {
    dquat n = normalize(q);
    double s2 = 1.0 - n.w * n.w;
    if (s2 <= SUMI_DEPSILON) return dvec3(0.0, 0.0, 1.0);
    double invS = inversesqrt(s2);
    return dvec3(n.x * invS, n.y * invS, n.z * invS);
}
SUMI_CTX inline dmat3 mat3_cast(const dquat& q) {
    dquat n = normalize(q);
    double xx = n.x * n.x, yy = n.y * n.y, zz = n.z * n.z;
    double xy = n.x * n.y, xz = n.x * n.z, yz = n.y * n.z;
    double wx = n.w * n.x, wy = n.w * n.y, wz = n.w * n.z;
    return dmat3(
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),        2.0 * (xz - wy),
        2.0 * (xy - wz),        1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx),
        2.0 * (xz + wy),        2.0 * (yz - wx),        1.0 - 2.0 * (xx + yy)
    );
}
SUMI_CTX inline dmat4 mat4_cast(const dquat& q) {
    dmat3 r = mat3_cast(q);
    return dmat4(
        dvec4(r[0], 0.0),
        dvec4(r[1], 0.0),
        dvec4(r[2], 0.0),
        dvec4(0.0, 0.0, 0.0, 1.0)
    );
}
SUMI_CTX inline dmat4 toMat4(const dquat& q) { return mat4_cast(q); }

SUMI_CTX inline dvec3 operator*(const dquat& q, const dvec3& v) {
    dvec3 qv(q.x, q.y, q.z);
    dvec3 t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}
SUMI_CTX inline dvec3 rotate(const dquat& q, const dvec3& v) { return q * v; }

SUMI_CTX inline dquat mix(const dquat& x, const dquat& y, double a) {
    return normalize(x * (1.0 - a) + y * a);
}
SUMI_CTX inline dquat slerp(const dquat& x, const dquat& y, double a) {
    dquat z = y;
    double cosTheta = dot(x, y);
    if (cosTheta < 0.0) { z = -y; cosTheta = -cosTheta; }
    if (cosTheta > 1.0 - SUMI_DEPSILON) return mix(x, z, a);
    double theta = acos(clamp(cosTheta, -1.0, 1.0));
    double sinTheta = sin(theta);
    double w0 = sin((1.0 - a) * theta) / sinTheta;
    double w1 = sin(a * theta) / sinTheta;
    return normalize(x * w0 + z * w1);
}

// (w,x,y,z) <-> (x,y,z,w) interop, same convention as the float helpers.
SUMI_CTX inline dquat dquatFromXYZW(double x, double y, double z, double w) { return dquat(w, x, y, z); }
SUMI_CTX inline dquat dquatFromXYZW(const dvec4& v) { return dquat(v.w, v.x, v.y, v.z); }
SUMI_CTX inline dvec4 dquatToXYZW(const dquat& q) { return dvec4(q.x, q.y, q.z, q.w); }

#ifdef SUMI_HPP
SUMI_CTX inline quat toQuat(const dquat& q) {
    return quat(float(q.w), float(q.x), float(q.y), float(q.z));
}
#endif


// =================================================================================================
// Interop with the C core + large-world rebasing wrappers
// =================================================================================================

inline sumi_dvec2 to_c(const dvec2& v) { sumi_dvec2 c = { v.x, v.y }; return c; }
inline sumi_dvec3 to_c(const dvec3& v) { sumi_dvec3 c = { v.x, v.y, v.z }; return c; }
inline sumi_dvec4 to_c(const dvec4& v) { sumi_dvec4 c = { v.x, v.y, v.z, v.w }; return c; }
inline dvec2 dvec2_from_c(const sumi_dvec2& c) { dvec2 v; v.x = c.x; v.y = c.y; return v; }
inline dvec3 dvec3_from_c(const sumi_dvec3& c) { dvec3 v; v.x = c.x; v.y = c.y; v.z = c.z; return v; }
inline dvec4 dvec4_from_c(const sumi_dvec4& c) { dvec4 v; v.x = c.x; v.y = c.y; v.z = c.z; v.w = c.w; return v; }
inline sumi_dmat3 to_c(const dmat3& m) {
    sumi_dmat3 c;
    for (int i = 0; i < 3; ++i) c.cols[i] = to_c(m.cols[i]);
    return c;
}
inline sumi_dmat4 to_c(const dmat4& m) {
    sumi_dmat4 c;
    for (int i = 0; i < 4; ++i) c.cols[i] = to_c(m.cols[i]);
    return c;
}
inline dmat3 dmat3_from_c(const sumi_dmat3& c) {
    dmat3 m;
    for (int i = 0; i < 3; ++i) m.cols[i] = dvec3_from_c(c.cols[i]);
    return m;
}
inline dmat4 dmat4_from_c(const sumi_dmat4& c) {
    dmat4 m;
    for (int i = 0; i < 4; ++i) m.cols[i] = dvec4_from_c(c.cols[i]);
    return m;
}
// C++ dquat keeps (w,x,y,z) storage; the C core stores (x,y,z,w).
inline sumi_dquat to_c(const dquat& q) { sumi_dquat c = { q.x, q.y, q.z, q.w }; return c; }
inline dquat dquat_from_c(const sumi_dquat& c) { return dquat(c.w, c.x, c.y, c.z); }

inline sumi_vec3 dvec3_to_rel_f32(const dvec3& world, const dvec3& origin) {
    return sumi_dvec3_to_rel_f32(to_c(world), to_c(origin));
}
inline sumi_mat4 dmat4_to_rel_mat4(const dmat4& m, const dvec3& origin) {
    return sumi_dmat4_to_rel_mat4(to_c(m), to_c(origin));
}
#ifdef SUMI_HPP
inline vec3 to_rel_f32(const dvec3& world, const dvec3& origin) {
    sumi_vec3 r = dvec3_to_rel_f32(world, origin);
    vec3 v; v.x = r.x; v.y = r.y; v.z = r.z; return v;
}
inline mat4 to_rel_mat4(const dmat4& m, const dvec3& origin) {
    sumi_mat4 r = dmat4_to_rel_mat4(m, origin);
    mat4 out;
    for (int i = 0; i < 4; ++i) {
        out[i].x = r.cols[i].x; out[i].y = r.cols[i].y;
        out[i].z = r.cols[i].z; out[i].w = r.cols[i].w;
    }
    return out;
}
#endif

} // namespace sumi
#endif // __cplusplus


#endif /* !__METAL_VERSION__ */

#endif /* SUMI_F64_H */
