/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_sh.h
 * @brief L1 & L2 real orthonormal Spherical Harmonics (C99 + C++ wrappers):
 *        basis evaluation, sample projection, radiance evaluation,
 *        Ramamoorthi-Hanrahan Lambertian irradiance convolution, and exact
 *        band rotation (L1 vector rotation; L2 via ZYZ Euler + real Wigner
 *        d-matrix, equivalent to Ivanic-Ruedenberg).
 *
 * BASIS CONVENTION (real, orthonormal, Condon-Shortley-free graphics form):
 *   index 0:  Y00  = 0.282095                  (1 / (2 sqrt(pi)))
 *   L1 band (indices 1..3), order (m=-1,0,+1):
 *     1: 0.488603 * y
 *     2: 0.488603 * z
 *     3: 0.488603 * x
 *   L2 band (indices 4..8), order (m=-2,-1,0,+1,+2):
 *     4: 1.092548 * x*y
 *     5: 1.092548 * y*z
 *     6: 0.315392 * (3z^2 - 1)
 *     7: 1.092548 * x*z
 *     8: 0.546274 * (x^2 - y^2)
 * Directions must be unit length. Projection adds value * Y_i(dir); weight
 * samples by their solid angle before calling for integral projection.
 *
 * Irradiance convolution factors (Ramamoorthi & Hanrahan 2001):
 *   A0 = pi, A1 = 2pi/3, A2 = pi/4.
 * E(n) = sum_l A_l sum_m c_lm Y_lm(n)  (Lambertian irradiance, radiance in,
 * irradiance out; divide by pi for irradiance-to-radiance if needed).
 *
 * Strict ISO C99 (also valid C++17). Zero allocations, zero OS headers.
 */

#ifndef SUMI_SH_H
#define SUMI_SH_H

#include "sumi_c.h"
#include <math.h>

#define SUMI_SH_PI 3.14159265358979323846f

typedef struct sumi_sh1_f32 { float c[4]; } sumi_sh1_f32;
typedef struct sumi_sh1_rgb { sumi_vec3 c[4]; } sumi_sh1_rgb;
typedef struct sumi_sh2_f32 { float c[9]; } sumi_sh2_f32;
typedef struct sumi_sh2_rgb { sumi_vec3 c[9]; } sumi_sh2_rgb;

SUMI_INLINE float sumi__sh_v3get(sumi_vec3 v, int i) {
    switch (i) { case 0: return v.x; case 1: return v.y; default: return v.z; }
}

/* =================================================================================================
 * Basis evaluation
 * ================================================================================================= */

SUMI_INLINE void sumi_sh1_basis(sumi_vec3 d, float out[4]) {
    out[0] = 0.28209479177387814f;
    out[1] = 0.4886025119029199f * d.y;
    out[2] = 0.4886025119029199f * d.z;
    out[3] = 0.4886025119029199f * d.x;
}
SUMI_INLINE void sumi_sh2_basis(sumi_vec3 d, float out[9]) {
    sumi_sh1_basis(d, out);
    out[4] = 1.0925484305920792f * d.x * d.y;
    out[5] = 1.0925484305920792f * d.y * d.z;
    out[6] = 0.31539156525252005f * (3.0f * d.z * d.z - 1.0f);
    out[7] = 1.0925484305920792f * d.x * d.z;
    out[8] = 0.5462742152960396f * (d.x * d.x - d.y * d.y);
}

/* =================================================================================================
 * Init / projection / evaluation
 * ================================================================================================= */

SUMI_INLINE sumi_sh1_f32 sumi_sh1_zero(void) { sumi_sh1_f32 s; for (int i = 0; i < 4; ++i) s.c[i] = 0.0f; return s; }
SUMI_INLINE sumi_sh2_f32 sumi_sh2_zero(void) { sumi_sh2_f32 s; for (int i = 0; i < 9; ++i) s.c[i] = 0.0f; return s; }
SUMI_INLINE sumi_sh1_rgb sumi_sh1_rgb_zero(void) { sumi_sh1_rgb s; for (int i = 0; i < 4; ++i) s.c[i] = sumi_vec3_splat(0.0f); return s; }
SUMI_INLINE sumi_sh2_rgb sumi_sh2_rgb_zero(void) { sumi_sh2_rgb s; for (int i = 0; i < 9; ++i) s.c[i] = sumi_vec3_splat(0.0f); return s; }

/* Project one radiance sample: c_i += value * Y_i(dir). */
SUMI_INLINE void sumi_sh1_add(sumi_sh1_f32* sh, sumi_vec3 dir, float value) {
    float b[4]; sumi_sh1_basis(dir, b);
    for (int i = 0; i < 4; ++i) sh->c[i] += value * b[i];
}
SUMI_INLINE void sumi_sh2_add(sumi_sh2_f32* sh, sumi_vec3 dir, float value) {
    float b[9]; sumi_sh2_basis(dir, b);
    for (int i = 0; i < 9; ++i) sh->c[i] += value * b[i];
}
SUMI_INLINE void sumi_sh1_rgb_add(sumi_sh1_rgb* sh, sumi_vec3 dir, sumi_vec3 value) {
    float b[4]; sumi_sh1_basis(dir, b);
    for (int i = 0; i < 4; ++i) sh->c[i] = sumi_vec3_add(sh->c[i], sumi_vec3_scale(value, b[i]));
}
SUMI_INLINE void sumi_sh2_rgb_add(sumi_sh2_rgb* sh, sumi_vec3 dir, sumi_vec3 value) {
    float b[9]; sumi_sh2_basis(dir, b);
    for (int i = 0; i < 9; ++i) sh->c[i] = sumi_vec3_add(sh->c[i], sumi_vec3_scale(value, b[i]));
}

SUMI_INLINE float sumi_sh1_eval(sumi_sh1_f32 sh, sumi_vec3 dir) {
    float b[4]; sumi_sh1_basis(dir, b);
    float r = 0.0f;
    for (int i = 0; i < 4; ++i) r += sh.c[i] * b[i];
    return r;
}
SUMI_INLINE float sumi_sh2_eval(sumi_sh2_f32 sh, sumi_vec3 dir) {
    float b[9]; sumi_sh2_basis(dir, b);
    float r = 0.0f;
    for (int i = 0; i < 9; ++i) r += sh.c[i] * b[i];
    return r;
}
SUMI_INLINE sumi_vec3 sumi_sh1_rgb_eval(sumi_sh1_rgb sh, sumi_vec3 dir) {
    float b[4]; sumi_sh1_basis(dir, b);
    sumi_vec3 r = sumi_vec3_splat(0.0f);
    for (int i = 0; i < 4; ++i) r = sumi_vec3_add(r, sumi_vec3_scale(sh.c[i], b[i]));
    return r;
}
SUMI_INLINE sumi_vec3 sumi_sh2_rgb_eval(sumi_sh2_rgb sh, sumi_vec3 dir) {
    float b[9]; sumi_sh2_basis(dir, b);
    sumi_vec3 r = sumi_vec3_splat(0.0f);
    for (int i = 0; i < 9; ++i) r = sumi_vec3_add(r, sumi_vec3_scale(sh.c[i], b[i]));
    return r;
}

/* =================================================================================================
 * Lambertian irradiance convolution (Ramamoorthi-Hanrahan)
 * ================================================================================================= */

#define SUMI_SH_A0 (SUMI_SH_PI)
#define SUMI_SH_A1 (2.0f * SUMI_SH_PI / 3.0f)
#define SUMI_SH_A2 (SUMI_SH_PI / 4.0f)

SUMI_INLINE float sumi_sh1_eval_irradiance(sumi_sh1_f32 sh, sumi_vec3 n) {
    float b[4]; sumi_sh1_basis(n, b);
    return SUMI_SH_A0 * sh.c[0] * b[0]
         + SUMI_SH_A1 * (sh.c[1] * b[1] + sh.c[2] * b[2] + sh.c[3] * b[3]);
}
SUMI_INLINE float sumi_sh2_eval_irradiance(sumi_sh2_f32 sh, sumi_vec3 n) {
    float b[9]; sumi_sh2_basis(n, b);
    float e = SUMI_SH_A0 * sh.c[0] * b[0]
            + SUMI_SH_A1 * (sh.c[1] * b[1] + sh.c[2] * b[2] + sh.c[3] * b[3]);
    for (int i = 4; i < 9; ++i) e += SUMI_SH_A2 * sh.c[i] * b[i];
    return e;
}
SUMI_INLINE sumi_vec3 sumi_sh1_rgb_eval_irradiance(sumi_sh1_rgb sh, sumi_vec3 n) {
    float b[4]; sumi_sh1_basis(n, b);
    sumi_vec3 e = sumi_vec3_scale(sh.c[0], SUMI_SH_A0 * b[0]);
    for (int i = 1; i < 4; ++i) e = sumi_vec3_add(e, sumi_vec3_scale(sh.c[i], SUMI_SH_A1 * b[i]));
    return e;
}
SUMI_INLINE sumi_vec3 sumi_sh2_rgb_eval_irradiance(sumi_sh2_rgb sh, sumi_vec3 n) {
    float b[9]; sumi_sh2_basis(n, b);
    sumi_vec3 e = sumi_vec3_scale(sh.c[0], SUMI_SH_A0 * b[0]);
    for (int i = 1; i < 4; ++i) e = sumi_vec3_add(e, sumi_vec3_scale(sh.c[i], SUMI_SH_A1 * b[i]));
    for (int i = 4; i < 9; ++i) e = sumi_vec3_add(e, sumi_vec3_scale(sh.c[i], SUMI_SH_A2 * b[i]));
    return e;
}

/* Geomerics-style non-negative L1 clamp: E(n) = a + b.n is >= 0 for all n
 * iff |b| <= a. Scale the L1 band down when it would go negative. */
SUMI_INLINE void sumi_sh1_clamp_nonnegative(sumi_sh1_f32* sh) {
    float a = SUMI_SH_A0 * sh->c[0] * 0.28209479177387814f;
    sumi_vec3 b = sumi_vec3_scale(sumi_vec3_make(sh->c[3], sh->c[1], sh->c[2]),
                                  SUMI_SH_A1 * 0.4886025119029199f);
    float bl = sumi_vec3_length(b);
    if (bl > a && bl > 0.0f) {
        float k = a / bl;
        sh->c[1] *= k; sh->c[2] *= k; sh->c[3] *= k;
    }
}
SUMI_INLINE void sumi_sh1_rgb_clamp_nonnegative(sumi_sh1_rgb* sh) {
    for (int ch = 0; ch < 3; ++ch) {
        sumi_sh1_f32 s;
        for (int i = 0; i < 4; ++i) s.c[i] = sumi__sh_v3get(sh->c[i], ch);
        sumi_sh1_clamp_nonnegative(&s);
        for (int i = 0; i < 4; ++i) {
            sumi_vec3 v = sh->c[i];
            if (ch == 0) v.x = s.c[i]; else if (ch == 1) v.y = s.c[i]; else v.z = s.c[i];
            sh->c[i] = v;
        }
    }
}

/* =================================================================================================
 * Rotation
 * =================================================================================================
 * Convention: rotate(sh, R) produces the SH of f'(d) = f(R^-1 d), so
 *   eval(rotate(sh, R), R * dir) == eval(sh, dir).
 * L1: the band is a vector (in x,y,z order c[3],c[1],c[2]); rotate exactly.
 * L2: R = Rz(alpha) Ry(beta) Rz(gamma) (ZYZ Euler); band matrix is
 *     Rz2(alpha) * d2(beta) * Rz2(gamma) with the real Wigner d2 below. */

SUMI_INLINE sumi_sh1_f32 sumi_sh1_rotate(sumi_sh1_f32 sh, sumi_mat3 r) {
    sumi_vec3 v = sumi_vec3_make(sh.c[3], sh.c[1], sh.c[2]);
    sumi_vec3 rv = sumi_mat3_mul_vec3(r, v);
    sh.c[1] = rv.y; sh.c[2] = rv.z; sh.c[3] = rv.x;
    return sh;
}
SUMI_INLINE sumi_sh1_rgb sumi_sh1_rgb_rotate(sumi_sh1_rgb sh, sumi_mat3 r) {
    for (int ch = 0; ch < 3; ++ch) {
        sumi_sh1_f32 s;
        for (int i = 0; i < 4; ++i) s.c[i] = sumi__sh_v3get(sh.c[i], ch);
        s = sumi_sh1_rotate(s, r);
        for (int i = 0; i < 4; ++i) {
            sumi_vec3 v = sh.c[i];
            if (ch == 0) v.x = s.c[i]; else if (ch == 1) v.y = s.c[i]; else v.z = s.c[i];
            sh.c[i] = v;
        }
    }
    return sh;
}

/* z-rotation of the L2 band by angle a (m=+-1 pair rotates by a, m=+-2 by 2a). */
SUMI_INLINE void sumi__sh2_zrot(float c[5], float a) {
    float ca = cosf(a), sa = sinf(a);
    float c2 = cosf(2.0f * a), s2 = sinf(2.0f * a);
    float xy = c[0], x2y2 = c[4];
    c[0] = c2 * xy + s2 * x2y2;
    c[4] = -s2 * xy + c2 * x2y2;
    float yz = c[1], xz = c[3];
    c[3] = ca * xz - sa * yz;
    c[1] = sa * xz + ca * yz;
}
/* Real Wigner small-d for l=2, y-rotation by beta. Derived by substituting
 * Ry(-beta) into the basis polynomials and transposing (the expansion
 * coefficients of B_i(R^-1 d) form M with D = M^T). Orthonormal for all beta. */
SUMI_INLINE void sumi__sh2_drot(float c[5], float beta) {
    const float SQRT3 = 1.7320508075688772f;
    float cb = cosf(beta), sb = sinf(beta);
    float cb2 = cb * cb, sb2 = sb * sb;
    float in[5];
    for (int i = 0; i < 5; ++i) in[i] = c[i];
    c[0] = cb * in[0] + sb * in[1];
    c[1] = -sb * in[0] + cb * in[1];
    c[2] = 0.5f * (3.0f * cb2 - 1.0f) * in[2] - SQRT3 * sb * cb * in[3] + 0.5f * SQRT3 * sb2 * in[4];
    c[3] = SQRT3 * cb * sb * in[2] + (cb2 - sb2) * in[3] - cb * sb * in[4];
    c[4] = 0.5f * SQRT3 * sb2 * in[2] + cb * sb * in[3] + 0.5f * (1.0f + cb2) * in[4];
}

SUMI_INLINE sumi_sh2_f32 sumi_sh2_rotate(sumi_sh2_f32 sh, sumi_mat3 r) {
    /* ZYZ Euler extraction from column-major R (R_row[i][j] = r.cols[j][i]). */
    float cb = sumi_clampf(r.cols[2].z, -1.0f, 1.0f);
    float beta = acosf(cb);
    float sb = sinf(beta);
    float alpha, gamma;
    if (sb > 1.0e-6f) {
        alpha = atan2f(r.cols[2].y, r.cols[2].x);
        gamma = atan2f(r.cols[1].z, -r.cols[0].z);
    } else if (cb > 0.0f) {
        alpha = atan2f(r.cols[0].y, r.cols[0].x); /* Rz(alpha+gamma) */
        gamma = 0.0f;
    } else {
        alpha = atan2f(-r.cols[0].y, -r.cols[0].x); /* Rz(alpha-gamma) Ry(pi) */
        gamma = 0.0f;
    }
    float band[5];
    for (int i = 0; i < 5; ++i) band[i] = sh.c[4 + i];
    sumi__sh2_zrot(band, gamma);
    sumi__sh2_drot(band, beta);
    sumi__sh2_zrot(band, alpha);
    for (int i = 0; i < 5; ++i) sh.c[4 + i] = band[i];
    /* L0/L1 bands rotate with the same machinery (L1 exactly as a vector). */
    sumi_sh1_f32 l1;
    for (int i = 0; i < 4; ++i) l1.c[i] = sh.c[i];
    l1 = sumi_sh1_rotate(l1, r);
    for (int i = 0; i < 4; ++i) sh.c[i] = l1.c[i];
    return sh;
}
SUMI_INLINE sumi_sh2_rgb sumi_sh2_rgb_rotate(sumi_sh2_rgb sh, sumi_mat3 r) {
    for (int ch = 0; ch < 3; ++ch) {
        sumi_sh2_f32 s;
        for (int i = 0; i < 9; ++i) s.c[i] = sumi__sh_v3get(sh.c[i], ch);
        s = sumi_sh2_rotate(s, r);
        for (int i = 0; i < 9; ++i) {
            sumi_vec3 v = sh.c[i];
            if (ch == 0) v.x = s.c[i]; else if (ch == 1) v.y = s.c[i]; else v.z = s.c[i];
            sh.c[i] = v;
        }
    }
    return sh;
}

/* =================================================================================================
 * C++ wrappers (namespace sumi)
 * ================================================================================================= */

#ifdef __cplusplus
namespace sumi {

typedef sumi_sh1_f32 sh1_f32;
typedef sumi_sh1_rgb sh1_rgb;
typedef sumi_sh2_f32 sh2_f32;
typedef sumi_sh2_rgb sh2_rgb;

inline void sh1_basis(sumi_vec3 d, float out[4]) { sumi_sh1_basis(d, out); }
inline void sh2_basis(sumi_vec3 d, float out[9]) { sumi_sh2_basis(d, out); }
inline void sh1_add(sh1_f32& sh, sumi_vec3 dir, float value) { sumi_sh1_add(&sh, dir, value); }
inline void sh2_add(sh2_f32& sh, sumi_vec3 dir, float value) { sumi_sh2_add(&sh, dir, value); }
inline void sh1_add(sh1_rgb& sh, sumi_vec3 dir, sumi_vec3 value) { sumi_sh1_rgb_add(&sh, dir, value); }
inline void sh2_add(sh2_rgb& sh, sumi_vec3 dir, sumi_vec3 value) { sumi_sh2_rgb_add(&sh, dir, value); }
inline float sh1_eval(const sh1_f32& sh, sumi_vec3 dir) { return sumi_sh1_eval(sh, dir); }
inline float sh2_eval(const sh2_f32& sh, sumi_vec3 dir) { return sumi_sh2_eval(sh, dir); }
inline sumi_vec3 sh1_eval(const sh1_rgb& sh, sumi_vec3 dir) { return sumi_sh1_rgb_eval(sh, dir); }
inline sumi_vec3 sh2_eval(const sh2_rgb& sh, sumi_vec3 dir) { return sumi_sh2_rgb_eval(sh, dir); }
inline float sh1_eval_irradiance(const sh1_f32& sh, sumi_vec3 n) { return sumi_sh1_eval_irradiance(sh, n); }
inline float sh2_eval_irradiance(const sh2_f32& sh, sumi_vec3 n) { return sumi_sh2_eval_irradiance(sh, n); }
inline sumi_vec3 sh1_eval_irradiance(const sh1_rgb& sh, sumi_vec3 n) { return sumi_sh1_rgb_eval_irradiance(sh, n); }
inline sumi_vec3 sh2_eval_irradiance(const sh2_rgb& sh, sumi_vec3 n) { return sumi_sh2_rgb_eval_irradiance(sh, n); }
inline void sh1_clamp_nonnegative(sh1_f32& sh) { sumi_sh1_clamp_nonnegative(&sh); }
inline void sh1_clamp_nonnegative(sh1_rgb& sh) { sumi_sh1_rgb_clamp_nonnegative(&sh); }
inline sh1_f32 sh1_rotate(const sh1_f32& sh, const sumi_mat3& r) { return sumi_sh1_rotate(sh, r); }
inline sh1_rgb sh1_rotate(const sh1_rgb& sh, const sumi_mat3& r) { return sumi_sh1_rgb_rotate(sh, r); }
inline sh2_f32 sh2_rotate(const sh2_f32& sh, const sumi_mat3& r) { return sumi_sh2_rotate(sh, r); }
inline sh2_rgb sh2_rotate(const sh2_rgb& sh, const sumi_mat3& r) { return sumi_sh2_rgb_rotate(sh, r); }

#ifdef SUMI_HPP
/* Ergonomic sumi::vec overloads (available when included via sumi.h). */
inline void sh1_basis(vec3 d, float out[4]) { sumi_sh1_basis(detail::to_c(d), out); }
inline void sh2_basis(vec3 d, float out[9]) { sumi_sh2_basis(detail::to_c(d), out); }
inline void sh1_add(sh1_f32& sh, vec3 dir, float value) { sumi_sh1_add(&sh, detail::to_c(dir), value); }
inline void sh2_add(sh2_f32& sh, vec3 dir, float value) { sumi_sh2_add(&sh, detail::to_c(dir), value); }
inline void sh1_add(sh1_rgb& sh, vec3 dir, vec3 value) { sumi_sh1_rgb_add(&sh, detail::to_c(dir), detail::to_c(value)); }
inline void sh2_add(sh2_rgb& sh, vec3 dir, vec3 value) { sumi_sh2_rgb_add(&sh, detail::to_c(dir), detail::to_c(value)); }
inline float sh1_eval(const sh1_f32& sh, vec3 dir) { return sumi_sh1_eval(sh, detail::to_c(dir)); }
inline float sh2_eval(const sh2_f32& sh, vec3 dir) { return sumi_sh2_eval(sh, detail::to_c(dir)); }
inline vec3 sh1_eval(const sh1_rgb& sh, vec3 dir) { return detail::from_c(sumi_sh1_rgb_eval(sh, detail::to_c(dir))); }
inline vec3 sh2_eval(const sh2_rgb& sh, vec3 dir) { return detail::from_c(sumi_sh2_rgb_eval(sh, detail::to_c(dir))); }
inline float sh1_eval_irradiance(const sh1_f32& sh, vec3 n) { return sumi_sh1_eval_irradiance(sh, detail::to_c(n)); }
inline float sh2_eval_irradiance(const sh2_f32& sh, vec3 n) { return sumi_sh2_eval_irradiance(sh, detail::to_c(n)); }
inline vec3 sh1_eval_irradiance(const sh1_rgb& sh, vec3 n) { return detail::from_c(sumi_sh1_rgb_eval_irradiance(sh, detail::to_c(n))); }
inline vec3 sh2_eval_irradiance(const sh2_rgb& sh, vec3 n) { return detail::from_c(sumi_sh2_rgb_eval_irradiance(sh, detail::to_c(n))); }
inline sh1_f32 sh1_rotate(const sh1_f32& sh, const mat3& r) { return sumi_sh1_rotate(sh, detail::to_c(r)); }
inline sh1_rgb sh1_rotate(const sh1_rgb& sh, const mat3& r) { return sumi_sh1_rgb_rotate(sh, detail::to_c(r)); }
inline sh2_f32 sh2_rotate(const sh2_f32& sh, const mat3& r) { return sumi_sh2_rotate(sh, detail::to_c(r)); }
inline sh2_rgb sh2_rotate(const sh2_rgb& sh, const mat3& r) { return sumi_sh2_rgb_rotate(sh, detail::to_c(r)); }
#endif /* SUMI_HPP */

} // namespace sumi
#endif /* __cplusplus */

#endif /* SUMI_SH_H */
