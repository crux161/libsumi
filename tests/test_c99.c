/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/*
 * Permanent C99 verification gate (v2.0.0): includes EVERY C99 header and
 * checks mathematical correctness, round trips, and SIMD-vs-scalar parity
 * (this file is built twice: native SIMD and SUMI_FORCE_SCALAR=1; both must
 * pass the same reference tolerances).
 *
 *   cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -Iinclude \
 *      tests/test_c99.c -lm -o /tmp/sumi_c99_simd
 *   cc ... -DSUMI_FORCE_SCALAR=1 ... -o /tmp/sumi_c99_scalar
 */

#include <stdio.h>
#include <math.h>

#include "sumi/sumi_platform.h"
#include "sumi/sumi_c.h"
#include "sumi/sumi_pack.h"
#include "sumi/sumi_geom.h"
#include "sumi/sumi_f64.h"
#include "sumi/sumi_fields.h"
#include "sumi/sumi_sh.h"
#include "sumi/sumi_color.h"

static int g_checks = 0;
static int g_failures = 0;
static const char* g_section = "";

static void check(int cond, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!cond) { ++g_failures; fprintf(stderr, "FAIL [%s] %s:%d: %s\n", g_section, file, line, expr); }
}
static void check_nearf(float a, float b, float eps, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!(fabsf(a - b) <= eps)) {
        ++g_failures;
        fprintf(stderr, "FAIL [%s] %s:%d: %s (%.9g vs %.9g, eps %.3g)\n",
                g_section, file, line, expr, (double)a, (double)b, (double)eps);
    }
}
#define CHECK(expr) check((expr) ? 1 : 0, #expr, __FILE__, __LINE__)
#define CHECK_NEAR(a, b) check_nearf((float)(a), (float)(b), 1.0e-5f, #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_EPS(a, b, eps) check_nearf((float)(a), (float)(b), (eps), #a " ~= " #b, __FILE__, __LINE__)

static uint32_t g_rng = 0x6A09E667u;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
}
static sumi_vec3 rand_unit(void) {
    sumi_vec3 v;
    do { v = sumi_vec3_make(frand(), frand(), frand()); } while (sumi_vec3_length(v) < 0.01f);
    return sumi_vec3_normalize(v);
}
static sumi_mat3 rand_rot(void) {
    return sumi_quat_to_mat3(sumi_quat_from_axis_angle(frand() * 6.28f, rand_unit()));
}

/* ---------------- version ---------------- */

static void test_version(void) {
    CHECK(SUMI_VERSION_MAJOR == 2);
    CHECK(SUMI_VERSION_MINOR == 0);
    CHECK(SUMI_VERSION_PATCH == 0);
}

/* ---------------- core SIMD parity ---------------- */

static void test_core_parity(void) {
    for (int it = 0; it < 300; ++it) {
        sumi_mat4 a, b;
        for (int c = 0; c < 4; ++c) {
            a.cols[c] = sumi_vec4_make(frand(), frand(), frand(), frand());
            b.cols[c] = sumi_vec4_make(frand(), frand(), frand(), frand());
        }
        /* naive double reference */
        sumi_mat4 got = sumi_mat4_mul(a, b);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) {
                    double av[4] = { a.cols[k].x, a.cols[k].y, a.cols[k].z, a.cols[k].w };
                    double bv[4] = { b.cols[c].x, b.cols[c].y, b.cols[c].z, b.cols[c].w };
                    s += av[r] * bv[k];
                }
                float g = r == 0 ? got.cols[c].x : r == 1 ? got.cols[c].y : r == 2 ? got.cols[c].z : got.cols[c].w;
                CHECK_NEAR_EPS(g, (float)s, 1.0e-5f);
            }
        /* inverse roundtrip on conditioned matrices */
        for (int c = 0; c < 4; ++c) {
            a.cols[c].x += c == 0 ? 4.0f : 0.0f;
            a.cols[c].y += c == 1 ? 4.0f : 0.0f;
            a.cols[c].z += c == 2 ? 4.0f : 0.0f;
            a.cols[c].w += c == 3 ? 4.0f : 0.0f;
        }
        sumi_mat4 id = sumi_mat4_mul(a, sumi_mat4_inverse(a));
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) {
                float got = r == 0 ? id.cols[c].x : r == 1 ? id.cols[c].y : r == 2 ? id.cols[c].z : id.cols[c].w;
                CHECK_NEAR_EPS(got, c == r ? 1.0f : 0.0f, 1.0e-5f);
            }
    }
}

/* ---------------- pack / geom / f64 / fields spot gates ---------------- */

static void test_other_headers(void) {
    /* pack: known bits + random round trip */
    CHECK(sumi_f32_to_f16(1.0f) == 0x3C00u);
    CHECK(sumi_f32_to_f16(-2.0f) == 0xC000u);
    for (int i = 0; i < 1000; ++i) {
        uint16_t h = (uint16_t)(g_rng >> 16);
        float f = sumi_f16_to_f32(h);
        uint16_t back = sumi_f32_to_f16(f);
        int is_nan = ((h & 0x7C00u) == 0x7C00u) && ((h & 0x3FFu) != 0u);
        CHECK(is_nan ? ((back & 0x7C00u) == 0x7C00u) : (back == h));
    }
    CHECK(sumi_pack_unorm8x4(sumi_vec4_make(0, 1, 0, 1)) == 0xFF00FF00u);

    /* geom: known intersections */
    float tmin, tmax;
    CHECK(sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)),
                        sumi_aabb_make(sumi_vec3_make(-1, -1, -1), sumi_vec3_make(1, 1, 1)), &tmin, &tmax));
    CHECK_NEAR(tmin, 4.0f);
    CHECK_NEAR(tmax, 6.0f);
    float t, u, v;
    CHECK(sumi_ray_tri(sumi_ray_make(sumi_vec3_make(0.25f, 0.25f, -1), sumi_vec3_make(0, 0, 1)),
                       sumi_tri_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 0, 0), sumi_vec3_make(0, 1, 0)),
                       &t, &u, &v));
    CHECK_NEAR(t, 1.0f);
    CHECK_NEAR(u, 0.25f);

    /* f64: rebasing at 1e7 meters is exact */
    sumi_vec3 rel = sumi_dvec3_to_rel_f32(sumi_dvec3_make(1e7 + 1.0, 2e7 + 2.0, -1e7 + 3.0),
                                         sumi_dvec3_make(1e7, 2e7, -1e7));
    CHECK(rel.x == 1.0f && rel.y == 2.0f && rel.z == 3.0f);

    /* fields: determinism, no NaNs at 1e6, curl divergence budget */
    sumi_vec3 big = sumi_vec3_make(1e6f, -1e6f, 5e5f);
    CHECK(sumi_perlin3(big, 1u) == sumi_perlin3(big, 1u));
    CHECK(!isnan(sumi_perlin3(big, 1u)));
    CHECK(!isnan(sumi_curl3(big, 1u).x));
    const float h = 1.0e-3f;
    for (int i = 0; i < 50; ++i) {
        sumi_vec3 p = sumi_vec3_make(frand() * 8, frand() * 8, frand() * 8);
        double div = ((double)sumi_curl3(sumi_vec3_make(p.x + h, p.y, p.z), 9u).x
                    - (double)sumi_curl3(sumi_vec3_make(p.x - h, p.y, p.z), 9u).x
                    + (double)sumi_curl3(sumi_vec3_make(p.x, p.y + h, p.z), 9u).y
                    - (double)sumi_curl3(sumi_vec3_make(p.x, p.y - h, p.z), 9u).y
                    + (double)sumi_curl3(sumi_vec3_make(p.x, p.y, p.z + h), 9u).z
                    - (double)sumi_curl3(sumi_vec3_make(p.x, p.y, p.z - h), 9u).z) / (2.0 * h);
        CHECK(fabs(div) < 1.0e-4);
    }
    /* perlin derivative vs central difference */
    sumi_vec2 q = sumi_vec2_make(0.31f, 1.73f);
    sumi_vec3 d = sumi_perlin2_deriv(q, 42u);
    float fdx = (sumi_perlin2(sumi_vec2_make(q.x + h, q.y), 42u)
               - sumi_perlin2(sumi_vec2_make(q.x - h, q.y), 42u)) / (2 * h);
    CHECK_NEAR_EPS(d.y, fdx, 1.0e-3f);
}

/* ---------------- SH ---------------- */

static void test_sh(void) {
    /* basis orthonormality via Fibonacci-sphere quadrature (coarse) */
    const int N = 8192;
    double gram[9][9];
    for (int i = 0; i < 9; ++i) for (int j = 0; j < 9; ++j) gram[i][j] = 0.0;
    const float GA = 2.39996322972865332f; /* golden angle */
    for (int k = 0; k < N; ++k) {
        float z = 1.0f - 2.0f * ((float)k + 0.5f) / (float)N;
        float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        float phi = GA * (float)k;
        sumi_vec3 dir = sumi_vec3_make(r * cosf(phi), r * sinf(phi), z);
        float b[9]; sumi_sh2_basis(dir, b);
        double w = 4.0 * SUMI_SH_PI / N;
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j) gram[i][j] += w * b[i] * b[j];
    }
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            CHECK_NEAR_EPS((float)gram[i][j], i == j ? 1.0f : 0.0f, 0.02f);

    /* rotation invariance: eval(rotate(sh, R), R*dir) == eval(sh, dir) */
    for (int it = 0; it < 300; ++it) {
        sumi_mat3 R = rand_rot();
        sumi_vec3 dir = rand_unit();
        sumi_vec3 rd = sumi_mat3_mul_vec3(R, dir);
        sumi_sh1_f32 s1 = sumi_sh1_zero();
        sumi_sh2_f32 s2 = sumi_sh2_zero();
        for (int i = 0; i < 9; ++i) { s2.c[i] = frand(); if (i < 4) s1.c[i] = s2.c[i]; }
        sumi_sh1_f32 r1 = sumi_sh1_rotate(s1, R);
        sumi_sh2_f32 r2 = sumi_sh2_rotate(s2, R);
        CHECK_NEAR_EPS(sumi_sh1_eval(r1, rd), sumi_sh1_eval(s1, dir), 1.0e-4f);
        CHECK_NEAR_EPS(sumi_sh2_eval(r2, rd), sumi_sh2_eval(s2, dir), 1.0e-4f);
        /* RGB paths */
        sumi_sh1_rgb c1 = sumi_sh1_rgb_zero();
        sumi_sh2_rgb c2 = sumi_sh2_rgb_zero();
        for (int i = 0; i < 9; ++i) {
            c2.c[i] = sumi_vec3_make(frand(), frand(), frand());
            if (i < 4) c1.c[i] = c2.c[i];
        }
        sumi_vec3 e1 = sumi_sh1_rgb_eval(sumi_sh1_rgb_rotate(c1, R), rd);
        sumi_vec3 o1 = sumi_sh1_rgb_eval(c1, dir);
        CHECK_NEAR_EPS(e1.x, o1.x, 1.0e-4f);
        sumi_vec3 e2 = sumi_sh2_rgb_eval(sumi_sh2_rgb_rotate(c2, R), rd);
        sumi_vec3 o2 = sumi_sh2_rgb_eval(c2, dir);
        CHECK_NEAR_EPS(e2.y, o2.y, 1.0e-4f);
    }
    /* degenerate rotations: identity and 180 degrees (Euler gimbal cases) */
    {
        sumi_sh2_f32 s2 = sumi_sh2_zero();
        for (int i = 0; i < 9; ++i) s2.c[i] = frand();
        sumi_vec3 dir = rand_unit();
        sumi_sh2_f32 ri = sumi_sh2_rotate(s2, sumi_mat3_identity());
        CHECK_NEAR_EPS(sumi_sh2_eval(ri, dir), sumi_sh2_eval(s2, dir), 1.0e-4f);
        sumi_mat3 r180 = sumi_quat_to_mat3(sumi_quat_from_axis_angle(3.14159265f, sumi_vec3_make(0, 0, 1)));
        sumi_sh2_f32 rr = sumi_sh2_rotate(s2, r180);
        sumi_vec3 rd = sumi_mat3_mul_vec3(r180, dir);
        CHECK_NEAR_EPS(sumi_sh2_eval(rr, rd), sumi_sh2_eval(s2, dir), 1.0e-4f);
    }

    /* constant radiance L=1 -> irradiance E=pi (c0 = integral of Y00 = 2 sqrt(pi)) */
    {
        sumi_sh1_f32 s1 = sumi_sh1_zero();
        s1.c[0] = 2.0f * sqrtf(SUMI_SH_PI);
        sumi_sh2_f32 s2 = sumi_sh2_zero();
        s2.c[0] = 2.0f * sqrtf(SUMI_SH_PI);
        for (int i = 0; i < 20; ++i) {
            sumi_vec3 n = rand_unit();
            CHECK_NEAR_EPS(sumi_sh1_eval_irradiance(s1, n), SUMI_SH_PI, 1.0e-4f);
            CHECK_NEAR_EPS(sumi_sh2_eval_irradiance(s2, n), SUMI_SH_PI, 1.0e-4f);
        }
    }
    /* projection of a constant via quadrature reproduces c0 */
    {
        sumi_sh2_f32 s2 = sumi_sh2_zero();
        const int N = 8192;
        for (int k = 0; k < N; ++k) {
            float z = 1.0f - 2.0f * ((float)k + 0.5f) / (float)N;
            float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            float phi = 2.39996322972865332f * (float)k;
            sumi_vec3 dir = sumi_vec3_make(r * cosf(phi), r * sinf(phi), z);
            sumi_sh2_add(&s2, dir, 4.0f * SUMI_SH_PI / (float)N);
        }
        CHECK_NEAR_EPS(s2.c[0], 2.0f * sqrtf(SUMI_SH_PI), 1.0e-3f);
        for (int i = 1; i < 9; ++i) CHECK_NEAR_EPS(s2.c[i], 0.0f, 1.0e-3f);
    }
    /* non-negative L1 clamp: E(n) >= 0 everywhere after clamping */
    {
        sumi_sh1_f32 s1 = sumi_sh1_zero();
        s1.c[0] = 0.5f;
        s1.c[1] = 3.0f; s1.c[2] = -2.0f; s1.c[3] = 4.0f; /* strongly negative-going */
        sumi_sh1_clamp_nonnegative(&s1);
        for (int i = 0; i < 200; ++i) {
            CHECK(sumi_sh1_eval_irradiance(s1, rand_unit()) >= -1.0e-5f);
        }
    }
}

/* ---------------- color ---------------- */

static void test_color(void) {
    /* sRGB exact known values + round trip incl. boundary, HDR, negatives */
    CHECK_NEAR_EPS(sumi_srgb_to_linear(0.5f), 0.21404114f, 1.0e-6f);
    CHECK_NEAR(sumi_srgb_to_linear(0.04045f), 0.04045f / 12.92f);
    CHECK_NEAR(sumi_linear_to_srgb(0.0031308f), 0.0031308f * 12.92f);
    const float samples[] = { 0.0f, 0.001f, 0.04045f, 0.2f, 0.5f, 0.9f, 1.0f, 2.0f, 10.0f, -0.3f };
    for (unsigned i = 0; i < sizeof(samples) / sizeof(samples[0]); ++i) {
        float s = samples[i];
        CHECK_NEAR_EPS(sumi_linear_to_srgb(sumi_srgb_to_linear(s)), s, 1.0e-5f);
        CHECK_NEAR_EPS(sumi_srgb_to_linear(sumi_linear_to_srgb(s)), s, 1.0e-5f);
    }
    /* Rec.709 luminance */
    CHECK_NEAR(sumi_luminance_rec709(sumi_vec3_make(1, 1, 1)), 1.0f);
    CHECK_NEAR(sumi_luminance_rec709(sumi_vec3_make(1, 0, 0)), 0.2126f);

    /* YCoCg reversible */
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 rgb = sumi_vec3_make(frand() + 1, frand() + 1, frand() + 1);
        sumi_vec3 rt = sumi_ycocg_to_rgb(sumi_rgb_to_ycocg(rgb));
        CHECK_NEAR(rt.x, rgb.x);
        CHECK_NEAR(rt.y, rgb.y);
        CHECK_NEAR(rt.z, rgb.z);
    }
    /* OkLab round trip + white point */
    sumi_vec3 white = sumi_linear_srgb_to_oklab(sumi_vec3_make(1, 1, 1));
    CHECK_NEAR_EPS(white.x, 1.0f, 1.0e-4f);
    CHECK_NEAR_EPS(white.y, 0.0f, 1.0e-4f);
    CHECK_NEAR_EPS(white.z, 0.0f, 1.0e-4f);
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 rgb = sumi_vec3_make((frand() + 1) * 0.5f, (frand() + 1) * 0.5f, (frand() + 1) * 0.5f);
        sumi_vec3 rt = sumi_oklab_to_linear_srgb(sumi_linear_srgb_to_oklab(rgb));
        CHECK_NEAR_EPS(rt.x, rgb.x, 1.0e-5f);
        CHECK_NEAR_EPS(rt.y, rgb.y, 1.0e-5f);
        CHECK_NEAR_EPS(rt.z, rgb.z, 1.0e-5f);
    }
    /* ACES AP1 round trip */
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 rgb = sumi_vec3_make((frand() + 1) * 2, (frand() + 1) * 2, (frand() + 1) * 2);
        sumi_vec3 rt = sumi_aces_ap1_to_linear_srgb(sumi_linear_srgb_to_aces_ap1(rgb));
        CHECK_NEAR_EPS(rt.x, rgb.x, 1.0e-4f);
        CHECK_NEAR_EPS(rt.y, rgb.y, 1.0e-4f);
        CHECK_NEAR_EPS(rt.z, rgb.z, 1.0e-4f);
    }
    /* Reinhard luma reversible */
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 hdr = sumi_vec3_make((frand() + 1) * 4, (frand() + 1) * 4, (frand() + 1) * 4);
        sumi_vec3 ldr = sumi_tonemap_reinhard_luma(hdr);
        sumi_vec3 rt = sumi_tonemap_reinhard_luma_inv(ldr);
        CHECK_NEAR_EPS(rt.x, hdr.x, 1.0e-4f);
        CHECK_NEAR_EPS(rt.y, hdr.y, 1.0e-4f);
        CHECK_NEAR_EPS(rt.z, hdr.z, 1.0e-4f);
    }
    /* ACES fitted + AgX: black->black, bounded output, gray monotonic, HDR finite */
    sumi_vec3 bz = sumi_tonemap_aces_fitted(sumi_vec3_splat(0.0f));
    CHECK_NEAR(bz.x, 0.0f);
    sumi_vec3 az = sumi_tonemap_agx(sumi_vec3_splat(0.0f));
    CHECK_NEAR(az.x, 0.0f);
    float prev_a = -1.0f, prev_g = -1.0f;
    for (int i = 0; i <= 64; ++i) {
        float e = ldexpf(1.0f, i / 4 - 8); /* 2^-8 .. 2^8 */
        sumi_vec3 g = sumi_vec3_splat(e);
        sumi_vec3 a = sumi_tonemap_aces_fitted(g);
        sumi_vec3 x = sumi_tonemap_agx(g);
        CHECK(a.x >= 0.0f && a.x <= 1.0f && !isnan(a.x));
        CHECK(x.x >= 0.0f && x.x <= 1.0f && !isnan(x.x));
        CHECK(a.x >= prev_a - 1.0e-6f);
        CHECK(x.x >= prev_g - 1.0e-6f);
        prev_a = a.x; prev_g = x.x;
    }
    sumi_vec3 hdr = sumi_vec3_splat(1.0e3f);
    sumi_vec3 ah = sumi_tonemap_aces_fitted(hdr);
    sumi_vec3 xh = sumi_tonemap_agx(hdr);
    CHECK(!isnan(ah.x) && ah.x <= 1.0f && ah.x > 0.9f);
    CHECK(!isnan(xh.x) && xh.x <= 1.0f && xh.x > 0.9f);
}

int main(void) {
#if SUMI_SIMD_NEON
    printf("test_c99: SIMD path = NEON\n");
#elif SUMI_SIMD_SSE
    printf("test_c99: SIMD path = SSE2\n");
#else
    printf("test_c99: SIMD path = scalar\n");
#endif
    g_section = "version"; test_version();
    g_section = "core_parity"; test_core_parity();
    g_section = "other_headers"; test_other_headers();
    g_section = "sh"; test_sh();
    g_section = "color"; test_color();

    if (g_failures == 0) {
        printf("test_c99: %d checks passed\n", g_checks);
        return 0;
    }
    fprintf(stderr, "test_c99: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
