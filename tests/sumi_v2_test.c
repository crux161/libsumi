/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/*
 * Commit-2 verification: sumi_pack.h, sumi_geom.h, sumi_f64.h under strict
 * C99. Includes the exhaustive 65536-pattern f16 round trip, octahedral and
 * smallest-3 error bounds, Morton bijection, geometry accuracy, and 1e7-meter
 * rebasing. Built in native-SIMD and SUMI_FORCE_SCALAR=1 modes.
 */

#include <stdio.h>
#include <math.h>

#include "sumi/sumi_pack.h"
#include "sumi/sumi_geom.h"
#include "sumi/sumi_f64.h"

static int g_checks = 0;
static int g_failures = 0;
static const char* g_section = "";

static void check(int cond, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        fprintf(stderr, "FAIL [%s] %s:%d: %s\n", g_section, file, line, expr);
    }
}
static void check_nearf(float a, float b, float eps, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!(fabsf(a - b) <= eps)) {
        ++g_failures;
        fprintf(stderr, "FAIL [%s] %s:%d: %s (%.9g vs %.9g)\n", g_section, file, line, expr, (double)a, (double)b);
    }
}
#define CHECK(expr) check((expr) ? 1 : 0, #expr, __FILE__, __LINE__)
#define CHECK_NEAR(a, b) check_nearf((float)(a), (float)(b), 1.0e-5f, #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_EPS(a, b, eps) check_nearf((float)(a), (float)(b), (eps), #a " ~= " #b, __FILE__, __LINE__)

static uint32_t g_rng = 0x9E3779B9u;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
}
static uint32_t rand_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static sumi_vec3 rand_unit(void) {
    sumi_vec3 v;
    do {
        v = sumi_vec3_make(frand(), frand(), frand());
    } while (sumi_vec3_length(v) < 0.01f);
    return sumi_vec3_normalize(v);
}

/* ---------------- f16 ---------------- */

static void test_f16(void) {
    /* exhaustive round trip over all 65536 half bit patterns */
    for (uint32_t u = 0; u < 65536u; ++u) {
        uint16_t h = (uint16_t)u;
        float f = sumi_f16_to_f32(h);
        uint16_t back = sumi_f32_to_f16(f);
        int is_nan = ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
        if (is_nan) {
            /* NaN payload normalizes to quiet NaN; sign and NaN-ness survive */
            CHECK((back & 0x8000u) == (h & 0x8000u));
            CHECK((back & 0x7C00u) == 0x7C00u);
            CHECK((back & 0x03FFu) != 0u);
        } else {
            CHECK(back == h);
        }
    }
    /* known encodings */
    CHECK(sumi_f32_to_f16(1.0f) == 0x3C00u);
    CHECK(sumi_f32_to_f16(-2.0f) == 0xC000u);
    CHECK(sumi_f32_to_f16(0.0f) == 0x0000u);
    CHECK(sumi_f32_to_f16(-0.0f) == 0x8000u);
    CHECK(sumi_f32_to_f16(65504.0f) == 0x7BFFu);
    CHECK(sumi_f32_to_f16(65520.0f) == 0x7C00u);
    CHECK(sumi_f32_to_f16(1.0e30f) == 0x7C00u);
    CHECK(sumi_f32_to_f16(6.103515625e-5f) == 0x0400u);
    CHECK(sumi_f32_to_f16(5.960464477539063e-8f) == 0x0001u);
    CHECK(sumi_f32_to_f16(2.98023223876953125e-8f) == 0x0000u); /* 2^-25 ties to even */
    CHECK(sumi_f32_to_f16(1.00048828125f) == 0x3C00u);          /* ties to even */
    CHECK(sumi_f32_to_f16(1.00146484375f) == 0x3C02u);
    CHECK(isinf(sumi_f16_to_f32(0x7C00u)));
    CHECK(isnan(sumi_f16_to_f32(0x7E00u)));
    CHECK(signbit(sumi_f16_to_f32(0x8000u)));
    /* f32 -> f16 -> f32 within half precision */
    const float samples[] = { 0.0f, 1.0f, -1.0f, 0.5f, 3.14159f, 1024.0f, 65504.0f,
                              6.0e-5f, 1.0e-6f, 2.5e-7f, -0.0078125f, 0.3333f };
    for (unsigned i = 0; i < sizeof(samples) / sizeof(samples[0]); ++i) {
        float s = samples[i];
        float rt = sumi_f16_to_f32(sumi_f32_to_f16(s));
        CHECK_NEAR_EPS(rt, s, fabsf(s) * 1.0e-3f + 6.0e-8f);
    }
    CHECK(sumi_pack_f16x2(sumi_vec2_make(1.0f, -2.0f)) == 0xC0003C00u);
    sumi_vec2 u2 = sumi_unpack_f16x2(sumi_pack_f16x2(sumi_vec2_make(0.5f, 3.0f)));
    CHECK_NEAR(u2.x, 0.5f);
    CHECK_NEAR(u2.y, 3.0f);
}

/* ---------------- shared-exponent formats ---------------- */

static void test_shared_exp(void) {
    CHECK(sumi_pack_rgb9e5(sumi_vec3_make(0, 0, 0)) == 0u);
    sumi_vec3 one = sumi_unpack_rgb9e5(sumi_pack_rgb9e5(sumi_vec3_make(1, 1, 1)));
    CHECK_NEAR(one.x, 1.0f);
    CHECK_NEAR(one.y, 1.0f);
    CHECK_NEAR(one.z, 1.0f);
    for (int i = 0; i < 2000; ++i) {
        float scale = ldexpf(1.0f, (int)(frand() * 30.0f) - 15);
        sumi_vec3 v = sumi_vec3_make(fabsf(frand()) * scale, fabsf(frand()) * scale, fabsf(frand()) * scale);
        sumi_vec3 rt = sumi_unpack_rgb9e5(sumi_pack_rgb9e5(v));
        /* shared exponent: error <= one max-channel step (2^-9, mantissa
         * clamp at 511 included), plus half the smallest subnormal step */
        float maxc = sumi_maxf(v.x, sumi_maxf(v.y, v.z));
        float atol = maxc * (1.0f / 512.0f) + 2.98023224e-8f;
        CHECK_NEAR_EPS(rt.x, v.x, atol);
        CHECK_NEAR_EPS(rt.y, v.y, atol);
        CHECK_NEAR_EPS(rt.z, v.z, atol);
    }
    /* clamping: negatives -> 0, huge -> max finite */
    sumi_vec3 cl = sumi_unpack_rgb9e5(sumi_pack_rgb9e5(sumi_vec3_make(-1.0f, 1.0e30f, 0.0f)));
    CHECK_NEAR(cl.x, 0.0f);
    CHECK_NEAR_EPS(cl.y, 65408.0f, 128.0f);

    sumi_vec3 r11 = sumi_unpack_r11g11b10f(sumi_pack_r11g11b10f(sumi_vec3_make(1, 1, 1)));
    CHECK_NEAR(r11.x, 1.0f);
    CHECK_NEAR(r11.y, 1.0f);
    CHECK_NEAR(r11.z, 1.0f);
    for (int i = 0; i < 2000; ++i) {
        float scale = ldexpf(1.0f, (int)(frand() * 28.0f) - 14);
        sumi_vec3 v = sumi_vec3_make(fabsf(frand()) * scale, fabsf(frand()) * scale, fabsf(frand()) * scale);
        sumi_vec3 rt = sumi_unpack_r11g11b10f(sumi_pack_r11g11b10f(v));
        /* relative mantissa step + half of the subnormal step (2^-21 / 2^-20) */
        CHECK_NEAR_EPS(rt.x, v.x, v.x * (2.0f / 64.0f) + 4.76837158e-7f);
        CHECK_NEAR_EPS(rt.y, v.y, v.y * (2.0f / 64.0f) + 4.76837158e-7f);
        CHECK_NEAR_EPS(rt.z, v.z, v.z * (2.0f / 32.0f) + 9.53674316e-7f);
    }
    sumi_vec3 big = sumi_unpack_r11g11b10f(sumi_pack_r11g11b10f(sumi_vec3_make(1.0e30f, 1.0e30f, 1.0e30f)));
    CHECK_NEAR_EPS(big.x, 65024.0f, 512.0f);
    CHECK_NEAR_EPS(big.z, 64512.0f, 1024.0f);
}

/* ---------------- snorm / unorm ---------------- */

static void test_norm_pack(void) {
    CHECK(sumi_pack_unorm8x4(sumi_vec4_make(0, 1, 0, 1)) == 0xFF00FF00u);
    CHECK(sumi_pack_snorm8x4(sumi_vec4_make(-1, 1, 0, 0)) == 0x00007F81u);
    CHECK(sumi_pack_unorm16x2(sumi_vec2_make(0, 1)) == 0xFFFF0000u);
    CHECK(sumi_pack_snorm16x2(sumi_vec2_make(-1, 1)) == 0x7FFF8001u);
    sumi_vec4 s8 = sumi_unpack_snorm8x4(0x80808080u);
    CHECK_NEAR(s8.x, -1.0f);
    sumi_vec2 s16 = sumi_unpack_snorm16x2(0x80008000u);
    CHECK_NEAR(s16.x, -1.0f);
    for (int i = 0; i < 2000; ++i) {
        sumi_vec4 v = sumi_vec4_make(frand() * 0.5f + 0.5f, frand() * 0.5f + 0.5f, frand() * 0.5f + 0.5f, frand() * 0.5f + 0.5f);
        sumi_vec4 rt = sumi_unpack_unorm8x4(sumi_pack_unorm8x4(v));
        CHECK_NEAR_EPS(rt.x, v.x, 0.5f / 255.0f + 1.0e-6f);
        CHECK_NEAR_EPS(rt.w, v.w, 0.5f / 255.0f + 1.0e-6f);
        sumi_vec4 sv = sumi_vec4_make(frand(), frand(), frand(), frand());
        sumi_vec4 srt = sumi_unpack_snorm8x4(sumi_pack_snorm8x4(sv));
        CHECK_NEAR_EPS(srt.x, sv.x, 0.5f / 127.0f + 1.0e-6f);
        sumi_vec2 v2 = sumi_vec2_make(frand() * 0.5f + 0.5f, frand() * 0.5f + 0.5f);
        sumi_vec2 rt2 = sumi_unpack_unorm16x2(sumi_pack_unorm16x2(v2));
        CHECK_NEAR_EPS(rt2.x, v2.x, 0.5f / 65535.0f + 1.0e-7f);
    }
}

/* ---------------- octahedral ---------------- */

static void test_oct(void) {
    for (int i = 0; i < 5000; ++i) {
        sumi_vec3 n = rand_unit();
        if (i == 0) n = sumi_vec3_make(0, 0, 1);
        if (i == 1) n = sumi_vec3_make(0, 0, -1);
        if (i == 2) n = sumi_vec3_make(1, 0, 0);
        if (i == 3) n = sumi_vec3_make(0, -1, 0);
        sumi_vec3 rt = sumi_oct_decode(sumi_oct_encode(n));
        CHECK_NEAR_EPS(rt.x, n.x, 1.0e-5f);
        CHECK_NEAR_EPS(rt.y, n.y, 1.0e-5f);
        CHECK_NEAR_EPS(rt.z, n.z, 1.0e-5f);
        sumi_vec3 q = sumi_oct_unpack16(sumi_oct_pack16(n));
        CHECK_NEAR_EPS(q.x, n.x, 1.0e-3f);
        CHECK_NEAR_EPS(q.y, n.y, 1.0e-3f);
        CHECK_NEAR_EPS(q.z, n.z, 1.0e-3f);
    }
}

/* ---------------- smallest-3 quaternion ---------------- */

static void test_smallest3(void) {
    for (int i = 0; i < 5000; ++i) {
        sumi_quat q = sumi_quat_from_axis_angle(frand() * 6.28f, rand_unit());
        if (i == 0) q = sumi_quat_from_axis_angle(3.14159265f, sumi_vec3_make(1, 0, 0)); /* w == 0 */
        if (i == 1) q = sumi_quat_identity();
        sumi_quat canon = q.w < 0.0f ? sumi_quat_scale(q, -1.0f) : q;
        uint64_t packed = sumi_quat_pack_smallest3_u64(q);
        sumi_quat rt = sumi_quat_unpack_smallest3_u64(packed);
        CHECK(rt.w >= -1.0e-6f); /* w >= 0 convention preserved */
        CHECK_NEAR_EPS(rt.x, canon.x, 1.0e-4f);
        CHECK_NEAR_EPS(rt.y, canon.y, 1.0e-4f);
        CHECK_NEAR_EPS(rt.z, canon.z, 1.0e-4f);
        CHECK_NEAR_EPS(rt.w, canon.w, 1.0e-4f);
        /* q and -q pack identically */
        CHECK(sumi_quat_pack_smallest3_u64(sumi_quat_scale(q, -1.0f)) == packed);
    }
}

/* ---------------- Morton ---------------- */

static void test_morton(void) {
    CHECK(sumi_morton2_encode(1, 0) == 1u);
    CHECK(sumi_morton2_encode(0, 1) == 2u);
    CHECK(sumi_morton2_encode(1, 1) == 3u);
    CHECK(sumi_morton3_encode10(1, 0, 0) == 1u);
    CHECK(sumi_morton3_encode10(0, 1, 0) == 2u);
    CHECK(sumi_morton3_encode10(0, 0, 1) == 4u);
    /* exhaustive 2D over 8-bit coords */
    for (uint32_t x = 0; x < 256u; ++x) {
        for (uint32_t y = 0; y < 256u; ++y) {
            uint16_t dx, dy;
            sumi_morton2_decode(sumi_morton2_encode((uint16_t)x, (uint16_t)y), &dx, &dy);
            CHECK(dx == x && dy == y);
        }
    }
    /* random full-range 2D */
    for (int i = 0; i < 20000; ++i) {
        uint16_t x = (uint16_t)rand_u32(), y = (uint16_t)rand_u32();
        uint16_t dx, dy;
        sumi_morton2_decode(sumi_morton2_encode(x, y), &dx, &dy);
        CHECK(dx == x && dy == y);
    }
    /* 3D 10-bit: boundaries + random */
    for (int i = 0; i < 50000; ++i) {
        uint16_t x = (uint16_t)(rand_u32() & 0x3FFu);
        uint16_t y = (uint16_t)(rand_u32() & 0x3FFu);
        uint16_t z = (uint16_t)(rand_u32() & 0x3FFu);
        if (i == 0) { x = 1023; y = 1023; z = 1023; }
        if (i == 1) { x = 0; y = 0; z = 0; }
        uint16_t dx, dy, dz;
        sumi_morton3_decode10(sumi_morton3_encode10(x, y, z), &dx, &dy, &dz);
        CHECK(dx == x && dy == y && dz == z);
    }
    /* 3D 21-bit: boundaries + random */
    for (int i = 0; i < 50000; ++i) {
        uint32_t x = rand_u32() & 0x1FFFFFu;
        uint32_t y = rand_u32() & 0x1FFFFFu;
        uint32_t z = rand_u32() & 0x1FFFFFu;
        if (i == 0) { x = 0x1FFFFF; y = 0x1FFFFF; z = 0x1FFFFF; }
        if (i == 1) { x = 0; y = 0; z = 0; }
        uint32_t dx, dy, dz;
        sumi_morton3_decode21(sumi_morton3_encode21(x, y, z), &dx, &dy, &dz);
        CHECK(dx == x && dy == y && dz == z);
    }
}

/* ---------------- geometry ---------------- */

static void test_aabb(void) {
    sumi_aabb a = sumi_aabb_make(sumi_vec3_make(-1, -1, -1), sumi_vec3_make(1, 1, 1));
    sumi_aabb b = sumi_aabb_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(2, 2, 2));
    sumi_aabb m = sumi_aabb_merge(a, b);
    CHECK_NEAR(m.min.x, -1.0f);
    CHECK_NEAR(m.max.x, 2.0f);
    CHECK(sumi_aabb_overlaps(a, b));
    CHECK(!sumi_aabb_overlaps(a, sumi_aabb_make(sumi_vec3_make(3, 3, 3), sumi_vec3_make(4, 4, 4))));
    CHECK(sumi_aabb_contains_point(a, sumi_vec3_make(0.5f, 0, 0)));
    CHECK(!sumi_aabb_contains_point(a, sumi_vec3_make(1.5f, 0, 0)));
    CHECK(sumi_aabb_contains_aabb(sumi_aabb_expand(a, 1.0f), a));
    CHECK_NEAR(sumi_aabb_surface_area(a), 24.0f);
    sumi_aabb e = sumi_aabb_expand_point(a, sumi_vec3_make(3, -2, 0));
    CHECK_NEAR(e.max.x, 3.0f);
    CHECK_NEAR(e.min.y, -2.0f);

    /* Arvo transform: 45 deg about Z widens x/y to sqrt(2), z unchanged */
    sumi_mat4 rot = sumi_quat_to_mat4(sumi_quat_from_axis_angle(0.7853981634f, sumi_vec3_make(0, 0, 1)));
    sumi_aabb t = sumi_aabb_transform(a, rot);
    CHECK_NEAR_EPS(t.max.x, 1.41421356f, 1.0e-5f);
    CHECK_NEAR_EPS(t.min.x, -1.41421356f, 1.0e-5f);
    CHECK_NEAR_EPS(t.max.z, 1.0f, 1.0e-5f);
    sumi_mat4 tr = sumi_mat4_identity();
    tr.cols[3] = sumi_vec4_make(10, 20, 30, 1);
    sumi_aabb tt = sumi_aabb_transform(a, tr);
    CHECK_NEAR(tt.min.x, 9.0f);
    CHECK_NEAR(tt.max.z, 31.0f);
}

static void test_frustum(void) {
    sumi_vec3 eye = sumi_vec3_make(0, 0, 5);
    sumi_mat4 view = sumi_mat4_look_at_rh(eye, sumi_vec3_make(0, 0, 0), sumi_vec3_make(0, 1, 0));
    float fovy = sumi_radians(60.0f);
    sumi_mat4 vp_no = sumi_mat4_mul(sumi_mat4_perspective_rh_no(fovy, 1.5f, 0.1f, 100.0f), view);
    sumi_mat4 vp_zo = sumi_mat4_mul(sumi_mat4_perspective_rh_zo(fovy, 1.5f, 0.1f, 100.0f), view);
    sumi_mat4 vp_rz = sumi_mat4_mul(sumi_mat4_perspective_rh_rev_z(fovy, 1.5f, 0.1f, 100.0f), view);
    sumi_frustum fno = sumi_frustum_from_vp_no(vp_no);
    sumi_frustum fzo = sumi_frustum_from_vp_zo(vp_zo);
    sumi_frustum frz = sumi_frustum_from_vp_rev_z(vp_rz);

    sumi_aabb inside = sumi_aabb_make(sumi_vec3_make(-0.5f, -0.5f, -0.5f), sumi_vec3_make(0.5f, 0.5f, 0.5f));
    sumi_aabb behind = sumi_aabb_make(sumi_vec3_make(-1, -1, 8), sumi_vec3_make(1, 1, 10));
    sumi_aabb faraway = sumi_aabb_make(sumi_vec3_make(-1, -1, -200), sumi_vec3_make(1, 1, -190));
    sumi_aabb straddle = sumi_aabb_make(sumi_vec3_make(-10, -1, -1), sumi_vec3_make(10, 1, 1));

    CHECK(sumi_frustum_test_aabb(fno, inside) == SUMI_INSIDE);
    CHECK(sumi_frustum_test_aabb(fno, behind) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_aabb(fno, faraway) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_aabb(fno, straddle) == SUMI_INTERSECT);
    /* depth convention must not change spatial classification */
    CHECK(sumi_frustum_test_aabb(fzo, inside) == SUMI_INSIDE);
    CHECK(sumi_frustum_test_aabb(fzo, behind) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_aabb(fzo, faraway) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_aabb(frz, inside) == SUMI_INSIDE);
    CHECK(sumi_frustum_test_aabb(frz, behind) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_aabb(frz, faraway) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_aabb(frz, straddle) == SUMI_INTERSECT);

    sumi_sphere s_in = sumi_sphere_make(sumi_vec3_make(0, 0, 0), 0.5f);
    sumi_sphere s_out = sumi_sphere_make(sumi_vec3_make(0, 0, 20), 1.0f);
    sumi_sphere s_big = sumi_sphere_make(sumi_vec3_make(0, 0, 0), 50.0f);
    CHECK(sumi_frustum_test_sphere(fno, s_in) == SUMI_INSIDE);
    CHECK(sumi_frustum_test_sphere(fno, s_out) == SUMI_OUTSIDE);
    CHECK(sumi_frustum_test_sphere(fno, s_big) == SUMI_INTERSECT);
    CHECK(sumi_frustum_test_sphere(frz, s_in) == SUMI_INSIDE);
    CHECK(sumi_frustum_test_sphere(frz, s_out) == SUMI_OUTSIDE);
}

static void test_rays(void) {
    sumi_aabb box = sumi_aabb_make(sumi_vec3_make(-1, -1, -1), sumi_vec3_make(1, 1, 1));
    float tmin, tmax;
    CHECK(sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)), box, &tmin, &tmax));
    CHECK_NEAR(tmin, 4.0f);
    CHECK_NEAR(tmax, 6.0f);
    CHECK(!sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(1, 0, 0)), box, &tmin, &tmax));
    CHECK(!sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, -1)), box, &tmin, &tmax));
    CHECK(sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 0, 0)), box, &tmin, &tmax));
    CHECK_NEAR(tmin, 0.0f);
    CHECK_NEAR(tmax, 1.0f);

    float t;
    CHECK(sumi_ray_sphere(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)),
                          sumi_sphere_make(sumi_vec3_make(0, 0, 0), 1.0f), &t));
    CHECK_NEAR(t, 4.0f);
    CHECK(!sumi_ray_sphere(sumi_ray_make(sumi_vec3_make(2, 0, -5), sumi_vec3_make(0, 0, 1)),
                           sumi_sphere_make(sumi_vec3_make(0, 0, 0), 1.0f), &t));
    CHECK(sumi_ray_sphere(sumi_ray_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(0, 0, 1)),
                          sumi_sphere_make(sumi_vec3_make(0, 0, 0), 1.0f), &t));
    CHECK_NEAR(t, 1.0f);

    CHECK(sumi_ray_plane(sumi_ray_make(sumi_vec3_make(0, 5, 0), sumi_vec3_make(0, -1, 0)),
                         sumi_plane_make(sumi_vec3_make(0, 1, 0), 0.0f), &t));
    CHECK_NEAR(t, 5.0f);
    CHECK(!sumi_ray_plane(sumi_ray_make(sumi_vec3_make(0, 5, 0), sumi_vec3_make(1, 0, 0)),
                          sumi_plane_make(sumi_vec3_make(0, 1, 0), 0.0f), &t));

    sumi_tri tri = sumi_tri_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 0, 0), sumi_vec3_make(0, 1, 0));
    float u, v;
    CHECK(sumi_ray_tri(sumi_ray_make(sumi_vec3_make(0.25f, 0.25f, -1), sumi_vec3_make(0, 0, 1)), tri, &t, &u, &v));
    CHECK_NEAR(t, 1.0f);
    CHECK_NEAR(u, 0.25f);
    CHECK_NEAR(v, 0.25f);
    CHECK(!sumi_ray_tri(sumi_ray_make(sumi_vec3_make(2, 2, -1), sumi_vec3_make(0, 0, 1)), tri, &t, &u, &v));
    CHECK(sumi_ray_tri(sumi_ray_make(sumi_vec3_make(0.25f, 0.25f, 1), sumi_vec3_make(0, 0, -1)), tri, &t, &u, &v));
    CHECK_NEAR(t, 1.0f);

    /* capsule along Z from 0 to 2, radius 1 */
    sumi_capsule cap = sumi_capsule_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(0, 0, 2), 1.0f);
    CHECK(sumi_ray_capsule(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)), cap, &t));
    CHECK_NEAR(t, 4.0f);
    CHECK(sumi_ray_capsule(sumi_ray_make(sumi_vec3_make(3, 0, 1), sumi_vec3_make(-1, 0, 0)), cap, &t));
    CHECK_NEAR(t, 2.0f);
    CHECK(sumi_ray_capsule(sumi_ray_make(sumi_vec3_make(0.5f, 0, -5), sumi_vec3_make(0, 0, 1)), cap, &t));
    CHECK_NEAR_EPS(t, 5.0f - 0.8660254f, 1.0e-4f);
    CHECK(!sumi_ray_capsule(sumi_ray_make(sumi_vec3_make(2, 0, -5), sumi_vec3_make(0, 0, 1)), cap, &t));
    /* degenerate capsule == sphere */
    sumi_capsule deg = sumi_capsule_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(0, 0, 0), 1.0f);
    CHECK(sumi_ray_capsule(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)), deg, &t));
    CHECK_NEAR(t, 4.0f);

    /* OBB: axis-aligned, then rotated; t must match the local-space slab hit */
    sumi_obb obb;
    obb.center = sumi_vec3_make(1, 2, 3);
    obb.rot = sumi_mat3_identity();
    obb.extents = sumi_vec3_make(1, 1, 1);
    CHECK(sumi_ray_obb(sumi_ray_make(sumi_vec3_make(1, 2, -5), sumi_vec3_make(0, 0, 1)), obb, &tmin, &tmax));
    CHECK_NEAR(tmin, 7.0f);
    CHECK_NEAR(tmax, 9.0f);
    sumi_quat rq = sumi_quat_from_axis_angle(0.6f, sumi_vec3_make(0, 0, 1));
    obb.rot = sumi_quat_to_mat3(rq);
    sumi_vec3 lo = sumi_vec3_make(0.3f, -0.2f, -4.0f);
    sumi_vec3 ld = sumi_vec3_normalize(sumi_vec3_make(0.1f, 0.05f, 1.0f));
    float lmin, lmax;
    CHECK(sumi_ray_aabb(sumi_ray_make(lo, ld),
                        sumi_aabb_make(sumi_vec3_neg(obb.extents), obb.extents), &lmin, &lmax));
    sumi_vec3 wo = sumi_vec3_add(obb.center, sumi_mat3_mul_vec3(obb.rot, lo));
    sumi_vec3 wd = sumi_mat3_mul_vec3(obb.rot, ld);
    CHECK(sumi_ray_obb(sumi_ray_make(wo, wd), obb, &tmin, &tmax));
    CHECK_NEAR_EPS(tmin, lmin, 1.0e-4f);
    CHECK_NEAR_EPS(tmax, lmax, 1.0e-4f);
}

static void test_closest(void) {
    sumi_vec3 p = sumi_closest_point_segment(sumi_vec3_make(0.5f, 1, 0),
                                             sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 0, 0));
    CHECK_NEAR(p.x, 0.5f);
    CHECK_NEAR(p.y, 0.0f);
    p = sumi_closest_point_segment(sumi_vec3_make(-1, 1, 0),
                                   sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 0, 0));
    CHECK_NEAR(p.x, 0.0f);
    p = sumi_closest_point_segment(sumi_vec3_make(5, 1, 0),
                                   sumi_vec3_make(0, 0, 0), sumi_vec3_make(0, 0, 0));
    CHECK_NEAR(p.x, 0.0f);

    p = sumi_closest_point_aabb(sumi_vec3_make(2, -2, 0.5f),
                                sumi_aabb_make(sumi_vec3_make(-1, -1, -1), sumi_vec3_make(1, 1, 1)));
    CHECK_NEAR(p.x, 1.0f);
    CHECK_NEAR(p.y, -1.0f);
    CHECK_NEAR(p.z, 0.5f);

    sumi_tri tri = sumi_tri_make(sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 0, 0), sumi_vec3_make(0, 1, 0));
    sumi_vec3 bary;
    /* face region */
    p = sumi_closest_point_tri(sumi_vec3_make(0.25f, 0.25f, 1.0f), tri, &bary);
    CHECK_NEAR(p.x, 0.25f);
    CHECK_NEAR(p.y, 0.25f);
    CHECK_NEAR(p.z, 0.0f);
    CHECK_NEAR(bary.x + bary.y + bary.z, 1.0f);
    /* vertex region */
    p = sumi_closest_point_tri(sumi_vec3_make(-1, -1, 1), tri, &bary);
    CHECK_NEAR(p.x, 0.0f);
    CHECK_NEAR(bary.x, 1.0f);
    /* edge region */
    p = sumi_closest_point_tri(sumi_vec3_make(0.5f, -1, 1), tri, &bary);
    CHECK_NEAR(p.x, 0.5f);
    CHECK_NEAR(p.y, 0.0f);
    CHECK_NEAR(bary.z, 0.0f);
    /* random points: barycentrics valid and reconstruct the point */
    for (int i = 0; i < 2000; ++i) {
        sumi_vec3 q = sumi_vec3_make(frand() * 3, frand() * 3, frand() * 3);
        sumi_vec3 cp = sumi_closest_point_tri(q, tri, &bary);
        CHECK(bary.x >= -1.0e-5f && bary.y >= -1.0e-5f && bary.z >= -1.0e-5f);
        CHECK_NEAR_EPS(bary.x + bary.y + bary.z, 1.0f, 1.0e-5f);
        sumi_vec3 recon = sumi_vec3_add(sumi_vec3_add(
            sumi_vec3_scale(tri.a, bary.x), sumi_vec3_scale(tri.b, bary.y)),
            sumi_vec3_scale(tri.c, bary.z));
        CHECK_NEAR_EPS(cp.x, recon.x, 1.0e-5f);
        CHECK_NEAR_EPS(cp.y, recon.y, 1.0e-5f);
        CHECK_NEAR_EPS(cp.z, recon.z, 1.0e-5f);
    }
}

/* ---------------- f64 + rebasing ---------------- */

static void test_f64(void) {
    sumi_dvec3 a = sumi_dvec3_make(1, 2, 3);
    sumi_dvec3 b = sumi_dvec3_make(4, 5, 6);
    CHECK(sumi_dvec3_dot(a, b) == 32.0);
    sumi_dvec3 c = sumi_dvec3_cross(sumi_dvec3_make(1, 0, 0), sumi_dvec3_make(0, 1, 0));
    CHECK(c.z == 1.0);
    sumi_dvec3 n = sumi_dvec3_normalize(sumi_dvec3_make(0, 3, 4));
    CHECK(fabs(n.y - 0.6) < 1.0e-15);

    sumi_dmat4 m = sumi_dmat4_identity();
    m.cols[3] = sumi_dvec4_make(1.0e8, -2.0e8, 3.0e8, 1);
    sumi_dmat4 mi = sumi_dmat4_inverse(m);
    sumi_dmat4 id = sumi_dmat4_mul(m, mi);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double got = i == 0 ? id.cols[j].x : i == 1 ? id.cols[j].y : i == 2 ? id.cols[j].z : id.cols[j].w;
            CHECK(fabs(got - (i == j ? 1.0 : 0.0)) < 1.0e-9);
        }
    CHECK(fabs(sumi_dmat4_determinant(sumi_dmat4_identity()) - 1.0) < 1.0e-15);

    sumi_dquat q = sumi_dquat_from_axis_angle(1.5707963267948966, sumi_dvec3_make(0, 0, 1));
    sumi_dvec3 rv = sumi_dquat_rotate_vec3(q, sumi_dvec3_make(1, 0, 0));
    CHECK(fabs(rv.x) < 1.0e-12);
    CHECK(fabs(rv.y - 1.0) < 1.0e-12);
    sumi_dquat q2 = sumi_dquat_from_mat3(sumi_dquat_to_mat3(q));
    sumi_dvec3 rv2 = sumi_dquat_rotate_vec3(q2, sumi_dvec3_make(1, 0, 0));
    CHECK(fabs(rv2.y - 1.0) < 1.0e-12);
    sumi_dquat qs = sumi_dquat_slerp(sumi_dquat_identity(), q, 1.0);
    CHECK(fabs(sumi_dquat_rotate_vec3(qs, sumi_dvec3_make(1, 0, 0)).y - 1.0) < 1.0e-12);

    /* rebasing at 1e7 meters: exact relative coordinates, no float jitter */
    sumi_dvec3 origin = sumi_dvec3_make(1.0e7, 2.0e7, -1.0e7);
    sumi_dvec3 world = sumi_dvec3_make(1.0e7 + 1.0, 2.0e7 + 2.0, -1.0e7 + 3.0);
    sumi_vec3 rel = sumi_dvec3_to_rel_f32(world, origin);
    CHECK(rel.x == 1.0f);
    CHECK(rel.y == 2.0f);
    CHECK(rel.z == 3.0f);
    /* sub-millimeter deltas survive (float-only math would jitter/zero them) */
    sumi_dvec3 tiny = sumi_dvec3_make(1.0e7 + 0.001, 2.0e7 - 0.002, -1.0e7);
    sumi_vec3 trel = sumi_dvec3_to_rel_f32(tiny, origin);
    CHECK_NEAR_EPS(trel.x, 0.001f, 1.0e-6f);
    CHECK_NEAR_EPS(trel.y, -0.002f, 1.0e-6f);
    CHECK(trel.x != 0.0f);

    sumi_dmat4 wm = sumi_dmat4_identity();
    wm.cols[3] = sumi_dvec4_make(1.0e7 + 5.0, 2.0e7 + 6.0, -1.0e7 + 7.0, 1);
    sumi_mat4 rm = sumi_dmat4_to_rel_mat4(wm, origin);
    CHECK(rm.cols[3].x == 5.0f);
    CHECK(rm.cols[3].y == 6.0f);
    CHECK(rm.cols[3].z == 7.0f);
    CHECK(rm.cols[0].x == 1.0f);
}

int main(void) {
    g_section = "f16"; test_f16();
    g_section = "shared_exp"; test_shared_exp();
    g_section = "norm_pack"; test_norm_pack();
    g_section = "oct"; test_oct();
    g_section = "smallest3"; test_smallest3();
    g_section = "morton"; test_morton();
    g_section = "aabb"; test_aabb();
    g_section = "frustum"; test_frustum();
    g_section = "rays"; test_rays();
    g_section = "closest"; test_closest();
    g_section = "f64"; test_f64();

    if (g_failures == 0) {
        printf("sumi_v2_test: %d checks passed\n", g_checks);
        return 0;
    }
    fprintf(stderr, "sumi_v2_test: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
