/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/*
 * C99 core verification harness. Built twice by CMake:
 *   sumi_c_test        - native SIMD (NEON/SSE) active
 *   sumi_c_scalar_test - SUMI_FORCE_SCALAR=1
 * Both must pass; SIMD results are checked against independent double
 * precision references at max abs error <= 1e-5 (the parity gate).
 *
 * Manual invocation:
 *   cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -Iinclude \
 *      tests/sumi_c_test.c -lm -o /tmp/sumi_c_test
 *   cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -DSUMI_FORCE_SCALAR=1 \
 *      -Iinclude tests/sumi_c_test.c -lm -o /tmp/sumi_c_scalar_test
 */

#include <stdio.h>
#include <math.h>

#include "sumi/sumi_c.h"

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

#define CHECK(expr) check((expr) ? 1 : 0, #expr, __FILE__, __LINE__)

static void check_nearf(float a, float b, float eps, const char* expr, const char* file, int line) {
    ++g_checks;
    if (!(fabsf(a - b) <= eps)) {
        ++g_failures;
        fprintf(stderr, "FAIL [%s] %s:%d: %s (%.9g vs %.9g, diff %.3g > %.3g)\n",
                g_section, file, line, expr, (double)a, (double)b,
                (double)fabsf(a - b), (double)eps);
    }
}

#define CHECK_NEAR(a, b) \
    check_nearf((float)(a), (float)(b), 1.0e-5f, #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_EPS(a, b, eps) \
    check_nearf((float)(a), (float)(b), (eps), #a " ~= " #b, __FILE__, __LINE__)

/* ---------------- deterministic RNG ---------------- */

static uint32_t g_rng = 0x12345678u;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
}
static sumi_vec3 rand_vec3(void) {
    sumi_vec3 v = { frand(), frand(), frand() };
    return v;
}
static sumi_vec3 rand_unit(void) { return sumi_vec3_normalize(rand_vec3()); }
static sumi_mat4 rand_mat4(void) {
    sumi_mat4 m;
    for (int i = 0; i < 4; ++i) {
        m.cols[i].x = frand(); m.cols[i].y = frand();
        m.cols[i].z = frand(); m.cols[i].w = frand();
    }
    return m;
}

/* ---------------- component access helpers ---------------- */

static float vget(sumi_vec4 v, int i) {
    switch (i) { case 0: return v.x; case 1: return v.y; case 2: return v.z; default: return v.w; }
}
static void vset(sumi_vec4* v, int i, float x) {
    switch (i) { case 0: v->x = x; break; case 1: v->y = x; break; case 2: v->z = x; break; default: v->w = x; break; }
}
static float mget(const sumi_mat4* m, int c, int r) { return vget(m->cols[c], r); }
static void mset(sumi_mat4* m, int c, int r, float x) { vset(&m->cols[c], r, x); }

/* ---------------- independent double-precision references ---------------- */

static void ref_mul(const sumi_mat4* a, const sumi_mat4* b, sumi_mat4* out) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k)
                s += (double)mget(a, k, r) * (double)mget(b, c, k);
            mset(out, c, r, (float)s);
        }
}

static void ref_mul_vec(const sumi_mat4* a, const sumi_vec4* v, sumi_vec4* out) {
    for (int r = 0; r < 4; ++r) {
        double s = 0.0;
        for (int k = 0; k < 4; ++k)
            s += (double)mget(a, k, r) * (double)vget(*v, k);
        vset(out, r, (float)s);
    }
}

/* Gauss-Jordan with partial pivoting in double — deliberately NOT the
 * library's cofactor algorithm. */
static void ref_inv(const sumi_mat4* m, sumi_mat4* out) {
    double a[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            a[r][c] = (double)mget(m, c, r);
            a[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    for (int c = 0; c < 4; ++c) {
        int piv = c;
        for (int r = c + 1; r < 4; ++r)
            if (fabs(a[r][c]) > fabs(a[piv][c])) piv = r;
        if (fabs(a[piv][c]) < 1.0e-12) { *out = sumi_mat4_zero(); return; }
        if (piv != c)
            for (int j = 0; j < 8; ++j) { double t = a[c][j]; a[c][j] = a[piv][j]; a[piv][j] = t; }
        double inv = 1.0 / a[c][c];
        for (int j = 0; j < 8; ++j) a[c][j] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == c) continue;
            double f = a[r][c];
            for (int j = 0; j < 8; ++j) a[r][j] -= f * a[c][j];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            mset(out, c, r, (float)a[r][c + 4]);
}

static void expect_identity(const sumi_mat4* m, float eps) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(mget(m, c, r), (c == r) ? 1.0f : 0.0f, eps);
}

static void expect_mat4_eq(const sumi_mat4* a, const sumi_mat4* b, float eps) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(mget(a, c, r), mget(b, c, r), eps);
}

static float ndc_depth(const sumi_mat4* p, float eye_z) {
    sumi_vec4 v = { 0.0f, 0.0f, eye_z, 1.0f };
    sumi_vec4 c = sumi_mat4_mul_vec4(*p, v);
    return c.z / c.w;
}

/* ---------------- test sections ---------------- */

static void test_scalar_and_vec(void) {
    CHECK_NEAR(sumi_radians(180.0f), SUMI_C_PI);
    CHECK_NEAR(sumi_degrees(SUMI_C_PI), 180.0f);
    CHECK_NEAR(sumi_clampf(2.0f, 0.0f, 1.0f), 1.0f);
    CHECK_NEAR(sumi_mixf(0.0f, 10.0f, 0.25f), 2.5f);
    CHECK_NEAR(sumi_smoothstepf(0.0f, 1.0f, 0.5f), 0.5f);
    CHECK_NEAR(sumi_fractf(3.25f), 0.25f);
    CHECK_NEAR(sumi_modf(-1.0f, 3.0f), 2.0f);
    CHECK_NEAR(sumi_fmaf(2.0f, 3.0f, 4.0f), 10.0f);
    CHECK_NEAR(sumi_signf(-5.0f), -1.0f);

    sumi_vec3 a = { 1.0f, 0.0f, 0.0f }, b = { 0.0f, 1.0f, 0.0f };
    sumi_vec3 c = sumi_vec3_cross(a, b);
    CHECK_NEAR(c.z, 1.0f);
    CHECK_NEAR(sumi_vec3_dot(a, b), 0.0f);
    sumi_vec3 n = sumi_vec3_normalize((sumi_vec3){ 0.0f, 3.0f, 4.0f });
    CHECK_NEAR(n.y, 0.6f);
    CHECK_NEAR(n.z, 0.8f);
    CHECK_NEAR(sumi_vec3_length(sumi_vec3_normalize((sumi_vec3){ 0.0f, 0.0f, 0.0f })), 0.0f);
    sumi_vec3 rf = sumi_vec3_reflect((sumi_vec3){ 1.0f, -1.0f, 0.0f }, b);
    CHECK_NEAR(rf.y, 1.0f);
    sumi_vec3 rr = sumi_vec3_refract((sumi_vec3){ 0.0f, -1.0f, 0.0f }, b, 1.0f);
    CHECK_NEAR(rr.y, -1.0f);
    sumi_vec3 ff = sumi_vec3_faceforward(b, (sumi_vec3){ 0.0f, -1.0f, 0.0f }, b);
    CHECK_NEAR(ff.y, 1.0f);

    sumi_vec4 v4 = { 1.0f, 2.0f, 3.0f, 4.0f };
    sumi_vec4 w4 = { 2.0f, 0.5f, -1.0f, 4.0f };
    sumi_vec4 p4 = sumi_vec4_mul(v4, w4);
    CHECK_NEAR(p4.x, 2.0f); CHECK_NEAR(p4.y, 1.0f); CHECK_NEAR(p4.z, -3.0f); CHECK_NEAR(p4.w, 16.0f);
    CHECK_NEAR(sumi_vec4_dot(v4, w4), 2.0f + 1.0f - 3.0f + 16.0f);

    CHECK(sumi_bvec3_all(sumi_vec3_less((sumi_vec3){ 1, 2, 3 }, (sumi_vec3){ 2, 3, 4 })));
    CHECK(sumi_bvec2_any(sumi_vec2_not_equal((sumi_vec2){ 1, 2 }, (sumi_vec2){ 1, 3 })));

    sumi_ivec3 iv = sumi_ivec3_from_vec3((sumi_vec3){ 1.9f, -1.9f, 0.5f });
    CHECK(iv.x == 1 && iv.y == -1 && iv.z == 0);
    sumi_ivec3 is = sumi_ivec3_scale(iv, 3);
    CHECK(is.x == 3 && is.y == -3);
    sumi_uvec2 uv = sumi_uvec2_from_vec2((sumi_vec2){ 2.5f, 7.0f });
    CHECK(uv.x == 2u && uv.y == 7u);
    CHECK(sumi_ivec2_clamp((sumi_ivec2){ -1, 9 }, 0, 4).x == 0);
    CHECK(sumi_uvec2_max((sumi_uvec2){ 1u, 9u }, (sumi_uvec2){ 4u, 2u }).y == 9u);
}

static void test_mat23(void) {
    sumi_mat2 m2 = sumi_mat2_from_cols((sumi_vec2){ 4.0f, 7.0f }, (sumi_vec2){ 2.0f, 6.0f });
    CHECK_NEAR(sumi_mat2_determinant(m2), 10.0f);
    sumi_mat2 id2 = sumi_mat2_mul(m2, sumi_mat2_inverse(m2));
    CHECK_NEAR(id2.cols[0].x, 1.0f); CHECK_NEAR(id2.cols[1].y, 1.0f);
    CHECK_NEAR(id2.cols[0].y, 0.0f); CHECK_NEAR(id2.cols[1].x, 0.0f);

    sumi_mat3 m3 = sumi_mat3_from_cols(
        (sumi_vec3){ 2, 0, 0 }, (sumi_vec3){ 0, 3, 0 }, (sumi_vec3){ 0, 0, 4 });
    CHECK_NEAR(sumi_mat3_determinant(m3), 24.0f);
    sumi_vec3 v = sumi_mat3_mul_vec3(sumi_mat3_mul(m3, sumi_mat3_inverse(m3)),
                                    (sumi_vec3){ 1, 2, 3 });
    CHECK_NEAR(v.x, 1.0f); CHECK_NEAR(v.y, 2.0f); CHECK_NEAR(v.z, 3.0f);
}

static void test_mat4_simd_parity(void) {
    /* multiply + transform vs double reference: the SIMD-vs-scalar parity gate */
    for (int it = 0; it < 500; ++it) {
        sumi_mat4 a = rand_mat4(), b = rand_mat4();
        sumi_mat4 got = sumi_mat4_mul(a, b);
        sumi_mat4 ref; ref_mul(&a, &b, &ref);
        expect_mat4_eq(&got, &ref, 1.0e-5f);

        sumi_vec4 v = { frand(), frand(), frand(), frand() };
        sumi_vec4 gv = sumi_mat4_mul_vec4(a, v);
        sumi_vec4 rv; ref_mul_vec(&a, &v, &rv);
        for (int i = 0; i < 4; ++i) CHECK_NEAR(vget(gv, i), vget(rv, i));
    }

    /* transpose: elementwise + involution */
    for (int it = 0; it < 100; ++it) {
        sumi_mat4 m = rand_mat4();
        sumi_mat4 t = sumi_mat4_transpose(m);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                CHECK_NEAR(mget(&t, c, r), mget(&m, r, c));
        sumi_mat4 tt = sumi_mat4_transpose(t);
        expect_mat4_eq(&tt, &m, 0.0f);
    }

    /* inverse vs Gauss-Jordan reference + roundtrip */
    for (int it = 0; it < 500; ++it) {
        sumi_mat4 m = rand_mat4();
        /* strong diagonal dominance keeps the float-vs-double comparison
         * inside the 1e-5 absolute parity gate */
        m.cols[0].x += 4.0f; m.cols[1].y += 4.0f; m.cols[2].z += 4.0f; m.cols[3].w += 4.0f;
        sumi_mat4 got = sumi_mat4_inverse(m);
        sumi_mat4 ref; ref_inv(&m, &ref);
        expect_mat4_eq(&got, &ref, 1.0e-5f);
        sumi_mat4 id = sumi_mat4_mul(m, got);
        expect_identity(&id, 1.0e-5f);
    }

    /* extreme uniform scales stay invertible (scale-aware singularity test) */
    {
        sumi_mat4 tiny = sumi_mat4_identity();
        tiny.cols[0].x = 1.0e-3f; tiny.cols[1].y = 1.0e-3f; tiny.cols[2].z = 1.0e-3f;
        sumi_mat4 id = sumi_mat4_mul(tiny, sumi_mat4_inverse(tiny));
        expect_identity(&id, 1.0e-5f);
        sumi_mat4 big = sumi_mat4_identity();
        big.cols[0].x = 1.0e3f; big.cols[1].y = 1.0e3f; big.cols[2].z = 1.0e3f;
        id = sumi_mat4_mul(big, sumi_mat4_inverse(big));
        expect_identity(&id, 1.0e-4f);
    }

    /* singular -> zero matrix */
    {
        sumi_mat4 s = rand_mat4();
        s.cols[1] = s.cols[0];
        sumi_mat4 inv = sumi_mat4_inverse(s);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                CHECK_NEAR(mget(&inv, c, r), 0.0f);
    }
}

static void test_fast_inverses(void) {
    for (int it = 0; it < 100; ++it) {
        sumi_vec3 eye = { frand() * 10.0f, frand() * 10.0f, frand() * 10.0f };
        sumi_vec3 center = { frand() * 10.0f, frand() * 10.0f, frand() * 10.0f };
        sumi_vec3 up = { 0.0f, 1.0f, 0.0f };
        sumi_vec3 f = sumi_vec3_normalize(sumi_vec3_sub(center, eye));
        if (fabsf(sumi_vec3_dot(f, up)) > 0.99f) continue;
        sumi_mat4 view = sumi_mat4_look_at_rh(eye, center, up);
        sumi_mat4 ir = sumi_mat4_inverse_rigid(view);
        sumi_mat4 id = sumi_mat4_mul(view, ir);
        expect_identity(&id, 1.0e-5f);
        sumi_mat4 ig = sumi_mat4_inverse(view);
        expect_mat4_eq(&ir, &ig, 2.0e-5f);
    }
    for (int it = 0; it < 100; ++it) {
        sumi_mat4 shear = sumi_mat4_identity();
        shear.cols[1].x = frand();
        shear.cols[2].x = frand();
        sumi_vec3 t = { frand() * 10.0f, frand() * 10.0f, frand() * 10.0f };
        sumi_quat r = sumi_quat_from_axis_angle(frand() * 3.0f, rand_unit());
        sumi_vec3 sc = { 0.5f + fabsf(frand()), 0.5f + fabsf(frand()), 0.5f + fabsf(frand()) };
        sumi_mat4 m = sumi_mat4_mul(sumi_mat4_from_trs(t, r, sc), shear);
        sumi_mat4 ia = sumi_mat4_inverse_affine(m);
        sumi_mat4 id = sumi_mat4_mul(m, ia);
        expect_identity(&id, 1.0e-5f);
        sumi_mat4 ig = sumi_mat4_inverse(m);
        expect_mat4_eq(&ia, &ig, 1.0e-5f);
    }
}

static void test_trs(void) {
    for (int it = 0; it < 200; ++it) {
        sumi_vec3 t = { frand() * 50.0f, frand() * 50.0f, frand() * 50.0f };
        sumi_quat r = sumi_quat_from_axis_angle(frand() * 6.0f, rand_unit());
        sumi_vec3 s = { 0.25f + fabsf(frand()) * 3.0f, 0.25f + fabsf(frand()) * 3.0f, 0.25f + fabsf(frand()) * 3.0f };
        sumi_mat4 m = sumi_mat4_from_trs(t, r, s);
        sumi_vec3 t2, s2; sumi_quat r2;
        CHECK(sumi_mat4_decompose_trs(m, &t2, &r2, &s2));
        CHECK_NEAR(t2.x, t.x); CHECK_NEAR(t2.y, t.y); CHECK_NEAR(t2.z, t.z);
        CHECK_NEAR(s2.x, s.x); CHECK_NEAR(s2.y, s.y); CHECK_NEAR(s2.z, s.z);
        /* rotation parity: same action on basis vectors (q and -q are equal rotations) */
        for (int b = 0; b < 3; ++b) {
            sumi_vec3 e = (b == 0) ? (sumi_vec3){ 1, 0, 0 } : ((b == 1) ? (sumi_vec3){ 0, 1, 0 } : (sumi_vec3){ 0, 0, 1 });
            sumi_vec3 va = sumi_quat_rotate_vec3(r, e);
            sumi_vec3 vb = sumi_quat_rotate_vec3(r2, e);
            CHECK_NEAR(va.x, vb.x); CHECK_NEAR(va.y, vb.y); CHECK_NEAR(va.z, vb.z);
        }
        /* recompose parity gate */
        sumi_mat4 m2 = sumi_mat4_from_trs(t2, r2, s2);
        expect_mat4_eq(&m2, &m, 1.0e-5f);
    }
    /* mirrored transform: negative determinant flips one scale sign */
    {
        sumi_mat4 m = sumi_mat4_from_trs((sumi_vec3){ 1, 2, 3 }, sumi_quat_identity(),
                                         (sumi_vec3){ -2.0f, 3.0f, 4.0f });
        sumi_vec3 t, s; sumi_quat r;
        CHECK(sumi_mat4_decompose_trs(m, &t, &r, &s));
        CHECK_NEAR(s.x, -2.0f);
        sumi_mat4 m2 = sumi_mat4_from_trs(t, r, s);
        expect_mat4_eq(&m2, &m, 1.0e-5f);
    }
    /* degenerate scale reports failure */
    {
        sumi_mat4 m = sumi_mat4_identity();
        m.cols[0] = sumi_vec4_splat(0.0f);
        sumi_vec3 t, s; sumi_quat r;
        CHECK(!sumi_mat4_decompose_trs(m, &t, &r, &s));
    }
}

static void test_onb(void) {
    for (int it = 0; it < 200; ++it) {
        sumi_vec3 n = (it == 0) ? (sumi_vec3){ 0, 0, 1 }
                    : ((it == 1) ? (sumi_vec3){ 0, 0, -1 } : rand_unit());
        sumi_vec3 t, b;
        sumi_onb_duff(n, &t, &b);
        CHECK_NEAR(sumi_vec3_length(t), 1.0f);
        CHECK_NEAR(sumi_vec3_length(b), 1.0f);
        CHECK_NEAR(sumi_vec3_dot(t, n), 0.0f);
        CHECK_NEAR(sumi_vec3_dot(b, n), 0.0f);
        CHECK_NEAR(sumi_vec3_dot(t, b), 0.0f);
        sumi_vec3 cr = sumi_vec3_cross(t, b);
        CHECK_NEAR(cr.x, n.x); CHECK_NEAR(cr.y, n.y); CHECK_NEAR(cr.z, n.z);
    }
}

static void test_projections(void) {
    float fovy = sumi_radians(60.0f), aspect = 1.5f, n = 0.1f, f = 100.0f;

    sumi_mat4 pno = sumi_mat4_perspective_rh_no(fovy, aspect, n, f);
    CHECK_NEAR(ndc_depth(&pno, -n), -1.0f);
    CHECK_NEAR(ndc_depth(&pno, -f), 1.0f);
    sumi_mat4 pzo = sumi_mat4_perspective_rh_zo(fovy, aspect, n, f);
    CHECK_NEAR(ndc_depth(&pzo, -n), 0.0f);
    CHECK_NEAR(ndc_depth(&pzo, -f), 1.0f);

    /* Reverse-Z parity gate: near -> 1, far -> 0 */
    sumi_mat4 prz = sumi_mat4_perspective_rh_rev_z(fovy, aspect, n, f);
    CHECK_NEAR(ndc_depth(&prz, -n), 1.0f);
    CHECK_NEAR(ndc_depth(&prz, -f), 0.0f);
    sumi_mat4 pinf = sumi_mat4_perspective_rh_rev_z_inf(fovy, aspect, n);
    CHECK_NEAR(ndc_depth(&pinf, -n), 1.0f);
    CHECK_NEAR_EPS(ndc_depth(&pinf, -1.0e6f), 0.0f, 1.0e-5f); /* infinite far -> 0 */
    /* finite reverse-Z converges to the infinite form as far -> inf */
    sumi_mat4 pbig = sumi_mat4_perspective_rh_rev_z(fovy, aspect, n, 1.0e7f);
    CHECK_NEAR_EPS(ndc_depth(&pbig, -123.0f), ndc_depth(&pinf, -123.0f), 1.0e-5f);

    sumi_mat4 ono = sumi_mat4_ortho_rh_no(-2, 4, -1, 3, n, f);
    sumi_vec4 c = sumi_mat4_mul_vec4(ono, (sumi_vec4){ 4, 3, -n, 1 });
    CHECK_NEAR(c.x, 1.0f); CHECK_NEAR(c.y, 1.0f); CHECK_NEAR(c.z, -1.0f);
    c = sumi_mat4_mul_vec4(ono, (sumi_vec4){ -2, -1, -f, 1 });
    CHECK_NEAR(c.x, -1.0f); CHECK_NEAR(c.y, -1.0f); CHECK_NEAR(c.z, 1.0f);
    sumi_mat4 ozo = sumi_mat4_ortho_rh_zo(-2, 4, -1, 3, n, f);
    c = sumi_mat4_mul_vec4(ozo, (sumi_vec4){ 4, 3, -n, 1 });
    CHECK_NEAR(c.z, 0.0f);
    c = sumi_mat4_mul_vec4(ozo, (sumi_vec4){ -2, -1, -f, 1 });
    CHECK_NEAR(c.z, 1.0f);

    sumi_vec3 eye = { 3, 4, 5 }, center = { -1, 0.5f, 2 }, up = { 0, 1, 0 };
    sumi_mat4 view = sumi_mat4_look_at_rh(eye, center, up);
    sumi_vec4 e = sumi_mat4_mul_vec4(view, (sumi_vec4){ eye.x, eye.y, eye.z, 1 });
    CHECK_NEAR(e.x, 0.0f); CHECK_NEAR(e.y, 0.0f); CHECK_NEAR(e.z, 0.0f);
    sumi_vec3 fwd = sumi_vec3_normalize(sumi_vec3_sub(center, eye));
    sumi_vec4 f4 = sumi_mat4_mul_vec4(view, (sumi_vec4){ eye.x + fwd.x, eye.y + fwd.y, eye.z + fwd.z, 1 });
    CHECK_NEAR(f4.x, 0.0f); CHECK_NEAR(f4.y, 0.0f); CHECK_NEAR(f4.z, -1.0f);
    sumi_mat4 lh = sumi_mat4_look_at_lh(eye, center, up);
    sumi_vec4 f5 = sumi_mat4_mul_vec4(lh, (sumi_vec4){ eye.x + fwd.x, eye.y + fwd.y, eye.z + fwd.z, 1 });
    CHECK_NEAR(f5.z, 1.0f);
}

static void test_quat(void) {
    /* storage order: xyzw */
    sumi_quat q = sumi_quat_xyzw(0.25f, -0.25f, 0.75f, 0.5f);
    CHECK_NEAR(q.x, 0.25f); CHECK_NEAR(q.w, 0.5f);
    sumi_quat qw = sumi_quat_wxyz(0.5f, 0.25f, -0.25f, 0.75f);
    CHECK_NEAR(qw.x, q.x); CHECK_NEAR(qw.y, q.y); CHECK_NEAR(qw.z, q.z); CHECK_NEAR(qw.w, q.w);

    sumi_vec3 zaxis = { 0, 0, 1 };
    sumi_quat q90 = sumi_quat_from_axis_angle(sumi_radians(90.0f), zaxis);
    sumi_vec3 rv = sumi_quat_rotate_vec3(q90, (sumi_vec3){ 1, 0, 0 });
    CHECK_NEAR(rv.x, 0.0f); CHECK_NEAR(rv.y, 1.0f); CHECK_NEAR(rv.z, 0.0f);
    sumi_quat q180 = sumi_quat_mul(q90, q90);
    rv = sumi_quat_rotate_vec3(q180, (sumi_vec3){ 1, 0, 0 });
    CHECK_NEAR(rv.x, -1.0f); CHECK_NEAR(rv.y, 0.0f);

    /* from_mat3 / to_mat3 roundtrip on random rotations (parity gate) */
    for (int it = 0; it < 300; ++it) {
        sumi_quat r = sumi_quat_from_axis_angle(frand() * 6.28f, rand_unit());
        sumi_mat3 m = sumi_quat_to_mat3(r);
        sumi_quat r2 = sumi_quat_from_mat3(m);
        for (int b = 0; b < 3; ++b) {
            sumi_vec3 e = (b == 0) ? (sumi_vec3){ 1, 0, 0 } : ((b == 1) ? (sumi_vec3){ 0, 1, 0 } : (sumi_vec3){ 0, 0, 1 });
            sumi_vec3 va = sumi_quat_rotate_vec3(r, e);
            sumi_vec3 vb = sumi_quat_rotate_vec3(r2, e);
            CHECK_NEAR(va.x, vb.x); CHECK_NEAR(va.y, vb.y); CHECK_NEAR(va.z, vb.z);
        }
        sumi_mat4 m4 = sumi_quat_to_mat4(r);
        sumi_vec4 v4 = sumi_mat4_mul_vec4(m4, (sumi_vec4){ 1, 2, 3, 1 });
        sumi_vec3 v3 = sumi_quat_rotate_vec3(r, (sumi_vec3){ 1, 2, 3 });
        CHECK_NEAR(v4.x, v3.x); CHECK_NEAR(v4.y, v3.y); CHECK_NEAR(v4.z, v3.z);
    }
    /* from_mat3 near 180 degrees (trace <= 0 branches) */
    {
        sumi_quat r = sumi_quat_from_axis_angle(3.14159265f, (sumi_vec3){ 1, 0, 0 });
        sumi_quat r2 = sumi_quat_from_mat3(sumi_quat_to_mat3(r));
        sumi_vec3 va = sumi_quat_rotate_vec3(r, (sumi_vec3){ 0, 1, 0 });
        sumi_vec3 vb = sumi_quat_rotate_vec3(r2, (sumi_vec3){ 0, 1, 0 });
        CHECK_NEAR(va.y, vb.y); CHECK_NEAR(va.z, vb.z);
    }

    /* from_to: random pairs, parallel, antiparallel (parity gate) */
    for (int it = 0; it < 300; ++it) {
        sumi_vec3 a = rand_unit(), b = rand_unit();
        sumi_quat r = sumi_quat_from_to(a, b);
        sumi_vec3 got = sumi_quat_rotate_vec3(r, a);
        CHECK_NEAR(got.x, b.x); CHECK_NEAR(got.y, b.y); CHECK_NEAR(got.z, b.z);
    }
    {
        sumi_vec3 a = sumi_vec3_normalize((sumi_vec3){ 1, 2, 3 });
        sumi_vec3 b = sumi_vec3_neg(a);
        sumi_quat r = sumi_quat_from_to(a, b);
        sumi_vec3 got = sumi_quat_rotate_vec3(r, a);
        CHECK_NEAR(got.x, b.x); CHECK_NEAR(got.y, b.y); CHECK_NEAR(got.z, b.z);
        sumi_quat id = sumi_quat_from_to(a, a);
        CHECK_NEAR(id.w, 1.0f);
        /* antiparallel along each principal axis */
        sumi_vec3 ax[3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
        for (int i = 0; i < 3; ++i) {
            sumi_quat rr = sumi_quat_from_to(ax[i], sumi_vec3_neg(ax[i]));
            sumi_vec3 g2 = sumi_quat_rotate_vec3(rr, ax[i]);
            CHECK_NEAR(g2.x, -ax[i].x); CHECK_NEAR(g2.y, -ax[i].y); CHECK_NEAR(g2.z, -ax[i].z);
        }
    }

    /* look_rotation maps +Z to forward */
    for (int it = 0; it < 100; ++it) {
        sumi_vec3 fwd = rand_unit();
        sumi_quat r = sumi_quat_look_rotation(fwd, (sumi_vec3){ 0, 1, 0 });
        sumi_vec3 got = sumi_quat_rotate_vec3(r, (sumi_vec3){ 0, 0, 1 });
        CHECK_NEAR(got.x, fwd.x); CHECK_NEAR(got.y, fwd.y); CHECK_NEAR(got.z, fwd.z);
    }
    {
        /* forward parallel to up hint: must not produce NaN */
        sumi_quat r = sumi_quat_look_rotation((sumi_vec3){ 0, 1, 0 }, (sumi_vec3){ 0, 1, 0 });
        sumi_vec3 got = sumi_quat_rotate_vec3(r, (sumi_vec3){ 0, 0, 1 });
        CHECK_NEAR(got.y, 1.0f);
    }

    /* nlerp / slerp endpoints and midpoint */
    {
        sumi_quat a = sumi_quat_identity();
        sumi_quat b = sumi_quat_from_axis_angle(sumi_radians(90.0f), zaxis);
        sumi_vec3 va = sumi_quat_rotate_vec3(sumi_quat_slerp(a, b, 0.0f), (sumi_vec3){ 1, 0, 0 });
        CHECK_NEAR(va.x, 1.0f);
        sumi_vec3 vb = sumi_quat_rotate_vec3(sumi_quat_slerp(a, b, 1.0f), (sumi_vec3){ 1, 0, 0 });
        CHECK_NEAR(vb.y, 1.0f);
        sumi_vec3 vm = sumi_quat_rotate_vec3(sumi_quat_slerp(a, b, 0.5f), (sumi_vec3){ 1, 0, 0 });
        CHECK_NEAR(vm.x, 0.70710678f); CHECK_NEAR(vm.y, 0.70710678f);
        sumi_vec3 vn = sumi_quat_rotate_vec3(sumi_quat_nlerp(a, b, 1.0f), (sumi_vec3){ 1, 0, 0 });
        CHECK_NEAR(vn.y, 1.0f);
        /* shortest path: slerp to -b takes the short way */
        sumi_vec3 vs = sumi_quat_rotate_vec3(sumi_quat_slerp(a, sumi_quat_scale(b, -1.0f), 0.5f),
                                             (sumi_vec3){ 1, 0, 0 });
        CHECK_NEAR(vs.x, 0.70710678f); CHECK_NEAR(vs.y, 0.70710678f);
    }

    /* swing_twist: recomposition and twist-axis alignment (parity gate) */
    for (int it = 0; it < 200; ++it) {
        sumi_quat q = sumi_quat_from_axis_angle(frand() * 6.0f, rand_unit());
        sumi_vec3 axis = rand_unit();
        sumi_quat swing, twist;
        sumi_quat_swing_twist(q, axis, &swing, &twist);
        sumi_quat recomp = sumi_quat_mul(swing, twist);
        for (int b = 0; b < 3; ++b) {
            sumi_vec3 e = (b == 0) ? (sumi_vec3){ 1, 0, 0 } : ((b == 1) ? (sumi_vec3){ 0, 1, 0 } : (sumi_vec3){ 0, 0, 1 });
            sumi_vec3 va = sumi_quat_rotate_vec3(q, e);
            sumi_vec3 vb = sumi_quat_rotate_vec3(recomp, e);
            CHECK_NEAR(va.x, vb.x); CHECK_NEAR(va.y, vb.y); CHECK_NEAR(va.z, vb.z);
        }
        /* twist rotates about the given axis: its vector part is parallel to axis */
        sumi_vec3 tv = { twist.x, twist.y, twist.z };
        sumi_vec3 cr = sumi_vec3_cross(tv, axis);
        CHECK_NEAR(sumi_vec3_length(cr), 0.0f);
    }

    /* conjugate / inverse / normalize */
    {
        sumi_quat r = sumi_quat_from_axis_angle(0.7f, rand_unit());
        sumi_quat ri = sumi_quat_inverse(r);
        sumi_quat id = sumi_quat_mul(r, ri);
        CHECK_NEAR(id.w, 1.0f); CHECK_NEAR(id.x, 0.0f);
        CHECK_NEAR(sumi_quat_length(sumi_quat_normalize(sumi_quat_scale(r, 5.0f))), 1.0f);
    }
}

static void test_dquat(void) {
    for (int it = 0; it < 200; ++it) {
        sumi_quat r = sumi_quat_from_axis_angle(frand() * 6.0f, rand_unit());
        sumi_vec3 t = { frand() * 20.0f, frand() * 20.0f, frand() * 20.0f };
        sumi_dualquat d = sumi_dualquat_from_rt(r, t);
        sumi_vec3 p = { frand() * 5.0f, frand() * 5.0f, frand() * 5.0f };
        sumi_vec3 expect = sumi_vec3_add(sumi_quat_rotate_vec3(r, p), t);
        sumi_vec3 got = sumi_dualquat_transform_point(d, p);
        CHECK_NEAR(got.x, expect.x); CHECK_NEAR(got.y, expect.y); CHECK_NEAR(got.z, expect.z);
        sumi_vec3 gv = sumi_dualquat_transform_vector(d, p);
        sumi_vec3 ev = sumi_quat_rotate_vec3(r, p);
        CHECK_NEAR(gv.x, ev.x); CHECK_NEAR(gv.y, ev.y); CHECK_NEAR(gv.z, ev.z);
        /* normalize preserves the transform of a valid unit DQ */
        sumi_dualquat dn = sumi_dualquat_normalize(d);
        sumi_vec3 gn = sumi_dualquat_transform_point(dn, p);
        CHECK_NEAR(gn.x, expect.x); CHECK_NEAR(gn.y, expect.y); CHECK_NEAR(gn.z, expect.z);
    }
    {
        sumi_dualquat id = sumi_dualquat_identity();
        sumi_vec3 p = { 1, 2, 3 };
        sumi_vec3 got = sumi_dualquat_transform_point(id, p);
        CHECK_NEAR(got.x, 1.0f); CHECK_NEAR(got.y, 2.0f); CHECK_NEAR(got.z, 3.0f);
    }
}

int main(void) {
#if SUMI_SIMD_NEON
    printf("sumi_c_test: SIMD path = NEON\n");
#elif SUMI_SIMD_SSE
    printf("sumi_c_test: SIMD path = SSE2\n");
#else
    printf("sumi_c_test: SIMD path = scalar (SUMI_FORCE_SCALAR=%d)\n", SUMI_FORCE_SCALAR);
#endif

    g_section = "scalar_vec"; test_scalar_and_vec();
    g_section = "mat23"; test_mat23();
    g_section = "mat4_parity"; test_mat4_simd_parity();
    g_section = "fast_inv"; test_fast_inverses();
    g_section = "trs"; test_trs();
    g_section = "onb"; test_onb();
    g_section = "proj"; test_projections();
    g_section = "quat"; test_quat();
    g_section = "dquat"; test_dquat();

    if (g_failures == 0) {
        printf("sumi_c_test: %d checks passed\n", g_checks);
        return 0;
    }
    fprintf(stderr, "sumi_c_test: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
