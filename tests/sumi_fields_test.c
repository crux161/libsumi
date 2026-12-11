/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/*
 * Commit-3 verification for sumi_fields.h under strict C99:
 *  - analytic Perlin derivatives vs central differences (eps 1e-3, tol 1e-3)
 *  - curl divergence < 1e-4 (float API) and < 1e-5 (double path, fine steps)
 *  - tileable Worley/Perlin seamless wrap (<= 1e-5)
 *  - limited tricubic: constant/linear exactness, L2 win vs trilinear,
 *    no overshoot outside the 2x2x2 cell on a 0/1 step
 *  - determinism (bit-identical repeats), no NaNs at (1e6, -1e6, 5e5)
 *  - QMC known values, hash quality at large coordinates
 */

#include <stdio.h>
#include <math.h>

#include "sumi/sumi_fields.h"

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
        fprintf(stderr, "FAIL [%s] %s:%d: %s (%.9g vs %.9g, eps %.3g)\n",
                g_section, file, line, expr, (double)a, (double)b, (double)eps);
    }
}
#define CHECK(expr) check((expr) ? 1 : 0, #expr, __FILE__, __LINE__)
#define CHECK_NEAR(a, b) check_nearf((float)(a), (float)(b), 1.0e-5f, #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_EPS(a, b, eps) check_nearf((float)(a), (float)(b), (eps), #a " ~= " #b, __FILE__, __LINE__)

static uint32_t g_rng = 0x2545F491u;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
}
static uint32_t rand_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

/* ---------------- hashes ---------------- */

static void test_hashes(void) {
    /* PCG known-answer: hash_u32 must be a bijection-ish avalanche; spot values */
    CHECK(sumi_hash_u32(0) != sumi_hash_u32(1));
    CHECK(sumi_hash_u32(1000000) != sumi_hash_u32(1000001));
    /* range + determinism over large coordinates */
    for (int i = 0; i < 2000; ++i) {
        float x = (float)(1000000 + (int)(rand_u32() % 100000u));
        float y = (float)(-1000000 - (int)(rand_u32() % 100000u));
        sumi_vec2 p = sumi_vec2_make(x, y);
        float h = sumi_hash_vec2(p, 7u);
        CHECK(h >= 0.0f && h < 1.0f);
        CHECK(h == sumi_hash_vec2(p, 7u));
        CHECK(!isnan(h));
    }
    /* adjacent large integer lattice points must differ (no float drift) */
    CHECK(sumi_hash_vec2(sumi_vec2_make(1000000, 0), 0) != sumi_hash_vec2(sumi_vec2_make(1000001, 0), 0));
    CHECK(sumi_hash_vec2(sumi_vec2_make(0, 1000000), 0) != sumi_hash_vec2(sumi_vec2_make(0, 1000001), 0));
    /* seeds decorrelate */
    CHECK(sumi_hash_vec2(sumi_vec2_make(3, 7), 0) != sumi_hash_vec2(sumi_vec2_make(3, 7), 1));
    /* distribution sanity */
    double sum = 0.0;
    for (int i = 0; i < 4096; ++i) {
        sumi_uvec2 u = { rand_u32(), rand_u32() };
        sum += (double)(sumi_hash_uvec2(u) >> 8) / 16777216.0;
    }
    CHECK(sum / 4096.0 > 0.45 && sum / 4096.0 < 0.55);
    /* 3D/4D hashes deterministic and seed-sensitive */
    sumi_vec3 p3 = sumi_vec3_make(1e6f, -1e6f, 5e5f);
    CHECK(sumi_hash_vec3(p3, 3) == sumi_hash_vec3(p3, 3));
    CHECK(sumi_hash_vec3(p3, 3) != sumi_hash_vec3(p3, 4));
    sumi_vec4 p4 = sumi_vec4_make(1e6f, -1e6f, 5e5f, 2e6f);
    CHECK(sumi_hash_vec4(p4, 3) == sumi_hash_vec4(p4, 3));
    CHECK(sumi_hash_f32(123.456f, 9) == sumi_hash_f32(123.456f, 9));
}

/* ---------------- Perlin derivatives vs finite differences ---------------- */

static void test_perlin_derivs(void) {
    const float eps = 1.0e-3f;
    for (int i = 0; i < 500; ++i) {
        sumi_vec2 p = sumi_vec2_make(frand() * 8.0f, frand() * 8.0f);
        sumi_vec3 d = sumi_perlin2_deriv(p, 42u);
        float fdx = (sumi_perlin2(sumi_vec2_make(p.x + eps, p.y), 42u)
                   - sumi_perlin2(sumi_vec2_make(p.x - eps, p.y), 42u)) / (2.0f * eps);
        float fdy = (sumi_perlin2(sumi_vec2_make(p.x, p.y + eps), 42u)
                   - sumi_perlin2(sumi_vec2_make(p.x, p.y - eps), 42u)) / (2.0f * eps);
        CHECK_NEAR_EPS(d.y, fdx, 1.0e-3f);
        CHECK_NEAR_EPS(d.z, fdy, 1.0e-3f);
        CHECK(!isnan(d.x));
    }
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 p = sumi_vec3_make(frand() * 8.0f, frand() * 8.0f, frand() * 8.0f);
        sumi_vec4 d = sumi_perlin3_deriv(p, 42u);
        float fdx = (sumi_perlin3(sumi_vec3_make(p.x + eps, p.y, p.z), 42u)
                   - sumi_perlin3(sumi_vec3_make(p.x - eps, p.y, p.z), 42u)) / (2.0f * eps);
        float fdy = (sumi_perlin3(sumi_vec3_make(p.x, p.y + eps, p.z), 42u)
                   - sumi_perlin3(sumi_vec3_make(p.x, p.y - eps, p.z), 42u)) / (2.0f * eps);
        float fdz = (sumi_perlin3(sumi_vec3_make(p.x, p.y, p.z + eps), 42u)
                   - sumi_perlin3(sumi_vec3_make(p.x, p.y, p.z - eps), 42u)) / (2.0f * eps);
        CHECK_NEAR_EPS(d.y, fdx, 1.0e-3f);
        CHECK_NEAR_EPS(d.z, fdy, 1.0e-3f);
        CHECK_NEAR_EPS(d.w, fdz, 1.0e-3f);
    }
    /* gradient noise is zero at integer lattice points (all corner offsets 0) */
    CHECK_NEAR(sumi_perlin2(sumi_vec2_make(3, 7), 5), 0.0f);
    CHECK_NEAR(sumi_perlin3(sumi_vec3_make(3, 7, 2), 5), 0.0f);
    /* perlin4 finite and deterministic */
    sumi_vec4 p4 = sumi_vec4_make(0.3f, 1.7f, -2.2f, 4.9f);
    CHECK(sumi_perlin4(p4, 11) == sumi_perlin4(p4, 11));
    CHECK(!isnan(sumi_perlin4(p4, 11)));
    /* simplex finite, deterministic, roughly bounded */
    for (int i = 0; i < 500; ++i) {
        sumi_vec2 q2 = sumi_vec2_make(frand() * 10.0f, frand() * 10.0f);
        sumi_vec3 q3 = sumi_vec3_make(frand() * 10.0f, frand() * 10.0f, frand() * 10.0f);
        float s2 = sumi_simplex2(q2, 3);
        float s3 = sumi_simplex3(q3, 3);
        CHECK(s2 == sumi_simplex2(q2, 3));
        CHECK(s3 == sumi_simplex3(q3, 3));
        CHECK(!isnan(s2) && !isnan(s3));
        CHECK(s2 > -1.5f && s2 < 1.5f);
        CHECK(s3 > -1.5f && s3 < 1.5f);
    }
}

/* ---------------- curl divergence ---------------- */

static void test_curl(void) {
    /* float API: central-difference divergence with double accumulation */
    const float h = 1.0e-3f;
    float max_div = 0.0f;
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 p = sumi_vec3_make(frand() * 8.0f, frand() * 8.0f, frand() * 8.0f);
        sumi_vec3 ux1 = sumi_curl3(sumi_vec3_make(p.x + h, p.y, p.z), 99u);
        sumi_vec3 ux0 = sumi_curl3(sumi_vec3_make(p.x - h, p.y, p.z), 99u);
        sumi_vec3 uy1 = sumi_curl3(sumi_vec3_make(p.x, p.y + h, p.z), 99u);
        sumi_vec3 uy0 = sumi_curl3(sumi_vec3_make(p.x, p.y - h, p.z), 99u);
        sumi_vec3 uz1 = sumi_curl3(sumi_vec3_make(p.x, p.y, p.z + h), 99u);
        sumi_vec3 uz0 = sumi_curl3(sumi_vec3_make(p.x, p.y, p.z - h), 99u);
        double div = ((double)ux1.x - ux0.x + (double)uy1.y - uy0.y + (double)uz1.z - uz0.z)
                   / (2.0 * (double)h);
        float ad = (float)fabs(div);
        if (ad > max_div) max_div = ad;
        CHECK(ad < 1.0e-4f);
    }
    printf("curl float-API max |div| = %.3g (h=1e-3)\n", (double)max_div);

    /* double internal path at fine steps: divergence < 1e-5 */
    for (int i = 0; i < 200; ++i) {
        double p[3] = { (double)(frand() * 8.0f), (double)(frand() * 8.0f), (double)(frand() * 8.0f) };
        for (int step = 0; step < 2; ++step) {
            double hh = step == 0 ? 1.0e-4 : 1.0e-5;
            double c[6][3], pot[3];
            for (int axis = 0; axis < 3; ++axis) {
                double pp[3] = { p[0], p[1], p[2] };
                pp[axis] += hh;
                sumi__curl3_d(pp, 99u, c[2 * axis], pot);
                pp[axis] = p[axis] - hh;
                sumi__curl3_d(pp, 99u, c[2 * axis + 1], pot);
            }
            double div = (c[0][0] - c[1][0] + c[2][1] - c[3][1] + c[4][2] - c[5][2]) / (2.0 * hh);
            CHECK(fabs(div) < 1.0e-5);
        }
    }

    /* bounded curl: flow tangential at the boundary (sdf = 0 -> w = 0) */
    for (int i = 0; i < 200; ++i) {
        sumi_vec3 p = sumi_vec3_make(frand() * 4.0f, frand() * 4.0f, frand() * 4.0f);
        sumi_vec3 grad = sumi_vec3_make(frand(), frand(), frand());
        grad = sumi_vec3_normalize(grad);
        sumi_vec3 v = sumi_curl3_bounded(p, 0.0f, grad, 0.5f, 7u);
        CHECK_NEAR_EPS(sumi_vec3_dot(v, grad), 0.0f, 1.0e-5f);
        /* far from the boundary the bounded field equals plain curl */
        sumi_vec3 vf = sumi_curl3_bounded(p, 10.0f, grad, 0.5f, 7u);
        sumi_vec3 vp = sumi_curl3(p, 7u);
        CHECK_NEAR_EPS(vf.x, vp.x, 1.0e-6f);
        CHECK_NEAR_EPS(vf.y, vp.y, 1.0e-6f);
        CHECK_NEAR_EPS(vf.z, vp.z, 1.0e-6f);
    }
}

/* ---------------- tileability ---------------- */

static void test_tileable(void) {
    sumi_ivec3 period = { 32, 32, 32 };
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 p = sumi_vec3_make(frand() * 32.0f, frand() * 32.0f, frand() * 32.0f);
        sumi_vec3 pw = sumi_vec3_make(p.x + 32.0f, p.y - 32.0f, p.z + 64.0f);
        sumi_vec2 w1 = sumi_worley3_tileable(p, period, 5u);
        sumi_vec2 w2 = sumi_worley3_tileable(pw, period, 5u);
        CHECK_NEAR(w1.x, w2.x);
        CHECK_NEAR(w1.y, w2.y);
        float n1 = sumi_perlin3_tileable(p, period, 5u);
        float n2 = sumi_perlin3_tileable(pw, period, 5u);
        CHECK_NEAR(n1, n2);
    }
    /* non-cubic period */
    sumi_ivec3 per2 = { 8, 16, 4 };
    sumi_vec3 q = sumi_vec3_make(1.25f, 7.5f, 2.75f);
    sumi_vec3 qw = sumi_vec3_make(q.x + 8.0f, q.y + 16.0f, q.z - 4.0f);
    CHECK_NEAR(sumi_worley3_tileable(q, per2, 2u).x, sumi_worley3_tileable(qw, per2, 2u).x);
    CHECK_NEAR(sumi_perlin3_tileable(q, per2, 2u), sumi_perlin3_tileable(qw, per2, 2u));
    /* F1 <= F2 and finite */
    sumi_vec2 w = sumi_worley3_tileable(sumi_vec3_make(0.5f, 0.5f, 0.5f), period, 1u);
    CHECK(w.x <= w.y && w.x >= 0.0f && !isinf(w.y));
    /* tileable worley FBM stays seamless with integer lacunarity */
    sumi_vec3 r = sumi_vec3_make(3.1f, 9.7f, 15.2f);
    sumi_vec3 rw = sumi_vec3_make(r.x + 32.0f, r.y + 32.0f, r.z + 32.0f);
    CHECK_NEAR(sumi_fbm3_worley_tileable(r, period, 4, 2.0f, 0.5f, 3u),
               sumi_fbm3_worley_tileable(rw, period, 4, 2.0f, 0.5f, 3u));
}

/* ---------------- grid sampling ---------------- */

#define GN 16
static float g_grid[GN * GN * GN];

static void fill_grid(int mode) {
    for (int z = 0; z < GN; ++z)
        for (int y = 0; y < GN; ++y)
            for (int x = 0; x < GN; ++x) {
                float v;
                if (mode == 0) v = 0.75f;                                   /* constant */
                else if (mode == 1) v = 0.2f + 0.5f * (float)x / (GN - 1);  /* linear in x */
                else if (mode == 2) v = 0.5f + 0.5f * sinf(0.7f * (float)x) * cosf(0.5f * (float)y) * sinf(0.3f * (float)z + 0.2f);
                else v = (x >= GN / 2) ? 1.0f : 0.0f;                       /* sharp step */
                g_grid[x + GN * (y + GN * z)] = v;
            }
}

static void test_sampling(void) {
    /* constant: exact reproduction by both samplers */
    fill_grid(0);
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 uvw = sumi_vec3_make((frand() + 1) * 0.5f, (frand() + 1) * 0.5f, (frand() + 1) * 0.5f);
        CHECK(sumi_sample_tricubic_clamped(g_grid, GN, GN, GN, uvw) == 0.75f);
        CHECK(sumi_sample_trilinear(g_grid, GN, GN, GN, uvw) == 0.75f);
    }
    /* linear: exact up to float rounding */
    fill_grid(1);
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 uvw = sumi_vec3_make((frand() + 1) * 0.5f, (frand() + 1) * 0.5f, (frand() + 1) * 0.5f);
        float expect = 0.2f + 0.5f * uvw.x;
        CHECK_NEAR(sumi_sample_tricubic_clamped(g_grid, GN, GN, GN, uvw), expect);
        CHECK_NEAR(sumi_sample_trilinear(g_grid, GN, GN, GN, uvw), expect);
    }
    /* smooth sinusoid: tricubic L2 error must beat trilinear */
    fill_grid(2);
    double l2_tri = 0.0, l2_cub = 0.0;
    for (int i = 0; i < 4000; ++i) {
        float ux = (frand() + 1) * 0.5f, uy = (frand() + 1) * 0.5f, uz = (frand() + 1) * 0.5f;
        sumi_vec3 uvw = sumi_vec3_make(ux, uy, uz);
        float gx = ux * (GN - 1), gy = uy * (GN - 1), gz = uz * (GN - 1);
        float truth = 0.5f + 0.5f * sinf(0.7f * gx) * cosf(0.5f * gy) * sinf(0.3f * gz + 0.2f);
        float a = sumi_sample_trilinear(g_grid, GN, GN, GN, uvw);
        float b = sumi_sample_tricubic_clamped(g_grid, GN, GN, GN, uvw);
        l2_tri += (double)(a - truth) * (a - truth);
        l2_cub += (double)(b - truth) * (b - truth);
    }
    printf("sampling L2: trilinear=%.6g tricubic=%.6g\n", sqrt(l2_tri), sqrt(l2_cub));
    CHECK(l2_cub < l2_tri);

    /* sharp 0/1 step: limited tricubic never leaves the local cell [min,max] */
    fill_grid(3);
    for (int i = 0; i < 20000; ++i) {
        float ux = (frand() + 1) * 0.5f, uy = (frand() + 1) * 0.5f, uz = (frand() + 1) * 0.5f;
        sumi_vec3 uvw = sumi_vec3_make(ux, uy, uz);
        float v = sumi_sample_tricubic_clamped(g_grid, GN, GN, GN, uvw);
        int x1 = (int)(ux * (GN - 1)), y1 = (int)(uy * (GN - 1)), z1 = (int)(uz * (GN - 1));
        if (x1 > GN - 1) x1 = GN - 1;
        if (y1 > GN - 1) y1 = GN - 1;
        if (z1 > GN - 1) z1 = GN - 1;
        int xb = x1 + 1 > GN - 1 ? GN - 1 : x1 + 1;
        int yb = y1 + 1 > GN - 1 ? GN - 1 : y1 + 1;
        int zb = z1 + 1 > GN - 1 ? GN - 1 : z1 + 1;
        float lo = 1.0f, hi = 0.0f;
        for (int z = z1; z <= zb; ++z)
            for (int y = y1; y <= yb; ++y)
                for (int x = x1; x <= xb; ++x) {
                    float c = g_grid[x + GN * (y + GN * z)];
                    if (c < lo) lo = c;
                    if (c > hi) hi = c;
                }
        CHECK(v >= lo && v <= hi);
        CHECK(v >= 0.0f && v <= 1.0f);
    }

    /* periodic trilinear wraps */
    fill_grid(2);
    for (int i = 0; i < 500; ++i) {
        sumi_vec3 uvw = sumi_vec3_make((frand() + 1) * 0.5f, (frand() + 1) * 0.5f, (frand() + 1) * 0.5f);
        sumi_vec3 uvw2 = sumi_vec3_make(uvw.x + 1.0f, uvw.y - 1.0f, uvw.z + 2.0f);
        CHECK_NEAR(sumi_sample_trilinear_periodic(g_grid, GN, GN, GN, uvw),
                   sumi_sample_trilinear_periodic(g_grid, GN, GN, GN, uvw2));
    }

    /* splines: endpoints + linear reproduction */
    CHECK_NEAR(sumi_catmull_rom(1, 2, 3, 4, 0.0f), 2.0f);
    CHECK_NEAR(sumi_catmull_rom(1, 2, 3, 4, 1.0f), 3.0f);
    CHECK_NEAR(sumi_catmull_rom(0, 1, 2, 3, 0.37f), 1.37f);
    CHECK_NEAR(sumi_hermite(2, 0, 5, 0, 0.0f), 2.0f);
    CHECK_NEAR(sumi_hermite(2, 0, 5, 0, 1.0f), 5.0f);
    CHECK_NEAR(sumi_hermite(0, 1, 1, 1, 0.5f), 0.5f);
    sumi_vec3 c3 = sumi_catmull_rom3(sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 2, 3),
                                     sumi_vec3_make(2, 4, 6), sumi_vec3_make(3, 6, 9), 0.5f);
    CHECK_NEAR(c3.x, 1.5f);
    CHECK_NEAR(c3.y, 3.0f);
    sumi_vec3 h3 = sumi_hermite3(sumi_vec3_make(0, 0, 0), sumi_vec3_make(1, 1, 1),
                                 sumi_vec3_make(1, 1, 1), sumi_vec3_make(1, 1, 1), 0.5f);
    CHECK_NEAR(h3.x, 0.5f);
}

/* ---------------- QMC ---------------- */

static void test_qmc(void) {
    CHECK_NEAR(sumi_radical_inverse_base2(1), 0.5f);
    CHECK_NEAR(sumi_radical_inverse_base2(2), 0.25f);
    CHECK_NEAR(sumi_radical_inverse_base2(3), 0.75f);
    CHECK_NEAR(sumi_halton(1, 3), 1.0f / 3.0f);
    CHECK_NEAR(sumi_halton(2, 3), 2.0f / 3.0f);
    CHECK_NEAR(sumi_halton(3, 3), 1.0f / 9.0f);
    sumi_vec2 h23 = sumi_halton23(5);
    CHECK_NEAR(h23.x, sumi_radical_inverse_base2(5));
    CHECK_NEAR(h23.y, sumi_halton(5, 3));
    /* Sobol dim2: 0, .5, .75, .25 ; dim3: 0, .5, .25, .75 */
    CHECK_NEAR(sumi_sobol2(0), 0.0f);
    CHECK_NEAR(sumi_sobol2(1), 0.5f);
    CHECK_NEAR(sumi_sobol2(2), 0.75f);
    CHECK_NEAR(sumi_sobol2(3), 0.25f);
    CHECK_NEAR(sumi_sobol3(0), 0.0f);
    CHECK_NEAR(sumi_sobol3(1), 0.5f);
    CHECK_NEAR(sumi_sobol3(2), 0.25f);
    CHECK_NEAR(sumi_sobol3(3), 0.75f);
    /* all QMC points in [0,1), deterministic */
    for (uint32_t i = 0; i < 5000; ++i) {
        float a = sumi_sobol2(i), b = sumi_sobol3(i);
        CHECK(a >= 0.0f && a < 1.0f);
        CHECK(b >= 0.0f && b < 1.0f);
        CHECK(a == sumi_sobol2(i) && b == sumi_sobol3(i));
        sumi_vec2 r2 = sumi_r2_seq(i);
        CHECK(r2.x >= 0.0f && r2.x < 1.0f && r2.y >= 0.0f && r2.y < 1.0f);
        sumi_vec2 hh = sumi_halton23(i + 1);
        CHECK(hh.x >= 0.0f && hh.x < 1.0f && hh.y >= 0.0f && hh.y < 1.0f);
    }
    /* R2 low discrepancy: first 1024 points cover the unit square evenly */
    int quad[4] = { 0, 0, 0, 0 };
    for (uint32_t i = 0; i < 1024; ++i) {
        sumi_vec2 r2 = sumi_r2_seq(i);
        quad[(r2.x >= 0.5f ? 1 : 0) + (r2.y >= 0.5f ? 2 : 0)]++;
    }
    for (int q = 0; q < 4; ++q) CHECK(quad[q] > 200 && quad[q] < 312);
    /* Cranley-Patterson wraps */
    sumi_vec2 cp = sumi_cranley_patterson2(sumi_vec2_make(0.9f, 0.2f), sumi_vec2_make(0.3f, 0.9f));
    CHECK_NEAR(cp.x, 0.2f);
    CHECK_NEAR(cp.y, 0.1f);
    sumi_vec3 cp3 = sumi_cranley_patterson3(sumi_vec3_make(0.9f, 0.2f, 0.5f), sumi_vec3_make(0.3f, 0.9f, 0.5f));
    CHECK_NEAR(cp3.z, 0.0f);
}

/* ---------------- determinism & large coordinates ---------------- */

static void test_determinism(void) {
    sumi_vec3 big = sumi_vec3_make(1.0e6f, -1.0e6f, 5.0e5f);
    sumi_vec2 big2 = sumi_vec2_make(1.0e6f, -1.0e6f);
    float v1 = sumi_perlin3(big, 1u);
    float v2 = sumi_perlin3(big, 1u);
    CHECK(v1 == v2);
    CHECK(!isnan(v1));
    CHECK(!isnan(sumi_perlin2(big2, 1u)));
    CHECK(!isnan(sumi_simplex3(big, 1u)));
    CHECK(!isnan(sumi_simplex2(big2, 1u)));
    sumi_vec4 big4 = sumi_vec4_make(1.0e6f, -1.0e6f, 5.0e5f, 2.0e5f);
    CHECK(!isnan(sumi_perlin4(big4, 1u)));
    sumi_vec3 c1 = sumi_curl3(big, 1u);
    sumi_vec3 c2 = sumi_curl3(big, 1u);
    CHECK(c1.x == c2.x && c1.y == c2.y && c1.z == c2.z);
    CHECK(!isnan(c1.x) && !isnan(c1.y) && !isnan(c1.z));
    sumi_ivec3 per = { 64, 64, 64 };
    CHECK(!isnan(sumi_worley3_tileable(big, per, 1u).x));
    CHECK(!isnan(sumi_perlin3_tileable(big, per, 1u)));
    CHECK(!isnan(sumi_fbm3_perlin(big, 4, 2.0f, 0.5f, 1u)));
    CHECK(!isnan(sumi_fbm2_perlin(big2, 4, 2.0f, 0.5f, 1u)));
    /* bit-identical across two full evaluation passes */
    uint32_t state = 12345u;
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t acc = 0;
        g_rng = 0xABCDEFu;
        for (int i = 0; i < 200; ++i) {
            sumi_vec3 p = sumi_vec3_make(frand() * 100.0f, frand() * 100.0f, frand() * 100.0f);
            float f = sumi_perlin3(p, 77u) + sumi_simplex3(p, 77u) + sumi_curl3(p, 77u).x;
            uint32_t bits;
            memcpy(&bits, &f, 4);
            acc ^= bits + 0x9E3779B9u + (acc << 6) + (acc >> 2);
        }
        if (pass == 0) state = acc;
        else CHECK(acc == state);
    }
}

int main(void) {
    g_section = "hashes"; test_hashes();
    g_section = "perlin_derivs"; test_perlin_derivs();
    g_section = "curl"; test_curl();
    g_section = "tileable"; test_tileable();
    g_section = "sampling"; test_sampling();
    g_section = "qmc"; test_qmc();
    g_section = "determinism"; test_determinism();

    if (g_failures == 0) {
        printf("sumi_fields_test: %d checks passed\n", g_checks);
        return 0;
    }
    fprintf(stderr, "sumi_fields_test: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
