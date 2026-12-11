// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 crux161
// Commit-3 C++ verification: sumi:: field overloads, sumi_noise.h backward
// compatibility, and header coexistence (fields + pack + f64 + geom).
// Built with -std=c++17 -Wall -Wextra -Werror -fno-exceptions -fno-rtti
// -DSUMI_NO_IOSTREAM=1 and with -fsanitize=undefined.

#define SUMI_SILENCE_DEPRECATED // internal test: engine shim coexistence check
#include <cmath>

#include <sumi/sumi.h>
#include <sumi/sumi_engine.h>
#include <sumi/sumi_noise.h>
#include <sumi/sumi_fields.h>
#include <sumi/sumi_pack.h>
#include <sumi/sumi_geom.h>
#include <sumi/sumi_f64.h>

#include "check.h"

int main() {
    using namespace sumi;

    // --- sumi_noise.h compatibility signatures ---
    float h1 = hash(vec2(1.25f, -2.5f));
    CHECK(h1 >= 0.0f && h1 < 1.0f);
    CHECK(h1 == hash(vec2(1.25f, -2.5f)));
    float h2 = hash(ivec2(3, 7));
    float h3 = hash(uvec2(3u, 7u));
    CHECK(h2 == h3);
    CHECK(h2 >= 0.0f && h2 < 1.0f);
    float nv = noise(vec2(0.25f, 0.75f));
    CHECK(std::isfinite(nv) && nv >= 0.0f && nv <= 1.0f);
    CHECK_NEAR(noise(vec2(3.0f, 7.0f)), hash(ivec2(3, 7)));
    float fv = fbm(vec2(0.25f, 0.75f), 4);
    CHECK(std::isfinite(fv) && fv >= 0.0f && fv < 1.0f);
    // large-coordinate behavior preserved
    CHECK(hash(vec2(1.0e6f, 0.0f)) != hash(vec2(1.0e6f + 1.0f, 0.0f)));
    CHECK(noise(vec2(1.0e6f + 0.25f, 0.5f)) != noise(vec2(1.0e6f + 0.75f, 0.5f)));

    // --- sumi:: field overloads (vec types) ---
    vec2 p2(0.3f, 1.7f);
    vec3 p3(0.3f, 1.7f, -2.2f);
    CHECK(perlin2(p2, 42u) == perlin2(p2, 42u));
    CHECK(std::isfinite(perlin2(p2, 42u)));
    CHECK(std::isfinite(perlin3(p3, 42u)));
    CHECK(std::isfinite(perlin4(vec4(0.3f, 1.7f, -2.2f, 4.9f), 42u)));
    CHECK(std::isfinite(simplex2(p2, 42u)));
    CHECK(std::isfinite(simplex3(p3, 42u)));
    vec3 d2 = perlin2_deriv(p2, 42u);
    vec4 d3 = perlin3_deriv(p3, 42u);
    CHECK(std::isfinite(d2.x) && std::isfinite(d3.w));
    // C/C++ parity through the wrappers
    CHECK_NEAR(perlin2(p2, 42u), sumi_perlin2(detail::to_c(p2), 42u));
    CHECK_NEAR(perlin3(p3, 42u), sumi_perlin3(detail::to_c(p3), 42u));

    ivec3 period(32, 32, 32);
    vec2 w = worley3_tileable(p3, period, 5u);
    CHECK(w.x <= w.y && w.x >= 0.0f);
    vec3 pw(p3.x + 32.0f, p3.y - 32.0f, p3.z + 64.0f);
    CHECK_NEAR(worley3_tileable(p3, period, 5u).x, worley3_tileable(pw, period, 5u).x);
    CHECK_NEAR(perlin3_tileable(p3, period, 5u), perlin3_tileable(pw, period, 5u));

    vec3 c = curl3(p3, 99u);
    CHECK(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z));
    vec3 cb = curl3_bounded(p3, 0.0f, normalize(vec3(1, 2, 3)), 0.5f, 99u);
    CHECK_NEAR(dot(cb, normalize(vec3(1, 2, 3))), 0.0f);
    CHECK(std::isfinite(fbm2_perlin(p2, 4, 2.0f, 0.5f, 3u)));
    CHECK(std::isfinite(fbm3_perlin(p3, 4, 2.0f, 0.5f, 3u)));

    // --- sampling wrappers ---
    const int N = 8;
    static float grid[N * N * N];
    for (int z = 0; z < N; ++z)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x)
                grid[x + N * (y + N * z)] = 0.5f + 0.5f * ((float)x / (N - 1));
    vec3 uvw(0.37f, 0.61f, 0.22f);
    float tl = sample_trilinear(grid, N, N, N, uvw);
    float tc = sample_tricubic_clamped(grid, N, N, N, uvw);
    CHECK_NEAR(tl, 0.5f + 0.5f * uvw.x);
    CHECK_NEAR(tc, 0.5f + 0.5f * uvw.x);
    CHECK_NEAR(sample_trilinear_periodic(grid, N, N, N, uvw),
               sample_trilinear_periodic(grid, N, N, N, vec3(uvw.x + 1.0f, uvw.y, uvw.z)));
    vec3 cr = catmull_rom(vec3(0, 0, 0), vec3(1, 2, 3), vec3(2, 4, 6), vec3(3, 6, 9), 0.5f);
    CHECK_NEAR(cr.x, 1.5f);
    CHECK_NEAR(cr.y, 3.0f);
    vec3 hm = hermite(vec3(0, 0, 0), vec3(1, 1, 1), vec3(1, 1, 1), vec3(1, 1, 1), 0.5f);
    CHECK_NEAR(hm.x, 0.5f);

    // --- QMC wrappers ---
    vec2 hj = halton23(5);
    CHECK_NEAR(hj.x, radical_inverse_base2(5));
    CHECK_NEAR(hj.y, halton(5, 3));
    vec2 r2 = r2_seq(100);
    CHECK(r2.x >= 0.0f && r2.x < 1.0f && r2.y >= 0.0f && r2.y < 1.0f);
    CHECK_NEAR(sobol2(1), 0.5f);
    CHECK_NEAR(sobol3(3), 0.75f);
    vec2 cp = cranley_patterson2(vec2(0.9f, 0.2f), vec2(0.3f, 0.9f));
    CHECK_NEAR(cp.x, 0.2f);
    CHECK_NEAR(cp.y, 0.1f);
    vec3 cp3 = cranley_patterson3(vec3(0.9f, 0.2f, 0.5f), vec3(0.3f, 0.9f, 0.5f));
    CHECK_NEAR(cp3.z, 0.0f);

    // --- C headers coexist and work from C++ ---
    CHECK(sumi_f32_to_f16(1.0f) == 0x3C00u);
    CHECK(sumi_pack_rgb9e5(sumi_vec3_make(1, 1, 1)) != 0u);
    float tmin, tmax;
    CHECK(sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)),
                        sumi_aabb_make(sumi_vec3_make(-1, -1, -1), sumi_vec3_make(1, 1, 1)),
                        &tmin, &tmax));
    CHECK_NEAR(tmin, 4.0f);
    sumi_vec3 rel = sumi_dvec3_to_rel_f32(sumi_dvec3_make(1e7 + 1.0, 0, 0), sumi_dvec3_make(1e7, 0, 0));
    CHECK(rel.x == 1.0f);

    return sumi_test::finish("sumi_fields_cpp_test");
}
