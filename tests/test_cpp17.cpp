// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 crux161
// Permanent C++17 verification gate (v2.0.0). Built with:
//   c++ -std=c++17 -Wall -Wextra -Werror -fno-exceptions -fno-rtti \
//       -DSUMI_NO_IOSTREAM=1 -fsanitize=undefined -O2 -Iinclude \
//       tests/test_cpp17.cpp -o /tmp/sumi_cpp17
// Verifies operators, swizzles, quat layout/constructors, the deprecated
// Camera shim, noise compatibility, SH/color wrappers, and zero <iostream>
// dependency (this TU never includes it; SUMI_NO_IOSTREAM strips it).

#define SUMI_SILENCE_DEPRECATED
#include <cmath>

#include <sumi/sumi.h>
#include <sumi/sumi_noise.h>
#include <sumi/sumi_engine.h>
#include <sumi/sumi_sh.h>
#include <sumi/sumi_color.h>

#include "check.h"

int main() {
    using namespace sumi;

    static_assert(SUMI_VERSION_MAJOR == 2, "v2");

    // --- vector operators & swizzles ---
    vec3 a(1, 2, 3), b(4, 5, 6);
    CHECK_NEAR((a + b).x, 5.0f);
    CHECK_NEAR((a * b).y, 10.0f);
    CHECK_NEAR((2.0f * a).z, 6.0f);
    CHECK_NEAR(dot(a, b), 32.0f);
    vec3 c = cross(vec3(1, 0, 0), vec3(0, 1, 0));
    CHECK_NEAR(c.z, 1.0f);
    vec2 sw = a.xy();
    CHECK_NEAR(sw.x, 1.0f);
    CHECK_NEAR(sw.y, 2.0f);
    CHECK_NEAR(a.zyx().x, 3.0f);
    CHECK_NEAR(a.r, 1.0f);
    CHECK_NEAR(a.g, 2.0f);
    CHECK_NEAR(a.b, 3.0f);
    vec4 v4(a, 9.0f);
    CHECK_NEAR(v4.w, 9.0f);
    CHECK_NEAR(v4[2], 3.0f);
    v4[1] = 7.0f;
    CHECK_NEAR(v4.g, 7.0f);

    // --- matrix operators ---
    mat4 m = translate(vec3(1, 2, 3)) * rotate(0.5f, vec3(0, 0, 1)) * scale(vec3(2, 3, 4));
    mat4 id = m * inverse(m);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            CHECK_NEAR_EPS(id[i][j], i == j ? 1.0f : 0.0f, 1.0e-4f);
    vec4 tv = m * vec4(1, 1, 1, 1);
    CHECK(std::isfinite(tv.x));
    mat3 m3 = transpose(mat3(1, 2, 3, 4, 5, 6, 7, 8, 9));
    CHECK_NEAR(m3[0][1], 4.0f);

    // --- quat v2 layout: storage (x,y,z,w), q[0]==x; ctor keeps (w,x,y,z) ---
    quat q(0.5f, 0.25f, -0.25f, 0.75f);
    CHECK_NEAR(q.w, 0.5f);
    CHECK_NEAR(q.x, 0.25f);
    CHECK_NEAR(q[0], 0.25f);
    CHECK_NEAR(q[3], 0.5f);
    CHECK(q == quat::from_wxyz(0.5f, 0.25f, -0.25f, 0.75f));
    CHECK(q == quat::from_xyzw(0.25f, -0.25f, 0.75f, 0.5f));
    sumi_quat qc = q.to_c();
    CHECK_NEAR(qc.x, q.x);
    CHECK_NEAR(qc.w, q.w);
    CHECK(quat::from_c(qc) == q);
    quat r90 = angleAxis(radians(90.0f), vec3(0, 0, 1));
    vec3 rv = r90 * vec3(1, 0, 0);
    CHECK_NEAR(rv.y, 1.0f);
    quat prod = r90 * r90;
    CHECK_NEAR((prod * vec3(1, 0, 0)).x, -1.0f);
    CHECK_NEAR(slerp(quat(), r90, 1.0f).w, r90.w);

    // --- integer / double / half types ---
    ivec2 iv = ivec2(3, -4) + ivec2(1, 1);
    CHECK(iv.x == 4 && iv.y == -3);
    CHECK((ivec2(1, 2) << 2) == ivec2(4, 8));
    dvec3 dv(1e9, 1e9, 1e9);
    CHECK_NEAR_D(((dv + dvec3(1, 0, 0)) - dv).x, 1.0);
    hvec4 hv(vec4(1, -2, 0.5f, 0));
    CHECK(hv.x.bits == 0x3C00u);
    CHECK(packUnorm4x8(vec4(0, 1, 0, 1)) == 0xFF00FF00u);

    // --- deprecated Camera shim still compiles and works ---
    Camera cam;
    mat4 view = cam.getViewMatrix();
    mat4 vid = view * inverse(view);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            CHECK_NEAR_EPS(vid[i][j], i == j ? 1.0f : 0.0f, 1.0e-4f);
    cam.clipDepth = ClipDepth::ReverseZ;
    vec4 cn = cam.getProjectionMatrix() * vec4(0, 0, -cam.nearClip, 1);
    CHECK_NEAR(cn.z / cn.w, 1.0f);

    // --- noise compatibility ---
    float h = hash(vec2(1.25f, -2.5f));
    CHECK(h >= 0.0f && h < 1.0f);
    CHECK(std::isfinite(noise(vec2(0.25f, 0.75f))));
    CHECK(std::isfinite(fbm(vec2(0.25f, 0.75f), 4)));

    // --- SH C++ wrappers (vec overloads) ---
    sh2_f32 sh = sumi_sh2_zero();
    sh.c[0] = 2.0f * sqrtf(SUMI_SH_PI);
    CHECK_NEAR_EPS(sh2_eval_irradiance(sh, vec3(0, 0, 1)), SUMI_SH_PI, 1.0e-4f);
    mat3 R = mat3_cast(angleAxis(0.7f, normalize(vec3(1, 2, 3))));
    sh2_f32 sh2 = sumi_sh2_zero();
    for (int i = 0; i < 9; ++i) sh2.c[i] = 0.1f * float(i + 1);
    vec3 dir = normalize(vec3(0.3f, -0.5f, 0.8f));
    sh2_f32 rot = sh2_rotate(sh2, R);
    CHECK_NEAR_EPS(sh2_eval(rot, R * dir), sh2_eval(sh2, dir), 1.0e-4f);

    // --- color C++ wrappers ---
    vec3 lin = srgb_to_linear(vec3(0.5f, 0.5f, 0.5f));
    CHECK_NEAR(lin.x, 0.21404114f);
    vec3 srt = linear_to_srgb(lin);
    CHECK_NEAR(srt.x, 0.5f);
    vec3 ycc = rgb_to_ycocg(vec3(0.2f, 0.7f, 0.4f));
    vec3 yrt = ycocg_to_rgb(ycc);
    CHECK_NEAR(yrt.y, 0.7f);
    vec3 lab = linear_srgb_to_oklab(vec3(1, 1, 1));
    CHECK_NEAR_EPS(lab.x, 1.0f, 1.0e-4f);
    vec3 lrt = oklab_to_linear_srgb(lab);
    CHECK_NEAR_EPS(lrt.x, 1.0f, 1.0e-4f);
    vec3 tm = tonemap_reinhard_luma(vec3(4, 4, 4));
    vec3 trt = tonemap_reinhard_luma_inv(tm);
    CHECK_NEAR_EPS(trt.x, 4.0f, 1.0e-4f);
    vec3 ac = tonemap_aces_fitted(vec3(1, 1, 1));
    CHECK(ac.x > 0.0f && ac.x <= 1.0f);
    vec3 ax = tonemap_agx(vec3(1, 1, 1));
    CHECK(ax.x > 0.0f && ax.x <= 1.0f);

    return sumi_test::finish("test_cpp17");
}
