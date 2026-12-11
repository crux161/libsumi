// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 crux161
// v2 C++ API surface: delegation parity with the C core, new snake_case
// functions, quat layout, dualquat, rebasing wrappers. Built with
// -std=c++17 -Wall -Wextra -Werror -fno-exceptions -fno-rtti
// -DSUMI_NO_IOSTREAM=1 and with -fsanitize=undefined.

#define SUMI_SILENCE_DEPRECATED // internal test: engine shim is exercised deliberately
#include <cmath>

#include <sumi/sumi.h>
#include <sumi/sumi_engine.h>
#include <sumi/sumi_noise.h>
#include <sumi/sumi_pack.h>
#include <sumi/sumi_geom.h>
#include <sumi/sumi_f64.h>

#include "check.h"

namespace {

float cget(const sumi_mat4& m, int c, int r) {
    switch (r) { case 0: return m.cols[c].x; case 1: return m.cols[c].y; case 2: return m.cols[c].z; default: return m.cols[c].w; }
}

void expect_mat4_eq(const sumi::mat4& a, const sumi::mat4& b, float eps = 1.0e-5f) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(a[c][r], b[c][r], eps);
}

void expect_mat4_identity(const sumi::mat4& m, float eps = 1.0e-4f) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(m[c][r], c == r ? 1.0f : 0.0f, eps);
}

} // namespace

int main() {
    using namespace sumi;

    // --- C++/C delegation parity: identical numerics through the wrappers ---
    mat4 a = translate(vec3(3, -2, 5)) * rotate(0.7f, vec3(0, 0, 1)) * scale(vec3(2, 3, 4));
    sumi_mat4 ac = detail::to_c(a);
    sumi_mat4 inv_c = sumi_mat4_inverse(ac);
    mat4 inv_cpp = inverse(a);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR(inv_cpp[c][r], cget(inv_c, c, r));

    quat q = angleAxis(0.9f, normalize(vec3(1, 2, 3)));
    sumi_quat qc = q.to_c();
    CHECK_NEAR(q.x, qc.x);
    CHECK_NEAR(q.y, qc.y);
    CHECK_NEAR(q.z, qc.z);
    CHECK_NEAR(q.w, qc.w);
    quat sq = slerp(quat(), q, 0.3f);
    sumi_quat sqc = sumi_quat_slerp(sumi_quat_identity(), qc, 0.3f);
    CHECK_NEAR(sq.x, sqc.x);
    CHECK_NEAR(sq.w, sqc.w);

    // --- v2 snake_case API ---
    mat4 pzo = perspective_zo(radians(60.0f), 1.5f, 0.1f, 100.0f);
    expect_mat4_identity(pzo * inverse(pzo));
    mat4 prz = perspective_rev_z(radians(60.0f), 1.5f, 0.1f, 100.0f);
    vec4 cn = prz * vec4(0, 0, -0.1f, 1);
    CHECK_NEAR(cn.z / cn.w, 1.0f);
    vec4 cf = prz * vec4(0, 0, -100.0f, 1);
    CHECK_NEAR(cf.z / cf.w, 0.0f);
    mat4 pinf = perspective_rev_z_inf(radians(60.0f), 1.5f, 0.1f);
    vec4 ci = pinf * vec4(0, 0, -1.0e6f, 1);
    CHECK_NEAR_EPS(ci.z / ci.w, 0.0f, 1.0e-5f);
    expect_mat4_eq(perspective_zo(radians(60.0f), 1.5f, 0.1f, 100.0f),
                   perspectiveRH_ZO(radians(60.0f), 1.5f, 0.1f, 100.0f));
    expect_mat4_eq(inverse_rigid(a), inverseRigid(a));
    expect_mat4_eq(inverse_affine(a), inverseAffine(a));

    // --- TRS compose / decompose ---
    vec3 t(10, -20, 30), s(2, 0.5f, 3);
    quat r = angleAxis(1.1f, normalize(vec3(0.3f, 0.9f, 0.1f)));
    mat4 m = from_trs(t, r, s);
    vec3 t2, s2; quat r2;
    CHECK(decompose_trs(m, &t2, &r2, &s2));
    CHECK_NEAR(t2.x, t.x);
    CHECK_NEAR(s2.y, s.y);
    expect_mat4_eq(from_trs(t2, r2, s2), m);

    // --- ONB ---
    vec3 n = normalize(vec3(0.3f, -0.5f, 0.8f));
    vec3 ot, ob;
    onb_duff(n, &ot, &ob);
    CHECK_NEAR(length(ot), 1.0f);
    CHECK_NEAR(length(ob), 1.0f);
    CHECK_NEAR(dot(ot, n), 0.0f);
    CHECK_NEAR(dot(ob, n), 0.0f);
    CHECK_NEAR(dot(ot, ob), 0.0f);
    vec3 cr = cross(ot, ob);
    CHECK_NEAR(cr.x, n.x);
    CHECK_NEAR(cr.y, n.y);
    CHECK_NEAR(cr.z, n.z);

    // --- quat construction / decomposition ---
    vec3 va = normalize(vec3(1, 2, 3)), vb = normalize(vec3(-2, 0.5f, 1));
    quat ft = quat_from_to(va, vb);
    vec3 got = ft * va;
    CHECK_NEAR(got.x, vb.x);
    CHECK_NEAR(got.y, vb.y);
    CHECK_NEAR(got.z, vb.z);
    quat anti = quat_from_to(va, -va);
    vec3 ga = anti * va;
    CHECK_NEAR(ga.x, -va.x);
    CHECK_NEAR(ga.y, -va.y);
    CHECK_NEAR(ga.z, -va.z);
    quat fm = quat_from_mat3(mat3_cast(r));
    vec3 e1(1, 0, 0);
    vec3 g1 = fm * e1, g2 = r * e1;
    CHECK_NEAR(g1.x, g2.x);
    CHECK_NEAR(g1.y, g2.y);
    CHECK_NEAR(g1.z, g2.z);
    quat lr = quat_look_rotation(normalize(vec3(0.4f, 0.2f, -0.9f)), vec3(0, 1, 0));
    vec3 fz = lr * vec3(0, 0, 1);
    CHECK_NEAR(fz.z, normalize(vec3(0.4f, 0.2f, -0.9f)).z);
    quat swing, twist;
    vec3 ax = normalize(vec3(0, 1, 0));
    swing_twist(r, ax, &swing, &twist);
    quat recomp = swing * twist;
    vec3 gr1 = recomp * e1, gr2 = r * e1;
    CHECK_NEAR(gr1.x, gr2.x);
    CHECK_NEAR(gr1.y, gr2.y);
    CHECK_NEAR(gr1.z, gr2.z);

    // --- dualquat ---
    dualquat d = dualquat::from_rt(r, t);
    vec3 p(1, 2, 3);
    vec3 dp = d.transform_point(p);
    vec3 expect = (r * p) + t;
    CHECK_NEAR(dp.x, expect.x);
    CHECK_NEAR(dp.y, expect.y);
    CHECK_NEAR(dp.z, expect.z);
    vec3 dv = d.transform_vector(p);
    vec3 ev = r * p;
    CHECK_NEAR(dv.x, ev.x);
    dualquat dn = d.normalized();
    vec3 dpn = dn.transform_point(p);
    CHECK_NEAR(dpn.x, expect.x);
    CHECK_NEAR(dpn.y, expect.y);
    CHECK_NEAR(dpn.z, expect.z);

    // --- rebasing wrappers (1e7 meters, no jitter) ---
    dvec3 origin(1.0e7, 2.0e7, -1.0e7);
    dvec3 world(1.0e7 + 1.0, 2.0e7 + 2.0, -1.0e7 + 3.0);
    vec3 rel = to_rel_f32(world, origin);
    CHECK_NEAR(rel.x, 1.0f);
    CHECK_NEAR(rel.y, 2.0f);
    CHECK_NEAR(rel.z, 3.0f);
    dmat4 wm = translate(origin + dvec3(5, 6, 7));
    mat4 rm = to_rel_mat4(wm, origin);
    CHECK_NEAR(rm[3].x, 5.0f);
    CHECK_NEAR(rm[3].y, 6.0f);
    CHECK_NEAR(rm[3].z, 7.0f);

    // --- C headers usable from C++ ---
    CHECK(sumi_f32_to_f16(1.0f) == 0x3C00u);
    sumi_vec3 on = sumi_oct_unpack16(sumi_oct_pack16(sumi_vec3_make(0, 1, 0)));
    CHECK_NEAR(on.y, 1.0f);
    float rt0, rt1;
    CHECK(sumi_ray_aabb(sumi_ray_make(sumi_vec3_make(0, 0, -5), sumi_vec3_make(0, 0, 1)),
                        sumi_aabb_make(sumi_vec3_make(-1, -1, -1), sumi_vec3_make(1, 1, 1)), &rt0, &rt1));
    CHECK_NEAR(rt0, 4.0f);

    // --- Camera still works with the shared ClipDepth dispatch ---
    Camera cam;
    cam.clipDepth = ClipDepth::ReverseZ;
    vec4 ccam = cam.getProjectionMatrix() * vec4(0, 0, -cam.nearClip, 1);
    CHECK_NEAR(ccam.z / ccam.w, 1.0f);

    return sumi_test::finish("sumi_v2_cpp_test");
}
