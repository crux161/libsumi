#define SUMI_SILENCE_DEPRECATED // internal test: engine shim is exercised deliberately
#include <cmath>

#include <sumi/sumi.h>
#include <sumi/sumi_engine.h>
#include <sumi/sumi_noise.h>

#include "check.h"

namespace {

void expect_vec2(const sumi::vec2& v, const sumi::vec2& expected, float eps = 1.0e-4f) {
    CHECK_NEAR_EPS(v.x, expected.x, eps);
    CHECK_NEAR_EPS(v.y, expected.y, eps);
}

void expect_vec3(const sumi::vec3& v, const sumi::vec3& expected, float eps = 1.0e-4f) {
    CHECK_NEAR_EPS(v.x, expected.x, eps);
    CHECK_NEAR_EPS(v.y, expected.y, eps);
    CHECK_NEAR_EPS(v.z, expected.z, eps);
}

void expect_vec4(const sumi::vec4& v, const sumi::vec4& expected, float eps = 1.0e-4f) {
    CHECK_NEAR_EPS(v.x, expected.x, eps);
    CHECK_NEAR_EPS(v.y, expected.y, eps);
    CHECK_NEAR_EPS(v.z, expected.z, eps);
    CHECK_NEAR_EPS(v.w, expected.w, eps);
}

void expect_mat4_identity(const sumi::mat4& m, float eps = 1.0e-3f) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float expected = col == row ? 1.0f : 0.0f;
            CHECK_NEAR_EPS(m[col][row], expected, eps);
        }
    }
}

} // namespace

int main() {
    using namespace sumi;

    expect_vec2(clamp(vec2(-1.0f, 2.0f), vec2(0.0f), vec2(1.0f)), vec2(0.0f, 1.0f));
    expect_vec3(mix(vec3(0.0f), vec3(10.0f), vec3(0.0f, 0.5f, 1.0f)), vec3(0.0f, 5.0f, 10.0f));
    expect_vec4(step(vec4(0.0f, 1.0f, 2.0f, 3.0f), vec4(0.5f, 0.5f, 2.0f, 4.0f)), vec4(1.0f, 0.0f, 1.0f, 1.0f));
    CHECK(all(lessThan(vec3(1.0f, 2.0f, 3.0f), vec3(2.0f, 3.0f, 4.0f))));
    CHECK(any(notEqual(vec2(1.0f, 2.0f), vec2(1.0f, 3.0f))));

    expect_vec2(reflect(vec2(1.0f, -1.0f), vec2(0.0f, 1.0f)), vec2(1.0f, 1.0f));
    expect_vec3(faceforward(vec3(0.0f, 1.0f, 0.0f), vec3(0.0f, -1.0f, 0.0f), vec3(0.0f, 1.0f, 0.0f)), vec3(0.0f, 1.0f, 0.0f));

    mat2 m2(4.0f, 7.0f,
            2.0f, 6.0f);
    CHECK_NEAR(determinant(m2), 10.0f);
    mat2 m2Identity = m2 * inverse(m2);
    CHECK_NEAR(m2Identity[0][0], 1.0f);
    CHECK_NEAR(m2Identity[1][1], 1.0f);
    CHECK_NEAR(m2Identity[0][1], 0.0f);
    CHECK_NEAR(m2Identity[1][0], 0.0f);

    mat3 m3(2.0f, 0.0f, 0.0f,
            0.0f, 3.0f, 0.0f,
            0.0f, 0.0f, 4.0f);
    CHECK_NEAR(determinant(m3), 24.0f);
    expect_vec3((m3 * inverse(m3)) * vec3(1.0f, 2.0f, 3.0f), vec3(1.0f, 2.0f, 3.0f));

    mat4 transform = translate(vec3(3.0f, -2.0f, 5.0f))
                   * rotate(radians(90.0f), vec3(0.0f, 0.0f, 1.0f))
                   * scale(vec3(2.0f, 3.0f, 4.0f));
    expect_mat4_identity(transform * inverse(transform));

    mat4 projection = ortho(-2.0f, 2.0f, -4.0f, 4.0f, -1.0f, 1.0f);
    expect_vec4(projection * vec4(2.0f, 4.0f, -1.0f, 1.0f), vec4(1.0f, 1.0f, 1.0f, 1.0f));

    quat quarterTurn = angleAxis(radians(90.0f), vec3(0.0f, 0.0f, 1.0f));
    expect_vec3(quarterTurn * vec3(1.0f, 0.0f, 0.0f), vec3(0.0f, 1.0f, 0.0f));
    expect_vec3(mat3_cast(quarterTurn) * vec3(1.0f, 0.0f, 0.0f), vec3(0.0f, 1.0f, 0.0f));
    expect_vec3(slerp(quat(), quarterTurn, 1.0f) * vec3(1.0f, 0.0f, 0.0f), vec3(0.0f, 1.0f, 0.0f));

    float h = hash(vec2(1.25f, -2.5f));
    CHECK(h >= 0.0f && h < 1.0f);
    CHECK(std::isfinite(noise(vec2(0.25f, 0.75f))));
    CHECK(std::isfinite(fbm(vec2(0.25f, 0.75f), 4)));

    Camera camera;
    expect_mat4_identity(camera.getViewMatrix() * inverse(camera.getViewMatrix()));
    CHECK(std::isfinite(camera.getProjectionMatrix()[0][0]));

    // --- operator[] reads and writes through the switch-based accessors ---
    vec4 v4(1.0f, 2.0f, 3.0f, 4.0f);
    CHECK_NEAR(v4[0], 1.0f);
    CHECK_NEAR(v4[1], 2.0f);
    CHECK_NEAR(v4[2], 3.0f);
    CHECK_NEAR(v4[3], 4.0f);
    v4[1] = 9.0f;
    CHECK_NEAR(v4.y, 9.0f);
    CHECK_NEAR(v4.g, 9.0f); // union alias stays coherent
    const vec4 cv4 = v4;
    CHECK_NEAR(cv4[3], 4.0f);

    vec3 v3(5.0f, 6.0f, 7.0f);
    v3[2] = 8.0f;
    CHECK_NEAR(v3.z, 8.0f);
    vec2 v2(1.0f, 2.0f);
    v2[0] = 3.0f;
    CHECK_NEAR(v2.x, 3.0f);
    bvec4 bv(true, false, true, false);
    CHECK(bv[0] && !bv[1] && bv[2] && !bv[3]);
    bv[1] = true;
    CHECK(bv.y);

    // quat v2 storage is (x, y, z, w): q[0] == x. The positional ctor keeps
    // the v1 (w, x, y, z) argument order.
    quat q(0.5f, 0.25f, -0.25f, 0.75f);
    CHECK_NEAR(q.w, 0.5f);
    CHECK_NEAR(q.x, 0.25f);
    CHECK_NEAR(q.y, -0.25f);
    CHECK_NEAR(q.z, 0.75f);
    CHECK_NEAR(q[0], 0.25f);
    CHECK_NEAR(q[1], -0.25f);
    CHECK_NEAR(q[2], 0.75f);
    CHECK_NEAR(q[3], 0.5f);
    q[3] = 0.125f;
    CHECK_NEAR(q.w, 0.125f);
    // explicit factories
    quat fx = quat::from_xyzw(0.25f, -0.25f, 0.75f, 0.5f);
    CHECK(fx == quat(0.5f, 0.25f, -0.25f, 0.75f));
    quat fw = quat::from_wxyz(0.5f, 0.25f, -0.25f, 0.75f);
    CHECK(fw == fx);

    // --- quat (w,x,y,z) <-> (x,y,z,w) interop ---
    quat src = angleAxis(radians(37.0f), normalize(vec3(1.0f, 2.0f, 3.0f)));
    vec4 xyzw = quatToXYZW(src);
    CHECK_NEAR(xyzw.x, src.x);
    CHECK_NEAR(xyzw.y, src.y);
    CHECK_NEAR(xyzw.z, src.z);
    CHECK_NEAR(xyzw.w, src.w);
    quat roundTrip = quatFromXYZW(xyzw);
    CHECK(roundTrip == src);
    CHECK(quatFromXYZW(src.x, src.y, src.z, src.w) == src);
    expect_vec3(roundTrip * vec3(1.0f, 0.0f, 0.0f), src * vec3(1.0f, 0.0f, 0.0f));

    // --- fast inverse paths ---
    mat4 view = lookAt(vec3(3.0f, 4.0f, 5.0f), vec3(-1.0f, 0.5f, 2.0f), vec3(0.0f, 1.0f, 0.0f));
    expect_mat4_identity(view * inverseRigid(view));
    expect_mat4_identity(inverseRigid(view) * view);
    mat4 trs = translate(vec3(-4.0f, 2.0f, 7.0f))
             * rotate(radians(23.0f), normalize(vec3(0.3f, 0.9f, 0.1f)))
             * scale(vec3(2.0f, 0.5f, 3.0f));
    expect_mat4_identity(trs * inverseAffine(trs));
    expect_mat4_identity(inverseAffine(trs) * trs);
    // rigid path agrees with the general inverse on a rigid matrix
    mat4 rigidInvGeneral = inverse(view);
    mat4 rigidInvFast = inverseRigid(view);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(rigidInvFast[c][r], rigidInvGeneral[c][r], 1.0e-3f);

    // --- mat4 * vec4 sanity (exercises the SIMD path) ---
    mat4 tv = translate(vec3(1.0f, 2.0f, 3.0f));
    expect_vec4(tv * vec4(1.0f, 1.0f, 1.0f, 1.0f), vec4(2.0f, 3.0f, 4.0f, 1.0f));
    expect_vec4(tv * vec4(1.0f, 1.0f, 1.0f, 0.0f), vec4(1.0f, 1.0f, 1.0f, 0.0f));

    return sumi_test::finish("sumi_core_test");
}
