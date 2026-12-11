// Clip-space conventions: RH/LH x [-1,1]/[0,1], reverse-Z, infinite far.

#define SUMI_SILENCE_DEPRECATED // internal test: engine shim is exercised deliberately
#include <cmath>

#include <sumi/sumi.h>
#include <sumi/sumi_engine.h>

#include "check.h"

namespace {

// NDC depth of an eye-space point on the view axis.
float ndcDepth(const sumi::mat4& p, float eyeZ) {
    sumi::vec4 clip = p * sumi::vec4(0.0f, 0.0f, eyeZ, 1.0f);
    return clip.z / clip.w;
}

float clipW(const sumi::mat4& p, float eyeZ) {
    return (p * sumi::vec4(0.0f, 0.0f, eyeZ, 1.0f)).w;
}

void expect_mat4_eq(const sumi::mat4& a, const sumi::mat4& b, float eps = 1.0e-5f) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(a[c][r], b[c][r], eps);
}

} // namespace

int main() {
    using namespace sumi;

    const float fovy = radians(60.0f);
    const float aspect = 1.5f;
    const float n = 0.1f, f = 100.0f;

    // --- Right-handed perspective: eye looks down -Z ---
    mat4 pNO = perspectiveRH_NO(fovy, aspect, n, f);
    CHECK_NEAR(ndcDepth(pNO, -n), -1.0f);
    CHECK_NEAR(ndcDepth(pNO, -f), 1.0f);
    CHECK(clipW(pNO, -n) > 0.0f);

    mat4 pZO = perspectiveRH_ZO(fovy, aspect, n, f);
    CHECK_NEAR(ndcDepth(pZO, -n), 0.0f);
    CHECK_NEAR(ndcDepth(pZO, -f), 1.0f);
    CHECK(clipW(pZO, -n) > 0.0f);

    mat4 pRZ = perspectiveReverseZ(fovy, aspect, n, f);
    CHECK_NEAR(ndcDepth(pRZ, -n), 1.0f);
    CHECK_NEAR(ndcDepth(pRZ, -f), 0.0f);

    mat4 pInfRZ = perspectiveInfiniteReverseZ(fovy, aspect, n);
    CHECK_NEAR(ndcDepth(pInfRZ, -n), 1.0f);
    CHECK_NEAR_EPS(ndcDepth(pInfRZ, -1.0e6f), 0.0f, 1.0e-5f); // far -> 0 as z -> -inf
    CHECK_NEAR(clipW(pInfRZ, -50.0f), 50.0f);

    mat4 pInfNO = perspectiveInfinite(fovy, aspect, n);
    CHECK_NEAR(ndcDepth(pInfNO, -n), -1.0f);
    CHECK_NEAR_EPS(ndcDepth(pInfNO, -1.0e6f), 1.0f, 1.0e-5f);

    // Infinite reverse-Z is the far -> inf limit of finite reverse-Z.
    mat4 pRZBigFar = perspectiveReverseZ(fovy, aspect, n, 1.0e7f);
    CHECK_NEAR_EPS(ndcDepth(pRZBigFar, -123.0f), ndcDepth(pInfRZ, -123.0f), 1.0e-4f);

    // --- Left-handed perspective: eye looks down +Z ---
    mat4 lNO = perspectiveLH_NO(fovy, aspect, n, f);
    CHECK_NEAR(ndcDepth(lNO, n), -1.0f);
    CHECK_NEAR(ndcDepth(lNO, f), 1.0f);
    CHECK(clipW(lNO, n) > 0.0f);

    mat4 lZO = perspectiveLH_ZO(fovy, aspect, n, f);
    CHECK_NEAR(ndcDepth(lZO, n), 0.0f);
    CHECK_NEAR(ndcDepth(lZO, f), 1.0f);
    CHECK(clipW(lZO, n) > 0.0f);

    // --- X/Y frustum mapping: a point on the right/top edge at the near plane ---
    float tanHalf = sumi::tan(fovy / 2.0f);
    float xEdge = n * aspect * tanHalf;
    float yEdge = n * tanHalf;
    vec4 corner = pZO * vec4(xEdge, yEdge, -n, 1.0f);
    CHECK_NEAR(corner.x / corner.w, 1.0f);
    CHECK_NEAR(corner.y / corner.w, 1.0f);
    corner = lZO * vec4(xEdge, yEdge, n, 1.0f);
    CHECK_NEAR(corner.x / corner.w, 1.0f);
    CHECK_NEAR(corner.y / corner.w, 1.0f);

    // --- Legacy names keep OpenGL RH behavior ---
    expect_mat4_eq(perspective(fovy, aspect, n, f), pNO);
    expect_mat4_eq(perspectiveRH(fovy, aspect, n, f), pNO);

    // --- Runtime depth dispatch ---
    expect_mat4_eq(perspective(fovy, aspect, n, f, ClipDepth::NegativeOneToOne), pNO);
    expect_mat4_eq(perspective(fovy, aspect, n, f, ClipDepth::ZeroToOne), pZO);
    expect_mat4_eq(perspective(fovy, aspect, n, f, ClipDepth::ReverseZ), pRZ);
    expect_mat4_eq(perspective(fovy, aspect, n, f, ClipDepth::InfiniteReverseZ), pInfRZ);

    // --- Frustum variants (asymmetric box) ---
    const float l = -2.0f, r = 4.0f, b = -1.0f, t = 3.0f;
    mat4 fNO = frustumRH_NO(l, r, b, t, n, f);
    vec4 c = fNO * vec4(r, t, -n, 1.0f);
    CHECK_NEAR(c.x / c.w, 1.0f);
    CHECK_NEAR(c.y / c.w, 1.0f);
    CHECK_NEAR(c.z / c.w, -1.0f);
    // At the far plane the frustum walls have widened by f/n.
    c = fNO * vec4(l * f / n, b * f / n, -f, 1.0f);
    CHECK_NEAR(c.x / c.w, -1.0f);
    CHECK_NEAR(c.y / c.w, -1.0f);
    CHECK_NEAR(c.z / c.w, 1.0f);

    mat4 fZO = frustumRH_ZO(l, r, b, t, n, f);
    c = fZO * vec4(r, t, -n, 1.0f);
    CHECK_NEAR(c.x / c.w, 1.0f);
    CHECK_NEAR(c.y / c.w, 1.0f);
    CHECK_NEAR(c.z / c.w, 0.0f);
    c = fZO * vec4(l, b, -f, 1.0f);
    CHECK_NEAR(c.z / c.w, 1.0f);

    mat4 flNO = frustumLH_NO(l, r, b, t, n, f);
    c = flNO * vec4(r, t, n, 1.0f);
    CHECK_NEAR(c.x / c.w, 1.0f);
    CHECK_NEAR(c.y / c.w, 1.0f);
    CHECK_NEAR(c.z / c.w, -1.0f);
    c = flNO * vec4(l * f / n, b * f / n, f, 1.0f);
    CHECK_NEAR(c.x / c.w, -1.0f);
    CHECK_NEAR(c.y / c.w, -1.0f);
    CHECK_NEAR(c.z / c.w, 1.0f);

    mat4 flZO = frustumLH_ZO(l, r, b, t, n, f);
    c = flZO * vec4(r, t, n, 1.0f);
    CHECK_NEAR(c.z / c.w, 0.0f);
    c = flZO * vec4(l, b, f, 1.0f);
    CHECK_NEAR(c.z / c.w, 1.0f);

    expect_mat4_eq(frustum(l, r, b, t, n, f), fNO);

    // --- Ortho variants ---
    mat4 oNO = orthoRH_NO(l, r, b, t, n, f);
    c = oNO * vec4(r, t, -n, 1.0f);
    CHECK_NEAR(c.x, 1.0f);
    CHECK_NEAR(c.y, 1.0f);
    CHECK_NEAR(c.z, -1.0f);
    c = oNO * vec4(l, b, -f, 1.0f);
    CHECK_NEAR(c.x, -1.0f);
    CHECK_NEAR(c.y, -1.0f);
    CHECK_NEAR(c.z, 1.0f);

    mat4 oZO = orthoRH_ZO(l, r, b, t, n, f);
    c = oZO * vec4(r, t, -n, 1.0f);
    CHECK_NEAR(c.z, 0.0f);
    c = oZO * vec4(l, b, -f, 1.0f);
    CHECK_NEAR(c.z, 1.0f);

    mat4 olNO = orthoLH_NO(l, r, b, t, n, f);
    c = olNO * vec4(r, t, n, 1.0f);
    CHECK_NEAR(c.z, -1.0f);
    c = olNO * vec4(l, b, f, 1.0f);
    CHECK_NEAR(c.z, 1.0f);

    mat4 olZO = orthoLH_ZO(l, r, b, t, n, f);
    c = olZO * vec4(r, t, n, 1.0f);
    CHECK_NEAR(c.z, 0.0f);
    c = olZO * vec4(l, b, f, 1.0f);
    CHECK_NEAR(c.z, 1.0f);

    expect_mat4_eq(ortho(l, r, b, t, n, f), oNO);

    // 4-arg ortho leaves Z untouched
    mat4 o4 = ortho(l, r, b, t);
    c = o4 * vec4(0.0f, 0.0f, -37.0f, 1.0f);
    CHECK_NEAR(c.z, -37.0f);

    // --- Camera depth modes ---
    Camera cam;
    cam.fov = fovy;
    cam.aspectRatio = aspect;
    cam.nearClip = n;
    cam.farClip = f;

    cam.clipDepth = ClipDepth::NegativeOneToOne;
    expect_mat4_eq(cam.getProjectionMatrix(), pNO);
    cam.clipDepth = ClipDepth::ZeroToOne;
    expect_mat4_eq(cam.getProjectionMatrix(), pZO);
    cam.clipDepth = ClipDepth::ReverseZ;
    expect_mat4_eq(cam.getProjectionMatrix(), pRZ);
    cam.clipDepth = ClipDepth::InfiniteReverseZ;
    expect_mat4_eq(cam.getProjectionMatrix(), pInfRZ);
    cam.farClip = 1.0e9f; // infinite mode must ignore farClip
    expect_mat4_eq(cam.getProjectionMatrix(), pInfRZ);

    // Default camera stays OpenGL-compatible
    Camera defaultCam;
    expect_mat4_eq(defaultCam.getProjectionMatrix(),
                   perspectiveRH_NO(defaultCam.fov, defaultCam.aspectRatio,
                                    defaultCam.nearClip, defaultCam.farClip));

    return sumi_test::finish("sumi_clip_test");
}
