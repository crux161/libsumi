// Compile-and-exercise smoke kernel for the native Metal backend.
// Built by ctest when SUMI_BUILD_METAL_TEST=ON (requires Xcode Metal toolchain):
//   xcrun metal -c -I include tests/sumi_metal_test.metal -o build/sumi_metal_test.air

#include <metal_stdlib>
#include "sumi/sumi.h"
#include "sumi/sumi_engine.h"
#include "sumi/sumi_noise.h"

using namespace metal;

kernel void sumi_smoke(device float4* out [[buffer(0)]],
                       constant float* in [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
    sumi::vec4 a(in[0], in[1], in[2], in[3]);
    sumi::vec3 axis(in[4], in[5], in[6]);

    // Transforms + SIMD matrix ops + fast inverses
    sumi::mat4 m = sumi::translate(sumi::vec3(1.0f, 2.0f, 3.0f))
                 * sumi::rotate(0.5f, axis)
                 * sumi::scale(sumi::vec3(2.0f));
    sumi::vec4 r = m * a;
    sumi::mat4 inv = sumi::inverse(m);
    sumi::mat4 rigid = sumi::inverseRigid(sumi::lookAt(sumi::vec3(0.0f, 0.0f, 5.0f),
                                                     sumi::vec3(0.0f),
                                                     sumi::vec3(0.0f, 1.0f, 0.0f)));
    sumi::mat4 affine = sumi::inverseAffine(m);
    sumi::mat4 tr = sumi::transpose(m);
    float det = sumi::determinant(m);

    // Quaternion (shared w-first struct) + interop
    sumi::quat q = sumi::angleAxis(0.7f, axis);
    sumi::vec3 rv = q * sumi::vec3(1.0f, 0.0f, 0.0f);
    sumi::quat qi = sumi::quatFromXYZW(sumi::quatToXYZW(q));
    sumi::mat3 qm = sumi::mat3_cast(qi);
    sumi::quat qs = sumi::slerp(q, sumi::quat(), 0.25f);
    float ql = sumi::length(qs);

    // Clip-space variants
    sumi::mat4 pNO = sumi::perspective(1.0f, 1.5f, 0.1f, 100.0f);
    sumi::mat4 pZO = sumi::perspectiveRH_ZO(1.0f, 1.5f, 0.1f, 100.0f);
    sumi::mat4 pRZ = sumi::perspectiveReverseZ(1.0f, 1.5f, 0.1f, 100.0f);
    sumi::mat4 pInf = sumi::perspectiveInfiniteReverseZ(1.0f, 1.5f, 0.1f);
    sumi::mat4 pLH = sumi::perspectiveLH_ZO(1.0f, 1.5f, 0.1f, 100.0f);
    sumi::mat4 fr = sumi::frustumRH_ZO(-1.0f, 1.0f, -1.0f, 1.0f, 0.1f, 100.0f);
    sumi::mat4 ort = sumi::orthoRH_ZO(-1.0f, 1.0f, -1.0f, 1.0f, 0.1f, 100.0f);

    sumi::Camera cam;
    cam.clipDepth = sumi::ClipDepth::InfiniteReverseZ;
    sumi::mat4 cp = cam.getProjectionMatrix();
    sumi::mat4 cv = cam.getViewMatrix();

    // Noise / hash (integer-exact across backends)
    float n = sumi::noise(sumi::vec2(in[0], in[1]));
    float h = sumi::hash(sumi::vec2(3.0f, 7.0f));
    float hi = sumi::hash(sumi::ivec2(3, 7));
    float fb = sumi::fbm(sumi::vec2(in[0], in[1]), 4);

    // Integer vectors
    sumi::ivec2 gi = sumi::ivec2(2, 3);
    sumi::uvec2 gu = sumi::uvec2(gi) * 2u;
    sumi::ivec2 sh = gi << 2;

    // Half storage + packed formats
    sumi::hvec4 hv(r);
    sumi::vec4 back(hv);
    uint packed = sumi::packUnorm4x8(sumi::clamp(r, 0.0f, 1.0f));
    sumi::vec4 up = sumi::unpackUnorm4x8(packed);
    uint ph = sumi::packHalf2x16(sumi::vec2(in[0], in[1]));
    sumi::vec2 uh = sumi::unpackHalf2x16(ph);

    // Relational / parity helpers
    sumi::bvec4 mask = sumi::lessThan(r, sumi::vec4(0.5f));
    sumi::vec4 sel = sumi::mix(r, sumi::vec4(1.0f), mask);
    bool anyNeg = sumi::any(mask);
    float md = sumi::mod(in[0], 3.0f);
    float at = sumi::atan(in[0], in[1]);
    float iq = sumi::inversesqrt(2.0f);

    sumi::vec4 acc = r + back + up + sel
                   + sumi::vec4(rv, 0.0f)
                   + sumi::vec4(qm * sumi::vec3(1.0f), 0.0f)
                   + (pNO * pZO * pRZ * pInf * pLH * fr * ort * cp * cv * inv * rigid * affine * tr * sumi::vec4(1.0f))
                   + sumi::vec4(n + h + hi + fb + md + at + iq + det + ql
                                + float(gu.x + uint(sh.x)) + float(packed & 0xFFu) + uh.x
                                + (anyNeg ? 1.0f : 0.0f));
    out[tid] = acc;
}
