// Integer vectors, double-precision types, half storage and packed formats.

#include <cmath>
#include <cstdint>

#include <sumi/sumi.h>

#include "check.h"

int main() {
    using namespace sumi;

    // --- ivec arithmetic / bitwise / indexing ---
    ivec2 a(7, -3), b(2, 4);
    CHECK((a + b) == ivec2(9, 1));
    CHECK((a - b) == ivec2(5, -7));
    CHECK((a * b) == ivec2(14, -12));
    CHECK((a / b) == ivec2(3, 0));
    CHECK((a % b) == ivec2(1, -3));
    CHECK((a * 3) == ivec2(21, -9));
    CHECK((2 * a) == ivec2(14, -6));
    CHECK((10 - a) == ivec2(3, 13));
    CHECK((-a) == ivec2(-7, 3));
    CHECK((a & b) == ivec2(7 & 2, -3 & 4));
    CHECK((a | b) == ivec2(7 | 2, -3 | 4));
    CHECK((a ^ b) == ivec2(7 ^ 2, -3 ^ 4));
    CHECK((~a) == ivec2(~7, ~-3));
    CHECK((a << 2) == ivec2(28, -12));
    CHECK((a >> 1) == ivec2(3, -2));
    CHECK((ivec2(1, 2) << ivec2(3, 4)) == ivec2(8, 32));
    ivec2 acc(1, 1);
    acc += ivec2(2, 3); acc *= 2; acc -= ivec2(1, 1); acc /= ivec2(2, 3); acc %= ivec2(2, 2);
    CHECK(acc == ivec2(((1+2)*2-1)/2 % 2, ((1+3)*2-1)/3 % 2));
    ivec2 idx(5, 6);
    idx[0] = 10; idx[1] = 20;
    CHECK(idx.x == 10 && idx.y == 20);
    CHECK(idx.xy() == ivec2(10, 20));
    CHECK(idx.yx() == ivec2(20, 10));

    ivec3 c3(1, 2, 3);
    CHECK(c3[2] == 3);
    CHECK(ivec3(ivec2(1, 2), 3) == c3);
    CHECK(ivec3(1, ivec2(2, 3)) == c3);
    CHECK(dot(c3, ivec3(4, 5, 6)) == 32);
    CHECK(abs(ivec3(-1, 2, -3)) == ivec3(1, 2, 3));
    CHECK(min(ivec3(1, 5, 3), ivec3(4, 2, 6)) == ivec3(1, 2, 3));
    CHECK(max(ivec3(1, 5, 3), ivec3(4, 2, 6)) == ivec3(4, 5, 6));
    CHECK(clamp(ivec3(-1, 5, 3), 0, 4) == ivec3(0, 4, 3));

    ivec4 c4(1, 2, 3, 4);
    CHECK(ivec4(c3, 4) == c4);
    CHECK(ivec4(1, c3) == ivec4(1, 1, 2, 3));
    CHECK(ivec4(ivec2(1, 2), 3, 4) == c4);
    CHECK(ivec4(ivec2(1, 2), ivec2(3, 4)) == c4);
    CHECK(dot(c4, c4) == 30);
    c4[3] = 9;
    CHECK(c4.w == 9);

    // --- uvec arithmetic / bitwise ---
    uvec2 ua(0xFFFFFFFFu, 2u), ub(1u, 3u);
    CHECK((ua + ub) == uvec2(0u, 5u)); // wraps
    CHECK((ua * ub) == uvec2(0xFFFFFFFFu, 6u));
    CHECK((ua / ub) == uvec2(0xFFFFFFFFu, 0u));
    CHECK((ua % ub) == uvec2(0u, 2u));
    CHECK((ua >> 4) == uvec2(0x0FFFFFFFu, 0u));
    CHECK((ub << 28) == uvec2(0x10000000u, 0x30000000u));
    CHECK((~uvec2(0u)) == uvec2(0xFFFFFFFFu));
    CHECK(dot(uvec3(1, 2, 3), uvec3(4, 5, 6)) == 32u);
    CHECK(min(uvec2(1, 9), uvec2(4, 2)) == uvec2(1, 2));
    CHECK(clamp(uvec2(0, 9), 1u, 4u) == uvec2(1, 4));
    uvec4 u4(1, 2, 3, 4);
    CHECK(u4.xyz() == uvec3(1, 2, 3));
    CHECK(u4.zw() == uvec2(3, 4));

    // --- conversions ---
    CHECK(ivec2(vec2(1.9f, -1.9f)) == ivec2(1, -1)); // trunc toward zero
    CHECK(ivec3(vec3(2.5f, -2.5f, 0.0f)) == ivec3(2, -2, 0));
    CHECK(ivec4(vec4(1.0f, 2.0f, 3.0f, 4.0f)) == ivec4(1, 2, 3, 4));
    CHECK(uvec2(ivec2(-1, 5)) == uvec2(0xFFFFFFFFu, 5u)); // bit reinterpret
    CHECK(ivec2(uvec2(0xFFFFFFFFu, 5u)) == ivec2(-1, 5));
    CHECK(ivec3(uvec3(1, 2, 3)) == ivec3(1, 2, 3));
    CHECK(uvec4(ivec4(-2, 0, 1, 7)) == uvec4(0xFFFFFFFEu, 0u, 1u, 7u));
    vec2 fv = vec2(ivec2(3, 4)); // implicit widening conversion
    CHECK_NEAR(fv.x, 3.0f);
    CHECK_NEAR(fv.y, 4.0f);
    CHECK_NEAR(vec3(ivec3(1, 2, 3)).z, 3.0f);
    CHECK_NEAR(vec4(uvec4(1, 2, 3, 4)).w, 4.0f);

    // --- dvec basics + precision at large coordinates ---
    dvec3 da(1.0e9, 1.0e9, 1.0e9);
    dvec3 db = da + dvec3(1.0, 0.0, 0.0) - da;
    CHECK_NEAR_D(db.x, 1.0); // float would lose this entirely
    CHECK_NEAR_D(db.y, 0.0);
    CHECK_NEAR_D(dot(dvec3(1, 2, 3), dvec3(4, 5, 6)), 32.0);
    CHECK_NEAR_D(length(dvec3(3, 4, 0)), 5.0);
    CHECK((cross(dvec3(1, 0, 0), dvec3(0, 1, 0)) == dvec3(0, 0, 1)));
    dvec3 dn = normalize(dvec3(0, 3, 4));
    CHECK_NEAR_D(dn.y, 0.6);
    CHECK_NEAR_D(dn.z, 0.8);
    CHECK((normalize(dvec3(0.0)) == dvec3(0.0))); // zero-safe
    dvec4 d4(1, 2, 3, 4);
    d4[2] = 30.0;
    CHECK_NEAR_D(d4.z, 30.0);
    CHECK_NEAR_D(vec3(dvec3(1.5, 2.5, 3.5)).x, 1.5f);
    CHECK((dvec3(vec3(1.0f, 2.0f, 3.0f)) == dvec3(1, 2, 3)));
    CHECK_NEAR_D(clamp(dvec3(-1, 5, 3), 0.0, 4.0).y, 4.0);
    CHECK_NEAR_D(mix(dvec3(0.0), dvec3(10.0), 0.25).x, 2.5);
    CHECK_NEAR_D_EPS(sumi::sqrt(2.0), 1.4142135623730951, 1.0e-15);
    CHECK_NEAR_D_EPS(sumi::radians(180.0), 3.14159265358979323846, 1.0e-15);

    // --- dmat4 ---
    dmat4 dm = translate(dvec3(1.0e8, -2.0e8, 3.0e8))
             * rotate(radians(90.0), dvec3(0, 0, 1))
             * scale(dvec3(2.0, 3.0, 4.0));
    dmat4 dmi = inverse(dm);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_D_EPS((dm * dmi)[c][r], c == r ? 1.0 : 0.0, 1.0e-6);
    CHECK_NEAR_D(determinant(scale(dvec3(2.0, 3.0, 4.0))), 24.0);
    // large translation survives the roundtrip at double precision
    dvec4 probe = dmi * (dm * dvec4(1.0, 2.0, 3.0, 1.0));
    CHECK_NEAR_D_EPS(probe.x, 1.0, 1.0e-6);
    CHECK_NEAR_D_EPS(probe.y, 2.0, 1.0e-6);
    CHECK_NEAR_D_EPS(probe.z, 3.0, 1.0e-6);
    // conversion consistency with float matrices
    mat4 fm = translate(vec3(3, -2, 5)) * rotate(radians(90.0f), vec3(0, 0, 1)) * scale(vec3(2, 3, 4));
    dmat4 fromFloat(fm);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_D_EPS(fromFloat[c][r], double(fm[c][r]), 1.0e-12);
    mat4 back = toMat4(fromFloat);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(back[c][r], fm[c][r], 1.0e-5f);
    dmat3 dm3(2.0, 0.0, 0.0,  0.0, 3.0, 0.0,  0.0, 0.0, 4.0);
    CHECK_NEAR_D(determinant(dm3), 24.0);
    CHECK_NEAR_D((dm3 * inverse(dm3))[1][1], 1.0);
    dmat2 dm2(4.0, 7.0, 2.0, 6.0);
    CHECK_NEAR_D(determinant(dm2), 10.0);

    // --- dquat ---
    dquat dq = angleAxis(radians(90.0), dvec3(0, 0, 1));
    dvec3 rotated = dq * dvec3(1, 0, 0);
    CHECK_NEAR_D_EPS(rotated.x, 0.0, 1.0e-12);
    CHECK_NEAR_D_EPS(rotated.y, 1.0, 1.0e-12);
    CHECK_NEAR_D_EPS(rotated.z, 0.0, 1.0e-12);
    dquat dq2 = angleAxis(radians(90.0), dvec3(0, 0, 1));
    dquat prod = dq * dq2; // 180 degrees about Z
    dvec3 r180 = prod * dvec3(1, 0, 0);
    CHECK_NEAR_D_EPS(r180.x, -1.0, 1.0e-12);
    CHECK_NEAR_D_EPS(r180.y, 0.0, 1.0e-12);
    dquat dqs = slerp(dquat(), dq, 1.0);
    CHECK_NEAR_D_EPS((dqs * dvec3(1, 0, 0)).y, 1.0, 1.0e-12);
    dmat4 dqm = toMat4(dq);
    CHECK_NEAR_D_EPS((dqm * dvec4(1, 0, 0, 1)).y, 1.0, 1.0e-12);
    dquat dqRound = dquatFromXYZW(dquatToXYZW(dq));
    CHECK(dqRound == dq);
    CHECK((dquat(quat(0.5f, 0.25f, -0.25f, 0.75f)) == dquat(0.5, 0.25, -0.25, 0.75)));
    CHECK((toQuat(dq) == quat(float(dq.w), float(dq.x), float(dq.y), float(dq.z))));
    CHECK_NEAR_D_EPS(angle(dq), 3.14159265358979323846 / 2.0, 1.0e-12);
    CHECK_NEAR_D_EPS(length(inverse(dq) * dq), 1.0, 1.0e-12);

    // --- half conversion: known bit patterns ---
    CHECK(floatToHalfBits(1.0f) == 0x3C00u);
    CHECK(floatToHalfBits(-2.0f) == 0xC000u);
    CHECK(floatToHalfBits(0.0f) == 0x0000u);
    CHECK(floatToHalfBits(-0.0f) == 0x8000u);
    CHECK(floatToHalfBits(65504.0f) == 0x7BFFu);   // max finite half
    CHECK(floatToHalfBits(65520.0f) == 0x7C00u);   // rounds to infinity
    CHECK(floatToHalfBits(1.0e30f) == 0x7C00u);    // overflow -> inf
    CHECK(floatToHalfBits(-1.0e30f) == 0xFC00u);
    CHECK(floatToHalfBits(INFINITY) == 0x7C00u);
    CHECK(floatToHalfBits(-INFINITY) == 0xFC00u);
    CHECK((floatToHalfBits(NAN) & 0x7C00u) == 0x7C00u); // NaN stays NaN
    CHECK((floatToHalfBits(NAN) & 0x03FFu) != 0u);
    CHECK(floatToHalfBits(6.103515625e-5f) == 0x0400u); // 2^-14 min normal
    CHECK(floatToHalfBits(5.960464477539063e-8f) == 0x0001u); // 2^-24 min subnormal
    CHECK(floatToHalfBits(2.98023223876953125e-8f) == 0x0000u); // 2^-25 ties to even -> 0
    CHECK(floatToHalfBits(1.00048828125f) == 0x3C00u); // 1 + 2^-11 ties to even
    CHECK(floatToHalfBits(1.00146484375f) == 0x3C02u); // 1 + 3*2^-11 ties to even
    CHECK(floatToHalfBits(1.0009765625f) == 0x3C01u);  // 1 + 2^-10 exact

    CHECK_NEAR(halfBitsToFloat(0x3C00u), 1.0f);
    CHECK_NEAR(halfBitsToFloat(0xC000u), -2.0f);
    CHECK_NEAR(halfBitsToFloat(0x0400u), 6.103515625e-5f);
    CHECK_NEAR(halfBitsToFloat(0x0001u), 5.960464477539063e-8f);
    CHECK(std::isinf(halfBitsToFloat(0x7C00u)));
    CHECK(std::isnan(halfBitsToFloat(0x7E00u)));
    CHECK(std::signbit(halfBitsToFloat(0x8000u)));

    // roundtrip over a spread of magnitudes
    const float samples[] = {0.0f, 1.0f, -1.0f, 0.5f, 3.14159f, 1024.0f, 65504.0f,
                             6.0e-5f, 1.0e-6f, 2.5e-7f, -0.0078125f, 0.3333f};
    for (float s : samples) {
        float rt = halfBitsToFloat(floatToHalfBits(s));
        float tol = std::fabs(s) * 1.0e-3f + 6.0e-8f;
        CHECK_NEAR_EPS(rt, s, tol);
    }

    // --- half / hvec storage ---
    half hh = 1.5f;
    CHECK(hh.bits == 0x3E00u);
    CHECK_NEAR(float(hh), 1.5f);
    hh = -0.25f;
    CHECK_NEAR(float(hh), -0.25f);
    CHECK(half::fromBits(0x3C00u) == half(1.0f));
    CHECK(sizeof(hvec2) == 4);
    CHECK(sizeof(hvec3) == 6);
    CHECK(sizeof(hvec4) == 8);
    hvec4 hv(vec4(1.0f, -2.0f, 0.5f, 0.0f));
    CHECK(hv.x.bits == 0x3C00u);
    CHECK(hv.y.bits == 0xC000u);
    CHECK(hv.z.bits == 0x3800u);
    CHECK(hv.w.bits == 0x0000u);
    vec4 hvBack(hv);
    CHECK_NEAR(hvBack.x, 1.0f);
    CHECK_NEAR(hvBack.y, -2.0f);
    CHECK_NEAR(hvBack.z, 0.5f);
    hv[1] = half(3.0f);
    CHECK_NEAR(float(hv.y), 3.0f);
    hvec3 hv3(vec3(1.0f, 2.0f, 3.0f));
    CHECK_NEAR(vec3(hv3).z, 3.0f);
    CHECK(hv3.xy() == hvec2(1.0f, 2.0f));
    hvec2 hv2(vec2(0.25f, -0.5f));
    CHECK_NEAR(vec2(hv2).x, 0.25f);

    // --- packed formats ---
    CHECK(packUnorm4x8(vec4(0.0f, 1.0f, 0.0f, 1.0f)) == 0xFF00FF00u);
    CHECK(packUnorm4x8(vec4(-1.0f, 2.0f, 0.5f, 1.0f)) == packUnorm4x8(vec4(0.0f, 1.0f, 0.5f, 1.0f)));
    vec4 u8 = unpackUnorm4x8(packUnorm4x8(vec4(0.1f, 0.5f, 0.9f, 1.0f)));
    CHECK_NEAR_EPS(u8.x, 0.1f, 1.0f / 255.0f);
    CHECK_NEAR_EPS(u8.y, 0.5f, 1.0f / 255.0f);
    CHECK_NEAR_EPS(u8.z, 0.9f, 1.0f / 255.0f);
    CHECK_NEAR(u8.w, 1.0f);

    CHECK(packSnorm4x8(vec4(-1.0f, 1.0f, 0.0f, 0.0f)) == 0x00007F81u);
    vec4 s8 = unpackSnorm4x8(packSnorm4x8(vec4(-0.5f, 0.25f, 1.0f, -1.0f)));
    CHECK_NEAR_EPS(s8.x, -0.5f, 1.0f / 127.0f);
    CHECK_NEAR_EPS(s8.y, 0.25f, 1.0f / 127.0f);
    CHECK_NEAR(s8.z, 1.0f);
    CHECK_NEAR(s8.w, -1.0f);
    CHECK((unpackSnorm4x8(0x80808080u) == vec4(-1.0f))); // -128/127 clamps to -1

    CHECK(packUnorm2x16(vec2(0.0f, 1.0f)) == 0xFFFF0000u);
    vec2 u16 = unpackUnorm2x16(packUnorm2x16(vec2(0.25f, 0.75f)));
    CHECK_NEAR_EPS(u16.x, 0.25f, 1.0f / 65535.0f);
    CHECK_NEAR_EPS(u16.y, 0.75f, 1.0f / 65535.0f);
    CHECK(packSnorm2x16(vec2(-1.0f, 1.0f)) == 0x7FFF8001u);
    CHECK((unpackSnorm2x16(0x80008000u) == vec2(-1.0f)));

    CHECK(packHalf2x16(vec2(1.0f, -2.0f)) == 0xC0003C00u);
    vec2 h2 = unpackHalf2x16(packHalf2x16(vec2(0.5f, 3.0f)));
    CHECK_NEAR(h2.x, 0.5f);
    CHECK_NEAR(h2.y, 3.0f);

    uint32_t rgb10 = packRGB10A2(vec4(1.0f, 0.0f, 0.0f, 1.0f));
    CHECK(rgb10 == (1023u | (3u << 30)));
    vec4 a2 = unpackRGB10A2(packRGB10A2(vec4(0.25f, 0.5f, 0.75f, 1.0f)));
    CHECK_NEAR_EPS(a2.x, 0.25f, 1.0f / 1023.0f);
    CHECK_NEAR_EPS(a2.y, 0.5f, 1.0f / 1023.0f);
    CHECK_NEAR_EPS(a2.z, 0.75f, 1.0f / 1023.0f);
    CHECK_NEAR(a2.w, 1.0f);
    CHECK((unpackRGB10A2(packRGB10A2(vec4(2.0f, -1.0f, 0.5f, 0.0f))) ==
           unpackRGB10A2(packRGB10A2(vec4(1.0f, 0.0f, 0.5f, 0.0f))))); // clamped

    // randomized unorm roundtrips stay within half a quantization step
    uint32_t rng = 42u;
    for (int i = 0; i < 256; ++i) {
        auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return float(rng >> 8) / 16777216.0f; };
        vec4 v(rnd(), rnd(), rnd(), rnd());
        vec4 rt = unpackUnorm4x8(packUnorm4x8(v));
        CHECK_NEAR_EPS(rt.x, v.x, 0.5f / 255.0f + 1.0e-6f);
        CHECK_NEAR_EPS(rt.y, v.y, 0.5f / 255.0f + 1.0e-6f);
        CHECK_NEAR_EPS(rt.z, v.z, 0.5f / 255.0f + 1.0e-6f);
        CHECK_NEAR_EPS(rt.w, v.w, 0.5f / 255.0f + 1.0e-6f);
    }

    return sumi_test::finish("sumi_types_test");
}
