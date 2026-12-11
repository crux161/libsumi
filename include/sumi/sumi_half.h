/**
 * @file sumi_half.h
 * @brief FP16 storage (half, hvec2/3/4) and GLSL-style packed GPU storage
 *        formats. Included by sumi.h.
 *
 * `half` and `hvecN` are storage types: they hold IEEE-754 binary16 bit
 * patterns and convert to/from float with round-to-nearest-even. Arithmetic
 * is done by promoting to float (explicit conversion). Conversions handle
 * zero, subnormals, infinities and NaNs, and are bit-exact across CPU, CUDA
 * and Metal because they use only integer math.
 */

#pragma once
#include "sumi.h"

namespace sumi {

// =================================================================================================
// float <-> binary16 bit conversion
// =================================================================================================

#if SUMI_USE_NATIVE_TYPES

// Metal has a native `half` keyword (it cannot be aliased into sumi);
// unqualified `half` below resolves to it. Hardware conversions are
// round-to-nearest-even, same as the software path.
SUMI_CTX inline uint16_t halfBits(half h) { return as_type<ushort>(h); }
SUMI_CTX inline half halfFromBits(uint16_t b) { return as_type<half>(b); }
SUMI_CTX inline uint16_t floatToHalfBits(float f) { return halfBits(half(f)); }
SUMI_CTX inline float halfBitsToFloat(uint16_t b) { return float(halfFromBits(b)); }

#else

SUMI_CTX inline uint16_t floatToHalfBits(float f) {
    uint32_t x = detail::floatBits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t rawExp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    int32_t exp = int32_t(rawExp) - 127 + 15;

    if (rawExp == 0xFFu) {
        // Inf / NaN: keep NaN non-zero (quiet bit set).
        return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        // Overflow -> infinity.
        return uint16_t(sign | 0x7C00u);
    }
    if (exp <= 0) {
        // Subnormal half (or underflow to zero).
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u; // restore the implicit leading 1
        uint32_t shift = uint32_t(14 - exp);
        uint32_t roundBit = (mant >> (shift - 1)) & 1u;
        uint32_t sticky = (mant & ((1u << (shift - 1)) - 1u)) ? 1u : 0u;
        uint32_t sub = mant >> shift;
        sub += roundBit & (sticky | (sub & 1u)); // ties to even
        return uint16_t(sign | sub);
    }
    uint32_t roundBit = (mant >> 12) & 1u;
    uint32_t sticky = (mant & 0xFFFu) ? 1u : 0u;
    uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
    h += roundBit & (sticky | (h & 1u)); // carry into exponent is intentional
    return uint16_t(sign | h);
}

SUMI_CTX inline float halfBitsToFloat(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign; // +/- zero
        } else {
            // Subnormal half: normalize into a normal float.
            exp = 113; // 127 - 15 + 1
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13); // inf / NaN
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return detail::uintBitsToFloat(out);
}

// =================================================================================================
// Half storage types
// =================================================================================================

struct half {
    uint16_t bits;

    SUMI_CTX half() : bits(0) {}
    SUMI_CTX half(float f) : bits(floatToHalfBits(f)) {}
    SUMI_CTX static half fromBits(uint16_t b) { half h; h.bits = b; return h; }

    SUMI_CTX explicit operator float() const { return halfBitsToFloat(bits); }
    SUMI_CTX half& operator=(float f) { bits = floatToHalfBits(f); return *this; }
    SUMI_CTX bool operator==(const half& o) const { return float(*this) == float(o); }
    SUMI_CTX bool operator!=(const half& o) const { return !(*this == o); }
};

SUMI_CTX inline uint16_t halfBits(half h) { return h.bits; }
SUMI_CTX inline half halfFromBits(uint16_t b) { return half::fromBits(b); }

#endif // SUMI_USE_NATIVE_TYPES

static_assert(sizeof(half) == 2, "half must be a 16-bit storage type");

struct hvec2 {
    half x, y;

    SUMI_CTX hvec2() : x(), y() {}
    SUMI_CTX explicit hvec2(float s) : x(s), y(s) {}
    SUMI_CTX hvec2(float _x, float _y) : x(_x), y(_y) {}
    SUMI_CTX hvec2(const half& _x, const half& _y) : x(_x), y(_y) {}
    SUMI_CTX hvec2(const vec2& v) : x(v.x), y(v.y) {}

    SUMI_CTX half& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const half& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }

    SUMI_CTX explicit operator vec2() const { return vec2(float(x), float(y)); }
    SUMI_CTX bool operator==(const hvec2& v) const { return halfBits(x) == halfBits(v.x) && halfBits(y) == halfBits(v.y); }
    SUMI_CTX bool operator!=(const hvec2& v) const { return !(*this == v); }
};

struct hvec3 {
    half x, y, z;

    SUMI_CTX hvec3() : x(), y(), z() {}
    SUMI_CTX explicit hvec3(float s) : x(s), y(s), z(s) {}
    SUMI_CTX hvec3(float _x, float _y, float _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX hvec3(const half& _x, const half& _y, const half& _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX hvec3(const vec3& v) : x(v.x), y(v.y), z(v.z) {}
    SUMI_CTX hvec3(const hvec2& v, float _z) : x(v.x), y(v.y), z(_z) {}

    SUMI_CTX half& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const half& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }

    SUMI_CTX explicit operator vec3() const { return vec3(float(x), float(y), float(z)); }
    SUMI_CTX hvec2 xy() const { return hvec2(float(x), float(y)); }
    SUMI_CTX bool operator==(const hvec3& v) const { return halfBits(x) == halfBits(v.x) && halfBits(y) == halfBits(v.y) && halfBits(z) == halfBits(v.z); }
    SUMI_CTX bool operator!=(const hvec3& v) const { return !(*this == v); }
};

struct hvec4 {
    half x, y, z, w;

    SUMI_CTX hvec4() : x(), y(), z(), w() {}
    SUMI_CTX explicit hvec4(float s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX hvec4(float _x, float _y, float _z, float _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX hvec4(const half& _x, const half& _y, const half& _z, const half& _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX hvec4(const vec4& v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    SUMI_CTX hvec4(const hvec3& v, float _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX hvec4(const hvec2& xy, const hvec2& zw) : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}

    SUMI_CTX half& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const half& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }

    SUMI_CTX explicit operator vec4() const { return vec4(float(x), float(y), float(z), float(w)); }
    SUMI_CTX hvec3 xyz() const { return hvec3(float(x), float(y), float(z)); }
    SUMI_CTX hvec2 xy() const { return hvec2(float(x), float(y)); }
    SUMI_CTX hvec2 zw() const { return hvec2(float(z), float(w)); }
    SUMI_CTX bool operator==(const hvec4& v) const { return halfBits(x) == halfBits(v.x) && halfBits(y) == halfBits(v.y) && halfBits(z) == halfBits(v.z) && halfBits(w) == halfBits(v.w); }
    SUMI_CTX bool operator!=(const hvec4& v) const { return !(*this == v); }
};

static_assert(sizeof(hvec4) == 8, "hvec4 must be a tightly packed 64-bit storage type");

// =================================================================================================
// Packed GPU storage formats (GLSL-style names, component 0 in the low bits)
// =================================================================================================

SUMI_CTX inline uint32_t packUnorm4x8(const vec4& v) {
    vec4 c = clamp(v, 0.0f, 1.0f);
    uint32_t x = uint32_t(round(c.x * 255.0f));
    uint32_t y = uint32_t(round(c.y * 255.0f));
    uint32_t z = uint32_t(round(c.z * 255.0f));
    uint32_t w = uint32_t(round(c.w * 255.0f));
    return x | (y << 8) | (z << 16) | (w << 24);
}

SUMI_CTX inline vec4 unpackUnorm4x8(uint32_t p) {
    return vec4(float(p & 0xFFu), float((p >> 8) & 0xFFu),
                float((p >> 16) & 0xFFu), float((p >> 24) & 0xFFu)) / 255.0f;
}

SUMI_CTX inline uint32_t packSnorm4x8(const vec4& v) {
    vec4 c = clamp(v, -1.0f, 1.0f);
    uint32_t x = uint32_t(int32_t(round(c.x * 127.0f)) & 0xFF);
    uint32_t y = uint32_t(int32_t(round(c.y * 127.0f)) & 0xFF);
    uint32_t z = uint32_t(int32_t(round(c.z * 127.0f)) & 0xFF);
    uint32_t w = uint32_t(int32_t(round(c.w * 127.0f)) & 0xFF);
    return x | (y << 8) | (z << 16) | (w << 24);
}

SUMI_CTX inline vec4 unpackSnorm4x8(uint32_t p) {
    return clamp(vec4(float(int8_t(p & 0xFFu)), float(int8_t((p >> 8) & 0xFFu)),
                      float(int8_t((p >> 16) & 0xFFu)), float(int8_t((p >> 24) & 0xFFu))) / 127.0f,
                 -1.0f, 1.0f);
}

SUMI_CTX inline uint32_t packUnorm2x16(const vec2& v) {
    vec2 c = clamp(v, 0.0f, 1.0f);
    uint32_t x = uint32_t(round(c.x * 65535.0f));
    uint32_t y = uint32_t(round(c.y * 65535.0f));
    return x | (y << 16);
}

SUMI_CTX inline vec2 unpackUnorm2x16(uint32_t p) {
    return vec2(float(p & 0xFFFFu), float((p >> 16) & 0xFFFFu)) / 65535.0f;
}

SUMI_CTX inline uint32_t packSnorm2x16(const vec2& v) {
    vec2 c = clamp(v, -1.0f, 1.0f);
    uint32_t x = uint32_t(int32_t(round(c.x * 32767.0f)) & 0xFFFF);
    uint32_t y = uint32_t(int32_t(round(c.y * 32767.0f)) & 0xFFFF);
    return x | (y << 16);
}

SUMI_CTX inline vec2 unpackSnorm2x16(uint32_t p) {
    return clamp(vec2(float(int16_t(p & 0xFFFFu)), float(int16_t((p >> 16) & 0xFFFFu))) / 32767.0f,
                 -1.0f, 1.0f);
}

SUMI_CTX inline uint32_t packHalf2x16(const vec2& v) {
    return uint32_t(floatToHalfBits(v.x)) | (uint32_t(floatToHalfBits(v.y)) << 16);
}

SUMI_CTX inline vec2 unpackHalf2x16(uint32_t p) {
    return vec2(halfBitsToFloat(uint16_t(p & 0xFFFFu)), halfBitsToFloat(uint16_t(p >> 16)));
}

// RGB10A2 unorm (matches VK_FORMAT_A2R10G10B10_UNORM_PACK32 bit layout:
// R in bits 0-9, G in 10-19, B in 20-29, A in 30-31).
SUMI_CTX inline uint32_t packRGB10A2(const vec4& v) {
    vec4 c = clamp(v, 0.0f, 1.0f);
    uint32_t r = uint32_t(round(c.x * 1023.0f));
    uint32_t g = uint32_t(round(c.y * 1023.0f));
    uint32_t b = uint32_t(round(c.z * 1023.0f));
    uint32_t a = uint32_t(round(c.w * 3.0f));
    return r | (g << 10) | (b << 20) | (a << 30);
}

SUMI_CTX inline vec4 unpackRGB10A2(uint32_t p) {
    return vec4(float(p & 0x3FFu), float((p >> 10) & 0x3FFu),
                float((p >> 20) & 0x3FFu), float((p >> 30) & 0x3u))
         / vec4(1023.0f, 1023.0f, 1023.0f, 3.0f);
}

} // namespace sumi
