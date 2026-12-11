/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_integer.h
 * @brief Integer vector types (ivec2/3/4, uvec2/3/4) for grids, clusters,
 *        bitmasks and lattice hashing. Included by sumi.h.
 *
 * Conversions from float vectors truncate toward zero (GLSL-style).
 * ivec <-> uvec conversions reinterpret the 32-bit pattern.
 *
 * On Metal these are native metal::intN/uintN aliases (sumi_platform.h);
 * MSL provides the arithmetic and min/max/clamp/abs/dot surface.
 */

#pragma once
#include "sumi.h"

#if !SUMI_USE_NATIVE_TYPES

namespace sumi {

struct uvec2;
struct uvec3;
struct uvec4;

namespace detail {
// Defined shift semantics: signed left shift goes through unsigned (wrapping,
// GLSL-style); shift counts are masked to [0,31] so no shift is ever UB.
SUMI_CTX inline int32_t ishl(int32_t x, int32_t sh) { return int32_t(uint32_t(x) << (uint32_t(sh) & 31u)); }
SUMI_CTX inline uint32_t ushl(uint32_t x, uint32_t sh) { return x << (sh & 31u); }
SUMI_CTX inline uint32_t ushr(uint32_t x, uint32_t sh) { return x >> (sh & 31u); }
} // namespace detail

// =================================================================================================
// Signed integer vectors
// =================================================================================================

struct ivec2 {
    int32_t x, y;

    SUMI_CTX ivec2() : x(0), y(0) {}
    SUMI_CTX explicit ivec2(int32_t s) : x(s), y(s) {}
    SUMI_CTX ivec2(int32_t _x, int32_t _y) : x(_x), y(_y) {}
    SUMI_CTX explicit ivec2(const vec2& v) : x(int32_t(v.x)), y(int32_t(v.y)) {}
    SUMI_CTX ivec2(const uvec2& v);

    SUMI_CTX int32_t& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const int32_t& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }

    SUMI_CTX operator vec2() const { return vec2(float(x), float(y)); }

    SUMI_CTX ivec2 operator-() const { return ivec2(-x, -y); }
    SUMI_CTX ivec2 operator+(const ivec2& v) const { return ivec2(x+v.x, y+v.y); }
    SUMI_CTX ivec2 operator-(const ivec2& v) const { return ivec2(x-v.x, y-v.y); }
    SUMI_CTX ivec2 operator*(const ivec2& v) const { return ivec2(x*v.x, y*v.y); }
    SUMI_CTX ivec2 operator/(const ivec2& v) const { return ivec2(x/v.x, y/v.y); }
    SUMI_CTX ivec2 operator%(const ivec2& v) const { return ivec2(x%v.x, y%v.y); }
    SUMI_CTX ivec2 operator+(int32_t s) const { return ivec2(x+s, y+s); }
    SUMI_CTX ivec2 operator-(int32_t s) const { return ivec2(x-s, y-s); }
    SUMI_CTX ivec2 operator*(int32_t s) const { return ivec2(x*s, y*s); }
    SUMI_CTX ivec2 operator/(int32_t s) const { return ivec2(x/s, y/s); }
    SUMI_CTX ivec2 operator%(int32_t s) const { return ivec2(x%s, y%s); }
    SUMI_CTX bool operator==(const ivec2& v) const { return x == v.x && y == v.y; }
    SUMI_CTX bool operator!=(const ivec2& v) const { return !(*this == v); }

    SUMI_CTX ivec2& operator+=(const ivec2& v) { x+=v.x; y+=v.y; return *this; }
    SUMI_CTX ivec2& operator-=(const ivec2& v) { x-=v.x; y-=v.y; return *this; }
    SUMI_CTX ivec2& operator*=(const ivec2& v) { x*=v.x; y*=v.y; return *this; }
    SUMI_CTX ivec2& operator/=(const ivec2& v) { x/=v.x; y/=v.y; return *this; }
    SUMI_CTX ivec2& operator%=(const ivec2& v) { x%=v.x; y%=v.y; return *this; }
    SUMI_CTX ivec2& operator+=(int32_t s) { x+=s; y+=s; return *this; }
    SUMI_CTX ivec2& operator-=(int32_t s) { x-=s; y-=s; return *this; }
    SUMI_CTX ivec2& operator*=(int32_t s) { x*=s; y*=s; return *this; }
    SUMI_CTX ivec2& operator/=(int32_t s) { x/=s; y/=s; return *this; }
    SUMI_CTX ivec2& operator%=(int32_t s) { x%=s; y%=s; return *this; }

    SUMI_CTX ivec2 operator&(const ivec2& v) const { return ivec2(x&v.x, y&v.y); }
    SUMI_CTX ivec2 operator|(const ivec2& v) const { return ivec2(x|v.x, y|v.y); }
    SUMI_CTX ivec2 operator^(const ivec2& v) const { return ivec2(x^v.x, y^v.y); }
    SUMI_CTX ivec2 operator~() const { return ivec2(~x, ~y); }
    SUMI_CTX ivec2 operator<<(int32_t s) const { return ivec2(detail::ishl(x, s), detail::ishl(y, s)); }
    SUMI_CTX ivec2 operator>>(int32_t s) const { return ivec2(x>>s, y>>s); }
    SUMI_CTX ivec2 operator<<(const ivec2& v) const { return ivec2(detail::ishl(x, v.x), detail::ishl(y, v.y)); }
    SUMI_CTX ivec2 operator>>(const ivec2& v) const { return ivec2(x>>v.x, y>>v.y); }
    SUMI_CTX ivec2& operator&=(const ivec2& v) { x&=v.x; y&=v.y; return *this; }
    SUMI_CTX ivec2& operator|=(const ivec2& v) { x|=v.x; y|=v.y; return *this; }
    SUMI_CTX ivec2& operator^=(const ivec2& v) { x^=v.x; y^=v.y; return *this; }
    SUMI_CTX ivec2& operator<<=(int32_t s) { x = detail::ishl(x, s); y = detail::ishl(y, s); return *this; }
    SUMI_CTX ivec2& operator>>=(int32_t s) { x>>=s; y>>=s; return *this; }

    SUMI_CTX ivec2 xy() const { return ivec2(x, y); }
    SUMI_CTX ivec2 yx() const { return ivec2(y, x); }
};

struct ivec3 {
    int32_t x, y, z;

    SUMI_CTX ivec3() : x(0), y(0), z(0) {}
    SUMI_CTX explicit ivec3(int32_t s) : x(s), y(s), z(s) {}
    SUMI_CTX ivec3(int32_t _x, int32_t _y, int32_t _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX explicit ivec3(const vec3& v) : x(int32_t(v.x)), y(int32_t(v.y)), z(int32_t(v.z)) {}
    SUMI_CTX ivec3(const ivec2& v, int32_t _z) : x(v.x), y(v.y), z(_z) {}
    SUMI_CTX ivec3(int32_t _x, const ivec2& v) : x(_x), y(v.x), z(v.y) {}
    SUMI_CTX ivec3(const uvec3& v);

    SUMI_CTX int32_t& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const int32_t& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }

    SUMI_CTX operator vec3() const { return vec3(float(x), float(y), float(z)); }

    SUMI_CTX ivec3 operator-() const { return ivec3(-x, -y, -z); }
    SUMI_CTX ivec3 operator+(const ivec3& v) const { return ivec3(x+v.x, y+v.y, z+v.z); }
    SUMI_CTX ivec3 operator-(const ivec3& v) const { return ivec3(x-v.x, y-v.y, z-v.z); }
    SUMI_CTX ivec3 operator*(const ivec3& v) const { return ivec3(x*v.x, y*v.y, z*v.z); }
    SUMI_CTX ivec3 operator/(const ivec3& v) const { return ivec3(x/v.x, y/v.y, z/v.z); }
    SUMI_CTX ivec3 operator%(const ivec3& v) const { return ivec3(x%v.x, y%v.y, z%v.z); }
    SUMI_CTX ivec3 operator+(int32_t s) const { return ivec3(x+s, y+s, z+s); }
    SUMI_CTX ivec3 operator-(int32_t s) const { return ivec3(x-s, y-s, z-s); }
    SUMI_CTX ivec3 operator*(int32_t s) const { return ivec3(x*s, y*s, z*s); }
    SUMI_CTX ivec3 operator/(int32_t s) const { return ivec3(x/s, y/s, z/s); }
    SUMI_CTX ivec3 operator%(int32_t s) const { return ivec3(x%s, y%s, z%s); }
    SUMI_CTX bool operator==(const ivec3& v) const { return x == v.x && y == v.y && z == v.z; }
    SUMI_CTX bool operator!=(const ivec3& v) const { return !(*this == v); }

    SUMI_CTX ivec3& operator+=(const ivec3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    SUMI_CTX ivec3& operator-=(const ivec3& v) { x-=v.x; y-=v.y; z-=v.z; return *this; }
    SUMI_CTX ivec3& operator*=(const ivec3& v) { x*=v.x; y*=v.y; z*=v.z; return *this; }
    SUMI_CTX ivec3& operator/=(const ivec3& v) { x/=v.x; y/=v.y; z/=v.z; return *this; }
    SUMI_CTX ivec3& operator%=(const ivec3& v) { x%=v.x; y%=v.y; z%=v.z; return *this; }
    SUMI_CTX ivec3& operator+=(int32_t s) { x+=s; y+=s; z+=s; return *this; }
    SUMI_CTX ivec3& operator-=(int32_t s) { x-=s; y-=s; z-=s; return *this; }
    SUMI_CTX ivec3& operator*=(int32_t s) { x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX ivec3& operator/=(int32_t s) { x/=s; y/=s; z/=s; return *this; }
    SUMI_CTX ivec3& operator%=(int32_t s) { x%=s; y%=s; z%=s; return *this; }

    SUMI_CTX ivec3 operator&(const ivec3& v) const { return ivec3(x&v.x, y&v.y, z&v.z); }
    SUMI_CTX ivec3 operator|(const ivec3& v) const { return ivec3(x|v.x, y|v.y, z|v.z); }
    SUMI_CTX ivec3 operator^(const ivec3& v) const { return ivec3(x^v.x, y^v.y, z^v.z); }
    SUMI_CTX ivec3 operator~() const { return ivec3(~x, ~y, ~z); }
    SUMI_CTX ivec3 operator<<(int32_t s) const { return ivec3(detail::ishl(x, s), detail::ishl(y, s), detail::ishl(z, s)); }
    SUMI_CTX ivec3 operator>>(int32_t s) const { return ivec3(x>>s, y>>s, z>>s); }
    SUMI_CTX ivec3 operator<<(const ivec3& v) const { return ivec3(detail::ishl(x, v.x), detail::ishl(y, v.y), detail::ishl(z, v.z)); }
    SUMI_CTX ivec3 operator>>(const ivec3& v) const { return ivec3(x>>v.x, y>>v.y, z>>v.z); }
    SUMI_CTX ivec3& operator&=(const ivec3& v) { x&=v.x; y&=v.y; z&=v.z; return *this; }
    SUMI_CTX ivec3& operator|=(const ivec3& v) { x|=v.x; y|=v.y; z|=v.z; return *this; }
    SUMI_CTX ivec3& operator^=(const ivec3& v) { x^=v.x; y^=v.y; z^=v.z; return *this; }
    SUMI_CTX ivec3& operator<<=(int32_t s) { x = detail::ishl(x, s); y = detail::ishl(y, s); z = detail::ishl(z, s); return *this; }
    SUMI_CTX ivec3& operator>>=(int32_t s) { x>>=s; y>>=s; z>>=s; return *this; }

    SUMI_CTX ivec2 xy() const { return ivec2(x, y); }
    SUMI_CTX ivec2 xz() const { return ivec2(x, z); }
    SUMI_CTX ivec2 yz() const { return ivec2(y, z); }
    SUMI_CTX ivec3 xyz() const { return ivec3(x, y, z); }
    SUMI_CTX ivec3 zyx() const { return ivec3(z, y, x); }
};

struct ivec4 {
    int32_t x, y, z, w;

    SUMI_CTX ivec4() : x(0), y(0), z(0), w(0) {}
    SUMI_CTX explicit ivec4(int32_t s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX ivec4(int32_t _x, int32_t _y, int32_t _z, int32_t _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX explicit ivec4(const vec4& v) : x(int32_t(v.x)), y(int32_t(v.y)), z(int32_t(v.z)), w(int32_t(v.w)) {}
    SUMI_CTX ivec4(const ivec3& v, int32_t _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX ivec4(int32_t _x, const ivec3& v) : x(_x), y(v.x), z(v.y), w(v.z) {}
    SUMI_CTX ivec4(const ivec2& v, int32_t _z, int32_t _w) : x(v.x), y(v.y), z(_z), w(_w) {}
    SUMI_CTX ivec4(int32_t _x, int32_t _y, const ivec2& v) : x(_x), y(_y), z(v.x), w(v.y) {}
    SUMI_CTX ivec4(const ivec2& xy, const ivec2& zw) : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}
    SUMI_CTX ivec4(const uvec4& v);

    SUMI_CTX int32_t& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const int32_t& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }

    SUMI_CTX operator vec4() const { return vec4(float(x), float(y), float(z), float(w)); }

    SUMI_CTX ivec4 operator-() const { return ivec4(-x, -y, -z, -w); }
    SUMI_CTX ivec4 operator+(const ivec4& v) const { return ivec4(x+v.x, y+v.y, z+v.z, w+v.w); }
    SUMI_CTX ivec4 operator-(const ivec4& v) const { return ivec4(x-v.x, y-v.y, z-v.z, w-v.w); }
    SUMI_CTX ivec4 operator*(const ivec4& v) const { return ivec4(x*v.x, y*v.y, z*v.z, w*v.w); }
    SUMI_CTX ivec4 operator/(const ivec4& v) const { return ivec4(x/v.x, y/v.y, z/v.z, w/v.w); }
    SUMI_CTX ivec4 operator%(const ivec4& v) const { return ivec4(x%v.x, y%v.y, z%v.z, w%v.w); }
    SUMI_CTX ivec4 operator+(int32_t s) const { return ivec4(x+s, y+s, z+s, w+s); }
    SUMI_CTX ivec4 operator-(int32_t s) const { return ivec4(x-s, y-s, z-s, w-s); }
    SUMI_CTX ivec4 operator*(int32_t s) const { return ivec4(x*s, y*s, z*s, w*s); }
    SUMI_CTX ivec4 operator/(int32_t s) const { return ivec4(x/s, y/s, z/s, w/s); }
    SUMI_CTX ivec4 operator%(int32_t s) const { return ivec4(x%s, y%s, z%s, w%s); }
    SUMI_CTX bool operator==(const ivec4& v) const { return x == v.x && y == v.y && z == v.z && w == v.w; }
    SUMI_CTX bool operator!=(const ivec4& v) const { return !(*this == v); }

    SUMI_CTX ivec4& operator+=(const ivec4& v) { x+=v.x; y+=v.y; z+=v.z; w+=v.w; return *this; }
    SUMI_CTX ivec4& operator-=(const ivec4& v) { x-=v.x; y-=v.y; z-=v.z; w-=v.w; return *this; }
    SUMI_CTX ivec4& operator*=(const ivec4& v) { x*=v.x; y*=v.y; z*=v.z; w*=v.w; return *this; }
    SUMI_CTX ivec4& operator/=(const ivec4& v) { x/=v.x; y/=v.y; z/=v.z; w/=v.w; return *this; }
    SUMI_CTX ivec4& operator%=(const ivec4& v) { x%=v.x; y%=v.y; z%=v.z; w%=v.w; return *this; }
    SUMI_CTX ivec4& operator+=(int32_t s) { x+=s; y+=s; z+=s; w+=s; return *this; }
    SUMI_CTX ivec4& operator-=(int32_t s) { x-=s; y-=s; z-=s; w-=s; return *this; }
    SUMI_CTX ivec4& operator*=(int32_t s) { x*=s; y*=s; z*=s; w*=s; return *this; }
    SUMI_CTX ivec4& operator/=(int32_t s) { x/=s; y/=s; z/=s; w/=s; return *this; }
    SUMI_CTX ivec4& operator%=(int32_t s) { x%=s; y%=s; z%=s; w%=s; return *this; }

    SUMI_CTX ivec4 operator&(const ivec4& v) const { return ivec4(x&v.x, y&v.y, z&v.z, w&v.w); }
    SUMI_CTX ivec4 operator|(const ivec4& v) const { return ivec4(x|v.x, y|v.y, z|v.z, w|v.w); }
    SUMI_CTX ivec4 operator^(const ivec4& v) const { return ivec4(x^v.x, y^v.y, z^v.z, w^v.w); }
    SUMI_CTX ivec4 operator~() const { return ivec4(~x, ~y, ~z, ~w); }
    SUMI_CTX ivec4 operator<<(int32_t s) const { return ivec4(detail::ishl(x, s), detail::ishl(y, s), detail::ishl(z, s), detail::ishl(w, s)); }
    SUMI_CTX ivec4 operator>>(int32_t s) const { return ivec4(x>>s, y>>s, z>>s, w>>s); }
    SUMI_CTX ivec4 operator<<(const ivec4& v) const { return ivec4(detail::ishl(x, v.x), detail::ishl(y, v.y), detail::ishl(z, v.z), detail::ishl(w, v.w)); }
    SUMI_CTX ivec4 operator>>(const ivec4& v) const { return ivec4(x>>v.x, y>>v.y, z>>v.z, w>>v.w); }
    SUMI_CTX ivec4& operator&=(const ivec4& v) { x&=v.x; y&=v.y; z&=v.z; w&=v.w; return *this; }
    SUMI_CTX ivec4& operator|=(const ivec4& v) { x|=v.x; y|=v.y; z|=v.z; w|=v.w; return *this; }
    SUMI_CTX ivec4& operator^=(const ivec4& v) { x^=v.x; y^=v.y; z^=v.z; w^=v.w; return *this; }
    SUMI_CTX ivec4& operator<<=(int32_t s) { x = detail::ishl(x, s); y = detail::ishl(y, s); z = detail::ishl(z, s); w = detail::ishl(w, s); return *this; }
    SUMI_CTX ivec4& operator>>=(int32_t s) { x>>=s; y>>=s; z>>=s; w>>=s; return *this; }

    SUMI_CTX ivec3 xyz() const { return ivec3(x, y, z); }
    SUMI_CTX ivec2 xy() const { return ivec2(x, y); }
    SUMI_CTX ivec2 zw() const { return ivec2(z, w); }
};

// =================================================================================================
// Unsigned integer vectors
// =================================================================================================

struct uvec2 {
    uint32_t x, y;

    SUMI_CTX uvec2() : x(0), y(0) {}
    SUMI_CTX explicit uvec2(uint32_t s) : x(s), y(s) {}
    SUMI_CTX uvec2(uint32_t _x, uint32_t _y) : x(_x), y(_y) {}
    SUMI_CTX explicit uvec2(const vec2& v)
        : x(uint32_t(int32_t(v.x))), y(uint32_t(int32_t(v.y))) {}
    SUMI_CTX uvec2(const ivec2& v);

    SUMI_CTX uint32_t& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const uint32_t& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }

    SUMI_CTX operator vec2() const { return vec2(float(x), float(y)); }

    SUMI_CTX uvec2 operator+(const uvec2& v) const { return uvec2(x+v.x, y+v.y); }
    SUMI_CTX uvec2 operator-(const uvec2& v) const { return uvec2(x-v.x, y-v.y); }
    SUMI_CTX uvec2 operator*(const uvec2& v) const { return uvec2(x*v.x, y*v.y); }
    SUMI_CTX uvec2 operator/(const uvec2& v) const { return uvec2(x/v.x, y/v.y); }
    SUMI_CTX uvec2 operator%(const uvec2& v) const { return uvec2(x%v.x, y%v.y); }
    SUMI_CTX uvec2 operator+(uint32_t s) const { return uvec2(x+s, y+s); }
    SUMI_CTX uvec2 operator-(uint32_t s) const { return uvec2(x-s, y-s); }
    SUMI_CTX uvec2 operator*(uint32_t s) const { return uvec2(x*s, y*s); }
    SUMI_CTX uvec2 operator/(uint32_t s) const { return uvec2(x/s, y/s); }
    SUMI_CTX uvec2 operator%(uint32_t s) const { return uvec2(x%s, y%s); }
    SUMI_CTX bool operator==(const uvec2& v) const { return x == v.x && y == v.y; }
    SUMI_CTX bool operator!=(const uvec2& v) const { return !(*this == v); }

    SUMI_CTX uvec2& operator+=(const uvec2& v) { x+=v.x; y+=v.y; return *this; }
    SUMI_CTX uvec2& operator-=(const uvec2& v) { x-=v.x; y-=v.y; return *this; }
    SUMI_CTX uvec2& operator*=(const uvec2& v) { x*=v.x; y*=v.y; return *this; }
    SUMI_CTX uvec2& operator/=(const uvec2& v) { x/=v.x; y/=v.y; return *this; }
    SUMI_CTX uvec2& operator%=(const uvec2& v) { x%=v.x; y%=v.y; return *this; }
    SUMI_CTX uvec2& operator+=(uint32_t s) { x+=s; y+=s; return *this; }
    SUMI_CTX uvec2& operator-=(uint32_t s) { x-=s; y-=s; return *this; }
    SUMI_CTX uvec2& operator*=(uint32_t s) { x*=s; y*=s; return *this; }
    SUMI_CTX uvec2& operator/=(uint32_t s) { x/=s; y/=s; return *this; }
    SUMI_CTX uvec2& operator%=(uint32_t s) { x%=s; y%=s; return *this; }

    SUMI_CTX uvec2 operator&(const uvec2& v) const { return uvec2(x&v.x, y&v.y); }
    SUMI_CTX uvec2 operator|(const uvec2& v) const { return uvec2(x|v.x, y|v.y); }
    SUMI_CTX uvec2 operator^(const uvec2& v) const { return uvec2(x^v.x, y^v.y); }
    SUMI_CTX uvec2 operator~() const { return uvec2(~x, ~y); }
    SUMI_CTX uvec2 operator<<(uint32_t s) const { return uvec2(detail::ushl(x, s), detail::ushl(y, s)); }
    SUMI_CTX uvec2 operator>>(uint32_t s) const { return uvec2(detail::ushr(x, s), detail::ushr(y, s)); }
    SUMI_CTX uvec2 operator<<(const uvec2& v) const { return uvec2(detail::ushl(x, v.x), detail::ushl(y, v.y)); }
    SUMI_CTX uvec2 operator>>(const uvec2& v) const { return uvec2(detail::ushr(x, v.x), detail::ushr(y, v.y)); }
    SUMI_CTX uvec2& operator&=(const uvec2& v) { x&=v.x; y&=v.y; return *this; }
    SUMI_CTX uvec2& operator|=(const uvec2& v) { x|=v.x; y|=v.y; return *this; }
    SUMI_CTX uvec2& operator^=(const uvec2& v) { x^=v.x; y^=v.y; return *this; }
    SUMI_CTX uvec2& operator<<=(uint32_t s) { x = detail::ushl(x, s); y = detail::ushl(y, s); return *this; }
    SUMI_CTX uvec2& operator>>=(uint32_t s) { x = detail::ushr(x, s); y = detail::ushr(y, s); return *this; }

    SUMI_CTX uvec2 xy() const { return uvec2(x, y); }
    SUMI_CTX uvec2 yx() const { return uvec2(y, x); }
};

struct uvec3 {
    uint32_t x, y, z;

    SUMI_CTX uvec3() : x(0), y(0), z(0) {}
    SUMI_CTX explicit uvec3(uint32_t s) : x(s), y(s), z(s) {}
    SUMI_CTX uvec3(uint32_t _x, uint32_t _y, uint32_t _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX explicit uvec3(const vec3& v)
        : x(uint32_t(int32_t(v.x))), y(uint32_t(int32_t(v.y))), z(uint32_t(int32_t(v.z))) {}
    SUMI_CTX uvec3(const uvec2& v, uint32_t _z) : x(v.x), y(v.y), z(_z) {}
    SUMI_CTX uvec3(uint32_t _x, const uvec2& v) : x(_x), y(v.x), z(v.y) {}
    SUMI_CTX uvec3(const ivec3& v);

    SUMI_CTX uint32_t& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const uint32_t& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }

    SUMI_CTX operator vec3() const { return vec3(float(x), float(y), float(z)); }

    SUMI_CTX uvec3 operator+(const uvec3& v) const { return uvec3(x+v.x, y+v.y, z+v.z); }
    SUMI_CTX uvec3 operator-(const uvec3& v) const { return uvec3(x-v.x, y-v.y, z-v.z); }
    SUMI_CTX uvec3 operator*(const uvec3& v) const { return uvec3(x*v.x, y*v.y, z*v.z); }
    SUMI_CTX uvec3 operator/(const uvec3& v) const { return uvec3(x/v.x, y/v.y, z/v.z); }
    SUMI_CTX uvec3 operator%(const uvec3& v) const { return uvec3(x%v.x, y%v.y, z%v.z); }
    SUMI_CTX uvec3 operator+(uint32_t s) const { return uvec3(x+s, y+s, z+s); }
    SUMI_CTX uvec3 operator-(uint32_t s) const { return uvec3(x-s, y-s, z-s); }
    SUMI_CTX uvec3 operator*(uint32_t s) const { return uvec3(x*s, y*s, z*s); }
    SUMI_CTX uvec3 operator/(uint32_t s) const { return uvec3(x/s, y/s, z/s); }
    SUMI_CTX uvec3 operator%(uint32_t s) const { return uvec3(x%s, y%s, z%s); }
    SUMI_CTX bool operator==(const uvec3& v) const { return x == v.x && y == v.y && z == v.z; }
    SUMI_CTX bool operator!=(const uvec3& v) const { return !(*this == v); }

    SUMI_CTX uvec3& operator+=(const uvec3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    SUMI_CTX uvec3& operator-=(const uvec3& v) { x-=v.x; y-=v.y; z-=v.z; return *this; }
    SUMI_CTX uvec3& operator*=(const uvec3& v) { x*=v.x; y*=v.y; z*=v.z; return *this; }
    SUMI_CTX uvec3& operator/=(const uvec3& v) { x/=v.x; y/=v.y; z/=v.z; return *this; }
    SUMI_CTX uvec3& operator%=(const uvec3& v) { x%=v.x; y%=v.y; z%=v.z; return *this; }
    SUMI_CTX uvec3& operator+=(uint32_t s) { x+=s; y+=s; z+=s; return *this; }
    SUMI_CTX uvec3& operator-=(uint32_t s) { x-=s; y-=s; z-=s; return *this; }
    SUMI_CTX uvec3& operator*=(uint32_t s) { x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX uvec3& operator/=(uint32_t s) { x/=s; y/=s; z/=s; return *this; }
    SUMI_CTX uvec3& operator%=(uint32_t s) { x%=s; y%=s; z%=s; return *this; }

    SUMI_CTX uvec3 operator&(const uvec3& v) const { return uvec3(x&v.x, y&v.y, z&v.z); }
    SUMI_CTX uvec3 operator|(const uvec3& v) const { return uvec3(x|v.x, y|v.y, z|v.z); }
    SUMI_CTX uvec3 operator^(const uvec3& v) const { return uvec3(x^v.x, y^v.y, z^v.z); }
    SUMI_CTX uvec3 operator~() const { return uvec3(~x, ~y, ~z); }
    SUMI_CTX uvec3 operator<<(uint32_t s) const { return uvec3(detail::ushl(x, s), detail::ushl(y, s), detail::ushl(z, s)); }
    SUMI_CTX uvec3 operator>>(uint32_t s) const { return uvec3(detail::ushr(x, s), detail::ushr(y, s), detail::ushr(z, s)); }
    SUMI_CTX uvec3 operator<<(const uvec3& v) const { return uvec3(detail::ushl(x, v.x), detail::ushl(y, v.y), detail::ushl(z, v.z)); }
    SUMI_CTX uvec3 operator>>(const uvec3& v) const { return uvec3(detail::ushr(x, v.x), detail::ushr(y, v.y), detail::ushr(z, v.z)); }
    SUMI_CTX uvec3& operator&=(const uvec3& v) { x&=v.x; y&=v.y; z&=v.z; return *this; }
    SUMI_CTX uvec3& operator|=(const uvec3& v) { x|=v.x; y|=v.y; z|=v.z; return *this; }
    SUMI_CTX uvec3& operator^=(const uvec3& v) { x^=v.x; y^=v.y; z^=v.z; return *this; }
    SUMI_CTX uvec3& operator<<=(uint32_t s) { x = detail::ushl(x, s); y = detail::ushl(y, s); z = detail::ushl(z, s); return *this; }
    SUMI_CTX uvec3& operator>>=(uint32_t s) { x = detail::ushr(x, s); y = detail::ushr(y, s); z = detail::ushr(z, s); return *this; }

    SUMI_CTX uvec2 xy() const { return uvec2(x, y); }
    SUMI_CTX uvec2 xz() const { return uvec2(x, z); }
    SUMI_CTX uvec2 yz() const { return uvec2(y, z); }
    SUMI_CTX uvec3 xyz() const { return uvec3(x, y, z); }
    SUMI_CTX uvec3 zyx() const { return uvec3(z, y, x); }
};

struct uvec4 {
    uint32_t x, y, z, w;

    SUMI_CTX uvec4() : x(0), y(0), z(0), w(0) {}
    SUMI_CTX explicit uvec4(uint32_t s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX uvec4(uint32_t _x, uint32_t _y, uint32_t _z, uint32_t _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX explicit uvec4(const vec4& v)
        : x(uint32_t(int32_t(v.x))), y(uint32_t(int32_t(v.y))),
          z(uint32_t(int32_t(v.z))), w(uint32_t(int32_t(v.w))) {}
    SUMI_CTX uvec4(const uvec3& v, uint32_t _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX uvec4(uint32_t _x, const uvec3& v) : x(_x), y(v.x), z(v.y), w(v.z) {}
    SUMI_CTX uvec4(const uvec2& v, uint32_t _z, uint32_t _w) : x(v.x), y(v.y), z(_z), w(_w) {}
    SUMI_CTX uvec4(uint32_t _x, uint32_t _y, const uvec2& v) : x(_x), y(_y), z(v.x), w(v.y) {}
    SUMI_CTX uvec4(const uvec2& xy, const uvec2& zw) : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}
    SUMI_CTX uvec4(const ivec4& v);

    SUMI_CTX uint32_t& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const uint32_t& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }

    SUMI_CTX operator vec4() const { return vec4(float(x), float(y), float(z), float(w)); }

    SUMI_CTX uvec4 operator+(const uvec4& v) const { return uvec4(x+v.x, y+v.y, z+v.z, w+v.w); }
    SUMI_CTX uvec4 operator-(const uvec4& v) const { return uvec4(x-v.x, y-v.y, z-v.z, w-v.w); }
    SUMI_CTX uvec4 operator*(const uvec4& v) const { return uvec4(x*v.x, y*v.y, z*v.z, w*v.w); }
    SUMI_CTX uvec4 operator/(const uvec4& v) const { return uvec4(x/v.x, y/v.y, z/v.z, w/v.w); }
    SUMI_CTX uvec4 operator%(const uvec4& v) const { return uvec4(x%v.x, y%v.y, z%v.z, w%v.w); }
    SUMI_CTX uvec4 operator+(uint32_t s) const { return uvec4(x+s, y+s, z+s, w+s); }
    SUMI_CTX uvec4 operator-(uint32_t s) const { return uvec4(x-s, y-s, z-s, w-s); }
    SUMI_CTX uvec4 operator*(uint32_t s) const { return uvec4(x*s, y*s, z*s, w*s); }
    SUMI_CTX uvec4 operator/(uint32_t s) const { return uvec4(x/s, y/s, z/s, w/s); }
    SUMI_CTX uvec4 operator%(uint32_t s) const { return uvec4(x%s, y%s, z%s, w%s); }
    SUMI_CTX bool operator==(const uvec4& v) const { return x == v.x && y == v.y && z == v.z && w == v.w; }
    SUMI_CTX bool operator!=(const uvec4& v) const { return !(*this == v); }

    SUMI_CTX uvec4& operator+=(const uvec4& v) { x+=v.x; y+=v.y; z+=v.z; w+=v.w; return *this; }
    SUMI_CTX uvec4& operator-=(const uvec4& v) { x-=v.x; y-=v.y; z-=v.z; w-=v.w; return *this; }
    SUMI_CTX uvec4& operator*=(const uvec4& v) { x*=v.x; y*=v.y; z*=v.z; w*=v.w; return *this; }
    SUMI_CTX uvec4& operator/=(const uvec4& v) { x/=v.x; y/=v.y; z/=v.z; w/=v.w; return *this; }
    SUMI_CTX uvec4& operator%=(const uvec4& v) { x%=v.x; y%=v.y; z%=v.z; w%=v.w; return *this; }
    SUMI_CTX uvec4& operator+=(uint32_t s) { x+=s; y+=s; z+=s; w+=s; return *this; }
    SUMI_CTX uvec4& operator-=(uint32_t s) { x-=s; y-=s; z-=s; w-=s; return *this; }
    SUMI_CTX uvec4& operator*=(uint32_t s) { x*=s; y*=s; z*=s; w*=s; return *this; }
    SUMI_CTX uvec4& operator/=(uint32_t s) { x/=s; y/=s; z/=s; w/=s; return *this; }
    SUMI_CTX uvec4& operator%=(uint32_t s) { x%=s; y%=s; z%=s; w%=s; return *this; }

    SUMI_CTX uvec4 operator&(const uvec4& v) const { return uvec4(x&v.x, y&v.y, z&v.z, w&v.w); }
    SUMI_CTX uvec4 operator|(const uvec4& v) const { return uvec4(x|v.x, y|v.y, z|v.z, w|v.w); }
    SUMI_CTX uvec4 operator^(const uvec4& v) const { return uvec4(x^v.x, y^v.y, z^v.z, w^v.w); }
    SUMI_CTX uvec4 operator~() const { return uvec4(~x, ~y, ~z, ~w); }
    SUMI_CTX uvec4 operator<<(uint32_t s) const { return uvec4(detail::ushl(x, s), detail::ushl(y, s), detail::ushl(z, s), detail::ushl(w, s)); }
    SUMI_CTX uvec4 operator>>(uint32_t s) const { return uvec4(detail::ushr(x, s), detail::ushr(y, s), detail::ushr(z, s), detail::ushr(w, s)); }
    SUMI_CTX uvec4 operator<<(const uvec4& v) const { return uvec4(detail::ushl(x, v.x), detail::ushl(y, v.y), detail::ushl(z, v.z), detail::ushl(w, v.w)); }
    SUMI_CTX uvec4 operator>>(const uvec4& v) const { return uvec4(detail::ushr(x, v.x), detail::ushr(y, v.y), detail::ushr(z, v.z), detail::ushr(w, v.w)); }
    SUMI_CTX uvec4& operator&=(const uvec4& v) { x&=v.x; y&=v.y; z&=v.z; w&=v.w; return *this; }
    SUMI_CTX uvec4& operator|=(const uvec4& v) { x|=v.x; y|=v.y; z|=v.z; w|=v.w; return *this; }
    SUMI_CTX uvec4& operator^=(const uvec4& v) { x^=v.x; y^=v.y; z^=v.z; w^=v.w; return *this; }
    SUMI_CTX uvec4& operator<<=(uint32_t s) { x = detail::ushl(x, s); y = detail::ushl(y, s); z = detail::ushl(z, s); w = detail::ushl(w, s); return *this; }
    SUMI_CTX uvec4& operator>>=(uint32_t s) { x = detail::ushr(x, s); y = detail::ushr(y, s); z = detail::ushr(z, s); w = detail::ushr(w, s); return *this; }

    SUMI_CTX uvec3 xyz() const { return uvec3(x, y, z); }
    SUMI_CTX uvec2 xy() const { return uvec2(x, y); }
    SUMI_CTX uvec2 zw() const { return uvec2(z, w); }
};

// =================================================================================================
// Cross-family converting constructors (reinterpret the 32-bit pattern)
// =================================================================================================

SUMI_CTX inline ivec2::ivec2(const uvec2& v) : x(int32_t(v.x)), y(int32_t(v.y)) {}
SUMI_CTX inline ivec3::ivec3(const uvec3& v) : x(int32_t(v.x)), y(int32_t(v.y)), z(int32_t(v.z)) {}
SUMI_CTX inline ivec4::ivec4(const uvec4& v) : x(int32_t(v.x)), y(int32_t(v.y)), z(int32_t(v.z)), w(int32_t(v.w)) {}
SUMI_CTX inline uvec2::uvec2(const ivec2& v) : x(uint32_t(v.x)), y(uint32_t(v.y)) {}
SUMI_CTX inline uvec3::uvec3(const ivec3& v) : x(uint32_t(v.x)), y(uint32_t(v.y)), z(uint32_t(v.z)) {}
SUMI_CTX inline uvec4::uvec4(const ivec4& v) : x(uint32_t(v.x)), y(uint32_t(v.y)), z(uint32_t(v.z)), w(uint32_t(v.w)) {}

// =================================================================================================
// Scalar-left operators
// =================================================================================================

inline SUMI_CTX ivec2 operator*(int32_t s, const ivec2& v) { return v * s; }
inline SUMI_CTX ivec3 operator*(int32_t s, const ivec3& v) { return v * s; }
inline SUMI_CTX ivec4 operator*(int32_t s, const ivec4& v) { return v * s; }
inline SUMI_CTX ivec2 operator+(int32_t s, const ivec2& v) { return v + s; }
inline SUMI_CTX ivec3 operator+(int32_t s, const ivec3& v) { return v + s; }
inline SUMI_CTX ivec4 operator+(int32_t s, const ivec4& v) { return v + s; }
inline SUMI_CTX ivec2 operator-(int32_t s, const ivec2& v) { return ivec2(s-v.x, s-v.y); }
inline SUMI_CTX ivec3 operator-(int32_t s, const ivec3& v) { return ivec3(s-v.x, s-v.y, s-v.z); }
inline SUMI_CTX ivec4 operator-(int32_t s, const ivec4& v) { return ivec4(s-v.x, s-v.y, s-v.z, s-v.w); }
inline SUMI_CTX uvec2 operator*(uint32_t s, const uvec2& v) { return v * s; }
inline SUMI_CTX uvec3 operator*(uint32_t s, const uvec3& v) { return v * s; }
inline SUMI_CTX uvec4 operator*(uint32_t s, const uvec4& v) { return v * s; }
inline SUMI_CTX uvec2 operator+(uint32_t s, const uvec2& v) { return v + s; }
inline SUMI_CTX uvec3 operator+(uint32_t s, const uvec3& v) { return v + s; }
inline SUMI_CTX uvec4 operator+(uint32_t s, const uvec4& v) { return v + s; }

// =================================================================================================
// Integer math helpers
// =================================================================================================

SUMI_CTX inline ivec2 min(const ivec2& a, const ivec2& b) { return ivec2(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y); }
SUMI_CTX inline ivec3 min(const ivec3& a, const ivec3& b) { return ivec3(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z); }
SUMI_CTX inline ivec4 min(const ivec4& a, const ivec4& b) { return ivec4(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w); }
SUMI_CTX inline ivec2 max(const ivec2& a, const ivec2& b) { return ivec2(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y); }
SUMI_CTX inline ivec3 max(const ivec3& a, const ivec3& b) { return ivec3(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z); }
SUMI_CTX inline ivec4 max(const ivec4& a, const ivec4& b) { return ivec4(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w); }
SUMI_CTX inline ivec2 clamp(const ivec2& v, int32_t lo, int32_t hi) { return min(max(v, ivec2(lo)), ivec2(hi)); }
SUMI_CTX inline ivec3 clamp(const ivec3& v, int32_t lo, int32_t hi) { return min(max(v, ivec3(lo)), ivec3(hi)); }
SUMI_CTX inline ivec4 clamp(const ivec4& v, int32_t lo, int32_t hi) { return min(max(v, ivec4(lo)), ivec4(hi)); }
SUMI_CTX inline ivec2 abs(const ivec2& v) { return ivec2(v.x < 0 ? -v.x : v.x, v.y < 0 ? -v.y : v.y); }
SUMI_CTX inline ivec3 abs(const ivec3& v) { return ivec3(v.x < 0 ? -v.x : v.x, v.y < 0 ? -v.y : v.y, v.z < 0 ? -v.z : v.z); }
SUMI_CTX inline ivec4 abs(const ivec4& v) { return ivec4(v.x < 0 ? -v.x : v.x, v.y < 0 ? -v.y : v.y, v.z < 0 ? -v.z : v.z, v.w < 0 ? -v.w : v.w); }

SUMI_CTX inline uvec2 min(const uvec2& a, const uvec2& b) { return uvec2(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y); }
SUMI_CTX inline uvec3 min(const uvec3& a, const uvec3& b) { return uvec3(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z); }
SUMI_CTX inline uvec4 min(const uvec4& a, const uvec4& b) { return uvec4(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w); }
SUMI_CTX inline uvec2 max(const uvec2& a, const uvec2& b) { return uvec2(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y); }
SUMI_CTX inline uvec3 max(const uvec3& a, const uvec3& b) { return uvec3(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z); }
SUMI_CTX inline uvec4 max(const uvec4& a, const uvec4& b) { return uvec4(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w); }
SUMI_CTX inline uvec2 clamp(const uvec2& v, uint32_t lo, uint32_t hi) { return min(max(v, uvec2(lo)), uvec2(hi)); }
SUMI_CTX inline uvec3 clamp(const uvec3& v, uint32_t lo, uint32_t hi) { return min(max(v, uvec3(lo)), uvec3(hi)); }
SUMI_CTX inline uvec4 clamp(const uvec4& v, uint32_t lo, uint32_t hi) { return min(max(v, uvec4(lo)), uvec4(hi)); }

SUMI_CTX inline int32_t dot(const ivec2& a, const ivec2& b) { return a.x*b.x + a.y*b.y; }
SUMI_CTX inline int32_t dot(const ivec3& a, const ivec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
SUMI_CTX inline int32_t dot(const ivec4& a, const ivec4& b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
SUMI_CTX inline uint32_t dot(const uvec2& a, const uvec2& b) { return a.x*b.x + a.y*b.y; }
SUMI_CTX inline uint32_t dot(const uvec3& a, const uvec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
SUMI_CTX inline uint32_t dot(const uvec4& a, const uvec4& b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }

} // namespace sumi

#endif // !SUMI_USE_NATIVE_TYPES
