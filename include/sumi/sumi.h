/**
 * @file sumi.h
 * @brief Sumi (墨) - A lightweight, Cross-Platform (CUDA/Metal/CPU) graphics math library.
 * @version 2.0.0
 * @namespace sumi
 *
 * v2 architecture: on CPU/CUDA the heavy math (mat4 ops, inverses, projections,
 * quaternion ops) delegates to sumi_c.h, so C++ and the SAGE C99 boundary share
 * ONE SIMD implementation with identical numerical behavior. Metal keeps native
 * metal_stdlib types (SUMI_USE_NATIVE_TYPES) with equivalent shared formulas.
 *
 * QUATERNION LAYOUT (v2 change): sumi::quat now STORES (x, y, z, w), matching
 * sumi_quat / glTF / Jolt / GPU buffers. q[0] is x (was w in v1.x). The
 * positional constructor quat(w, x, y, z) keeps its v1 argument order for
 * backward compatibility; use quat::from_xyzw / quat::from_wxyz to be explicit.
 */

#pragma once
#define SUMI_HPP

#include "sumi_platform.h"

#if !SUMI_USE_NATIVE_TYPES
#include "sumi_c.h"
#endif

#ifndef __METAL_VERSION__
#include <cmath>
#include <cstdint>
#include <cstring>
#if !defined(SUMI_NO_IOSTREAM)
#include <iostream>
#endif
#endif

// Constant Definitions
#ifndef SUMI_PI
#define SUMI_PI 3.14159265358979323846f
#endif

#ifndef SUMI_EPSILON
#define SUMI_EPSILON 1.192092896e-07F
#endif

namespace sumi {

#if !SUMI_USE_NATIVE_TYPES

// =================================================================================================
// CPU / CUDA: ergonomic wrappers over the C99 POD core (sumi_c.h)
// =================================================================================================
// Layouts match the C PODs exactly; conversions are component-wise and inline
// to nothing. operator[] uses switches (no pointer arithmetic across unions).

struct bvec2 {
    bool x, y;

    SUMI_CTX bvec2() : x(false), y(false) {}
    SUMI_CTX explicit bvec2(bool s) : x(s), y(s) {}
    SUMI_CTX bvec2(bool _x, bool _y) : x(_x), y(_y) {}

    SUMI_CTX bool& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const bool& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }
};

struct bvec3 {
    bool x, y, z;

    SUMI_CTX bvec3() : x(false), y(false), z(false) {}
    SUMI_CTX explicit bvec3(bool s) : x(s), y(s), z(s) {}
    SUMI_CTX bvec3(bool _x, bool _y, bool _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX bvec3(const bvec2& v, bool _z) : x(v.x), y(v.y), z(_z) {}

    SUMI_CTX bool& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const bool& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }
};

struct bvec4 {
    bool x, y, z, w;

    SUMI_CTX bvec4() : x(false), y(false), z(false), w(false) {}
    SUMI_CTX explicit bvec4(bool s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX bvec4(bool _x, bool _y, bool _z, bool _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX bvec4(const bvec3& v, bool _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX bvec4(const bvec2& v, bool _z, bool _w) : x(v.x), y(v.y), z(_z), w(_w) {}

    SUMI_CTX bool& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const bool& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
};

struct vec2 {
    union { float x, r, s; };
    union { float y, g, t; };

    SUMI_CTX vec2() : x(0.0f), y(0.0f) {}
    SUMI_CTX explicit vec2(float s) : x(s), y(s) {}
    SUMI_CTX vec2(float _x, float _y) : x(_x), y(_y) {}

    SUMI_CTX float& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const float& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }

    SUMI_CTX vec2 operator-() const { return vec2(-x, -y); }

    SUMI_CTX vec2 operator+(const vec2& v) const { return vec2(x+v.x, y+v.y); }
    SUMI_CTX vec2 operator-(const vec2& v) const { return vec2(x-v.x, y-v.y); }
    SUMI_CTX vec2 operator*(const vec2& v) const { return vec2(x*v.x, y*v.y); }
    SUMI_CTX vec2 operator/(const vec2& v) const { return vec2(x/v.x, y/v.y); }
    SUMI_CTX vec2 operator+(float s) const { return vec2(x+s, y+s); }
    SUMI_CTX vec2 operator-(float s) const { return vec2(x-s, y-s); }
    SUMI_CTX vec2 operator*(float s) const { return vec2(x*s, y*s); }
    SUMI_CTX vec2 operator/(float s) const { return vec2(x/s, y/s); }
    SUMI_CTX bool operator==(const vec2& v) const { return x == v.x && y == v.y; }
    SUMI_CTX bool operator!=(const vec2& v) const { return !(*this == v); }

    SUMI_CTX vec2& operator+=(const vec2& v) { x+=v.x; y+=v.y; return *this; }
    SUMI_CTX vec2& operator-=(const vec2& v) { x-=v.x; y-=v.y; return *this; }
    SUMI_CTX vec2& operator*=(const vec2& v) { x*=v.x; y*=v.y; return *this; }
    SUMI_CTX vec2& operator/=(const vec2& v) { x/=v.x; y/=v.y; return *this; }
    SUMI_CTX vec2& operator+=(float s) { x+=s; y+=s; return *this; }
    SUMI_CTX vec2& operator-=(float s) { x-=s; y-=s; return *this; }
    SUMI_CTX vec2& operator*=(float s) { x*=s; y*=s; return *this; }
    SUMI_CTX vec2& operator/=(float s) { x/=s; y/=s; return *this; }

    SUMI_CTX vec2 xy() const { return vec2(x,y); }
    SUMI_CTX vec2 yx() const { return vec2(y,x); }
    SUMI_CTX vec2 xx() const { return vec2(x,x); }
    SUMI_CTX vec2 yy() const { return vec2(y,y); }
};

struct vec3 {
    union { float x, r, s; };
    union { float y, g, t; };
    union { float z, b, p; };

    SUMI_CTX vec3() : x(0.0f), y(0.0f), z(0.0f) {}
    SUMI_CTX explicit vec3(float s) : x(s), y(s), z(s) {}
    SUMI_CTX vec3(float _x, float _y, float _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX vec3(const vec2& v) : x(v.x), y(v.y), z(0.0f) {}
    SUMI_CTX vec3(const vec2& v, float _z) : x(v.x), y(v.y), z(_z) {}
    SUMI_CTX vec3(float _x, const vec2& v) : x(_x), y(v.x), z(v.y) {}

    SUMI_CTX float& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const float& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX vec3 operator-() const { return vec3(-x, -y, -z); }

    SUMI_CTX vec3 operator+(const vec3& v) const { return vec3(x+v.x, y+v.y, z+v.z); }
    SUMI_CTX vec3 operator-(const vec3& v) const { return vec3(x-v.x, y-v.y, z-v.z); }
    SUMI_CTX vec3 operator*(const vec3& v) const { return vec3(x*v.x, y*v.y, z*v.z); }
    SUMI_CTX vec3 operator/(const vec3& v) const { return vec3(x/v.x, y/v.y, z/v.z); }
    SUMI_CTX vec3 operator+(float s) const { return vec3(x+s, y+s, z+s); }
    SUMI_CTX vec3 operator-(float s) const { return vec3(x-s, y-s, z-s); }
    SUMI_CTX vec3 operator*(float s) const { return vec3(x*s, y*s, z*s); }
    SUMI_CTX vec3 operator/(float s) const { return vec3(x/s, y/s, z/s); }
    SUMI_CTX bool operator==(const vec3& v) const { return x == v.x && y == v.y && z == v.z; }
    SUMI_CTX bool operator!=(const vec3& v) const { return !(*this == v); }

    SUMI_CTX vec3& operator+=(const vec3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    SUMI_CTX vec3& operator-=(const vec3& v) { x-=v.x; y-=v.y; z-=v.z; return *this; }
    SUMI_CTX vec3& operator*=(const vec3& v) { x*=v.x; y*=v.y; z*=v.z; return *this; }
    SUMI_CTX vec3& operator/=(const vec3& v) { x/=v.x; y/=v.y; z/=v.z; return *this; }
    SUMI_CTX vec3& operator+=(float s) { x+=s; y+=s; z+=s; return *this; }
    SUMI_CTX vec3& operator-=(float s) { x-=s; y-=s; z-=s; return *this; }
    SUMI_CTX vec3& operator*=(float s) { x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX vec3& operator/=(float s) { x/=s; y/=s; z/=s; return *this; }

    SUMI_CTX vec2 xy() const { return vec2(x, y); }
    SUMI_CTX vec2 xz() const { return vec2(x, z); }
    SUMI_CTX vec2 yz() const { return vec2(y, z); }
    SUMI_CTX vec2 yx() const { return vec2(y, x); }
    SUMI_CTX vec2 zx() const { return vec2(z, x); }
    SUMI_CTX vec2 zy() const { return vec2(z, y); }
    SUMI_CTX vec3 xyz() const { return vec3(x, y, z); }
    SUMI_CTX vec3 xzy() const { return vec3(x, z, y); }
    SUMI_CTX vec3 yxz() const { return vec3(y, x, z); }
    SUMI_CTX vec3 yzx() const { return vec3(y, z, x); }
    SUMI_CTX vec3 zxy() const { return vec3(z, x, y); }
    SUMI_CTX vec3 zyx() const { return vec3(z, y, x); }
};

struct vec4 {
    union { float x, r, s; };
    union { float y, g, t; };
    union { float z, b, p; };
    union { float w, a, q; };

    SUMI_CTX vec4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    SUMI_CTX explicit vec4(float s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX vec4(float _x, float _y, float _z, float _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX vec4(const vec3& v, float _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX vec4(float _x, const vec3& v) : x(_x), y(v.x), z(v.y), w(v.z) {}
    SUMI_CTX vec4(const vec2& v, float _z, float _w) : x(v.x), y(v.y), z(_z), w(_w) {}
    SUMI_CTX vec4(float _x, float _y, const vec2& v) : x(_x), y(_y), z(v.x), w(v.y) {}
    SUMI_CTX vec4(const vec2& xy, const vec2& zw) : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}

    SUMI_CTX float& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const float& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX vec4 operator-() const { return vec4(-x, -y, -z, -w); }

    SUMI_CTX vec4 operator+(const vec4& v) const { return vec4(x+v.x, y+v.y, z+v.z, w+v.w); }
    SUMI_CTX vec4 operator-(const vec4& v) const { return vec4(x-v.x, y-v.y, z-v.z, w-v.w); }
    SUMI_CTX vec4 operator*(const vec4& v) const { return vec4(x*v.x, y*v.y, z*v.z, w*v.w); }
    SUMI_CTX vec4 operator/(const vec4& v) const { return vec4(x/v.x, y/v.y, z/v.z, w/v.w); }
    SUMI_CTX vec4 operator+(float s) const { return vec4(x+s, y+s, z+s, w+s); }
    SUMI_CTX vec4 operator-(float s) const { return vec4(x-s, y-s, z-s, w-s); }
    SUMI_CTX vec4 operator*(float s) const { return vec4(x*s, y*s, z*s, w*s); }
    SUMI_CTX vec4 operator/(float s) const { return vec4(x/s, y/s, z/s, w/s); }
    SUMI_CTX bool operator==(const vec4& v) const { return x == v.x && y == v.y && z == v.z && w == v.w; }
    SUMI_CTX bool operator!=(const vec4& v) const { return !(*this == v); }

    SUMI_CTX vec4& operator+=(const vec4& v) { x+=v.x; y+=v.y; z+=v.z; w+=v.w; return *this; }
    SUMI_CTX vec4& operator-=(const vec4& v) { x-=v.x; y-=v.y; z-=v.z; w-=v.w; return *this; }
    SUMI_CTX vec4& operator*=(const vec4& v) { x*=v.x; y*=v.y; z*=v.z; w*=v.w; return *this; }
    SUMI_CTX vec4& operator/=(const vec4& v) { x/=v.x; y/=v.y; z/=v.z; w/=v.w; return *this; }
    SUMI_CTX vec4& operator+=(float s) { x+=s; y+=s; z+=s; w+=s; return *this; }
    SUMI_CTX vec4& operator-=(float s) { x-=s; y-=s; z-=s; w-=s; return *this; }
    SUMI_CTX vec4& operator*=(float s) { x*=s; y*=s; z*=s; w*=s; return *this; }
    SUMI_CTX vec4& operator/=(float s) { x/=s; y/=s; z/=s; w/=s; return *this; }

    SUMI_CTX vec3 xyz() const { return vec3(x,y,z); }
    SUMI_CTX vec3 rgb() const { return vec3(x,y,z); }
    SUMI_CTX vec3 yzx() const { return vec3(y,z,x); }
    SUMI_CTX vec3 zyx() const { return vec3(z,y,x); }
    SUMI_CTX vec2 xy() const { return vec2(x,y); }
    SUMI_CTX vec2 xz() const { return vec2(x,z); }
    SUMI_CTX vec2 yz() const { return vec2(y,z); }
    SUMI_CTX vec2 zw() const { return vec2(z,w); }
};

static_assert(sizeof(vec4) == 16, "vec4 must be tightly packed for SIMD column loads");

// Global Scalar Operators (s * v, s / v, etc.)
inline SUMI_CTX vec2 operator*(float s, const vec2& v) { return vec2(v.x*s, v.y*s); }
inline SUMI_CTX vec3 operator*(float s, const vec3& v) { return vec3(v.x*s, v.y*s, v.z*s); }
inline SUMI_CTX vec4 operator*(float s, const vec4& v) { return vec4(v.x*s, v.y*s, v.z*s, v.w*s); }
inline SUMI_CTX vec2 operator/(float s, const vec2& v) { return vec2(s/v.x, s/v.y); }
inline SUMI_CTX vec3 operator/(float s, const vec3& v) { return vec3(s/v.x, s/v.y, s/v.z); }
inline SUMI_CTX vec4 operator/(float s, const vec4& v) { return vec4(s/v.x, s/v.y, s/v.z, s/v.w); }
inline SUMI_CTX vec2 operator+(float s, const vec2& v) { return vec2(s+v.x, s+v.y); }
inline SUMI_CTX vec3 operator+(float s, const vec3& v) { return vec3(s+v.x, s+v.y, s+v.z); }
inline SUMI_CTX vec4 operator+(float s, const vec4& v) { return vec4(s+v.x, s+v.y, s+v.z, s+v.w); }
inline SUMI_CTX vec2 operator-(float s, const vec2& v) { return vec2(s-v.x, s-v.y); }
inline SUMI_CTX vec3 operator-(float s, const vec3& v) { return vec3(s-v.x, s-v.y, s-v.z); }
inline SUMI_CTX vec4 operator-(float s, const vec4& v) { return vec4(s-v.x, s-v.y, s-v.z, s-v.w); }

// -------------------------------------------------------------------------------------------------
// C-core conversions (component-wise; inline to register moves)
// -------------------------------------------------------------------------------------------------
namespace detail {

SUMI_CTX inline sumi_vec2 to_c(const vec2& v) { sumi_vec2 c = { v.x, v.y }; return c; }
SUMI_CTX inline sumi_vec3 to_c(const vec3& v) { sumi_vec3 c = { v.x, v.y, v.z }; return c; }
SUMI_CTX inline sumi_vec4 to_c(const vec4& v) { sumi_vec4 c = { v.x, v.y, v.z, v.w }; return c; }
SUMI_CTX inline vec2 from_c(const sumi_vec2& c) { vec2 v; v.x = c.x; v.y = c.y; return v; }
SUMI_CTX inline vec3 from_c(const sumi_vec3& c) { vec3 v; v.x = c.x; v.y = c.y; v.z = c.z; return v; }
SUMI_CTX inline vec4 from_c(const sumi_vec4& c) { vec4 v; v.x = c.x; v.y = c.y; v.z = c.z; v.w = c.w; return v; }

} // namespace detail

struct mat2 {
    vec2 cols[2];
    SUMI_CTX mat2() {
        cols[0] = vec2(1,0); cols[1] = vec2(0,1);
    }
    SUMI_CTX explicit mat2(float s) {
        cols[0] = vec2(s,0); cols[1] = vec2(0,s);
    }
    SUMI_CTX mat2(const vec2& c0, const vec2& c1) {
        cols[0] = c0; cols[1] = c1;
    }
    SUMI_CTX mat2(float x0, float y0,
                  float x1, float y1) {
        cols[0] = vec2(x0,y0); cols[1] = vec2(x1,y1);
    }
    SUMI_CTX vec2& operator[](int i) { return cols[i]; }
    SUMI_CTX const vec2& operator[](int i) const { return cols[i]; }

    SUMI_CTX mat2 operator+(const mat2& m) const { return mat2(cols[0]+m[0], cols[1]+m[1]); }
    SUMI_CTX mat2 operator-(const mat2& m) const { return mat2(cols[0]-m[0], cols[1]-m[1]); }
    SUMI_CTX mat2 operator*(float s) const { return mat2(cols[0]*s, cols[1]*s); }
    SUMI_CTX mat2 operator/(float s) const { return mat2(cols[0]/s, cols[1]/s); }
    SUMI_CTX mat2& operator+=(const mat2& m) { cols[0]+=m[0]; cols[1]+=m[1]; return *this; }
    SUMI_CTX mat2& operator-=(const mat2& m) { cols[0]-=m[0]; cols[1]-=m[1]; return *this; }
    SUMI_CTX mat2& operator*=(float s) { cols[0]*=s; cols[1]*=s; return *this; }
    SUMI_CTX mat2& operator/=(float s) { cols[0]/=s; cols[1]/=s; return *this; }
    SUMI_CTX bool operator==(const mat2& m) const { return cols[0] == m[0] && cols[1] == m[1]; }
    SUMI_CTX bool operator!=(const mat2& m) const { return !(*this == m); }

    SUMI_CTX mat2 operator*(const mat2& m) const {
        return mat2(cols[0]*m[0].x + cols[1]*m[0].y,
                    cols[0]*m[1].x + cols[1]*m[1].y);
    }
    SUMI_CTX vec2 operator*(const vec2& v) const {
        return vec2(cols[0]*v.x + cols[1]*v.y);
    }
};

struct mat3 {
    vec3 cols[3];
    SUMI_CTX mat3() {
        cols[0] = vec3(1,0,0); cols[1] = vec3(0,1,0); cols[2] = vec3(0,0,1);
    }
    SUMI_CTX explicit mat3(float s) {
        cols[0] = vec3(s,0,0); cols[1] = vec3(0,s,0); cols[2] = vec3(0,0,s);
    }
    SUMI_CTX mat3(const vec3& c0, const vec3& c1, const vec3& c2) {
        cols[0] = c0; cols[1] = c1; cols[2] = c2;
    }
    SUMI_CTX mat3(float x0, float y0, float z0,
                  float x1, float y1, float z1,
                  float x2, float y2, float z2) {
        cols[0] = vec3(x0,y0,z0); cols[1] = vec3(x1,y1,z1); cols[2] = vec3(x2,y2,z2);
    }
    SUMI_CTX vec3& operator[](int i) { return cols[i]; }
    SUMI_CTX const vec3& operator[](int i) const { return cols[i]; }

    SUMI_CTX mat3 operator+(const mat3& m) const { return mat3(cols[0]+m[0], cols[1]+m[1], cols[2]+m[2]); }
    SUMI_CTX mat3 operator-(const mat3& m) const { return mat3(cols[0]-m[0], cols[1]-m[1], cols[2]-m[2]); }
    SUMI_CTX mat3 operator*(float s) const { return mat3(cols[0]*s, cols[1]*s, cols[2]*s); }
    SUMI_CTX mat3 operator/(float s) const { return mat3(cols[0]/s, cols[1]/s, cols[2]/s); }
    SUMI_CTX mat3& operator+=(const mat3& m) { cols[0]+=m[0]; cols[1]+=m[1]; cols[2]+=m[2]; return *this; }
    SUMI_CTX mat3& operator-=(const mat3& m) { cols[0]-=m[0]; cols[1]-=m[1]; cols[2]-=m[2]; return *this; }
    SUMI_CTX mat3& operator*=(float s) { cols[0]*=s; cols[1]*=s; cols[2]*=s; return *this; }
    SUMI_CTX mat3& operator/=(float s) { cols[0]/=s; cols[1]/=s; cols[2]/=s; return *this; }
    SUMI_CTX bool operator==(const mat3& m) const { return cols[0] == m[0] && cols[1] == m[1] && cols[2] == m[2]; }
    SUMI_CTX bool operator!=(const mat3& m) const { return !(*this == m); }

    SUMI_CTX mat3 operator*(const mat3& m) const {
        return mat3(cols[0]*m[0].x + cols[1]*m[0].y + cols[2]*m[0].z,
                    cols[0]*m[1].x + cols[1]*m[1].y + cols[2]*m[1].z,
                    cols[0]*m[2].x + cols[1]*m[2].y + cols[2]*m[2].z);
    }
    SUMI_CTX vec3 operator*(const vec3& v) const {
        return vec3(cols[0]*v.x + cols[1]*v.y + cols[2]*v.z);
    }
};

struct mat4 {
    vec4 cols[4];
    SUMI_CTX mat4() {
        cols[0]=vec4(1,0,0,0); cols[1]=vec4(0,1,0,0); cols[2]=vec4(0,0,1,0); cols[3]=vec4(0,0,0,1);
    }
    SUMI_CTX explicit mat4(float s) {
        cols[0]=vec4(s,0,0,0); cols[1]=vec4(0,s,0,0); cols[2]=vec4(0,0,s,0); cols[3]=vec4(0,0,0,s);
    }
    SUMI_CTX mat4(const vec4& c0, const vec4& c1, const vec4& c2, const vec4& c3) {
        cols[0]=c0; cols[1]=c1; cols[2]=c2; cols[3]=c3;
    }
    SUMI_CTX mat4(float x0, float y0, float z0, float w0,
                  float x1, float y1, float z1, float w1,
                  float x2, float y2, float z2, float w2,
                  float x3, float y3, float z3, float w3) {
        cols[0] = vec4(x0,y0,z0,w0); cols[1] = vec4(x1,y1,z1,w1);
        cols[2] = vec4(x2,y2,z2,w2); cols[3] = vec4(x3,y3,z3,w3);
    }

    SUMI_CTX vec4& operator[](int i) { return cols[i]; }
    SUMI_CTX const vec4& operator[](int i) const { return cols[i]; }

    SUMI_CTX mat4 operator+(const mat4& m) const { return mat4(cols[0]+m[0], cols[1]+m[1], cols[2]+m[2], cols[3]+m[3]); }
    SUMI_CTX mat4 operator-(const mat4& m) const { return mat4(cols[0]-m[0], cols[1]-m[1], cols[2]-m[2], cols[3]-m[3]); }
    SUMI_CTX mat4 operator*(float s) const { return mat4(cols[0]*s, cols[1]*s, cols[2]*s, cols[3]*s); }
    SUMI_CTX mat4 operator/(float s) const { return mat4(cols[0]/s, cols[1]/s, cols[2]/s, cols[3]/s); }
    SUMI_CTX mat4& operator+=(const mat4& m) { cols[0]+=m[0]; cols[1]+=m[1]; cols[2]+=m[2]; cols[3]+=m[3]; return *this; }
    SUMI_CTX mat4& operator-=(const mat4& m) { cols[0]-=m[0]; cols[1]-=m[1]; cols[2]-=m[2]; cols[3]-=m[3]; return *this; }
    SUMI_CTX mat4& operator*=(float s) { cols[0]*=s; cols[1]*=s; cols[2]*=s; cols[3]*=s; return *this; }
    SUMI_CTX mat4& operator/=(float s) { cols[0]/=s; cols[1]/=s; cols[2]/=s; cols[3]/=s; return *this; }
    SUMI_CTX bool operator==(const mat4& m) const { return cols[0] == m[0] && cols[1] == m[1] && cols[2] == m[2] && cols[3] == m[3]; }
    SUMI_CTX bool operator!=(const mat4& m) const { return !(*this == m); }

    // Delegated to the shared C SIMD core (sumi_mat4_mul / sumi_mat4_mul_vec4).
    SUMI_CTX mat4 operator*(const mat4& m) const;
    SUMI_CTX vec4 operator*(const vec4& v) const;
};

inline SUMI_CTX mat2 operator*(float s, const mat2& m) { return m * s; }
inline SUMI_CTX mat3 operator*(float s, const mat3& m) { return m * s; }
inline SUMI_CTX mat4 operator*(float s, const mat4& m) { return m * s; }

namespace detail {

SUMI_CTX inline sumi_mat2 to_c(const mat2& m) {
    sumi_mat2 c; c.cols[0] = to_c(m.cols[0]); c.cols[1] = to_c(m.cols[1]); return c;
}
SUMI_CTX inline sumi_mat3 to_c(const mat3& m) {
    sumi_mat3 c;
    for (int i = 0; i < 3; ++i) c.cols[i] = to_c(m.cols[i]);
    return c;
}
SUMI_CTX inline sumi_mat4 to_c(const mat4& m) {
    sumi_mat4 c;
    for (int i = 0; i < 4; ++i) c.cols[i] = to_c(m.cols[i]);
    return c;
}
SUMI_CTX inline mat2 from_c(const sumi_mat2& c) {
    mat2 m; m.cols[0] = from_c(c.cols[0]); m.cols[1] = from_c(c.cols[1]); return m;
}
SUMI_CTX inline mat3 from_c(const sumi_mat3& c) {
    mat3 m;
    for (int i = 0; i < 3; ++i) m.cols[i] = from_c(c.cols[i]);
    return m;
}
SUMI_CTX inline mat4 from_c(const sumi_mat4& c) {
    mat4 m;
    for (int i = 0; i < 4; ++i) m.cols[i] = from_c(c.cols[i]);
    return m;
}

} // namespace detail

SUMI_CTX inline mat4 mat4::operator*(const mat4& m) const {
    return detail::from_c(sumi_mat4_mul(detail::to_c(*this), detail::to_c(m)));
}
SUMI_CTX inline vec4 mat4::operator*(const vec4& v) const {
    return detail::from_c(sumi_mat4_mul_vec4(detail::to_c(*this), detail::to_c(v)));
}

// -------------------------------------------------------------------------------------------------
// Quaternion: (x, y, z, w) STORAGE (v2 change; q[0] == x).
// The positional constructor keeps the v1 (w, x, y, z) argument order.
// -------------------------------------------------------------------------------------------------

struct quat {
    union { float x, i; };
    union { float y, j; };
    union { float z, k; };
    union { float w, r; };

    SUMI_CTX quat() : x(0.0f), y(0.0f), z(0.0f), w(1.0f) {}
    SUMI_CTX explicit quat(float s) : x(0.0f), y(0.0f), z(0.0f), w(s) {}
    // Backward-compatible positional order: (w, x, y, z).
    SUMI_CTX quat(float _w, float _x, float _y, float _z) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX quat(float _w, const vec3& v) : x(v.x), y(v.y), z(v.z), w(_w) {}

    static SUMI_CTX quat from_xyzw(float x_, float y_, float z_, float w_) {
        quat q; q.x = x_; q.y = y_; q.z = z_; q.w = w_; return q;
    }
    static SUMI_CTX quat from_wxyz(float w_, float x_, float y_, float z_) { return quat(w_, x_, y_, z_); }
    static SUMI_CTX quat from_c(const sumi_quat& c) { return quat(c.w, c.x, c.y, c.z); }
    SUMI_CTX sumi_quat to_c() const { sumi_quat c = { x, y, z, w }; return c; }

    // Index order matches storage: 0 -> x, 1 -> y, 2 -> z, 3 -> w.
    SUMI_CTX float& operator[](int idx) { switch (idx) { case 0: return x; case 1: return y; case 2: return z; default: return w; } }
    SUMI_CTX const float& operator[](int idx) const { switch (idx) { case 0: return x; case 1: return y; case 2: return z; default: return w; } }

    SUMI_CTX quat operator-() const { return quat(-w, -x, -y, -z); }
    SUMI_CTX quat operator+(const quat& q) const { return quat(w+q.w, x+q.x, y+q.y, z+q.z); }
    SUMI_CTX quat operator-(const quat& q) const { return quat(w-q.w, x-q.x, y-q.y, z-q.z); }
    SUMI_CTX quat operator*(float s) const { return quat(w*s, x*s, y*s, z*s); }
    SUMI_CTX quat operator/(float s) const { return quat(w/s, x/s, y/s, z/s); }
    SUMI_CTX quat& operator+=(const quat& q) { w+=q.w; x+=q.x; y+=q.y; z+=q.z; return *this; }
    SUMI_CTX quat& operator-=(const quat& q) { w-=q.w; x-=q.x; y-=q.y; z-=q.z; return *this; }
    SUMI_CTX quat& operator*=(float s) { w*=s; x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX quat& operator/=(float s) { w/=s; x/=s; y/=s; z/=s; return *this; }
    SUMI_CTX bool operator==(const quat& q) const { return w == q.w && x == q.x && y == q.y && z == q.z; }
    SUMI_CTX bool operator!=(const quat& q) const { return !(*this == q); }

    SUMI_CTX quat operator*(const quat& q) const {
        return quat::from_c(sumi_quat_mul(to_c(), q.to_c()));
    }
    SUMI_CTX quat& operator*=(const quat& q) { *this = *this * q; return *this; }
};

inline SUMI_CTX quat operator*(float s, const quat& q) { return q * s; }

// -------------------------------------------------------------------------------------------------
// Texture support (CPU / CUDA)
// -------------------------------------------------------------------------------------------------

struct Sampler2D {
    int w, h;
    vec4* data;
};

// -------------------------------------------------------------------------------------------------
// Scalar & vector math (GLSL-style; same surface as v1)
// -------------------------------------------------------------------------------------------------

SUMI_CTX inline float radians(float d) { return d * (SUMI_PI / 180.0f); }
SUMI_CTX inline float degrees(float r) { return r * (180.0f / SUMI_PI); }
SUMI_CTX inline float min(float a, float b) { return (a < b) ? a : b; }
SUMI_CTX inline float max(float a, float b) { return (a > b) ? a : b; }
SUMI_CTX inline float clamp(float x, float minVal, float maxVal) { return min(max(x, minVal), maxVal); }
SUMI_CTX inline float mix(float x, float y, float a) { return x * (1.0f - a) + y * a; }
SUMI_CTX inline float step(float edge, float x) { return x < edge ? 0.0f : 1.0f; }
SUMI_CTX inline float smoothstep(float edge0, float edge1, float x) {
    float t = clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
SUMI_CTX inline float floor(float x) { return ::floorf(x); }
SUMI_CTX inline float trunc(float x) { return ::truncf(x); }
SUMI_CTX inline float round(float x) { return ::roundf(x); }
SUMI_CTX inline float ceil(float x) { return ::ceilf(x); }
SUMI_CTX inline float fract(float x) { return x - floor(x); }
SUMI_CTX inline float mod(float x, float y) { return x - y * floor(x / y); }
SUMI_CTX inline float fma(float a, float b, float c) { return ::fmaf(a, b, c); }
SUMI_CTX inline float abs(float x) { return ::fabsf(x); }
SUMI_CTX inline float sign(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }
SUMI_CTX inline float sin(float x) { return ::sinf(x); }
SUMI_CTX inline float cos(float x) { return ::cosf(x); }
SUMI_CTX inline float tan(float x) { return ::tanf(x); }
SUMI_CTX inline float asin(float x) { return ::asinf(x); }
SUMI_CTX inline float acos(float x) { return ::acosf(x); }
SUMI_CTX inline float atan(float x) { return ::atanf(x); }
SUMI_CTX inline float atan(float y, float x) { return ::atan2f(y, x); }
SUMI_CTX inline float sqrt(float x) { return ::sqrtf(x); }
SUMI_CTX inline float inversesqrt(float x) { return 1.0f / sqrt(x); }
SUMI_CTX inline float exp(float x) { return ::expf(x); }
SUMI_CTX inline float exp2(float x) { return ::exp2f(x); }
SUMI_CTX inline float pow(float x, float y) { return ::powf(x, y); }
SUMI_CTX inline float log(float x) { return ::logf(x); }
SUMI_CTX inline float log2(float x) { return ::log2f(x); }

#define DEFINE_VEC_OP1(func_name, op_call) \
    SUMI_CTX inline vec2 func_name(const vec2& v) { return vec2(op_call(v.x), op_call(v.y)); } \
    SUMI_CTX inline vec3 func_name(const vec3& v) { return vec3(op_call(v.x), op_call(v.y), op_call(v.z)); } \
    SUMI_CTX inline vec4 func_name(const vec4& v) { return vec4(op_call(v.x), op_call(v.y), op_call(v.z), op_call(v.w)); }

#define DEFINE_VEC_OP2(func_name, op_call) \
    SUMI_CTX inline vec2 func_name(const vec2& a, const vec2& b) { return vec2(op_call(a.x,b.x), op_call(a.y,b.y)); } \
    SUMI_CTX inline vec3 func_name(const vec3& a, const vec3& b) { return vec3(op_call(a.x,b.x), op_call(a.y,b.y), op_call(a.z,b.z)); } \
    SUMI_CTX inline vec4 func_name(const vec4& a, const vec4& b) { return vec4(op_call(a.x,b.x), op_call(a.y,b.y), op_call(a.z,b.z), op_call(a.w,b.w)); }

#define DEFINE_VEC_OP2_SCALAR(func_name, op_call) \
    SUMI_CTX inline vec2 func_name(const vec2& a, float b) { return vec2(op_call(a.x,b), op_call(a.y,b)); } \
    SUMI_CTX inline vec3 func_name(const vec3& a, float b) { return vec3(op_call(a.x,b), op_call(a.y,b), op_call(a.z,b)); } \
    SUMI_CTX inline vec4 func_name(const vec4& a, float b) { return vec4(op_call(a.x,b), op_call(a.y,b), op_call(a.z,b), op_call(a.w,b)); }

DEFINE_VEC_OP1(floor, floor)
DEFINE_VEC_OP1(trunc, trunc)
DEFINE_VEC_OP1(round, round)
DEFINE_VEC_OP1(ceil, ceil)
DEFINE_VEC_OP1(fract, fract)
DEFINE_VEC_OP1(abs, abs)
DEFINE_VEC_OP1(sign, sign)
DEFINE_VEC_OP1(sin, sin)
DEFINE_VEC_OP1(cos, cos)
DEFINE_VEC_OP1(tan, tan)
DEFINE_VEC_OP1(asin, asin)
DEFINE_VEC_OP1(acos, acos)
DEFINE_VEC_OP1(atan, atan)
DEFINE_VEC_OP1(sqrt, sqrt)
DEFINE_VEC_OP1(inversesqrt, inversesqrt)
DEFINE_VEC_OP1(exp, exp)
DEFINE_VEC_OP1(exp2, exp2)
DEFINE_VEC_OP1(log, log)
DEFINE_VEC_OP1(log2, log2)

DEFINE_VEC_OP2(min, min)
DEFINE_VEC_OP2(max, max)
DEFINE_VEC_OP2(mod, mod)
DEFINE_VEC_OP2(pow, pow)
DEFINE_VEC_OP2(atan, atan)

DEFINE_VEC_OP2_SCALAR(min, min)
DEFINE_VEC_OP2_SCALAR(max, max)
DEFINE_VEC_OP2_SCALAR(mod, mod)
DEFINE_VEC_OP2_SCALAR(pow, pow)

SUMI_CTX inline vec2 clamp(const vec2& v, float minVal, float maxVal) { return vec2(clamp(v.x, minVal, maxVal), clamp(v.y, minVal, maxVal)); }
SUMI_CTX inline vec3 clamp(const vec3& v, float minVal, float maxVal) { return vec3(clamp(v.x, minVal, maxVal), clamp(v.y, minVal, maxVal), clamp(v.z, minVal, maxVal)); }
SUMI_CTX inline vec4 clamp(const vec4& v, float minVal, float maxVal) { return vec4(clamp(v.x, minVal, maxVal), clamp(v.y, minVal, maxVal), clamp(v.z, minVal, maxVal), clamp(v.w, minVal, maxVal)); }
SUMI_CTX inline vec2 clamp(const vec2& v, const vec2& minVal, const vec2& maxVal) { return vec2(clamp(v.x, minVal.x, maxVal.x), clamp(v.y, minVal.y, maxVal.y)); }
SUMI_CTX inline vec3 clamp(const vec3& v, const vec3& minVal, const vec3& maxVal) { return vec3(clamp(v.x, minVal.x, maxVal.x), clamp(v.y, minVal.y, maxVal.y), clamp(v.z, minVal.z, maxVal.z)); }
SUMI_CTX inline vec4 clamp(const vec4& v, const vec4& minVal, const vec4& maxVal) { return vec4(clamp(v.x, minVal.x, maxVal.x), clamp(v.y, minVal.y, maxVal.y), clamp(v.z, minVal.z, maxVal.z), clamp(v.w, minVal.w, maxVal.w)); }

SUMI_CTX inline vec2 mix(const vec2& x, const vec2& y, float a) { return x * (1.0f - a) + y * a; }
SUMI_CTX inline vec3 mix(const vec3& x, const vec3& y, float a) { return x * (1.0f - a) + y * a; }
SUMI_CTX inline vec4 mix(const vec4& x, const vec4& y, float a) { return x * (1.0f - a) + y * a; }
SUMI_CTX inline vec2 mix(const vec2& x, const vec2& y, const vec2& a) { return x * (vec2(1.0f) - a) + y * a; }
SUMI_CTX inline vec3 mix(const vec3& x, const vec3& y, const vec3& a) { return x * (vec3(1.0f) - a) + y * a; }
SUMI_CTX inline vec4 mix(const vec4& x, const vec4& y, const vec4& a) { return x * (vec4(1.0f) - a) + y * a; }
SUMI_CTX inline vec2 step(float edge, const vec2& x) { return vec2(step(edge, x.x), step(edge, x.y)); }
SUMI_CTX inline vec3 step(float edge, const vec3& x) { return vec3(step(edge, x.x), step(edge, x.y), step(edge, x.z)); }
SUMI_CTX inline vec4 step(float edge, const vec4& x) { return vec4(step(edge, x.x), step(edge, x.y), step(edge, x.z), step(edge, x.w)); }
SUMI_CTX inline vec2 step(const vec2& edge, const vec2& x) { return vec2(step(edge.x, x.x), step(edge.y, x.y)); }
SUMI_CTX inline vec3 step(const vec3& edge, const vec3& x) { return vec3(step(edge.x, x.x), step(edge.y, x.y), step(edge.z, x.z)); }
SUMI_CTX inline vec4 step(const vec4& edge, const vec4& x) { return vec4(step(edge.x, x.x), step(edge.y, x.y), step(edge.z, x.z), step(edge.w, x.w)); }

SUMI_CTX inline vec2 smoothstep(float edge0, float edge1, const vec2& x) { return vec2(smoothstep(edge0, edge1, x.x), smoothstep(edge0, edge1, x.y)); }
SUMI_CTX inline vec3 smoothstep(float edge0, float edge1, const vec3& x) { return vec3(smoothstep(edge0, edge1, x.x), smoothstep(edge0, edge1, x.y), smoothstep(edge0, edge1, x.z)); }
SUMI_CTX inline vec4 smoothstep(float edge0, float edge1, const vec4& x) { return vec4(smoothstep(edge0, edge1, x.x), smoothstep(edge0, edge1, x.y), smoothstep(edge0, edge1, x.z), smoothstep(edge0, edge1, x.w)); }
SUMI_CTX inline vec2 smoothstep(const vec2& edge0, const vec2& edge1, const vec2& x) { return vec2(smoothstep(edge0.x, edge1.x, x.x), smoothstep(edge0.y, edge1.y, x.y)); }
SUMI_CTX inline vec3 smoothstep(const vec3& edge0, const vec3& edge1, const vec3& x) { return vec3(smoothstep(edge0.x, edge1.x, x.x), smoothstep(edge0.y, edge1.y, x.y), smoothstep(edge0.z, edge1.z, x.z)); }
SUMI_CTX inline vec4 smoothstep(const vec4& edge0, const vec4& edge1, const vec4& x) { return vec4(smoothstep(edge0.x, edge1.x, x.x), smoothstep(edge0.y, edge1.y, x.y), smoothstep(edge0.z, edge1.z, x.z), smoothstep(edge0.w, edge1.w, x.w)); }

SUMI_CTX inline vec2 fma(const vec2& a, const vec2& b, const vec2& c) { return vec2(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y)); }
SUMI_CTX inline vec3 fma(const vec3& a, const vec3& b, const vec3& c) { return vec3(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z)); }
SUMI_CTX inline vec4 fma(const vec4& a, const vec4& b, const vec4& c) { return vec4(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w)); }

SUMI_CTX inline bool all(const bvec2& v) { return v.x && v.y; }
SUMI_CTX inline bool all(const bvec3& v) { return v.x && v.y && v.z; }
SUMI_CTX inline bool all(const bvec4& v) { return v.x && v.y && v.z && v.w; }
SUMI_CTX inline bool any(const bvec2& v) { return v.x || v.y; }
SUMI_CTX inline bool any(const bvec3& v) { return v.x || v.y || v.z; }
SUMI_CTX inline bool any(const bvec4& v) { return v.x || v.y || v.z || v.w; }
// Geometric functions (delegated to the C core for identical C/C++ numerics)
SUMI_CTX inline float dot(const vec2& a, const vec2& b) { return sumi_vec2_dot(detail::to_c(a), detail::to_c(b)); }
SUMI_CTX inline float dot(const vec3& a, const vec3& b) { return sumi_vec3_dot(detail::to_c(a), detail::to_c(b)); }
SUMI_CTX inline float dot(const vec4& a, const vec4& b) { return sumi_vec4_dot(detail::to_c(a), detail::to_c(b)); }

SUMI_CTX inline vec3 cross(const vec3& a, const vec3& b) {
    return detail::from_c(sumi_vec3_cross(detail::to_c(a), detail::to_c(b)));
}

SUMI_CTX inline float length(const vec2& v) { return sumi_vec2_length(detail::to_c(v)); }
SUMI_CTX inline float length(const vec3& v) { return sumi_vec3_length(detail::to_c(v)); }
SUMI_CTX inline float length(const vec4& v) { return sumi_vec4_length(detail::to_c(v)); }

SUMI_CTX inline float distance(const vec2& a, const vec2& b) { return sumi_vec2_distance(detail::to_c(a), detail::to_c(b)); }
SUMI_CTX inline float distance(const vec3& a, const vec3& b) { return sumi_vec3_distance(detail::to_c(a), detail::to_c(b)); }
SUMI_CTX inline float distance(const vec4& a, const vec4& b) { return sumi_vec4_distance(detail::to_c(a), detail::to_c(b)); }

SUMI_CTX inline vec2 normalize(const vec2& v) { return detail::from_c(sumi_vec2_normalize(detail::to_c(v))); }
SUMI_CTX inline vec3 normalize(const vec3& v) { return detail::from_c(sumi_vec3_normalize(detail::to_c(v))); }
SUMI_CTX inline vec4 normalize(const vec4& v) { return detail::from_c(sumi_vec4_normalize(detail::to_c(v))); }

SUMI_CTX inline vec2 faceforward(const vec2& N, const vec2& I, const vec2& Nref) {
    return dot(Nref, I) < 0.0f ? N : -N;
}
SUMI_CTX inline vec3 faceforward(const vec3& N, const vec3& I, const vec3& Nref) {
    return dot(Nref, I) < 0.0f ? N : -N;
}
SUMI_CTX inline vec4 faceforward(const vec4& N, const vec4& I, const vec4& Nref) {
    return dot(Nref, I) < 0.0f ? N : -N;
}

SUMI_CTX inline vec2 reflect(const vec2& I, const vec2& N) { return detail::from_c(sumi_vec2_reflect(detail::to_c(I), detail::to_c(N))); }
SUMI_CTX inline vec3 reflect(const vec3& I, const vec3& N) { return detail::from_c(sumi_vec3_reflect(detail::to_c(I), detail::to_c(N))); }
SUMI_CTX inline vec4 reflect(const vec4& I, const vec4& N) { return detail::from_c(sumi_vec4_reflect(detail::to_c(I), detail::to_c(N))); }

SUMI_CTX inline vec2 refract(const vec2& I, const vec2& N, float eta) { return detail::from_c(sumi_vec2_refract(detail::to_c(I), detail::to_c(N), eta)); }
SUMI_CTX inline vec3 refract(const vec3& I, const vec3& N, float eta) { return detail::from_c(sumi_vec3_refract(detail::to_c(I), detail::to_c(N), eta)); }
SUMI_CTX inline vec4 refract(const vec4& I, const vec4& N, float eta) { return detail::from_c(sumi_vec4_refract(detail::to_c(I), detail::to_c(N), eta)); }

// Matrix operations (mat4 delegated to the C SIMD core)
SUMI_CTX inline mat2 transpose(const mat2& m) {
    return mat2(m[0][0], m[1][0], m[0][1], m[1][1]);
}
SUMI_CTX inline mat3 transpose(const mat3& m) {
    return mat3(
        m[0][0], m[1][0], m[2][0],
        m[0][1], m[1][1], m[2][1],
        m[0][2], m[1][2], m[2][2]
    );
}
SUMI_CTX inline mat4 transpose(const mat4& m) {
    return detail::from_c(sumi_mat4_transpose(detail::to_c(m)));
}

SUMI_CTX inline float determinant(const mat2& m) { return sumi_mat2_determinant(detail::to_c(m)); }
SUMI_CTX inline float determinant(const mat3& m) { return sumi_mat3_determinant(detail::to_c(m)); }
SUMI_CTX inline float determinant(const mat4& m) { return sumi_mat4_determinant(detail::to_c(m)); }

SUMI_CTX inline mat2 inverse(const mat2& m) { return detail::from_c(sumi_mat2_inverse(detail::to_c(m))); }
SUMI_CTX inline mat3 inverse(const mat3& m) { return detail::from_c(sumi_mat3_inverse(detail::to_c(m))); }
SUMI_CTX inline mat4 inverse(const mat4& m) { return detail::from_c(sumi_mat4_inverse(detail::to_c(m))); }

SUMI_CTX inline mat4 inverseRigid(const mat4& m) { return detail::from_c(sumi_mat4_inverse_rigid(detail::to_c(m))); }
SUMI_CTX inline mat4 inverseAffine(const mat4& m) { return detail::from_c(sumi_mat4_inverse_affine(detail::to_c(m))); }

// Projections (delegated where the C core provides them)
SUMI_CTX inline mat4 perspectiveRH_NO(float fovy, float aspect, float zNear, float zFar) {
    return detail::from_c(sumi_mat4_perspective_rh_no(fovy, aspect, zNear, zFar));
}
SUMI_CTX inline mat4 perspectiveRH_ZO(float fovy, float aspect, float zNear, float zFar) {
    return detail::from_c(sumi_mat4_perspective_rh_zo(fovy, aspect, zNear, zFar));
}
SUMI_CTX inline mat4 perspectiveReverseZ(float fovy, float aspect, float zNear, float zFar) {
    return detail::from_c(sumi_mat4_perspective_rh_rev_z(fovy, aspect, zNear, zFar));
}
SUMI_CTX inline mat4 perspectiveInfiniteReverseZ(float fovy, float aspect, float zNear) {
    return detail::from_c(sumi_mat4_perspective_rh_rev_z_inf(fovy, aspect, zNear));
}
SUMI_CTX inline mat4 perspective(float fovy, float aspect, float zNear, float zFar) {
    return perspectiveRH_NO(fovy, aspect, zNear, zFar);
}
SUMI_CTX inline mat4 perspectiveRH(float fovy, float aspect, float zNear, float zFar) {
    return perspectiveRH_NO(fovy, aspect, zNear, zFar);
}
SUMI_CTX inline mat4 orthoRH_NO(float left, float right, float bottom, float top, float zNear, float zFar) {
    return detail::from_c(sumi_mat4_ortho_rh_no(left, right, bottom, top, zNear, zFar));
}
SUMI_CTX inline mat4 orthoRH_ZO(float left, float right, float bottom, float top, float zNear, float zFar) {
    return detail::from_c(sumi_mat4_ortho_rh_zo(left, right, bottom, top, zNear, zFar));
}
SUMI_CTX inline mat4 ortho(float left, float right, float bottom, float top, float zNear, float zFar) {
    return orthoRH_NO(left, right, bottom, top, zNear, zFar);
}
SUMI_CTX inline mat4 lookAtRH(const vec3& eye, const vec3& center, const vec3& up) {
    return detail::from_c(sumi_mat4_look_at_rh(detail::to_c(eye), detail::to_c(center), detail::to_c(up)));
}
SUMI_CTX inline mat4 lookAtLH(const vec3& eye, const vec3& center, const vec3& up) {
    return detail::from_c(sumi_mat4_look_at_lh(detail::to_c(eye), detail::to_c(center), detail::to_c(up)));
}
SUMI_CTX inline mat4 lookAt(const vec3& eye, const vec3& center, const vec3& up) {
    return lookAtRH(eye, center, up);
}

// Quaternion operations (delegated to the C core)
SUMI_CTX inline float dot(const quat& a, const quat& b) { return sumi_quat_dot(a.to_c(), b.to_c()); }
SUMI_CTX inline float length(const quat& q) { return sumi_quat_length(q.to_c()); }
SUMI_CTX inline quat normalize(const quat& q) { return quat::from_c(sumi_quat_normalize(q.to_c())); }
SUMI_CTX inline quat conjugate(const quat& q) { return quat::from_c(sumi_quat_conjugate(q.to_c())); }
SUMI_CTX inline quat inverse(const quat& q) { return quat::from_c(sumi_quat_inverse(q.to_c())); }
SUMI_CTX inline quat angleAxis(float angle, const vec3& axis) {
    return quat::from_c(sumi_quat_from_axis_angle(angle, detail::to_c(axis)));
}
SUMI_CTX inline mat3 mat3_cast(const quat& q) {
    return detail::from_c(sumi_quat_to_mat3(sumi_quat_normalize(q.to_c())));
}
SUMI_CTX inline mat4 mat4_cast(const quat& q) {
    return detail::from_c(sumi_quat_to_mat4(sumi_quat_normalize(q.to_c())));
}
SUMI_CTX inline vec3 operator*(const quat& q, const vec3& v) {
    return detail::from_c(sumi_quat_rotate_vec3(q.to_c(), detail::to_c(v)));
}
SUMI_CTX inline quat slerp(const quat& x, const quat& y, float a) {
    return quat::from_c(sumi_quat_slerp(x.to_c(), y.to_c(), a));
}

// Texture sampling (CPU implementation)
SUMI_CTX inline vec4 texture(const Sampler2D& sampler, const vec2& uv) {
    if (!sampler.data) return vec4(0.0f, 0.0f, 0.0f, 1.0f);

    float fx = uv.x - floor(uv.x);
    float fy = uv.y - floor(uv.y);
    if(fx < 0) fx += 1.0f;
    if(fy < 0) fy += 1.0f;

    int tx = (int)(fx * sampler.w);
    int ty = (int)(fy * sampler.h);

    if(tx < 0) tx = 0;
    if(tx >= sampler.w) tx = sampler.w - 1;
    if(ty < 0) ty = 0;
    if(ty >= sampler.h) ty = sampler.h - 1;

    return sampler.data[ty * sampler.w + tx];
}

#if !defined(SUMI_NO_IOSTREAM)
inline std::ostream& operator<<(std::ostream& os, const vec2& v) {
    os << "(" << v.x << ", " << v.y << ")";
    return os;
}
inline std::ostream& operator<<(std::ostream& os, const vec3& v) {
    os << "(" << v.x << ", " << v.y << ", " << v.z << ")";
    return os;
}
inline std::ostream& operator<<(std::ostream& os, const vec4& v) {
    os << "(" << v.x << ", " << v.y << ", " << v.z << ", " << v.w << ")";
    return os;
}
#endif // !SUMI_NO_IOSTREAM

#else // SUMI_USE_NATIVE_TYPES — Metal: native types + equivalent formulas

// -------------------------------------------------------------------------------------------------
// Quaternion: (x, y, z, w) storage, same convention as the CPU branch.
// -------------------------------------------------------------------------------------------------

struct quat {
    union { float x, i; };
    union { float y, j; };
    union { float z, k; };
    union { float w, r; };

    SUMI_CTX quat() : x(0.0f), y(0.0f), z(0.0f), w(1.0f) {}
    SUMI_CTX explicit quat(float s) : x(0.0f), y(0.0f), z(0.0f), w(s) {}
    SUMI_CTX quat(float _w, float _x, float _y, float _z) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX quat(float _w, const vec3& v) : x(v.x), y(v.y), z(v.z), w(_w) {}

    static SUMI_CTX quat from_xyzw(float x_, float y_, float z_, float w_) {
        quat q; q.x = x_; q.y = y_; q.z = z_; q.w = w_; return q;
    }
    static SUMI_CTX quat from_wxyz(float w_, float x_, float y_, float z_) { return quat(w_, x_, y_, z_); }

    SUMI_CTX float& operator[](int idx) { switch (idx) { case 0: return x; case 1: return y; case 2: return z; default: return w; } }
    SUMI_CTX const float& operator[](int idx) const { switch (idx) { case 0: return x; case 1: return y; case 2: return z; default: return w; } }

    SUMI_CTX quat operator-() const { return quat(-w, -x, -y, -z); }
    SUMI_CTX quat operator+(const quat& q) const { return quat(w+q.w, x+q.x, y+q.y, z+q.z); }
    SUMI_CTX quat operator-(const quat& q) const { return quat(w-q.w, x-q.x, y-q.y, z-q.z); }
    SUMI_CTX quat operator*(float s) const { return quat(w*s, x*s, y*s, z*s); }
    SUMI_CTX quat operator/(float s) const { return quat(w/s, x/s, y/s, z/s); }
    SUMI_CTX quat& operator+=(const quat& q) { w+=q.w; x+=q.x; y+=q.y; z+=q.z; return *this; }
    SUMI_CTX quat& operator-=(const quat& q) { w-=q.w; x-=q.x; y-=q.y; z-=q.z; return *this; }
    SUMI_CTX quat& operator*=(float s) { w*=s; x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX quat& operator/=(float s) { w/=s; x/=s; y/=s; z/=s; return *this; }
    SUMI_CTX bool operator==(const quat& q) const { return w == q.w && x == q.x && y == q.y && z == q.z; }
    SUMI_CTX bool operator!=(const quat& q) const { return !(*this == q); }

    SUMI_CTX quat operator*(const quat& q) const {
        return quat(
            w*q.w - x*q.x - y*q.y - z*q.z,
            w*q.x + x*q.w + y*q.z - z*q.y,
            w*q.y - x*q.z + y*q.w + z*q.x,
            w*q.z + x*q.y - y*q.x + z*q.w
        );
    }
    SUMI_CTX quat& operator*=(const quat& q) { *this = *this * q; return *this; }
};

inline SUMI_CTX quat operator*(float s, const quat& q) { return q * s; }

// GLSL-style names metal_stdlib does not provide
SUMI_CTX inline float radians(float d) { return d * (SUMI_PI / 180.0f); }
SUMI_CTX inline float degrees(float r) { return r * (180.0f / SUMI_PI); }
SUMI_CTX inline float inversesqrt(float x) { return metal::rsqrt(x); }
SUMI_CTX inline vec2 inversesqrt(const vec2& v) { return metal::rsqrt(v); }
SUMI_CTX inline vec3 inversesqrt(const vec3& v) { return metal::rsqrt(v); }
SUMI_CTX inline vec4 inversesqrt(const vec4& v) { return metal::rsqrt(v); }
SUMI_CTX inline float mod(float x, float y) { return x - y * floor(x / y); }
SUMI_CTX inline vec2 mod(const vec2& x, const vec2& y) { return x - y * floor(x / y); }
SUMI_CTX inline vec3 mod(const vec3& x, const vec3& y) { return x - y * floor(x / y); }
SUMI_CTX inline vec4 mod(const vec4& x, const vec4& y) { return x - y * floor(x / y); }
SUMI_CTX inline vec2 mod(const vec2& x, float y) { return x - y * floor(x / y); }
SUMI_CTX inline vec3 mod(const vec3& x, float y) { return x - y * floor(x / y); }
SUMI_CTX inline vec4 mod(const vec4& x, float y) { return x - y * floor(x / y); }
SUMI_CTX inline float atan(float y, float x) { return metal::atan2(y, x); }
SUMI_CTX inline vec2 atan(const vec2& y, const vec2& x) { return metal::atan2(y, x); }
SUMI_CTX inline vec3 atan(const vec3& y, const vec3& x) { return metal::atan2(y, x); }
SUMI_CTX inline vec4 atan(const vec4& y, const vec4& x) { return metal::atan2(y, x); }

// Matrix inverses (metal_stdlib has no inverse())
SUMI_CTX inline mat2 inverse(const mat2& m) {
    float det = determinant(m);
    if (abs(det) <= SUMI_EPSILON) return mat2(0.0f);
    float invDet = 1.0f / det;
    return mat2(
         m[1][1] * invDet, -m[0][1] * invDet,
        -m[1][0] * invDet,  m[0][0] * invDet
    );
}
SUMI_CTX inline mat3 inverse(const mat3& m) {
    float det = determinant(m);
    if (abs(det) <= SUMI_EPSILON) return mat3(0.0f);
    float invDet = 1.0f / det;
    mat3 r(0.0f);
    r[0][0] =  (m[1][1] * m[2][2] - m[2][1] * m[1][2]) * invDet;
    r[0][1] = -(m[0][1] * m[2][2] - m[2][1] * m[0][2]) * invDet;
    r[0][2] =  (m[0][1] * m[1][2] - m[1][1] * m[0][2]) * invDet;
    r[1][0] = -(m[1][0] * m[2][2] - m[2][0] * m[1][2]) * invDet;
    r[1][1] =  (m[0][0] * m[2][2] - m[2][0] * m[0][2]) * invDet;
    r[1][2] = -(m[0][0] * m[1][2] - m[1][0] * m[0][2]) * invDet;
    r[2][0] =  (m[1][0] * m[2][1] - m[2][0] * m[1][1]) * invDet;
    r[2][1] = -(m[0][0] * m[2][1] - m[2][0] * m[0][1]) * invDet;
    r[2][2] =  (m[0][0] * m[1][1] - m[1][0] * m[0][1]) * invDet;
    return r;
}
SUMI_CTX inline mat4 inverse(const mat4& m) {
    float a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    float a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    float a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    float a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];

    float b00 = a00 * a11 - a01 * a10;
    float b01 = a00 * a12 - a02 * a10;
    float b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11;
    float b04 = a01 * a13 - a03 * a11;
    float b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30;
    float b07 = a20 * a32 - a22 * a30;
    float b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31;
    float b10 = a21 * a33 - a23 * a31;
    float b11 = a22 * a33 - a23 * a32;

    float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    float m0 = max(max(abs(a00), abs(a01)), max(abs(a02), abs(a03)));
    float m1 = max(max(abs(a10), abs(a11)), max(abs(a12), abs(a13)));
    float m2 = max(max(abs(a20), abs(a21)), max(abs(a22), abs(a23)));
    float m3 = max(max(abs(a30), abs(a31)), max(abs(a32), abs(a33)));
    if (abs(det) <= SUMI_EPSILON * (m0 * m1 * m2 * m3)) return mat4(0.0f);
    float invDet = 1.0f / det;

    mat4 r(1.0f);
    r[0][0] = ( a11 * b11 - a12 * b10 + a13 * b09) * invDet;
    r[0][1] = (-a01 * b11 + a02 * b10 - a03 * b09) * invDet;
    r[0][2] = ( a31 * b05 - a32 * b04 + a33 * b03) * invDet;
    r[0][3] = (-a21 * b05 + a22 * b04 - a23 * b03) * invDet;
    r[1][0] = (-a10 * b11 + a12 * b08 - a13 * b07) * invDet;
    r[1][1] = ( a00 * b11 - a02 * b08 + a03 * b07) * invDet;
    r[1][2] = (-a30 * b05 + a32 * b02 - a33 * b01) * invDet;
    r[1][3] = ( a20 * b05 - a22 * b02 + a23 * b01) * invDet;
    r[2][0] = ( a10 * b10 - a11 * b08 + a13 * b06) * invDet;
    r[2][1] = (-a00 * b10 + a01 * b08 - a03 * b06) * invDet;
    r[2][2] = ( a30 * b04 - a31 * b02 + a33 * b00) * invDet;
    r[2][3] = (-a20 * b04 + a21 * b02 - a23 * b00) * invDet;
    r[3][0] = (-a10 * b09 + a11 * b07 - a12 * b06) * invDet;
    r[3][1] = ( a00 * b09 - a01 * b07 + a02 * b06) * invDet;
    r[3][2] = (-a30 * b03 + a31 * b01 - a32 * b00) * invDet;
    r[3][3] = ( a20 * b03 - a21 * b01 + a22 * b00) * invDet;
    return r;
}

SUMI_CTX inline mat4 inverseRigid(const mat4& m) {
    mat4 r(1.0f);
    r[0][0] = m[0][0]; r[0][1] = m[1][0]; r[0][2] = m[2][0];
    r[1][0] = m[0][1]; r[1][1] = m[1][1]; r[1][2] = m[2][1];
    r[2][0] = m[0][2]; r[2][1] = m[1][2]; r[2][2] = m[2][2];
    float tx = m[3][0], ty = m[3][1], tz = m[3][2];
    r[3][0] = -(m[0][0]*tx + m[0][1]*ty + m[0][2]*tz);
    r[3][1] = -(m[1][0]*tx + m[1][1]*ty + m[1][2]*tz);
    r[3][2] = -(m[2][0]*tx + m[2][1]*ty + m[2][2]*tz);
    return r;
}
SUMI_CTX inline mat4 inverseAffine(const mat4& m) {
    mat3 a(vec3(m[0][0], m[0][1], m[0][2]),
           vec3(m[1][0], m[1][1], m[1][2]),
           vec3(m[2][0], m[2][1], m[2][2]));
    mat3 ia = inverse(a);
    vec3 t(m[3][0], m[3][1], m[3][2]);
    vec3 nt = -(ia * t);
    mat4 r(1.0f);
    r[0] = vec4(ia[0], 0.0f);
    r[1] = vec4(ia[1], 0.0f);
    r[2] = vec4(ia[2], 0.0f);
    r[3] = vec4(nt, 1.0f);
    return r;
}

// Projections (RH variants; LH/frustum/ortho variants are shared below)
SUMI_CTX inline mat4 perspectiveRH_NO(float fovy, float aspect, float zNear, float zFar) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = -(zFar + zNear) / (zFar - zNear);
    r[2][3] = -1.0f;
    r[3][2] = -(2.0f * zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 perspectiveRH_ZO(float fovy, float aspect, float zNear, float zFar) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = -zFar / (zFar - zNear);
    r[2][3] = -1.0f;
    r[3][2] = -(zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 perspectiveReverseZ(float fovy, float aspect, float zNear, float zFar) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = zNear / (zFar - zNear);
    r[2][3] = -1.0f;
    r[3][2] = (zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 perspectiveInfiniteReverseZ(float fovy, float aspect, float zNear) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = 0.0f;
    r[2][3] = -1.0f;
    r[3][2] = zNear;
    return r;
}
SUMI_CTX inline mat4 perspective(float fovy, float aspect, float zNear, float zFar) {
    return perspectiveRH_NO(fovy, aspect, zNear, zFar);
}
SUMI_CTX inline mat4 perspectiveRH(float fovy, float aspect, float zNear, float zFar) {
    return perspectiveRH_NO(fovy, aspect, zNear, zFar);
}
SUMI_CTX inline mat4 orthoRH_NO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(1.0f);
    r[0][0] = 2.0f / (right - left);
    r[1][1] = 2.0f / (top - bottom);
    r[2][2] = -2.0f / (zFar - zNear);
    r[3][0] = -(right + left) / (right - left);
    r[3][1] = -(top + bottom) / (top - bottom);
    r[3][2] = -(zFar + zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 orthoRH_ZO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(1.0f);
    r[0][0] = 2.0f / (right - left);
    r[1][1] = 2.0f / (top - bottom);
    r[2][2] = -1.0f / (zFar - zNear);
    r[3][0] = -(right + left) / (right - left);
    r[3][1] = -(top + bottom) / (top - bottom);
    r[3][2] = -zNear / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 ortho(float left, float right, float bottom, float top, float zNear, float zFar) {
    return orthoRH_NO(left, right, bottom, top, zNear, zFar);
}
SUMI_CTX inline mat4 lookAt(const vec3& eye, const vec3& center, const vec3& up) {
    vec3 f(normalize(center - eye));
    vec3 s(normalize(cross(f, up)));
    vec3 u(cross(s, f));
    mat4 r(1.0f);
    r[0][0] = s.x; r[1][0] = s.y; r[2][0] = s.z;
    r[0][1] = u.x; r[1][1] = u.y; r[2][1] = u.z;
    r[0][2] =-f.x; r[1][2] =-f.y; r[2][2] =-f.z;
    r[3][0] =-dot(s, eye);
    r[3][1] =-dot(u, eye);
    r[3][2] = dot(f, eye);
    return r;
}
SUMI_CTX inline mat4 lookAtRH(const vec3& eye, const vec3& center, const vec3& up) {
    return lookAt(eye, center, up);
}
SUMI_CTX inline mat4 lookAtLH(const vec3& eye, const vec3& center, const vec3& up) {
    vec3 f(normalize(center - eye));
    vec3 s(normalize(cross(up, f)));
    vec3 u(cross(f, s));
    mat4 r(1.0f);
    r[0][0] = s.x; r[1][0] = s.y; r[2][0] = s.z;
    r[0][1] = u.x; r[1][1] = u.y; r[2][1] = u.z;
    r[0][2] = f.x; r[1][2] = f.y; r[2][2] = f.z;
    r[3][0] = -dot(s, eye);
    r[3][1] = -dot(u, eye);
    r[3][2] = -dot(f, eye);
    return r;
}

// Quaternion operations (formulas equivalent to the C core)
SUMI_CTX inline float dot(const quat& a, const quat& b) { return a.w*b.w + a.x*b.x + a.y*b.y + a.z*b.z; }
SUMI_CTX inline float length(const quat& q) { return sqrt(dot(q, q)); }
SUMI_CTX inline quat normalize(const quat& q) {
    float l = length(q);
    return l > SUMI_EPSILON ? q / l : quat();
}
SUMI_CTX inline quat conjugate(const quat& q) { return quat(q.w, -q.x, -q.y, -q.z); }
SUMI_CTX inline quat inverse(const quat& q) {
    float d = dot(q, q);
    return d > SUMI_EPSILON ? conjugate(q) / d : quat();
}
SUMI_CTX inline quat angleAxis(float angle, const vec3& axis) {
    vec3 n = normalize(axis);
    float halfAngle = angle * 0.5f;
    float s = sin(halfAngle);
    return quat(cos(halfAngle), n.x * s, n.y * s, n.z * s);
}
SUMI_CTX inline mat3 mat3_cast(const quat& q) {
    quat n = normalize(q);
    float xx = n.x * n.x, yy = n.y * n.y, zz = n.z * n.z;
    float xy = n.x * n.y, xz = n.x * n.z, yz = n.y * n.z;
    float wx = n.w * n.x, wy = n.w * n.y, wz = n.w * n.z;
    return mat3(
        1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy),
        2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx),
        2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy)
    );
}
SUMI_CTX inline mat4 mat4_cast(const quat& q) {
    mat3 r = mat3_cast(q);
    return mat4(
        vec4(r[0], 0.0f),
        vec4(r[1], 0.0f),
        vec4(r[2], 0.0f),
        vec4(0.0f, 0.0f, 0.0f, 1.0f)
    );
}
SUMI_CTX inline vec3 operator*(const quat& q, const vec3& v) {
    vec3 qv(q.x, q.y, q.z);
    vec3 t = 2.0f * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}
SUMI_CTX inline quat slerp(const quat& x, const quat& y, float a) {
    quat z = y;
    float cosTheta = dot(x, y);
    if (cosTheta < 0.0f) { z = -y; cosTheta = -cosTheta; }
    if (cosTheta > 1.0f - SUMI_EPSILON) {
        return normalize(x * (1.0f - a) + z * a);
    }
    float theta = acos(clamp(cosTheta, -1.0f, 1.0f));
    float sinTheta = sin(theta);
    float w0 = sin((1.0f - a) * theta) / sinTheta;
    float w1 = sin(a * theta) / sinTheta;
    return normalize(x * w0 + z * w1);
}

#endif // SUMI_USE_NATIVE_TYPES

// =================================================================================================
// Shared across backends: utilities, transforms, and the v2 API surface
// =================================================================================================

namespace detail {

SUMI_CTX inline uint32_t floatBits(float f) {
#if defined(__METAL_VERSION__)
    return as_type<uint>(f);
#elif defined(__CUDACC__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}
SUMI_CTX inline float uintBitsToFloat(uint32_t u) {
#if defined(__METAL_VERSION__)
    return as_type<float>(u);
#elif defined(__CUDACC__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

} // namespace detail

SUMI_CTX inline bvec2 not_(const bvec2& v) { return bvec2(!v.x, !v.y); }
SUMI_CTX inline bvec3 not_(const bvec3& v) { return bvec3(!v.x, !v.y, !v.z); }
SUMI_CTX inline bvec4 not_(const bvec4& v) { return bvec4(!v.x, !v.y, !v.z, !v.w); }
SUMI_CTX inline bvec2 equal(const vec2& a, const vec2& b) { return bvec2(a.x == b.x, a.y == b.y); }
SUMI_CTX inline bvec3 equal(const vec3& a, const vec3& b) { return bvec3(a.x == b.x, a.y == b.y, a.z == b.z); }
SUMI_CTX inline bvec4 equal(const vec4& a, const vec4& b) { return bvec4(a.x == b.x, a.y == b.y, a.z == b.z, a.w == b.w); }
SUMI_CTX inline bvec2 notEqual(const vec2& a, const vec2& b) { return bvec2(a.x != b.x, a.y != b.y); }
SUMI_CTX inline bvec3 notEqual(const vec3& a, const vec3& b) { return bvec3(a.x != b.x, a.y != b.y, a.z != b.z); }
SUMI_CTX inline bvec4 notEqual(const vec4& a, const vec4& b) { return bvec4(a.x != b.x, a.y != b.y, a.z != b.z, a.w != b.w); }
SUMI_CTX inline bvec2 lessThan(const vec2& a, const vec2& b) { return bvec2(a.x < b.x, a.y < b.y); }
SUMI_CTX inline bvec3 lessThan(const vec3& a, const vec3& b) { return bvec3(a.x < b.x, a.y < b.y, a.z < b.z); }
SUMI_CTX inline bvec4 lessThan(const vec4& a, const vec4& b) { return bvec4(a.x < b.x, a.y < b.y, a.z < b.z, a.w < b.w); }
SUMI_CTX inline bvec2 lessThanEqual(const vec2& a, const vec2& b) { return bvec2(a.x <= b.x, a.y <= b.y); }
SUMI_CTX inline bvec3 lessThanEqual(const vec3& a, const vec3& b) { return bvec3(a.x <= b.x, a.y <= b.y, a.z <= b.z); }
SUMI_CTX inline bvec4 lessThanEqual(const vec4& a, const vec4& b) { return bvec4(a.x <= b.x, a.y <= b.y, a.z <= b.z, a.w <= b.w); }
SUMI_CTX inline bvec2 greaterThan(const vec2& a, const vec2& b) { return bvec2(a.x > b.x, a.y > b.y); }
SUMI_CTX inline bvec3 greaterThan(const vec3& a, const vec3& b) { return bvec3(a.x > b.x, a.y > b.y, a.z > b.z); }
SUMI_CTX inline bvec4 greaterThan(const vec4& a, const vec4& b) { return bvec4(a.x > b.x, a.y > b.y, a.z > b.z, a.w > b.w); }
SUMI_CTX inline bvec2 greaterThanEqual(const vec2& a, const vec2& b) { return bvec2(a.x >= b.x, a.y >= b.y); }
SUMI_CTX inline bvec3 greaterThanEqual(const vec3& a, const vec3& b) { return bvec3(a.x >= b.x, a.y >= b.y, a.z >= b.z); }
SUMI_CTX inline bvec4 greaterThanEqual(const vec4& a, const vec4& b) { return bvec4(a.x >= b.x, a.y >= b.y, a.z >= b.z, a.w >= b.w); }

SUMI_CTX inline vec2 mix(const vec2& x, const vec2& y, const bvec2& a) { return vec2(a.x ? y.x : x.x, a.y ? y.y : x.y); }
SUMI_CTX inline vec3 mix(const vec3& x, const vec3& y, const bvec3& a) { return vec3(a.x ? y.x : x.x, a.y ? y.y : x.y, a.z ? y.z : x.z); }
SUMI_CTX inline vec4 mix(const vec4& x, const vec4& y, const bvec4& a) { return vec4(a.x ? y.x : x.x, a.y ? y.y : x.y, a.z ? y.z : x.z, a.w ? y.w : x.w); }

SUMI_CTX inline mat2 matrixCompMult(const mat2& a, const mat2& b) { return mat2(a[0] * b[0], a[1] * b[1]); }
SUMI_CTX inline mat3 matrixCompMult(const mat3& a, const mat3& b) { return mat3(a[0] * b[0], a[1] * b[1], a[2] * b[2]); }
SUMI_CTX inline mat4 matrixCompMult(const mat4& a, const mat4& b) { return mat4(a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]); }

SUMI_CTX inline mat2 outerProduct(const vec2& c, const vec2& r) { return mat2(c * r.x, c * r.y); }
SUMI_CTX inline mat3 outerProduct(const vec3& c, const vec3& r) { return mat3(c * r.x, c * r.y, c * r.z); }
SUMI_CTX inline mat4 outerProduct(const vec4& c, const vec4& r) { return mat4(c * r.x, c * r.y, c * r.z, c * r.w); }

// Matrix transforms
SUMI_CTX inline mat4 translate(const mat4& m, const vec3& v) {
    mat4 r = m;
    r[3] = m[0]*v.x + m[1]*v.y + m[2]*v.z + m[3];
    return r;
}
SUMI_CTX inline mat4 translate(const vec3& v) { return translate(mat4(1.0f), v); }

SUMI_CTX inline mat4 scale(const mat4& m, const vec3& v) {
    mat4 r;
    r[0] = m[0] * v.x;
    r[1] = m[1] * v.y;
    r[2] = m[2] * v.z;
    r[3] = m[3];
    return r;
}
SUMI_CTX inline mat4 scale(const vec3& v) { return scale(mat4(1.0f), v); }

SUMI_CTX inline mat4 rotate(const mat4& m, float angle, const vec3& axis) {
    float c = cos(angle);
    float s = sin(angle);
    vec3 a = normalize(axis);
    vec3 temp = a * (1.0f - c);

    mat4 R(1.0f); // explicit identity (MSL default ctor is NOT identity)
    R[0][0] = c + temp.x * a.x;
    R[0][1] = temp.x * a.y + s * a.z;
    R[0][2] = temp.x * a.z - s * a.y;
    R[1][0] = temp.y * a.x - s * a.z;
    R[1][1] = c + temp.y * a.y;
    R[1][2] = temp.y * a.z + s * a.x;
    R[2][0] = temp.z * a.x + s * a.y;
    R[2][1] = temp.z * a.y - s * a.x;
    R[2][2] = c + temp.z * a.z;
    return m * R;
}
SUMI_CTX inline mat4 rotate(float angle, const vec3& axis) { return rotate(mat4(1.0f), angle, axis); }

// Quaternion helpers shared by both backends
SUMI_CTX inline float angle(const quat& q) {
    quat n = normalize(q);
    return 2.0f * acos(clamp(n.w, -1.0f, 1.0f));
}
SUMI_CTX inline vec3 axis(const quat& q) {
    quat n = normalize(q);
    float s2 = 1.0f - n.w * n.w;
    if (s2 <= SUMI_EPSILON) return vec3(0.0f, 0.0f, 1.0f);
    float invS = inversesqrt(s2);
    return vec3(n.x * invS, n.y * invS, n.z * invS);
}
SUMI_CTX inline mat4 toMat4(const quat& q) { return mat4_cast(q); }
SUMI_CTX inline vec3 rotate(const quat& q, const vec3& v) { return q * v; }
SUMI_CTX inline quat mix(const quat& x, const quat& y, float a) {
    return normalize(x * (1.0f - a) + y * a);
}
SUMI_CTX inline quat quatFromXYZW(float x, float y, float z, float w) { return quat(w, x, y, z); }
SUMI_CTX inline quat quatFromXYZW(const vec4& v) { return quat(v.w, v.x, v.y, v.z); }
SUMI_CTX inline vec4 quatToXYZW(const quat& q) { return vec4(q.x, q.y, q.z, q.w); }

// =================================================================================================
// Clip space: remaining conventions + v2 snake_case API
// =================================================================================================

enum class ClipDepth {
    NegativeOneToOne,   // near -> -1, far -> +1  (OpenGL default)
    ZeroToOne,          // near ->  0, far -> +1  (Vulkan / Metal / D3D)
    ReverseZ,           // near ->  1, far ->  0  ([0,1] reversed)
    InfiniteReverseZ    // near ->  1, far ->  0  (far plane at infinity)
};

SUMI_CTX inline mat4 perspectiveLH_NO(float fovy, float aspect, float zNear, float zFar) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = (zFar + zNear) / (zFar - zNear);
    r[2][3] = 1.0f;
    r[3][2] = -(2.0f * zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 perspectiveLH_ZO(float fovy, float aspect, float zNear, float zFar) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = zFar / (zFar - zNear);
    r[2][3] = 1.0f;
    r[3][2] = -(zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 perspectiveInfinite(float fovy, float aspect, float zNear) {
    float tanHalfFovy = tan(fovy / 2.0f);
    mat4 r(0.0f);
    r[0][0] = 1.0f / (aspect * tanHalfFovy);
    r[1][1] = 1.0f / (tanHalfFovy);
    r[2][2] = -1.0f;
    r[2][3] = -1.0f;
    r[3][2] = -2.0f * zNear;
    return r;
}
SUMI_CTX inline mat4 perspective(float fovy, float aspect, float zNear, float zFar, ClipDepth depth) {
    switch (depth) {
        case ClipDepth::ZeroToOne:        return perspectiveRH_ZO(fovy, aspect, zNear, zFar);
        case ClipDepth::ReverseZ:         return perspectiveReverseZ(fovy, aspect, zNear, zFar);
        case ClipDepth::InfiniteReverseZ: return perspectiveInfiniteReverseZ(fovy, aspect, zNear);
        default:                          return perspectiveRH_NO(fovy, aspect, zNear, zFar);
    }
}

SUMI_CTX inline mat4 frustumRH_NO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(0.0f);
    r[0][0] = (2.0f * zNear) / (right - left);
    r[1][1] = (2.0f * zNear) / (top - bottom);
    r[2][0] = (right + left) / (right - left);
    r[2][1] = (top + bottom) / (top - bottom);
    r[2][2] = -(zFar + zNear) / (zFar - zNear);
    r[2][3] = -1.0f;
    r[3][2] = -(2.0f * zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 frustumRH_ZO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(0.0f);
    r[0][0] = (2.0f * zNear) / (right - left);
    r[1][1] = (2.0f * zNear) / (top - bottom);
    r[2][0] = (right + left) / (right - left);
    r[2][1] = (top + bottom) / (top - bottom);
    r[2][2] = -zFar / (zFar - zNear);
    r[2][3] = -1.0f;
    r[3][2] = -(zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 frustumLH_NO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(0.0f);
    r[0][0] = (2.0f * zNear) / (right - left);
    r[1][1] = (2.0f * zNear) / (top - bottom);
    r[2][0] = -(right + left) / (right - left);
    r[2][1] = -(top + bottom) / (top - bottom);
    r[2][2] = (zFar + zNear) / (zFar - zNear);
    r[2][3] = 1.0f;
    r[3][2] = -(2.0f * zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 frustumLH_ZO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(0.0f);
    r[0][0] = (2.0f * zNear) / (right - left);
    r[1][1] = (2.0f * zNear) / (top - bottom);
    r[2][0] = -(right + left) / (right - left);
    r[2][1] = -(top + bottom) / (top - bottom);
    r[2][2] = zFar / (zFar - zNear);
    r[2][3] = 1.0f;
    r[3][2] = -(zFar * zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 frustum(float left, float right, float bottom, float top, float zNear, float zFar) {
    return frustumRH_NO(left, right, bottom, top, zNear, zFar);
}

SUMI_CTX inline mat4 orthoLH_NO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(1.0f);
    r[0][0] = 2.0f / (right - left);
    r[1][1] = 2.0f / (top - bottom);
    r[2][2] = 2.0f / (zFar - zNear);
    r[3][0] = -(right + left) / (right - left);
    r[3][1] = -(top + bottom) / (top - bottom);
    r[3][2] = -(zFar + zNear) / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 orthoLH_ZO(float left, float right, float bottom, float top, float zNear, float zFar) {
    mat4 r(1.0f);
    r[0][0] = 2.0f / (right - left);
    r[1][1] = 2.0f / (top - bottom);
    r[2][2] = 1.0f / (zFar - zNear);
    r[3][0] = -(right + left) / (right - left);
    r[3][1] = -(top + bottom) / (top - bottom);
    r[3][2] = -zNear / (zFar - zNear);
    return r;
}
SUMI_CTX inline mat4 ortho(float left, float right, float bottom, float top) {
    mat4 r(1.0f);
    r[0][0] = 2.0f / (right - left);
    r[1][1] = 2.0f / (top - bottom);
    r[3][0] = -(right + left) / (right - left);
    r[3][1] = -(top + bottom) / (top - bottom);
    return r;
}

// v2 snake_case names (C-core aligned)
SUMI_CTX inline mat4 perspective_no(float fovy, float aspect, float zNear, float zFar) { return perspectiveRH_NO(fovy, aspect, zNear, zFar); }
SUMI_CTX inline mat4 perspective_zo(float fovy, float aspect, float zNear, float zFar) { return perspectiveRH_ZO(fovy, aspect, zNear, zFar); }
SUMI_CTX inline mat4 perspective_rev_z(float fovy, float aspect, float zNear, float zFar) { return perspectiveReverseZ(fovy, aspect, zNear, zFar); }
SUMI_CTX inline mat4 perspective_rev_z_inf(float fovy, float aspect, float zNear) { return perspectiveInfiniteReverseZ(fovy, aspect, zNear); }
SUMI_CTX inline mat4 ortho_no(float l, float r, float b, float t, float n, float f) { return orthoRH_NO(l, r, b, t, n, f); }
SUMI_CTX inline mat4 ortho_zo(float l, float r, float b, float t, float n, float f) { return orthoRH_ZO(l, r, b, t, n, f); }
SUMI_CTX inline mat4 inverse_rigid(const mat4& m) { return inverseRigid(m); }
SUMI_CTX inline mat4 inverse_affine(const mat4& m) { return inverseAffine(m); }

// =================================================================================================
// v2: TRS, ONB, quaternion construction/decomposition, dual quaternions
// =================================================================================================

SUMI_CTX inline mat4 from_trs(const vec3& t, const quat& r, const vec3& s) {
    mat3 rot = mat3_cast(r);
    mat4 m;
    m[0] = vec4(rot[0] * s.x, 0.0f);
    m[1] = vec4(rot[1] * s.y, 0.0f);
    m[2] = vec4(rot[2] * s.z, 0.0f);
    m[3] = vec4(t, 1.0f);
    return m;
}
SUMI_CTX inline quat quat_from_mat3(const mat3& m); // defined below (Shepperd)

/* Assumes no shear; mirrored transforms flip the X scale. Returns false for
 * degenerate (zero-scale) columns. */
SUMI_CTX inline bool decompose_trs(const mat4& m, vec3* t, quat* r, vec3* s) {
    *t = vec3(m[3].x, m[3].y, m[3].z);
    vec3 c0(m[0].x, m[0].y, m[0].z);
    vec3 c1(m[1].x, m[1].y, m[1].z);
    vec3 c2(m[2].x, m[2].y, m[2].z);
    float sx = length(c0), sy = length(c1), sz = length(c2);
    if (sx <= SUMI_EPSILON || sy <= SUMI_EPSILON || sz <= SUMI_EPSILON) return false;
    if (determinant(mat3(c0, c1, c2)) < 0.0f) sx = -sx;
    *s = vec3(sx, sy, sz);
    mat3 rot(c0 * (1.0f / sx), c1 * (1.0f / sy), c2 * (1.0f / sz));
    *r = quat_from_mat3(rot);
    return true;
}

/* Duff et al. 2017 branchless orthonormal basis; n must be unit length. */
SUMI_CTX inline void onb_duff(const vec3& n, vec3* t, vec3* b) {
    float sg = (n.z < 0.0f) ? -1.0f : 1.0f;
    float a = -1.0f / (sg + n.z);
    float bb = n.x * n.y * a;
    *t = vec3(1.0f + sg * n.x * n.x * a, sg * bb, -sg * n.x);
    *b = vec3(bb, sg + n.y * n.y * a, -n.y);
}

/* Shortest-arc rotation taking unit vector a to unit vector b. */
SUMI_CTX inline quat quat_from_to(const vec3& a, const vec3& b) {
    float d = dot(a, b);
    if (d >= 1.0f - SUMI_EPSILON) return quat();
    if (d <= -1.0f + SUMI_EPSILON) {
        vec3 h = (abs(a.x) < 0.57735026919f) ? vec3(1.0f, 0.0f, 0.0f)
               : ((abs(a.y) < 0.57735026919f) ? vec3(0.0f, 1.0f, 0.0f)
                                              : vec3(0.0f, 0.0f, 1.0f));
        vec3 ax = normalize(cross(a, h));
        return quat(0.0f, ax);
    }
    vec3 c = cross(a, b);
    float s = sqrt((1.0f + d) * 2.0f);
    float inv = 1.0f / s;
    return normalize(quat(s * 0.5f, c * inv));
}
/* Rotation matrix -> quaternion (Shepperd's method). */
SUMI_CTX inline quat quat_from_mat3(const mat3& m) {
    float m00 = m[0][0], m11 = m[1][1], m22 = m[2][2];
    float trace = m00 + m11 + m22;
    quat q;
    if (trace > 0.0f) {
        float s = sqrt(trace + 1.0f) * 2.0f;
        q = quat(0.25f * s,
                 (m[1][2] - m[2][1]) / s,
                 (m[2][0] - m[0][2]) / s,
                 (m[0][1] - m[1][0]) / s);
    } else if (m00 > m11 && m00 > m22) {
        float s = sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = quat((m[1][2] - m[2][1]) / s,
                 0.25f * s,
                 (m[1][0] + m[0][1]) / s,
                 (m[2][0] + m[0][2]) / s);
    } else if (m11 > m22) {
        float s = sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = quat((m[2][0] - m[0][2]) / s,
                 (m[1][0] + m[0][1]) / s,
                 0.25f * s,
                 (m[2][1] + m[1][2]) / s);
    } else {
        float s = sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = quat((m[0][1] - m[1][0]) / s,
                 (m[2][0] + m[0][2]) / s,
                 (m[2][1] + m[1][2]) / s,
                 0.25f * s);
    }
    return normalize(q);
}
/* Rotation whose +Z axis points along forward (Unity LookRotation convention). */
SUMI_CTX inline quat quat_look_rotation(const vec3& forward, const vec3& up) {
    vec3 z = normalize(forward);
    vec3 x = cross(up, z);
    if (length(x) <= SUMI_EPSILON) {
        vec3 alt = (abs(z.y) < 0.999f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
        x = cross(alt, z);
    }
    x = normalize(x);
    vec3 y = cross(z, x);
    return quat_from_mat3(mat3(x, y, z));
}
/* Swing-twist decomposition about a unit axis: q = swing * twist. */
SUMI_CTX inline void swing_twist(const quat& q, const vec3& axis, quat* swing, quat* twist) {
    vec3 qv(q.x, q.y, q.z);
    vec3 p = axis * dot(qv, axis);
    quat tw = normalize(quat(q.w, p));
    *twist = tw;
    *swing = q * conjugate(tw);
}

/* Unit dual quaternion: real = rotation, dual = 0.5 * t * real.
 * NOTE: sumi::dquat remains the DOUBLE-precision quaternion (sumi_f64.h);
 * the dual quaternion is sumi::dualquat, mirroring C's sumi_dualquat. */
struct dualquat {
    quat real, dual;

    SUMI_CTX dualquat() : real(), dual(0.0f, 0.0f, 0.0f, 0.0f) {}

    static SUMI_CTX dualquat from_rt(const quat& r, const vec3& t) {
        dualquat d;
        d.real = r; // assumed unit
        quat tq(0.0f, t);
        d.dual = (tq * r) * 0.5f;
        return d;
    }
    SUMI_CTX dualquat normalized() const {
        float n = length(real);
        if (n <= SUMI_EPSILON) return dualquat();
        dualquat d;
        d.real = real * (1.0f / n);
        d.dual = dual * (1.0f / n);
        float corr = dot(d.real, d.dual);
        d.dual = d.dual - d.real * corr;
        return d;
    }
    SUMI_CTX vec3 transform_vector(const vec3& v) const { return real * v; }
    SUMI_CTX vec3 transform_point(const vec3& v) const {
        quat tq = (dual * conjugate(real)) * 2.0f;
        vec3 t(tq.x, tq.y, tq.z);
        return (real * v) + t;
    }
};

/* SUMI_H_PART2_ANCHOR */

} // namespace sumi

// Extended type families.
#include "sumi_integer.h"
#include "sumi_double.h"
#include "sumi_half.h"

// Alias for ease of migration/use
namespace glsl = sumi;
