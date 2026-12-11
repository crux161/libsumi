/**
 * @file sumi_double.h
 * @brief Double-precision types (dvec2/3/4, dmat2/3/4, dquat) for large-world
 *        coordinates and precision-sensitive math. Included by sumi.h.
 *
 * Not available on Metal: MSL and Apple GPUs have no double precision.
 * On CUDA these run on both host and device.
 */

#pragma once
#include "sumi.h"

#if !defined(__METAL_VERSION__)

#ifndef SUMI_DEPSILON
#define SUMI_DEPSILON 2.220446049250313e-16
#endif

namespace sumi {

// =================================================================================================
// Double vectors
// =================================================================================================

struct dvec2 {
    double x, y;

    SUMI_CTX dvec2() : x(0.0), y(0.0) {}
    SUMI_CTX explicit dvec2(double s) : x(s), y(s) {}
    SUMI_CTX dvec2(double _x, double _y) : x(_x), y(_y) {}
    SUMI_CTX dvec2(const vec2& v) : x(double(v.x)), y(double(v.y)) {}

    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return y; default: return x; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return y; default: return x; } }

    SUMI_CTX explicit operator vec2() const { return vec2(float(x), float(y)); }

    SUMI_CTX dvec2 operator-() const { return dvec2(-x, -y); }
    SUMI_CTX dvec2 operator+(const dvec2& v) const { return dvec2(x+v.x, y+v.y); }
    SUMI_CTX dvec2 operator-(const dvec2& v) const { return dvec2(x-v.x, y-v.y); }
    SUMI_CTX dvec2 operator*(const dvec2& v) const { return dvec2(x*v.x, y*v.y); }
    SUMI_CTX dvec2 operator/(const dvec2& v) const { return dvec2(x/v.x, y/v.y); }
    SUMI_CTX dvec2 operator+(double s) const { return dvec2(x+s, y+s); }
    SUMI_CTX dvec2 operator-(double s) const { return dvec2(x-s, y-s); }
    SUMI_CTX dvec2 operator*(double s) const { return dvec2(x*s, y*s); }
    SUMI_CTX dvec2 operator/(double s) const { return dvec2(x/s, y/s); }
    SUMI_CTX bool operator==(const dvec2& v) const { return x == v.x && y == v.y; }
    SUMI_CTX bool operator!=(const dvec2& v) const { return !(*this == v); }

    SUMI_CTX dvec2& operator+=(const dvec2& v) { x+=v.x; y+=v.y; return *this; }
    SUMI_CTX dvec2& operator-=(const dvec2& v) { x-=v.x; y-=v.y; return *this; }
    SUMI_CTX dvec2& operator*=(const dvec2& v) { x*=v.x; y*=v.y; return *this; }
    SUMI_CTX dvec2& operator/=(const dvec2& v) { x/=v.x; y/=v.y; return *this; }
    SUMI_CTX dvec2& operator+=(double s) { x+=s; y+=s; return *this; }
    SUMI_CTX dvec2& operator-=(double s) { x-=s; y-=s; return *this; }
    SUMI_CTX dvec2& operator*=(double s) { x*=s; y*=s; return *this; }
    SUMI_CTX dvec2& operator/=(double s) { x/=s; y/=s; return *this; }

    SUMI_CTX dvec2 xy() const { return dvec2(x, y); }
    SUMI_CTX dvec2 yx() const { return dvec2(y, x); }
};

struct dvec3 {
    double x, y, z;

    SUMI_CTX dvec3() : x(0.0), y(0.0), z(0.0) {}
    SUMI_CTX explicit dvec3(double s) : x(s), y(s), z(s) {}
    SUMI_CTX dvec3(double _x, double _y, double _z) : x(_x), y(_y), z(_z) {}
    SUMI_CTX dvec3(const vec3& v) : x(double(v.x)), y(double(v.y)), z(double(v.z)) {}
    SUMI_CTX dvec3(const dvec2& v, double _z) : x(v.x), y(v.y), z(_z) {}
    SUMI_CTX dvec3(double _x, const dvec2& v) : x(_x), y(v.x), z(v.y) {}

    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return y; case 2: return z; default: return x; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; default: return x; } }

    SUMI_CTX explicit operator vec3() const { return vec3(float(x), float(y), float(z)); }

    SUMI_CTX dvec3 operator-() const { return dvec3(-x, -y, -z); }
    SUMI_CTX dvec3 operator+(const dvec3& v) const { return dvec3(x+v.x, y+v.y, z+v.z); }
    SUMI_CTX dvec3 operator-(const dvec3& v) const { return dvec3(x-v.x, y-v.y, z-v.z); }
    SUMI_CTX dvec3 operator*(const dvec3& v) const { return dvec3(x*v.x, y*v.y, z*v.z); }
    SUMI_CTX dvec3 operator/(const dvec3& v) const { return dvec3(x/v.x, y/v.y, z/v.z); }
    SUMI_CTX dvec3 operator+(double s) const { return dvec3(x+s, y+s, z+s); }
    SUMI_CTX dvec3 operator-(double s) const { return dvec3(x-s, y-s, z-s); }
    SUMI_CTX dvec3 operator*(double s) const { return dvec3(x*s, y*s, z*s); }
    SUMI_CTX dvec3 operator/(double s) const { return dvec3(x/s, y/s, z/s); }
    SUMI_CTX bool operator==(const dvec3& v) const { return x == v.x && y == v.y && z == v.z; }
    SUMI_CTX bool operator!=(const dvec3& v) const { return !(*this == v); }

    SUMI_CTX dvec3& operator+=(const dvec3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    SUMI_CTX dvec3& operator-=(const dvec3& v) { x-=v.x; y-=v.y; z-=v.z; return *this; }
    SUMI_CTX dvec3& operator*=(const dvec3& v) { x*=v.x; y*=v.y; z*=v.z; return *this; }
    SUMI_CTX dvec3& operator/=(const dvec3& v) { x/=v.x; y/=v.y; z/=v.z; return *this; }
    SUMI_CTX dvec3& operator+=(double s) { x+=s; y+=s; z+=s; return *this; }
    SUMI_CTX dvec3& operator-=(double s) { x-=s; y-=s; z-=s; return *this; }
    SUMI_CTX dvec3& operator*=(double s) { x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX dvec3& operator/=(double s) { x/=s; y/=s; z/=s; return *this; }

    SUMI_CTX dvec2 xy() const { return dvec2(x, y); }
    SUMI_CTX dvec2 xz() const { return dvec2(x, z); }
    SUMI_CTX dvec2 yz() const { return dvec2(y, z); }
    SUMI_CTX dvec3 xyz() const { return dvec3(x, y, z); }
    SUMI_CTX dvec3 zyx() const { return dvec3(z, y, x); }
};

struct dvec4 {
    double x, y, z, w;

    SUMI_CTX dvec4() : x(0.0), y(0.0), z(0.0), w(0.0) {}
    SUMI_CTX explicit dvec4(double s) : x(s), y(s), z(s), w(s) {}
    SUMI_CTX dvec4(double _x, double _y, double _z, double _w) : x(_x), y(_y), z(_z), w(_w) {}
    SUMI_CTX dvec4(const vec4& v) : x(double(v.x)), y(double(v.y)), z(double(v.z)), w(double(v.w)) {}
    SUMI_CTX dvec4(const dvec3& v, double _w) : x(v.x), y(v.y), z(v.z), w(_w) {}
    SUMI_CTX dvec4(double _x, const dvec3& v) : x(_x), y(v.x), z(v.y), w(v.z) {}
    SUMI_CTX dvec4(const dvec2& v, double _z, double _w) : x(v.x), y(v.y), z(_z), w(_w) {}
    SUMI_CTX dvec4(double _x, double _y, const dvec2& v) : x(_x), y(_y), z(v.x), w(v.y) {}
    SUMI_CTX dvec4(const dvec2& xy, const dvec2& zw) : x(xy.x), y(xy.y), z(zw.x), w(zw.y) {}

    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return y; case 2: return z; case 3: return w; default: return x; } }

    SUMI_CTX explicit operator vec4() const { return vec4(float(x), float(y), float(z), float(w)); }

    SUMI_CTX dvec4 operator-() const { return dvec4(-x, -y, -z, -w); }
    SUMI_CTX dvec4 operator+(const dvec4& v) const { return dvec4(x+v.x, y+v.y, z+v.z, w+v.w); }
    SUMI_CTX dvec4 operator-(const dvec4& v) const { return dvec4(x-v.x, y-v.y, z-v.z, w-v.w); }
    SUMI_CTX dvec4 operator*(const dvec4& v) const { return dvec4(x*v.x, y*v.y, z*v.z, w*v.w); }
    SUMI_CTX dvec4 operator/(const dvec4& v) const { return dvec4(x/v.x, y/v.y, z/v.z, w/v.w); }
    SUMI_CTX dvec4 operator+(double s) const { return dvec4(x+s, y+s, z+s, w+s); }
    SUMI_CTX dvec4 operator-(double s) const { return dvec4(x-s, y-s, z-s, w-s); }
    SUMI_CTX dvec4 operator*(double s) const { return dvec4(x*s, y*s, z*s, w*s); }
    SUMI_CTX dvec4 operator/(double s) const { return dvec4(x/s, y/s, z/s, w/s); }
    SUMI_CTX bool operator==(const dvec4& v) const { return x == v.x && y == v.y && z == v.z && w == v.w; }
    SUMI_CTX bool operator!=(const dvec4& v) const { return !(*this == v); }

    SUMI_CTX dvec4& operator+=(const dvec4& v) { x+=v.x; y+=v.y; z+=v.z; w+=v.w; return *this; }
    SUMI_CTX dvec4& operator-=(const dvec4& v) { x-=v.x; y-=v.y; z-=v.z; w-=v.w; return *this; }
    SUMI_CTX dvec4& operator*=(const dvec4& v) { x*=v.x; y*=v.y; z*=v.z; w*=v.w; return *this; }
    SUMI_CTX dvec4& operator/=(const dvec4& v) { x/=v.x; y/=v.y; z/=v.z; w/=v.w; return *this; }
    SUMI_CTX dvec4& operator+=(double s) { x+=s; y+=s; z+=s; w+=s; return *this; }
    SUMI_CTX dvec4& operator-=(double s) { x-=s; y-=s; z-=s; w-=s; return *this; }
    SUMI_CTX dvec4& operator*=(double s) { x*=s; y*=s; z*=s; w*=s; return *this; }
    SUMI_CTX dvec4& operator/=(double s) { x/=s; y/=s; z/=s; w/=s; return *this; }

    SUMI_CTX dvec3 xyz() const { return dvec3(x, y, z); }
    SUMI_CTX dvec2 xy() const { return dvec2(x, y); }
    SUMI_CTX dvec2 zw() const { return dvec2(z, w); }
};

inline SUMI_CTX dvec2 operator*(double s, const dvec2& v) { return v * s; }
inline SUMI_CTX dvec3 operator*(double s, const dvec3& v) { return v * s; }
inline SUMI_CTX dvec4 operator*(double s, const dvec4& v) { return v * s; }
inline SUMI_CTX dvec2 operator+(double s, const dvec2& v) { return v + s; }
inline SUMI_CTX dvec3 operator+(double s, const dvec3& v) { return v + s; }
inline SUMI_CTX dvec4 operator+(double s, const dvec4& v) { return v + s; }
inline SUMI_CTX dvec2 operator-(double s, const dvec2& v) { return dvec2(s-v.x, s-v.y); }
inline SUMI_CTX dvec3 operator-(double s, const dvec3& v) { return dvec3(s-v.x, s-v.y, s-v.z); }
inline SUMI_CTX dvec4 operator-(double s, const dvec4& v) { return dvec4(s-v.x, s-v.y, s-v.z, s-v.w); }
inline SUMI_CTX dvec2 operator/(double s, const dvec2& v) { return dvec2(s/v.x, s/v.y); }
inline SUMI_CTX dvec3 operator/(double s, const dvec3& v) { return dvec3(s/v.x, s/v.y, s/v.z); }
inline SUMI_CTX dvec4 operator/(double s, const dvec4& v) { return dvec4(s/v.x, s/v.y, s/v.z, s/v.w); }

// =================================================================================================
// Double scalar math
// =================================================================================================

SUMI_CTX inline double radians(double d) { return d * (3.14159265358979323846 / 180.0); }
SUMI_CTX inline double degrees(double r) { return r * (180.0 / 3.14159265358979323846); }
SUMI_CTX inline double min(double a, double b) { return (a < b) ? a : b; }
SUMI_CTX inline double max(double a, double b) { return (a > b) ? a : b; }
SUMI_CTX inline double clamp(double x, double lo, double hi) { return min(max(x, lo), hi); }
SUMI_CTX inline double mix(double x, double y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline double step(double edge, double x) { return x < edge ? 0.0 : 1.0; }
SUMI_CTX inline double smoothstep(double e0, double e1, double x) {
    double t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
SUMI_CTX inline double floor(double x) { return std::floor(x); }
SUMI_CTX inline double trunc(double x) { return std::trunc(x); }
SUMI_CTX inline double round(double x) { return std::round(x); }
SUMI_CTX inline double ceil(double x) { return std::ceil(x); }
SUMI_CTX inline double fract(double x) { return x - floor(x); }
SUMI_CTX inline double mod(double x, double y) { return x - y * floor(x / y); }
SUMI_CTX inline double fma(double a, double b, double c) { return std::fma(a, b, c); }
SUMI_CTX inline double abs(double x) { return std::fabs(x); }
SUMI_CTX inline double sign(double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); }
SUMI_CTX inline double sin(double x) { return std::sin(x); }
SUMI_CTX inline double cos(double x) { return std::cos(x); }
SUMI_CTX inline double tan(double x) { return std::tan(x); }
SUMI_CTX inline double asin(double x) { return std::asin(x); }
SUMI_CTX inline double acos(double x) { return std::acos(x); }
SUMI_CTX inline double atan(double x) { return std::atan(x); }
SUMI_CTX inline double atan(double y, double x) { return std::atan2(y, x); }
SUMI_CTX inline double sqrt(double x) { return std::sqrt(x); }
SUMI_CTX inline double inversesqrt(double x) { return 1.0 / sqrt(x); }
SUMI_CTX inline double exp(double x) { return std::exp(x); }
SUMI_CTX inline double exp2(double x) { return std::exp2(x); }
SUMI_CTX inline double pow(double x, double y) { return std::pow(x, y); }
SUMI_CTX inline double log(double x) { return std::log(x); }
SUMI_CTX inline double log2(double x) { return std::log2(x); }

// =================================================================================================
// Double vector math
// =================================================================================================

#define DEFINE_DVEC_OP1(func_name, op_call) \
    SUMI_CTX inline dvec2 func_name(const dvec2& v) { return dvec2(op_call(v.x), op_call(v.y)); } \
    SUMI_CTX inline dvec3 func_name(const dvec3& v) { return dvec3(op_call(v.x), op_call(v.y), op_call(v.z)); } \
    SUMI_CTX inline dvec4 func_name(const dvec4& v) { return dvec4(op_call(v.x), op_call(v.y), op_call(v.z), op_call(v.w)); }

#define DEFINE_DVEC_OP2(func_name, op_call) \
    SUMI_CTX inline dvec2 func_name(const dvec2& a, const dvec2& b) { return dvec2(op_call(a.x,b.x), op_call(a.y,b.y)); } \
    SUMI_CTX inline dvec3 func_name(const dvec3& a, const dvec3& b) { return dvec3(op_call(a.x,b.x), op_call(a.y,b.y), op_call(a.z,b.z)); } \
    SUMI_CTX inline dvec4 func_name(const dvec4& a, const dvec4& b) { return dvec4(op_call(a.x,b.x), op_call(a.y,b.y), op_call(a.z,b.z), op_call(a.w,b.w)); }

#define DEFINE_DVEC_OP2_SCALAR(func_name, op_call) \
    SUMI_CTX inline dvec2 func_name(const dvec2& a, double b) { return dvec2(op_call(a.x,b), op_call(a.y,b)); } \
    SUMI_CTX inline dvec3 func_name(const dvec3& a, double b) { return dvec3(op_call(a.x,b), op_call(a.y,b), op_call(a.z,b)); } \
    SUMI_CTX inline dvec4 func_name(const dvec4& a, double b) { return dvec4(op_call(a.x,b), op_call(a.y,b), op_call(a.z,b), op_call(a.w,b)); }

DEFINE_DVEC_OP1(floor, floor)
DEFINE_DVEC_OP1(trunc, trunc)
DEFINE_DVEC_OP1(round, round)
DEFINE_DVEC_OP1(ceil, ceil)
DEFINE_DVEC_OP1(fract, fract)
DEFINE_DVEC_OP1(abs, abs)
DEFINE_DVEC_OP1(sign, sign)
DEFINE_DVEC_OP1(sin, sin)
DEFINE_DVEC_OP1(cos, cos)
DEFINE_DVEC_OP1(tan, tan)
DEFINE_DVEC_OP1(asin, asin)
DEFINE_DVEC_OP1(acos, acos)
DEFINE_DVEC_OP1(atan, atan)
DEFINE_DVEC_OP1(sqrt, sqrt)
DEFINE_DVEC_OP1(inversesqrt, inversesqrt)
DEFINE_DVEC_OP1(exp, exp)
DEFINE_DVEC_OP1(exp2, exp2)
DEFINE_DVEC_OP1(log, log)
DEFINE_DVEC_OP1(log2, log2)

DEFINE_DVEC_OP2(min, min)
DEFINE_DVEC_OP2(max, max)
DEFINE_DVEC_OP2(mod, mod)
DEFINE_DVEC_OP2(pow, pow)
DEFINE_DVEC_OP2(atan, atan)

DEFINE_DVEC_OP2_SCALAR(min, min)
DEFINE_DVEC_OP2_SCALAR(max, max)
DEFINE_DVEC_OP2_SCALAR(mod, mod)
DEFINE_DVEC_OP2_SCALAR(pow, pow)

SUMI_CTX inline dvec2 clamp(const dvec2& v, double lo, double hi) { return dvec2(clamp(v.x, lo, hi), clamp(v.y, lo, hi)); }
SUMI_CTX inline dvec3 clamp(const dvec3& v, double lo, double hi) { return dvec3(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi)); }
SUMI_CTX inline dvec4 clamp(const dvec4& v, double lo, double hi) { return dvec4(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi), clamp(v.w, lo, hi)); }
SUMI_CTX inline dvec2 clamp(const dvec2& v, const dvec2& lo, const dvec2& hi) { return dvec2(clamp(v.x, lo.x, hi.x), clamp(v.y, lo.y, hi.y)); }
SUMI_CTX inline dvec3 clamp(const dvec3& v, const dvec3& lo, const dvec3& hi) { return dvec3(clamp(v.x, lo.x, hi.x), clamp(v.y, lo.y, hi.y), clamp(v.z, lo.z, hi.z)); }
SUMI_CTX inline dvec4 clamp(const dvec4& v, const dvec4& lo, const dvec4& hi) { return dvec4(clamp(v.x, lo.x, hi.x), clamp(v.y, lo.y, hi.y), clamp(v.z, lo.z, hi.z), clamp(v.w, lo.w, hi.w)); }

SUMI_CTX inline dvec2 mix(const dvec2& x, const dvec2& y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline dvec3 mix(const dvec3& x, const dvec3& y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline dvec4 mix(const dvec4& x, const dvec4& y, double a) { return x * (1.0 - a) + y * a; }
SUMI_CTX inline dvec2 mix(const dvec2& x, const dvec2& y, const dvec2& a) { return x * (dvec2(1.0) - a) + y * a; }
SUMI_CTX inline dvec3 mix(const dvec3& x, const dvec3& y, const dvec3& a) { return x * (dvec3(1.0) - a) + y * a; }
SUMI_CTX inline dvec4 mix(const dvec4& x, const dvec4& y, const dvec4& a) { return x * (dvec4(1.0) - a) + y * a; }

SUMI_CTX inline dvec2 step(double edge, const dvec2& x) { return dvec2(step(edge, x.x), step(edge, x.y)); }
SUMI_CTX inline dvec3 step(double edge, const dvec3& x) { return dvec3(step(edge, x.x), step(edge, x.y), step(edge, x.z)); }
SUMI_CTX inline dvec4 step(double edge, const dvec4& x) { return dvec4(step(edge, x.x), step(edge, x.y), step(edge, x.z), step(edge, x.w)); }
SUMI_CTX inline dvec2 step(const dvec2& edge, const dvec2& x) { return dvec2(step(edge.x, x.x), step(edge.y, x.y)); }
SUMI_CTX inline dvec3 step(const dvec3& edge, const dvec3& x) { return dvec3(step(edge.x, x.x), step(edge.y, x.y), step(edge.z, x.z)); }
SUMI_CTX inline dvec4 step(const dvec4& edge, const dvec4& x) { return dvec4(step(edge.x, x.x), step(edge.y, x.y), step(edge.z, x.z), step(edge.w, x.w)); }

SUMI_CTX inline dvec2 smoothstep(double e0, double e1, const dvec2& x) { return dvec2(smoothstep(e0, e1, x.x), smoothstep(e0, e1, x.y)); }
SUMI_CTX inline dvec3 smoothstep(double e0, double e1, const dvec3& x) { return dvec3(smoothstep(e0, e1, x.x), smoothstep(e0, e1, x.y), smoothstep(e0, e1, x.z)); }
SUMI_CTX inline dvec4 smoothstep(double e0, double e1, const dvec4& x) { return dvec4(smoothstep(e0, e1, x.x), smoothstep(e0, e1, x.y), smoothstep(e0, e1, x.z), smoothstep(e0, e1, x.w)); }

SUMI_CTX inline dvec2 fma(const dvec2& a, const dvec2& b, const dvec2& c) { return dvec2(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y)); }
SUMI_CTX inline dvec3 fma(const dvec3& a, const dvec3& b, const dvec3& c) { return dvec3(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z)); }
SUMI_CTX inline dvec4 fma(const dvec4& a, const dvec4& b, const dvec4& c) { return dvec4(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w)); }

// Geometric functions
SUMI_CTX inline double dot(const dvec2& a, const dvec2& b) { return a.x*b.x + a.y*b.y; }
SUMI_CTX inline double dot(const dvec3& a, const dvec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
SUMI_CTX inline double dot(const dvec4& a, const dvec4& b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }

SUMI_CTX inline dvec3 cross(const dvec3& a, const dvec3& b) {
    return dvec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}

SUMI_CTX inline double length(const dvec2& v) { return sqrt(dot(v, v)); }
SUMI_CTX inline double length(const dvec3& v) { return sqrt(dot(v, v)); }
SUMI_CTX inline double length(const dvec4& v) { return sqrt(dot(v, v)); }

SUMI_CTX inline double distance(const dvec2& a, const dvec2& b) { return length(a - b); }
SUMI_CTX inline double distance(const dvec3& a, const dvec3& b) { return length(a - b); }
SUMI_CTX inline double distance(const dvec4& a, const dvec4& b) { return length(a - b); }

SUMI_CTX inline dvec2 normalize(const dvec2& v) { double l = length(v); return l > SUMI_DEPSILON ? v / l : dvec2(0.0); }
SUMI_CTX inline dvec3 normalize(const dvec3& v) { double l = length(v); return l > SUMI_DEPSILON ? v / l : dvec3(0.0); }
SUMI_CTX inline dvec4 normalize(const dvec4& v) { double l = length(v); return l > SUMI_DEPSILON ? v / l : dvec4(0.0); }

SUMI_CTX inline dvec3 faceforward(const dvec3& N, const dvec3& I, const dvec3& Nref) {
    return dot(Nref, I) < 0.0 ? N : -N;
}
SUMI_CTX inline dvec3 reflect(const dvec3& I, const dvec3& N) {
    return I - 2.0 * dot(N, I) * N;
}
SUMI_CTX inline dvec3 refract(const dvec3& I, const dvec3& N, double eta) {
    double d = dot(N, I);
    double k = 1.0 - eta * eta * (1.0 - d * d);
    if (k < 0.0) return dvec3(0.0);
    return eta * I - (eta * d + sqrt(k)) * N;
}

// =================================================================================================
// Double matrices (column-major)
// =================================================================================================

struct dmat2 {
    dvec2 cols[2];
    SUMI_CTX dmat2() { cols[0] = dvec2(1,0); cols[1] = dvec2(0,1); }
    SUMI_CTX explicit dmat2(double s) { cols[0] = dvec2(s,0); cols[1] = dvec2(0,s); }
    SUMI_CTX dmat2(const dvec2& c0, const dvec2& c1) { cols[0] = c0; cols[1] = c1; }
    SUMI_CTX dmat2(double x0, double y0, double x1, double y1) {
        cols[0] = dvec2(x0,y0); cols[1] = dvec2(x1,y1);
    }
    SUMI_CTX dmat2(const mat2& m) { cols[0] = dvec2(m[0]); cols[1] = dvec2(m[1]); }

    SUMI_CTX dvec2& operator[](int i) { return cols[i]; }
    SUMI_CTX const dvec2& operator[](int i) const { return cols[i]; }

    SUMI_CTX dmat2 operator+(const dmat2& m) const { return dmat2(cols[0]+m[0], cols[1]+m[1]); }
    SUMI_CTX dmat2 operator-(const dmat2& m) const { return dmat2(cols[0]-m[0], cols[1]-m[1]); }
    SUMI_CTX dmat2 operator*(double s) const { return dmat2(cols[0]*s, cols[1]*s); }
    SUMI_CTX dmat2 operator/(double s) const { return dmat2(cols[0]/s, cols[1]/s); }
    SUMI_CTX bool operator==(const dmat2& m) const { return cols[0] == m[0] && cols[1] == m[1]; }
    SUMI_CTX bool operator!=(const dmat2& m) const { return !(*this == m); }

    SUMI_CTX dmat2 operator*(const dmat2& m) const {
        return dmat2(cols[0]*m[0].x + cols[1]*m[0].y,
                     cols[0]*m[1].x + cols[1]*m[1].y);
    }
    SUMI_CTX dvec2 operator*(const dvec2& v) const { return dvec2(cols[0]*v.x + cols[1]*v.y); }
};

struct dmat3 {
    dvec3 cols[3];
    SUMI_CTX dmat3() { cols[0] = dvec3(1,0,0); cols[1] = dvec3(0,1,0); cols[2] = dvec3(0,0,1); }
    SUMI_CTX explicit dmat3(double s) { cols[0] = dvec3(s,0,0); cols[1] = dvec3(0,s,0); cols[2] = dvec3(0,0,s); }
    SUMI_CTX dmat3(const dvec3& c0, const dvec3& c1, const dvec3& c2) { cols[0] = c0; cols[1] = c1; cols[2] = c2; }
    SUMI_CTX dmat3(double x0, double y0, double z0,
                   double x1, double y1, double z1,
                   double x2, double y2, double z2) {
        cols[0] = dvec3(x0,y0,z0); cols[1] = dvec3(x1,y1,z1); cols[2] = dvec3(x2,y2,z2);
    }
    SUMI_CTX dmat3(const mat3& m) { cols[0] = dvec3(m[0]); cols[1] = dvec3(m[1]); cols[2] = dvec3(m[2]); }

    SUMI_CTX dvec3& operator[](int i) { return cols[i]; }
    SUMI_CTX const dvec3& operator[](int i) const { return cols[i]; }

    SUMI_CTX dmat3 operator+(const dmat3& m) const { return dmat3(cols[0]+m[0], cols[1]+m[1], cols[2]+m[2]); }
    SUMI_CTX dmat3 operator-(const dmat3& m) const { return dmat3(cols[0]-m[0], cols[1]-m[1], cols[2]-m[2]); }
    SUMI_CTX dmat3 operator*(double s) const { return dmat3(cols[0]*s, cols[1]*s, cols[2]*s); }
    SUMI_CTX dmat3 operator/(double s) const { return dmat3(cols[0]/s, cols[1]/s, cols[2]/s); }
    SUMI_CTX bool operator==(const dmat3& m) const { return cols[0] == m[0] && cols[1] == m[1] && cols[2] == m[2]; }
    SUMI_CTX bool operator!=(const dmat3& m) const { return !(*this == m); }

    SUMI_CTX dmat3 operator*(const dmat3& m) const {
        return dmat3(cols[0]*m[0].x + cols[1]*m[0].y + cols[2]*m[0].z,
                     cols[0]*m[1].x + cols[1]*m[1].y + cols[2]*m[1].z,
                     cols[0]*m[2].x + cols[1]*m[2].y + cols[2]*m[2].z);
    }
    SUMI_CTX dvec3 operator*(const dvec3& v) const { return dvec3(cols[0]*v.x + cols[1]*v.y + cols[2]*v.z); }
};

struct dmat4 {
    dvec4 cols[4];
    SUMI_CTX dmat4() {
        cols[0]=dvec4(1,0,0,0); cols[1]=dvec4(0,1,0,0); cols[2]=dvec4(0,0,1,0); cols[3]=dvec4(0,0,0,1);
    }
    SUMI_CTX explicit dmat4(double s) {
        cols[0]=dvec4(s,0,0,0); cols[1]=dvec4(0,s,0,0); cols[2]=dvec4(0,0,s,0); cols[3]=dvec4(0,0,0,s);
    }
    SUMI_CTX dmat4(const dvec4& c0, const dvec4& c1, const dvec4& c2, const dvec4& c3) {
        cols[0]=c0; cols[1]=c1; cols[2]=c2; cols[3]=c3;
    }
    SUMI_CTX dmat4(double x0, double y0, double z0, double w0,
                   double x1, double y1, double z1, double w1,
                   double x2, double y2, double z2, double w2,
                   double x3, double y3, double z3, double w3) {
        cols[0] = dvec4(x0,y0,z0,w0); cols[1] = dvec4(x1,y1,z1,w1);
        cols[2] = dvec4(x2,y2,z2,w2); cols[3] = dvec4(x3,y3,z3,w3);
    }
    SUMI_CTX dmat4(const mat4& m) {
        cols[0] = dvec4(m[0]); cols[1] = dvec4(m[1]); cols[2] = dvec4(m[2]); cols[3] = dvec4(m[3]);
    }

    SUMI_CTX dvec4& operator[](int i) { return cols[i]; }
    SUMI_CTX const dvec4& operator[](int i) const { return cols[i]; }

    SUMI_CTX dmat4 operator+(const dmat4& m) const { return dmat4(cols[0]+m[0], cols[1]+m[1], cols[2]+m[2], cols[3]+m[3]); }
    SUMI_CTX dmat4 operator-(const dmat4& m) const { return dmat4(cols[0]-m[0], cols[1]-m[1], cols[2]-m[2], cols[3]-m[3]); }
    SUMI_CTX dmat4 operator*(double s) const { return dmat4(cols[0]*s, cols[1]*s, cols[2]*s, cols[3]*s); }
    SUMI_CTX dmat4 operator/(double s) const { return dmat4(cols[0]/s, cols[1]/s, cols[2]/s, cols[3]/s); }
    SUMI_CTX bool operator==(const dmat4& m) const { return cols[0] == m[0] && cols[1] == m[1] && cols[2] == m[2] && cols[3] == m[3]; }
    SUMI_CTX bool operator!=(const dmat4& m) const { return !(*this == m); }

    SUMI_CTX dmat4 operator*(const dmat4& m) const {
        return dmat4(cols[0]*m[0].x + cols[1]*m[0].y + cols[2]*m[0].z + cols[3]*m[0].w,
                     cols[0]*m[1].x + cols[1]*m[1].y + cols[2]*m[1].z + cols[3]*m[1].w,
                     cols[0]*m[2].x + cols[1]*m[2].y + cols[2]*m[2].z + cols[3]*m[2].w,
                     cols[0]*m[3].x + cols[1]*m[3].y + cols[2]*m[3].z + cols[3]*m[3].w);
    }
    SUMI_CTX dvec4 operator*(const dvec4& v) const {
        return dvec4(cols[0]*v.x + cols[1]*v.y + cols[2]*v.z + cols[3]*v.w);
    }
};

inline SUMI_CTX dmat2 operator*(double s, const dmat2& m) { return m * s; }
inline SUMI_CTX dmat3 operator*(double s, const dmat3& m) { return m * s; }
inline SUMI_CTX dmat4 operator*(double s, const dmat4& m) { return m * s; }

SUMI_CTX inline dmat2 transpose(const dmat2& m) {
    return dmat2(m[0][0], m[1][0], m[0][1], m[1][1]);
}
SUMI_CTX inline dmat3 transpose(const dmat3& m) {
    return dmat3(
        m[0][0], m[1][0], m[2][0],
        m[0][1], m[1][1], m[2][1],
        m[0][2], m[1][2], m[2][2]
    );
}
SUMI_CTX inline dmat4 transpose(const dmat4& m) {
    return dmat4(
        m[0][0], m[1][0], m[2][0], m[3][0],
        m[0][1], m[1][1], m[2][1], m[3][1],
        m[0][2], m[1][2], m[2][2], m[3][2],
        m[0][3], m[1][3], m[2][3], m[3][3]
    );
}

SUMI_CTX inline double determinant(const dmat2& m) {
    return m[0][0] * m[1][1] - m[1][0] * m[0][1];
}

SUMI_CTX inline double determinant(const dmat3& m) {
    double a00 = m[0][0], a01 = m[1][0], a02 = m[2][0];
    double a10 = m[0][1], a11 = m[1][1], a12 = m[2][1];
    double a20 = m[0][2], a21 = m[1][2], a22 = m[2][2];
    return a00 * (a11 * a22 - a12 * a21)
         - a01 * (a10 * a22 - a12 * a20)
         + a02 * (a10 * a21 - a11 * a20);
}

SUMI_CTX inline double determinant(const dmat4& m) {
    double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    double a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];

    double b00 = a00 * a11 - a01 * a10;
    double b01 = a00 * a12 - a02 * a10;
    double b02 = a00 * a13 - a03 * a10;
    double b03 = a01 * a12 - a02 * a11;
    double b04 = a01 * a13 - a03 * a11;
    double b05 = a02 * a13 - a03 * a12;
    double b06 = a20 * a31 - a21 * a30;
    double b07 = a20 * a32 - a22 * a30;
    double b08 = a20 * a33 - a23 * a30;
    double b09 = a21 * a32 - a22 * a31;
    double b10 = a21 * a33 - a23 * a31;
    double b11 = a22 * a33 - a23 * a32;

    return b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
}

SUMI_CTX inline dmat2 inverse(const dmat2& m) {
    double det = determinant(m);
    if (abs(det) <= SUMI_DEPSILON) return dmat2(0.0);
    double invDet = 1.0 / det;
    return dmat2(
         m[1][1] * invDet, -m[0][1] * invDet,
        -m[1][0] * invDet,  m[0][0] * invDet
    );
}

SUMI_CTX inline dmat3 inverse(const dmat3& m) {
    double det = determinant(m);
    if (abs(det) <= SUMI_DEPSILON) return dmat3(0.0);
    double invDet = 1.0 / det;
    dmat3 r(0.0);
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

SUMI_CTX inline dmat4 inverse(const dmat4& m) {
    double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    double a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];

    double b00 = a00 * a11 - a01 * a10;
    double b01 = a00 * a12 - a02 * a10;
    double b02 = a00 * a13 - a03 * a10;
    double b03 = a01 * a12 - a02 * a11;
    double b04 = a01 * a13 - a03 * a11;
    double b05 = a02 * a13 - a03 * a12;
    double b06 = a20 * a31 - a21 * a30;
    double b07 = a20 * a32 - a22 * a30;
    double b08 = a20 * a33 - a23 * a30;
    double b09 = a21 * a32 - a22 * a31;
    double b10 = a21 * a33 - a23 * a31;
    double b11 = a22 * a33 - a23 * a32;

    double det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    // Scale-aware singularity test (see inverse(mat4) in sumi.h).
    double m0 = max(max(abs(a00), abs(a01)), max(abs(a02), abs(a03)));
    double m1 = max(max(abs(a10), abs(a11)), max(abs(a12), abs(a13)));
    double m2 = max(max(abs(a20), abs(a21)), max(abs(a22), abs(a23)));
    double m3 = max(max(abs(a30), abs(a31)), max(abs(a32), abs(a33)));
    if (abs(det) <= SUMI_DEPSILON * (m0 * m1 * m2 * m3)) return dmat4(0.0);
    double invDet = 1.0 / det;

    dmat4 r;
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

// Narrowing conversion back to single precision.
SUMI_CTX inline mat4 toMat4(const dmat4& m) {
    return mat4(vec4(m[0]), vec4(m[1]), vec4(m[2]), vec4(m[3]));
}

// Double transform builders
SUMI_CTX inline dmat4 translate(const dmat4& m, const dvec3& v) {
    dmat4 r = m;
    r[3] = m[0]*v.x + m[1]*v.y + m[2]*v.z + m[3];
    return r;
}
SUMI_CTX inline dmat4 translate(const dvec3& v) { return translate(dmat4(1.0), v); }

SUMI_CTX inline dmat4 scale(const dmat4& m, const dvec3& v) {
    dmat4 r;
    r[0] = m[0] * v.x;
    r[1] = m[1] * v.y;
    r[2] = m[2] * v.z;
    r[3] = m[3];
    return r;
}
SUMI_CTX inline dmat4 scale(const dvec3& v) { return scale(dmat4(1.0), v); }

SUMI_CTX inline dmat4 rotate(const dmat4& m, double angle, const dvec3& axis) {
    double c = cos(angle);
    double s = sin(angle);
    dvec3 a = normalize(axis);
    dvec3 temp = a * (1.0 - c);

    dmat4 R;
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
SUMI_CTX inline dmat4 rotate(double angle, const dvec3& axis) { return rotate(dmat4(1.0), angle, axis); }

// =================================================================================================
// Double quaternion (w, x, y, z layout, same convention as quat)
// =================================================================================================

struct dquat {
    double w, x, y, z;

    SUMI_CTX dquat() : w(1.0), x(0.0), y(0.0), z(0.0) {}
    SUMI_CTX explicit dquat(double s) : w(s), x(0.0), y(0.0), z(0.0) {}
    SUMI_CTX dquat(double _w, double _x, double _y, double _z) : w(_w), x(_x), y(_y), z(_z) {}
    SUMI_CTX dquat(double _w, const dvec3& v) : w(_w), x(v.x), y(v.y), z(v.z) {}
    SUMI_CTX dquat(const quat& q) : w(double(q.w)), x(double(q.x)), y(double(q.y)), z(double(q.z)) {}

    // Index order matches storage: 0 -> w, 1 -> x, 2 -> y, 3 -> z.
    SUMI_CTX double& operator[](int i) { switch (i) { case 1: return x; case 2: return y; case 3: return z; default: return w; } }
    SUMI_CTX const double& operator[](int i) const { switch (i) { case 1: return x; case 2: return y; case 3: return z; default: return w; } }

    SUMI_CTX dquat operator-() const { return dquat(-w, -x, -y, -z); }
    SUMI_CTX dquat operator+(const dquat& q) const { return dquat(w+q.w, x+q.x, y+q.y, z+q.z); }
    SUMI_CTX dquat operator-(const dquat& q) const { return dquat(w-q.w, x-q.x, y-q.y, z-q.z); }
    SUMI_CTX dquat operator*(double s) const { return dquat(w*s, x*s, y*s, z*s); }
    SUMI_CTX dquat operator/(double s) const { return dquat(w/s, x/s, y/s, z/s); }
    SUMI_CTX dquat& operator+=(const dquat& q) { w+=q.w; x+=q.x; y+=q.y; z+=q.z; return *this; }
    SUMI_CTX dquat& operator-=(const dquat& q) { w-=q.w; x-=q.x; y-=q.y; z-=q.z; return *this; }
    SUMI_CTX dquat& operator*=(double s) { w*=s; x*=s; y*=s; z*=s; return *this; }
    SUMI_CTX dquat& operator/=(double s) { w/=s; x/=s; y/=s; z/=s; return *this; }
    SUMI_CTX bool operator==(const dquat& q) const { return w == q.w && x == q.x && y == q.y && z == q.z; }
    SUMI_CTX bool operator!=(const dquat& q) const { return !(*this == q); }

    SUMI_CTX dquat operator*(const dquat& q) const {
        return dquat(
            w*q.w - x*q.x - y*q.y - z*q.z,
            w*q.x + x*q.w + y*q.z - z*q.y,
            w*q.y - x*q.z + y*q.w + z*q.x,
            w*q.z + x*q.y - y*q.x + z*q.w
        );
    }
    SUMI_CTX dquat& operator*=(const dquat& q) { *this = *this * q; return *this; }
};

inline SUMI_CTX dquat operator*(double s, const dquat& q) { return q * s; }

SUMI_CTX inline double dot(const dquat& a, const dquat& b) {
    return a.w*b.w + a.x*b.x + a.y*b.y + a.z*b.z;
}
SUMI_CTX inline double length(const dquat& q) { return sqrt(dot(q, q)); }
SUMI_CTX inline dquat normalize(const dquat& q) {
    double l = length(q);
    return l > SUMI_DEPSILON ? q / l : dquat();
}
SUMI_CTX inline dquat conjugate(const dquat& q) { return dquat(q.w, -q.x, -q.y, -q.z); }
SUMI_CTX inline dquat inverse(const dquat& q) {
    double d = dot(q, q);
    return d > SUMI_DEPSILON ? conjugate(q) / d : dquat();
}
SUMI_CTX inline dquat angleAxis(double angle, const dvec3& axis) {
    dvec3 n = normalize(axis);
    double halfAngle = angle * 0.5;
    double s = sin(halfAngle);
    return dquat(cos(halfAngle), n.x * s, n.y * s, n.z * s);
}
SUMI_CTX inline double angle(const dquat& q) {
    dquat n = normalize(q);
    return 2.0 * acos(clamp(n.w, -1.0, 1.0));
}
SUMI_CTX inline dvec3 axis(const dquat& q) {
    dquat n = normalize(q);
    double s2 = 1.0 - n.w * n.w;
    if (s2 <= SUMI_DEPSILON) return dvec3(0.0, 0.0, 1.0);
    double invS = inversesqrt(s2);
    return dvec3(n.x * invS, n.y * invS, n.z * invS);
}
SUMI_CTX inline dmat3 mat3_cast(const dquat& q) {
    dquat n = normalize(q);
    double xx = n.x * n.x, yy = n.y * n.y, zz = n.z * n.z;
    double xy = n.x * n.y, xz = n.x * n.z, yz = n.y * n.z;
    double wx = n.w * n.x, wy = n.w * n.y, wz = n.w * n.z;
    return dmat3(
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),        2.0 * (xz - wy),
        2.0 * (xy - wz),        1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx),
        2.0 * (xz + wy),        2.0 * (yz - wx),        1.0 - 2.0 * (xx + yy)
    );
}
SUMI_CTX inline dmat4 mat4_cast(const dquat& q) {
    dmat3 r = mat3_cast(q);
    return dmat4(
        dvec4(r[0], 0.0),
        dvec4(r[1], 0.0),
        dvec4(r[2], 0.0),
        dvec4(0.0, 0.0, 0.0, 1.0)
    );
}
SUMI_CTX inline dmat4 toMat4(const dquat& q) { return mat4_cast(q); }

SUMI_CTX inline dvec3 operator*(const dquat& q, const dvec3& v) {
    dvec3 qv(q.x, q.y, q.z);
    dvec3 t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}
SUMI_CTX inline dvec3 rotate(const dquat& q, const dvec3& v) { return q * v; }

SUMI_CTX inline dquat mix(const dquat& x, const dquat& y, double a) {
    return normalize(x * (1.0 - a) + y * a);
}
SUMI_CTX inline dquat slerp(const dquat& x, const dquat& y, double a) {
    dquat z = y;
    double cosTheta = dot(x, y);
    if (cosTheta < 0.0) { z = -y; cosTheta = -cosTheta; }
    if (cosTheta > 1.0 - SUMI_DEPSILON) return mix(x, z, a);
    double theta = acos(clamp(cosTheta, -1.0, 1.0));
    double sinTheta = sin(theta);
    double w0 = sin((1.0 - a) * theta) / sinTheta;
    double w1 = sin(a * theta) / sinTheta;
    return normalize(x * w0 + z * w1);
}

// (w,x,y,z) <-> (x,y,z,w) interop, same convention as the float helpers.
SUMI_CTX inline dquat dquatFromXYZW(double x, double y, double z, double w) { return dquat(w, x, y, z); }
SUMI_CTX inline dquat dquatFromXYZW(const dvec4& v) { return dquat(v.w, v.x, v.y, v.z); }
SUMI_CTX inline dvec4 dquatToXYZW(const dquat& q) { return dvec4(q.x, q.y, q.z, q.w); }

SUMI_CTX inline quat toQuat(const dquat& q) {
    return quat(float(q.w), float(q.x), float(q.y), float(q.z));
}

} // namespace sumi

#endif // !__METAL_VERSION__
