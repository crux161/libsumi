/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
#pragma once

// =================================================================================================
// Version
// =================================================================================================
#define SUMI_VERSION_MAJOR 2
#define SUMI_VERSION_MINOR 0
#define SUMI_VERSION_PATCH 0
#define SUMI_VERSION_STRING "2.0.0"

// =================================================================================================
// Compiler / platform detection
// =================================================================================================
// Four backends are supported:
//   * Metal  (__METAL_VERSION__): native metal_stdlib SIMD types + math (SUMI_USE_NATIVE_TYPES = 1)
//   * CUDA   (__CUDACC__)       : custom structs, SUMI_CTX = __host__ __device__
//   * C++    (host)             : custom structs, plain inline functions
//   * C99    (host, sumi_c.h)   : POD structs, static inline functions
//
// SUMI_USE_NATIVE_TYPES is always defined (0 or 1) so `#if SUMI_USE_NATIVE_TYPES` and
// `#if !SUMI_USE_NATIVE_TYPES` are both well-formed in sumi.h.
//
// SUMI_INLINE is `static inline` in C (C99 inline semantics) and `inline` elsewhere.
// SUMI_RESTRICT maps to the compiler's restrict qualifier (empty where unsupported).

#if defined(__METAL_VERSION__)
    #include <metal_stdlib>

    #define SUMI_CTX
    #define SUMI_INLINE inline
    #define SUMI_RESTRICT
    #define SUMI_DEVICE
    #define SUMI_HOST
    #define SUMI_USE_NATIVE_TYPES 1

    // ---------------------------------------------------------------------------------------------
    // Native Metal type aliases. Metal matrices are column-major and index as m[column][row],
    // matching the CPU structs. Metal has no w-first quaternion, so `quat` stays a shared
    // custom struct in sumi.h.
    // ---------------------------------------------------------------------------------------------
    namespace sumi {
        using vec2  = metal::float2;
        using vec3  = metal::float3;
        using vec4  = metal::float4;
        using ivec2 = metal::int2;
        using ivec3 = metal::int3;
        using ivec4 = metal::int4;
        using uvec2 = metal::uint2;
        using uvec3 = metal::uint3;
        using uvec4 = metal::uint4;
        using bvec2 = metal::bool2;
        using bvec3 = metal::bool3;
        using bvec4 = metal::bool4;
        using mat2  = metal::float2x2;
        using mat3  = metal::float3x3;
        using mat4  = metal::float4x4;

        // metal_stdlib math that matches the sumi (GLSL-style) surface.
        // Note: MSL has no radians/degrees/inversesqrt/inverse; sumi.h
        // provides those in its Metal parity section.
        using metal::sin;
        using metal::cos;
        using metal::tan;
        using metal::asin;
        using metal::acos;
        using metal::atan;
        using metal::atan2;
        using metal::exp;
        using metal::exp2;
        using metal::log;
        using metal::log2;
        using metal::pow;
        using metal::sqrt;
        using metal::rsqrt;
        using metal::abs;
        using metal::sign;
        using metal::floor;
        using metal::ceil;
        using metal::fract;
        using metal::trunc;
        using metal::round;
        using metal::rint;
        using metal::fma;
        using metal::fmod;
        using metal::min;
        using metal::max;
        using metal::clamp;
        using metal::mix;
        using metal::step;
        using metal::smoothstep;
        using metal::dot;
        using metal::cross;
        using metal::length;
        using metal::distance;
        using metal::normalize;
        using metal::faceforward;
        using metal::reflect;
        using metal::refract;
        using metal::transpose;
        using metal::determinant;
        using metal::all;
        using metal::any;
        using metal::select;
        using metal::isfinite;
        using metal::isinf;
        using metal::isnan;
    }
#elif defined(__CUDACC__)
    #define SUMI_CTX __host__ __device__
    #define SUMI_INLINE __host__ __device__ inline
    #define SUMI_RESTRICT __restrict__
    #define SUMI_DEVICE __device__
    #define SUMI_HOST __host__
    #define SUMI_USE_NATIVE_TYPES 0
#elif defined(__cplusplus)
    #define SUMI_CTX
    #define SUMI_INLINE inline
    #if defined(__clang__) || defined(__GNUC__) || defined(_MSC_VER)
        #define SUMI_RESTRICT __restrict
    #else
        #define SUMI_RESTRICT
    #endif
    #define SUMI_DEVICE
    #define SUMI_HOST
    #define SUMI_USE_NATIVE_TYPES 0
#else
    #define SUMI_CTX
    #define SUMI_INLINE static inline
    #define SUMI_RESTRICT restrict
    #define SUMI_DEVICE
    #define SUMI_HOST
    #define SUMI_USE_NATIVE_TYPES 0
#endif

// =================================================================================================
// Compile-time SIMD capability detection (host CPU only; no runtime CPUID probes)
// =================================================================================================
// Define SUMI_FORCE_SCALAR=1 to disable all intrinsics paths (SIMD-vs-scalar
// parity testing on the same machine). SUMI_DISABLE_SIMD is a legacy alias.
// AArch64 (Apple Silicon, RK3588, ...) always has NEON; x86-64 always has SSE2.
// The SSE paths use only SSE2 intrinsics, so __SSE4_1__/__AVX__ are not required.

#ifndef SUMI_FORCE_SCALAR
    #ifdef SUMI_DISABLE_SIMD
        #define SUMI_FORCE_SCALAR 1
    #else
        #define SUMI_FORCE_SCALAR 0
    #endif
#endif

#ifndef SUMI_SIMD_NEON
    #if !SUMI_FORCE_SCALAR && !defined(__CUDACC__) && !defined(__METAL_VERSION__)
        #if defined(__aarch64__) || defined(_M_ARM64)
            #define SUMI_SIMD_NEON 1
            #include <arm_neon.h>
        #endif
    #endif
#endif
#ifndef SUMI_SIMD_NEON
    #define SUMI_SIMD_NEON 0
#endif

#ifndef SUMI_SIMD_SSE
    #if !SUMI_SIMD_NEON && !SUMI_FORCE_SCALAR && !defined(__CUDACC__) && !defined(__METAL_VERSION__)
        #if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
            #define SUMI_SIMD_SSE 1
            #include <emmintrin.h>
        #endif
    #endif
#endif
#ifndef SUMI_SIMD_SSE
    #define SUMI_SIMD_SSE 0
#endif

// Legacy names used by the C++ core (sumi.h).
#define SUMI_HAS_NEON SUMI_SIMD_NEON
#define SUMI_HAS_SSE2 SUMI_SIMD_SSE
