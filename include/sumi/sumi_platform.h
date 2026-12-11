#pragma once

// =================================================================================================
// Compiler / platform detection
// =================================================================================================
// Three backends are supported:
//   * CUDA   (__CUDACC__)       : custom structs, SUMI_CTX = __host__ __device__
//   * Metal  (__METAL_VERSION__): native metal_stdlib SIMD types + math (SUMI_USE_NATIVE_TYPES = 1)
//   * CPU    (everything else)  : custom structs, plain inline functions
//
// SUMI_USE_NATIVE_TYPES is always defined (0 or 1) so `#if SUMI_USE_NATIVE_TYPES` and
// `#if !SUMI_USE_NATIVE_TYPES` are both well-formed in sumi.h.

#if defined(__CUDACC__)
    #define SUMI_CTX __host__ __device__
    #define SUMI_DEVICE __device__
    #define SUMI_HOST __host__
    #define SUMI_USE_NATIVE_TYPES 0
#elif defined(__METAL_VERSION__)
    #include <metal_stdlib>

    #define SUMI_CTX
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
#else
    #define SUMI_CTX
    #define SUMI_DEVICE
    #define SUMI_HOST
    #define SUMI_USE_NATIVE_TYPES 0
#endif

// =================================================================================================
// Host SIMD feature detection (CPU backend only)
// =================================================================================================
// Define SUMI_DISABLE_SIMD to force the portable scalar paths everywhere.
// AArch64 (Apple Silicon, RK3588, ...) always has NEON; x86-64 always has SSE2.

#ifndef SUMI_HAS_NEON
    #if !defined(SUMI_DISABLE_SIMD) && !defined(__CUDACC__) && !defined(__METAL_VERSION__)
        #if defined(__aarch64__) || defined(_M_ARM64)
            #define SUMI_HAS_NEON 1
            #include <arm_neon.h>
        #endif
    #endif
#endif
#ifndef SUMI_HAS_NEON
    #define SUMI_HAS_NEON 0
#endif

#ifndef SUMI_HAS_SSE2
    #if !defined(SUMI_HAS_NEON) || !SUMI_HAS_NEON
        #if !defined(SUMI_DISABLE_SIMD) && !defined(__CUDACC__) && !defined(__METAL_VERSION__)
            #if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
                #define SUMI_HAS_SSE2 1
                #include <emmintrin.h>
            #endif
        #endif
    #endif
#endif
#ifndef SUMI_HAS_SSE2
    #define SUMI_HAS_SSE2 0
#endif
