#pragma once
#include "sumi.h"

namespace sumi {

// =================================================================================================
// Stateless hashing
// =================================================================================================
// The hash is an integer mixer, so it is bit-exact across CPU, CUDA and Metal
// (no floating-point transcendental or fract() precision involved). The old
// fract(p * 0.1031) hash degraded badly once |p| exceeded ~1e5, because float
// spacing there is larger than the fractional detail the hash relied on.

// Wellons/PCG-style low-entropy finalizer.
SUMI_CTX inline uint32_t hashMix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Integer lattice hash -> random float in [0, 1).
// Uses the top 24 bits so every result is exactly representable as a float.
SUMI_CTX inline float hash(uvec2 p) {
    uint32_t h = hashMix(p.x ^ (p.y + 0x9e3779b9u + (p.x << 6) + (p.x >> 2)));
    return float(h >> 8) * (1.0f / 16777216.0f);
}

SUMI_CTX inline float hash(ivec2 p) {
    return hash(uvec2(p));
}

// Float overload: hashes the IEEE-754 bit patterns, so quality does not drift
// at large world coordinates. Discontinuous in p by design — use noise() for
// a smooth field.
SUMI_CTX inline float hash(vec2 p) {
    return hash(uvec2(detail::floatBits(p.x), detail::floatBits(p.y)));
}

// =================================================================================================
// 2D value noise
// =================================================================================================
// Corners are hashed on the integer lattice. Meaningful domain is |p| < 2^24:
// beyond that, adjacent lattice points are no longer distinguishable in float.
SUMI_CTX inline float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);

    // Four corners of the lattice cell
    ivec2 li = ivec2(i);
    float a = hash(li);
    float b = hash(li + ivec2(1, 0));
    float c = hash(li + ivec2(0, 1));
    float d = hash(li + ivec2(1, 1));

    // Cubic Hermite interpolation (same as smoothstep)
    vec2 u = f * f * (3.0f - 2.0f * f);

    // Bilinear blend of the four corner values
    return mix(a, b, u.x) +
           (c - a) * u.y * (1.0f - u.x) +
           (d - b) * u.x * u.y;
}

// Fractal Brownian Motion (FBM) - The "Cloudy" look
SUMI_CTX inline float fbm(vec2 p, int octaves) {
    float value = 0.0f;
    float amplitude = 0.5f;

    // Unrolling loops is safer for older GPU compilers,
    // but for "sumi-ese" we can trust the loop.
    for (int i = 0; i < octaves; i++) {
        value += amplitude * noise(p);
        p *= 2.0f;
        amplitude *= 0.5f;
    }
    return value;
}

} // namespace sumi
