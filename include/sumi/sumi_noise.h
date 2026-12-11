#pragma once
#include "sumi.h"

// v2: the procedural field layer lives in sumi_fields.h (C99 core + C++
// overloads): PCG integer hashes, seeded gradient Perlin with analytic
// derivatives, simplex, tileable Worley/Perlin, FBM, curl noise, limited
// tricubic sampling, and QMC sequences. This header remains the compatible
// entry point for existing consumers.
#if !SUMI_USE_NATIVE_TYPES
#include "sumi_fields.h"
#endif

namespace sumi {

#if !SUMI_USE_NATIVE_TYPES

// =================================================================================================
// Compatibility hashes — now backed by the PCG integer hashes in sumi_fields.h.
// Output VALUES differ from the v1 float-fract hash (documented breaking
// change); signatures are unchanged. Deterministic and artifact-free at large
// coordinates. For seeded hashing use sumi::perlin*/sumi_hash_* directly.
// =================================================================================================

SUMI_CTX inline float hash(uvec2 p) {
    sumi_uvec2 c = { p.x, p.y };
    uint32_t h = sumi_hash_uvec2(c);
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}
SUMI_CTX inline float hash(ivec2 p) {
    return hash(uvec2(p));
}
SUMI_CTX inline float hash(vec2 p) {
    return sumi_hash_vec2(detail::to_c(p), 0u);
}

// =================================================================================================
// 2D value noise (kept for compatibility; new code should prefer the seeded
// gradient noise: sumi::perlin2 / sumi::simplex2 in sumi_fields.h).
// =================================================================================================
SUMI_CTX inline float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);

    ivec2 li = ivec2(i);
    float a = hash(li);
    float b = hash(li + ivec2(1, 0));
    float c = hash(li + ivec2(0, 1));
    float d = hash(li + ivec2(1, 1));

    vec2 u = f * f * (3.0f - 2.0f * f);

    return mix(a, b, u.x) +
           (c - a) * u.y * (1.0f - u.x) +
           (d - b) * u.x * u.y;
}

// Fractal Brownian Motion (FBM) - The "Cloudy" look.
// For explicit octaves/lacunarity/gain/seed see sumi::fbm2_perlin.
SUMI_CTX inline float fbm(vec2 p, int octaves) {
    float value = 0.0f;
    float amplitude = 0.5f;
    for (int i = 0; i < octaves; i++) {
        value += amplitude * noise(p);
        p *= 2.0f;
        amplitude *= 0.5f;
    }
    return value;
}

#else // Metal: native types, self-contained integer-hash implementation

// A stateless integer-mixer hash (bit-exact across backends).
SUMI_CTX inline uint32_t hashMix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
SUMI_CTX inline float hash(uvec2 p) {
    uint32_t h = hashMix(p.x ^ (p.y + 0x9e3779b9u + (p.x << 6) + (p.x >> 2)));
    return float(h >> 8) * (1.0f / 16777216.0f);
}
SUMI_CTX inline float hash(ivec2 p) {
    return hash(uvec2(p));
}
SUMI_CTX inline float hash(vec2 p) {
    return hash(uvec2(detail::floatBits(p.x), detail::floatBits(p.y)));
}

SUMI_CTX inline float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    ivec2 li = ivec2(i);
    float a = hash(li);
    float b = hash(li + ivec2(1, 0));
    float c = hash(li + ivec2(0, 1));
    float d = hash(li + ivec2(1, 1));
    vec2 u = f * f * (3.0f - 2.0f * f);
    return mix(a, b, u.x) +
           (c - a) * u.y * (1.0f - u.x) +
           (d - b) * u.x * u.y;
}

SUMI_CTX inline float fbm(vec2 p, int octaves) {
    float value = 0.0f;
    float amplitude = 0.5f;
    for (int i = 0; i < octaves; i++) {
        value += amplitude * noise(p);
        p *= 2.0f;
        amplitude *= 0.5f;
    }
    return value;
}

#endif // SUMI_USE_NATIVE_TYPES

} // namespace sumi
