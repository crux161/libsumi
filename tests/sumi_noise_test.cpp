// Hash robustness: range, determinism, large-coordinate behavior, distribution.

#include <cmath>
#include <cstdint>
#include <set>

#include <sumi/sumi.h>
#include <sumi/sumi_noise.h>

#include "check.h"

int main() {
    using namespace sumi;

    // --- range + determinism over a wide coordinate spread ---
    const float coords[] = {0.0f, 1.0f, -1.0f, 37.25f, -123.5f, 4096.0f,
                            1.0e5f, -1.0e5f, 1.0e6f, -1.0e6f, 8.0e6f};
    for (float x : coords) {
        for (float y : coords) {
            float h = hash(vec2(x, y));
            CHECK(h >= 0.0f && h < 1.0f);
            CHECK(h == hash(vec2(x, y)));
        }
    }

    // --- integer overloads agree and stay in range ---
    for (int x = -8; x < 8; ++x) {
        for (int y = -8; y < 8; ++y) {
            float hi = hash(ivec2(x, y));
            float hu = hash(uvec2(uint32_t(x), uint32_t(y)));
            CHECK(hi >= 0.0f && hi < 1.0f);
            CHECK(hi == hu);
        }
    }

    // --- adjacent lattice points must differ, even at large coordinates ---
    CHECK(hash(ivec2(0, 0)) != hash(ivec2(1, 0)));
    CHECK(hash(ivec2(0, 0)) != hash(ivec2(0, 1)));
    CHECK(hash(ivec2(1, 0)) != hash(ivec2(0, 1)));
    CHECK(hash(vec2(1.0e6f, 0.0f)) != hash(vec2(1.0e6f + 1.0f, 0.0f)));
    CHECK(hash(vec2(0.0f, 1.0e6f)) != hash(vec2(0.0f, 1.0e6f + 1.0f)));
    CHECK(hash(vec2(1.0e6f, 1.0e6f)) != hash(vec2(1.0e6f + 1.0f, 1.0e6f + 1.0f)));

    // --- distribution sanity over 4096 lattice points ---
    double sum = 0.0;
    std::set<uint32_t> distinct;
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) {
            float h = hash(ivec2(i * 7919, j * 104729)); // spread over a large lattice
            sum += h;
            distinct.insert(uint32_t(h * 16777216.0f));
        }
    }
    double mean = sum / 4096.0;
    CHECK(mean > 0.4 && mean < 0.6);
    CHECK(distinct.size() > 3900); // >95% unique

    // --- noise: range, lattice consistency, variation at large coordinates ---
    for (float x : coords) {
        for (float y : coords) {
            float v = noise(vec2(x + 0.25f, y + 0.75f));
            CHECK(std::isfinite(v));
            CHECK(v >= 0.0f && v <= 1.0f);
        }
    }
    // At integer coordinates the interpolant collapses to the corner hash.
    CHECK_NEAR_EPS(noise(vec2(3.0f, 7.0f)), hash(ivec2(3, 7)), 1.0e-6f);
    CHECK_NEAR_EPS(noise(vec2(-5.0f, 2.0f)), hash(ivec2(-5, 2)), 1.0e-6f);
    // The old float hash collapsed at large coordinates; the lattice hash must not.
    CHECK(noise(vec2(1.0e6f + 0.25f, 0.5f)) != noise(vec2(1.0e6f + 0.75f, 0.5f)));
    CHECK(noise(vec2(0.5f, 1.0e6f + 0.25f)) != noise(vec2(0.5f, 1.0e6f + 0.75f)));
    // Continuity inside a cell: nearby inputs give nearby outputs.
    CHECK_NEAR_EPS(noise(vec2(10.5f, 10.5f)), noise(vec2(10.501f, 10.5f)), 0.01f);

    // --- fbm stays bounded and finite ---
    for (int oct = 1; oct <= 8; ++oct) {
        float v = fbm(vec2(0.25f, 0.75f), oct);
        CHECK(std::isfinite(v));
        CHECK(v >= 0.0f && v < 1.0f);
        float big = fbm(vec2(1.0e6f, -1.0e6f), oct);
        CHECK(std::isfinite(big));
        CHECK(big >= 0.0f && big < 1.0f);
    }

    return sumi_test::finish("sumi_noise_test");
}
