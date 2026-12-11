// Randomized verification of the SIMD mat4 paths and the cofactor
// determinant/inverse against independent naive reference implementations.
// This same source is also compiled with SUMI_DISABLE_SIMD to verify the
// portable fallback produces identical results.

#include <cmath>
#include <cstdint>
#include <cstdio>

#include <sumi/sumi.h>

#include "check.h"

namespace {

uint32_t rngState = 0x12345678u;

float frand() { // deterministic LCG in [-1, 1)
    rngState = rngState * 1664525u + 1013904223u;
    return float(rngState >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

sumi::mat4 randMat() {
    sumi::mat4 m;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            m[c][r] = frand();
    return m;
}

sumi::vec4 randVec() {
    return sumi::vec4(frand(), frand(), frand(), frand());
}

// --- Independent references (naive loops, deliberately not the library's algorithm) ---

sumi::mat4 ref_mul(const sumi::mat4& a, const sumi::mat4& b) {
    sumi::mat4 r(0.0f);
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a[k][row] * b[c][k];
            r[c][row] = s;
        }
    return r;
}

sumi::vec4 ref_mulvec(const sumi::mat4& a, const sumi::vec4& v) {
    sumi::vec4 r(0.0f, 0.0f, 0.0f, 0.0f);
    for (int row = 0; row < 4; ++row)
        r[row] = a[0][row]*v.x + a[1][row]*v.y + a[2][row]*v.z + a[3][row]*v.w;
    return r;
}

float minor3(const sumi::mat4& m, int c0, int c1, int c2, int r0, int r1, int r2) {
    float a = m[c0][r0], b = m[c1][r0], c = m[c2][r0];
    float d = m[c0][r1], e = m[c1][r1], f = m[c2][r1];
    float g = m[c0][r2], h = m[c1][r2], i = m[c2][r2];
    return a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g);
}

float ref_det(const sumi::mat4& m) {
    return m[0][0]*minor3(m, 1, 2, 3, 1, 2, 3)
         - m[1][0]*minor3(m, 0, 2, 3, 1, 2, 3)
         + m[2][0]*minor3(m, 0, 1, 3, 1, 2, 3)
         - m[3][0]*minor3(m, 0, 1, 2, 1, 2, 3);
}

// Gauss-Jordan with partial pivoting in double precision.
sumi::mat4 ref_inv(const sumi::mat4& m) {
    double a[4][8];
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col) {
            a[row][col] = m[col][row];
            a[row][col + 4] = row == col ? 1.0 : 0.0;
        }
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 4; ++row)
            if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
        if (std::fabs(a[pivot][col]) < 1.0e-12) return sumi::mat4(0.0f);
        if (pivot != col)
            for (int j = 0; j < 8; ++j) { double t = a[col][j]; a[col][j] = a[pivot][j]; a[pivot][j] = t; }
        double inv = 1.0 / a[col][col];
        for (int j = 0; j < 8; ++j) a[col][j] *= inv;
        for (int row = 0; row < 4; ++row) {
            if (row == col) continue;
            double factor = a[row][col];
            for (int j = 0; j < 8; ++j) a[row][j] -= factor * a[col][j];
        }
    }
    sumi::mat4 r;
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            r[col][row] = float(a[row][col + 4]);
    return r;
}

bool relNear(float got, float ref, float rel) {
    return std::fabs(got - ref) <= rel * (1.0f + std::fabs(ref));
}

void expect_mat4_eq(const sumi::mat4& a, const sumi::mat4& b, float eps) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(a[c][r], b[c][r], eps);
}

void expect_identity(const sumi::mat4& m, float eps) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            CHECK_NEAR_EPS(m[c][r], c == r ? 1.0f : 0.0f, eps);
}

} // namespace

int main() {
    using namespace sumi;

#if SUMI_HAS_NEON
    std::printf("SIMD path: NEON\n");
#elif SUMI_HAS_SSE2
    std::printf("SIMD path: SSE2\n");
#else
    std::printf("SIMD path: portable scalar\n");
#endif

    // --- mat4 x mat4 and mat4 x vec4 vs naive references ---
    for (int iter = 0; iter < 500; ++iter) {
        mat4 a = randMat(), b = randMat();
        vec4 v = randVec();

        mat4 got = a * b;
        mat4 ref = ref_mul(a, b);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                CHECK_NEAR_EPS(got[c][r], ref[c][r], 2.0e-3f);

        vec4 gv = a * v;
        vec4 rv = ref_mulvec(a, v);
        for (int i = 0; i < 4; ++i)
            CHECK_NEAR_EPS(gv[i], rv[i], 2.0e-3f);
    }

    // --- determinant vs cofactor expansion reference ---
    for (int iter = 0; iter < 500; ++iter) {
        mat4 m = randMat();
        float got = determinant(m);
        float ref = ref_det(m);
        CHECK(relNear(got, ref, 2.0e-3f));
        CHECK(relNear(determinant(transpose(m)), got, 2.0e-3f));
    }

    // --- inverse vs Gauss-Jordan reference + roundtrip ---
    for (int iter = 0; iter < 500; ++iter) {
        mat4 m = randMat();
        // keep matrices reasonably conditioned
        for (int c = 0; c < 4; ++c) m[c][c] += 2.0f;

        mat4 got = inverse(m);
        mat4 ref = ref_inv(m);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                CHECK(relNear(got[c][r], ref[c][r], 2.0e-3f));

        expect_identity(m * got, 2.0e-3f);
        expect_identity(got * m, 2.0e-3f);
    }

    // --- extreme scales ---
    {
        mat4 tiny = scale(vec3(1.0e-3f));
        expect_identity(tiny * inverse(tiny), 1.0e-3f);
        mat4 big = scale(vec3(1.0e3f));
        expect_identity(big * inverse(big), 1.0e-3f);
        mat4 trs = translate(vec3(1.0e4f, -2.0e4f, 3.0e4f))
                 * rotate(0.7f, normalize(vec3(1.0f, 2.0f, 3.0f)))
                 * scale(vec3(0.01f, 100.0f, 3.0f));
        expect_identity(trs * inverse(trs), 2.0e-3f);
    }

    // --- singular matrices return the zero matrix ---
    {
        mat4 singular(0.0f);
        singular[0] = vec4(1.0f, 2.0f, 3.0f, 4.0f);
        singular[1] = singular[0]; // duplicate column
        singular[2] = vec4(0.0f, 1.0f, 0.0f, 1.0f);
        singular[3] = vec4(1.0f, 0.0f, 1.0f, 0.0f);
        mat4 inv = inverse(singular);
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                CHECK_NEAR(inv[c][r], 0.0f);
    }

    // --- mat2 / mat3 multiplication ---
    for (int iter = 0; iter < 200; ++iter) {
        mat2 a2(frand(), frand(), frand(), frand());
        mat2 b2(frand(), frand(), frand(), frand());
        mat2 r2 = a2 * b2;
        for (int c = 0; c < 2; ++c)
            for (int r = 0; r < 2; ++r) {
                float ref = a2[0][r]*b2[c][0] + a2[1][r]*b2[c][1];
                CHECK_NEAR_EPS(r2[c][r], ref, 1.0e-4f);
            }
        mat3 a3, b3;
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r) { a3[c][r] = frand(); b3[c][r] = frand(); }
        mat3 r3 = a3 * b3;
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r) {
                float ref = a3[0][r]*b3[c][0] + a3[1][r]*b3[c][1] + a3[2][r]*b3[c][2];
                CHECK_NEAR_EPS(r3[c][r], ref, 1.0e-4f);
            }
    }

    // --- rigid inverse on random views ---
    for (int iter = 0; iter < 100; ++iter) {
        vec3 eye(frand()*10.0f, frand()*10.0f, frand()*10.0f);
        vec3 center(frand()*10.0f, frand()*10.0f, frand()*10.0f);
        vec3 up(0.0f, 1.0f, 0.0f);
        if (std::fabs(dot(normalize(center - eye), up)) > 0.99f) continue;
        mat4 view = lookAt(eye, center, up);
        expect_identity(view * inverseRigid(view), 1.0e-3f);
        expect_mat4_eq(inverseRigid(view), inverse(view), 1.0e-3f);
    }

    // --- affine inverse on random TRS + shear ---
    for (int iter = 0; iter < 100; ++iter) {
        mat4 shear(1.0f);
        shear[1][0] = frand(); // shear x by y
        shear[2][0] = frand();
        mat4 m = translate(vec3(frand()*100.0f, frand()*100.0f, frand()*100.0f))
               * rotate(frand()*3.0f, normalize(vec3(frand()+0.1f, frand()+0.1f, frand()+0.1f)))
               * scale(vec3(0.5f + std::fabs(frand()), 0.5f + std::fabs(frand()), 0.5f + std::fabs(frand())))
               * shear;
        expect_identity(m * inverseAffine(m), 2.0e-3f);
        expect_mat4_eq(inverseAffine(m), inverse(m), 2.0e-3f);
    }

    return sumi_test::finish("sumi_simd_test");
}
