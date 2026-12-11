#pragma once

// Always-active test checks. assert() is compiled out under NDEBUG (Release),
// which would silently disable the whole suite.

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace sumi_test {

inline int failures = 0;
inline int checks = 0;

inline void check(bool cond, const char* expr, const char* file, int line) {
    ++checks;
    if (!cond) {
        ++failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expr);
    }
}

inline bool near(float a, float b, float eps = 1.0e-4f) {
    return std::fabs(a - b) <= eps;
}

inline bool nearD(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

inline void checkNear(float a, float b, float eps, const char* expr, const char* file, int line) {
    check(near(a, b, eps), expr, file, line);
}
inline void checkNearD(double a, double b, double eps, const char* expr, const char* file, int line) {
    check(nearD(a, b, eps), expr, file, line);
}

inline int finish(const char* name) {
    if (failures == 0) {
        std::printf("%s: %d checks passed\n", name, checks);
        return 0;
    }
    std::fprintf(stderr, "%s: %d/%d checks FAILED\n", name, failures, checks);
    return 1;
}

} // namespace sumi_test

#define CHECK(expr) sumi_test::check((expr), #expr, __FILE__, __LINE__)
#define CHECK_NEAR(a, b) \
    sumi_test::checkNear((a), (b), 1.0e-4f, #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_EPS(a, b, eps) \
    sumi_test::checkNear((a), (b), (eps), #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_D(a, b) \
    sumi_test::checkNearD((a), (b), 1.0e-9, #a " ~= " #b, __FILE__, __LINE__)
#define CHECK_NEAR_D_EPS(a, b, eps) \
    sumi_test::checkNearD((a), (b), (eps), #a " ~= " #b, __FILE__, __LINE__)
