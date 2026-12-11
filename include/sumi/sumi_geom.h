/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_geom.h
 * @brief C99 geometry & intersection kernel: AABB, ray, plane, frustum,
 *        sphere, capsule, OBB, triangle; Gribb-Hartmann frustum extraction,
 *        slab / Möller-Trumbore / analytic capsule intersections, and
 *        Ericson closest-point queries.
 *
 * Strict ISO C99 (also valid C++17). No heap, stdio, or OS headers.
 * Conventions: planes are (normal, d) with dot(n,p)+d >= 0 inside; ray.dir
 * need not be unit length (t is in units of dir); frustum plane order is
 * left, right, bottom, top, near, far.
 */

#ifndef SUMI_GEOM_H
#define SUMI_GEOM_H

#include "sumi_c.h"

/* =================================================================================================
 * POD primitives
 * ================================================================================================= */

typedef struct sumi_aabb { sumi_vec3 min, max; } sumi_aabb;
typedef struct sumi_ray { sumi_vec3 origin, dir; } sumi_ray;
typedef struct sumi_plane { sumi_vec3 n; float d; } sumi_plane;
typedef struct sumi_frustum { sumi_plane planes[6]; } sumi_frustum;
typedef struct sumi_sphere { sumi_vec3 center; float radius; } sumi_sphere;
typedef struct sumi_capsule { sumi_vec3 a, b; float radius; } sumi_capsule;
/* rot columns are orthonormal axes; extents are half-sizes. */
typedef struct sumi_obb { sumi_vec3 center; sumi_mat3 rot; sumi_vec3 extents; } sumi_obb;
typedef struct sumi_tri { sumi_vec3 a, b, c; } sumi_tri;

typedef enum sumi_overlap {
    SUMI_OUTSIDE = 0,
    SUMI_INTERSECT = 1,
    SUMI_INSIDE = 2
} sumi_overlap;

/* Component access without pointer arithmetic across members. */
SUMI_INLINE float sumi__v3get(sumi_vec3 v, int i) {
    switch (i) { case 0: return v.x; case 1: return v.y; default: return v.z; }
}
SUMI_INLINE float sumi__v4get(sumi_vec4 v, int i) {
    switch (i) { case 0: return v.x; case 1: return v.y; case 2: return v.z; default: return v.w; }
}

SUMI_INLINE sumi_aabb sumi_aabb_make(sumi_vec3 min, sumi_vec3 max) {
    sumi_aabb b; b.min = min; b.max = max; return b;
}
SUMI_INLINE sumi_ray sumi_ray_make(sumi_vec3 origin, sumi_vec3 dir) {
    sumi_ray r; r.origin = origin; r.dir = dir; return r;
}
SUMI_INLINE sumi_plane sumi_plane_make(sumi_vec3 n, float d) {
    sumi_plane p; p.n = n; p.d = d; return p;
}
SUMI_INLINE sumi_plane sumi_plane_normalize(sumi_plane p) {
    float l = sumi_vec3_length(p.n);
    if (l > SUMI_C_EPSILON) {
        p.n = sumi_vec3_scale(p.n, 1.0f / l);
        p.d /= l;
    }
    return p;
}
SUMI_INLINE sumi_sphere sumi_sphere_make(sumi_vec3 c, float r) {
    sumi_sphere s; s.center = c; s.radius = r; return s;
}
SUMI_INLINE sumi_capsule sumi_capsule_make(sumi_vec3 a, sumi_vec3 b, float r) {
    sumi_capsule c; c.a = a; c.b = b; c.radius = r; return c;
}
SUMI_INLINE sumi_tri sumi_tri_make(sumi_vec3 a, sumi_vec3 b, sumi_vec3 c) {
    sumi_tri t; t.a = a; t.b = b; t.c = c; return t;
}

/* =================================================================================================
 * AABB operations
 * ================================================================================================= */

SUMI_INLINE sumi_aabb sumi_aabb_merge(sumi_aabb a, sumi_aabb b) {
    return sumi_aabb_make(sumi_vec3_min(a.min, b.min), sumi_vec3_max(a.max, b.max));
}
SUMI_INLINE sumi_aabb sumi_aabb_expand_point(sumi_aabb b, sumi_vec3 p) {
    return sumi_aabb_make(sumi_vec3_min(b.min, p), sumi_vec3_max(b.max, p));
}
SUMI_INLINE sumi_aabb sumi_aabb_expand(sumi_aabb b, float margin) {
    sumi_vec3 m = sumi_vec3_splat(margin);
    return sumi_aabb_make(sumi_vec3_sub(b.min, m), sumi_vec3_add(b.max, m));
}
/* Arvo's method: transform an AABB by an affine matrix, staying axis-aligned. */
SUMI_INLINE sumi_aabb sumi_aabb_transform(sumi_aabb b, sumi_mat4 m) {
    sumi_vec3 lo = sumi_vec3_make(m.cols[3].x, m.cols[3].y, m.cols[3].z);
    sumi_vec3 hi = lo;
    for (int i = 0; i < 3; ++i) {
        float li = sumi__v3get(lo, i), hi_i = li;
        for (int j = 0; j < 3; ++j) {
            float mij = sumi__v4get(m.cols[j], i);
            float a = mij * sumi__v3get(b.min, j);
            float c = mij * sumi__v3get(b.max, j);
            li += sumi_minf(a, c);
            hi_i += sumi_maxf(a, c);
        }
        if (i == 0) { lo.x = li; hi.x = hi_i; }
        else if (i == 1) { lo.y = li; hi.y = hi_i; }
        else { lo.z = li; hi.z = hi_i; }
    }
    return sumi_aabb_make(lo, hi);
}
SUMI_INLINE float sumi_aabb_surface_area(sumi_aabb b) {
    sumi_vec3 e = sumi_vec3_max(sumi_vec3_sub(b.max, b.min), sumi_vec3_splat(0.0f));
    return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
}
SUMI_INLINE bool sumi_aabb_contains_point(sumi_aabb b, sumi_vec3 p) {
    return p.x >= b.min.x && p.x <= b.max.x
        && p.y >= b.min.y && p.y <= b.max.y
        && p.z >= b.min.z && p.z <= b.max.z;
}
SUMI_INLINE bool sumi_aabb_contains_aabb(sumi_aabb outer, sumi_aabb inner) {
    return sumi_aabb_contains_point(outer, inner.min) && sumi_aabb_contains_point(outer, inner.max);
}
SUMI_INLINE bool sumi_aabb_overlaps(sumi_aabb a, sumi_aabb b) {
    return a.min.x <= b.max.x && a.max.x >= b.min.x
        && a.min.y <= b.max.y && a.max.y >= b.min.y
        && a.min.z <= b.max.z && a.max.z >= b.min.z;
}

/* =================================================================================================
 * Frustum: Gribb-Hartmann plane extraction from a view-projection matrix
 * =================================================================================================
 * Rows of the column-major VP matrix: row_i = (m[0][i], m[1][i], m[2][i], m[3][i]).
 * Planes point inward (dot(n,p)+d >= 0 inside). Order: L,R,B,T,N,F. */

SUMI_INLINE sumi_plane sumi__plane_from_row(sumi_vec4 r) {
    sumi_plane p;
    p.n = sumi_vec3_make(r.x, r.y, r.z);
    p.d = r.w;
    return sumi_plane_normalize(p);
}
SUMI_INLINE sumi_vec4 sumi__vp_row(sumi_mat4 m, int i) {
    return sumi_vec4_make(sumi__v4get(m.cols[0], i), sumi__v4get(m.cols[1], i),
                          sumi__v4get(m.cols[2], i), sumi__v4get(m.cols[3], i));
}
SUMI_INLINE sumi_frustum sumi__frustum_common(sumi_mat4 vp, sumi_plane nearP, sumi_plane farP) {
    sumi_vec4 r0 = sumi__vp_row(vp, 0), r1 = sumi__vp_row(vp, 1);
    sumi_vec4 r3 = sumi__vp_row(vp, 3);
    sumi_frustum f;
    f.planes[0] = sumi__plane_from_row(sumi_vec4_add(r3, r0)); /* left */
    f.planes[1] = sumi__plane_from_row(sumi_vec4_sub(r3, r0)); /* right */
    f.planes[2] = sumi__plane_from_row(sumi_vec4_add(r3, r1)); /* bottom */
    f.planes[3] = sumi__plane_from_row(sumi_vec4_sub(r3, r1)); /* top */
    f.planes[4] = nearP;
    f.planes[5] = farP;
    return f;
}
/* OpenGL [-1,1] depth: near = row3+row2, far = row3-row2. */
SUMI_INLINE sumi_frustum sumi_frustum_from_vp_no(sumi_mat4 vp) {
    sumi_vec4 r2 = sumi__vp_row(vp, 2), r3 = sumi__vp_row(vp, 3);
    return sumi__frustum_common(vp,
        sumi__plane_from_row(sumi_vec4_add(r3, r2)),
        sumi__plane_from_row(sumi_vec4_sub(r3, r2)));
}
/* Vulkan/Metal [0,1] depth: near = row2, far = row3-row2. */
SUMI_INLINE sumi_frustum sumi_frustum_from_vp_zo(sumi_mat4 vp) {
    sumi_vec4 r2 = sumi__vp_row(vp, 2), r3 = sumi__vp_row(vp, 3);
    return sumi__frustum_common(vp,
        sumi__plane_from_row(r2),
        sumi__plane_from_row(sumi_vec4_sub(r3, r2)));
}
/* Reverse-Z [1,0]: near/far swap relative to ZO. */
SUMI_INLINE sumi_frustum sumi_frustum_from_vp_rev_z(sumi_mat4 vp) {
    sumi_vec4 r2 = sumi__vp_row(vp, 2), r3 = sumi__vp_row(vp, 3);
    return sumi__frustum_common(vp,
        sumi__plane_from_row(sumi_vec4_sub(r3, r2)),
        sumi__plane_from_row(r2));
}
SUMI_INLINE sumi_overlap sumi_frustum_test_aabb(sumi_frustum f, sumi_aabb b) {
    bool all_inside = true;
    for (int i = 0; i < 6; ++i) {
        sumi_vec3 n = f.planes[i].n;
        float d = f.planes[i].d;
        /* p-vertex: corner farthest along the normal */
        sumi_vec3 pv = sumi_vec3_make(n.x > 0.0f ? b.max.x : b.min.x,
                                      n.y > 0.0f ? b.max.y : b.min.y,
                                      n.z > 0.0f ? b.max.z : b.min.z);
        if (sumi_vec3_dot(n, pv) + d < 0.0f) return SUMI_OUTSIDE;
        /* n-vertex: corner closest along the normal */
        sumi_vec3 nv = sumi_vec3_make(n.x > 0.0f ? b.min.x : b.max.x,
                                      n.y > 0.0f ? b.min.y : b.max.y,
                                      n.z > 0.0f ? b.min.z : b.max.z);
        if (sumi_vec3_dot(n, nv) + d < 0.0f) all_inside = false;
    }
    return all_inside ? SUMI_INSIDE : SUMI_INTERSECT;
}
SUMI_INLINE sumi_overlap sumi_frustum_test_sphere(sumi_frustum f, sumi_sphere s) {
    bool all_inside = true;
    for (int i = 0; i < 6; ++i) {
        float dist = sumi_vec3_dot(f.planes[i].n, s.center) + f.planes[i].d;
        if (dist < -s.radius) return SUMI_OUTSIDE;
        if (dist < s.radius) all_inside = false;
    }
    return all_inside ? SUMI_INSIDE : SUMI_INTERSECT;
}

/* =================================================================================================
 * Ray intersections
 * ================================================================================================= */

/* Slab method. Returns the overlap interval [tmin,tmax] clipped to t >= 0. */
SUMI_INLINE bool sumi_ray_aabb(sumi_ray r, sumi_aabb b, float * SUMI_RESTRICT tmin, float * SUMI_RESTRICT tmax) {
    float tn = 0.0f, tf = INFINITY;
    for (int i = 0; i < 3; ++i) {
        float o = sumi__v3get(r.origin, i);
        float d = sumi__v3get(r.dir, i);
        float mn = sumi__v3get(b.min, i);
        float mx = sumi__v3get(b.max, i);
        if (d == 0.0f) {
            if (o < mn || o > mx) return false;
        } else {
            float inv = 1.0f / d;
            float t1 = (mn - o) * inv;
            float t2 = (mx - o) * inv;
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
            tn = sumi_maxf(tn, t1);
            tf = sumi_minf(tf, t2);
            if (tn > tf) return false;
        }
    }
    *tmin = tn;
    *tmax = tf;
    return true;
}

/* Nearest hit with t >= 0; if the origin is inside, returns the exit t. */
SUMI_INLINE bool sumi_ray_sphere(sumi_ray r, sumi_sphere s, float * SUMI_RESTRICT t) {
    sumi_vec3 oc = sumi_vec3_sub(r.origin, s.center);
    float a = sumi_vec3_dot(r.dir, r.dir);
    if (a == 0.0f) return false;
    float b = 2.0f * sumi_vec3_dot(oc, r.dir);
    float c = sumi_vec3_dot(oc, oc) - s.radius * s.radius;
    float disc = b * b - 4.0f * a * c;
    if (disc < 0.0f) return false;
    float sq = sqrtf(disc);
    float t0 = (-b - sq) / (2.0f * a);
    if (t0 >= 0.0f) { *t = t0; return true; }
    float t1 = (-b + sq) / (2.0f * a);
    if (t1 >= 0.0f) { *t = t1; return true; }
    return false;
}

SUMI_INLINE bool sumi_ray_plane(sumi_ray r, sumi_plane p, float * SUMI_RESTRICT t) {
    float denom = sumi_vec3_dot(p.n, r.dir);
    if (fabsf(denom) < 1.0e-12f) return false;
    float tt = -(sumi_vec3_dot(p.n, r.origin) + p.d) / denom;
    if (tt < 0.0f) return false;
    *t = tt;
    return true;
}

/* Möller-Trumbore, double-sided. Outputs barycentric (u,v) with w = 1-u-v. */
SUMI_INLINE bool sumi_ray_tri(sumi_ray r, sumi_tri tri,
                              float * SUMI_RESTRICT t, float * SUMI_RESTRICT u, float * SUMI_RESTRICT v) {
    sumi_vec3 e1 = sumi_vec3_sub(tri.b, tri.a);
    sumi_vec3 e2 = sumi_vec3_sub(tri.c, tri.a);
    sumi_vec3 pvec = sumi_vec3_cross(r.dir, e2);
    float det = sumi_vec3_dot(e1, pvec);
    if (fabsf(det) < 1.0e-12f) return false;
    float inv = 1.0f / det;
    sumi_vec3 tvec = sumi_vec3_sub(r.origin, tri.a);
    float uu = sumi_vec3_dot(tvec, pvec) * inv;
    if (uu < 0.0f || uu > 1.0f) return false;
    sumi_vec3 qvec = sumi_vec3_cross(tvec, e1);
    float vv = sumi_vec3_dot(r.dir, qvec) * inv;
    if (vv < 0.0f || uu + vv > 1.0f) return false;
    float tt = sumi_vec3_dot(e2, qvec) * inv;
    if (tt < 0.0f) return false;
    *t = tt; *u = uu; *v = vv;
    return true;
}

/* Analytic capsule (segment + radius): cylinder body plus both end caps,
 * each restricted to its valid region; nearest t >= 0 wins. Handles rays
 * parallel to the axis and degenerate (a == b) capsules. */
SUMI_INLINE bool sumi_ray_capsule(sumi_ray r, sumi_capsule c, float * SUMI_RESTRICT t) {
    sumi_vec3 ba = sumi_vec3_sub(c.b, c.a);
    float baba = sumi_vec3_dot(ba, ba);
    float rad2 = c.radius * c.radius;
    float best = INFINITY;

    if (baba <= SUMI_C_EPSILON) {
        return sumi_ray_sphere(r, sumi_sphere_make(c.a, c.radius), t);
    }

    sumi_vec3 oa = sumi_vec3_sub(r.origin, c.a);
    float bard = sumi_vec3_dot(ba, r.dir);
    float baoa = sumi_vec3_dot(ba, oa);
    float A = baba - bard * bard;
    if (fabsf(A) > 1.0e-12f) {
        float B = baba * sumi_vec3_dot(oa, r.dir) - baoa * bard;
        float C = baba * sumi_vec3_dot(oa, oa) - baoa * baoa - rad2 * baba;
        float h = B * B - A * C;
        if (h >= 0.0f) {
            float sq = sqrtf(h);
            float t0 = (-B - sq) / A;
            float t1 = (-B + sq) / A;
            for (int k = 0; k < 2; ++k) {
                float tt = k == 0 ? t0 : t1;
                if (tt < 0.0f || tt >= best) continue;
                float y = baoa + tt * bard;
                if (y > 0.0f && y < baba) best = tt;
            }
        }
    }

    /* cap spheres, restricted to the half-space beyond each endpoint */
    for (int k = 0; k < 2; ++k) {
        sumi_vec3 center = k == 0 ? c.a : c.b;
        sumi_vec3 oc = sumi_vec3_sub(r.origin, center);
        float a = sumi_vec3_dot(r.dir, r.dir);
        if (a == 0.0f) continue;
        float b = sumi_vec3_dot(oc, r.dir);
        float cc = sumi_vec3_dot(oc, oc) - rad2;
        float h = b * b - a * cc;
        if (h < 0.0f) continue;
        float sq = sqrtf(h);
        for (int j = 0; j < 2; ++j) {
            float tt = (-b - (j == 0 ? sq : -sq)) / a;
            if (tt < 0.0f || tt >= best) continue;
            sumi_vec3 hit = sumi_vec3_add(r.origin, sumi_vec3_scale(r.dir, tt));
            float y = sumi_vec3_dot(ba, sumi_vec3_sub(hit, c.a));
            if ((k == 0 && y <= 0.0f) || (k == 1 && y >= baba)) best = tt;
        }
    }

    if (best == INFINITY) return false;
    *t = best;
    return true;
}

/* OBB via rigid transform into local space, then slabs. rot must be
 * orthonormal so the ray parameter t is preserved. */
SUMI_INLINE bool sumi_ray_obb(sumi_ray r, sumi_obb o, float * SUMI_RESTRICT tmin, float * SUMI_RESTRICT tmax) {
    sumi_mat3 rt = sumi_mat3_transpose(o.rot);
    sumi_vec3 lo = sumi_mat3_mul_vec3(rt, sumi_vec3_sub(r.origin, o.center));
    sumi_vec3 ld = sumi_mat3_mul_vec3(rt, r.dir);
    sumi_vec3 neg = sumi_vec3_neg(o.extents);
    return sumi_ray_aabb(sumi_ray_make(lo, ld), sumi_aabb_make(neg, o.extents), tmin, tmax);
}

/* =================================================================================================
 * Closest-point queries
 * ================================================================================================= */

SUMI_INLINE sumi_vec3 sumi_closest_point_segment(sumi_vec3 p, sumi_vec3 a, sumi_vec3 b) {
    sumi_vec3 ab = sumi_vec3_sub(b, a);
    float d = sumi_vec3_dot(ab, ab);
    if (d <= SUMI_C_EPSILON) return a;
    float t = sumi_clampf(sumi_vec3_dot(sumi_vec3_sub(p, a), ab) / d, 0.0f, 1.0f);
    return sumi_vec3_add(a, sumi_vec3_scale(ab, t));
}
SUMI_INLINE sumi_vec3 sumi_closest_point_aabb(sumi_vec3 p, sumi_aabb b) {
    return sumi_vec3_min(sumi_vec3_max(p, b.min), b.max);
}
/* Ericson, Real-Time Collision Detection: Voronoi-region closest point on a
 * triangle, with barycentric coordinates (w = 1 - u - v for vertex a). */
SUMI_INLINE sumi_vec3 sumi_closest_point_tri(sumi_vec3 p, sumi_tri t, sumi_vec3 * SUMI_RESTRICT bary) {
    sumi_vec3 ab = sumi_vec3_sub(t.b, t.a);
    sumi_vec3 ac = sumi_vec3_sub(t.c, t.a);
    sumi_vec3 ap = sumi_vec3_sub(p, t.a);
    float d1 = sumi_vec3_dot(ab, ap);
    float d2 = sumi_vec3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        *bary = sumi_vec3_make(1.0f, 0.0f, 0.0f);
        return t.a;
    }
    sumi_vec3 bp = sumi_vec3_sub(p, t.b);
    float d3 = sumi_vec3_dot(ab, bp);
    float d4 = sumi_vec3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        *bary = sumi_vec3_make(0.0f, 1.0f, 0.0f);
        return t.b;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        *bary = sumi_vec3_make(1.0f - v, v, 0.0f);
        return sumi_vec3_add(t.a, sumi_vec3_scale(ab, v));
    }
    sumi_vec3 cp = sumi_vec3_sub(p, t.c);
    float d5 = sumi_vec3_dot(ab, cp);
    float d6 = sumi_vec3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        *bary = sumi_vec3_make(0.0f, 0.0f, 1.0f);
        return t.c;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        *bary = sumi_vec3_make(1.0f - w, 0.0f, w);
        return sumi_vec3_add(t.a, sumi_vec3_scale(ac, w));
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        *bary = sumi_vec3_make(0.0f, 1.0f - w, w);
        return sumi_vec3_add(t.b, sumi_vec3_scale(sumi_vec3_sub(t.c, t.b), w));
    }
    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    *bary = sumi_vec3_make(1.0f - v - w, v, w);
    return sumi_vec3_add(t.a, sumi_vec3_add(sumi_vec3_scale(ab, v), sumi_vec3_scale(ac, w)));
}

#endif /* SUMI_GEOM_H */
