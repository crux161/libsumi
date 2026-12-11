/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_engine.h
 * @brief DEPRECATED compatibility shim (v2.0.0). Kept so downstream
 *        eshi/legacy callers keep compiling; will be removed in v3.
 *
 * sumi::Camera still works, but new code should build view/projection
 * matrices directly with sumi_mat4_look_at_rh / sumi_mat4_perspective_rh_no
 * (C) or sumi::lookAtRH / sumi::perspective (C++), which share the SIMD
 * core. Define SUMI_SILENCE_DEPRECATED to silence the compiler warning.
 */

#pragma once
#include "sumi.h"

#if !defined(SUMI_SILENCE_DEPRECATED) && !defined(__METAL_VERSION__)
#if defined(__clang__) || defined(__GNUC__) || defined(_MSC_VER)
#pragma message("sumi_engine.h is deprecated (v2.0.0); use lookAtRH/perspective helpers directly. Define SUMI_SILENCE_DEPRECATED to silence.")
#endif
#endif

namespace sumi {

struct Camera {
    vec3 position;
    vec3 target;
    vec3 up;
    float fov;         // In radians
    float aspectRatio;
    float nearClip;
    float farClip;     // Ignored when clipDepth is InfiniteReverseZ
    ClipDepth clipDepth;

    SUMI_CTX Camera()
        : position(0, 0, 5), target(0, 0, 0), up(0, 1, 0),
          fov(radians(45.0f)), aspectRatio(16.0f/9.0f),
          nearClip(0.1f), farClip(100.0f),
          clipDepth(ClipDepth::NegativeOneToOne) {}

    // 1. The View Matrix (World Space -> Camera Space)
    SUMI_CTX mat4 getViewMatrix() const {
#if !SUMI_USE_NATIVE_TYPES
        // Delegated to the shared C SIMD core.
        return detail::from_c(sumi_mat4_look_at_rh(
            detail::to_c(position), detail::to_c(target), detail::to_c(up)));
#else
        vec3 f = normalize(target - position);
        vec3 r = normalize(cross(f, up));
        vec3 u = cross(r, f);
        mat4 view(1.0f);
        view[0][0] = r.x; view[1][0] = r.y; view[2][0] = r.z;
        view[0][1] = u.x; view[1][1] = u.y; view[2][1] = u.z;
        view[0][2] =-f.x; view[1][2] =-f.y; view[2][2] =-f.z;
        view[3][0] =-dot(r, position);
        view[3][1] =-dot(u, position);
        view[3][2] = dot(f, position);
        return view;
#endif
    }

    // 2. The Projection Matrix (Camera Space -> Clip Space)
    SUMI_CTX mat4 getProjectionMatrix() const {
        return perspective(fov, aspectRatio, nearClip, farClip, clipDepth);
    }
};

} // namespace sumi
