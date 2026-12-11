/* SPDX-License-Identifier: MIT */
/* SPDX-FileCopyrightText: 2026 crux161 */
/**
 * @file sumi_color.h
 * @brief Color-space & tonemapping math (C99 + C++ wrappers):
 *        exact IEC 61966-2-1 sRGB transfer, Rec.709 luminance, reversible
 *        YCoCg, OkLab (Bjorn Ottosson), linear sRGB <-> ACES AP1, and
 *        tonemappers (reversible Reinhard-luma, ACES fitted RRT+ODT
 *        (Stephen Hill), minimal AgX (Sobotka)).
 *
 * Conventions: "linear sRGB" is scene-linear Rec.709/sRGB primaries; sRGB
 * transfer functions extend to HDR (>1) and negatives by sign symmetry.
 * Tonemappers take linear sRGB HDR and return sRGB-encoded display values
 * in [0,1] unless noted. Strict ISO C99 (also valid C++17), zero allocations.
 */

#ifndef SUMI_COLOR_H
#define SUMI_COLOR_H

#include "sumi_c.h"
#include <math.h>

/* =================================================================================================
 * sRGB transfer (IEC 61966-2-1, exact constants)
 * ================================================================================================= */

SUMI_INLINE float sumi_srgb_to_linear(float c) {
    float a = fabsf(c);
    float l = a <= 0.04045f ? a / 12.92f : powf((a + 0.055f) / 1.055f, 2.4f);
    return c < 0.0f ? -l : l;
}
SUMI_INLINE float sumi_linear_to_srgb(float c) {
    float a = fabsf(c);
    float s = a <= 0.0031308f ? a * 12.92f : 1.055f * powf(a, 1.0f / 2.4f) - 0.055f;
    return c < 0.0f ? -s : s;
}
SUMI_INLINE sumi_vec3 sumi_srgb_to_linear3(sumi_vec3 c) {
    return sumi_vec3_make(sumi_srgb_to_linear(c.x), sumi_srgb_to_linear(c.y), sumi_srgb_to_linear(c.z));
}
SUMI_INLINE sumi_vec3 sumi_linear_to_srgb3(sumi_vec3 c) {
    return sumi_vec3_make(sumi_linear_to_srgb(c.x), sumi_linear_to_srgb(c.y), sumi_linear_to_srgb(c.z));
}

/* Rec.709 luminance of LINEAR sRGB. */
SUMI_INLINE float sumi_luminance_rec709(sumi_vec3 linear_rgb) {
    return 0.2126f * linear_rgb.x + 0.7152f * linear_rgb.y + 0.0722f * linear_rgb.z;
}

/* =================================================================================================
 * Reversible YCoCg (for TAA variance clipping / compression)
 * ================================================================================================= */

SUMI_INLINE sumi_vec3 sumi_rgb_to_ycocg(sumi_vec3 rgb) {
    float co = rgb.x - rgb.z;
    float t = rgb.z + co * 0.5f;
    float cg = rgb.y - t;
    float y = t + cg * 0.5f;
    return sumi_vec3_make(y, co, cg);
}
SUMI_INLINE sumi_vec3 sumi_ycocg_to_rgb(sumi_vec3 ycocg) {
    float t = ycocg.x - ycocg.z * 0.5f;
    float g = t + ycocg.z;
    float b = t - ycocg.y * 0.5f;
    float r = b + ycocg.y;
    return sumi_vec3_make(r, g, b);
}

/* =================================================================================================
 * OkLab (Bjorn Ottosson, 2020) — input/output LINEAR sRGB
 * ================================================================================================= */

SUMI_INLINE sumi_vec3 sumi_linear_srgb_to_oklab(sumi_vec3 c) {
    float l = 0.4122214708f * c.x + 0.5363325363f * c.y + 0.0514459929f * c.z;
    float m = 0.2119034982f * c.x + 0.6806995451f * c.y + 0.1073969566f * c.z;
    float s = 0.0883024619f * c.x + 0.2817188376f * c.y + 0.6299787005f * c.z;
    float l_ = cbrtf(l), m_ = cbrtf(m), s_ = cbrtf(s);
    return sumi_vec3_make(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}
SUMI_INLINE sumi_vec3 sumi_oklab_to_linear_srgb(sumi_vec3 lab) {
    float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
    float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
    float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    return sumi_vec3_make(
        4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
}

/* =================================================================================================
 * Linear sRGB <-> ACES AP1 (ACEScg)
 * ================================================================================================= */

SUMI_INLINE sumi_vec3 sumi_linear_srgb_to_aces_ap1(sumi_vec3 c) {
    return sumi_vec3_make(
        0.6131324224f * c.x + 0.3395380158f * c.y + 0.0474166960f * c.z,
        0.0701243847f * c.x + 0.9163940113f * c.y + 0.0134515240f * c.z,
        0.0205876575f * c.x + 0.1095745716f * c.y + 0.8698377709f * c.z);
}
SUMI_INLINE sumi_vec3 sumi_aces_ap1_to_linear_srgb(sumi_vec3 c) {
    /* Exact inverse of the forward matrix above (cofactor-derived, double
     * precision) so round trips are consistent to float precision. */
    return sumi_vec3_make(
        1.7048732130f * c.x - 0.6217187342f * c.y - 0.0833217329f * c.z,
        -0.1301087339f * c.x + 1.1407021617f * c.y - 0.0105477786f * c.z,
        -0.0239616371f * c.x - 0.1289806238f * c.y + 1.1529404691f * c.z);
}

/* =================================================================================================
 * Tonemappers
 * ================================================================================================= */

/* Reinhard on luminance, chroma-preserving. REVERSIBLE for Ld in [0,1):
 * the inverse recovers the original HDR color (used for TAA weighting). */
SUMI_INLINE sumi_vec3 sumi_tonemap_reinhard_luma(sumi_vec3 hdr) {
    float l = sumi_luminance_rec709(hdr);
    if (l <= 0.0f) return sumi_vec3_splat(0.0f);
    float ld = l / (1.0f + l);
    return sumi_vec3_scale(hdr, ld / l);
}
SUMI_INLINE sumi_vec3 sumi_tonemap_reinhard_luma_inv(sumi_vec3 ldr) {
    float ld = sumi_luminance_rec709(ldr);
    if (ld <= 0.0f) return sumi_vec3_splat(0.0f);
    if (ld >= 1.0f) ld = 0.9999999f; /* domain guard: [0,1) */
    float l = ld / (1.0f - ld);
    return sumi_vec3_scale(ldr, l / ld);
}

/* ACES fitted RRT+ODT (Stephen Hill's fit of the ACES 1.0 SSTS).
 * Input: linear sRGB HDR. Output: sRGB-encoded display [0,1]. */
SUMI_INLINE sumi_vec3 sumi_tonemap_aces_fitted(sumi_vec3 hdr) {
    sumi_vec3 v = sumi_linear_srgb_to_aces_ap1(hdr);
    /* RRT input transform (AP1 -> SSTS) */
    sumi_vec3 r = sumi_vec3_make(
        0.59719f * v.x + 0.35458f * v.y + 0.04823f * v.z,
        0.07600f * v.x + 0.90834f * v.y + 0.01566f * v.z,
        0.02840f * v.x + 0.13383f * v.y + 0.83777f * v.z);
    sumi_vec3 a = sumi_vec3_sub(sumi_vec3_mul(r, sumi_vec3_add(r, sumi_vec3_splat(0.0245786f))),
                                sumi_vec3_splat(0.000090537f));
    sumi_vec3 b = sumi_vec3_add(sumi_vec3_mul(r, sumi_vec3_add(sumi_vec3_scale(r, 0.983729f),
                                                              sumi_vec3_splat(0.4329510f))),
                                sumi_vec3_splat(0.238081f));
    v = sumi_vec3_div(a, b);
    /* ODT output transform (SSTS -> AP1) */
    v = sumi_vec3_make(
        1.60475f * v.x - 0.53108f * v.y - 0.07367f * v.z,
        -0.10208f * v.x + 1.10813f * v.y - 0.00605f * v.z,
        -0.00327f * v.x - 0.07276f * v.y + 1.07602f * v.z);
    v = sumi_aces_ap1_to_linear_srgb(v);
    return sumi_linear_to_srgb3(sumi_vec3_clamp(v, 0.0f, 1.0f));
}

/* Minimal AgX (Sobotka): inset matrix -> log2 encode -> sigmoid contrast
 * polynomial -> outset matrix -> sRGB encode. Input linear sRGB HDR,
 * output sRGB-encoded [0,1]. */
SUMI_INLINE sumi_vec3 sumi__agx_contrast(sumi_vec3 x) {
    sumi_vec3 x2 = sumi_vec3_mul(x, x);
    sumi_vec3 x4 = sumi_vec3_mul(x2, x2);
    sumi_vec3 r = sumi_vec3_scale(x4, 15.5f);
    r = sumi_vec3_add(sumi_vec3_mul(r, x2), sumi_vec3_scale(sumi_vec3_mul(x4, x), -40.14f));
    r = sumi_vec3_add(r, sumi_vec3_scale(x4, 31.96f));
    r = sumi_vec3_add(r, sumi_vec3_scale(sumi_vec3_mul(x2, x), -6.868f));
    r = sumi_vec3_add(r, sumi_vec3_scale(x2, 0.4298f));
    r = sumi_vec3_add(r, sumi_vec3_scale(x, 0.1191f));
    r = sumi_vec3_add(r, sumi_vec3_splat(-0.00232f));
    return r;
}
SUMI_INLINE sumi_vec3 sumi_tonemap_agx(sumi_vec3 hdr) {
    const float min_ev = -12.47393f, max_ev = 4.026069f;
    sumi_vec3 v = sumi_vec3_make(
        0.842479062253094f * hdr.x + 0.0423282422610123f * hdr.y + 0.0423756549057051f * hdr.z,
        0.0784335999999992f * hdr.x + 0.878468636469772f * hdr.y + 0.0784336f * hdr.z,
        0.0792237451477643f * hdr.x + 0.0791661274605434f * hdr.y + 0.879142973793104f * hdr.z);
    v = sumi_vec3_max(v, sumi_vec3_splat(1.0e-10f));
    v = sumi_vec3_make(log2f(v.x / 0.18f), log2f(v.y / 0.18f), log2f(v.z / 0.18f));
    v = sumi_vec3_clamp(v, min_ev, max_ev);
    v = sumi_vec3_scale(sumi_vec3_sub(v, sumi_vec3_splat(min_ev)), 1.0f / (max_ev - min_ev));
    v = sumi__agx_contrast(v);
    v = sumi_vec3_make(
        1.19687900512017f * v.x - 0.0528968517574562f * v.y - 0.0529716355144438f * v.z,
        -0.0980208811401368f * v.x + 1.15190312990417f * v.y - 0.0980434501171241f * v.z,
        -0.0990297440797205f * v.x - 0.0990297440797205f * v.y + 1.15107367264116f * v.z);
    return sumi_linear_to_srgb3(sumi_vec3_clamp(v, 0.0f, 1.0f));
}

/* =================================================================================================
 * C++ wrappers (namespace sumi)
 * ================================================================================================= */

#ifdef __cplusplus
namespace sumi {

inline float srgb_to_linear(float c) { return sumi_srgb_to_linear(c); }
inline float linear_to_srgb(float c) { return sumi_linear_to_srgb(c); }
inline float luminance_rec709(sumi_vec3 c) { return sumi_luminance_rec709(c); }
inline sumi_vec3 rgb_to_ycocg(sumi_vec3 c) { return sumi_rgb_to_ycocg(c); }
inline sumi_vec3 ycocg_to_rgb(sumi_vec3 c) { return sumi_ycocg_to_rgb(c); }
inline sumi_vec3 linear_srgb_to_oklab(sumi_vec3 c) { return sumi_linear_srgb_to_oklab(c); }
inline sumi_vec3 oklab_to_linear_srgb(sumi_vec3 c) { return sumi_oklab_to_linear_srgb(c); }
inline sumi_vec3 linear_srgb_to_aces_ap1(sumi_vec3 c) { return sumi_linear_srgb_to_aces_ap1(c); }
inline sumi_vec3 aces_ap1_to_linear_srgb(sumi_vec3 c) { return sumi_aces_ap1_to_linear_srgb(c); }
inline sumi_vec3 tonemap_reinhard_luma(sumi_vec3 c) { return sumi_tonemap_reinhard_luma(c); }
inline sumi_vec3 tonemap_reinhard_luma_inv(sumi_vec3 c) { return sumi_tonemap_reinhard_luma_inv(c); }
inline sumi_vec3 tonemap_aces_fitted(sumi_vec3 c) { return sumi_tonemap_aces_fitted(c); }
inline sumi_vec3 tonemap_agx(sumi_vec3 c) { return sumi_tonemap_agx(c); }

#ifdef SUMI_HPP
inline vec3 srgb_to_linear(vec3 c) { return detail::from_c(sumi_srgb_to_linear3(detail::to_c(c))); }
inline vec3 linear_to_srgb(vec3 c) { return detail::from_c(sumi_linear_to_srgb3(detail::to_c(c))); }
inline float luminance_rec709(vec3 c) { return sumi_luminance_rec709(detail::to_c(c)); }
inline vec3 rgb_to_ycocg(vec3 c) { return detail::from_c(sumi_rgb_to_ycocg(detail::to_c(c))); }
inline vec3 ycocg_to_rgb(vec3 c) { return detail::from_c(sumi_ycocg_to_rgb(detail::to_c(c))); }
inline vec3 linear_srgb_to_oklab(vec3 c) { return detail::from_c(sumi_linear_srgb_to_oklab(detail::to_c(c))); }
inline vec3 oklab_to_linear_srgb(vec3 c) { return detail::from_c(sumi_oklab_to_linear_srgb(detail::to_c(c))); }
inline vec3 linear_srgb_to_aces_ap1(vec3 c) { return detail::from_c(sumi_linear_srgb_to_aces_ap1(detail::to_c(c))); }
inline vec3 aces_ap1_to_linear_srgb(vec3 c) { return detail::from_c(sumi_aces_ap1_to_linear_srgb(detail::to_c(c))); }
inline vec3 tonemap_reinhard_luma(vec3 c) { return detail::from_c(sumi_tonemap_reinhard_luma(detail::to_c(c))); }
inline vec3 tonemap_reinhard_luma_inv(vec3 c) { return detail::from_c(sumi_tonemap_reinhard_luma_inv(detail::to_c(c))); }
inline vec3 tonemap_aces_fitted(vec3 c) { return detail::from_c(sumi_tonemap_aces_fitted(detail::to_c(c))); }
inline vec3 tonemap_agx(vec3 c) { return detail::from_c(sumi_tonemap_agx(detail::to_c(c))); }
#endif /* SUMI_HPP */

} // namespace sumi
#endif /* __cplusplus */

#endif /* SUMI_COLOR_H */
