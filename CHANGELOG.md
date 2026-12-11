# Changelog

## v2.0.0 (2026-12-10)

libsumi v2 turns the library into a shared C99/C++ math, signal, and color
layer for the SAGE engine (pure-C boundary, KUMO/relibc-safe) while keeping
the GLM-style C++ ergonomics and the Metal/CUDA backends.

### Breaking changes

- **`sumi::quat` storage is now `(x, y, z, w)`** (matching `sumi_quat`, glTF,
  Jolt, and GPU buffers). **`q[0]` is `x`** (was `w` in v1.x). The positional
  constructor `quat(w, x, y, z)` keeps its v1 argument order, so existing
  construction code compiles and behaves identically; code that indexed
  `q[0..3]` or memcpy'd the struct must be updated. Use the explicit
  `quat::from_xyzw` / `quat::from_wxyz` factories and zero-cost
  `to_c()` / `from_c()` conversions at API boundaries.
- `sumi::hash` output values changed (PCG integer mixer instead of the v1
  float-fract mixer); signatures are unchanged. Deterministic and
  artifact-free at large coordinates.
- The C dual quaternion was renamed `sumi_dualquat` (C++ `sumi::dualquat`);
  `sumi_dquat` / `sumi::dquat` now denote the **double-precision** quaternion
  in `sumi_f64.h`.

### Deprecations

- **`sumi_engine.h` is deprecated** (kept as a compatibility shim; removal in
  v3). `sumi::Camera` still compiles and now delegates to the shared C core.
  Define `SUMI_SILENCE_DEPRECATED` to silence the compiler warning. New code
  should use `lookAtRH` / `perspective` (C++) or `sumi_mat4_look_at_rh` /
  `sumi_mat4_perspective_rh_no` (C).

### Added

- **`sumi_c.h`** — strict ISO C99 POD math core: vec/ivec/uvec/bvec 2/3/4,
  mat2/3/4, quat (xyzw), dualquat; compile-time NEON/SSE2 mat4 multiply,
  transform, transpose, and branchless cofactor inverse; rigid/affine fast
  inverses; TRS compose/decompose; Duff ONB; explicit NO/ZO/reverse-Z/
  infinite-reverse-Z projections; full quaternion suite. Bilingual
  (C99 + C++17); `sumi.h` delegates to it so C++ and C share one SIMD
  implementation. `SUMI_FORCE_SCALAR=1` forces portable paths.
- **`sumi_pack.h`** — bit-exact IEEE binary16 conversion (RNE, subnormals,
  inf/NaN), RGB9E5, R11G11B10F, snorm/unorm 8x4 + 16x2, f16x2, octahedral
  normal encoding (+16-bit quantized), smallest-3 quaternion compression
  (u64, w≥0 canonical), Morton codes (2D/3D, u32 + u64).
- **`sumi_geom.h`** — AABB/ray/plane/frustum/sphere/capsule/OBB/triangle;
  Arvo AABB transform; Gribb-Hartmann frustum extraction (NO/ZO/rev-Z) with
  inside/intersect/outside classification; slab, sphere, plane,
  Möller-Trumbore, analytic capsule, and OBB intersections; Ericson
  closest-point queries with barycentrics.
- **`sumi_f64.h`** — C double-precision core (`sumi_dvec*`, `sumi_dmat3/4`,
  `sumi_dquat`) plus camera-relative rebasing (`sumi_dvec3_to_rel_f32`,
  `sumi_dmat4_to_rel_mat4`) — exact at 1e7-meter world coordinates. Canonical
  home of the C++ `sumi::dvec/dmat/dquat` wrappers (`sumi_double.h` is a shim).
- **`sumi_fields.h`** — PCG integer hashes (u32/uvec2/3/4, seeded float
  hashes); gradient Perlin 2/3/4 with quintic fade and **analytic
  derivatives**; clean-room simplex 2/3; tileable Worley F1/F2 and tileable
  Perlin; FBM helpers; divergence-free **curl noise** (Bridson 2007) with
  analytic double-precision potentials and SDF-boundary ramping
  (`curl3_bounded`); trilinear (clamped/periodic) and **limited tricubic**
  sampling (no overshoot/new extrema); Catmull-Rom/Hermite splines; QMC
  sequences (Van der Corput, Halton, halton23, Roberts R2, Sobol 2/3 with
  Joe-Kuo direction numbers, Cranley-Patterson shifts).
- **`sumi_sh.h`** — L1/L2 real orthonormal SH (f32 + RGB): basis, projection,
  evaluation, Ramamoorthi-Hanrahan irradiance convolution (A0=π, A1=2π/3,
  A2=π/4), Geomerics-style non-negative L1 clamp, and exact band rotation
  (L1 vector rotation; L2 ZYZ Euler + real Wigner d-matrix).
- **`sumi_color.h`** — exact IEC 61966-2-1 sRGB transfer, Rec.709 luminance,
  reversible YCoCg, OkLab (Ottosson), linear sRGB ↔ ACES AP1, and tonemappers:
  reversible Reinhard-luma, ACES fitted (Hill RRT+ODT), minimal AgX (Sobotka).
- Version macros `SUMI_VERSION_MAJOR/MINOR/PATCH` (2.0.0) in
  `sumi_platform.h`; `SUMI_NO_IOSTREAM` strips `<iostream>`; Metal native
  `ivec`/`uvec` aliases.
- Permanent verification gates: `tests/test_c99.c` (every C99 header, built
  native-SIMD and forced-scalar) and `tests/test_cpp17.cpp` (strict C++17,
  `-fno-exceptions -fno-rtti -DSUMI_NO_IOSTREAM=1`, UBSan). SH rotation
  invariance ≤1e-4, constant-field irradiance E=π, color round trips,
  exhaustive f16 round trip (in `sumi_v2_test`), curl divergence budgets,
  tileable wrap, tricubic limiter guarantees, 1e7 rebasing exactness.

### Changed

- `sumi.h` rebuilt over `sumi_c.h` (CPU/CUDA delegate heavy math; Metal keeps
  native-type implementations). Integer shifts are UBSan-clean (defined
  unsigned-based semantics). `sumi_noise.h` is a thin compatibility wrapper
  over `sumi_fields.h`.
- CMake project version 2.0.0; all headers installed; CTest registers the
  full matrix (C99 ×2 modes, C++17 strict, UBSan option, Metal compile test).

## v1.x

- v1.1: Metal backend wiring, clip-space variants, SIMD mat4 ops,
  integer/double/half types, switch-based `operator[]`, integer noise hash.
- v1.0: initial GLM-style core, camera, noise, CUDA/Metal scaffolding.
