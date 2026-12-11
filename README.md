# libsumi

libsumi is a lightweight graphics math library that aims for GLM-style ergonomics while staying friendly to CPU, CUDA, and shader-like code. **v2.0.0** adds a strict C99 core shared with the SAGE engine's pure-C boundary, plus signal (SH), color, geometry, packing, and procedural-field layers. See `CHANGELOG.md` for the full v2.0.0 notes, including the `sumi::quat` storage change and `sumi_engine.h` deprecation.

## Current Surface

- Float vectors: `vec2`, `vec3`, `vec4`
- Integer vectors: `ivec2/3/4`, `uvec2/3/4` with arithmetic, bitwise ops, shifts, `min`/`max`/`clamp`/`abs`/`dot`, and GLSL-style conversions
- Double precision: `dvec2/3/4`, `dmat2/3/4`, `dquat` for large-world coordinates (CPU/CUDA only — Metal and Apple GPUs have no `double`)
- Half / packed storage: `half`, `hvec2/3/4` (IEEE binary16, round-to-nearest-even), `floatToHalfBits`/`halfBitsToFloat`, and GLSL-style `packUnorm4x8`, `packSnorm4x8`, `packUnorm2x16`, `packSnorm2x16`, `packHalf2x16` (+ unpack), plus `packRGB10A2`/`unpackRGB10A2`
- Boolean vectors and relational helpers: `bvec2`, `bvec3`, `bvec4`, `all`, `any`, `equal`, `lessThan`, and related predicates
- Matrices: `mat2`, `mat3`, `mat4` with column-major storage, arithmetic, transpose, determinant, inverse, component multiplication, and outer products
- Common GLSL/GLM-style math: `radians`, `degrees`, `clamp`, `mix`, `step`, `smoothstep`, `fract`, `mod`, `round`, `trunc`, `inversesqrt`, `pow`, `atan`, `fma`, and vector overloads
- Geometry helpers: `dot`, `cross`, `length`, `distance`, `normalize`, `faceforward`, `reflect`, and `refract`
- Transform helpers: `translate`, `scale`, `rotate`, `lookAt`, plus right/left-handed aliases where available; v2 adds `from_trs` / `decompose_trs` and the branchless Duff ONB (`onb_duff`)
- Quaternions: `quat`, Hamilton product, `angleAxis`, `mat3_cast`, `mat4_cast`, `toMat4`, `slerp`, quaternion-vector rotation; v2 adds `quat_from_to` (shortest arc), `quat_from_mat3`, `quat_look_rotation`, `swing_twist`, and `dualquat`
- Texture and procedural helpers: `Sampler2D`, `texture`, `hash`, `noise`, and `fbm`

## Backends

- **CPU**: since v2, `sumi.h` delegates the heavy math (mat4 multiply/transform/transpose/inverse, projections, quaternion ops) to the shared C core `sumi_c.h`, so C++ and the SAGE C99 boundary use ONE SIMD implementation (NEON on AArch64, SSE2 on x86-64) with identical numerics. Define `SUMI_FORCE_SCALAR=1` (or legacy `SUMI_DISABLE_SIMD`) to force the portable paths.
- **Metal**: `sumi_platform.h` detects `__METAL_VERSION__`, sets `SUMI_USE_NATIVE_TYPES`, and aliases `vecN`/`ivecN`/`uvecN`/`bvecN`/`matN` to native Metal SIMD types with `metal_stdlib` math. `quat`, projections, transforms, noise, half types, and the matrix inverses are shared code that compiles as MSL. Note that MSL's default matrix constructor is *not* identity; sumi always constructs explicitly.
- **CUDA**: `SUMI_CTX` expands to `__host__ __device__` throughout; the C core is compiled host+device.
- Define `SUMI_NO_IOSTREAM=1` to drop `<iostream>` and the stream operators (freestanding / `-fno-exceptions` builds).

## C99 Core (sumi_c.h)

For pure-C boundaries (the SAGE engine), `sumi_c.h` provides a strict ISO C99 POD core:

- Types: `sumi_vec2/3/4`, `sumi_ivec2/3/4`, `sumi_uvec2/3/4`, `sumi_bvec2/3/4`, `sumi_mat2/3/4`, `sumi_quat`, `sumi_dquat`. No anonymous structs/unions.
- Quaternions store **(x, y, z, w)** for direct glTF/Jolt/GPU-buffer compatibility; construct with `sumi_quat_xyzw` or `sumi_quat_wxyz` so the order is never ambiguous. Full suite: `mul`, `conjugate`, `inverse`, `normalize`, `rotate_vec3`, `from_axis_angle`, `from_mat3`, `to_mat3/4`, `from_to` (shortest arc, antiparallel-safe), `look_rotation`, `nlerp`, `slerp`, `swing_twist`.
- Dual quaternions: `sumi_dquat_from_rt`, `normalize`, `transform_point`, `transform_vector`.
- SIMD mat4 multiply/transform/transpose and cofactor inverse on NEON/SSE2, selected at compile time (`SUMI_SIMD_NEON`/`SUMI_SIMD_SSE`), with clean scalar fallback; no Gauss-Jordan pivoting loops, no runtime CPUID probes.
- Fast inverses `sumi_mat4_inverse_rigid` / `sumi_mat4_inverse_affine`, TRS `sumi_mat4_from_trs` / `sumi_mat4_decompose_trs` (no shear; mirrored transforms flip X scale), branchless Duff ONB (`sumi_onb_duff`).
- Explicit clip-space projections: `sumi_mat4_perspective_rh_no` / `_rh_zo` / `_rh_rev_z` / `_rh_rev_z_inf`, `sumi_mat4_ortho_rh_no` / `_rh_zo`, `sumi_mat4_look_at_rh` / `_lh`.

Guarantees: compiles with `-std=c99 -Wall -Wextra -Werror -pedantic`; zero heap, zero stdio, zero `getenv`, zero OS headers (KUMO/relibc-safe). The header is bilingual (C99 + C++17) since v2 — `sumi.h` delegates to it. The test suite builds it twice (native SIMD and `SUMI_FORCE_SCALAR=1`) and checks both against independent double-precision references at ≤ 1e-5 absolute error.

### sumi_pack.h — GPU packing & quantization

`sumi_f32_to_f16` / `sumi_f16_to_f32` (software bit-exact round-to-nearest-even: zeros, subnormals, inf, NaN; no `_Float16` dependency), `sumi_pack_rgb9e5` / `unpack`, `sumi_pack_r11g11b10f` / `unpack`, snorm/unorm `8x4` and `16x2`, `pack_f16x2`, octahedral normal encoding (`sumi_oct_encode` / `decode` + 16-bit `sumi_oct_pack16` / `unpack16`), smallest-3 quaternion compression (`sumi_quat_pack_smallest3_u64` / `unpack`, w ≥ 0 canonical, < 1e-4 error), and Morton codes (2D 16-bit → u32, 3D 10-bit → u32, 3D 21-bit → u64, encode + decode).

### sumi_geom.h — geometry & intersection

POD primitives `sumi_aabb`, `sumi_ray`, `sumi_plane`, `sumi_frustum`, `sumi_sphere`, `sumi_capsule`, `sumi_obb`, `sumi_tri`. AABB merge/expand/transform (Arvo)/surface area/contains/overlaps; Gribb-Hartmann frustum extraction for NO/ZO/reverse-Z (`sumi_frustum_from_vp_*`) with AABB/sphere inside/intersect/outside tests; ray intersections vs AABB (slab, tmin/tmax), sphere, plane, triangle (Möller-Trumbore, t/u/v), capsule (analytic body+caps), OBB; closest-point queries for segment, AABB, and triangle (Ericson Voronoi regions + barycentrics).

### sumi_f64.h — double precision & large world

C core `sumi_dvec2/3/4`, `sumi_dmat3/4`, `sumi_dquat` (x,y,z,w) with full ops, plus camera-relative rebasing: `sumi_dvec3_to_rel_f32(world, origin)` and `sumi_dmat4_to_rel_mat4(xform, origin)` subtract origins in double before narrowing — no float jitter at 1e7-meter coordinates. From C++ it provides the canonical `sumi::dvec/dmat/dquat` wrappers (`sumi_double.h` is a compatibility shim) and `sumi::to_rel_f32` / `to_rel_mat4`. Not available on Metal (no double in MSL).

## Clip Space

Projection builders follow GLM naming: `RH`/`LH` = right/left-handed, `NO` = [-1,1] depth (OpenGL), `ZO` = [0,1] depth (Vulkan/Metal/D3D):

- `perspectiveRH_NO` / `perspectiveRH_ZO` / `perspectiveLH_NO` / `perspectiveLH_ZO`
- `perspectiveReverseZ` (near → 1, far → 0) and `perspectiveInfiniteReverseZ` (far plane at infinity; only `zNear` is needed)
- `perspectiveInfinite` ([-1,1] with far at infinity)
- `frustumRH_NO` / `frustumRH_ZO` / `frustumLH_NO` / `frustumLH_ZO`
- `orthoRH_NO` / `orthoRH_ZO` / `orthoLH_NO` / `orthoLH_ZO`
- A `ClipDepth` enum overload of `perspective` selects at runtime; `Camera::clipDepth` (default `NegativeOneToOne`) drives `Camera::getProjectionMatrix()`.

The unsuffixed `perspective`, `perspectiveRH`, `frustum`, and 6-arg `ortho` keep the original OpenGL-style right-handed behavior. v2 adds C-core-aligned snake_case names: `perspective_no`, `perspective_zo`, `perspective_rev_z`, `perspective_rev_z_inf`, `ortho_no`, `ortho_zo`, `inverse_rigid`, `inverse_affine`.

## Matrix Inverse Paths

- `inverse(mat4)` is a branchless cofactor/adjugate computation (no pivoting loops); singular matrices return the zero matrix. The singularity epsilon scales with the matrix magnitude so uniformly small transforms stay invertible.
- `inverseRigid(m)` — fast path for orthonormal rotation + translation (e.g. view matrices): transpose + `-Rᵀt`.
- `inverseAffine(m)` — fast path for invertible 3×3 + translation (scale/shear allowed), bottom row `[0 0 0 1]`.

Both fast paths assume their preconditions; they do not validate.

## Quaternion Layout (v2 change)

`sumi::quat` now **stores (x, y, z, w)** — matching `sumi_quat`, glTF, Jolt, and GPU buffers. **`q[0]` is `x`** (it was `w` in v1.x). The positional constructor `quat(w, x, y, z)` keeps its v1 argument order for backward compatibility; prefer the explicit factories `quat::from_xyzw(...)` / `quat::from_wxyz(...)`. Conversion to/from the C core is zero-cost (`q.to_c()`, `quat::from_c`). `quatFromXYZW` / `quatToXYZW` helpers remain for w-first external data.

`sumi::dualquat` is the unit dual quaternion (`from_rt`, `normalized`, `transform_point`, `transform_vector`), mirroring C's `sumi_dualquat`. `sumi::dquat` remains the **double-precision** quaternion from `sumi_f64.h`.

## Noise Hashing & Procedural Fields

`hash` is an integer mixer (PCG-style) over coordinate bit patterns / integer lattice points, so it is bit-exact across CPU, CUDA, and Metal and does not degrade at large world coordinates. `hash(vec2)`, `hash(ivec2)`, and `hash(uvec2)` are provided. `noise`/`fbm` interpolate lattice hashes; the meaningful domain is |p| < 2²⁴ (float lattice resolution). Hash output values differ from the old `fract(p * 0.1031)` implementation.

### sumi_fields.h — the shared field & sampling layer (v2 commit 3)

Strict C99 (also valid C++17, with `namespace sumi` overloads), zero allocations, deterministic across platforms:

- **Hashes**: `sumi_hash_u32` (PCG), `sumi_hash_uvec2/3/4`, seeded `sumi_hash_f32` / `sumi_hash_vec2/3/4` in [0,1) — artifact-free at 1e6 coordinates.
- **Gradient Perlin**: `sumi_perlin2/3/4` (quintic fade, seeded) with analytic derivatives `sumi_perlin2_deriv` → (val, dx, dy) and `sumi_perlin3_deriv` → (val, dx, dy, dz).
- **Simplex**: `sumi_simplex2/3` (seeded, clean-room).
- **Tileable**: `sumi_worley3_tileable` (F1/F2, seamless 32³/64³ volumes) and `sumi_perlin3_tileable`.
- **FBM**: `sumi_fbm2_perlin`, `sumi_fbm3_perlin`, `sumi_fbm3_worley_tileable` (explicit octaves/lacunarity/gain/seed; integer lacunarity keeps Worley FBM seamless).
- **Curl noise** (Bridson et al. 2007): `sumi_curl3` — analytic curl of a seeded 3-component Perlin vector potential (double-precision internals), divergence-free by construction; `sumi_curl3_bounded` ramps the potential at SDF boundaries so flow stays tangential. Potential amplitude is 1/16 for float divergence headroom — scale velocity freely.
- **Sampling**: `sumi_sample_trilinear` (clamped + periodic), limited `sumi_sample_tricubic_clamped` (Catmull-Rom with linear-extrapolated ghosts and 2×2×2 cell min/max clamping — no overshoot or new extrema), `sumi_catmull_rom` / `sumi_hermite` (1D + 3D).
- **QMC**: `sumi_radical_inverse_base2`, `sumi_halton`, `sumi_halton23` (TAA jitter), `sumi_r2_seq` (Roberts plastic constant), `sumi_sobol2/3` (Joe-Kuo direction numbers), Cranley-Patterson shift helpers.

`sumi_noise.h` remains the compatible entry point (`sumi::hash/noise/fbm` signatures unchanged; it includes `sumi_fields.h` on CPU/CUDA).

### sumi_sh.h — spherical harmonics

L1 (4 coeff) & L2 (9 coeff), scalar (`sumi_sh1_f32`/`sumi_sh2_f32`) and RGB (`sumi_sh1_rgb`/`sumi_sh2_rgb`), real orthonormal basis (convention documented in the header). Basis evaluation, sample projection (`*_add`), radiance eval, Ramamoorthi-Hanrahan Lambertian irradiance convolution (`*_eval_irradiance`, A0=π, A1=2π/3, A2=π/4), Geomerics-style non-negative L1 clamp, and exact rotation: `sumi_sh1_rotate` (vector rotation of the L1 band) and `sumi_sh2_rotate` (ZYZ Euler + real Wigner d-matrix), satisfying `eval(rotate(sh,R), R·dir) == eval(sh,dir)`. C++ wrappers in `namespace sumi`.

### sumi_color.h — color science & tonemapping

Exact IEC 61966-2-1 sRGB transfer (scalar + vec3, sign-symmetric HDR extension), Rec.709 luminance, reversible YCoCg (TAA variance clipping), OkLab (Ottosson), linear sRGB ↔ ACES AP1 (exact inverse pair), and tonemappers: reversible Reinhard-luma (+ inverse for HDR TAA weighting), ACES fitted (Stephen Hill AP1 RRT+ODT), minimal AgX (Sobotka inset/sigmoid/outset). Tonemappers take linear sRGB HDR and return sRGB-encoded [0,1]. C++ wrappers in `namespace sumi`.

### sumi_engine.h — DEPRECATED

Kept as a compatibility shim for legacy callers (removal in v3). `sumi::Camera` still compiles and delegates to the C core; define `SUMI_SILENCE_DEPRECATED` to silence the warning. Prefer `lookAtRH`/`perspective` or the C equivalents.

## Build And Test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Tests use always-active checks (`tests/check.h`), so they stay meaningful in Release builds. The C++ suite is built with `-Wall -Wextra -Werror -fno-exceptions -fno-rtti -DSUMI_NO_IOSTREAM=1`; the C suite with `-std=c99 -Wall -Wextra -Werror -pedantic` in native-SIMD and `SUMI_FORCE_SCALAR=1` variants. Add `-DSUMI_SANITIZE_UNDEFINED=ON` for UBSan builds.

The permanent v2.0.0 commit gates are `tests/test_c99.c` (every C99 header) and `tests/test_cpp17.cpp`:

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -Iinclude tests/test_c99.c -lm -o /tmp/sumi_c99_simd && /tmp/sumi_c99_simd
cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -DSUMI_FORCE_SCALAR=1 -Iinclude tests/test_c99.c -lm -o /tmp/sumi_c99_scalar && /tmp/sumi_c99_scalar
c++ -std=c++17 -Wall -Wextra -Werror -fno-exceptions -fno-rtti -DSUMI_NO_IOSTREAM=1 -fsanitize=undefined -O2 -Iinclude tests/test_cpp17.cpp -o /tmp/sumi_cpp17 && /tmp/sumi_cpp17
```

To compile-verify the Metal backend (requires Xcode's Metal toolchain component):

```sh
cmake -S . -B build -DSUMI_BUILD_METAL_TEST=ON
cmake --build build
ctest --test-dir build --output-on-failure   # includes MetalBackendCompile
```
