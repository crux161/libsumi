# libsumi

libsumi is a lightweight graphics math library that aims for GLM-style ergonomics while staying friendly to CPU, CUDA, and shader-like code.

## Current Surface

- Float vectors: `vec2`, `vec3`, `vec4`
- Integer vectors: `ivec2/3/4`, `uvec2/3/4` with arithmetic, bitwise ops, shifts, `min`/`max`/`clamp`/`abs`/`dot`, and GLSL-style conversions
- Double precision: `dvec2/3/4`, `dmat2/3/4`, `dquat` for large-world coordinates (CPU/CUDA only — Metal and Apple GPUs have no `double`)
- Half / packed storage: `half`, `hvec2/3/4` (IEEE binary16, round-to-nearest-even), `floatToHalfBits`/`halfBitsToFloat`, and GLSL-style `packUnorm4x8`, `packSnorm4x8`, `packUnorm2x16`, `packSnorm2x16`, `packHalf2x16` (+ unpack), plus `packRGB10A2`/`unpackRGB10A2`
- Boolean vectors and relational helpers: `bvec2`, `bvec3`, `bvec4`, `all`, `any`, `equal`, `lessThan`, and related predicates
- Matrices: `mat2`, `mat3`, `mat4` with column-major storage, arithmetic, transpose, determinant, inverse, component multiplication, and outer products
- Common GLSL/GLM-style math: `radians`, `degrees`, `clamp`, `mix`, `step`, `smoothstep`, `fract`, `mod`, `round`, `trunc`, `inversesqrt`, `pow`, `atan`, `fma`, and vector overloads
- Geometry helpers: `dot`, `cross`, `length`, `distance`, `normalize`, `faceforward`, `reflect`, and `refract`
- Transform helpers: `translate`, `scale`, `rotate`, `lookAt`, plus right/left-handed aliases where available
- Quaternions: `quat`, Hamilton product, `angleAxis`, `mat3_cast`, `mat4_cast`, `toMat4`, `slerp`, and quaternion-vector rotation
- Texture and procedural helpers: `Sampler2D`, `texture`, `hash`, `noise`, and `fbm`

## Backends

- **CPU**: portable scalar paths plus explicit NEON (AArch64) and SSE2 (x86-64) intrinsics for `mat4 * mat4` and `mat4 * vec4`. Define `SUMI_FORCE_SCALAR=1` (or legacy `SUMI_DISABLE_SIMD`) to force the portable paths.
- **Metal**: `sumi_platform.h` detects `__METAL_VERSION__`, sets `SUMI_USE_NATIVE_TYPES`, and aliases `vecN`/`ivecN`/`uvecN`/`bvecN`/`matN` to native Metal SIMD types with `metal_stdlib` math. `quat`, projections, transforms, noise, half types, and the matrix inverses are shared code that compiles as MSL. Note that MSL's default matrix constructor is *not* identity; sumi always constructs explicitly.
- **CUDA**: `SUMI_CTX` expands to `__host__ __device__` throughout.

## C99 Core (sumi_c.h)

For pure-C boundaries (the SAGE engine), `sumi_c.h` provides a strict ISO C99 POD core:

- Types: `sumi_vec2/3/4`, `sumi_ivec2/3/4`, `sumi_uvec2/3/4`, `sumi_bvec2/3/4`, `sumi_mat2/3/4`, `sumi_quat`, `sumi_dquat`. No anonymous structs/unions.
- Quaternions store **(x, y, z, w)** for direct glTF/Jolt/GPU-buffer compatibility; construct with `sumi_quat_xyzw` or `sumi_quat_wxyz` so the order is never ambiguous. Full suite: `mul`, `conjugate`, `inverse`, `normalize`, `rotate_vec3`, `from_axis_angle`, `from_mat3`, `to_mat3/4`, `from_to` (shortest arc, antiparallel-safe), `look_rotation`, `nlerp`, `slerp`, `swing_twist`.
- Dual quaternions: `sumi_dquat_from_rt`, `normalize`, `transform_point`, `transform_vector`.
- SIMD mat4 multiply/transform/transpose and cofactor inverse on NEON/SSE2, selected at compile time (`SUMI_SIMD_NEON`/`SUMI_SIMD_SSE`), with clean scalar fallback; no Gauss-Jordan pivoting loops, no runtime CPUID probes.
- Fast inverses `sumi_mat4_inverse_rigid` / `sumi_mat4_inverse_affine`, TRS `sumi_mat4_from_trs` / `sumi_mat4_decompose_trs` (no shear; mirrored transforms flip X scale), branchless Duff ONB (`sumi_onb_duff`).
- Explicit clip-space projections: `sumi_mat4_perspective_rh_no` / `_rh_zo` / `_rh_rev_z` / `_rh_rev_z_inf`, `sumi_mat4_ortho_rh_no` / `_rh_zo`, `sumi_mat4_look_at_rh` / `_lh`.

Guarantees: compiles with `-std=c99 -Wall -Wextra -Werror -pedantic`; zero heap, zero stdio, zero `getenv`, zero OS headers (KUMO/relibc-safe). Including it from C++ is a hard error — use `sumi.h` there. The test suite builds it twice (native SIMD and `SUMI_FORCE_SCALAR=1`) and checks both against independent double-precision references at ≤ 1e-5 absolute error.

## Clip Space

Projection builders follow GLM naming: `RH`/`LH` = right/left-handed, `NO` = [-1,1] depth (OpenGL), `ZO` = [0,1] depth (Vulkan/Metal/D3D):

- `perspectiveRH_NO` / `perspectiveRH_ZO` / `perspectiveLH_NO` / `perspectiveLH_ZO`
- `perspectiveReverseZ` (near → 1, far → 0) and `perspectiveInfiniteReverseZ` (far plane at infinity; only `zNear` is needed)
- `perspectiveInfinite` ([-1,1] with far at infinity)
- `frustumRH_NO` / `frustumRH_ZO` / `frustumLH_NO` / `frustumLH_ZO`
- `orthoRH_NO` / `orthoRH_ZO` / `orthoLH_NO` / `orthoLH_ZO`
- A `ClipDepth` enum overload of `perspective` selects at runtime; `Camera::clipDepth` (default `NegativeOneToOne`) drives `Camera::getProjectionMatrix()`.

The unsuffixed `perspective`, `perspectiveRH`, `frustum`, and 6-arg `ortho` keep the original OpenGL-style right-handed behavior.

## Matrix Inverse Paths

- `inverse(mat4)` is a branchless cofactor/adjugate computation (no pivoting loops); singular matrices return the zero matrix. The singularity epsilon scales with the matrix magnitude so uniformly small transforms stay invertible.
- `inverseRigid(m)` — fast path for orthonormal rotation + translation (e.g. view matrices): transpose + `-Rᵀt`.
- `inverseAffine(m)` — fast path for invertible 3×3 + translation (scale/shear allowed), bottom row `[0 0 0 1]`.

Both fast paths assume their preconditions; they do not validate.

## Quaternion Layout

`quat` stores **(w, x, y, z)** — scalar first — in both the constructor and `operator[]`. glTF, GLSL, and Jolt store (x, y, z, w); cross that boundary with `quatFromXYZW` / `quatToXYZW` (and the `dquat` equivalents), never with a reinterpret cast.

## Noise Hashing

`hash` is an integer mixer (PCG-style finalizer) over the coordinate bit patterns / integer lattice, so it is bit-exact across CPU, CUDA, and Metal and does not degrade at large world coordinates. `hash(vec2)`, `hash(ivec2)`, and `hash(uvec2)` are provided. `noise`/`fbm` interpolate lattice hashes; the meaningful domain is |p| < 2²⁴ (float lattice resolution). Hash output values differ from the old `fract(p * 0.1031)` implementation.

## Build And Test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Tests use always-active checks (`tests/check.h`), so they stay meaningful in Release builds. The suite includes a `SUMI_DISABLE_SIMD` variant of the linear-algebra tests.

To compile-verify the Metal backend (requires Xcode's Metal toolchain component):

```sh
cmake -S . -B build -DSUMI_BUILD_METAL_TEST=ON
cmake --build build
ctest --test-dir build --output-on-failure   # includes MetalBackendCompile
```
