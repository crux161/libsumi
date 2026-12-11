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

- **CPU**: portable scalar paths plus explicit NEON (AArch64) and SSE2 (x86-64) intrinsics for `mat4 * mat4` and `mat4 * vec4`. Define `SUMI_DISABLE_SIMD` to force the portable paths.
- **Metal**: `sumi_platform.h` detects `__METAL_VERSION__`, sets `SUMI_USE_NATIVE_TYPES`, and aliases `vecN`/`bvecN`/`matN` to native Metal SIMD types with `metal_stdlib` math. `quat`, projections, transforms, noise, integer/half types, and the matrix inverses are shared code that compiles as MSL. Note that MSL's default matrix constructor is *not* identity; sumi always constructs explicitly.
- **CUDA**: `SUMI_CTX` expands to `__host__ __device__` throughout.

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
