# sdf_core

Standalone deterministic 3D analytic Signed Distance Field (SDF), Constructive
Solid Geometry (CSG), Hart sphere-tracing raymarcher, triangle-mesh voxelizer,
and watertight isosurface extractor written in modern Fortran, exposed through
a flat C ABI.

Copyright (c) 2026 cabra-lat contributors. Licensed under the **GNU Affero
General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](LICENSE).

## Capabilities (Stage 1 + Stage 2)

- **Analytic SDFs & Rigid Transforms**:
  - Exact Euclidean primitives (`SPHERE`, `BOX`, `ROUND_BOX`, `CAPSULE`,
    `CYLINDER`, `TORUS`, `CONE`, `PLANE`, `OCTAHEDRON`) plus sampled-grid nodes
    (`SDF_PRIM_GRID`) evaluated under `(translation_xyz, quaternion_wxyz)` rigid
    transforms matching `fabrik-fortran`'s quaternion order.
- **Reverse-Polish CSG & Sphere Tracing**:
  - Stack-validated CSG programs (`ONION`, `ROUND`, `INVERT`, `UNION`,
    `INTERSECT`, `SUBTRACT`, `SMOOTH_UNION`, `SMOOTH_INTERSECT`,
    `SMOOTH_SUBTRACT`), Quilez 4-point tetrahedron normals, Hart sphere tracing,
    and soft penumbra shadows (with or without a sampled-grid bank).
- **Triangle Mesh -> SDF Grid / CSG (`sdf_mesh_voxelize`)**:
  - Exact 7-region Voronoi point-to-triangle narrowband seeding, 2D-projected
    CSR spatial-hash 3-axis majority-vote parity raycasting (winding
    independent), and Zhao (2005) anisotropic 8-sweep Godunov Fast Sweeping.
  - Voxelized meshes bind directly as rigid-transformed `SDF_PRIM_GRID` CSG
    nodes with conservative exterior AABB distance bounds.
- **CSG / SDF Grid -> Triangle Mesh (`sdf_mesh_extract`)**:
  - Kuhn 6-tetrahedra cube decomposition with canonical 7-slot edge sharing
    (crack-free watertight manifold output), even-permutation outward winding,
    gradient normals, and two-call C ABI size querying.
- **PlayStation 2 COP2 Hardware / Fast-Math Boundary (`ps2_sdf`)**:
  - Clean separation between portable IEEE Fortran (`sdf_core`, `validate_and_prepare_scene`)
    and hardware-specific fast math (`ps2_sdf`, `include/ps2_sdf.h`, `src/ps2_sdf_vu0.c`):
    upfront validation and quaternion-to-inverse-rotation compilation stay in strict
    Fortran, while inner-loop 4-wide SDF evaluation (`ps2_sdf_eval4_c`,
    `ps2_sdf_eval_batch_c`), 16 KB EE Scratchpad (`0x70000000`) baked LUT binding
    (`ps2_sdf_bind_lut_c`), 2-level octree multiresolution Elastic Surface Nets
    extraction (`ps2_sdf_extract_mesh_c`), and Quincunx + exact-silhouette
    impostor/orb renderers (`ps2_sdf_render_impostor_c`, `ps2_sdf_render_orb_c`)
    execute on R5900 COP2 `$vf` registers under `#ifdef _EE` (`-O3`, `fast-math`,
    `no-unroll-loops`) with a portable C mirror on host platforms so `fpm test`
    and ASan/UBSan verify parity cleanly.

## Prior work & references

All source code in `src/` was written independently from standard mathematical
formulations; no third-party Fortran or C source code was copied into this
repository:

- **Mesh-to-SDF architecture & AGPL-3.0 ecosystem**:
  Akshay Patil, Udhaya Chandiran Krishnan Paranjothi, and Clara García-Sánchez,
  *GenSDF: An MPI-Fortran based signed-distance-field generator for
  computational fluid dynamics applications*, **SoftwareX** Vol. 30, 2025,
  Article 102117, <https://doi.org/10.1016/j.softx.2025.102117>, and
  <https://github.com/tudelft3d/GenSDF/blob/main/docs/GenSDF.md>.
- **Fast Sweeping Eikonal solver**:
  Hongkai Zhao, *A fast sweeping method for Eikonal equations*,
  **Mathematics of Computation** 74(250), pp. 603–627, 2005,
  <https://doi.org/10.1090/S0025-5718-04-01678-3>.
- **Sphere tracing**:
  John C. Hart, *Sphere Tracing: A Geometric Method for the Antialiased Ray
  Tracing of Implicit Surfaces*, **The Visual Computer** 12(10), pp. 527–545,
  1996, <https://doi.org/10.1007/s003710050084>.
- **Analytic SDFs, smooth minimums & tetrahedron normals**:
  Inigo Quilez, *3D Distance Functions* (<https://iquilezles.org/articles/distfunctions/>)
  and *Smooth Minimum* (<https://iquilezles.org/articles/smin/>).
- **Voronoi point-to-triangle distance**:
  Christer Ericson, *Real-Time Collision Detection*, Morgan Kaufmann, 2004,
  Section 5.1.5 (*Closest Point on Triangle to Point*).
- **Marching Tetrahedra isosurface extraction**:
  Akio Doi and Akio Koide, *An efficient method of triangulating equi-valued
  surfaces by using tetrahedral cells*, **IEICE Transactions on Information and
  Systems** E74-D(1), pp. 214–224, 1991; see also Graham M. Treece, Richard W.
  Prager, and Andrew H. Gee, *Regularised marching tetrahedra: improved
  iso-surface extraction*, **Computers & Graphics** 23(4), pp. 583–598, 1999,
  <https://doi.org/10.1016/S0097-8493(99)00076-X>.
- **Package layout, C ABI & validation architecture**:
  [cabra-lat/fabrik-fortran](https://github.com/cabra-lat/fabrik-fortran)
  (`MIT`: flat contiguous ABI, `ieee_is_finite` boundary checks, untouched
  outputs on rejected calls, ASan/UBSan C ABI sanitizer driver, FPM + Nix flake).

## Build, test, and sanitize

From the repository root using `fpm` (`>= 0.13.0`), `gfortran`, or the bundled Nix flake / shell:

```sh
fpm build --profile release
fpm test --profile release
fpm run --profile release
bash ci/sanitize.sh
```

Or reproducibly via Nix (`fortran-fpm` inside `shell.nix` / `flake.nix`):

```sh
nix-shell --run "fortran-fpm test --profile release && bash ci/sanitize.sh"
nix build . --no-link --print-out-paths
```

To consume `sdf_core` from another `fpm` package (e.g., as a sibling repo or via Git):

```toml
[dependencies]
sdf_core = { path = "../sdf-fortran" }
# or: sdf_core = { git = "https://github.com/cabra-lat/sdf-fortran" }
```
