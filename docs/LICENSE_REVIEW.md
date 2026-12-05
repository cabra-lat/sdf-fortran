# License and provenance review

- **Copyright & License**: `sdf_core` (original Fortran source, flat C ABI,
  C header, build/CI scripts, tests, and documentation) is licensed under the
  **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**; see
  [LICENSE](../LICENSE).
- **Why AGPL-3.0**: Explicitly chosen for strong copyleft openness and license
  compatibility with Cartesian mesh SDF tooling in the ecosystem of
  [tudelft3d/GenSDF](https://github.com/tudelft3d/GenSDF) (also `AGPL-3.0`).
- **Clean implementation provenance**:
  - Original Fortran modules in `src/` were authored directly from published
    Euclidean geometry formulas and algorithms across both Stage 1 (analytic
    primitives, RPN CSG, sphere tracing, Cartesian grid sampling) and Stage 2
    (triangle-mesh voxelization, Fast Sweeping, grid-backed CSG, and Kuhn
    6-tetrahedra isosurface extraction).
  - No third-party source code was copied from `tudelft3d/GenSDF`,
    `cabra-lat/fabrik-fortran`, or any other repository. Only
    [GenSDF.md](https://github.com/tudelft3d/GenSDF/blob/main/docs/GenSDF.md)
    and its `LICENSE`, plus the published papers cited in `README.md` and
    `docs/ALGORITHM.md`, were inspected for requirements and algorithm specs.
  - Package layout, C ABI invariants (`ieee_is_finite` validation, untouched
    caller output on rejected calls, flat `SDF_NODE_STRIDE` buffers,
    `(w, x, y, z)` quaternions, ASan/UBSan C ABI sanitizer driver, FPM/Nix
    packaging) follow [cabra-lat/fabrik-fortran](https://github.com/cabra-lat/fabrik-fortran)
    (`MIT`) as an architectural reference.
