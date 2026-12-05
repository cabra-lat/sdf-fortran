# C ABI & host interoperability contract

Following the ABI discipline established in
[cabra-lat/fabrik-fortran](https://github.com/cabra-lat/fabrik-fortran):

1. **Flat ABI boundary (`include/sdf_core.h`)**:
   - Every exported routine uses `bind(C)` names and passes only `int32_t`,
     `float`, and flat contiguous C pointers.
   - No Fortran derived types, `allocatable` descriptors, `character` strings,
     or compiler-internal runtime types cross the ABI.
2. **Coordinate & buffer layouts**:
   - 3D vector buffers are packed `3 * count` floats: `[x0, y0, z0, ...]`.
   - Mesh triangle indices are 0-based `int32_t[3 * triangle_count]`
     (`0 <= idx < vertex_count`).
   - CSG nodes are packed `SDF_NODE_STRIDE (16) * node_count` floats:
     translation at `[0..2]`, quaternion `(w, x, y, z)` at `[3..6]`,
     parameters at `[7..15]`.
   - Cartesian grids use `nx * ny * nz` floats indexed column-major as
     `ix + nx * (iy + ny * iz)`.
   - Grid banks (`*_with_grids_f32`) pass contiguous `grid_data[grid_data_len]`,
     0-based `grid_offsets[grid_count]`, `grid_dims_xyz[3 * grid_count]`,
     `grid_origins_xyz[3 * grid_count]`, and `grid_spacings_xyz[3 * grid_count]`.
3. **Two-call mesh extraction & safety contracts**:
   - `sdf_extract_mesh_from_grid_f32`, `sdf_extract_mesh_from_scene_f32`, and
     `sdf_extract_mesh_from_scene_with_grids_f32` support `NULL` output arrays
     to query required `out_vertex_count` / `out_triangle_count` (`SDF_OK`),
     or return `SDF_BUFFER_TOO_SMALL` with required counts while leaving caller
     buffers untouched when capacities are too small.
   - `ieee_is_finite` screens all numeric inputs (`NaN`/`Inf` returns
     `SDF_INVALID_ARGUMENT`). Rejected calls leave caller outputs untouched.
4. **Sanitizer verification**:
   - All Stage 1 and Stage 2 C ABI symbols are built with
     `-fsanitize=address,undefined` and verified by `ci/sanitize.sh`.
