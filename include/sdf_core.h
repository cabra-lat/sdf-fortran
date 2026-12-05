#ifndef SDF_CORE_H
#define SDF_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum SdfStatus {
    SDF_OK = 0,
    SDF_INVALID_ARGUMENT = 1,
    SDF_MISS = 2,
    SDF_INVALID_CSG = 3,
    SDF_NOT_CONVERGED = 4,
    SDF_BUFFER_TOO_SMALL = 5,
};

enum SdfLimits {
    SDF_NODE_STRIDE = 16,
    SDF_MAX_STACK = 64,
    SDF_MAX_NODES = 4096,
};

/*
 * Node opcodes for the flat reverse-Polish CSG scene buffer.
 *
 * Each node occupies 16 contiguous floats in node_data[node * SDF_NODE_STRIDE]:
 *   [0..2]  : world translation (tx, ty, tz)
 *   [3..6]  : local->world rotation quaternion (w, x, y, z) matching fabrik_core.h
 *   [7..15] : operation/primitive parameters p[0..8] (unused entries must be finite)
 */
enum SdfOpcode {
    /* Analytic Euclidean & sampled-grid primitives (push 1 distance onto stack). */
    SDF_PRIM_SPHERE     = 1, /* p[0] = radius > 0 */
    SDF_PRIM_BOX        = 2, /* p[0..2] = half-extents (hx, hy, hz) > 0 */
    SDF_PRIM_ROUND_BOX  = 3, /* p[0..2] = inner half-extents > 0, p[3] = radius >= 0 */
    SDF_PRIM_CAPSULE    = 4, /* p[0..2] = a_xyz, p[3..5] = b_xyz, p[6] = radius > 0 */
    SDF_PRIM_CYLINDER   = 5, /* p[0] = radius > 0, p[1] = half_height > 0 (Y axis) */
    SDF_PRIM_TORUS      = 6, /* p[0] = major_r > 0, p[1] = minor_r > 0 (XZ ring) */
    SDF_PRIM_CONE       = 7, /* p[0] = base_r > 0, p[1] = half_height > 0 (-h base, +h apex) */
    SDF_PRIM_PLANE      = 8, /* p[0..2] = normal (|n|>0), p[3] = offset (dot(p,n_unit)-offset) */
    SDF_PRIM_OCTAHEDRON = 9, /* p[0] = size > 0 */
    SDF_PRIM_GRID       = 15, /* p[0] = 0-based grid_index in grid bank (valid with *_with_grids_f32) */

    /* Unary post-operators (pop 1, push 1). */
    SDF_OP_ONION  = 10, /* p[0] = shell thickness >= 0 : |d| - thickness */
    SDF_OP_ROUND  = 11, /* p[0] = rounding offset       : d - radius */
    SDF_OP_INVERT = 12, /* complement                   : -d */

    /* Binary CSG operators (pop lhs, pop rhs, push 1). */
    SDF_OP_UNION            = 20, /* min(lhs, rhs) */
    SDF_OP_INTERSECT        = 21, /* max(lhs, rhs) */
    SDF_OP_SUBTRACT         = 22, /* max(lhs, -rhs) */
    SDF_OP_SMOOTH_UNION     = 23, /* p[0] = k > 0 polynomial C1 smin */
    SDF_OP_SMOOTH_INTERSECT = 24, /* p[0] = k > 0 polynomial C1 smax */
    SDF_OP_SMOOTH_SUBTRACT  = 25, /* p[0] = k > 0 polynomial C1 smooth subtract */
};

/*
 * Return a static human-readable label for any SdfStatus code.
 */
const char *sdf_status_string(int32_t status);

/*
 * Validate an RPN CSG program before evaluation:
 *   - verifies finite entries and valid parameters,
 *   - checks RPN stack depth stays in [1, SDF_MAX_STACK],
 *   - verifies final stack depth is exactly 1.
 */
int32_t sdf_validate_scene_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count
);

/*
 * Evaluate a single transformed primitive across point_count world points (3 * point_count).
 * Rejected calls leave out_distances untouched.
 */
int32_t sdf_eval_primitive_batch_f32(
    int32_t prim_id,
    const float node_16[SDF_NODE_STRIDE],
    const float *points_xyz,
    int32_t point_count,
    float *out_distances
);

/*
 * Evaluate an RPN CSG scene at point_count world points (3 * point_count).
 * Rejected calls leave out_distances untouched.
 */
int32_t sdf_eval_scene_batch_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *points_xyz,
    int32_t point_count,
    float *out_distances
);

/*
 * Compute unit surface normals (3 * point_count) using Quilez's 4-point tetrahedron
 * finite difference stencil with step eps > 0. out_normals_xyz may alias points_xyz.
 * Rejected calls leave out_normals_xyz untouched.
 */
int32_t sdf_gradient_batch_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *points_xyz,
    int32_t point_count,
    float eps,
    float *out_normals_xyz
);

/*
 * Sphere-trace (Hart 1996) ray_count world rays against an RPN CSG scene.
 *
 * ray_origins_xyz: 3 * ray_count starting points.
 * ray_dirs_xyz:    3 * ray_count non-zero ray directions (normalized internally).
 * max_distance:    > 0 maximum march length.
 * hit_epsilon:     > 0 surface contact threshold.
 * max_steps:       > 0 maximum sphere-trace iterations per ray.
 * step_scale:      in (0, 1] conservative Lipschitz factor (1.0 for exact/CSG).
 * out_hits:        optional writable int32_t[ray_count] (1 = hit, 0 = miss).
 * out_distances:   optional writable float[ray_count] (traced distance t).
 * out_positions_xyz: optional writable float[3 * ray_count] hit/endpoint coords
 *                  (may alias ray_origins_xyz).
 */
int32_t sdf_raymarch_batch_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *ray_origins_xyz,
    const float *ray_dirs_xyz,
    int32_t ray_count,
    float max_distance,
    float hit_epsilon,
    int32_t max_steps,
    float step_scale,
    int32_t *out_hits,
    float *out_distances,
    float *out_positions_xyz
);

/*
 * Soft penumbra shadow factor in [0, 1] along shadow rays (0 = occluded, 1 = lit).
 */
int32_t sdf_soft_shadow_batch_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *ray_origins_xyz,
    const float *ray_dirs_xyz,
    int32_t ray_count,
    float min_t,
    float max_t,
    float sharpness_k,
    float hit_epsilon,
    int32_t max_steps,
    float *out_shadows
);

/*
 * Bake an analytic RPN CSG scene onto a uniform Cartesian grid of dimensions
 * dims = [nx, ny, nz] (>= 2 each). Storage order is column-major Fortran
 * linear index: idx = ix + nx * (iy + ny * iz) for 0 <= ix < nx, etc.
 * Point position for index (ix, iy, iz) is origin + (ix*dx, iy*dy, iz*dz).
 */
int32_t sdf_bake_grid_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    float *out_grid
);

/*
 * Trilinearly sample a baked Cartesian grid (and optional world gradient,
 * pass NULL to omit) at point_count query points clamped to grid domain.
 * out_gradients_xyz may alias points_xyz when present.
 */
int32_t sdf_sample_grid_batch_f32(
    const float *grid,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    const float *points_xyz,
    int32_t point_count,
    float *out_distances,
    float *out_gradients_xyz
);

/*
 * Stage 2: Triangle-Mesh <-> Cartesian SDF Grid <-> RPN CSG Conversions.
 *
 * All mesh vertex indices are 0-based (0 <= index < vertex_count).
 */

/*
 * Compute a padded uniform grid (origin_xyz, spacing_xyz) enclosing a mesh AABB.
 * pad_fraction >= 0 expands each AABB half-extent before dividing by (dims - 1).
 */
int32_t sdf_compute_mesh_bounds_f32(
    const float *vertices_xyz,
    int32_t vertex_count,
    const int32_t dims[3],
    float pad_fraction,
    float out_origin_xyz[3],
    float out_spacing_xyz[3]
);

/*
 * Voxelize an indexed triangle mesh into a Cartesian SDF grid using:
 *   1. Exact Voronoi point-to-triangle narrowband seeding (padding_cells >= 1),
 *   2. Winding-independent 3-axis parity raycasting + 6-neighbor BFS flood fill,
 *   3. Zhao (2005) anisotropic Fast Sweeping Eikonal propagation (fast_sweep_iters >= 0).
 */
int32_t sdf_voxelize_mesh_f32(
    const float *vertices_xyz,
    int32_t vertex_count,
    const int32_t *indices,
    int32_t triangle_count,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    int32_t padding_cells,
    int32_t fast_sweep_iters,
    float *out_grid
);

/*
 * Grid-bank-enabled CSG scene evaluators supporting SDF_PRIM_GRID nodes.
 * grid_offsets[g] is the 0-based float start offset in grid_data[0..grid_data_len-1].
 */
int32_t sdf_eval_scene_with_grids_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *grid_data,
    int32_t grid_data_len,
    const int32_t *grid_offsets,
    const int32_t *grid_dims_xyz,
    const float *grid_origins_xyz,
    const float *grid_spacings_xyz,
    int32_t grid_count,
    const float *points_xyz,
    int32_t point_count,
    float *out_distances
);

int32_t sdf_gradient_with_grids_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *grid_data,
    int32_t grid_data_len,
    const int32_t *grid_offsets,
    const int32_t *grid_dims_xyz,
    const float *grid_origins_xyz,
    const float *grid_spacings_xyz,
    int32_t grid_count,
    const float *points_xyz,
    int32_t point_count,
    float eps,
    float *out_normals_xyz
);

int32_t sdf_raymarch_with_grids_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *grid_data,
    int32_t grid_data_len,
    const int32_t *grid_offsets,
    const int32_t *grid_dims_xyz,
    const float *grid_origins_xyz,
    const float *grid_spacings_xyz,
    int32_t grid_count,
    const float *ray_origins_xyz,
    const float *ray_dirs_xyz,
    int32_t ray_count,
    float max_distance,
    float hit_epsilon,
    int32_t max_steps,
    float step_scale,
    int32_t *out_hits,
    float *out_distances,
    float *out_positions_xyz
);

int32_t sdf_soft_shadow_with_grids_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *grid_data,
    int32_t grid_data_len,
    const int32_t *grid_offsets,
    const int32_t *grid_dims_xyz,
    const float *grid_origins_xyz,
    const float *grid_spacings_xyz,
    int32_t grid_count,
    const float *ray_origins_xyz,
    const float *ray_dirs_xyz,
    int32_t ray_count,
    float min_t,
    float max_t,
    float sharpness_k,
    float hit_epsilon,
    int32_t max_steps,
    float *out_shadows
);

int32_t sdf_bake_grid_with_grids_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *grid_data,
    int32_t grid_data_len,
    const int32_t *grid_offsets,
    const int32_t *grid_dims_xyz,
    const float *grid_origins_xyz,
    const float *grid_spacings_xyz,
    int32_t grid_count,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    float *out_grid
);

/*
 * Watertight 6-tetrahedra isosurface extraction (CSG/Grid -> Indexed Triangle Mesh).
 *
 * Two-call safe C ABI:
 *   - Pass out_vertices_xyz=NULL and out_indices=NULL to query required counts
 *     into *out_vertex_count and *out_triangle_count (returns SDF_OK).
 *   - Otherwise fills buffers and returns SDF_OK if capacities suffice, or sets
 *     required counts and returns SDF_BUFFER_TOO_SMALL leaving buffers untouched.
 *   - out_normals_xyz (3 * max_vertices) is optional (may be NULL).
 */
int32_t sdf_extract_mesh_from_grid_f32(
    const float *grid,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    float iso_level,
    int32_t max_vertices,
    int32_t max_triangles,
    float *out_vertices_xyz,
    float *out_normals_xyz,
    int32_t *out_indices,
    int32_t *out_vertex_count,
    int32_t *out_triangle_count
);

int32_t sdf_extract_mesh_from_scene_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    float iso_level,
    int32_t max_vertices,
    int32_t max_triangles,
    float *out_vertices_xyz,
    float *out_normals_xyz,
    int32_t *out_indices,
    int32_t *out_vertex_count,
    int32_t *out_triangle_count
);

int32_t sdf_extract_mesh_from_scene_with_grids_f32(
    const int32_t *opcodes,
    const float *node_data,
    int32_t node_count,
    const float *grid_data,
    int32_t grid_data_len,
    const int32_t *grid_offsets,
    const int32_t *grid_dims_xyz,
    const float *grid_origins_xyz,
    const float *grid_spacings_xyz,
    int32_t grid_count,
    const int32_t dims[3],
    const float origin_xyz[3],
    const float spacing_xyz[3],
    float iso_level,
    int32_t max_vertices,
    int32_t max_triangles,
    float *out_vertices_xyz,
    float *out_normals_xyz,
    int32_t *out_indices,
    int32_t *out_vertex_count,
    int32_t *out_triangle_count
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif
