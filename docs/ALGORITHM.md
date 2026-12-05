# SDF core algorithm contract

## 1. Analytic primitives & rigid transforms

Every primitive node carries a 16-float descriptor `node_16`:
- `node_16(1:3)`: world-space origin `(tx, ty, tz)`.
- `node_16(4:7)`: local-to-world rotation quaternion `(w, x, y, z)` matching
  `fabrik-fortran`'s `(w, x, y, z)` convention. Non-zero finite quaternions are
  normalized internally; zero-norm quaternions return `SDF_INVALID_CSG`.
- `node_16(8:16)`: primitive/operator parameters `p(1:9)`.

To evaluate a world point `p_world` in local coordinates without distorting
Euclidean metric distances, we compute:

```
d       = p_world - tx
p_local = d - 2*w*(u x d) + 2*(u x (u x d))
```

All 9 analytic primitives (`SPHERE`, `BOX`, `ROUND_BOX`, `CAPSULE`, `CYLINDER`,
`TORUS`, `CONE`, `PLANE`, `OCTAHEDRON`) compute exact signed Euclidean distances
in local coordinates. `SDF_PRIM_GRID` samples a 0-based `grid_index` from the
grid bank using clamped trilinear interpolation inside the grid AABB and
`sqrt(d_box^2 + max(val_clamped, 0)^2)` outside, preserving a conservative
lower bound on true surface distance during sphere tracing.

## 2. Reverse-Polish CSG evaluation & validation

Scenes are flat postfix instruction lists validated upfront by
`validate_and_prepare_scene`:
- Non-finite scalars (`NaN`, `Inf`), invalid counts (`< 1` or `> SDF_MAX_NODES`),
  zero-norm quaternions/normals, out-of-range grid indices, or invalid
  parameters fail before evaluating any query point and leave caller outputs
  untouched.
- Stack depth must stay within `[1, SDF_MAX_STACK]` at every node and equal `1`
  at the end of the program.

## 3. Normals, Hart sphere tracing & soft shadows

- **Surface normals**: 4-point regular tetrahedron finite difference with step
  `eps > 0`, falling back to `(0, 1, 0)` on zero gradients.
- **Sphere tracing**: marches along unit rays by `d * step_scale` until
  `d <= hit_epsilon` or `t >= max_distance` / `max_steps`.
- **Soft shadows**: tracks `min(sharpness_k * d / t)` over `[min_t, max_t]`.

## 4. Mesh -> Cartesian SDF Grid (`sdf_mesh_voxelize`)

1. **Narrowband seeding**: iterates each triangle over its dilated grid AABB
   (`padding_cells >= 1`) and evaluates exact 7-region Voronoi closest
   point-to-triangle squared distance (`point_triangle_dist_sq`).
2. **Winding-independent sign classification**: constructs 2D-projected CSR
   spatial-hash bins across all three coordinate axes (`+X`, `+Y`, `+Z`),
   casts slightly jittered axis-aligned lines (`1.37e-3`, `2.91e-3` cell
   offset), sorts intersection coordinates, and takes majority parity vote
   (`votes >= 2`) clamped cleanly to the mesh AABB.
3. **Eikonal propagation**: runs Zhao (2005, <https://doi.org/10.1090/S0025-5718-04-01678-3>)
   8-sweep Gauss-Seidel anisotropic Godunov quadratic updates on unseeded
   voxels while holding narrowband seeds fixed, preserving interior/exterior
   sign.

## 5. CSG / Grid -> Watertight Triangle Mesh (`sdf_mesh_extract`)

Extracts indexed, manifold, crack-free triangle meshes via Kuhn 6-tetrahedra
cell decomposition (Doi & Koide 1991; cf. Treece, Prager & Gee 1999,
<https://doi.org/10.1016/S0097-8493(99)00076-X>):
- Every grid node carries 7 canonical forward edge slots (`dx + 2*dy + 4*dz`
  in `1..7`), guaranteeing shared edge vertices across adjacent tetrahedra and
  cubes.
- Per-node iso-tiebreaking avoids collapsed zero-length edges when grid values
  equal `iso_level`.
- Even permutations of the 16 tetrahedral sign masks orient all triangles CCW
  outward cleanly, with trilinear gradient normals at each vertex.
