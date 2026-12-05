module sdf_c_api
  ! Flat C ABI wrappers: only c_int scalars, c_float scalars, and contiguous
  ! flat buffers cross bind(C). Rejected calls leave caller outputs untouched.
  use, intrinsic :: iso_c_binding, only: c_float, c_int, c_ptr, c_associated, c_f_pointer
  use, intrinsic :: iso_fortran_env, only: real32, int64
  use sdf_core
  implicit none

  integer(c_int), parameter :: MAX_BATCH_POINTS = 10000000_c_int
  integer(c_int), parameter :: MAX_MESH_ITEMS   = 20000000_c_int
  integer(int64), parameter :: MAX_GRID_ELEMS   = 64000000_int64

contains

  integer(c_int) function resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, &
      grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, grid_count, bank) result(status)
    type(c_ptr),           intent(in)  :: grid_data, grid_offsets, grid_dims_xyz
    type(c_ptr),           intent(in)  :: grid_origins_xyz, grid_spacings_xyz
    integer(c_int),        intent(in)  :: grid_data_len, grid_count
    type(sdf_grid_bank_t), intent(out) :: bank
    real(c_float),  pointer :: gd_p(:), org_p(:, :), spc_p(:, :)
    integer(c_int), pointer :: off_p(:), dim_p(:, :)

    bank = sdf_grid_bank_t()
    if (grid_count < 0_c_int .or. grid_count > 1024_c_int .or. grid_data_len < 0_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (grid_count == 0_c_int) then
      status = SDF_OK
      return
    end if
    if (int(grid_data_len, int64) > MAX_GRID_ELEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. (c_associated(grid_data) .and. c_associated(grid_offsets) .and. &
               c_associated(grid_dims_xyz) .and. c_associated(grid_origins_xyz) .and. &
               c_associated(grid_spacings_xyz))) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(grid_data, gd_p, [max(1, int(grid_data_len))])
    call c_f_pointer(grid_offsets, off_p, [int(grid_count)])
    call c_f_pointer(grid_dims_xyz, dim_p, [3, int(grid_count)])
    call c_f_pointer(grid_origins_xyz, org_p, [3, int(grid_count)])
    call c_f_pointer(grid_spacings_xyz, spc_p, [3, int(grid_count)])

    status = build_and_validate_grid_bank(gd_p, grid_data_len, off_p, dim_p, org_p, spc_p, grid_count, bank)
  end function resolve_c_grid_bank

  integer(c_int) function eval_scene_c_common(opcodes, node_data, node_count, &
      points_xyz, point_count, out_distances, bank) result(status)
    type(c_ptr),                     intent(in) :: opcodes, node_data, points_xyz, out_distances
    integer(c_int),                  intent(in) :: node_count, point_count
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    integer(c_int), pointer :: op_p(:)
    real(c_float),  pointer :: nd_p(:), pts_p(:), out_p(:)
    real(real32), allocatable :: dists(:)

    if (.not. (c_associated(opcodes) .and. c_associated(node_data) .and. &
               c_associated(points_xyz) .and. c_associated(out_distances))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES .or. &
        point_count < 1_c_int .or. point_count > MAX_BATCH_POINTS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    call c_f_pointer(points_xyz, pts_p, [3 * int(point_count)])
    call c_f_pointer(out_distances, out_p, [int(point_count)])

    allocate(dists(point_count))
    status = eval_scene_batch_f32(op_p, reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), &
      node_count, reshape(pts_p, [3, int(point_count)]), point_count, dists, bank)
    if (status == SDF_OK) out_p(1:point_count) = dists(1:point_count)
  end function eval_scene_c_common

  integer(c_int) function gradient_c_common(opcodes, node_data, node_count, &
      points_xyz, point_count, eps, out_normals_xyz, bank) result(status)
    type(c_ptr),                     intent(in) :: opcodes, node_data, points_xyz, out_normals_xyz
    integer(c_int),                  intent(in) :: node_count, point_count
    real(c_float),                   intent(in) :: eps
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    integer(c_int), pointer :: op_p(:)
    real(c_float),  pointer :: nd_p(:), pts_p(:), out_p(:)
    real(real32), allocatable :: nrms(:, :)

    if (.not. (c_associated(opcodes) .and. c_associated(node_data) .and. &
               c_associated(points_xyz) .and. c_associated(out_normals_xyz))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES .or. &
        point_count < 1_c_int .or. point_count > MAX_BATCH_POINTS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    call c_f_pointer(points_xyz, pts_p, [3 * int(point_count)])
    call c_f_pointer(out_normals_xyz, out_p, [3 * int(point_count)])

    allocate(nrms(3, point_count))
    status = gradient_batch_f32(op_p, reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), &
      node_count, reshape(pts_p, [3, int(point_count)]), point_count, eps, nrms, bank)
    if (status == SDF_OK) out_p(1:3 * int(point_count)) = reshape(nrms, [3 * int(point_count)])
  end function gradient_c_common

  integer(c_int) function raymarch_c_common(opcodes, node_data, node_count, &
      ray_origins_xyz, ray_dirs_xyz, ray_count, max_distance, hit_epsilon, max_steps, step_scale, &
      out_hits, out_distances, out_positions_xyz, bank) result(status)
    type(c_ptr),                     intent(in) :: opcodes, node_data, ray_origins_xyz, ray_dirs_xyz
    type(c_ptr),                     intent(in) :: out_hits, out_distances, out_positions_xyz
    integer(c_int),                  intent(in) :: node_count, ray_count, max_steps
    real(c_float),                   intent(in) :: max_distance, hit_epsilon, step_scale
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    integer(c_int), pointer :: op_p(:), hits_p(:)
    real(c_float),  pointer :: nd_p(:), orig_p(:), dir_p(:), dist_p(:), pos_p(:)
    integer(c_int), allocatable :: tmp_hits(:)
    real(real32),   allocatable :: tmp_dist(:), tmp_pos(:, :)
    logical :: w_hits, w_dist, w_pos

    w_hits = c_associated(out_hits)
    w_dist = c_associated(out_distances)
    w_pos  = c_associated(out_positions_xyz)
    if (.not. (c_associated(opcodes) .and. c_associated(node_data) .and. &
               c_associated(ray_origins_xyz) .and. c_associated(ray_dirs_xyz))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. (w_hits .or. w_dist .or. w_pos)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES .or. &
        ray_count < 1_c_int .or. ray_count > MAX_BATCH_POINTS) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    call c_f_pointer(ray_origins_xyz, orig_p, [3 * int(ray_count)])
    call c_f_pointer(ray_dirs_xyz, dir_p, [3 * int(ray_count)])

    allocate(tmp_hits(ray_count), tmp_dist(ray_count), tmp_pos(3, ray_count))
    status = raymarch_batch_f32(op_p, reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), &
      node_count, reshape(orig_p, [3, int(ray_count)]), reshape(dir_p, [3, int(ray_count)]), &
      ray_count, max_distance, hit_epsilon, max_steps, step_scale, &
      tmp_hits, tmp_dist, tmp_pos, w_hits, w_dist, w_pos, bank)

    if (status == SDF_OK) then
      if (w_hits) then
        call c_f_pointer(out_hits, hits_p, [int(ray_count)])
        hits_p(1:ray_count) = tmp_hits(1:ray_count)
      end if
      if (w_dist) then
        call c_f_pointer(out_distances, dist_p, [int(ray_count)])
        dist_p(1:ray_count) = tmp_dist(1:ray_count)
      end if
      if (w_pos) then
        call c_f_pointer(out_positions_xyz, pos_p, [3 * int(ray_count)])
        pos_p(1:3 * int(ray_count)) = reshape(tmp_pos, [3 * int(ray_count)])
      end if
    end if
  end function raymarch_c_common

  integer(c_int) function soft_shadow_c_common(opcodes, node_data, node_count, &
      ray_origins_xyz, ray_dirs_xyz, ray_count, min_t, max_t, sharpness_k, hit_epsilon, &
      max_steps, out_shadows, bank) result(status)
    type(c_ptr),                     intent(in) :: opcodes, node_data, ray_origins_xyz, ray_dirs_xyz, out_shadows
    integer(c_int),                  intent(in) :: node_count, ray_count, max_steps
    real(c_float),                   intent(in) :: min_t, max_t, sharpness_k, hit_epsilon
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    integer(c_int), pointer :: op_p(:)
    real(c_float),  pointer :: nd_p(:), orig_p(:), dir_p(:), out_p(:)
    real(real32), allocatable :: sh(:)

    if (.not. (c_associated(opcodes) .and. c_associated(node_data) .and. &
               c_associated(ray_origins_xyz) .and. c_associated(ray_dirs_xyz) .and. &
               c_associated(out_shadows))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES .or. &
        ray_count < 1_c_int .or. ray_count > MAX_BATCH_POINTS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    call c_f_pointer(ray_origins_xyz, orig_p, [3 * int(ray_count)])
    call c_f_pointer(ray_dirs_xyz, dir_p, [3 * int(ray_count)])
    call c_f_pointer(out_shadows, out_p, [int(ray_count)])

    allocate(sh(ray_count))
    status = soft_shadow_batch_f32(op_p, reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), &
      node_count, reshape(orig_p, [3, int(ray_count)]), reshape(dir_p, [3, int(ray_count)]), &
      ray_count, min_t, max_t, sharpness_k, hit_epsilon, max_steps, sh, bank)
    if (status == SDF_OK) out_p(1:ray_count) = sh(1:ray_count)
  end function soft_shadow_c_common

  integer(c_int) function bake_grid_c_common(opcodes, node_data, node_count, &
      dims, origin_xyz, spacing_xyz, out_grid, bank) result(status)
    type(c_ptr),                     intent(in) :: opcodes, node_data, dims, origin_xyz, spacing_xyz, out_grid
    integer(c_int),                  intent(in) :: node_count
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    integer(c_int), pointer :: op_p(:), dims_p(:)
    real(c_float),  pointer :: nd_p(:), org_p(:), spc_p(:), grid_p(:)
    integer(int64) :: total
    real(real32), allocatable :: tmp_grid(:)

    if (.not. (c_associated(opcodes) .and. c_associated(node_data) .and. &
               c_associated(dims) .and. c_associated(origin_xyz) .and. &
               c_associated(spacing_xyz) .and. c_associated(out_grid))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(dims, dims_p, [3])
    if (any(dims_p < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    total = int(dims_p(1), int64) * int(dims_p(2), int64) * int(dims_p(3), int64)
    if (total <= 0_int64 .or. total > MAX_GRID_ELEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    call c_f_pointer(origin_xyz, org_p, [3])
    call c_f_pointer(spacing_xyz, spc_p, [3])
    call c_f_pointer(out_grid, grid_p, [total])

    allocate(tmp_grid(total))
    status = bake_grid_f32(op_p, reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), &
      node_count, dims_p, org_p, spc_p, tmp_grid, bank)
    if (status == SDF_OK) grid_p(1:total) = tmp_grid(1:total)
  end function bake_grid_c_common

  integer(c_int) function extract_scene_c_common(opcodes, node_data, node_count, &
      dims, origin_xyz, spacing_xyz, iso_level, max_vertices, max_triangles, &
      out_vertices_xyz, out_normals_xyz, out_indices, out_vertex_count, out_triangle_count, bank) &
      result(status)
    type(c_ptr),                     intent(in) :: opcodes, node_data, dims, origin_xyz, spacing_xyz
    type(c_ptr),                     intent(in) :: out_vertices_xyz, out_normals_xyz, out_indices
    type(c_ptr),                     intent(in) :: out_vertex_count, out_triangle_count
    integer(c_int),                  intent(in) :: node_count, max_vertices, max_triangles
    real(c_float),                   intent(in) :: iso_level
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    integer(c_int), pointer :: op_p(:), dims_p(:), idx_p(:), nv_p(:), nt_p(:)
    real(c_float),  pointer :: nd_p(:), org_p(:), spc_p(:), v_p(:), n_p(:)
    real(real32),   allocatable :: tv(:, :), tn(:, :)
    integer(c_int), allocatable :: ti(:, :)
    integer(c_int) :: nv, nt
    logical :: w_v, w_n, w_i

    if (.not. (c_associated(opcodes) .and. c_associated(node_data) .and. &
               c_associated(dims) .and. c_associated(origin_xyz) .and. &
               c_associated(spacing_xyz) .and. c_associated(out_vertex_count) .and. &
               c_associated(out_triangle_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES .or. &
        max_vertices < 0_c_int .or. max_triangles < 0_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    w_v = c_associated(out_vertices_xyz)
    w_n = c_associated(out_normals_xyz)
    w_i = c_associated(out_indices)
    if (w_v .neqv. w_i) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (w_n .and. .not. w_v) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    call c_f_pointer(dims, dims_p, [3])
    call c_f_pointer(origin_xyz, org_p, [3])
    call c_f_pointer(spacing_xyz, spc_p, [3])
    call c_f_pointer(out_vertex_count, nv_p, [1])
    call c_f_pointer(out_triangle_count, nt_p, [1])

    allocate(tv(3, max(1_c_int, max_vertices)), tn(3, max(1_c_int, max_vertices)), &
             ti(3, max(1_c_int, max_triangles)))
    status = extract_mesh_from_scene_f32(op_p, &
      reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), node_count, &
      dims_p, org_p, spc_p, iso_level, max_vertices, max_triangles, &
      tv, tn, ti, w_v, w_n, w_i, nv, nt, bank)

    if (status == SDF_OK .or. status == SDF_BUFFER_TOO_SMALL) then
      nv_p(1) = nv
      nt_p(1) = nt
    end if
    if (status == SDF_OK) then
      if (w_v .and. nv > 0_c_int) then
        call c_f_pointer(out_vertices_xyz, v_p, [3 * int(nv)])
        v_p(1:3 * int(nv)) = reshape(tv(:, 1:nv), [3 * int(nv)])
      end if
      if (w_n .and. nv > 0_c_int) then
        call c_f_pointer(out_normals_xyz, n_p, [3 * int(nv)])
        n_p(1:3 * int(nv)) = reshape(tn(:, 1:nv), [3 * int(nv)])
      end if
      if (w_i .and. nt > 0_c_int) then
        call c_f_pointer(out_indices, idx_p, [3 * int(nt)])
        idx_p(1:3 * int(nt)) = reshape(ti(:, 1:nt), [3 * int(nt)])
      end if
    end if
  end function extract_scene_c_common

  ! ---- Public C-ABI symbols ----

  integer(c_int) function c_sdf_validate_scene_f32(opcodes, node_data, node_count) &
      result(status) bind(c, name="sdf_validate_scene_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data
    integer(c_int), value, intent(in) :: node_count
    integer(c_int), pointer :: op_p(:)
    real(c_float),  pointer :: nd_p(:)
    type(sdf_prepared_node_t), allocatable :: compiled(:)

    if (.not. c_associated(opcodes) .or. .not. c_associated(node_data)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(opcodes, op_p, [int(node_count)])
    call c_f_pointer(node_data, nd_p, [int(SDF_NODE_STRIDE) * int(node_count)])
    allocate(compiled(node_count))
    call validate_and_prepare_scene(op_p, &
      reshape(nd_p, [int(SDF_NODE_STRIDE), int(node_count)]), node_count, compiled, status)
  end function c_sdf_validate_scene_f32

  integer(c_int) function c_sdf_eval_primitive_batch_f32(prim_id, node_16, points_xyz, &
      point_count, out_distances) result(status) bind(c, name="sdf_eval_primitive_batch_f32")
    integer(c_int), value, intent(in) :: prim_id, point_count
    type(c_ptr),    value, intent(in) :: node_16, points_xyz, out_distances
    real(c_float), pointer :: n_p(:), pts_p(:), out_p(:)
    real(real32), allocatable :: dists(:)

    if (.not. (c_associated(node_16) .and. c_associated(points_xyz) .and. c_associated(out_distances))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (point_count < 1_c_int .or. point_count > MAX_BATCH_POINTS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(node_16, n_p, [int(SDF_NODE_STRIDE)])
    call c_f_pointer(points_xyz, pts_p, [3 * int(point_count)])
    call c_f_pointer(out_distances, out_p, [int(point_count)])

    allocate(dists(point_count))
    status = eval_primitive_node_raw(prim_id, n_p, reshape(pts_p, [3, int(point_count)]), point_count, dists)
    if (status == SDF_OK) out_p(1:point_count) = dists(1:point_count)
  end function c_sdf_eval_primitive_batch_f32

  integer(c_int) function c_sdf_eval_scene_batch_f32(opcodes, node_data, node_count, &
      points_xyz, point_count, out_distances) result(status) bind(c, name="sdf_eval_scene_batch_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, points_xyz, out_distances
    integer(c_int), value, intent(in) :: node_count, point_count
    status = eval_scene_c_common(opcodes, node_data, node_count, points_xyz, point_count, out_distances)
  end function c_sdf_eval_scene_batch_f32

  integer(c_int) function c_sdf_gradient_batch_f32(opcodes, node_data, node_count, &
      points_xyz, point_count, eps, out_normals_xyz) result(status) bind(c, name="sdf_gradient_batch_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, points_xyz, out_normals_xyz
    integer(c_int), value, intent(in) :: node_count, point_count
    real(c_float),  value, intent(in) :: eps
    status = gradient_c_common(opcodes, node_data, node_count, points_xyz, point_count, eps, out_normals_xyz)
  end function c_sdf_gradient_batch_f32

  integer(c_int) function c_sdf_raymarch_batch_f32(opcodes, node_data, node_count, &
      ray_origins_xyz, ray_dirs_xyz, ray_count, max_distance, hit_epsilon, max_steps, step_scale, &
      out_hits, out_distances, out_positions_xyz) result(status) bind(c, name="sdf_raymarch_batch_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, ray_origins_xyz, ray_dirs_xyz
    integer(c_int), value, intent(in) :: node_count, ray_count, max_steps
    real(c_float),  value, intent(in) :: max_distance, hit_epsilon, step_scale
    type(c_ptr),    value, intent(in) :: out_hits, out_distances, out_positions_xyz
    status = raymarch_c_common(opcodes, node_data, node_count, ray_origins_xyz, ray_dirs_xyz, &
      ray_count, max_distance, hit_epsilon, max_steps, step_scale, out_hits, out_distances, out_positions_xyz)
  end function c_sdf_raymarch_batch_f32

  integer(c_int) function c_sdf_soft_shadow_batch_f32(opcodes, node_data, node_count, &
      ray_origins_xyz, ray_dirs_xyz, ray_count, min_t, max_t, sharpness_k, hit_epsilon, &
      max_steps, out_shadows) result(status) bind(c, name="sdf_soft_shadow_batch_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, ray_origins_xyz, ray_dirs_xyz, out_shadows
    integer(c_int), value, intent(in) :: node_count, ray_count, max_steps
    real(c_float),  value, intent(in) :: min_t, max_t, sharpness_k, hit_epsilon
    status = soft_shadow_c_common(opcodes, node_data, node_count, ray_origins_xyz, ray_dirs_xyz, &
      ray_count, min_t, max_t, sharpness_k, hit_epsilon, max_steps, out_shadows)
  end function c_sdf_soft_shadow_batch_f32

  integer(c_int) function c_sdf_bake_grid_f32(opcodes, node_data, node_count, &
      dims, origin_xyz, spacing_xyz, out_grid) result(status) bind(c, name="sdf_bake_grid_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, dims, origin_xyz, spacing_xyz, out_grid
    integer(c_int), value, intent(in) :: node_count
    status = bake_grid_c_common(opcodes, node_data, node_count, dims, origin_xyz, spacing_xyz, out_grid)
  end function c_sdf_bake_grid_f32

  integer(c_int) function c_sdf_sample_grid_batch_f32(grid, dims, origin_xyz, spacing_xyz, &
      points_xyz, point_count, out_distances, out_gradients_xyz) result(status) bind(c, name="sdf_sample_grid_batch_f32")
    type(c_ptr),    value, intent(in) :: grid, dims, origin_xyz, spacing_xyz, points_xyz
    integer(c_int), value, intent(in) :: point_count
    type(c_ptr),    value, intent(in) :: out_distances, out_gradients_xyz
    integer(c_int), pointer :: dims_p(:)
    real(c_float),  pointer :: grid_p(:), org_p(:), spc_p(:), pts_p(:), out_d_p(:), out_g_p(:)
    integer(int64) :: total
    logical :: w_grad
    real(real32), allocatable :: tmp_d(:), tmp_g(:, :)

    if (.not. (c_associated(grid) .and. c_associated(dims) .and. c_associated(origin_xyz) .and. &
               c_associated(spacing_xyz) .and. c_associated(points_xyz) .and. c_associated(out_distances))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (point_count < 1_c_int .or. point_count > MAX_BATCH_POINTS) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(dims, dims_p, [3])
    if (any(dims_p < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    total = int(dims_p(1), int64) * int(dims_p(2), int64) * int(dims_p(3), int64)
    if (total <= 0_int64 .or. total > MAX_GRID_ELEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    w_grad = c_associated(out_gradients_xyz)
    call c_f_pointer(grid, grid_p, [total])
    call c_f_pointer(origin_xyz, org_p, [3])
    call c_f_pointer(spacing_xyz, spc_p, [3])
    call c_f_pointer(points_xyz, pts_p, [3 * int(point_count)])
    call c_f_pointer(out_distances, out_d_p, [int(point_count)])

    allocate(tmp_d(point_count), tmp_g(3, point_count))
    status = sample_grid_batch_f32(grid_p, dims_p, org_p, spc_p, &
      reshape(pts_p, [3, int(point_count)]), point_count, tmp_d, tmp_g, w_grad)

    if (status == SDF_OK) then
      out_d_p(1:point_count) = tmp_d(1:point_count)
      if (w_grad) then
        call c_f_pointer(out_gradients_xyz, out_g_p, [3 * int(point_count)])
        out_g_p(1:3 * int(point_count)) = reshape(tmp_g, [3 * int(point_count)])
      end if
    end if
  end function c_sdf_sample_grid_batch_f32

  ! ---- Stage 2 Public C-ABI symbols ----

  integer(c_int) function c_sdf_compute_mesh_bounds_f32(vertices_xyz, vertex_count, dims, &
      pad_fraction, out_origin_xyz, out_spacing_xyz) result(status) bind(c, name="sdf_compute_mesh_bounds_f32")
    type(c_ptr),    value, intent(in) :: vertices_xyz, dims, out_origin_xyz, out_spacing_xyz
    integer(c_int), value, intent(in) :: vertex_count
    real(c_float),  value, intent(in) :: pad_fraction
    real(c_float),  pointer :: v_p(:), org_p(:), spc_p(:)
    integer(c_int), pointer :: d_p(:)
    real(real32) :: org(3), spc(3)

    if (.not. (c_associated(vertices_xyz) .and. c_associated(dims) .and. &
               c_associated(out_origin_xyz) .and. c_associated(out_spacing_xyz))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (vertex_count < 1_c_int .or. vertex_count > MAX_MESH_ITEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(vertices_xyz, v_p, [3 * int(vertex_count)])
    call c_f_pointer(dims, d_p, [3])
    call c_f_pointer(out_origin_xyz, org_p, [3])
    call c_f_pointer(out_spacing_xyz, spc_p, [3])

    status = compute_mesh_bounds_f32(reshape(v_p, [3, int(vertex_count)]), vertex_count, &
      d_p, pad_fraction, org, spc)
    if (status == SDF_OK) then
      org_p(1:3) = org
      spc_p(1:3) = spc
    end if
  end function c_sdf_compute_mesh_bounds_f32

  integer(c_int) function c_sdf_voxelize_mesh_f32(vertices_xyz, vertex_count, indices, &
      triangle_count, dims, origin_xyz, spacing_xyz, padding_cells, fast_sweep_iters, out_grid) &
      result(status) bind(c, name="sdf_voxelize_mesh_f32")
    type(c_ptr),    value, intent(in) :: vertices_xyz, indices, dims, origin_xyz, spacing_xyz, out_grid
    integer(c_int), value, intent(in) :: vertex_count, triangle_count, padding_cells, fast_sweep_iters
    real(c_float),  pointer :: v_p(:), org_p(:), spc_p(:), g_p(:)
    integer(c_int), pointer :: i_p(:), d_p(:)
    integer(int64) :: total
    real(real32), allocatable :: tmp_grid(:)

    if (.not. (c_associated(vertices_xyz) .and. c_associated(indices) .and. &
               c_associated(dims) .and. c_associated(origin_xyz) .and. &
               c_associated(spacing_xyz) .and. c_associated(out_grid))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (vertex_count < 3_c_int .or. vertex_count > MAX_MESH_ITEMS .or. &
        triangle_count < 1_c_int .or. triangle_count > MAX_MESH_ITEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_f_pointer(dims, d_p, [3])
    if (any(d_p < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    total = int(d_p(1), int64) * int(d_p(2), int64) * int(d_p(3), int64)
    if (total <= 0_int64 .or. total > MAX_GRID_ELEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(vertices_xyz, v_p, [3 * int(vertex_count)])
    call c_f_pointer(indices, i_p, [3 * int(triangle_count)])
    call c_f_pointer(origin_xyz, org_p, [3])
    call c_f_pointer(spacing_xyz, spc_p, [3])
    call c_f_pointer(out_grid, g_p, [total])

    allocate(tmp_grid(total))
    status = voxelize_mesh_f32(reshape(v_p, [3, int(vertex_count)]), vertex_count, &
      reshape(i_p, [3, int(triangle_count)]), triangle_count, d_p, org_p, spc_p, &
      padding_cells, fast_sweep_iters, tmp_grid)
    if (status == SDF_OK) g_p(1:total) = tmp_grid(1:total)
  end function c_sdf_voxelize_mesh_f32

  integer(c_int) function c_sdf_eval_scene_with_grids_f32(opcodes, node_data, node_count, &
      grid_data, grid_data_len, grid_offsets, grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, &
      grid_count, points_xyz, point_count, out_distances) &
      result(status) bind(c, name="sdf_eval_scene_with_grids_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, grid_data, grid_offsets
    type(c_ptr),    value, intent(in) :: grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz
    type(c_ptr),    value, intent(in) :: points_xyz, out_distances
    integer(c_int), value, intent(in) :: node_count, grid_data_len, grid_count, point_count
    type(sdf_grid_bank_t) :: bank

    status = resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, grid_dims_xyz, &
      grid_origins_xyz, grid_spacings_xyz, grid_count, bank)
    if (status /= SDF_OK) return
    status = eval_scene_c_common(opcodes, node_data, node_count, points_xyz, point_count, out_distances, bank)
  end function c_sdf_eval_scene_with_grids_f32

  integer(c_int) function c_sdf_gradient_with_grids_f32(opcodes, node_data, node_count, &
      grid_data, grid_data_len, grid_offsets, grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, &
      grid_count, points_xyz, point_count, eps, out_normals_xyz) &
      result(status) bind(c, name="sdf_gradient_with_grids_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, grid_data, grid_offsets
    type(c_ptr),    value, intent(in) :: grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz
    type(c_ptr),    value, intent(in) :: points_xyz, out_normals_xyz
    integer(c_int), value, intent(in) :: node_count, grid_data_len, grid_count, point_count
    real(c_float),  value, intent(in) :: eps
    type(sdf_grid_bank_t) :: bank

    status = resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, grid_dims_xyz, &
      grid_origins_xyz, grid_spacings_xyz, grid_count, bank)
    if (status /= SDF_OK) return
    status = gradient_c_common(opcodes, node_data, node_count, points_xyz, point_count, eps, out_normals_xyz, bank)
  end function c_sdf_gradient_with_grids_f32

  integer(c_int) function c_sdf_raymarch_with_grids_f32(opcodes, node_data, node_count, &
      grid_data, grid_data_len, grid_offsets, grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, &
      grid_count, ray_origins_xyz, ray_dirs_xyz, ray_count, max_distance, hit_epsilon, max_steps, &
      step_scale, out_hits, out_distances, out_positions_xyz) &
      result(status) bind(c, name="sdf_raymarch_with_grids_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, grid_data, grid_offsets
    type(c_ptr),    value, intent(in) :: grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz
    type(c_ptr),    value, intent(in) :: ray_origins_xyz, ray_dirs_xyz
    type(c_ptr),    value, intent(in) :: out_hits, out_distances, out_positions_xyz
    integer(c_int), value, intent(in) :: node_count, grid_data_len, grid_count, ray_count, max_steps
    real(c_float),  value, intent(in) :: max_distance, hit_epsilon, step_scale
    type(sdf_grid_bank_t) :: bank

    status = resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, grid_dims_xyz, &
      grid_origins_xyz, grid_spacings_xyz, grid_count, bank)
    if (status /= SDF_OK) return
    status = raymarch_c_common(opcodes, node_data, node_count, ray_origins_xyz, ray_dirs_xyz, &
      ray_count, max_distance, hit_epsilon, max_steps, step_scale, out_hits, out_distances, out_positions_xyz, bank)
  end function c_sdf_raymarch_with_grids_f32

  integer(c_int) function c_sdf_soft_shadow_with_grids_f32(opcodes, node_data, node_count, &
      grid_data, grid_data_len, grid_offsets, grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, &
      grid_count, ray_origins_xyz, ray_dirs_xyz, ray_count, min_t, max_t, sharpness_k, hit_epsilon, &
      max_steps, out_shadows) result(status) bind(c, name="sdf_soft_shadow_with_grids_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, grid_data, grid_offsets
    type(c_ptr),    value, intent(in) :: grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz
    type(c_ptr),    value, intent(in) :: ray_origins_xyz, ray_dirs_xyz, out_shadows
    integer(c_int), value, intent(in) :: node_count, grid_data_len, grid_count, ray_count, max_steps
    real(c_float),  value, intent(in) :: min_t, max_t, sharpness_k, hit_epsilon
    type(sdf_grid_bank_t) :: bank

    status = resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, grid_dims_xyz, &
      grid_origins_xyz, grid_spacings_xyz, grid_count, bank)
    if (status /= SDF_OK) return
    status = soft_shadow_c_common(opcodes, node_data, node_count, ray_origins_xyz, ray_dirs_xyz, &
      ray_count, min_t, max_t, sharpness_k, hit_epsilon, max_steps, out_shadows, bank)
  end function c_sdf_soft_shadow_with_grids_f32

  integer(c_int) function c_sdf_bake_grid_with_grids_f32(opcodes, node_data, node_count, &
      grid_data, grid_data_len, grid_offsets, grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, &
      grid_count, dims, origin_xyz, spacing_xyz, out_grid) &
      result(status) bind(c, name="sdf_bake_grid_with_grids_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, grid_data, grid_offsets
    type(c_ptr),    value, intent(in) :: grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz
    type(c_ptr),    value, intent(in) :: dims, origin_xyz, spacing_xyz, out_grid
    integer(c_int), value, intent(in) :: node_count, grid_data_len, grid_count
    type(sdf_grid_bank_t) :: bank

    status = resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, grid_dims_xyz, &
      grid_origins_xyz, grid_spacings_xyz, grid_count, bank)
    if (status /= SDF_OK) return
    status = bake_grid_c_common(opcodes, node_data, node_count, dims, origin_xyz, spacing_xyz, out_grid, bank)
  end function c_sdf_bake_grid_with_grids_f32

  integer(c_int) function c_sdf_extract_mesh_from_grid_f32(grid, dims, origin_xyz, spacing_xyz, &
      iso_level, max_vertices, max_triangles, out_vertices_xyz, out_normals_xyz, out_indices, &
      out_vertex_count, out_triangle_count) result(status) bind(c, name="sdf_extract_mesh_from_grid_f32")
    type(c_ptr),    value, intent(in) :: grid, dims, origin_xyz, spacing_xyz
    real(c_float),  value, intent(in) :: iso_level
    integer(c_int), value, intent(in) :: max_vertices, max_triangles
    type(c_ptr),    value, intent(in) :: out_vertices_xyz, out_normals_xyz, out_indices
    type(c_ptr),    value, intent(in) :: out_vertex_count, out_triangle_count
    integer(c_int), pointer :: dims_p(:), idx_p(:), nv_p(:), nt_p(:)
    real(c_float),  pointer :: grid_p(:), org_p(:), spc_p(:), v_p(:), n_p(:)
    integer(int64) :: total
    real(real32),   allocatable :: tv(:, :), tn(:, :)
    integer(c_int), allocatable :: ti(:, :)
    integer(c_int) :: nv, nt
    logical :: w_v, w_n, w_i

    if (.not. (c_associated(grid) .and. c_associated(dims) .and. c_associated(origin_xyz) .and. &
               c_associated(spacing_xyz) .and. c_associated(out_vertex_count) .and. &
               c_associated(out_triangle_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (max_vertices < 0_c_int .or. max_triangles < 0_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    w_v = c_associated(out_vertices_xyz)
    w_n = c_associated(out_normals_xyz)
    w_i = c_associated(out_indices)
    if (w_v .neqv. w_i) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (w_n .and. .not. w_v) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(dims, dims_p, [3])
    if (any(dims_p < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    total = int(dims_p(1), int64) * int(dims_p(2), int64) * int(dims_p(3), int64)
    if (total <= 0_int64 .or. total > MAX_GRID_ELEMS) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call c_f_pointer(grid, grid_p, [total])
    call c_f_pointer(origin_xyz, org_p, [3])
    call c_f_pointer(spacing_xyz, spc_p, [3])
    call c_f_pointer(out_vertex_count, nv_p, [1])
    call c_f_pointer(out_triangle_count, nt_p, [1])

    allocate(tv(3, max(1_c_int, max_vertices)), tn(3, max(1_c_int, max_vertices)), &
             ti(3, max(1_c_int, max_triangles)))
    status = extract_mesh_from_grid_f32(grid_p, dims_p, org_p, spc_p, iso_level, &
      max_vertices, max_triangles, tv, tn, ti, w_v, w_n, w_i, nv, nt)

    if (status == SDF_OK .or. status == SDF_BUFFER_TOO_SMALL) then
      nv_p(1) = nv
      nt_p(1) = nt
    end if
    if (status == SDF_OK) then
      if (w_v .and. nv > 0_c_int) then
        call c_f_pointer(out_vertices_xyz, v_p, [3 * int(nv)])
        v_p(1:3 * int(nv)) = reshape(tv(:, 1:nv), [3 * int(nv)])
      end if
      if (w_n .and. nv > 0_c_int) then
        call c_f_pointer(out_normals_xyz, n_p, [3 * int(nv)])
        n_p(1:3 * int(nv)) = reshape(tn(:, 1:nv), [3 * int(nv)])
      end if
      if (w_i .and. nt > 0_c_int) then
        call c_f_pointer(out_indices, idx_p, [3 * int(nt)])
        idx_p(1:3 * int(nt)) = reshape(ti(:, 1:nt), [3 * int(nt)])
      end if
    end if
  end function c_sdf_extract_mesh_from_grid_f32

  integer(c_int) function c_sdf_extract_mesh_from_scene_f32(opcodes, node_data, node_count, &
      dims, origin_xyz, spacing_xyz, iso_level, max_vertices, max_triangles, &
      out_vertices_xyz, out_normals_xyz, out_indices, out_vertex_count, out_triangle_count) &
      result(status) bind(c, name="sdf_extract_mesh_from_scene_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, dims, origin_xyz, spacing_xyz
    real(c_float),  value, intent(in) :: iso_level
    integer(c_int), value, intent(in) :: node_count, max_vertices, max_triangles
    type(c_ptr),    value, intent(in) :: out_vertices_xyz, out_normals_xyz, out_indices
    type(c_ptr),    value, intent(in) :: out_vertex_count, out_triangle_count
    status = extract_scene_c_common(opcodes, node_data, node_count, dims, origin_xyz, spacing_xyz, &
      iso_level, max_vertices, max_triangles, out_vertices_xyz, out_normals_xyz, out_indices, &
      out_vertex_count, out_triangle_count)
  end function c_sdf_extract_mesh_from_scene_f32

  integer(c_int) function c_sdf_extract_mesh_from_scene_with_grids_f32(opcodes, node_data, node_count, &
      grid_data, grid_data_len, grid_offsets, grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz, &
      grid_count, dims, origin_xyz, spacing_xyz, iso_level, max_vertices, max_triangles, &
      out_vertices_xyz, out_normals_xyz, out_indices, out_vertex_count, out_triangle_count) &
      result(status) bind(c, name="sdf_extract_mesh_from_scene_with_grids_f32")
    type(c_ptr),    value, intent(in) :: opcodes, node_data, grid_data, grid_offsets
    type(c_ptr),    value, intent(in) :: grid_dims_xyz, grid_origins_xyz, grid_spacings_xyz
    type(c_ptr),    value, intent(in) :: dims, origin_xyz, spacing_xyz
    real(c_float),  value, intent(in) :: iso_level
    integer(c_int), value, intent(in) :: node_count, grid_data_len, grid_count, max_vertices, max_triangles
    type(c_ptr),    value, intent(in) :: out_vertices_xyz, out_normals_xyz, out_indices
    type(c_ptr),    value, intent(in) :: out_vertex_count, out_triangle_count
    type(sdf_grid_bank_t) :: bank

    status = resolve_c_grid_bank(grid_data, grid_data_len, grid_offsets, grid_dims_xyz, &
      grid_origins_xyz, grid_spacings_xyz, grid_count, bank)
    if (status /= SDF_OK) return
    status = extract_scene_c_common(opcodes, node_data, node_count, dims, origin_xyz, spacing_xyz, &
      iso_level, max_vertices, max_triangles, out_vertices_xyz, out_normals_xyz, out_indices, &
      out_vertex_count, out_triangle_count, bank)
  end function c_sdf_extract_mesh_from_scene_with_grids_f32

end module sdf_c_api
