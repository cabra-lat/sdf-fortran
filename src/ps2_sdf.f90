!! Hardware-accelerated Fortran interface over PS2 COP2 (VU0 4-wide SIMD)
!! and -Ofast SDF raymarching kernels, validated upfront via `sdf_core`.
module ps2_sdf
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: real32
  use sdf_core
  use ps2_sdf_types
  implicit none
  private

  type(sdf_prepared_node_t), save :: s_compiled(PS2_SDF_MAX_NODES)

  interface
    subroutine c_ps2_sdf_bind_lut(grid_f32, dims3, origin3, spacing3) &
        bind(C, name="ps2_sdf_bind_lut_c")
      import :: c_int32_t, c_float
      real(c_float),      intent(in) :: grid_f32(*), origin3(*), spacing3(*)
      integer(c_int32_t), intent(in) :: dims3(*)
    end subroutine c_ps2_sdf_bind_lut

    subroutine c_ps2_sdf_eval4(px4, py4, pz4, nodes, node_count, out_d4) &
        bind(C, name="ps2_sdf_eval4_c")
      import :: c_int32_t, c_float, ps2_sdf_node_c
      real(c_float),        intent(in)  :: px4(*), py4(*), pz4(*)
      type(ps2_sdf_node_c), intent(in)  :: nodes(*)
      integer(c_int32_t),   value       :: node_count
      real(c_float),        intent(out) :: out_d4(*)
    end subroutine c_ps2_sdf_eval4

    subroutine c_ps2_sdf_eval_batch(points_xyz, count, nodes, node_count, out_distances) &
        bind(C, name="ps2_sdf_eval_batch_c")
      import :: c_int32_t, c_float, ps2_sdf_node_c
      real(c_float),        intent(in)  :: points_xyz(*)
      integer(c_int32_t),   value       :: count, node_count
      type(ps2_sdf_node_c), intent(in)  :: nodes(*)
      real(c_float),        intent(out) :: out_distances(*)
    end subroutine c_ps2_sdf_eval_batch

    subroutine c_ps2_sdf_render_impostor(w, h, ro3, dir_c3, rgt_c3, upv_c3, tan_box, ldir3, &
        nodes, node_count, hero_c3, hero_r, out_rgba) bind(C, name="ps2_sdf_render_impostor_c")
      import :: c_int32_t, c_float, ps2_sdf_node_c
      integer(c_int32_t),   value       :: w, h, node_count
      real(c_float),        intent(in)  :: ro3(*), dir_c3(*), rgt_c3(*), upv_c3(*), ldir3(*), hero_c3(*)
      real(c_float),        value       :: tan_box, hero_r
      type(ps2_sdf_node_c), intent(in)  :: nodes(*)
      integer(c_int32_t),   intent(out) :: out_rgba(*)
    end subroutine c_ps2_sdf_render_impostor

    subroutine c_ps2_sdf_render_orb(w, h, ro3, dir_c3, rgt_c3, upv_c3, tan_box, orb_c3, &
        orb_r, ldir3, out_rgba) bind(C, name="ps2_sdf_render_orb_c")
      import :: c_int32_t, c_float
      integer(c_int32_t), value       :: w, h
      real(c_float),      intent(in)  :: ro3(*), dir_c3(*), rgt_c3(*), upv_c3(*), orb_c3(*), ldir3(*)
      real(c_float),      value       :: tan_box, orb_r
      integer(c_int32_t), intent(out) :: out_rgba(*)
    end subroutine c_ps2_sdf_render_orb

    subroutine c_ps2_sdf_extract_mesh(nodes, node_count, center3, half_extent, grid_n, &
        max_verts, max_tris, out_pos, out_nrm, out_mat, out_tris, out_nv, out_nt) &
        bind(C, name="ps2_sdf_extract_mesh_c")
      import :: c_int32_t, c_float, ps2_sdf_node_c
      type(ps2_sdf_node_c), intent(in)  :: nodes(*)
      integer(c_int32_t),   value       :: node_count, grid_n, max_verts, max_tris
      real(c_float),        intent(in)  :: center3(*)
      real(c_float),        value       :: half_extent
      real(c_float),        intent(out) :: out_pos(*), out_nrm(*), out_mat(*)
      integer(c_int32_t),   intent(out) :: out_tris(*), out_nv, out_nt
    end subroutine c_ps2_sdf_extract_mesh
  end interface

  public :: PS2_SDF_MAX_NODES, ps2_sdf_node_c, ps2_sdf_scene_t
  public :: ps2_sdf_bind_lut, ps2_sdf_prepare, ps2_sdf_eval4, ps2_sdf_eval_batch
  public :: ps2_sdf_render_impostor, ps2_sdf_render_orb, ps2_sdf_extract_mesh

contains

  subroutine ps2_sdf_bind_lut(grid, dims, origin, spacing, status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(real32),   intent(in)  :: grid(:), origin(3), spacing(3)
    integer(c_int), intent(in)  :: dims(3)
    integer(c_int), intent(out) :: status
    integer(c_int32_t) :: d3(3)
    integer :: ntot

    if (any(dims < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    ntot = int(dims(1)) * int(dims(2)) * int(dims(3))
    if (ntot < 8 .or. ntot > 4096 .or. size(grid) < ntot) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (any(spacing <= 0.0_real32) .or. &
        .not. (all(ieee_is_finite(origin)) .and. all(ieee_is_finite(spacing)) .and. &
               all(ieee_is_finite(grid(1:ntot))))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    d3 = int(dims, c_int32_t)
    call c_ps2_sdf_bind_lut(grid(1:ntot), d3, origin, spacing)
    status = SDF_OK
  end subroutine ps2_sdf_bind_lut

  subroutine ps2_sdf_prepare(opcodes, raw_data, node_mats, node_count, scene, status, bank)
    integer(c_int),                  intent(in)  :: opcodes(:), node_count
    real(real32),                    intent(in)  :: raw_data(:, :), node_mats(:)
    type(ps2_sdf_scene_t),           intent(out) :: scene
    integer(c_int),                  intent(out) :: status
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    real(real32) :: w, x, y, z
    integer :: i

    if (node_count < 1_c_int .or. node_count > PS2_SDF_MAX_NODES .or. &
        size(node_mats) < node_count) then
      status = SDF_INVALID_ARGUMENT
      return
    end if

    call validate_and_prepare_scene(opcodes, raw_data, node_count, s_compiled, status, bank)
    if (status /= SDF_OK) return

    scene%node_count = int(node_count, c_int32_t)
    do i = 1, node_count
      scene%nodes(i)%opcode = int(s_compiled(i)%opcode, c_int32_t)
      scene%nodes(i)%mat_id = real(node_mats(i), c_float)
      scene%nodes(i)%is_id  = merge(1_c_int32_t, 0_c_int32_t, s_compiled(i)%is_identity_rot)
      scene%nodes(i)%pad0   = 0_c_int32_t
      scene%nodes(i)%pos(1:3) = s_compiled(i)%pos
      scene%nodes(i)%pos(4)   = 0.0_c_float
      scene%nodes(i)%params(1:9) = s_compiled(i)%params
      scene%nodes(i)%params(10)  = 0.0_c_float
      if (s_compiled(i)%opcode >= SDF_OP_SMOOTH_UNION .and. &
          s_compiled(i)%opcode <= SDF_OP_SMOOTH_SUBTRACT .and. &
          s_compiled(i)%params(1) > 1.0e-12_real32) then
        scene%nodes(i)%inv_k = 1.0_c_float / s_compiled(i)%params(1)
      else
        scene%nodes(i)%inv_k = 0.0_c_float
      end if

      if (s_compiled(i)%is_identity_rot) then
        scene%nodes(i)%inv_r0 = [1.0_c_float, 0.0_c_float, 0.0_c_float, 0.0_c_float]
        scene%nodes(i)%inv_r1 = [0.0_c_float, 1.0_c_float, 0.0_c_float, 0.0_c_float]
        scene%nodes(i)%inv_r2 = [0.0_c_float, 0.0_c_float, 1.0_c_float, 0.0_c_float]
      else
        w = s_compiled(i)%quat(1)
        x = s_compiled(i)%quat(2)
        y = s_compiled(i)%quat(3)
        z = s_compiled(i)%quat(4)
        scene%nodes(i)%inv_r0 = [1.0_c_float - 2.0_c_float*(y*y + z*z), &
                                 2.0_c_float*(x*y + w*z), 2.0_c_float*(x*z - w*y), 0.0_c_float]
        scene%nodes(i)%inv_r1 = [2.0_c_float*(x*y - w*z), &
                                 1.0_c_float - 2.0_c_float*(x*x + z*z), 2.0_c_float*(y*z + w*x), 0.0_c_float]
        scene%nodes(i)%inv_r2 = [2.0_c_float*(x*z + w*y), &
                                 2.0_c_float*(y*z - w*x), 1.0_c_float - 2.0_c_float*(x*x + y*y), 0.0_c_float]
      end if
    end do
  end subroutine ps2_sdf_prepare

  subroutine ps2_sdf_eval4(px4, py4, pz4, scene, d4)
    real(real32),          intent(in)  :: px4(4), py4(4), pz4(4)
    type(ps2_sdf_scene_t), intent(in)  :: scene
    real(real32),          intent(out) :: d4(4)
    if (scene%node_count < 1_c_int32_t) then
      d4 = 100.0_real32; return
    end if
    call c_ps2_sdf_eval4(px4, py4, pz4, scene%nodes, scene%node_count, d4)
  end subroutine ps2_sdf_eval4

  subroutine ps2_sdf_eval_batch(pts, count, scene, dists, status)
    real(real32),          intent(in)  :: pts(:, :)
    integer(c_int),        intent(in)  :: count
    type(ps2_sdf_scene_t), intent(in)  :: scene
    real(real32),          intent(out) :: dists(:)
    integer(c_int),        intent(out) :: status
    if (count < 1_c_int .or. size(pts, 1) /= 3 .or. size(pts, 2) < count .or. &
        size(dists) < count .or. scene%node_count < 1_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_ps2_sdf_eval_batch(pts(:, 1:count), int(count, c_int32_t), scene%nodes, scene%node_count, dists)
    status = SDF_OK
  end subroutine ps2_sdf_eval_batch

  subroutine ps2_sdf_render_impostor(w, h, ro, dir_c, rgt_c, upv_c, tan_box, ldir, &
      scene, hero_c, hero_r, out_rgba, status)
    integer,               intent(in)  :: w, h
    real(real32),          intent(in)  :: ro(3), dir_c(3), rgt_c(3), upv_c(3), tan_box, ldir(3), hero_c(3), hero_r
    type(ps2_sdf_scene_t), intent(in)  :: scene
    integer(c_int32_t),    intent(out) :: out_rgba(:)
    integer(c_int),        intent(out) :: status
    if (w < 4 .or. h < 4 .or. w > 96 .or. h > 96 .or. size(out_rgba) < w * h .or. scene%node_count < 1_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_ps2_sdf_render_impostor(int(w, c_int32_t), int(h, c_int32_t), ro, dir_c, rgt_c, upv_c, &
      tan_box, ldir, scene%nodes, scene%node_count, hero_c, hero_r, out_rgba)
    status = SDF_OK
  end subroutine ps2_sdf_render_impostor

  subroutine ps2_sdf_render_orb(w, h, ro, dir_c, rgt_c, upv_c, tan_box, orb_c, orb_r, ldir, out_rgba, status)
    integer,            intent(in)  :: w, h
    real(real32),       intent(in)  :: ro(3), dir_c(3), rgt_c(3), upv_c(3), tan_box, orb_c(3), orb_r, ldir(3)
    integer(c_int32_t), intent(out) :: out_rgba(:)
    integer(c_int),     intent(out) :: status
    if (w < 2 .or. h < 2 .or. size(out_rgba) < w * h .or. orb_r <= 0.0_real32) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_ps2_sdf_render_orb(int(w, c_int32_t), int(h, c_int32_t), ro, dir_c, rgt_c, upv_c, &
      tan_box, orb_c, orb_r, ldir, out_rgba)
    status = SDF_OK
  end subroutine ps2_sdf_render_orb

  subroutine ps2_sdf_extract_mesh(scene, center, half_extent, grid_n, &
      out_pos, out_nrm, out_mat, out_tris, nv, nt, status)
    type(ps2_sdf_scene_t), intent(in)  :: scene
    real(real32),          intent(in)  :: center(3), half_extent
    integer,               intent(in)  :: grid_n
    real(real32),          intent(out) :: out_pos(:, :), out_nrm(:, :), out_mat(:)
    integer(c_int32_t),    intent(out) :: out_tris(:, :)
    integer,               intent(out) :: nv, nt
    integer(c_int),        intent(out) :: status
    integer(c_int32_t) :: nv_c, nt_c, mv, mt

    nv = 0; nt = 0
    if (scene%node_count < 1_c_int32_t .or. half_extent <= 0.0_real32 .or. &
        grid_n < 4 .or. grid_n > 32 .or. mod(grid_n, 4) /= 0 .or. &
        size(out_pos, 1) /= 3 .or. size(out_nrm, 1) /= 3 .or. size(out_tris, 1) /= 3) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    mv = int(min(size(out_pos, 2), min(size(out_nrm, 2), size(out_mat))), c_int32_t)
    mt = int(size(out_tris, 2), c_int32_t)
    if (mv < 1_c_int32_t .or. mt < 1_c_int32_t) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    call c_ps2_sdf_extract_mesh(scene%nodes, scene%node_count, center, half_extent, &
      int(grid_n, c_int32_t), mv, mt, out_pos, out_nrm, out_mat, out_tris, nv_c, nt_c)
    nv = int(nv_c)
    nt = int(nt_c)
    status = SDF_OK
  end subroutine ps2_sdf_extract_mesh

end module ps2_sdf
