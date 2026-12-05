module sdf_mesh_extract
  ! Stage 2B: CSG / Cartesian SDF Grid -> Watertight Indexed Triangle Mesh
  ! using Kuhn 6-tetrahedra cube decomposition, canonical 7-slot edge sharing
  ! (zero cracks), even-permutation positive-det winding, and SDF gradient normals.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32, int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sdf_status_codes
  use sdf_primitives, only: sdf_prepared_node_t, sdf_grid_bank_t, all_finite_1d, &
    validate_grid_spec, grid_lin_idx, trilinear_sample_one
  use sdf_scene, only: eval_prepared_scene_point, validate_and_prepare_scene
  use sdf_grid, only: bake_grid_f32
  implicit none
  private

  public :: extract_mesh_from_grid_f32, extract_mesh_from_scene_f32

contains

  subroutine process_grid_isosurface(grid, dims, origin, spacing, iso_level, &
      max_verts, max_tris, out_verts, out_norms, out_indices, &
      want_verts, want_norms, want_idx, nverts_out, ntris_out, status)
    real(real32),   intent(in)  :: grid(:), origin(3), spacing(3), iso_level
    integer(c_int), intent(in)  :: dims(3), max_verts, max_tris
    real(real32),   intent(out) :: out_verts(:, :), out_norms(:, :)
    integer(c_int), intent(out) :: out_indices(:, :)
    logical,        intent(in)  :: want_verts, want_norms, want_idx
    integer(c_int), intent(out) :: nverts_out, ntris_out
    integer(c_int), intent(out) :: status

    integer, parameter :: C_DX(8) = [0, 1, 0, 1, 0, 1, 0, 1]
    integer, parameter :: C_DY(8) = [0, 0, 1, 1, 0, 0, 1, 1]
    integer, parameter :: C_DZ(8) = [0, 0, 0, 0, 1, 1, 1, 1]
    ! 6 positively oriented Kuhn tetrahedra (1-based corner ids 1..8)
    integer, parameter :: KUHN_TET(4, 6) = reshape([ &
      1, 2, 4, 8, &
      1, 6, 2, 8, &
      1, 3, 7, 8, &
      1, 4, 3, 8, &
      1, 5, 6, 8, &
      1, 7, 5, 8 ], [4, 6])

    integer(int64) :: total, lo_idx, hi_idx, node_idx(8)
    integer, allocatable :: edge_vert(:, :)
    integer :: nx, ny, nz, ix, iy, iz, t, k, mask, c0, c1, c2, c3
    integer :: p(4), eids(6), tris_emit, lo_c, hi_c, slot
    real(real32) :: v_eff(8), va, vb, frac, pv(3), gv(3), gnorm
    integer(c_int) :: nv, nt

    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    nx = dims(1); ny = dims(2); nz = dims(3)
    allocate(edge_vert(7, total))
    edge_vert = -1

    nv = 0_c_int
    nt = 0_c_int

    do iz = 0, nz - 2
      do iy = 0, ny - 2
        do ix = 0, nx - 2
          do k = 1, 8
            node_idx(k) = grid_lin_idx(ix + C_DX(k), iy + C_DY(k), iz + C_DZ(k), nx, ny)
            va = grid(node_idx(k))
            ! Per-node consistent tiebreak ensures 0 < t < 1 strictly with zero cracks
            if (abs(va - iso_level) < 1.0e-6_real32) then
              v_eff(k) = iso_level + 1.0e-6_real32
            else
              v_eff(k) = va
            end if
          end do

          do t = 1, 6
            c0 = KUHN_TET(1, t); c1 = KUHN_TET(2, t)
            c2 = KUHN_TET(3, t); c3 = KUHN_TET(4, t)
            mask = 0
            if (v_eff(c0) < iso_level) mask = ior(mask, 1)
            if (v_eff(c1) < iso_level) mask = ior(mask, 2)
            if (v_eff(c2) < iso_level) mask = ior(mask, 4)
            if (v_eff(c3) < iso_level) mask = ior(mask, 8)
            if (mask == 0 .or. mask == 15) cycle

            ! Map via even permutation so inside corners always sit at p(1) or p(1..2)
            select case (mask)
              case (1, 14); p = [c0, c1, c2, c3]
              case (2, 13); p = [c1, c0, c3, c2]
              case (4, 11); p = [c2, c3, c0, c1]
              case (8,  7); p = [c3, c2, c1, c0]
              case (3);     p = [c0, c1, c2, c3]
              case (12);    p = [c2, c3, c0, c1]
              case (5);     p = [c0, c2, c3, c1]
              case (10);    p = [c3, c1, c0, c2]
              case (9);     p = [c0, c3, c1, c2]
              case (6);     p = [c1, c2, c0, c3]
            end select

            if (mask == 1 .or. mask == 2 .or. mask == 4 .or. mask == 8 .or. &
                mask == 14 .or. mask == 13 .or. mask == 11 .or. mask == 7) then
              ! 1-inside or 3-inside -> 1 triangle across p(1)-p(2), p(1)-p(3), p(1)-p(4)
              eids(1) = emit_or_reuse_edge(p(1), p(2))
              eids(2) = emit_or_reuse_edge(p(1), p(3))
              eids(3) = emit_or_reuse_edge(p(1), p(4))
              tris_emit = 1
              if (mask >= 7 .and. mask /= 8) then
                ! 3 inside (1 outside at p(1)): flip winding toward outside corner p(1)
                k = eids(2); eids(2) = eids(3); eids(3) = k
              end if
              call push_tri(eids(1), eids(2), eids(3))
            else
              ! 2 inside (p(1), p(2)) & 2 outside (p(3), p(4)) -> quad split into 2 tris
              eids(1) = emit_or_reuse_edge(p(1), p(3))
              eids(2) = emit_or_reuse_edge(p(1), p(4))
              eids(3) = emit_or_reuse_edge(p(2), p(4))
              eids(4) = emit_or_reuse_edge(p(2), p(3))
              call push_tri(eids(1), eids(2), eids(3))
              call push_tri(eids(1), eids(3), eids(4))
            end if
          end do
        end do
      end do
    end do

    nverts_out = nv
    ntris_out  = nt
    if (want_verts .or. want_idx) then
      if (nv > max_verts .or. nt > max_tris) then
        status = SDF_BUFFER_TOO_SMALL
        return
      end if
    end if
    status = SDF_OK

  contains

    integer function emit_or_reuse_edge(ca, cb) result(vid)
      integer, intent(in) :: ca, cb
      integer :: ddx, ddy, ddz
      real(real32) :: dummy_v, pa(3), pb(3)

      ! Canonical owner corner always has componentwise smaller grid coordinates
      if (C_DX(ca) <= C_DX(cb) .and. C_DY(ca) <= C_DY(cb) .and. C_DZ(ca) <= C_DZ(cb)) then
        lo_c = ca; hi_c = cb
      else
        lo_c = cb; hi_c = ca
      end if
      ddx = C_DX(hi_c) - C_DX(lo_c)
      ddy = C_DY(hi_c) - C_DY(lo_c)
      ddz = C_DZ(hi_c) - C_DZ(lo_c)
      slot = ddx + 2 * ddy + 4 * ddz
      lo_idx = node_idx(lo_c)
      hi_idx = node_idx(hi_c)

      if (edge_vert(slot, lo_idx) >= 0) then
        vid = edge_vert(slot, lo_idx)
        return
      end if

      vid = nv
      edge_vert(slot, lo_idx) = vid
      nv = nv + 1_c_int

      if ((want_verts .or. want_norms) .and. nv <= max_verts) then
        va = v_eff(lo_c); vb = v_eff(hi_c)
        frac = max(0.0_real32, min(1.0_real32, (iso_level - va) / (vb - va)))
        pa = origin + [real(ix + C_DX(lo_c), real32), real(iy + C_DY(lo_c), real32), &
                       real(iz + C_DZ(lo_c), real32)] * spacing
        pb = origin + [real(ix + C_DX(hi_c), real32), real(iy + C_DY(hi_c), real32), &
                       real(iz + C_DZ(hi_c), real32)] * spacing
        pv = pa + frac * (pb - pa)
        if (want_verts) out_verts(:, nv) = pv
        if (want_norms) then
          call trilinear_sample_one(grid, 0_int64, dims, origin, spacing, pv, dummy_v, gv, .true.)
          gnorm = sqrt(gv(1)*gv(1) + gv(2)*gv(2) + gv(3)*gv(3))
          if (gnorm > 1.0e-12_real32) then
            out_norms(:, nv) = gv / gnorm
          else
            out_norms(:, nv) = [0.0_real32, 1.0_real32, 0.0_real32]
          end if
        end if
      end if
    end function emit_or_reuse_edge

    subroutine push_tri(v0, v1, v2)
      integer, intent(in) :: v0, v1, v2
      nt = nt + 1_c_int
      if (want_idx .and. nt <= max_tris) then
        out_indices(1, nt) = int(v0, c_int)
        out_indices(2, nt) = int(v1, c_int)
        out_indices(3, nt) = int(v2, c_int)
      end if
    end subroutine push_tri

  end subroutine process_grid_isosurface

  function extract_mesh_from_grid_f32(grid, dims, origin, spacing, iso_level, &
      max_verts, max_tris, out_verts, out_norms, out_indices, &
      want_verts, want_norms, want_idx, nverts_out, ntris_out) result(status)
    real(real32),   intent(in)  :: grid(:), origin(3), spacing(3), iso_level
    integer(c_int), intent(in)  :: dims(3), max_verts, max_tris
    real(real32),   intent(out) :: out_verts(:, :), out_norms(:, :)
    integer(c_int), intent(out) :: out_indices(:, :)
    logical,        intent(in)  :: want_verts, want_norms, want_idx
    integer(c_int), intent(out) :: nverts_out, ntris_out
    integer(c_int) :: status
    integer(int64) :: total
    real(real32),   allocatable :: tmp_v(:, :), tmp_n(:, :)
    integer(c_int), allocatable :: tmp_i(:, :)
    integer(c_int) :: nv, nt

    if (.not. ieee_is_finite(iso_level)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    status = validate_grid_spec(dims, origin, spacing)
    if (status /= SDF_OK) return
    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    if (int(size(grid), int64) < total) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_1d(grid(1:total))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (max_verts < 0_c_int .or. max_tris < 0_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    if (want_verts .or. want_idx) then
      allocate(tmp_v(3, max(1_c_int, max_verts)), tmp_n(3, max(1_c_int, max_verts)), &
               tmp_i(3, max(1_c_int, max_tris)))
      call process_grid_isosurface(grid, dims, origin, spacing, iso_level, &
        max_verts, max_tris, tmp_v, tmp_n, tmp_i, .true., want_norms, .true., nv, nt, status)
      nverts_out = nv
      ntris_out  = nt
      if (status == SDF_OK) then
        if (want_verts .and. nv > 0_c_int) out_verts(:, 1:nv) = tmp_v(:, 1:nv)
        if (want_norms .and. nv > 0_c_int) out_norms(:, 1:nv) = tmp_n(:, 1:nv)
        if (want_idx   .and. nt > 0_c_int) out_indices(:, 1:nt) = tmp_i(:, 1:nt)
      end if
    else
      allocate(tmp_v(3, 1), tmp_n(3, 1), tmp_i(3, 1))
      call process_grid_isosurface(grid, dims, origin, spacing, iso_level, &
        0_c_int, 0_c_int, tmp_v, tmp_n, tmp_i, .false., .false., .false., nv, nt, status)
      nverts_out = nv
      ntris_out  = nt
    end if
  end function extract_mesh_from_grid_f32

  function extract_mesh_from_scene_f32(opcodes, raw_data, node_count, dims, origin, spacing, &
      iso_level, max_verts, max_tris, out_verts, out_norms, out_indices, &
      want_verts, want_norms, want_idx, nverts_out, ntris_out, bank) result(status)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count, dims(3), max_verts, max_tris
    real(real32),                    intent(in)  :: origin(3), spacing(3), iso_level
    real(real32),                    intent(out) :: out_verts(:, :), out_norms(:, :)
    integer(c_int),                  intent(out) :: out_indices(:, :)
    logical,                         intent(in)  :: want_verts, want_norms, want_idx
    integer(c_int),                  intent(out) :: nverts_out, ntris_out
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer(c_int) :: status
    integer(int64) :: total
    real(real32), allocatable :: grid(:)

    if (.not. ieee_is_finite(iso_level)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    status = validate_grid_spec(dims, origin, spacing)
    if (status /= SDF_OK) return
    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    allocate(grid(total))

    status = bake_grid_f32(opcodes, raw_data, node_count, dims, origin, spacing, grid, bank)
    if (status /= SDF_OK) return

    status = extract_mesh_from_grid_f32(grid, dims, origin, spacing, iso_level, &
      max_verts, max_tris, out_verts, out_norms, out_indices, &
      want_verts, want_norms, want_idx, nverts_out, ntris_out)
  end function extract_mesh_from_scene_f32

end module sdf_mesh_extract
