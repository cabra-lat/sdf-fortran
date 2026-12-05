module sdf_mesh_voxelize
  ! Stage 2A: GenSDF-style Triangle Mesh -> Cartesian Signed Distance Field grid:
  !   1. Exact 3D Voronoi point-to-triangle narrowband seeding,
  !   2. 2D-projected CSR spatial-hash 3-axis parity raycasting + outer flood cleanup,
  !   3. Zhao (2005) anisotropic 8-sweep Godunov Fast Sweeping Eikonal propagation.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32, int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sdf_status_codes
  use sdf_primitives, only: all_finite_1d, all_finite_2d, validate_grid_spec, grid_lin_idx
  implicit none
  private

  public :: compute_mesh_bounds_f32, voxelize_mesh_f32

contains

  function compute_mesh_bounds_f32(vertices, vertex_count, dims, pad_fraction, &
      out_origin, out_spacing) result(status)
    real(real32),   intent(in)  :: vertices(:, :)
    integer(c_int), intent(in)  :: vertex_count, dims(3)
    real(real32),   intent(in)  :: pad_fraction
    real(real32),   intent(out) :: out_origin(3), out_spacing(3)
    integer(c_int) :: status
    real(real32) :: bmin(3), bmax(3), ext(3), pad_ext(3), half_pad
    integer :: i

    if (.not. ieee_is_finite(pad_fraction) .or. pad_fraction < 0.0_real32) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (vertex_count < 1_c_int .or. size(vertices, 1) /= 3 .or. size(vertices, 2) < vertex_count .or. &
        any(dims < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(vertices(:, 1:vertex_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    bmin = vertices(:, 1)
    bmax = vertices(:, 1)
    do i = 2, vertex_count
      bmin = min(bmin, vertices(:, i))
      bmax = max(bmax, vertices(:, i))
    end do

    ext = max(bmax - bmin, 1.0e-3_real32)
    half_pad = max(maxval(ext) * pad_fraction, 1.0e-3_real32)
    pad_ext = ext + 2.0_real32 * half_pad
    out_origin  = bmin - half_pad
    out_spacing = pad_ext / real(dims - 1_c_int, real32)
    status = validate_grid_spec(dims, out_origin, out_spacing)
  end function compute_mesh_bounds_f32

  pure function point_triangle_dist_sq(p, a, b, c) result(dsq)
    ! Exact 3D Euclidean squared distance from p to triangle (a, b, c)
    ! via 7-region Voronoi classification (Ericson, Real-Time Collision Detection).
    real(real32), intent(in) :: p(3), a(3), b(3), c(3)
    real(real32) :: dsq
    real(real32) :: ab(3), ac(3), ap(3), bp(3), cp(3), diff(3)
    real(real32) :: d1, d2, d3, d4, d5, d6, vc, vb, va, v, w, denom

    ab = b - a; ac = c - a; ap = p - a
    d1 = dot_product(ab, ap)
    d2 = dot_product(ac, ap)
    if (d1 <= 0.0_real32 .and. d2 <= 0.0_real32) then
      diff = p - a
      dsq = dot_product(diff, diff); return
    end if

    bp = p - b
    d3 = dot_product(ab, bp)
    d4 = dot_product(ac, bp)
    if (d3 >= 0.0_real32 .and. d4 <= d3) then
      diff = p - b
      dsq = dot_product(diff, diff); return
    end if

    vc = d1 * d4 - d3 * d2
    if (vc <= 0.0_real32 .and. d1 >= 0.0_real32 .and. d3 <= 0.0_real32 .and. (d1 - d3) > 0.0_real32) then
      v = d1 / (d1 - d3)
      diff = p - (a + v * ab)
      dsq = dot_product(diff, diff); return
    end if

    cp = p - c
    d5 = dot_product(ab, cp)
    d6 = dot_product(ac, cp)
    if (d6 >= 0.0_real32 .and. d5 <= d6) then
      diff = p - c
      dsq = dot_product(diff, diff); return
    end if

    vb = d5 * d2 - d1 * d6
    if (vb <= 0.0_real32 .and. d2 >= 0.0_real32 .and. d6 <= 0.0_real32 .and. (d2 - d6) > 0.0_real32) then
      w = d2 / (d2 - d6)
      diff = p - (a + w * ac)
      dsq = dot_product(diff, diff); return
    end if

    va = d3 * d6 - d5 * d4
    if (va <= 0.0_real32 .and. (d4 - d3) >= 0.0_real32 .and. (d5 - d6) >= 0.0_real32 .and. &
        ((d4 - d3) + (d5 - d6)) > 0.0_real32) then
      w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
      diff = p - (b + w * (c - b))
      dsq = dot_product(diff, diff); return
    end if

    if (abs(va + vb + vc) > 1.0e-20_real32) then
      denom = 1.0_real32 / (va + vb + vc)
      v = vb * denom
      w = vc * denom
      diff = p - (a + ab * v + ac * w)
      dsq = dot_product(diff, diff)
    else
      diff = p - a
      dsq = dot_product(diff, diff)
    end if
  end function point_triangle_dist_sq

  subroutine cast_axis_parity_votes(axis, vertices, indices, tri_count, dims, origin, spacing, votes)
    ! 2D-projected CSR spatial-hash parity raycaster along coordinate axis (1, 2, or 3).
    ! Accumulates +1 vote per voxel judged strictly interior along that axis.
    integer,        intent(in)    :: axis
    real(real32),   intent(in)    :: vertices(:, :), origin(3), spacing(3)
    integer(c_int), intent(in)    :: indices(:, :), tri_count, dims(3)
    integer(c_int), intent(inout) :: votes(:)
    integer :: u_ax, v_ax, nu, nv, na, n_bins
    integer :: it, iu, iv, iu0, iu1, iv0, iv1, b, k, nhit, ia, step, cross_cnt
    integer, allocatable :: bin_cnt(:), bin_off(:), bin_cur(:), bin_tris(:)
    real(real32), allocatable :: hits(:)
    real(real32) :: a(3), bb(3), c(3), umin, umax, vmin, vmax
    real(real32) :: uc, vc, e1u, e1v, e2u, e2v, p2u, p2v, det, inv_det, l1, l2, l0, xhit
    integer(int64) :: total_refs, idx

    u_ax = modulo(axis, 3) + 1
    v_ax = modulo(axis + 1, 3) + 1
    nu = dims(u_ax); nv = dims(v_ax); na = dims(axis)
    n_bins = nu * nv

    allocate(bin_cnt(n_bins))
    bin_cnt = 0

    ! Pass 1: count triangle projections overlapping each 2D ray cell
    do it = 1, tri_count
      a = vertices(:, indices(1, it) + 1)
      bb = vertices(:, indices(2, it) + 1)
      c = vertices(:, indices(3, it) + 1)
      umin = min(a(u_ax), min(bb(u_ax), c(u_ax)))
      umax = max(a(u_ax), max(bb(u_ax), c(u_ax)))
      vmin = min(a(v_ax), min(bb(v_ax), c(v_ax)))
      vmax = max(a(v_ax), max(bb(v_ax), c(v_ax)))
      iu0 = max(0, min(nu - 1, int(floor((umin - origin(u_ax)) / spacing(u_ax)))))
      iu1 = max(0, min(nu - 1, int(ceiling((umax - origin(u_ax)) / spacing(u_ax)))))
      iv0 = max(0, min(nv - 1, int(floor((vmin - origin(v_ax)) / spacing(v_ax)))))
      iv1 = max(0, min(nv - 1, int(ceiling((vmax - origin(v_ax)) / spacing(v_ax)))))
      if (umax < origin(u_ax) .or. umin > origin(u_ax) + real(nu - 1, real32) * spacing(u_ax)) cycle
      if (vmax < origin(v_ax) .or. vmin > origin(v_ax) + real(nv - 1, real32) * spacing(v_ax)) cycle
      do iv = iv0, iv1
        do iu = iu0, iu1
          b = iv * nu + iu + 1
          bin_cnt(b) = bin_cnt(b) + 1
        end do
      end do
    end do

    allocate(bin_off(n_bins + 1), bin_cur(n_bins))
    bin_off(1) = 1
    do b = 1, n_bins
      bin_off(b + 1) = bin_off(b) + bin_cnt(b)
    end do
    total_refs = int(bin_off(n_bins + 1) - 1, int64)
    if (total_refs <= 0_int64) return

    allocate(bin_tris(total_refs))
    bin_cur = bin_off(1:n_bins)

    ! Pass 2: populate CSR bins
    do it = 1, tri_count
      a = vertices(:, indices(1, it) + 1)
      bb = vertices(:, indices(2, it) + 1)
      c = vertices(:, indices(3, it) + 1)
      umin = min(a(u_ax), min(bb(u_ax), c(u_ax)))
      umax = max(a(u_ax), max(bb(u_ax), c(u_ax)))
      vmin = min(a(v_ax), min(bb(v_ax), c(v_ax)))
      vmax = max(a(v_ax), max(bb(v_ax), c(v_ax)))
      if (umax < origin(u_ax) .or. umin > origin(u_ax) + real(nu - 1, real32) * spacing(u_ax)) cycle
      if (vmax < origin(v_ax) .or. vmin > origin(v_ax) + real(nv - 1, real32) * spacing(v_ax)) cycle
      iu0 = max(0, min(nu - 1, int(floor((umin - origin(u_ax)) / spacing(u_ax)))))
      iu1 = max(0, min(nu - 1, int(ceiling((umax - origin(u_ax)) / spacing(u_ax)))))
      iv0 = max(0, min(nv - 1, int(floor((vmin - origin(v_ax)) / spacing(v_ax)))))
      iv1 = max(0, min(nv - 1, int(ceiling((vmax - origin(v_ax)) / spacing(v_ax)))))
      do iv = iv0, iv1
        do iu = iu0, iu1
          b = iv * nu + iu + 1
          bin_tris(bin_cur(b)) = it
          bin_cur(b) = bin_cur(b) + 1
        end do
      end do
    end do

    allocate(hits(max(16, maxval(bin_cnt))))

    ! Cast one jittered line per (iu, iv) cell
    do iv = 0, nv - 1
      vc = origin(v_ax) + (real(iv, real32) + 2.91e-3_real32) * spacing(v_ax)
      do iu = 0, nu - 1
        uc = origin(u_ax) + (real(iu, real32) + 1.37e-3_real32) * spacing(u_ax)
        b = iv * nu + iu + 1
        nhit = 0
        do k = bin_off(b), bin_off(b + 1) - 1
          it = bin_tris(k)
          a  = vertices(:, indices(1, it) + 1)
          bb = vertices(:, indices(2, it) + 1)
          c  = vertices(:, indices(3, it) + 1)
          e1u = bb(u_ax) - a(u_ax); e1v = bb(v_ax) - a(v_ax)
          e2u = c(u_ax)  - a(u_ax); e2v = c(v_ax)  - a(v_ax)
          det = e1u * e2v - e1v * e2u
          if (abs(det) <= 1.0e-18_real32) cycle
          inv_det = 1.0_real32 / det
          p2u = uc - a(u_ax); p2v = vc - a(v_ax)
          l1 = (p2u * e2v - p2v * e2u) * inv_det
          if (l1 < 0.0_real32 .or. l1 > 1.0_real32) cycle
          l2 = (e1u * p2v - e1v * p2u) * inv_det
          if (l2 < 0.0_real32 .or. (l1 + l2) > 1.0_real32) cycle
          l0 = 1.0_real32 - l1 - l2
          xhit = l0 * a(axis) + l1 * bb(axis) + l2 * c(axis)
          if (nhit < size(hits)) then
            nhit = nhit + 1
            hits(nhit) = xhit
          end if
        end do

        if (nhit == 0) cycle
        ! Insertion sort intersections along ray axis
        do k = 2, nhit
          xhit = hits(k)
          step = k - 1
          do while (step >= 1)
            if (hits(step) <= xhit) exit
            hits(step + 1) = hits(step)
            step = step - 1
          end do
          hits(step + 1) = xhit
        end do

        cross_cnt = 1
        do ia = 0, na - 1
          xhit = origin(axis) + real(ia, real32) * spacing(axis)
          do while (cross_cnt <= nhit)
            if (hits(cross_cnt) > xhit) exit
            cross_cnt = cross_cnt + 1
          end do
          if (mod(cross_cnt - 1, 2) == 1) then
            if (axis == 1) then
              idx = grid_lin_idx(ia, iu, iv, dims(1), dims(2))
            else if (axis == 2) then
              idx = grid_lin_idx(iv, ia, iu, dims(1), dims(2))
            else
              idx = grid_lin_idx(iu, iv, ia, dims(1), dims(2))
            end if
            votes(idx) = votes(idx) + 1_c_int
          end if
        end do
      end do
    end do
  end subroutine cast_axis_parity_votes

  pure function godunov_eikonal_update(ax, ay, az, spacing, cur) result(u_new)
    ! Anisotropic 3D upwind quadratic Eikonal solver (Zhao 2005).
    real(real32), intent(in) :: ax, ay, az, spacing(3), cur
    real(real32) :: u_new, a(3), h(3), w(3), t_a, t_h, aa, bb, cc, disc, d1, d2, d3

    a = [ax, ay, az]
    h = spacing
    ! Sort 3 pairs ascending by neighbor distance
    if (a(1) > a(2)) then
      t_a = a(1); a(1) = a(2); a(2) = t_a
      t_h = h(1); h(1) = h(2); h(2) = t_h
    end if
    if (a(2) > a(3)) then
      t_a = a(2); a(2) = a(3); a(3) = t_a
      t_h = h(2); h(2) = h(3); h(3) = t_h
    end if
    if (a(1) > a(2)) then
      t_a = a(1); a(1) = a(2); a(2) = t_a
      t_h = h(1); h(1) = h(2); h(2) = t_h
    end if

    w = 1.0_real32 / (h * h)
    d1 = a(1) + h(1)
    if (d1 <= a(2)) then
      u_new = min(cur, d1); return
    end if

    aa = w(1) + w(2)
    bb = w(1) * a(1) + w(2) * a(2)
    cc = w(1) * a(1) * a(1) + w(2) * a(2) * a(2) - 1.0_real32
    disc = bb * bb - aa * cc
    if (disc >= 0.0_real32) then
      d2 = (bb + sqrt(disc)) / aa
    else
      d2 = d1
    end if
    if (d2 <= a(3)) then
      u_new = min(cur, d2); return
    end if

    aa = w(1) + w(2) + w(3)
    bb = bb + w(3) * a(3)
    cc = cc + w(3) * a(3) * a(3)
    disc = bb * bb - aa * cc
    if (disc >= 0.0_real32) then
      d3 = (bb + sqrt(disc)) / aa
    else
      d3 = d2
    end if
    u_new = min(cur, d3)
  end function godunov_eikonal_update

  subroutine fast_sweep_eikonal(u_abs, seeded, dims, spacing, iters)
    real(real32),   intent(inout) :: u_abs(:)
    logical,        intent(in)    :: seeded(:)
    integer(c_int), intent(in)    :: dims(3), iters
    real(real32),   intent(in)    :: spacing(3)
    integer :: nx, ny, nz, iter, sw, si, sj, sk, i, j, k, i0, i1, j0, j1, k0, k1
    real(real32) :: ax, ay, az
    real(real32), parameter :: HUGE_VAL = 1.0e20_real32
    integer(int64) :: idx

    nx = dims(1); ny = dims(2); nz = dims(3)
    do iter = 1, iters
      do sw = 0, 7
        si = merge(-1, 1, btest(sw, 0))
        sj = merge(-1, 1, btest(sw, 1))
        sk = merge(-1, 1, btest(sw, 2))
        i0 = merge(nx - 1, 0, si < 0); i1 = merge(0, nx - 1, si < 0)
        j0 = merge(ny - 1, 0, sj < 0); j1 = merge(0, ny - 1, sj < 0)
        k0 = merge(nz - 1, 0, sk < 0); k1 = merge(0, nz - 1, sk < 0)

        do k = k0, k1, sk
          do j = j0, j1, sj
            do i = i0, i1, si
              idx = grid_lin_idx(i, j, k, nx, ny)
              if (seeded(idx)) cycle
              ax = HUGE_VAL
              if (i > 0)      ax = min(ax, u_abs(grid_lin_idx(i - 1, j, k, nx, ny)))
              if (i < nx - 1) ax = min(ax, u_abs(grid_lin_idx(i + 1, j, k, nx, ny)))
              ay = HUGE_VAL
              if (j > 0)      ay = min(ay, u_abs(grid_lin_idx(i, j - 1, k, nx, ny)))
              if (j < ny - 1) ay = min(ay, u_abs(grid_lin_idx(i, j + 1, k, nx, ny)))
              az = HUGE_VAL
              if (k > 0)      az = min(az, u_abs(grid_lin_idx(i, j, k - 1, nx, ny)))
              if (k < nz - 1) az = min(az, u_abs(grid_lin_idx(i, j, k + 1, nx, ny)))
              u_abs(idx) = godunov_eikonal_update(ax, ay, az, spacing, u_abs(idx))
            end do
          end do
        end do
      end do
    end do
  end subroutine fast_sweep_eikonal

  function voxelize_mesh_f32(vertices, vertex_count, indices, triangle_count, &
      dims, origin, spacing, padding_cells, fast_sweep_iters, out_grid) result(status)
    real(real32),   intent(in)  :: vertices(:, :)
    integer(c_int), intent(in)  :: vertex_count, indices(:, :), triangle_count
    integer(c_int), intent(in)  :: dims(3), padding_cells, fast_sweep_iters
    real(real32),   intent(in)  :: origin(3), spacing(3)
    real(real32),   intent(out) :: out_grid(:)
    integer(c_int) :: status
    integer(int64) :: total, idx
    integer :: it, ix, iy, iz, i0, i1, j0, j1, k0, k1, nx, ny, nz, axis
    real(real32) :: a(3), b(3), c(3), tmin(3), tmax(3), pad_vec(3), p(3), dsq
    real(real32) :: mesh_min(3), mesh_max(3), max_diag
    real(real32), allocatable :: u_abs(:)
    logical, allocatable :: seeded(:)
    integer(c_int), allocatable :: votes(:)

    status = validate_grid_spec(dims, origin, spacing)
    if (status /= SDF_OK) return
    if (vertex_count < 3_c_int .or. triangle_count < 1_c_int .or. &
        padding_cells < 1_c_int .or. fast_sweep_iters < 0_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (size(vertices, 1) /= 3 .or. size(vertices, 2) < vertex_count .or. &
        size(indices, 1) /= 3 .or. size(indices, 2) < triangle_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    if (int(size(out_grid), int64) < total) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(vertices(:, 1:vertex_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    do it = 1, triangle_count
      if (any(indices(:, it) < 0_c_int) .or. any(indices(:, it) >= vertex_count)) then
        status = SDF_INVALID_ARGUMENT; return
      end if
    end do

    mesh_min = vertices(:, 1)
    mesh_max = vertices(:, 1)
    do it = 2, vertex_count
      mesh_min = min(mesh_min, vertices(:, it))
      mesh_max = max(mesh_max, vertices(:, it))
    end do

    nx = dims(1); ny = dims(2); nz = dims(3)
    max_diag = sqrt(sum((real(dims, real32) * spacing)**2)) + 1.0_real32

    allocate(u_abs(total), seeded(total), votes(total))
    u_abs  = max_diag * max_diag
    seeded = .false.
    votes  = 0_c_int

    ! Step 1: Narrowband exact Voronoi point-to-triangle distance seeding
    pad_vec = real(padding_cells, real32) * spacing
    do it = 1, triangle_count
      a = vertices(:, indices(1, it) + 1)
      b = vertices(:, indices(2, it) + 1)
      c = vertices(:, indices(3, it) + 1)
      tmin = min(a, min(b, c)) - pad_vec
      tmax = max(a, max(b, c)) + pad_vec
      i0 = max(0, min(nx - 1, int(floor((tmin(1) - origin(1)) / spacing(1)))))
      i1 = max(0, min(nx - 1, int(ceiling((tmax(1) - origin(1)) / spacing(1)))))
      j0 = max(0, min(ny - 1, int(floor((tmin(2) - origin(2)) / spacing(2)))))
      j1 = max(0, min(ny - 1, int(ceiling((tmax(2) - origin(2)) / spacing(2)))))
      k0 = max(0, min(nz - 1, int(floor((tmin(3) - origin(3)) / spacing(3)))))
      k1 = max(0, min(nz - 1, int(ceiling((tmax(3) - origin(3)) / spacing(3)))))
      do iz = k0, k1
        p(3) = origin(3) + real(iz, real32) * spacing(3)
        do iy = j0, j1
          p(2) = origin(2) + real(iy, real32) * spacing(2)
          do ix = i0, i1
            p(1) = origin(1) + real(ix, real32) * spacing(1)
            idx = grid_lin_idx(ix, iy, iz, nx, ny)
            dsq = point_triangle_dist_sq(p, a, b, c)
            if (.not. seeded(idx) .or. dsq < u_abs(idx)) then
              u_abs(idx) = dsq
              seeded(idx) = .true.
            end if
          end do
        end do
      end do
    end do

    do idx = 1_int64, total
      if (seeded(idx)) u_abs(idx) = sqrt(u_abs(idx))
    end do

    ! Step 2: Winding-independent 3-axis majority-vote parity raycast + exterior AABB clamp
    do axis = 1, 3
      call cast_axis_parity_votes(axis, vertices, indices, triangle_count, dims, origin, spacing, votes)
    end do

    ! Step 3: Zhao anisotropic Fast Sweeping Method Eikonal propagation
    if (fast_sweep_iters > 0_c_int) then
      call fast_sweep_eikonal(u_abs, seeded, dims, spacing, fast_sweep_iters)
    end if

    ! Apply inside/outside sign (negative inside, positive outside AABB or exterior)
    idx = 0_int64
    do iz = 0, nz - 1
      p(3) = origin(3) + real(iz, real32) * spacing(3)
      do iy = 0, ny - 1
        p(2) = origin(2) + real(iy, real32) * spacing(2)
        do ix = 0, nx - 1
          p(1) = origin(1) + real(ix, real32) * spacing(1)
          idx = idx + 1_int64
          if (votes(idx) >= 2_c_int .and. &
              all(p >= mesh_min - 1.0e-5_real32) .and. all(p <= mesh_max + 1.0e-5_real32)) then
            out_grid(idx) = -u_abs(idx)
          else
            out_grid(idx) = u_abs(idx)
          end if
        end do
      end do
    end do
    status = SDF_OK
  end function voxelize_mesh_f32

end module sdf_mesh_voxelize
