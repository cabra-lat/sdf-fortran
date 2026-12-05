module sdf_primitives
  ! Pure deterministic 3D rigid transforms, Euclidean analytic primitive SDFs,
  ! and compiled node helpers. References: Inigo Quilez (2008/2016/2018)
  ! analytic distance functions, implemented directly from Euclidean geometry.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32, int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sdf_status_codes
  implicit none
  private

  integer(int64), public, parameter :: MAX_GRID_CELLS = 64000000_int64
  real(real32), parameter :: QUAT_MIN_NORM_SQ = 1.0e-12_real32
  real(real32), parameter :: SEG_MIN_NORM_SQ  = 1.0e-12_real32
  real(real32), parameter :: NORMAL_MIN_NORM_SQ = 1.0e-12_real32
  real(real32), parameter :: INV_SQRT3 = 0.5773502691896258_real32

  type, public :: sdf_prepared_node_t
    integer(c_int) :: opcode = 0_c_int
    real(real32)   :: pos(3) = 0.0_real32
    real(real32)   :: quat(4) = [1.0_real32, 0.0_real32, 0.0_real32, 0.0_real32]
    real(real32)   :: params(9) = 0.0_real32
    integer(c_int) :: grid_idx = -1_c_int
    logical        :: is_identity_rot = .true.
  end type sdf_prepared_node_t

  type, public :: sdf_grid_bank_t
    integer(c_int) :: grid_count = 0_c_int
    integer(c_int) :: data_len = 0_c_int
    real(real32),   pointer     :: data(:) => null()
    integer(c_int), allocatable :: offsets(:)
    integer(c_int), allocatable :: dims(:, :)
    real(real32),   allocatable :: origins(:, :)
    real(real32),   allocatable :: spacings(:, :)
  end type sdf_grid_bank_t

  public :: all_finite_1d, all_finite_2d, normalize_vec3, normalize_quat
  public :: validate_grid_spec, grid_lin_idx, trilinear_sample_one
  public :: build_and_validate_grid_bank
  public :: prepare_node, eval_prepared_primitive, eval_primitive_node_raw

contains

  pure function validate_grid_spec(dims, origin, spacing) result(status)
    integer(c_int), intent(in) :: dims(3)
    real(real32),   intent(in) :: origin(3), spacing(3)
    integer(c_int) :: status
    integer(int64) :: total

    if (.not. (all_finite_1d(origin) .and. all_finite_1d(spacing))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (any(dims < 2_c_int)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (any(spacing <= 0.0_real32)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    if (total <= 0_int64 .or. total > MAX_GRID_CELLS) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    status = SDF_OK
  end function validate_grid_spec

  pure integer(int64) function grid_lin_idx(ix, iy, iz, nx, ny) result(idx)
    integer, intent(in) :: ix, iy, iz, nx, ny
    idx = 1_int64 + int(ix, int64) + int(nx, int64) * (int(iy, int64) + int(ny, int64) * int(iz, int64))
  end function grid_lin_idx

  pure subroutine trilinear_sample_one(grid, base_off0, dims, origin, spacing, p_local, &
      val_out, grad_out, want_grad)
    real(real32),   intent(in)  :: grid(:)
    integer(int64), intent(in)  :: base_off0
    integer(c_int), intent(in)  :: dims(3)
    real(real32),   intent(in)  :: origin(3), spacing(3), p_local(3)
    real(real32),   intent(out) :: val_out, grad_out(3)
    logical,        intent(in)  :: want_grad
    integer :: nx, ny, nz, i0, j0, k0, i1, j1, k1
    real(real32) :: gx, gy, gz, tx, ty, tz, ox, oy, oz
    real(real32) :: c000, c100, c010, c110, c001, c101, c011, c111
    real(real32) :: c00, c10, c01, c11, c0, c1

    nx = dims(1); ny = dims(2); nz = dims(3)
    gx = max(0.0_real32, min(real(nx - 1, real32), (p_local(1) - origin(1)) / spacing(1)))
    gy = max(0.0_real32, min(real(ny - 1, real32), (p_local(2) - origin(2)) / spacing(2)))
    gz = max(0.0_real32, min(real(nz - 1, real32), (p_local(3) - origin(3)) / spacing(3)))

    i0 = min(nx - 2, max(0, int(floor(gx)))); i1 = i0 + 1
    j0 = min(ny - 2, max(0, int(floor(gy)))); j1 = j0 + 1
    k0 = min(nz - 2, max(0, int(floor(gz)))); k1 = k0 + 1

    tx = gx - real(i0, real32); ox = 1.0_real32 - tx
    ty = gy - real(j0, real32); oy = 1.0_real32 - ty
    tz = gz - real(k0, real32); oz = 1.0_real32 - tz

    c000 = grid(base_off0 + grid_lin_idx(i0, j0, k0, nx, ny))
    c100 = grid(base_off0 + grid_lin_idx(i1, j0, k0, nx, ny))
    c010 = grid(base_off0 + grid_lin_idx(i0, j1, k0, nx, ny))
    c110 = grid(base_off0 + grid_lin_idx(i1, j1, k0, nx, ny))
    c001 = grid(base_off0 + grid_lin_idx(i0, j0, k1, nx, ny))
    c101 = grid(base_off0 + grid_lin_idx(i1, j0, k1, nx, ny))
    c011 = grid(base_off0 + grid_lin_idx(i0, j1, k1, nx, ny))
    c111 = grid(base_off0 + grid_lin_idx(i1, j1, k1, nx, ny))

    c00 = c000 * ox + c100 * tx
    c10 = c010 * ox + c110 * tx
    c01 = c001 * ox + c101 * tx
    c11 = c011 * ox + c111 * tx

    c0 = c00 * oy + c10 * ty
    c1 = c01 * oy + c11 * ty
    val_out = c0 * oz + c1 * tz

    if (want_grad) then
      grad_out(1) = ((c100 - c000) * oy * oz + (c110 - c010) * ty * oz + &
                     (c101 - c001) * oy * tz + (c111 - c011) * ty * tz) / spacing(1)
      grad_out(2) = ((c010 - c000) * ox * oz + (c110 - c100) * tx * oz + &
                     (c011 - c001) * ox * tz + (c111 - c101) * tx * tz) / spacing(2)
      grad_out(3) = ((c001 - c000) * ox * oy + (c101 - c100) * tx * oy + &
                     (c011 - c010) * ox * ty + (c111 - c110) * tx * ty) / spacing(3)
    else
      grad_out = 0.0_real32
    end if
  end subroutine trilinear_sample_one

  function build_and_validate_grid_bank(grid_data, data_len, grid_offsets, grid_dims, &
      grid_origins, grid_spacings, grid_count, bank) result(status)
    real(real32),   target, intent(in)  :: grid_data(:)
    integer(c_int),         intent(in)  :: data_len, grid_count
    integer(c_int),         intent(in)  :: grid_offsets(:), grid_dims(:, :)
    real(real32),           intent(in)  :: grid_origins(:, :), grid_spacings(:, :)
    type(sdf_grid_bank_t),  intent(out) :: bank
    integer(c_int) :: status
    integer :: g
    integer(int64) :: total, off0, end_pos

    bank = sdf_grid_bank_t()
    if (grid_count < 0_c_int .or. data_len < 0_c_int) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (grid_count == 0_c_int) then
      status = SDF_OK
      return
    end if
    if (data_len < 8_c_int .or. size(grid_data) < data_len .or. &
        size(grid_offsets) < grid_count .or. &
        size(grid_dims, 1) /= 3 .or. size(grid_dims, 2) < grid_count .or. &
        size(grid_origins, 1) /= 3 .or. size(grid_origins, 2) < grid_count .or. &
        size(grid_spacings, 1) /= 3 .or. size(grid_spacings, 2) < grid_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    do g = 1, grid_count
      status = validate_grid_spec(grid_dims(:, g), grid_origins(:, g), grid_spacings(:, g))
      if (status /= SDF_OK) return
      off0 = int(grid_offsets(g), int64)
      total = int(grid_dims(1, g), int64) * int(grid_dims(2, g), int64) * int(grid_dims(3, g), int64)
      end_pos = off0 + total
      if (off0 < 0_int64 .or. end_pos > int(data_len, int64)) then
        status = SDF_INVALID_ARGUMENT; return
      end if
      if (.not. all_finite_1d(grid_data(off0 + 1_int64:end_pos))) then
        status = SDF_INVALID_ARGUMENT; return
      end if
    end do

    bank%grid_count = grid_count
    bank%data_len   = data_len
    bank%data       => grid_data
    allocate(bank%offsets(grid_count), bank%dims(3, grid_count), &
             bank%origins(3, grid_count), bank%spacings(3, grid_count))
    bank%offsets  = grid_offsets(1:grid_count)
    bank%dims     = grid_dims(:, 1:grid_count)
    bank%origins  = grid_origins(:, 1:grid_count)
    bank%spacings = grid_spacings(:, 1:grid_count)
    status = SDF_OK
  end function build_and_validate_grid_bank

  pure function all_finite_1d(values) result(ok)
    real(real32), intent(in) :: values(:)
    logical :: ok
    integer :: i
    ok = .true.
    do i = 1, size(values)
      if (.not. ieee_is_finite(values(i))) then
        ok = .false.
        return
      end if
    end do
  end function all_finite_1d

  pure function all_finite_2d(values) result(ok)
    real(real32), intent(in) :: values(:, :)
    logical :: ok
    integer :: i, j
    ok = .true.
    do j = 1, size(values, 2)
      do i = 1, size(values, 1)
        if (.not. ieee_is_finite(values(i, j))) then
          ok = .false.
          return
        end if
      end do
    end do
  end function all_finite_2d

  pure subroutine normalize_vec3(v, v_unit, ok)
    real(real32), intent(in)  :: v(3)
    real(real32), intent(out) :: v_unit(3)
    logical,      intent(out) :: ok
    real(real32) :: nsq, inv_n
    nsq = v(1)*v(1) + v(2)*v(2) + v(3)*v(3)
    if (nsq <= NORMAL_MIN_NORM_SQ) then
      v_unit = 0.0_real32
      ok = .false.
      return
    end if
    inv_n = 1.0_real32 / sqrt(nsq)
    v_unit = v * inv_n
    ok = .true.
  end subroutine normalize_vec3

  pure subroutine normalize_quat(q_raw, q_unit, is_ident, ok)
    ! Matches fabrik-fortran (w, x, y, z) convention.
    real(real32), intent(in)  :: q_raw(4)
    real(real32), intent(out) :: q_unit(4)
    logical,      intent(out) :: is_ident, ok
    real(real32) :: nsq, inv_n
    nsq = q_raw(1)*q_raw(1) + q_raw(2)*q_raw(2) + q_raw(3)*q_raw(3) + q_raw(4)*q_raw(4)
    if (nsq <= QUAT_MIN_NORM_SQ) then
      q_unit = [1.0_real32, 0.0_real32, 0.0_real32, 0.0_real32]
      is_ident = .true.
      ok = .false.
      return
    end if
    inv_n = 1.0_real32 / sqrt(nsq)
    q_unit = q_raw * inv_n
    is_ident = (q_unit(2)*q_unit(2) + q_unit(3)*q_unit(3) + q_unit(4)*q_unit(4)) <= 1.0e-14_real32
    ok = .true.
  end subroutine normalize_quat

  pure function cross3(a, b) result(c)
    real(real32), intent(in) :: a(3), b(3)
    real(real32) :: c(3)
    c(1) = a(2)*b(3) - a(3)*b(2)
    c(2) = a(3)*b(1) - a(1)*b(3)
    c(3) = a(1)*b(2) - a(2)*b(1)
  end function cross3

  pure function world_to_local(p_world, node) result(q)
    real(real32),              intent(in) :: p_world(3)
    type(sdf_prepared_node_t), intent(in) :: node
    real(real32) :: q(3), d(3), u(3), c(3), t(3)
    d = p_world - node%pos
    if (node%is_identity_rot) then
      q = d
      return
    end if
    ! Inverse rigid rotation for unit q = (w, u): v_local = d - 2*w*(u x d) + 2*(u x (u x d))
    u = node%quat(2:4)
    c = cross3(u, d)
    t = cross3(u, c)
    q = d - 2.0_real32 * node%quat(1) * c + 2.0_real32 * t
  end function world_to_local

  pure subroutine prepare_node(opcode, raw16, node, status)
    integer(c_int),            intent(in)  :: opcode
    real(real32),              intent(in)  :: raw16(SDF_NODE_STRIDE)
    type(sdf_prepared_node_t), intent(out) :: node
    integer(c_int),            intent(out) :: status
    logical :: ok_q, ok_n
    real(real32) :: n_unit(3)
    integer(c_int) :: gidx

    node = sdf_prepared_node_t()
    if (.not. all_finite_1d(raw16)) then
      status = SDF_INVALID_ARGUMENT
      return
    end if

    node%opcode = opcode
    node%pos    = raw16(1:3)
    node%params = raw16(8:16)

    select case (opcode)
      case (SDF_PRIM_SPHERE)
        if (node%params(1) <= 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
      case (SDF_PRIM_BOX)
        if (any(node%params(1:3) <= 0.0_real32)) then
          status = SDF_INVALID_CSG; return
        end if
      case (SDF_PRIM_ROUND_BOX)
        if (any(node%params(1:3) <= 0.0_real32) .or. node%params(4) < 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
      case (SDF_PRIM_CAPSULE)
        if (node%params(7) <= 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
      case (SDF_PRIM_CYLINDER, SDF_PRIM_TORUS, SDF_PRIM_CONE)
        if (node%params(1) <= 0.0_real32 .or. node%params(2) <= 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
      case (SDF_PRIM_PLANE)
        call normalize_vec3(node%params(1:3), n_unit, ok_n)
        if (.not. ok_n) then
          status = SDF_INVALID_CSG; return
        end if
        node%params(1:3) = n_unit
      case (SDF_PRIM_OCTAHEDRON)
        if (node%params(1) <= 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
      case (SDF_PRIM_GRID)
        gidx = nint(node%params(1), kind=c_int)
        if (gidx < 0_c_int .or. abs(node%params(1) - real(gidx, real32)) > 1.0e-4_real32) then
          status = SDF_INVALID_CSG; return
        end if
        node%grid_idx = gidx
      case (SDF_OP_ONION)
        if (node%params(1) < 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
        status = SDF_OK
        return
      case (SDF_OP_ROUND, SDF_OP_INVERT, SDF_OP_UNION, SDF_OP_INTERSECT, SDF_OP_SUBTRACT)
        status = SDF_OK
        return
      case (SDF_OP_SMOOTH_UNION, SDF_OP_SMOOTH_INTERSECT, SDF_OP_SMOOTH_SUBTRACT)
        if (node%params(1) <= 0.0_real32) then
          status = SDF_INVALID_CSG; return
        end if
        status = SDF_OK
        return
      case default
        status = SDF_INVALID_CSG
        return
    end select

    call normalize_quat(raw16(4:7), node%quat, node%is_identity_rot, ok_q)
    if (.not. ok_q) then
      status = SDF_INVALID_CSG
      return
    end if
    status = SDF_OK
  end subroutine prepare_node

  pure function sd_box(q, b) result(d)
    real(real32), intent(in) :: q(3), b(3)
    real(real32) :: d, w(3), pos_w(3)
    w = abs(q) - b
    pos_w = max(w, 0.0_real32)
    d = sqrt(pos_w(1)*pos_w(1) + pos_w(2)*pos_w(2) + pos_w(3)*pos_w(3)) + min(maxval(w), 0.0_real32)
  end function sd_box

  pure function sd_cone(q, r, hh) result(d)
    ! Exact capped Y-cone centered at origin: flat base at y = -hh, apex at y = +hh.
    real(real32), intent(in) :: q(3), r, hh
    real(real32) :: d, rx, ry, e(2), pa(2), c1(2), c2(2), t, ee, s
    rx = sqrt(q(1)*q(1) + q(3)*q(3))
    ry = q(2)

    ! Closest vector to bottom base disk (0 <= rx <= r, y = -hh)
    c1 = [max(0.0_real32, rx - r), ry + hh]

    ! Closest vector to slanted side segment from apex (0, +hh) to rim (r, -hh)
    e  = [r, -2.0_real32 * hh]
    pa = [rx, ry - hh]
    ee = e(1)*e(1) + e(2)*e(2)
    t  = max(0.0_real32, min(1.0_real32, (pa(1)*e(1) + pa(2)*e(2)) / ee))
    c2 = pa - e * t

    d = sqrt(min(c1(1)*c1(1) + c1(2)*c1(2), c2(1)*c2(1) + c2(2)*c2(2)))
    if (ry >= -hh .and. (r * (ry - hh) + 2.0_real32 * hh * rx) <= 0.0_real32) then
      s = -1.0_real32
    else
      s = 1.0_real32
    end if
    d = d * s
  end function sd_cone

  pure function sd_octahedron(q, s) result(d)
    real(real32), intent(in) :: q(3), s
    real(real32) :: d, ap(3), pv(3), m, k
    ap = abs(q)
    m = ap(1) + ap(2) + ap(3) - s
    if (3.0_real32 * ap(1) < m) then
      pv = ap
    else if (3.0_real32 * ap(2) < m) then
      pv = [ap(2), ap(3), ap(1)]
    else if (3.0_real32 * ap(3) < m) then
      pv = [ap(3), ap(1), ap(2)]
    else
      d = m * INV_SQRT3
      return
    end if
    k = max(0.0_real32, min(s, 0.5_real32 * (pv(3) - pv(2) + s)))
    d = sqrt(pv(1)*pv(1) + (pv(2) - s + k)**2 + (pv(3) - k)**2)
  end function sd_octahedron

  pure function eval_prepared_primitive(p_world, node, bank) result(d)
    real(real32),                    intent(in) :: p_world(3)
    type(sdf_prepared_node_t),       intent(in) :: node
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    real(real32) :: d, q(3), a(3), b(3), pa(3), ba(3), ba2, h, rxz, dy, dx, qr
    real(real32) :: bmax(3), qc(3), dvec(3), dbox, v_in, dummy_g(3)
    integer :: g
    integer(int64) :: off0

    q = world_to_local(p_world, node)

    select case (node%opcode)
      case (SDF_PRIM_SPHERE)
        d = sqrt(q(1)*q(1) + q(2)*q(2) + q(3)*q(3)) - node%params(1)
      case (SDF_PRIM_BOX)
        d = sd_box(q, node%params(1:3))
      case (SDF_PRIM_ROUND_BOX)
        d = sd_box(q, node%params(1:3)) - node%params(4)
      case (SDF_PRIM_CAPSULE)
        a = node%params(1:3)
        b = node%params(4:6)
        pa = q - a
        ba = b - a
        ba2 = ba(1)*ba(1) + ba(2)*ba(2) + ba(3)*ba(3)
        if (ba2 > SEG_MIN_NORM_SQ) then
          h = max(0.0_real32, min(1.0_real32, (pa(1)*ba(1) + pa(2)*ba(2) + pa(3)*ba(3)) / ba2))
        else
          h = 0.0_real32
        end if
        pa = pa - ba * h
        d = sqrt(pa(1)*pa(1) + pa(2)*pa(2) + pa(3)*pa(3)) - node%params(7)
      case (SDF_PRIM_CYLINDER)
        dx = sqrt(q(1)*q(1) + q(3)*q(3)) - node%params(1)
        dy = abs(q(2)) - node%params(2)
        d = min(max(dx, dy), 0.0_real32) + &
            sqrt(max(dx, 0.0_real32)**2 + max(dy, 0.0_real32)**2)
      case (SDF_PRIM_TORUS)
        rxz = sqrt(q(1)*q(1) + q(3)*q(3))
        qr  = rxz - node%params(1)
        d   = sqrt(qr*qr + q(2)*q(2)) - node%params(2)
      case (SDF_PRIM_CONE)
        d = sd_cone(q, node%params(1), node%params(2))
      case (SDF_PRIM_PLANE)
        d = q(1)*node%params(1) + q(2)*node%params(2) + q(3)*node%params(3) - node%params(4)
      case (SDF_PRIM_OCTAHEDRON)
        d = sd_octahedron(q, node%params(1))
      case (SDF_PRIM_GRID)
        if (.not. present(bank)) then
          d = 0.0_real32
          return
        end if
        g = int(node%grid_idx) + 1
        off0 = int(bank%offsets(g), int64)
        bmax = bank%origins(:, g) + real(bank%dims(:, g) - 1, real32) * bank%spacings(:, g)
        qc = max(bank%origins(:, g), min(bmax, q))
        dvec = q - qc
        dbox = sqrt(dvec(1)*dvec(1) + dvec(2)*dvec(2) + dvec(3)*dvec(3))
        call trilinear_sample_one(bank%data, off0, bank%dims(:, g), bank%origins(:, g), &
          bank%spacings(:, g), qc, v_in, dummy_g, .false.)
        if (dbox > 0.0_real32) then
          d = sqrt(dbox*dbox + max(v_in, 0.0_real32)**2)
        else
          d = v_in
        end if
      case default
        d = 0.0_real32
    end select
  end function eval_prepared_primitive

  function eval_primitive_node_raw(prim_id, raw16, points, point_count, out_distances) result(status)
    integer(c_int), intent(in)  :: prim_id
    real(real32),   intent(in)  :: raw16(SDF_NODE_STRIDE)
    real(real32),   intent(in)  :: points(:, :)
    integer(c_int), intent(in)  :: point_count
    real(real32),   intent(out) :: out_distances(:)
    integer(c_int) :: status
    type(sdf_prepared_node_t) :: node
    integer :: i

    if (prim_id < SDF_PRIM_SPHERE .or. prim_id > SDF_PRIM_OCTAHEDRON) then
      status = SDF_INVALID_CSG; return
    end if
    if (point_count < 1_c_int .or. size(points, 1) /= 3 .or. &
        size(points, 2) < point_count .or. size(out_distances) < point_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(points(:, 1:point_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    call prepare_node(prim_id, raw16, node, status)
    if (status /= SDF_OK) return

    do i = 1, point_count
      out_distances(i) = eval_prepared_primitive(points(:, i), node)
    end do
    status = SDF_OK
  end function eval_primitive_node_raw

end module sdf_primitives
