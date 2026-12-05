module sdf_grid
  ! Cartesian SDF grid baking (column-major Fortran layout compatible with GenSDF)
  ! and trilinear scalar + analytical spatial gradient evaluation.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32, int64
  use sdf_status_codes
  use sdf_primitives, only: MAX_GRID_CELLS, sdf_prepared_node_t, sdf_grid_bank_t, &
    all_finite_1d, all_finite_2d, validate_grid_spec, grid_lin_idx, trilinear_sample_one
  use sdf_scene
  implicit none
  private

  public :: validate_grid_spec, bake_grid_f32, sample_grid_batch_f32

contains

  function bake_grid_f32(opcodes, raw_data, node_count, dims, origin, spacing, out_grid, bank) result(status)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count, dims(3)
    real(real32),                    intent(in)  :: origin(3), spacing(3)
    real(real32),                    intent(out) :: out_grid(:)
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer(c_int) :: status
    type(sdf_prepared_node_t), allocatable :: compiled(:)
    integer(int64) :: total, idx
    integer :: ix, iy, iz, nx, ny, nz
    real(real32) :: p(3)

    status = validate_grid_spec(dims, origin, spacing)
    if (status /= SDF_OK) return
    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    if (int(size(out_grid), int64) < total) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    allocate(compiled(node_count))
    call validate_and_prepare_scene(opcodes, raw_data, node_count, compiled, status, bank)
    if (status /= SDF_OK) return

    nx = dims(1); ny = dims(2); nz = dims(3)
    idx = 0_int64
    do iz = 0, nz - 1
      p(3) = origin(3) + real(iz, real32) * spacing(3)
      do iy = 0, ny - 1
        p(2) = origin(2) + real(iy, real32) * spacing(2)
        do ix = 0, nx - 1
          p(1) = origin(1) + real(ix, real32) * spacing(1)
          idx = idx + 1_int64
          out_grid(idx) = eval_prepared_scene_point(p, compiled, node_count, bank)
        end do
      end do
    end do
    status = SDF_OK
  end function bake_grid_f32

  function sample_grid_batch_f32(grid, dims, origin, spacing, points, point_count, &
      out_distances, out_gradients, write_grad) result(status)
    real(real32),   intent(in)  :: grid(:)
    integer(c_int), intent(in)  :: dims(3), point_count
    real(real32),   intent(in)  :: origin(3), spacing(3), points(:, :)
    real(real32),   intent(out) :: out_distances(:), out_gradients(:, :)
    logical,        intent(in)  :: write_grad
    integer(c_int) :: status
    integer(int64) :: total
    real(real32), allocatable :: local_pts(:, :)
    integer :: ip
    real(real32) :: g_tmp(3)

    status = validate_grid_spec(dims, origin, spacing)
    if (status /= SDF_OK) return
    total = int(dims(1), int64) * int(dims(2), int64) * int(dims(3), int64)
    if (int(size(grid), int64) < total) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_1d(grid(1:total))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (point_count < 1_c_int .or. size(points, 1) /= 3 .or. &
        size(points, 2) < point_count .or. size(out_distances) < point_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (write_grad) then
      if (size(out_gradients, 1) /= 3 .or. size(out_gradients, 2) < point_count) then
        status = SDF_INVALID_ARGUMENT; return
      end if
    end if
    if (.not. all_finite_2d(points(:, 1:point_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    allocate(local_pts(3, point_count))
    local_pts = points(:, 1:point_count)

    do ip = 1, point_count
      call trilinear_sample_one(grid, 0_int64, dims, origin, spacing, local_pts(:, ip), &
        out_distances(ip), g_tmp, write_grad)
      if (write_grad) out_gradients(:, ip) = g_tmp
    end do
    status = SDF_OK
  end function sample_grid_batch_f32

end module sdf_grid
