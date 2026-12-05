module sdf_scene
  ! Reverse-Polish CSG scene validation, deterministic stack evaluation,
  ! tetrahedron surface normals, Hart sphere tracing, and soft penumbra shadows.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sdf_status_codes
  use sdf_primitives
  implicit none
  private

  public :: validate_and_prepare_scene, eval_prepared_scene_point
  public :: eval_scene_batch_f32, gradient_batch_f32
  public :: raymarch_batch_f32, soft_shadow_batch_f32

contains

  pure function smooth_min(a, b, k) result(res)
    real(real32), intent(in) :: a, b, k
    real(real32) :: res, h
    h = max(k - abs(a - b), 0.0_real32) / k
    res = min(a, b) - h * h * k * 0.25_real32
  end function smooth_min

  pure subroutine validate_and_prepare_scene(opcodes, raw_data, node_count, compiled, status, bank)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count
    type(sdf_prepared_node_t),       intent(out) :: compiled(:)
    integer(c_int),                  intent(out) :: status
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer :: i, depth
    integer(c_int) :: st_n, n_grids

    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (size(opcodes) < node_count .or. size(raw_data, 1) /= SDF_NODE_STRIDE .or. &
        size(raw_data, 2) < node_count .or. size(compiled) < node_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(raw_data(:, 1:node_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    n_grids = 0_c_int
    if (present(bank)) n_grids = bank%grid_count

    depth = 0
    do i = 1, node_count
      call prepare_node(opcodes(i), raw_data(:, i), compiled(i), st_n)
      if (st_n /= SDF_OK) then
        status = st_n
        return
      end if

      select case (opcodes(i))
        case (SDF_PRIM_SPHERE:SDF_PRIM_OCTAHEDRON)
          depth = depth + 1
          if (depth > SDF_MAX_STACK) then
            status = SDF_INVALID_CSG; return
          end if
        case (SDF_PRIM_GRID)
          if (compiled(i)%grid_idx < 0_c_int .or. compiled(i)%grid_idx >= n_grids) then
            status = SDF_INVALID_CSG; return
          end if
          depth = depth + 1
          if (depth > SDF_MAX_STACK) then
            status = SDF_INVALID_CSG; return
          end if
        case (SDF_OP_ONION:SDF_OP_INVERT)
          if (depth < 1) then
            status = SDF_INVALID_CSG; return
          end if
        case (SDF_OP_UNION:SDF_OP_SMOOTH_SUBTRACT)
          if (depth < 2) then
            status = SDF_INVALID_CSG; return
          end if
          depth = depth - 1
        case default
          status = SDF_INVALID_CSG; return
      end select
    end do

    if (depth /= 1) then
      status = SDF_INVALID_CSG
      return
    end if
    status = SDF_OK
  end subroutine validate_and_prepare_scene

  pure function eval_prepared_scene_point(p_world, compiled, node_count, bank) result(dist)
    real(real32),                    intent(in) :: p_world(3)
    type(sdf_prepared_node_t),       intent(in) :: compiled(:)
    integer(c_int),                  intent(in) :: node_count
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    real(real32) :: dist
    real(real32) :: stk(SDF_MAX_STACK), lhs, rhs, k
    integer :: i, sp

    sp = 0
    do i = 1, node_count
      select case (compiled(i)%opcode)
        case (SDF_PRIM_SPHERE:SDF_PRIM_OCTAHEDRON, SDF_PRIM_GRID)
          sp = sp + 1
          stk(sp) = eval_prepared_primitive(p_world, compiled(i), bank)
        case (SDF_OP_ONION)
          stk(sp) = abs(stk(sp)) - compiled(i)%params(1)
        case (SDF_OP_ROUND)
          stk(sp) = stk(sp) - compiled(i)%params(1)
        case (SDF_OP_INVERT)
          stk(sp) = -stk(sp)
        case (SDF_OP_UNION)
          rhs = stk(sp); sp = sp - 1; lhs = stk(sp)
          stk(sp) = min(lhs, rhs)
        case (SDF_OP_INTERSECT)
          rhs = stk(sp); sp = sp - 1; lhs = stk(sp)
          stk(sp) = max(lhs, rhs)
        case (SDF_OP_SUBTRACT)
          rhs = stk(sp); sp = sp - 1; lhs = stk(sp)
          stk(sp) = max(lhs, -rhs)
        case (SDF_OP_SMOOTH_UNION)
          rhs = stk(sp); sp = sp - 1; lhs = stk(sp)
          stk(sp) = smooth_min(lhs, rhs, compiled(i)%params(1))
        case (SDF_OP_SMOOTH_INTERSECT)
          rhs = stk(sp); sp = sp - 1; lhs = stk(sp)
          k = compiled(i)%params(1)
          stk(sp) = -smooth_min(-lhs, -rhs, k)
        case (SDF_OP_SMOOTH_SUBTRACT)
          rhs = stk(sp); sp = sp - 1; lhs = stk(sp)
          k = compiled(i)%params(1)
          stk(sp) = -smooth_min(-lhs, rhs, k)
      end select
    end do
    dist = stk(1)
  end function eval_prepared_scene_point

  function eval_scene_batch_f32(opcodes, raw_data, node_count, points, point_count, out_distances, bank) result(status)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count
    real(real32),                    intent(in)  :: points(:, :)
    integer(c_int),                  intent(in)  :: point_count
    real(real32),                    intent(out) :: out_distances(:)
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer(c_int) :: status
    type(sdf_prepared_node_t), allocatable :: compiled(:)
    integer :: i

    if (point_count < 1_c_int .or. size(points, 1) /= 3 .or. &
        size(points, 2) < point_count .or. size(out_distances) < point_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(points(:, 1:point_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    allocate(compiled(node_count))
    call validate_and_prepare_scene(opcodes, raw_data, node_count, compiled, status, bank)
    if (status /= SDF_OK) return

    do i = 1, point_count
      out_distances(i) = eval_prepared_scene_point(points(:, i), compiled, node_count, bank)
    end do
    status = SDF_OK
  end function eval_scene_batch_f32

  pure function normal_tetrahedron_point(p_world, compiled, node_count, eps, bank) result(nrm)
    real(real32),                    intent(in) :: p_world(3), eps
    type(sdf_prepared_node_t),       intent(in) :: compiled(:)
    integer(c_int),                  intent(in) :: node_count
    type(sdf_grid_bank_t), optional, intent(in) :: bank
    real(real32) :: nrm(3), g(3), nsq
    real(real32), parameter :: E(3, 4) = reshape([ &
       1.0_real32, -1.0_real32, -1.0_real32, &
      -1.0_real32, -1.0_real32,  1.0_real32, &
      -1.0_real32,  1.0_real32, -1.0_real32, &
       1.0_real32,  1.0_real32,  1.0_real32 ], [3, 4])
    real(real32) :: d1, d2, d3, d4

    d1 = eval_prepared_scene_point(p_world + eps * E(:, 1), compiled, node_count, bank)
    d2 = eval_prepared_scene_point(p_world + eps * E(:, 2), compiled, node_count, bank)
    d3 = eval_prepared_scene_point(p_world + eps * E(:, 3), compiled, node_count, bank)
    d4 = eval_prepared_scene_point(p_world + eps * E(:, 4), compiled, node_count, bank)
    g  = E(:, 1)*d1 + E(:, 2)*d2 + E(:, 3)*d3 + E(:, 4)*d4
    nsq = g(1)*g(1) + g(2)*g(2) + g(3)*g(3)
    if (nsq > 1.0e-20_real32) then
      nrm = g / sqrt(nsq)
    else
      nrm = [0.0_real32, 1.0_real32, 0.0_real32]
    end if
  end function normal_tetrahedron_point

  function gradient_batch_f32(opcodes, raw_data, node_count, points, point_count, eps, out_normals, bank) result(status)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count
    real(real32),                    intent(in)  :: points(:, :)
    integer(c_int),                  intent(in)  :: point_count
    real(real32),                    intent(in)  :: eps
    real(real32),                    intent(out) :: out_normals(:, :)
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer(c_int) :: status
    type(sdf_prepared_node_t), allocatable :: compiled(:)
    real(real32), allocatable :: local_pts(:, :)
    integer :: i

    if (.not. ieee_is_finite(eps) .or. eps <= 0.0_real32) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (point_count < 1_c_int .or. size(points, 1) /= 3 .or. size(points, 2) < point_count .or. &
        size(out_normals, 1) /= 3 .or. size(out_normals, 2) < point_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(points(:, 1:point_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    allocate(compiled(node_count))
    call validate_and_prepare_scene(opcodes, raw_data, node_count, compiled, status, bank)
    if (status /= SDF_OK) return

    allocate(local_pts(3, point_count))
    local_pts = points(:, 1:point_count)
    do i = 1, point_count
      out_normals(:, i) = normal_tetrahedron_point(local_pts(:, i), compiled, node_count, eps, bank)
    end do
    status = SDF_OK
  end function gradient_batch_f32

  function raymarch_batch_f32(opcodes, raw_data, node_count, origins, dirs, ray_count, &
      max_distance, hit_epsilon, max_steps, step_scale, &
      out_hits, out_distances, out_positions, write_hits, write_dist, write_pos, bank) result(status)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count
    real(real32),                    intent(in)  :: origins(:, :), dirs(:, :)
    integer(c_int),                  intent(in)  :: ray_count, max_steps
    real(real32),                    intent(in)  :: max_distance, hit_epsilon, step_scale
    integer(c_int),                  intent(out) :: out_hits(:)
    real(real32),                    intent(out) :: out_distances(:), out_positions(:, :)
    logical,                         intent(in)  :: write_hits, write_dist, write_pos
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer(c_int) :: status
    type(sdf_prepared_node_t), allocatable :: compiled(:)
    real(real32), allocatable :: dirs_unit(:, :), local_orig(:, :)
    logical :: ok_d
    integer :: i, s
    real(real32) :: t, d, p(3)

    if (.not. (ieee_is_finite(max_distance) .and. ieee_is_finite(hit_epsilon) .and. &
               ieee_is_finite(step_scale))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (ray_count < 1_c_int .or. max_steps < 1_c_int .or. &
        max_distance <= 0.0_real32 .or. hit_epsilon <= 0.0_real32 .or. &
        step_scale <= 0.0_real32 .or. step_scale > 1.0_real32) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. (write_hits .or. write_dist .or. write_pos)) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (size(origins, 1) /= 3 .or. size(origins, 2) < ray_count .or. &
        size(dirs, 1) /= 3 .or. size(dirs, 2) < ray_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(origins(:, 1:ray_count)) .or. &
        .not. all_finite_2d(dirs(:, 1:ray_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    allocate(dirs_unit(3, ray_count))
    do i = 1, ray_count
      call normalize_vec3(dirs(:, i), dirs_unit(:, i), ok_d)
      if (.not. ok_d) then
        status = SDF_INVALID_ARGUMENT; return
      end if
    end do

    allocate(compiled(node_count))
    call validate_and_prepare_scene(opcodes, raw_data, node_count, compiled, status, bank)
    if (status /= SDF_OK) return

    allocate(local_orig(3, ray_count))
    local_orig = origins(:, 1:ray_count)

    do i = 1, ray_count
      t = 0.0_real32
      s = 0
      do
        s = s + 1
        p = local_orig(:, i) + t * dirs_unit(:, i)
        d = eval_prepared_scene_point(p, compiled, node_count, bank)
        if (d <= hit_epsilon) then
          if (write_hits) out_hits(i) = 1_c_int
          if (write_dist) out_distances(i) = t
          if (write_pos)  out_positions(:, i) = p
          exit
        end if
        t = t + d * step_scale
        if (s >= max_steps .or. t >= max_distance) then
          t = max_distance
          if (write_hits) out_hits(i) = 0_c_int
          if (write_dist) out_distances(i) = t
          if (write_pos)  out_positions(:, i) = local_orig(:, i) + t * dirs_unit(:, i)
          exit
        end if
      end do
    end do
    status = SDF_OK
  end function raymarch_batch_f32

  function soft_shadow_batch_f32(opcodes, raw_data, node_count, origins, dirs, ray_count, &
      min_t, max_t, sharpness_k, hit_epsilon, max_steps, out_shadows, bank) result(status)
    integer(c_int),                  intent(in)  :: opcodes(:)
    real(real32),                    intent(in)  :: raw_data(:, :)
    integer(c_int),                  intent(in)  :: node_count
    real(real32),                    intent(in)  :: origins(:, :), dirs(:, :)
    integer(c_int),                  intent(in)  :: ray_count, max_steps
    real(real32),                    intent(in)  :: min_t, max_t, sharpness_k, hit_epsilon
    real(real32),                    intent(out) :: out_shadows(:)
    type(sdf_grid_bank_t), optional, intent(in)  :: bank
    integer(c_int) :: status
    type(sdf_prepared_node_t), allocatable :: compiled(:)
    real(real32), allocatable :: dirs_unit(:, :)
    logical :: ok_d
    integer :: i, s
    real(real32) :: t, d, sh

    if (.not. (ieee_is_finite(min_t) .and. ieee_is_finite(max_t) .and. &
               ieee_is_finite(sharpness_k) .and. ieee_is_finite(hit_epsilon))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (ray_count < 1_c_int .or. max_steps < 1_c_int .or. min_t < 0.0_real32 .or. &
        max_t <= min_t .or. sharpness_k <= 0.0_real32 .or. hit_epsilon <= 0.0_real32) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (size(origins, 1) /= 3 .or. size(origins, 2) < ray_count .or. &
        size(dirs, 1) /= 3 .or. size(dirs, 2) < ray_count .or. &
        size(out_shadows) < ray_count) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (.not. all_finite_2d(origins(:, 1:ray_count)) .or. &
        .not. all_finite_2d(dirs(:, 1:ray_count))) then
      status = SDF_INVALID_ARGUMENT; return
    end if
    if (node_count < 1_c_int .or. node_count > SDF_MAX_NODES) then
      status = SDF_INVALID_ARGUMENT; return
    end if

    allocate(dirs_unit(3, ray_count))
    do i = 1, ray_count
      call normalize_vec3(dirs(:, i), dirs_unit(:, i), ok_d)
      if (.not. ok_d) then
        status = SDF_INVALID_ARGUMENT; return
      end if
    end do

    allocate(compiled(node_count))
    call validate_and_prepare_scene(opcodes, raw_data, node_count, compiled, status, bank)
    if (status /= SDF_OK) return

    do i = 1, ray_count
      sh = 1.0_real32
      t = min_t
      do s = 1, max_steps
        d = eval_prepared_scene_point(origins(:, i) + t * dirs_unit(:, i), compiled, node_count, bank)
        if (d < hit_epsilon) then
          sh = 0.0_real32
          exit
        end if
        sh = min(sh, sharpness_k * d / max(t, 1.0e-5_real32))
        t = t + max(d, hit_epsilon)
        if (t >= max_t) exit
      end do
      out_shadows(i) = max(0.0_real32, min(1.0_real32, sh))
    end do
    status = SDF_OK
  end function soft_shadow_batch_f32

end module sdf_scene
