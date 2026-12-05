program test_sdf_grid
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32, int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sdf_core
  implicit none

  integer :: passed, failures
  passed = 0
  failures = 0

  call test_grid_bake_and_plane_exactness(passed, failures)
  call test_grid_clamping_and_validation(passed, failures)
  call test_200_random_csg_property_suite(passed, failures)

  print *, 'RESULT (grid+property): ', merge('PASS', 'FAIL', failures == 0), &
    ' (', passed, ' assertions passed, ', failures, ' failed)'
  if (failures /= 0) error stop 1

contains

  subroutine expect(cond, label, passed, failures)
    logical, intent(in) :: cond
    character(*), intent(in) :: label
    integer, intent(inout) :: passed, failures
    if (cond) then
      passed = passed + 1
      print '(a,a)', 'PASS  ', label
    else
      failures = failures + 1
      print '(a,a)', 'FAIL  ', label
    end if
  end subroutine expect

  real(real32) function next_rand01(state) result(r)
    integer(int64), intent(inout) :: state
    state = ieor(state, ishft(state, 13))
    state = ieor(state, ishft(state, -17))
    state = ieor(state, ishft(state, 5))
    r = real(iand(state, int(z'FFFFFF', int64)), real32) / real(int(z'1000000', int64), real32)
  end function next_rand01

  subroutine test_grid_bake_and_plane_exactness(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(1), dims(3), st
    real(real32)   :: nd(SDF_NODE_STRIDE, 1), org(3), spc(3), grid(9 * 7 * 5)
    real(real32)   :: pts(3, 3), d_grid(3), d_ana(3), g_grid(3, 3), n_exact(3)

    ! Linear plane: trilinear interpolation & analytical gradient must be exact to float32 precision
    n_exact = [0.26726124_real32, 0.53452248_real32, 0.80178373_real32] ! (1,2,3)/sqrt(14)
    ops(1) = SDF_PRIM_PLANE
    nd(:, 1) = sdf_make_node(params=[1.0_real32, 2.0_real32, 3.0_real32, 0.5_real32])

    dims = [9_c_int, 7_c_int, 5_c_int]
    org  = [-2.0_real32, -1.5_real32, -1.0_real32]
    spc  = [ 0.5_real32,  0.5_real32,  0.5_real32]
    st = bake_grid_f32(ops, nd, 1_c_int, dims, org, spc, grid)
    call expect(st == SDF_OK, 'bake uniform Cartesian plane grid succeeds', passed, failures)

    pts = reshape([ &
      -0.37_real32,  0.41_real32,  0.22_real32, &
       1.23_real32, -0.88_real32,  0.67_real32, &
      -1.95_real32,  1.45_real32, -0.95_real32 ], [3, 3])
    st = sample_grid_batch_f32(grid, dims, org, spc, pts, 3_c_int, d_grid, g_grid, .true.)
    call expect(st == SDF_OK, 'trilinear sample + gradient succeeds', passed, failures)
    st = eval_scene_batch_f32(ops, nd, 1_c_int, pts, 3_c_int, d_ana)
    call expect(st == SDF_OK .and. maxval(abs(d_grid - d_ana)) < 1.0e-5_real32 .and. &
                maxval(abs(g_grid(:, 1) - n_exact)) < 1.0e-5_real32 .and. &
                maxval(abs(g_grid(:, 2) - n_exact)) < 1.0e-5_real32, &
                'trilinear plane interpolation and gradient match analytic field to float32', passed, failures)
  end subroutine test_grid_bake_and_plane_exactness

  subroutine test_grid_clamping_and_validation(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(1), dims(3), st
    real(real32)   :: nd(SDF_NODE_STRIDE, 1), grid(8), org(3), spc(3), pt(3, 1), out_d(1), out_g(3, 1)

    ops(1) = SDF_PRIM_SPHERE
    nd(:, 1) = sdf_make_node(params=[0.5_real32])
    dims = [2_c_int, 2_c_int, 2_c_int]
    org  = [0.0_real32, 0.0_real32, 0.0_real32]
    spc  = [1.0_real32, 1.0_real32, 1.0_real32]
    st = bake_grid_f32(ops, nd, 1_c_int, dims, org, spc, grid)
    call expect(st == SDF_OK, 'minimal 2x2x2 grid bakes cleanly', passed, failures)

    ! Query way outside upper corner -> clamped to (1,1,1) node value sqrt(3) - 0.5
    pt(:, 1) = [99.0_real32, 99.0_real32, 99.0_real32]
    st = sample_grid_batch_f32(grid, dims, org, spc, pt, 1_c_int, out_d, out_g, .false.)
    call expect(st == SDF_OK .and. abs(out_d(1) - (sqrt(3.0_real32) - 0.5_real32)) < 1.0e-5_real32, &
                'out-of-bounds grid sample clamps cleanly to domain boundary', passed, failures)

    ! Invalid spacing rejected with output untouched
    out_d(1) = -123.0_real32
    st = sample_grid_batch_f32(grid, dims, org, [1.0_real32, 0.0_real32, 1.0_real32], pt, 1_c_int, out_d, out_g, .false.)
    call expect(st == SDF_INVALID_ARGUMENT .and. out_d(1) == -123.0_real32, &
                'zero grid spacing rejected without touching output', passed, failures)
  end subroutine test_grid_clamping_and_validation

  subroutine test_200_random_csg_property_suite(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(int64) :: seed
    integer :: trial, k
    integer(c_int) :: ops(3), st, hits(1)
    real(real32)   :: nd(SDF_NODE_STRIDE, 3), pts(3, 2), d1(2), d2(2), nrm(3, 1), ro(3, 1), rd(3, 1)
    real(real32)   :: hdist(1), hpos(3, 1), p_res(1), q(4), pos1(3), pos2(3), eps, diff_grad
    logical :: ok_all

    seed = 987654321_int64
    ok_all = .true.
    eps = 2.0e-3_real32

    do trial = 1, 200
      do k = 1, 3
        pos1(k) = (next_rand01(seed) - 0.5_real32) * 1.4_real32
        pos2(k) = (next_rand01(seed) - 0.5_real32) * 1.4_real32
      end do
      q = [0.6_real32 + next_rand01(seed), next_rand01(seed) - 0.5_real32, &
           next_rand01(seed) - 0.5_real32, next_rand01(seed) - 0.5_real32]

      ops(1) = SDF_PRIM_BOX
      nd(:, 1) = sdf_make_node(pos=pos1, quat_wxyz=q, &
        params=[0.6_real32 + next_rand01(seed), 0.5_real32 + next_rand01(seed), 0.6_real32 + next_rand01(seed)])

      ops(2) = SDF_PRIM_CAPSULE
      nd(:, 2) = sdf_make_node(pos=pos2, quat_wxyz=[1.0_real32, 0.0_real32, 0.0_real32, 0.0_real32], &
        params=[-0.7_real32, 0.1_real32, 0.0_real32, 0.7_real32, -0.1_real32, 0.2_real32, &
                0.35_real32 + 0.4_real32 * next_rand01(seed)])

      select case (mod(trial, 3))
        case (0)
          ops(3) = SDF_OP_UNION; nd(:, 3) = sdf_make_node()
        case (1)
          ops(3) = SDF_OP_SMOOTH_UNION; nd(:, 3) = sdf_make_node(params=[0.25_real32])
        case default
          ops(3) = SDF_OP_SUBTRACT; nd(:, 3) = sdf_make_node()
      end select

      pts(:, 1) = [(next_rand01(seed) - 0.5_real32) * 4.0_real32, &
                   (next_rand01(seed) - 0.5_real32) * 4.0_real32, &
                   (next_rand01(seed) - 0.5_real32) * 4.0_real32]
      pts(:, 2) = pts(:, 1)

      st = eval_scene_batch_f32(ops, nd, 3_c_int, pts, 2_c_int, d1)
      st = eval_scene_batch_f32(ops, nd, 3_c_int, pts, 2_c_int, d2)
      if (st /= SDF_OK .or. .not. all(ieee_is_finite(d1)) .or. d1(1) /= d2(1)) then
        ok_all = .false.; exit
      end if

      st = gradient_batch_f32(ops, nd, 3_c_int, pts(:, 1:1), 1_c_int, eps, nrm)
      if (st /= SDF_OK .or. abs(sqrt(dot_product(nrm(:, 1), nrm(:, 1))) - 1.0_real32) > 1.0e-3_real32) then
        ok_all = .false.; exit
      end if

      ! Lipschitz check: moving eps along normal changes SDF by at most eps (plus float32 eps)
      pts(:, 2) = pts(:, 1) + 0.05_real32 * nrm(:, 1)
      st = eval_scene_batch_f32(ops, nd, 3_c_int, pts(:, 1:2), 2_c_int, d2)
      diff_grad = abs(d2(2) - d2(1))
      if (diff_grad > 0.055_real32) then
        ok_all = .false.; exit
      end if

      ! Raymarch toward origin from outside radius 5: if hit, |sdf(hit_pos)| <= 2 * hit_epsilon
      ro(:, 1) = [0.0_real32, 0.0_real32, 5.0_real32]
      rd(:, 1) = -ro(:, 1) + pos1 * 0.5_real32
      st = raymarch_batch_f32(ops, nd, 3_c_int, ro, rd, 1_c_int, 16.0_real32, 5.0e-4_real32, &
                              96_c_int, 1.0_real32, hits, hdist, hpos, .true., .true., .true.)
      if (st /= SDF_OK) then
        ok_all = .false.; exit
      end if
      if (hits(1) == 1_c_int) then
        st = eval_scene_batch_f32(ops, nd, 3_c_int, hpos, 1_c_int, p_res)
        if (st /= SDF_OK .or. p_res(1) > 1.0e-3_real32) then
          ok_all = .false.; exit
        end if
      end if
    end do

    call expect(ok_all, '200-trial random CSG property suite (finite, deterministic, Lipschitz <= 1, hit residual)', &
                passed, failures)
  end subroutine test_200_random_csg_property_suite

end program test_sdf_grid
