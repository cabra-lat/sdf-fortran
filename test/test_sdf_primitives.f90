program test_sdf_primitives
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf
  use sdf_core
  implicit none

  integer :: passed, failures
  passed = 0
  failures = 0

  call test_sphere_and_plane(passed, failures)
  call test_box_and_round_box(passed, failures)
  call test_capsule_cylinder_torus_cone_octa(passed, failures)
  call test_rigid_transform_invariance(passed, failures)
  call test_invalid_and_nonfinite_inputs(passed, failures)

  print *, 'RESULT (primitives): ', merge('PASS', 'FAIL', failures == 0), &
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

  subroutine test_sphere_and_plane(passed, failures)
    integer, intent(inout) :: passed, failures
    real(real32) :: node(SDF_NODE_STRIDE), pts(3, 4), out(4)
    integer(c_int) :: st

    node = sdf_make_node(pos=[1.0_real32, 2.0_real32, -1.0_real32], params=[2.5_real32])
    pts = reshape([ &
      1.0_real32, 2.0_real32, -1.0_real32, & ! center -> -2.5
      4.5_real32, 2.0_real32, -1.0_real32, & ! +1.0 outside on +X
      1.0_real32, 4.5_real32, -1.0_real32, & ! on surface -> 0.0
      1.0_real32, 2.0_real32,  1.5_real32 ], [3, 4]) ! on surface -> 0.0
    st = eval_primitive_node_raw(SDF_PRIM_SPHERE, node, pts, 4_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) + 2.5_real32) < 1.0e-5_real32 .and. &
                abs(out(2) - 1.0_real32) < 1.0e-5_real32 .and. &
                abs(out(3)) < 1.0e-5_real32 .and. abs(out(4)) < 1.0e-5_real32, &
                'sphere exact inside/outside/boundary', passed, failures)

    node = sdf_make_node(params=[0.0_real32, 3.0_real32, 4.0_real32, 2.0_real32]) ! norm=5, y*0.6+z*0.8 - 2
    pts(:, 1) = [0.0_real32, 3.0_real32, 4.0_real32] ! (0*0 + 1.8 + 3.2) - 2 = +3.0
    pts(:, 2) = [0.0_real32, 0.0_real32, 0.0_real32] ! -2.0
    st = eval_primitive_node_raw(SDF_PRIM_PLANE, node, pts(:, 1:2), 2_c_int, out(1:2))
    call expect(st == SDF_OK .and. abs(out(1) - 3.0_real32) < 1.0e-5_real32 .and. &
                abs(out(2) + 2.0_real32) < 1.0e-5_real32, &
                'plane normalizes direction and computes signed offset', passed, failures)
  end subroutine test_sphere_and_plane

  subroutine test_box_and_round_box(passed, failures)
    integer, intent(inout) :: passed, failures
    real(real32) :: node(SDF_NODE_STRIDE), pts(3, 4), out(4)
    integer(c_int) :: st

    node = sdf_make_node(params=[2.0_real32, 1.0_real32, 3.0_real32])
    pts = reshape([ &
      0.0_real32, 0.0_real32, 0.0_real32, & ! interior depth = -1.0
      5.0_real32, 5.0_real32, 3.0_real32, & ! corner dx=3, dy=4, dz=0 -> +5.0
      2.0_real32, 0.5_real32, 1.0_real32, & ! face -> 0.0
      1.5_real32, 0.8_real32, 2.5_real32 ], [3, 4]) ! closest face y -> -0.2
    st = eval_primitive_node_raw(SDF_PRIM_BOX, node, pts, 4_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) + 1.0_real32) < 1.0e-5_real32 .and. &
                abs(out(2) - 5.0_real32) < 1.0e-5_real32 .and. &
                abs(out(3)) < 1.0e-5_real32 .and. abs(out(4) + 0.2_real32) < 1.0e-5_real32, &
                'box exact interior & exterior Euclidean distances', passed, failures)

    node = sdf_make_node(params=[2.0_real32, 1.0_real32, 3.0_real32, 0.25_real32])
    pts(:, 1) = [2.0_real32, 1.0_real32, 3.0_real32] ! inner corner -> -0.25
    pts(:, 2) = [5.0_real32, 5.0_real32, 3.0_real32] ! 5.0 - 0.25 = 4.75
    st = eval_primitive_node_raw(SDF_PRIM_ROUND_BOX, node, pts(:, 1:2), 2_c_int, out(1:2))
    call expect(st == SDF_OK .and. abs(out(1) + 0.25_real32) < 1.0e-5_real32 .and. &
                abs(out(2) - 4.75_real32) < 1.0e-5_real32, &
                'round_box matches dilated box SDF', passed, failures)
  end subroutine test_box_and_round_box

  subroutine test_capsule_cylinder_torus_cone_octa(passed, failures)
    integer, intent(inout) :: passed, failures
    real(real32) :: node(SDF_NODE_STRIDE), pts(3, 4), out(4)
    integer(c_int) :: st

    ! Capsule segment along X [-2, +2], r=0.5
    node = sdf_make_node(params=[-2.0_real32, 0.0_real32, 0.0_real32, 2.0_real32, 0.0_real32, 0.0_real32, 0.5_real32])
    pts = reshape([ &
      0.5_real32,  1.5_real32, 0.0_real32, & ! mid segment dist 1.5 - 0.5 = 1.0
      5.0_real32,  4.0_real32, 0.0_real32, & ! endpoint (2,0,0) delta=(3,4,0) -> 5.0 - 0.5 = 4.5
      0.0_real32,  0.0_real32, 0.0_real32, & ! core -> -0.5
      0.0_real32,  0.5_real32, 0.0_real32 ], [3, 4]) ! on cap -> 0
    st = eval_primitive_node_raw(SDF_PRIM_CAPSULE, node, pts, 4_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) - 1.0_real32) < 1.0e-5_real32 .and. &
                abs(out(2) - 4.5_real32) < 1.0e-5_real32 .and. &
                abs(out(3) + 0.5_real32) < 1.0e-5_real32 .and. abs(out(4)) < 1.0e-5_real32, &
                'capsule exact distance along body and end caps', passed, failures)

    ! Degenerate zero-length capsule behaves cleanly as a sphere at a
    node = sdf_make_node(params=[1.0_real32, 0.0_real32, 0.0_real32, 1.0_real32, 0.0_real32, 0.0_real32, 0.5_real32])
    pts(:, 1) = [3.0_real32, 0.0_real32, 0.0_real32]
    st = eval_primitive_node_raw(SDF_PRIM_CAPSULE, node, pts(:, 1:1), 1_c_int, out(1:1))
    call expect(st == SDF_OK .and. abs(out(1) - 1.5_real32) < 1.0e-5_real32, &
                'degenerate zero-length capsule reduces cleanly to sphere', passed, failures)

    ! Cylinder r=2, hh=3
    node = sdf_make_node(params=[2.0_real32, 3.0_real32])
    pts = reshape([ &
      5.0_real32, 7.0_real32, 0.0_real32, & ! rim corner (3,4) -> +5.0
      0.0_real32, 2.5_real32, 0.0_real32, & ! top cap interior -> -0.5
      2.0_real32, 0.0_real32, 0.0_real32, & ! side -> 0.0
      0.0_real32, 5.0_real32, 0.0_real32 ], [3, 4]) ! above top cap -> +2.0
    st = eval_primitive_node_raw(SDF_PRIM_CYLINDER, node, pts, 4_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) - 5.0_real32) < 1.0e-5_real32 .and. &
                abs(out(2) + 0.5_real32) < 1.0e-5_real32 .and. &
                abs(out(3)) < 1.0e-5_real32 .and. abs(out(4) - 2.0_real32) < 1.0e-5_real32, &
                'cylinder exact rim/cap/interior distances', passed, failures)

    ! Torus major=3, minor=0.5
    node = sdf_make_node(params=[3.0_real32, 0.5_real32])
    pts(:, 1) = [3.0_real32, 1.0_real32, 0.0_real32] ! directly above ring -> 1.0 - 0.5 = 0.5
    pts(:, 2) = [3.0_real32, 0.0_real32, 0.0_real32] ! tube centerline -> -0.5
    pts(:, 3) = [0.0_real32, 0.0_real32, 0.0_real32] ! hole center -> 3.0 - 0.5 = 2.5
    st = eval_primitive_node_raw(SDF_PRIM_TORUS, node, pts(:, 1:3), 3_c_int, out(1:3))
    call expect(st == SDF_OK .and. abs(out(1) - 0.5_real32) < 1.0e-5_real32 .and. &
                abs(out(2) + 0.5_real32) < 1.0e-5_real32 .and. &
                abs(out(3) - 2.5_real32) < 1.0e-5_real32, &
                'torus exact ring/centerline/hole distances', passed, failures)

    ! Cone r=3, hh=2 (apex y=+2, base y=-2 radius 3 -> slope 3/4, perp sin=4/5, cos=3/5)
    node = sdf_make_node(params=[3.0_real32, 2.0_real32])
    pts(:, 1) = [0.0_real32,  3.5_real32, 0.0_real32] ! above apex -> +1.5
    pts(:, 2) = [0.0_real32, -3.0_real32, 0.0_real32] ! below base -> +1.0
    pts(:, 3) = [0.0_real32, -1.5_real32, 0.0_real32] ! inside near base -> -0.5
    pts(:, 4) = [6.0_real32, -2.0_real32, 0.0_real32] ! outside base rim -> +3.0
    st = eval_primitive_node_raw(SDF_PRIM_CONE, node, pts, 4_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) - 1.5_real32) < 1.0e-5_real32 .and. &
                abs(out(2) - 1.0_real32) < 1.0e-5_real32 .and. &
                abs(out(3) + 0.5_real32) < 1.0e-5_real32 .and. abs(out(4) - 3.0_real32) < 1.0e-5_real32, &
                'cone exact apex/base/interior/rim distances', passed, failures)

    ! Octahedron s=2
    node = sdf_make_node(params=[2.0_real32])
    pts(:, 1) = [2.0_real32, 0.0_real32, 0.0_real32] ! tip -> 0
    pts(:, 2) = [3.5_real32, 0.0_real32, 0.0_real32] ! outside tip -> +1.5
    pts(:, 3) = [0.0_real32, 0.0_real32, 0.0_real32] ! origin -> -2 / sqrt(3)
    st = eval_primitive_node_raw(SDF_PRIM_OCTAHEDRON, node, pts(:, 1:3), 3_c_int, out(1:3))
    call expect(st == SDF_OK .and. abs(out(1)) < 1.0e-5_real32 .and. &
                abs(out(2) - 1.5_real32) < 1.0e-5_real32 .and. &
                abs(out(3) + 2.0_real32 / sqrt(3.0_real32)) < 1.0e-4_real32, &
                'octahedron exact tip/exterior/center distances', passed, failures)
  end subroutine test_capsule_cylinder_torus_cone_octa

  subroutine test_rigid_transform_invariance(passed, failures)
    integer, intent(inout) :: passed, failures
    real(real32) :: node(SDF_NODE_STRIDE), pts(3, 2), out(2), ang, q(4)
    integer(c_int) :: st

    ! Rotate box (hx=3, hy=1, hz=1) by +90 deg around Z at translation (10, -4, 2)
    ! Long axis becomes Y: width 1 along X, height 3 along Y.
    ! Point (12, -4, 2) is shifted (+2, 0, 0) in world -> local (0, -2, 0) -> dist from X-face = 2-1 = +1!
    ! Note also unnormalized quaternion [2*cos, 0, 0, 2*sin] must work cleanly.
    ang = 0.25_real32 * 3.14159265_real32 ! half angle = 45 deg
    q = [2.0_real32 * cos(ang), 0.0_real32, 0.0_real32, 2.0_real32 * sin(ang)]
    node = sdf_make_node(pos=[10.0_real32, -4.0_real32, 2.0_real32], quat_wxyz=q, &
                         params=[3.0_real32, 1.0_real32, 1.0_real32])
    pts(:, 1) = [12.0_real32, -4.0_real32, 2.0_real32] ! -> +1.0
    pts(:, 2) = [10.0_real32, -2.0_real32, 2.0_real32] ! -> -1.0 (inside rotated long axis)
    st = eval_primitive_node_raw(SDF_PRIM_BOX, node, pts, 2_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) - 1.0_real32) < 1.0e-5_real32 .and. &
                abs(out(2) + 1.0_real32) < 1.0e-5_real32, &
                'rigid transform with unnormalized (w,x,y,z) quaternion preserves distances', passed, failures)
  end subroutine test_rigid_transform_invariance

  subroutine test_invalid_and_nonfinite_inputs(passed, failures)
    integer, intent(inout) :: passed, failures
    real(real32) :: node(SDF_NODE_STRIDE), pts(3, 1), out(1), nan_val, inf_val
    integer(c_int) :: st

    nan_val = ieee_value(0.0_real32, ieee_quiet_nan)
    inf_val = ieee_value(0.0_real32, ieee_positive_inf)
    pts(:, 1) = [0.0_real32, 0.0_real32, 0.0_real32]
    out(1) = 42.5_real32

    ! NaN point rejected, output untouched
    node = sdf_make_node(params=[1.0_real32])
    pts(2, 1) = nan_val
    st = eval_primitive_node_raw(SDF_PRIM_SPHERE, node, pts, 1_c_int, out)
    call expect(st == SDF_INVALID_ARGUMENT .and. out(1) == 42.5_real32, &
                'NaN query point rejected without touching output', passed, failures)

    ! Inf parameter rejected, output untouched
    pts(:, 1) = [0.0_real32, 0.0_real32, 0.0_real32]
    node(1) = inf_val
    st = eval_primitive_node_raw(SDF_PRIM_SPHERE, node, pts, 1_c_int, out)
    call expect(st == SDF_INVALID_ARGUMENT .and. out(1) == 42.5_real32, &
                'Inf node transform rejected without touching output', passed, failures)

    ! Zero quaternion rejected
    node = sdf_make_node(quat_wxyz=[0.0_real32, 0.0_real32, 0.0_real32, 0.0_real32], params=[1.0_real32])
    st = eval_primitive_node_raw(SDF_PRIM_SPHERE, node, pts, 1_c_int, out)
    call expect(st == SDF_INVALID_CSG .and. out(1) == 42.5_real32, &
                'zero quaternion rejected with SDF_INVALID_CSG', passed, failures)

    ! Non-positive sphere radius rejected
    node = sdf_make_node(params=[0.0_real32])
    st = eval_primitive_node_raw(SDF_PRIM_SPHERE, node, pts, 1_c_int, out)
    call expect(st == SDF_INVALID_CSG .and. out(1) == 42.5_real32, &
                'non-positive primitive parameter rejected with SDF_INVALID_CSG', passed, failures)
  end subroutine test_invalid_and_nonfinite_inputs

end program test_sdf_primitives
