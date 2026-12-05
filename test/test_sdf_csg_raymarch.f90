program test_sdf_csg_raymarch
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use sdf_core
  implicit none

  integer :: passed, failures
  passed = 0
  failures = 0

  call test_boolean_and_unary_csg(passed, failures)
  call test_smooth_csg_properties(passed, failures)
  call test_csg_validation_failures(passed, failures)
  call test_sphere_trace_normals_and_shadows(passed, failures)
  call test_raymarch_determinism(passed, failures)

  print *, 'RESULT (csg+raymarch): ', merge('PASS', 'FAIL', failures == 0), &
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

  subroutine test_boolean_and_unary_csg(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(4), st
    real(real32)   :: nd(SDF_NODE_STRIDE, 4), pts(3, 3), out(3)

    ! Hollow shell sphere (radius 2.0, thickness 0.2 -> wall in [1.8, 2.2]) minus X-half-space
    ops = [SDF_PRIM_SPHERE, SDF_OP_ONION, SDF_PRIM_PLANE, SDF_OP_SUBTRACT]
    nd(:, 1) = sdf_make_node(params=[2.0_real32])
    nd(:, 2) = sdf_make_node(params=[0.2_real32])
    nd(:, 3) = sdf_make_node(params=[1.0_real32, 0.0_real32, 0.0_real32, 0.0_real32]) ! x >= 0 is solid? Wait plane(1,0,0,0) has x<0 negative (solid)
    nd(:, 4) = sdf_make_node()

    pts = reshape([ &
      2.0_real32, 0.0_real32, 0.0_real32, & ! x>0 outside subtracted half-space, on r=2 shell -> max(-0.2, -2.0) = -0.2
      1.0_real32, 0.0_real32, 0.0_real32, & ! r=1 -> onion=0.8, -plane=-1.0 -> max(0.8, -1.0) = +0.8
     -2.0_real32, 0.0_real32, 0.0_real32 ], [3, 3]) ! x=-2 inside plane(-2<0): max(-0.2, -(-2)) = +2.0 (carved out!)
    st = eval_scene_batch_f32(ops, nd, 4_c_int, pts, 3_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) + 0.2_real32) < 1.0e-5_real32 .and. &
                abs(out(2) - 0.8_real32) < 1.0e-5_real32 .and. &
                abs(out(3) - 2.0_real32) < 1.0e-5_real32, &
                'onion shell and CSG subtraction follow exact signed set semantics', passed, failures)

    ! Invert flips interior & exterior signs cleanly
    ops(1:2) = [SDF_PRIM_SPHERE, SDF_OP_INVERT]
    nd(:, 1) = sdf_make_node(params=[1.0_real32])
    nd(:, 2) = sdf_make_node()
    pts(:, 1) = [0.0_real32, 0.0_real32, 0.0_real32] ! +1.0 after invert
    st = eval_scene_batch_f32(ops(1:2), nd(:, 1:2), 2_c_int, pts(:, 1:1), 1_c_int, out(1:1))
    call expect(st == SDF_OK .and. abs(out(1) - 1.0_real32) < 1.0e-5_real32, &
                'invert unary operator negates distance', passed, failures)
  end subroutine test_boolean_and_unary_csg

  subroutine test_smooth_csg_properties(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(3), st
    real(real32)   :: nd(SDF_NODE_STRIDE, 3), pt(3, 1), out(1)

    ! Two unit spheres centered at (-1,0,0) and (+1,0,0): touch at origin (both d=0)
    ops = [SDF_PRIM_SPHERE, SDF_PRIM_SPHERE, SDF_OP_SMOOTH_UNION]
    nd(:, 1) = sdf_make_node(pos=[-1.0_real32, 0.0_real32, 0.0_real32], params=[1.0_real32])
    nd(:, 2) = sdf_make_node(pos=[ 1.0_real32, 0.0_real32, 0.0_real32], params=[1.0_real32])
    nd(:, 3) = sdf_make_node(params=[0.8_real32])
    pt(:, 1) = [0.0_real32, 0.0_real32, 0.0_real32]
    st = eval_scene_batch_f32(ops, nd, 3_c_int, pt, 1_c_int, out)
    ! Exact formula at equal d=0: 0 - 0.25 * k = -0.20
    call expect(st == SDF_OK .and. abs(out(1) + 0.20_real32) < 1.0e-5_real32, &
                'smooth union fillets kissing surface by -k/4 cleanly', passed, failures)

    ops(3) = SDF_OP_SMOOTH_INTERSECT
    st = eval_scene_batch_f32(ops, nd, 3_c_int, pt, 1_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) - 0.20_real32) < 1.0e-5_real32, &
                'smooth intersect rounds seam cleanly by +k/4', passed, failures)

    ops(3) = SDF_OP_SMOOTH_SUBTRACT
    st = eval_scene_batch_f32(ops, nd, 3_c_int, pt, 1_c_int, out)
    call expect(st == SDF_OK .and. abs(out(1) - 0.20_real32) < 1.0e-5_real32, &
                'smooth subtract rounds seam cleanly by +k/4', passed, failures)
  end subroutine test_smooth_csg_properties

  subroutine test_csg_validation_failures(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(4), st
    real(real32)   :: nd(SDF_NODE_STRIDE, 4), pt(3, 1), out(1)
    type(sdf_prepared_node_t) :: comp(4)

    pt(:, 1) = [0.0_real32, 0.0_real32, 0.0_real32]
    out(1) = -99.0_real32
    nd = 0.0_real32
    nd(4, :) = 1.0_real32
    nd(8, :) = 1.0_real32

    ! Stack underflow: single binary union with only 1 operand
    ops(1:2) = [SDF_PRIM_SPHERE, SDF_OP_UNION]
    st = eval_scene_batch_f32(ops(1:2), nd(:, 1:2), 2_c_int, pt, 1_c_int, out)
    call expect(st == SDF_INVALID_CSG .and. out(1) == -99.0_real32, &
                'RPN stack underflow rejected with output untouched', passed, failures)

    ! Leftover items on stack (final stack /= 1)
    ops(1:2) = [SDF_PRIM_SPHERE, SDF_PRIM_SPHERE]
    call validate_and_prepare_scene(ops(1:2), nd(:, 1:2), 2_c_int, comp(1:2), st)
    call expect(st == SDF_INVALID_CSG, 'unreduced RPN stack depth /= 1 rejected', passed, failures)

    ! Smooth k <= 0 rejected
    ops(1:3) = [SDF_PRIM_SPHERE, SDF_PRIM_SPHERE, SDF_OP_SMOOTH_UNION]
    nd(8, 3) = 0.0_real32
    call validate_and_prepare_scene(ops(1:3), nd(:, 1:3), 3_c_int, comp(1:3), st)
    call expect(st == SDF_INVALID_CSG, 'smooth_union k <= 0 rejected cleanly', passed, failures)

    ! Unknown opcode rejected
    ops(1) = 999_c_int
    call validate_and_prepare_scene(ops(1:1), nd(:, 1:1), 1_c_int, comp(1:1), st)
    call expect(st == SDF_INVALID_CSG, 'unknown opcode rejected cleanly', passed, failures)
  end subroutine test_csg_validation_failures

  subroutine test_sphere_trace_normals_and_shadows(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(3), st, hits(3)
    real(real32)   :: nd(SDF_NODE_STRIDE, 3), ro(3, 3), rd(3, 3), dists(3), hpos(3, 3), nrms(3, 3)
    real(real32)   :: s_orig(3, 2), s_dir(3, 2), sh(2), nan_val

    ! Sphere r=1 at origin + plane y=-1
    ops = [SDF_PRIM_SPHERE, SDF_PRIM_PLANE, SDF_OP_UNION]
    nd(:, 1) = sdf_make_node(params=[1.0_real32])
    nd(:, 2) = sdf_make_node(params=[0.0_real32, 1.0_real32, 0.0_real32, -1.0_real32])
    nd(:, 3) = sdf_make_node()

    ro = reshape([ &
      0.0_real32, 0.0_real32, 5.0_real32, & ! ray 1 hits sphere front at (0,0,1), t=4
      0.0_real32, 4.0_real32, 0.0_real32, & ! ray 2 aims up into sky -> miss
      0.0_real32, 0.2_real32, 0.0_real32 ], [3, 3]) ! ray 3 starts inside sphere -> t=0 hit
    rd = reshape([ &
      0.0_real32, 0.0_real32, -2.0_real32, & ! unnormalized ray dir accepted & normalized
      0.0_real32, 1.0_real32,  0.0_real32, &
      1.0_real32, 0.0_real32,  0.0_real32 ], [3, 3])

    st = raymarch_batch_f32(ops, nd, 3_c_int, ro, rd, 3_c_int, 20.0_real32, 1.0e-4_real32, 128_c_int, 1.0_real32, &
                            hits, dists, hpos, .true., .true., .true.)
    call expect(st == SDF_OK .and. hits(1) == 1_c_int .and. abs(dists(1) - 4.0_real32) < 1.0e-3_real32 .and. &
                hits(2) == 0_c_int .and. abs(dists(2) - 20.0_real32) < 1.0e-5_real32 .and. &
                hits(3) == 1_c_int .and. abs(dists(3)) < 1.0e-5_real32, &
                'sphere tracing resolves hit distance, sky miss, and interior origin', passed, failures)

    ! Tetrahedron normal at hit 1 (0,0,1) should equal +Z (0,0,1)
    st = gradient_batch_f32(ops, nd, 3_c_int, hpos(:, 1:1), 1_c_int, 1.0e-3_real32, nrms(:, 1:1))
    call expect(st == SDF_OK .and. abs(nrms(3, 1) - 1.0_real32) < 1.0e-3_real32 .and. &
                sqrt(dot_product(nrms(:, 1), nrms(:, 1))) > 0.999_real32, &
                'tetrahedron gradient recovers unit normal at surface', passed, failures)

    ! Soft shadow: ground point below sphere toward overhead light (+Y) is occluded (~0); far clear point is 1
    s_orig(:, 1) = [0.0_real32, -0.95_real32, 0.0_real32] ! occluded? No sphere starts at y=-1; wait try (0, -0.98) or look along +X from (-3,0,0)
    s_orig(:, 1) = [-2.5_real32, 0.0_real32, 0.0_real32] ! pointing +X through sphere at origin -> occluded!
    s_orig(:, 2) = [ 0.0_real32, 0.0_real32, 5.0_real32] ! pointing +Y clear sky -> unoccluded (1.0)!
    s_dir(:, 1)  = [ 1.0_real32, 0.0_real32, 0.0_real32]
    s_dir(:, 2)  = [ 0.0_real32, 1.0_real32, 0.0_real32]
    st = soft_shadow_batch_f32(ops, nd, 3_c_int, s_orig, s_dir, 2_c_int, 0.05_real32, 10.0_real32, &
                               8.0_real32, 1.0e-3_real32, 64_c_int, sh)
    call expect(st == SDF_OK .and. sh(1) < 1.0e-4_real32 .and. abs(sh(2) - 1.0_real32) < 1.0e-5_real32, &
                'soft shadow returns 0 in umbra and 1 in clear sky', passed, failures)

    ! Alias-safe gradient test & NaN untouched guard
    ro(:, 1) = hpos(:, 1)
    st = gradient_batch_f32(ops, nd, 3_c_int, ro(:, 1:1), 1_c_int, 1.0e-3_real32, ro(:, 1:1))
    call expect(st == SDF_OK .and. abs(ro(3, 1) - 1.0_real32) < 1.0e-3_real32, &
                'in-place gradient computation works safely when aliased', passed, failures)

    nan_val = ieee_value(0.0_real32, ieee_quiet_nan)
    hits(1) = -77_c_int
    st = raymarch_batch_f32(ops, nd, 3_c_int, ro(:, 1:1), rd(:, 1:1), 1_c_int, nan_val, 1.0e-3_real32, &
                            32_c_int, 1.0_real32, hits(1:1), dists(1:1), hpos(:, 1:1), .true., .false., .false.)
    call expect(st == SDF_INVALID_ARGUMENT .and. hits(1) == -77_c_int, &
                'NaN max_distance leaves raymarch output untouched', passed, failures)
  end subroutine test_sphere_trace_normals_and_shadows

  subroutine test_raymarch_determinism(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(3), st1, st2, h1(4), h2(4)
    real(real32)   :: nd(SDF_NODE_STRIDE, 3), ro(3, 4), rd(3, 4), d1(4), d2(4), p1(3, 4), p2(3, 4)
    integer(c_int) :: bits1(4), bits2(4)

    ops = [SDF_PRIM_BOX, SDF_PRIM_TORUS, SDF_OP_SMOOTH_UNION]
    nd(:, 1) = sdf_make_node(params=[0.8_real32, 0.8_real32, 0.8_real32])
    nd(:, 2) = sdf_make_node(params=[1.1_real32, 0.3_real32])
    nd(:, 3) = sdf_make_node(params=[0.25_real32])

    ro = reshape([-2.0_real32, 0.3_real32, 4.0_real32,  0.5_real32, 1.2_real32, 4.0_real32, &
                   3.5_real32, 3.5_real32, 4.0_real32, -0.1_real32,-0.2_real32, 4.0_real32], [3, 4])
    rd = reshape([ 0.4_real32,-0.1_real32,-1.0_real32, -0.1_real32,-0.3_real32,-1.0_real32, &
                   0.0_real32, 0.0_real32,-1.0_real32,  0.0_real32, 0.0_real32,-1.0_real32], [3, 4])

    st1 = raymarch_batch_f32(ops, nd, 3_c_int, ro, rd, 4_c_int, 16.0_real32, 1.0e-4_real32, 96_c_int, 1.0_real32, &
                             h1, d1, p1, .true., .true., .true.)
    st2 = raymarch_batch_f32(ops, nd, 3_c_int, ro, rd, 4_c_int, 16.0_real32, 1.0e-4_real32, 96_c_int, 1.0_real32, &
                             h2, d2, p2, .true., .true., .true.)
    bits1 = transfer(d1, bits1)
    bits2 = transfer(d2, bits2)
    call expect(st1 == SDF_OK .and. st2 == SDF_OK .and. all(h1 == h2) .and. all(bits1 == bits2), &
                'raymarch distances and hits are bitwise identical across repeated runs', passed, failures)
  end subroutine test_raymarch_determinism

end program test_sdf_csg_raymarch
