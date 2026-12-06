program test_ps2_sdf
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t
  use, intrinsic :: iso_fortran_env, only: real32
  use sdf_core
  use ps2_sdf
  implicit none

  integer :: passed, failures
  passed = 0
  failures = 0

  call test_validation_guards(passed, failures)
  call test_parity_with_sdf_core(passed, failures)
  call test_lut_grid_parity(passed, failures)
  call test_impostor_and_orb_renderers(passed, failures)
  call test_surface_nets_extract(passed, failures)

  print *, 'RESULT (ps2_sdf): ', merge('PASS', 'FAIL', failures == 0), &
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

  subroutine test_validation_guards(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(1), st
    real(real32) :: raw(SDF_NODE_STRIDE, 1), mats(1), pts(3, 2), dists(2)
    real(real32) :: ro(3), dir_c(3), rgt_c(3), upv_c(3), ldir(3), cen(3)
    integer(c_int32_t) :: rgba(16 * 16)
    type(ps2_sdf_scene_t) :: sc

    raw = 0.0_real32
    raw(4, 1) = 1.0_real32
    raw(8, 1) = 0.5_real32
    ops(1) = SDF_PRIM_SPHERE
    mats(1) = 1.0_real32

    call ps2_sdf_prepare(ops, raw, mats, 0_c_int, sc, st)
    call expect(st == SDF_INVALID_ARGUMENT, 'prepare rejects node_count == 0', passed, failures)

    call ps2_sdf_prepare(ops, raw, mats, 1_c_int, sc, st)
    call expect(st == SDF_OK .and. sc%node_count == 1, 'prepare compiles valid scene', passed, failures)

    pts = 0.0_real32
    call ps2_sdf_eval_batch(pts, 0_c_int, sc, dists, st)
    call expect(st == SDF_INVALID_ARGUMENT, 'eval_batch rejects count == 0', passed, failures)

    ro = [0.0_real32, 0.0_real32, 3.0_real32]
    dir_c = [0.0_real32, 0.0_real32, -1.0_real32]
    rgt_c = [1.0_real32, 0.0_real32, 0.0_real32]
    upv_c = [0.0_real32, 1.0_real32, 0.0_real32]
    ldir = [0.5_real32, 0.8_real32, 0.3_real32]
    cen = 0.0_real32

    call ps2_sdf_render_impostor(97, 16, ro, dir_c, rgt_c, upv_c, 0.3_real32, ldir, sc, cen, 1.0_real32, rgba, st)
    call expect(st == SDF_INVALID_ARGUMENT, 'render_impostor rejects w > 96', passed, failures)

    call ps2_sdf_render_orb(16, 16, ro, dir_c, rgt_c, upv_c, 0.3_real32, cen, 0.0_real32, ldir, rgba, st)
    call expect(st == SDF_INVALID_ARGUMENT, 'render_orb rejects non-positive radius', passed, failures)
  end subroutine test_validation_guards

  subroutine test_parity_with_sdf_core(passed, failures)
    integer, intent(inout) :: passed, failures
    integer, parameter :: NC = 11, NP = 6
    integer(c_int) :: ops(NC), st
    real(real32) :: raw(SDF_NODE_STRIDE, NC), mats(NC)
    real(real32) :: pts(3, NP), ref_d(NP), ps2_d(NP), px4(4), py4(4), pz4(4), d4(4)
    real(real32) :: q(4), max_err
    type(ps2_sdf_scene_t) :: ps2_sc

    ! Unit quaternion representing a 36 deg rotation around normalized (1, 2, -1)
    q = [cos(0.31415927_real32), 0.0_real32, 0.0_real32, 0.0_real32]
    q(2:4) = sin(0.31415927_real32) * [1.0_real32, 2.0_real32, -1.0_real32] / sqrt(6.0_real32)

    raw = 0.0_real32
    ! 1: Rotated smooth round-box
    ops(1) = SDF_PRIM_ROUND_BOX
    raw(:, 1) = sdf_make_node(pos=[0.05_real32, 0.1_real32, -0.05_real32], quat_wxyz=q, &
                              params=[0.42_real32, 0.30_real32, 0.28_real32, 0.06_real32])
    mats(1) = 1.0_real32

    ! 2: Offset torus
    ops(2) = SDF_PRIM_TORUS
    raw(:, 2) = sdf_make_node(pos=[0.25_real32, 0.15_real32, 0.1_real32], &
                              params=[0.35_real32, 0.11_real32])
    mats(2) = 2.0_real32

    ! 3: Smooth union
    ops(3) = SDF_OP_SMOOTH_UNION
    raw(:, 3) = sdf_make_node(params=[0.14_real32])
    mats(3) = 0.0_real32

    ! 4: Capsule
    ops(4) = SDF_PRIM_CAPSULE
    raw(:, 4) = sdf_make_node(pos=[-0.15_real32, -0.05_real32, 0.05_real32], quat_wxyz=q, &
                              params=[-0.2_real32, -0.1_real32, 0.0_real32, &
                                       0.2_real32,  0.3_real32, 0.1_real32, 0.14_real32])
    mats(4) = 1.5_real32

    ! 5: Union
    ops(5) = SDF_OP_UNION
    raw(:, 5) = sdf_make_node()
    mats(5) = 0.0_real32

    ! 6: Inner cutter sphere -> Smooth subtract
    ops(6) = SDF_PRIM_SPHERE
    raw(:, 6) = sdf_make_node(pos=[0.0_real32, 0.1_real32, 0.25_real32], params=[0.22_real32])
    mats(6) = 2.0_real32

    ops(7) = SDF_OP_SMOOTH_SUBTRACT
    raw(:, 7) = sdf_make_node(params=[0.08_real32])
    mats(7) = 0.0_real32

    ! 8: Box + Intersect test via outer box + Round
    ops(8) = SDF_PRIM_BOX
    raw(:, 8) = sdf_make_node(params=[0.9_real32, 0.9_real32, 0.9_real32])
    mats(8) = 1.0_real32

    ops(9) = SDF_OP_INTERSECT
    raw(:, 9) = sdf_make_node()
    mats(9) = 0.0_real32

    ! 10: Onion + 11: Round
    ops(10) = SDF_OP_ONION
    raw(:, 10) = sdf_make_node(params=[0.18_real32])
    mats(10) = 0.0_real32

    ops(11) = SDF_OP_ROUND
    raw(:, 11) = sdf_make_node(params=[0.02_real32])
    mats(11) = 0.0_real32

    call ps2_sdf_prepare(ops, raw, mats, NC, ps2_sc, st)
    call expect(st == SDF_OK, 'ps2_sdf_prepare compiled parity CSG program', passed, failures)

    pts = reshape([ &
      0.00_real32, 0.00_real32, 0.00_real32, &
      0.55_real32, 0.20_real32, 0.30_real32, &
     -0.45_real32, 0.10_real32,-0.25_real32, &
      0.20_real32, 0.80_real32, 0.15_real32, &
      1.20_real32,-0.50_real32, 0.60_real32, &
      0.00_real32, 0.12_real32, 0.30_real32  &
    ], [3, NP])

    st = eval_scene_batch_f32(ops, raw, NC, pts, NP, ref_d)
    call expect(st == SDF_OK, 'sdf_core evaluated parity CSG program', passed, failures)
    call ps2_sdf_eval_batch(pts, NP, ps2_sc, ps2_d, st)
    max_err = maxval(abs(ps2_d - ref_d))
    call expect(st == SDF_OK .and. max_err < 1.0e-5_real32, &
                'ps2_sdf_eval_batch matches IEEE sdf_core within 1e-5', passed, failures)

    px4 = pts(1, 1:4)
    py4 = pts(2, 1:4)
    pz4 = pts(3, 1:4)
    call ps2_sdf_eval4(px4, py4, pz4, ps2_sc, d4)
    call expect(maxval(abs(d4 - ref_d(1:4))) < 1.0e-5_real32, &
                'ps2_sdf_eval4 4-wide evaluation matches IEEE sdf_core', passed, failures)
  end subroutine test_parity_with_sdf_core

  subroutine test_impostor_and_orb_renderers(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(3), st
    real(real32) :: raw(SDF_NODE_STRIDE, 3), mats(3)
    type(ps2_sdf_scene_t) :: sc
    integer, parameter :: W = 24, H = 24
    integer(c_int32_t) :: rgba(W * H)
    real(real32) :: ro(3), dir_c(3), rgt_c(3), upv_c(3), ldir(3), cen(3)
    integer :: a_corner, a_left, a_right, a_center

    raw = 0.0_real32
    ! Two spheres combined via OP_UNION (specifically exercises eval_scalar_mat OP_UNION)
    ops(1) = SDF_PRIM_SPHERE
    raw(:, 1) = sdf_make_node(pos=[-0.40_real32, 0.0_real32, 0.0_real32], params=[0.42_real32])
    mats(1) = 1.0_real32

    ops(2) = SDF_PRIM_SPHERE
    raw(:, 2) = sdf_make_node(pos=[0.40_real32, 0.0_real32, 0.0_real32], params=[0.42_real32])
    mats(2) = 2.0_real32

    ops(3) = SDF_OP_UNION
    raw(:, 3) = sdf_make_node()
    mats(3) = 0.0_real32

    call ps2_sdf_prepare(ops, raw, mats, 3_c_int, sc, st)
    call expect(st == SDF_OK, 'impostor test scene prepared', passed, failures)

    ro = [0.0_real32, 0.0_real32, 3.0_real32]
    dir_c = [0.0_real32, 0.0_real32, -1.0_real32]
    rgt_c = [1.0_real32, 0.0_real32, 0.0_real32]
    upv_c = [0.0_real32, 1.0_real32, 0.0_real32]
    ldir = [0.5_real32, 0.7_real32, 0.5_real32]
    cen = 0.0_real32

    call ps2_sdf_render_impostor(W, H, ro, dir_c, rgt_c, upv_c, 0.45_real32, ldir, &
                                 sc, cen, 1.2_real32, rgba, st)
    a_corner = iand(ishft(rgba(1), -24), 255)
    a_left   = iand(ishft(rgba((H/2)*W + (W/3)), -24), 255)
    a_right  = iand(ishft(rgba((H/2)*W + (2*W/3)), -24), 255)
    call expect(st == SDF_OK .and. a_corner == 0 .and. a_left > 100 .and. a_right > 100, &
                'impostor union hits both lobes and leaves corners transparent', passed, failures)

    call ps2_sdf_render_orb(W, H, ro, dir_c, rgt_c, upv_c, 0.35_real32, cen, 0.50_real32, ldir, rgba, st)
    a_corner = iand(ishft(rgba(1), -24), 255)
    a_center = iand(ishft(rgba((H/2)*W + (W/2)), -24), 255)
    call expect(st == SDF_OK .and. a_corner == 0 .and. a_center == 128, &
                'render_orb hits center at alpha=128 and misses corner', passed, failures)
  end subroutine test_impostor_and_orb_renderers

  subroutine test_lut_grid_parity(passed, failures)
    integer, intent(inout) :: passed, failures
    integer, parameter :: NX = 16, NY = 16, NZ = 16, NP = 6
    integer(c_int) :: src_ops(1), g_ops(1), g_dims(3, 1), g_off(1), dims(3), st
    real(real32) :: src_raw(SDF_NODE_STRIDE, 1), g_raw(SDF_NODE_STRIDE, 1), g_mats(1)
    real(real32) :: lut(NX * NY * NZ), org(3), spc(3), g_org(3, 1), g_spc(3, 1)
    real(real32) :: pts(3, NP), ref_d(NP), ps2_d(NP), q(4), max_err
    type(sdf_grid_bank_t) :: bank
    type(ps2_sdf_scene_t) :: ps2_sc

    dims = [NX, NY, NZ]
    org = [-1.0_real32, -1.0_real32, -1.0_real32]
    spc = 2.0_real32 / real(dims - 1, real32)
    src_ops(1) = SDF_PRIM_ROUND_BOX
    src_raw(:, 1) = sdf_make_node(params=[0.65_real32, 0.65_real32, 0.65_real32, 0.12_real32])

    st = bake_grid_f32(src_ops, src_raw, 1_c_int, dims, org, spc, lut)
    call expect(st == SDF_OK, 'bake_grid_f32 created 16x16x16 LUT', passed, failures)

    call ps2_sdf_bind_lut(lut, dims, org, spc, st)
    call expect(st == SDF_OK, 'ps2_sdf_bind_lut bound 16KB LUT cleanly', passed, failures)

    g_dims(:, 1) = dims; g_off(1) = 0_c_int
    g_org(:, 1) = org;   g_spc(:, 1) = spc
    st = build_and_validate_grid_bank(lut, size(lut, kind=c_int), g_off, g_dims, g_org, g_spc, 1_c_int, bank)
    call expect(st == SDF_OK, 'build_and_validate_grid_bank validated LUT', passed, failures)

    q = [cos(0.4_real32), sin(0.4_real32)*0.6_real32, sin(0.4_real32)*0.8_real32, 0.0_real32]
    g_ops(1) = SDF_PRIM_GRID
    g_raw(:, 1) = sdf_make_grid_node(0_c_int, pos=[0.2_real32, -0.1_real32, 0.3_real32], quat_wxyz=q)
    g_mats(1) = 1.0_real32

    call ps2_sdf_prepare(g_ops, g_raw, g_mats, 1_c_int, ps2_sc, st, bank)
    call expect(st == SDF_OK, 'ps2_sdf_prepare validated SDF_PRIM_GRID with grid bank', passed, failures)

    pts = reshape([ &
      0.20_real32, -0.10_real32, 0.30_real32, & ! interior
      0.85_real32,  0.25_real32, 0.45_real32, & ! surface neighborhood
      1.65_real32,  0.50_real32, 0.80_real32, & ! outside LUT box continuation
     -0.95_real32, -1.35_real32, 1.40_real32, & ! diagonal exterior continuation
      0.25_real32,  0.55_real32, 0.92_real32, & ! rotated edge
     -0.45_real32, -0.60_real32,-0.15_real32  & ! mixed negative coords
    ], [3, NP])

    st = eval_scene_batch_f32(g_ops, g_raw, 1_c_int, pts, NP, ref_d, bank)
    call ps2_sdf_eval_batch(pts, NP, ps2_sc, ps2_d, st)
    max_err = maxval(abs(ps2_d - ref_d))
    call expect(st == SDF_OK .and. max_err < 1.0e-5_real32, &
                'ps2_sdf SDF_PRIM_GRID LUT matches IEEE sdf_core inside and outside bounds', passed, failures)
  end subroutine test_lut_grid_parity

  subroutine test_surface_nets_extract(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(1), st
    real(real32) :: raw(SDF_NODE_STRIDE, 1), mats(1), cen(3)
    type(ps2_sdf_scene_t) :: sc
    real(real32) :: vpos(3, 2048), vnrm(3, 2048), vmat(2048)
    integer(c_int32_t) :: tris(3, 4096)
    integer :: nv, nt, i
    real(real32) :: r, max_r_err, nlen, max_n_err

    ops(1) = SDF_PRIM_SPHERE
    raw(:, 1) = sdf_make_node(params=[0.85_real32])
    mats(1) = 1.0_real32
    cen = 0.0_real32

    call ps2_sdf_prepare(ops, raw, mats, 1_c_int, sc, st)
    call ps2_sdf_extract_mesh(sc, cen, 1.2_real32, 12, vpos, vnrm, vmat, tris, nv, nt, st)
    call expect(st == SDF_OK .and. nv > 50 .and. nt > 100, &
                'ps2_sdf_extract_mesh extracts non-empty Surface Nets sphere mesh', passed, failures)

    max_r_err = 0.0_real32
    max_n_err = 0.0_real32
    do i = 1, nv
      r = sqrt(sum(vpos(:, i)**2))
      nlen = sqrt(sum(vnrm(:, i)**2))
      max_r_err = max(max_r_err, abs(r - 0.85_real32))
      max_n_err = max(max_n_err, abs(nlen - 1.0_real32))
    end do
    call expect(max_r_err < 0.02_real32 .and. max_n_err < 1.0e-3_real32 .and. &
                all(tris(:, 1:nt) >= 0_c_int32_t) .and. all(tris(:, 1:nt) < int(nv, c_int32_t)), &
                'ps2_sdf_extract_mesh Newton-snaps vertices to sphere with unit normals & valid indices', &
                passed, failures)

    call ps2_sdf_extract_mesh(sc, cen, 1.2_real32, 10, vpos, vnrm, vmat, tris, nv, nt, st)
    call expect(st == SDF_INVALID_ARGUMENT, &
                'ps2_sdf_extract_mesh rejects non-multiple-of-4 grid_n', passed, failures)
  end subroutine test_surface_nets_extract

end program test_ps2_sdf
