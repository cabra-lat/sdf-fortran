program test_sdf_mesh_roundtrip
  ! Stage 2 verification:
  !   1. CSG -> Watertight Indexed Triangle Mesh (topology: 0 open edges, V-E+F=2, outward normals)
  !   2. Triangle Mesh (incl. mixed/flipped winding) -> Voxelized SDF Grid (GenSDF pipeline)
  !   3. Bidirectional Round-Trip: Analytic CSG -> Mesh1 -> Voxelized SDF -> Subtract Cylinder -> Mesh2 + Raymarch
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32
  use sdf_core
  implicit none

  integer :: passed, failures
  passed = 0
  failures = 0

  call test_csg_to_watertight_sphere_mesh(passed, failures)
  call test_mesh_to_sdf_winding_independent(passed, failures)
  call test_bidirectional_csg_mesh_roundtrip(passed, failures)
  call test_stage2_validation_guards(passed, failures)

  print *, 'RESULT (mesh<->csg): ', merge('PASS', 'FAIL', failures == 0), &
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

  subroutine count_manifold_edges(indices, nt, nv, open_edges, non_manifold, unique_edges)
    integer(c_int), intent(in) :: indices(:, :), nt, nv
    integer, intent(out) :: open_edges, non_manifold, unique_edges
    integer :: t, e, u, v, i, j, cnt_uv, cnt_vu
    logical, allocatable :: has_twin(:)
    integer, allocatable :: ea(:), eb(:)

    allocate(ea(3 * nt), eb(3 * nt), has_twin(3 * nt))
    do t = 1, nt
      do e = 1, 3
        u = indices(e, t)
        v = indices(modulo(e, 3) + 1, t)
        ea((t - 1) * 3 + e) = u
        eb((t - 1) * 3 + e) = v
      end do
    end do

    open_edges = 0
    non_manifold = 0
    has_twin = .false.
    do i = 1, 3 * nt
      cnt_uv = 0; cnt_vu = 0
      do j = 1, 3 * nt
        if (ea(j) == ea(i) .and. eb(j) == eb(i)) cnt_uv = cnt_uv + 1
        if (ea(j) == eb(i) .and. eb(j) == ea(i)) cnt_vu = cnt_vu + 1
      end do
      if (cnt_uv /= 1) non_manifold = non_manifold + 1
      if (cnt_vu == 0) open_edges = open_edges + 1
      if (cnt_vu > 1) non_manifold = non_manifold + 1
    end do
    unique_edges = (3 * nt) / 2
    if (nv < 0) unique_edges = -1
  end subroutine count_manifold_edges

  subroutine test_csg_to_watertight_sphere_mesh(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops(1), dims(3), st, nv, nt
    real(real32)   :: nd(SDF_NODE_STRIDE, 1), org(3), spc(3)
    real(real32),   allocatable :: verts(:, :), norms(:, :)
    integer(c_int), allocatable :: idx(:, :)
    integer :: open_edges, non_manifold, n_edges, it
    real(real32) :: p0(3), p1(3), p2(3), fn(3), center(3), max_rad_err
    logical :: all_outward

    ops(1) = SDF_PRIM_SPHERE
    nd(:, 1) = sdf_make_node(params=[1.2_real32])
    dims = [17_c_int, 17_c_int, 17_c_int]
    org  = [-1.6_real32, -1.6_real32, -1.6_real32]
    spc  = [3.2_real32 / 16.0_real32, 3.2_real32 / 16.0_real32, 3.2_real32 / 16.0_real32]

    allocate(verts(3, 1), norms(3, 1), idx(3, 1))
    st = extract_mesh_from_scene_f32(ops, nd, 1_c_int, dims, org, spc, 0.0_real32, &
      0_c_int, 0_c_int, verts, norms, idx, .false., .false., .false., nv, nt)
    call expect(st == SDF_OK .and. nv > 50 .and. nt > 50, &
      'CSG->Mesh two-pass size query succeeds cleanly', passed, failures)

    deallocate(verts, norms, idx)
    allocate(verts(3, nv), norms(3, nv), idx(3, nt))
    st = extract_mesh_from_scene_f32(ops, nd, 1_c_int, dims, org, spc, 0.0_real32, &
      nv, nt, verts, norms, idx, .true., .true., .true., nv, nt)
    call expect(st == SDF_OK, 'CSG->Mesh sphere extraction succeeds', passed, failures)

    call count_manifold_edges(idx, nt, nv, open_edges, non_manifold, n_edges)
    call expect(open_edges == 0 .and. non_manifold == 0 .and. (nv - n_edges + nt) == 2, &
      'extracted sphere mesh is watertight manifold (0 open edges, V-E+F=2)', passed, failures)

    max_rad_err = 0.0_real32
    do it = 1, nv
      max_rad_err = max(max_rad_err, abs(sqrt(dot_product(verts(:, it), verts(:, it))) - 1.2_real32))
    end do
    all_outward = .true.
    do it = 1, nt
      p0 = verts(:, idx(1, it) + 1)
      p1 = verts(:, idx(2, it) + 1)
      p2 = verts(:, idx(3, it) + 1)
      fn = [ (p1(2)-p0(2))*(p2(3)-p0(3)) - (p1(3)-p0(3))*(p2(2)-p0(2)), &
             (p1(3)-p0(3))*(p2(1)-p0(1)) - (p1(1)-p0(1))*(p2(3)-p0(3)), &
             (p1(1)-p0(1))*(p2(2)-p0(2)) - (p1(2)-p0(2))*(p2(1)-p0(1)) ]
      center = (p0 + p1 + p2) / 3.0_real32
      if (dot_product(fn, center) <= 0.0_real32) all_outward = .false.
    end do
    call expect(all_outward .and. max_rad_err < 0.05_real32, &
      'all extracted faces wind strictly outward and lie tightly on radius 1.2', passed, failures)
  end subroutine test_csg_to_watertight_sphere_mesh

  subroutine test_mesh_to_sdf_winding_independent(passed, failures)
    integer, intent(inout) :: passed, failures
    ! Build a closed octahedron mesh with half its triangles deliberately flipped
    ! to verify winding-independent 3-axis parity raycasting + Fast Sweeping Eikonal propagation.
    real(real32)   :: verts(3, 6), org(3), spc(3), grid(19 * 19 * 19), p(3), d_ref(1), max_err
    integer(c_int) :: tris(3, 8), dims(3), st, ix, iy, iz, tmp
    integer :: t

    verts = reshape([ &
       1.0_real32, 0.0_real32, 0.0_real32, & ! 0: +X
      -1.0_real32, 0.0_real32, 0.0_real32, & ! 1: -X
       0.0_real32, 1.0_real32, 0.0_real32, & ! 2: +Y
       0.0_real32,-1.0_real32, 0.0_real32, & ! 3: -Y
       0.0_real32, 0.0_real32, 1.0_real32, & ! 4: +Z
       0.0_real32, 0.0_real32,-1.0_real32 ], [3, 6]) ! 5: -Z

    tris = reshape([ &
      0, 2, 4,   4, 2, 1,   1, 2, 5,   5, 2, 0, &
      4, 3, 0,   1, 3, 4,   5, 3, 1,   0, 3, 5 ], [3, 8])

    ! Deliberately flip winding of every odd face
    do t = 1, 8, 2
      tmp = tris(2, t); tris(2, t) = tris(3, t); tris(3, t) = tmp
    end do

    dims = [19_c_int, 19_c_int, 19_c_int]
    st = compute_mesh_bounds_f32(verts, 6_c_int, dims, 0.35_real32, org, spc)
    call expect(st == SDF_OK, 'auto mesh bounds computes valid domain', passed, failures)

    st = voxelize_mesh_f32(verts, 6_c_int, tris, 8_c_int, dims, org, spc, 2_c_int, 2_c_int, grid)
    call expect(st == SDF_OK, 'voxelize mixed-winding octahedron succeeds', passed, failures)

    ! Compare Fast-Swept mesh SDF at grid vertices against analytic SDF_PRIM_OCTAHEDRON(1.0)
    max_err = 0.0_real32
    do iz = 0, dims(3) - 1
      p(3) = org(3) + real(iz, real32) * spc(3)
      do iy = 0, dims(2) - 1
        p(2) = org(2) + real(iy, real32) * spc(2)
        do ix = 0, dims(1) - 1
          p(1) = org(1) + real(ix, real32) * spc(1)
          st = eval_primitive_node_raw(SDF_PRIM_OCTAHEDRON, sdf_make_node(params=[1.0_real32]), &
            reshape(p, [3, 1]), 1_c_int, d_ref)
          max_err = max(max_err, abs(grid(grid_lin_idx(ix, iy, iz, dims(1), dims(2))) - d_ref(1)))
        end do
      end do
    end do

    ! Far corner and center sign checks + Fast Sweeping agreement within 1 grid diagonal
    call expect(grid(grid_lin_idx(9, 9, 9, dims(1), dims(2))) < -0.5_real32 .and. &
                grid(grid_lin_idx(0, 0, 0, dims(1), dims(2))) > 1.0_real32 .and. &
                max_err < 1.25_real32 * spc(1), &
                'winding-independent mesh SDF + Fast Sweeping agrees with analytic octahedron', passed, failures)
  end subroutine test_mesh_to_sdf_winding_independent

  subroutine test_bidirectional_csg_mesh_roundtrip(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: ops_a(3), ops_b(3), dims(3), g_dims(3, 1), g_off(1), nv1, nt1, nv2, nt2, st, hits(2)
    real(real32)   :: nd_a(SDF_NODE_STRIDE, 3), nd_b(SDF_NODE_STRIDE, 3), org(3), spc(3), vorg(3, 1), vspc(3, 1)
    real(real32),   allocatable :: verts1(:, :), norms1(:, :), grid_vox(:)
    integer(c_int), allocatable :: idx1(:, :), idx2(:, :)
    real(real32),   allocatable :: verts2(:, :), norms2(:, :)
    type(sdf_grid_bank_t) :: bank
    real(real32) :: ro(3, 2), rd(3, 2), hdist(2), hpos(3, 2)
    integer :: open_edges, non_manifold, n_edges

    ! 1. Analytic CSG A: SmoothUnion(Box, Capsule) -> Mesh1
    ops_a = [SDF_PRIM_BOX, SDF_PRIM_CAPSULE, SDF_OP_SMOOTH_UNION]
    nd_a(:, 1) = sdf_make_node(params=[0.85_real32, 0.70_real32, 0.85_real32])
    nd_a(:, 2) = sdf_make_node(params=[-1.15_real32, 0.0_real32, 0.0_real32, &
                                        1.15_real32, 0.0_real32, 0.0_real32, 0.35_real32])
    nd_a(:, 3) = sdf_make_node(params=[0.20_real32])

    dims = [21_c_int, 21_c_int, 21_c_int]
    org  = [-1.8_real32, -1.8_real32, -1.8_real32]
    spc  = [3.6_real32 / 20.0_real32, 3.6_real32 / 20.0_real32, 3.6_real32 / 20.0_real32]

    allocate(verts1(3, 16384), norms1(3, 16384), idx1(3, 32768))
    st = extract_mesh_from_scene_f32(ops_a, nd_a, 3_c_int, dims, org, spc, 0.0_real32, &
      16384_c_int, 32768_c_int, verts1, norms1, idx1, .true., .true., .true., nv1, nt1)
    call expect(st == SDF_OK .and. nv1 > 100 .and. nt1 > 100, &
      'roundtrip step 1: CSG -> Mesh1 succeeded', passed, failures)

    ! 2. Voxelize Mesh1 -> Grid -> Bind as SDF_PRIM_GRID inside CSG B (Mesh1 - Z-Cylinder bore)
    g_dims(:, 1) = dims
    g_off(1) = 0_c_int
    allocate(grid_vox(21 * 21 * 21))
    st = compute_mesh_bounds_f32(verts1, nv1, dims, 0.20_real32, vorg(:, 1), vspc(:, 1))
    st = voxelize_mesh_f32(verts1, nv1, idx1, nt1, dims, vorg(:, 1), vspc(:, 1), 2_c_int, 2_c_int, grid_vox)
    call expect(st == SDF_OK, 'roundtrip step 2: Mesh1 -> Voxelized SDF grid succeeded', passed, failures)

    st = build_and_validate_grid_bank(grid_vox, size(grid_vox, kind=c_int), g_off, g_dims, &
      vorg, vspc, 1_c_int, bank)
    call expect(st == SDF_OK, 'roundtrip step 3: grid bank validation succeeded', passed, failures)

    ! Subtract a X-oriented cylinder bore along X? Wait CYLINDER is Y-aligned; rotate 90deg about X -> Z-aligned bore!
    ops_b = [SDF_PRIM_GRID, SDF_PRIM_CYLINDER, SDF_OP_SUBTRACT]
    nd_b(:, 1) = sdf_make_grid_node(0_c_int)
    nd_b(:, 2) = sdf_make_node( &
      quat_wxyz=[cos(0.25_real32 * 3.14159265_real32), sin(0.25_real32 * 3.14159265_real32), 0.0_real32, 0.0_real32], &
      params=[0.35_real32, 2.0_real32])
    nd_b(:, 3) = sdf_make_node()

    ! Ray 1 down -Z through origin (0,0,0) must pass cleanly through subtracted Z bore (miss)!
    ! Ray 2 down -Z at (0.6, 0.3, 4.0) must hit original voxelized box shoulder!
    ro(:, 1) = [0.0_real32, 0.0_real32, 4.0_real32]; rd(:, 1) = [0.0_real32, 0.0_real32, -1.0_real32]
    ro(:, 2) = [0.6_real32, 0.3_real32, 4.0_real32]; rd(:, 2) = [0.0_real32, 0.0_real32, -1.0_real32]
    st = raymarch_batch_f32(ops_b, nd_b, 3_c_int, ro, rd, 2_c_int, 10.0_real32, 2.0e-3_real32, &
      128_c_int, 1.0_real32, hits, hdist, hpos, .true., .true., .true., bank)
    call expect(st == SDF_OK .and. hits(1) == 0_c_int .and. hits(2) == 1_c_int .and. &
                abs(hpos(3, 2) - 0.85_real32) < 0.25_real32, &
      'roundtrip step 4: subtracted Z bore misses center ray while shoulder ray hits Mesh1', passed, failures)

    ! 3. Re-extract subtracted Mesh1-Bore -> watertight Mesh2
    allocate(verts2(3, 16384), norms2(3, 16384), idx2(3, 32768))
    st = extract_mesh_from_scene_f32(ops_b, nd_b, 3_c_int, dims, org, spc, 0.0_real32, &
      16384_c_int, 32768_c_int, verts2, norms2, idx2, .true., .true., .true., nv2, nt2, bank)
    call count_manifold_edges(idx2, nt2, nv2, open_edges, non_manifold, n_edges)
    call expect(st == SDF_OK .and. nv2 > 100 .and. open_edges == 0 .and. non_manifold == 0, &
      'roundtrip step 5: Grid-CSG -> Mesh2 is watertight manifold (0 open edges)', passed, failures)
  end subroutine test_bidirectional_csg_mesh_roundtrip

  subroutine test_stage2_validation_guards(passed, failures)
    integer, intent(inout) :: passed, failures
    integer(c_int) :: dims(3), tris(3, 1), st, nv, nt
    real(real32)   :: verts(3, 3), org(3), spc(3), grid(8), out_v(3, 1), out_n(3, 1)
    integer(c_int) :: out_i(3, 1)

    verts = reshape([0.0_real32, 0.0_real32, 0.0_real32, 1.0_real32, 0.0_real32, 0.0_real32, &
                     0.0_real32, 1.0_real32, 0.0_real32], [3, 3])
    dims = [2_c_int, 2_c_int, 2_c_int]
    org  = [0.0_real32, 0.0_real32, 0.0_real32]
    spc  = [1.0_real32, 1.0_real32, 1.0_real32]
    grid = -1.0_real32
    grid(8) = 999.0_real32

    ! Out-of-range vertex index must be rejected without touching grid
    tris(:, 1) = [0_c_int, 1_c_int, 3_c_int]
    st = voxelize_mesh_f32(verts, 3_c_int, tris, 1_c_int, dims, org, spc, 1_c_int, 1_c_int, grid)
    call expect(st == SDF_INVALID_ARGUMENT .and. grid(8) == 999.0_real32, &
      'out-of-range triangle index rejected cleanly', passed, failures)

    ! Buffer too small returns exact counts while leaving output buffers untouched
    out_v(1, 1) = -77.0_real32
    grid(1) = -1.0_real32; grid(2:8) = 1.0_real32
    st = extract_mesh_from_grid_f32(grid, dims, org, spc, 0.0_real32, 1_c_int, 1_c_int, &
      out_v, out_n, out_i, .true., .true., .true., nv, nt)
    call expect(st == SDF_BUFFER_TOO_SMALL .and. nv > 1 .and. nt > 1 .and. out_v(1, 1) == -77.0_real32, &
      'extract returns SDF_BUFFER_TOO_SMALL with counts and leaves output untouched', passed, failures)
  end subroutine test_stage2_validation_guards

end program test_sdf_mesh_roundtrip
