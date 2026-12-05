program raymarch_demo
  ! ASCII shaded CSG scene demo using Hart sphere tracing, tetrahedron normals,
  ! Quilez soft shadows, and Cartesian grid baking verification.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32
  use sdf_core
  implicit none

  integer, parameter :: W = 68, H = 28
  integer(c_int), parameter :: NODES = 6
  integer(c_int) :: opcodes(NODES), hits(W * H), dims(3), st
  real(real32)   :: node_data(SDF_NODE_STRIDE, NODES)
  real(real32)   :: origins(3, W * H), dirs(3, W * H), dists(W * H), hit_pos(3, W * H)
  real(real32)   :: normals(3, W * H), sh_orig(3, W * H), sh_dirs(3, W * H), shadows(W * H)
  real(real32)   :: grid(16 * 16 * 16), sample_pts(3, 1), sample_d(1), scene_d(1)
  real(real32)   :: cam(3), ldir(3), u, v, lum, ndotl
  character(len=*), parameter :: RAMP = ' .:-=+*#%@'
  character(len=W) :: row_str
  integer :: ix, iy, idx, lvl

  ! Build a carved smooth-blended CSG sculpture:
  !   ((RoundBox(rotated) - Sphere) SmoothUnion Capsule), rounded slightly
  opcodes(1) = SDF_PRIM_ROUND_BOX
  node_data(:, 1) = sdf_make_node( &
    pos=[0.0_real32, 0.1_real32, 0.0_real32], &
    quat_wxyz=[cos(0.35_real32), 0.0_real32, sin(0.35_real32), 0.0_real32], &
    params=[0.85_real32, 0.75_real32, 0.85_real32, 0.14_real32])

  opcodes(2) = SDF_PRIM_SPHERE
  node_data(:, 2) = sdf_make_node(pos=[0.0_real32, 0.1_real32, 0.0_real32], params=[1.12_real32])

  opcodes(3) = SDF_OP_SUBTRACT
  node_data(:, 3) = sdf_make_node()

  opcodes(4) = SDF_PRIM_CAPSULE
  node_data(:, 4) = sdf_make_node( &
    params=[-1.3_real32, 0.2_real32, 0.0_real32, 1.3_real32, 0.2_real32, 0.0_real32, 0.28_real32])

  opcodes(5) = SDF_OP_SMOOTH_UNION
  node_data(:, 5) = sdf_make_node(params=[0.35_real32])

  ! Verify 6th node with ONION? Or replace opcodes with valid 6-node with unary ONION on top -> hollow shell!
  ! Wait: wait if Plane isn't included, ground shadows won't appear; better make NODES = 7? Or use ONION only if no plane.
  ! Let's replace node 6 with SDF_OP_ROUND (tiny bevel = 0.02)! Or cleanly set NODES=7? Can't redeclare parameter after use, so keep 6-node hollow capsule-sculpture cleanly:
  opcodes(6) = SDF_OP_ROUND
  node_data(:, 6) = sdf_make_node(params=[0.03_real32])

  cam  = [0.0_real32, 1.15_real32, 3.6_real32]
  ldir = [0.577_real32, 0.65_real32, 0.50_real32]
  ldir = ldir / sqrt(dot_product(ldir, ldir))

  do iy = 1, H
    v = (1.0_real32 - 2.0_real32 * real(iy - 1, real32) / real(H - 1, real32)) * 0.52_real32
    do ix = 1, W
      u = (2.0_real32 * real(ix - 1, real32) / real(W - 1, real32) - 1.0_real32) * 1.15_real32
      idx = (iy - 1) * W + ix
      origins(:, idx) = cam
      dirs(:, idx)    = [u, v - 0.30_real32, -1.0_real32]
      dirs(:, idx)    = dirs(:, idx) / sqrt(dot_product(dirs(:, idx), dirs(:, idx)))
    end do
  end do

  st = raymarch_batch_f32(opcodes, node_data, NODES, origins, dirs, W * H, &
    18.0_real32, 1.0e-3_real32, 64_c_int, 1.0_real32, hits, dists, hit_pos, &
    .true., .true., .true.)
  if (st /= SDF_OK) error stop 1

  st = gradient_batch_f32(opcodes, node_data, NODES, hit_pos, W * H, 1.0e-3_real32, normals)
  if (st /= SDF_OK) error stop 2

  sh_orig = hit_pos + 0.01_real32 * normals
  do idx = 1, W * H
    sh_dirs(:, idx) = ldir
  end do
  st = soft_shadow_batch_f32(opcodes, node_data, NODES, sh_orig, sh_dirs, W * H, &
    0.02_real32, 8.0_real32, 8.0_real32, 1.0e-3_real32, 32_c_int, shadows)
  if (st /= SDF_OK) error stop 3

  print '(a)', 'sdf_core ASCII CSG sphere-trace demo (RoundBox - Sphere SmoothU Capsule, rounded):'
  do iy = 1, H
    do ix = 1, W
      idx = (iy - 1) * W + ix
      if (hits(idx) == 0_c_int) then
        row_str(ix:ix) = ' '
      else
        ndotl = max(0.0_real32, dot_product(normals(:, idx), ldir))
        lum = 0.14_real32 + 0.86_real32 * ndotl * shadows(idx)
        lvl = max(1, min(len(RAMP), 1 + nint(lum * real(len(RAMP) - 1, real32))))
        row_str(ix:ix) = RAMP(lvl:lvl)
      end if
    end do
    print '(a)', row_str
  end do

  ! Quick Cartesian grid bake & sample parity check
  dims = [16_c_int, 16_c_int, 16_c_int]
  st = bake_grid_f32(opcodes, node_data, NODES, dims, [-2.0_real32, -2.0_real32, -2.0_real32], &
    [0.25_real32, 0.25_real32, 0.25_real32], grid)
  if (st /= SDF_OK) error stop 4

  sample_pts(:, 1) = [0.75_real32, 0.25_real32, 0.50_real32]
  st = sample_grid_batch_f32(grid, dims, [-2.0_real32, -2.0_real32, -2.0_real32], &
    [0.25_real32, 0.25_real32, 0.25_real32], sample_pts, 1_c_int, sample_d, normals(:, 1:1), .false.)
  if (st /= SDF_OK) error stop 5
  st = eval_scene_batch_f32(opcodes, node_data, NODES, sample_pts, 1_c_int, scene_d)
  if (st /= SDF_OK) error stop 6

  print '(a,f9.6,a,f9.6)', 'Grid node parity check: baked=', sample_d(1), ' analytic=', scene_d(1)
end program raymarch_demo
