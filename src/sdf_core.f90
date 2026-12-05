module sdf_core
  ! Public Fortran facade exporting status codes, opcodes, constructors,
  ! analytic primitives, RPN CSG evaluation, sphere tracing, Cartesian grid tools,
  ! GenSDF-style mesh voxelization, and watertight mesh extraction.
  use, intrinsic :: iso_c_binding, only: c_int
  use, intrinsic :: iso_fortran_env, only: real32
  use sdf_status_codes
  use sdf_primitives, only: sdf_prepared_node_t, sdf_grid_bank_t, &
    eval_primitive_node_raw, build_and_validate_grid_bank, validate_grid_spec, grid_lin_idx
  use sdf_scene, only: validate_and_prepare_scene, eval_scene_batch_f32, &
    gradient_batch_f32, raymarch_batch_f32, soft_shadow_batch_f32
  use sdf_grid, only: bake_grid_f32, sample_grid_batch_f32
  use sdf_mesh_voxelize, only: compute_mesh_bounds_f32, voxelize_mesh_f32
  use sdf_mesh_extract, only: extract_mesh_from_grid_f32, extract_mesh_from_scene_f32
  implicit none
  private

  ! Status, layout, and opcodes
  public :: SDF_OK, SDF_INVALID_ARGUMENT, SDF_MISS, SDF_INVALID_CSG, &
    SDF_NOT_CONVERGED, SDF_BUFFER_TOO_SMALL
  public :: SDF_NODE_STRIDE, SDF_MAX_STACK, SDF_MAX_NODES
  public :: SDF_PRIM_SPHERE, SDF_PRIM_BOX, SDF_PRIM_ROUND_BOX, SDF_PRIM_CAPSULE
  public :: SDF_PRIM_CYLINDER, SDF_PRIM_TORUS, SDF_PRIM_CONE, SDF_PRIM_PLANE, &
    SDF_PRIM_OCTAHEDRON, SDF_PRIM_GRID
  public :: SDF_OP_ONION, SDF_OP_ROUND, SDF_OP_INVERT
  public :: SDF_OP_UNION, SDF_OP_INTERSECT, SDF_OP_SUBTRACT
  public :: SDF_OP_SMOOTH_UNION, SDF_OP_SMOOTH_INTERSECT, SDF_OP_SMOOTH_SUBTRACT

  ! Core types, builders, evaluators, and mesh <-> SDF/CSG converters
  public :: sdf_prepared_node_t, sdf_grid_bank_t
  public :: status_string, sdf_make_node, sdf_make_grid_node
  public :: build_and_validate_grid_bank, validate_grid_spec, grid_lin_idx
  public :: eval_primitive_node_raw, validate_and_prepare_scene
  public :: eval_scene_batch_f32, gradient_batch_f32
  public :: raymarch_batch_f32, soft_shadow_batch_f32
  public :: bake_grid_f32, sample_grid_batch_f32
  public :: compute_mesh_bounds_f32, voxelize_mesh_f32
  public :: extract_mesh_from_grid_f32, extract_mesh_from_scene_f32

contains

  pure function status_string(status) result(text)
    integer(c_int), intent(in) :: status
    character(:), allocatable :: text
    select case (status)
      case (SDF_OK);               text = 'OK'
      case (SDF_INVALID_ARGUMENT); text = 'INVALID_ARGUMENT'
      case (SDF_MISS);             text = 'MISS'
      case (SDF_INVALID_CSG);      text = 'INVALID_CSG'
      case (SDF_NOT_CONVERGED);    text = 'NOT_CONVERGED'
      case (SDF_BUFFER_TOO_SMALL); text = 'BUFFER_TOO_SMALL'
      case default;                text = 'UNKNOWN'
    end select
  end function status_string

  pure function sdf_make_node(pos, quat_wxyz, params) result(raw16)
    ! Pack rigid transform + up to 9 params into a 16-float node column.
    real(real32), intent(in), optional :: pos(3), quat_wxyz(4), params(:)
    real(real32) :: raw16(SDF_NODE_STRIDE)
    integer :: np
    raw16 = 0.0_real32
    raw16(4) = 1.0_real32
    if (present(pos)) raw16(1:3) = pos
    if (present(quat_wxyz)) raw16(4:7) = quat_wxyz
    if (present(params)) then
      np = min(9, size(params))
      if (np > 0) raw16(8:7 + np) = params(1:np)
    end if
  end function sdf_make_node

  pure function sdf_make_grid_node(grid_index, pos, quat_wxyz) result(raw16)
    ! Pack a rigid-transformed SDF_PRIM_GRID node referencing 0-based grid_index.
    integer(c_int), intent(in)           :: grid_index
    real(real32),   intent(in), optional :: pos(3), quat_wxyz(4)
    real(real32) :: raw16(SDF_NODE_STRIDE)
    raw16 = sdf_make_node(pos=pos, quat_wxyz=quat_wxyz, params=[real(grid_index, real32)])
  end function sdf_make_grid_node

end module sdf_core
