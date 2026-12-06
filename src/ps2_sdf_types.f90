module ps2_sdf_types
  use, intrinsic :: iso_c_binding
  use sdf_core, only: SDF_MAX_NODES
  implicit none
  private

  integer, public, parameter :: PS2_SDF_MAX_NODES = min(64, SDF_MAX_NODES)

  type, bind(C), public :: ps2_sdf_node_c
    integer(c_int32_t) :: opcode = 0_c_int32_t
    real(c_float)      :: mat_id = 1.0_c_float
    integer(c_int32_t) :: is_id  = 1_c_int32_t
    integer(c_int32_t) :: pad0   = 0_c_int32_t
    real(c_float)      :: pos(4)    = 0.0_c_float
    real(c_float)      :: inv_r0(4) = [1.0_c_float, 0.0_c_float, 0.0_c_float, 0.0_c_float]
    real(c_float)      :: inv_r1(4) = [0.0_c_float, 1.0_c_float, 0.0_c_float, 0.0_c_float]
    real(c_float)      :: inv_r2(4) = [0.0_c_float, 0.0_c_float, 1.0_c_float, 0.0_c_float]
    real(c_float)      :: params(10) = 0.0_c_float
    real(c_float)      :: inv_k = 0.0_c_float
    integer(c_int32_t) :: pad1  = 0_c_int32_t
  end type ps2_sdf_node_c

  type, public :: ps2_sdf_scene_t
    integer(c_int32_t) :: node_count = 0_c_int32_t
    type(ps2_sdf_node_c) :: nodes(PS2_SDF_MAX_NODES)
  end type ps2_sdf_scene_t

end module ps2_sdf_types
