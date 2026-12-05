module sdf_status_codes
  ! Single home for status codes, node layout constants, and CSG opcodes
  ! matching include/sdf_core.h verbatim.
  use, intrinsic :: iso_c_binding, only: c_int
  implicit none
  public

  ! Status codes
  integer(c_int), parameter :: SDF_OK               = 0_c_int
  integer(c_int), parameter :: SDF_INVALID_ARGUMENT = 1_c_int
  integer(c_int), parameter :: SDF_MISS             = 2_c_int
  integer(c_int), parameter :: SDF_INVALID_CSG      = 3_c_int
  integer(c_int), parameter :: SDF_NOT_CONVERGED    = 4_c_int
  integer(c_int), parameter :: SDF_BUFFER_TOO_SMALL = 5_c_int

  ! Flat layout & stack limits
  integer(c_int), parameter :: SDF_NODE_STRIDE = 16_c_int
  integer(c_int), parameter :: SDF_MAX_STACK   = 64_c_int
  integer(c_int), parameter :: SDF_MAX_NODES   = 4096_c_int

  ! Analytic & sampled-grid primitives
  integer(c_int), parameter :: SDF_PRIM_SPHERE     = 1_c_int
  integer(c_int), parameter :: SDF_PRIM_BOX        = 2_c_int
  integer(c_int), parameter :: SDF_PRIM_ROUND_BOX  = 3_c_int
  integer(c_int), parameter :: SDF_PRIM_CAPSULE    = 4_c_int
  integer(c_int), parameter :: SDF_PRIM_CYLINDER   = 5_c_int
  integer(c_int), parameter :: SDF_PRIM_TORUS      = 6_c_int
  integer(c_int), parameter :: SDF_PRIM_CONE       = 7_c_int
  integer(c_int), parameter :: SDF_PRIM_PLANE      = 8_c_int
  integer(c_int), parameter :: SDF_PRIM_OCTAHEDRON = 9_c_int
  integer(c_int), parameter :: SDF_PRIM_GRID       = 15_c_int

  ! Unary operators
  integer(c_int), parameter :: SDF_OP_ONION  = 10_c_int
  integer(c_int), parameter :: SDF_OP_ROUND  = 11_c_int
  integer(c_int), parameter :: SDF_OP_INVERT = 12_c_int

  ! Binary CSG operators
  integer(c_int), parameter :: SDF_OP_UNION            = 20_c_int
  integer(c_int), parameter :: SDF_OP_INTERSECT        = 21_c_int
  integer(c_int), parameter :: SDF_OP_SUBTRACT         = 22_c_int
  integer(c_int), parameter :: SDF_OP_SMOOTH_UNION     = 23_c_int
  integer(c_int), parameter :: SDF_OP_SMOOTH_INTERSECT = 24_c_int
  integer(c_int), parameter :: SDF_OP_SMOOTH_SUBTRACT  = 25_c_int

end module sdf_status_codes
