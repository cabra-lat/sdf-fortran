#!/usr/bin/env bash
# ASan + UBSan build of the C ABI and its driver. Run from the repository root.
set -euo pipefail

CC_BIN="${CC:-gcc}"
FC_BIN="${FC:-gfortran}"
SAN_FLAGS=(-fsanitize=address,undefined -fno-omit-frame-pointer -g -O1)
OUT_DIR="${TMPDIR:-/tmp}/sdf-core-sanitize"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "== building sanitized objects"
"$FC_BIN" "${SAN_FLAGS[@]}" -J"$OUT_DIR" -c src/sdf_status_codes.f90 -o "$OUT_DIR/sdf_status_codes.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_primitives.f90 -o "$OUT_DIR/sdf_primitives.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_scene.f90 -o "$OUT_DIR/sdf_scene.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_grid.f90 -o "$OUT_DIR/sdf_grid.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_mesh_voxelize.f90 -o "$OUT_DIR/sdf_mesh_voxelize.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_mesh_extract.f90 -o "$OUT_DIR/sdf_mesh_extract.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_core.f90 -o "$OUT_DIR/sdf_core.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/sdf_c_api.f90 -o "$OUT_DIR/sdf_c_api.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/ps2_sdf_types.f90 -o "$OUT_DIR/ps2_sdf_types.o"
"$FC_BIN" "${SAN_FLAGS[@]}" -I"$OUT_DIR" -J"$OUT_DIR" -c src/ps2_sdf.f90 -o "$OUT_DIR/ps2_sdf.o"
"$CC_BIN" "${SAN_FLAGS[@]}" -Iinclude -c src/sdf_status.c -o "$OUT_DIR/sdf_status.o"
"$CC_BIN" "${SAN_FLAGS[@]}" -Iinclude -c src/ps2_sdf_vu0.c -o "$OUT_DIR/ps2_sdf_vu0.o"
"$CC_BIN" "${SAN_FLAGS[@]}" -Iinclude -c ci/sanitize_driver.c -o "$OUT_DIR/sanitize_driver.o"

echo "== linking"
"$FC_BIN" "${SAN_FLAGS[@]}" -o "$OUT_DIR/sanitize_driver" \
  "$OUT_DIR/sanitize_driver.o" "$OUT_DIR/sdf_status.o" "$OUT_DIR/ps2_sdf_vu0.o" \
  "$OUT_DIR/ps2_sdf.o" "$OUT_DIR/ps2_sdf_types.o" \
  "$OUT_DIR/sdf_c_api.o" "$OUT_DIR/sdf_core.o" \
  "$OUT_DIR/sdf_mesh_extract.o" "$OUT_DIR/sdf_mesh_voxelize.o" \
  "$OUT_DIR/sdf_grid.o" "$OUT_DIR/sdf_scene.o" \
  "$OUT_DIR/sdf_primitives.o" "$OUT_DIR/sdf_status_codes.o" -lm

echo "== running under ASan/UBSan"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  "$OUT_DIR/sanitize_driver"
