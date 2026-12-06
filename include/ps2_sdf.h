#ifndef PS2_SDF_H
#define PS2_SDF_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ps2_sdf_node_c {
    int32_t opcode;
    float   mat_id;
    int32_t is_id;
    int32_t pad0;
    float   pos[4];
    float   inv_r0[4];
    float   inv_r1[4];
    float   inv_r2[4];
    float   params[10];
    float   inv_k;
    int32_t pad1;
} ps2_sdf_node_c;

void ps2_sdf_bind_lut_c(
    const float *grid_f32,
    const int32_t *dims3,
    const float *origin3,
    const float *spacing3
);

void ps2_sdf_eval4_c(
    const float *px4,
    const float *py4,
    const float *pz4,
    const ps2_sdf_node_c *nodes,
    int32_t node_count,
    float *out_d4
);

void ps2_sdf_eval_batch_c(
    const float *points_xyz,
    int32_t count,
    const ps2_sdf_node_c *nodes,
    int32_t node_count,
    float *out_distances
);

void ps2_sdf_render_impostor_c(
    int32_t w,
    int32_t h,
    const float *ro3,
    const float *dir_c3,
    const float *rgt_c3,
    const float *upv_c3,
    float tan_box,
    const float *ldir3,
    const ps2_sdf_node_c *nodes,
    int32_t node_count,
    const float *hero_c3,
    float hero_r,
    int32_t *out_rgba
);

void ps2_sdf_render_orb_c(
    int32_t w,
    int32_t h,
    const float *ro3,
    const float *dir_c3,
    const float *rgt_c3,
    const float *upv_c3,
    float tan_box,
    const float *orb_c3,
    float orb_r,
    const float *ldir3,
    int32_t *out_rgba
);

void ps2_sdf_extract_mesh_c(
    const ps2_sdf_node_c *nodes,
    int32_t node_count,
    const float *center3,
    float half_extent,
    int32_t grid_n,
    int32_t max_verts,
    int32_t max_tris,
    float *out_pos_xyz,
    float *out_nrm_xyz,
    float *out_mat,
    int32_t *out_tris,
    int32_t *out_nv,
    int32_t *out_nt
);

#ifdef __cplusplus
}
#endif

#endif /* PS2_SDF_H */
