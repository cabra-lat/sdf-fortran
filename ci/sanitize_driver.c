#include "sdf_core.h"
#include "ps2_sdf.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

static void expect(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "FAIL  %s\n", msg);
        failures++;
    } else {
        printf("PASS  %s\n", msg);
    }
}

static void init_node(float *n, float tx, float ty, float tz,
                      float qw, float qx, float qy, float qz,
                      float p0, float p1, float p2, float p3) {
    memset(n, 0, sizeof(float) * SDF_NODE_STRIDE);
    n[0] = tx; n[1] = ty; n[2] = tz;
    n[3] = qw; n[4] = qx; n[5] = qy; n[6] = qz;
    n[7] = p0; n[8] = p1; n[9] = p2; n[10] = p3;
}

int main(void) {
    int32_t ops[3];
    float nodes[3 * SDF_NODE_STRIDE];
    float pts[9] = {0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.5f, 0.0f};
    float dists[3] = {-99.0f, -99.0f, -99.0f};
    float nrms[6] = {0};
    int32_t hits[2] = {-1, -1};
    float ro[6] = {0.0f, 0.0f, 5.0f, 0.0f, 6.0f, 0.0f};
    float rd[6] = {0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f};
    float rdist[2] = {-1.0f, -1.0f};
    float rpos[6] = {0};
    float shadows[2] = {-1.0f, -1.0f};
    int32_t dims[3] = {5, 5, 5};
    float org[3] = {-2.0f, -2.0f, -2.0f};
    float spc[3] = {1.0f, 1.0f, 1.0f};
    float grid[5 * 5 * 5];
    float g_grad[6] = {0};
    int32_t status;

    expect(strcmp(sdf_status_string(SDF_OK), "OK") == 0, "status string OK");
    expect(strcmp(sdf_status_string(SDF_INVALID_CSG), "INVALID_CSG") == 0, "status string INVALID_CSG");

    /* Sphere r=1 at origin union Plane y=-1 */
    ops[0] = SDF_PRIM_SPHERE;
    init_node(&nodes[0 * SDF_NODE_STRIDE], 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
              1.0f, 0.0f, 0.0f, 0.0f);
    ops[1] = SDF_PRIM_PLANE;
    init_node(&nodes[1 * SDF_NODE_STRIDE], 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
              0.0f, 1.0f, 0.0f, -1.0f);
    ops[2] = SDF_OP_UNION;
    init_node(&nodes[2 * SDF_NODE_STRIDE], 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
              0.0f, 0.0f, 0.0f, 0.0f);

    status = sdf_validate_scene_f32(ops, nodes, 3);
    expect(status == SDF_OK, "c_api validate valid scene");

    status = sdf_eval_primitive_batch_f32(SDF_PRIM_SPHERE, &nodes[0], pts, 3, dists);
    expect(status == SDF_OK && fabsf(dists[0] - 2.0f) < 1e-5f &&
           fabsf(dists[1] + 1.0f) < 1e-5f && fabsf(dists[2] - 0.5f) < 1e-5f,
           "c_api primitive sphere batch");

    status = sdf_eval_scene_batch_f32(ops, nodes, 3, pts, 3, dists);
    /* Union with plane y=-1 gives min(sphere=2, plane=1)=1 at (0,0,3) and 0.5 at (0,1.5,0) */
    expect(status == SDF_OK && fabsf(dists[0] - 1.0f) < 1e-5f &&
           fabsf(dists[1] + 1.0f) < 1e-5f && fabsf(dists[2] - 0.5f) < 1e-5f,
           "c_api eval scene batch");

    /* In-place aliased gradient */
    nrms[0] = 0.0f; nrms[1] = 0.0f; nrms[2] = 1.0f;
    nrms[3] = 0.0f; nrms[4] = 2.0f; nrms[5] = 0.0f;
    status = sdf_gradient_batch_f32(ops, nodes, 3, nrms, 2, 1e-3f, nrms);
    expect(status == SDF_OK && fabsf(nrms[2] - 1.0f) < 1e-3f, "c_api aliased gradient");

    /* Raymarch with NULL optional positions & shadows */
    status = sdf_raymarch_batch_f32(ops, nodes, 3, ro, rd, 2, 20.0f, 1e-4f, 64, 1.0f,
                                    hits, rdist, NULL);
    expect(status == SDF_OK && hits[0] == 1 && fabsf(rdist[0] - 4.0f) < 1e-3f && hits[1] == 0,
           "c_api raymarch with NULL out_positions_xyz");

    /* Raymarch aliasing out_positions_xyz == ray_origins_xyz */
    status = sdf_raymarch_batch_f32(ops, nodes, 3, ro, rd, 2, 20.0f, 1e-4f, 64, 1.0f,
                                    hits, rdist, ro);
    expect(status == SDF_OK && fabsf(ro[2] - 1.0f) < 1e-3f,
           "c_api raymarch aliased origin/position buffer");

    /* Restore ro[0..2] and check soft shadow */
    ro[0] = -2.5f; ro[1] = 0.0f; ro[2] = 0.0f; rd[0] = 1.0f; rd[1] = 0.0f; rd[2] = 0.0f;
    status = sdf_soft_shadow_batch_f32(ops, nodes, 3, ro, rd, 2, 0.05f, 8.0f, 8.0f, 1e-3f, 64, shadows);
    expect(status == SDF_OK && shadows[0] < 1e-3f && fabsf(shadows[1] - 1.0f) < 1e-5f,
           "c_api soft shadow batch");

    /* Grid bake and NULL-gradient / non-NULL-gradient sample */
    status = sdf_bake_grid_f32(ops, nodes, 3, dims, org, spc, grid);
    expect(status == SDF_OK, "c_api bake grid");
    status = sdf_sample_grid_batch_f32(grid, dims, org, spc, pts, 2, dists, NULL);
    expect(status == SDF_OK, "c_api sample grid with NULL gradients");
    status = sdf_sample_grid_batch_f32(grid, dims, org, spc, pts, 2, dists, g_grad);
    expect(status == SDF_OK && fabsf(g_grad[2] - 1.0f) < 0.25f, "c_api sample grid with gradients");

    /* NaN rejection leaves output untouched */
    pts[1] = NAN;
    dists[0] = 777.0f;
    status = sdf_eval_scene_batch_f32(ops, nodes, 3, pts, 2, dists);
    expect(status == SDF_INVALID_ARGUMENT && dists[0] == 777.0f,
           "c_api rejects NaN input with output untouched");

    /* NULL required pointer rejected */
    status = sdf_eval_scene_batch_f32(NULL, nodes, 3, pts, 2, dists);
    expect(status == SDF_INVALID_ARGUMENT, "c_api rejects NULL opcodes");

    /* Stage 2: CSG -> Mesh (size query, too small, extract) -> Voxelize Mesh -> Grid CSG -> Raymarch & Re-extract */
    {
        int32_t mdims[3] = {15, 15, 15};
        float morg[3] = {-1.8f, -1.8f, -1.8f};
        float mspc[3] = {3.6f / 14.0f, 3.6f / 14.0f, 3.6f / 14.0f};
        int32_t nv = 0, nt = 0;
        float mverts[3 * 8192];
        float mnorms[3 * 8192];
        int32_t mindices[3 * 16384];
        float vox_org[3], vox_spc[3];
        float vox_grid[15 * 15 * 15];

        status = sdf_extract_mesh_from_scene_f32(ops, nodes, 1, mdims, morg, mspc, 0.0f,
                                                 0, 0, NULL, NULL, NULL, &nv, &nt);
        expect(status == SDF_OK && nv > 20 && nt > 20, "c_api Stage 2 size-query CSG->Mesh");

        mverts[0] = -123.0f;
        status = sdf_extract_mesh_from_scene_f32(ops, nodes, 1, mdims, morg, mspc, 0.0f,
                                                 1, 1, mverts, mnorms, mindices, &nv, &nt);
        expect(status == SDF_BUFFER_TOO_SMALL && mverts[0] == -123.0f,
               "c_api Stage 2 BUFFER_TOO_SMALL leaves output untouched");

        status = sdf_extract_mesh_from_scene_f32(ops, nodes, 1, mdims, morg, mspc, 0.0f,
                                                 8192, 16384, mverts, mnorms, mindices, &nv, &nt);
        expect(status == SDF_OK && fabsf(mnorms[0]*mnorms[0] + mnorms[1]*mnorms[1] + mnorms[2]*mnorms[2] - 1.0f) < 1e-4f,
               "c_api Stage 2 extract CSG sphere -> indexed mesh");

        status = sdf_compute_mesh_bounds_f32(mverts, nv, mdims, 0.2f, vox_org, vox_spc);
        expect(status == SDF_OK, "c_api Stage 2 compute mesh bounds");

        status = sdf_voxelize_mesh_f32(mverts, nv, mindices, nt, mdims, vox_org, vox_spc,
                                       2, 2, vox_grid);
        expect(status == SDF_OK, "c_api Stage 2 voxelize mesh -> SDF grid");

        /* Evaluate Mesh + Sphere union with grid bank */
        int32_t g_ops[3] = {SDF_PRIM_GRID, SDF_PRIM_SPHERE, SDF_OP_UNION};
        float g_nodes[3 * SDF_NODE_STRIDE];
        int32_t g_off[1] = {0};
        float q_pts[6] = {0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f};
        float q_out[2] = {0};
        int32_t q_hits[2] = {0};
        float q_ro[6] = {0.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f};
        float q_rd[6] = {0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f};
        float q_rdist[2] = {0}, q_rpos[6] = {0}, q_sh[2] = {0}, q_nrm[6] = {0};
        float re_grid[15 * 15 * 15];
        int32_t nv2 = 0, nt2 = 0;

        init_node(&g_nodes[0 * SDF_NODE_STRIDE], 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                  0.0f, 0.0f, 0.0f, 0.0f);
        init_node(&g_nodes[1 * SDF_NODE_STRIDE], 3.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                  0.6f, 0.0f, 0.0f, 0.0f);
        init_node(&g_nodes[2 * SDF_NODE_STRIDE], 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                  0.0f, 0.0f, 0.0f, 0.0f);

        status = sdf_eval_scene_with_grids_f32(g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15,
                                               g_off, mdims, vox_org, vox_spc, 1, q_pts, 2, q_out);
        expect(status == SDF_OK && q_out[0] < -0.5f && fabsf(q_out[1] + 0.6f) < 1e-4f,
               "c_api Stage 2 eval scene with voxelized mesh grid node");

        status = sdf_gradient_with_grids_f32(g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15,
                                             g_off, mdims, vox_org, vox_spc, 1, q_pts, 1, 1e-2f, q_nrm);
        expect(status == SDF_OK, "c_api Stage 2 gradient with grids");

        status = sdf_raymarch_with_grids_f32(g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15,
                                             g_off, mdims, vox_org, vox_spc, 1,
                                             q_ro, q_rd, 2, 16.0f, 1e-3f, 96, 1.0f,
                                             q_hits, q_rdist, q_rpos);
        expect(status == SDF_OK && q_hits[0] == 1 && fabsf(q_rdist[0] - 4.0f) < 0.25f && q_hits[1] == 0,
               "c_api Stage 2 raymarch voxelized mesh CSG");

        status = sdf_soft_shadow_with_grids_f32(g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15,
                                                g_off, mdims, vox_org, vox_spc, 1,
                                                q_ro, q_rd, 2, 0.05f, 8.0f, 8.0f, 1e-3f, 64, q_sh);
        expect(status == SDF_OK, "c_api Stage 2 soft shadow with grids");

        status = sdf_bake_grid_with_grids_f32(g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15,
                                              g_off, mdims, vox_org, vox_spc, 1,
                                              mdims, morg, mspc, re_grid);
        expect(status == SDF_OK, "c_api Stage 2 bake grid with grids");

        status = sdf_extract_mesh_from_scene_with_grids_f32(
            g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15, g_off, mdims, vox_org, vox_spc, 1,
            mdims, morg, mspc, 0.0f, 8192, 16384, mverts, NULL, mindices, &nv2, &nt2);
        expect(status == SDF_OK && nv2 > 20 && nt2 > 20, "c_api Stage 2 re-extract CSG+Grid -> Mesh");

        /* Out-of-bounds grid_index rejected cleanly */
        g_nodes[0 * SDF_NODE_STRIDE + 7] = 5.0f;
        status = sdf_eval_scene_with_grids_f32(g_ops, g_nodes, 3, vox_grid, 15 * 15 * 15,
                                               g_off, mdims, vox_org, vox_spc, 1, q_pts, 1, q_out);
        expect(status == SDF_INVALID_CSG, "c_api Stage 2 rejects out-of-range grid_index");
    }

    /* ps2_sdf C ABI & COP2/fast-math fallback kernel */
    {
        ps2_sdf_node_c pnodes[3];
        float px4[4] = {0.0f, 1.0f, -1.0f, 3.0f};
        float py4[4] = {0.0f, 0.0f,  0.0f, 0.0f};
        float pz4[4] = {0.0f, 0.0f,  0.0f, 0.0f};
        float d4[4]  = {0};
        float batch_pts[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.8f, 0.0f, 0.0f};
        float batch_out[3] = {0};
        int32_t rgba[16 * 16];
        float ro3[3]  = {0.0f, 0.2f, 4.0f};
        float dir3[3] = {0.0f, 0.0f, -1.0f};
        float rgt3[3] = {1.0f, 0.0f, 0.0f};
        float upv3[3] = {0.0f, 1.0f, 0.0f};
        float ldir3[3]= {0.5f, 0.8f, 0.4f};
        float cen3[3] = {0.0f, 0.0f, 0.0f};

        memset(pnodes, 0, sizeof(pnodes));
        pnodes[0].opcode = SDF_PRIM_SPHERE;
        pnodes[0].mat_id = 1.0f;
        pnodes[0].is_id = 1;
        pnodes[0].pos[0] = -0.35f;
        pnodes[0].params[0] = 0.65f;

        pnodes[1].opcode = SDF_PRIM_SPHERE;
        pnodes[1].mat_id = 2.0f;
        pnodes[1].is_id = 1;
        pnodes[1].pos[0] = 0.35f;
        pnodes[1].params[0] = 0.65f;

        pnodes[2].opcode = SDF_OP_UNION;
        pnodes[2].is_id = 1;

        ps2_sdf_eval4_c(px4, py4, pz4, pnodes, 3, d4);
        /* Union at x=0: sphere(-0.35,r=0.65)-> -0.30, sphere(+0.35,r=0.65)-> -0.30 */
        /* At x=1.0: |1.0 - 0.35| - 0.65 = 0.0; at x=-1.0: 0.0; at x=3.0: 2.0 */
        expect(fabsf(d4[0] + 0.30f) < 1e-5f && fabsf(d4[1]) < 1e-5f &&
               fabsf(d4[2]) < 1e-5f && fabsf(d4[3] - 2.0f) < 1e-5f,
               "ps2_sdf_eval4_c union matches expected distances");

        ps2_sdf_eval_batch_c(batch_pts, 3, pnodes, 3, batch_out);
        expect(fabsf(batch_out[0] + 0.30f) < 1e-5f && fabsf(batch_out[1]) < 1e-5f &&
               fabsf(batch_out[2] - 0.80f) < 1e-5f,
               "ps2_sdf_eval_batch_c produces exact tail distances");

        memset(rgba, 0, sizeof(rgba));
        ps2_sdf_render_impostor_c(16, 16, ro3, dir3, rgt3, upv3, 0.40f, ldir3,
                                  pnodes, 3, cen3, 1.3f, rgba);
        expect((rgba[0] >> 24) == 0 && ((rgba[8 * 16 + 8] >> 24) & 0xff) > 100,
               "ps2_sdf_render_impostor_c renders opaque center & transparent corner");

        memset(rgba, 0, sizeof(rgba));
        ps2_sdf_render_orb_c(16, 16, ro3, dir3, rgt3, upv3, 0.35f, cen3, 0.5f, ldir3, rgba);
        expect((rgba[0] >> 24) == 0 && ((rgba[8 * 16 + 8] >> 24) & 0xff) == 128,
               "ps2_sdf_render_orb_c renders PS2 alpha=128 center & alpha=0 corner");

        {
            float lut[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
            int32_t ld[3] = {2, 2, 2};
            float lo[3] = {-1.0f, -1.0f, -1.0f};
            float ls[3] = {2.0f, 2.0f, 2.0f};
            ps2_sdf_node_c gnode;
            float gpt[3] = {0.0f, 0.0f, 0.0f}, gout = -1.0f;
            memset(&gnode, 0, sizeof(gnode));
            gnode.opcode = SDF_PRIM_GRID;
            gnode.mat_id = 1.0f;
            gnode.is_id = 1;
            ps2_sdf_bind_lut_c(lut, ld, lo, ls);
            ps2_sdf_eval_batch_c(gpt, 1, &gnode, 1, &gout);
            expect(fabsf(gout - 0.5f) < 1e-5f, "ps2_sdf_bind_lut_c + SDF_PRIM_GRID evaluates cleanly");
        }

        {
            static float vpos[3 * 2048], vnrm[3 * 2048], vmat[2048];
            static int32_t tris[3 * 4096];
            int32_t nv = 0, nt = 0;
            ps2_sdf_extract_mesh_c(pnodes, 3, cen3, 1.3f, 12, 2048, 4096,
                                   vpos, vnrm, vmat, tris, &nv, &nt);
            expect(nv > 50 && nt > 100 && tris[0] >= 0 && tris[0] < nv,
                   "ps2_sdf_extract_mesh_c extracts valid Surface Nets mesh under ASan/UBSan");
        }
    }

    printf("RESULT: %s (sanitizer driver, %d failure(s))\n",
           failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
