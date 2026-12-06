/* PS2 COP2 (VU0 4-wide SIMD), 16 KB Scratchpad SDF LUT, and -Ofast kernel
 * implementing ps2_sdf.h.
 * Under _EE, primitive transforms/evaluations and CSG reductions run in
 * genuine R5900 COP2 $vf registers, and static sub-assemblies baked via
 * `sdf_core` live in zero-wait-state 16 KB EE Scratchpad RAM (0x70000000).
 * On host targets (#else), uses a portable C mirror so `fpm test` and
 * ASan/UBSan verify parity cleanly.
 */
#if defined(_EE) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3", "fast-math", "no-unroll-loops")
#define PS2_NOINLINE __attribute__((noinline))
#else
#define PS2_NOINLINE
#endif

#include "../include/ps2_sdf.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(ps2_sdf_node_c) == 128, "ps2_sdf_node_c must remain 128 bytes (16B aligned)");
_Static_assert(offsetof(ps2_sdf_node_c, pos) == 16, "pos offset must be 16");
_Static_assert(offsetof(ps2_sdf_node_c, inv_r0) == 32, "inv_r0 offset must be 32");
_Static_assert(offsetof(ps2_sdf_node_c, params) == 80, "params offset must be 80");

enum {
    OP_SPHERE          = 1,
    OP_BOX             = 2,
    OP_ROUND_BOX       = 3,
    OP_CAPSULE         = 4,
    OP_CYLINDER        = 5,
    OP_TORUS           = 6,
    OP_ONION           = 10,
    OP_ROUND           = 11,
    OP_INVERT          = 12,
    OP_GRID            = 15,
    OP_UNION           = 20,
    OP_INTERSECT       = 21,
    OP_SUBTRACT        = 22,
    OP_SMOOTH_UNION    = 23,
    OP_SMOOTH_INTERSECT= 24,
    OP_SMOOTH_SUBTRACT = 25
};

enum { LUT_MAX_CELLS = 4096 };

#ifndef _EE
static float s_lut_host[LUT_MAX_CELLS];
#endif

static int32_t s_lut_nx = 0, s_lut_ny = 0, s_lut_nz = 0, s_lut_stride_z = 0;
static float   s_lut_ox = 0.0f, s_lut_oy = 0.0f, s_lut_oz = 0.0f;
static float   s_lut_bx = 0.0f, s_lut_by = 0.0f, s_lut_bz = 0.0f;
static float   s_lut_isx = 1.0f, s_lut_isy = 1.0f, s_lut_isz = 1.0f;
static int32_t s_lut_ready = 0;

static inline const float *lut_ptr(void) {
#ifdef _EE
    return (const float *)0x70000000u;
#else
    return s_lut_host;
#endif
}

void ps2_sdf_bind_lut_c(const float *grid_f32, const int32_t *dims3,
                        const float *origin3, const float *spacing3) {
    if (!grid_f32 || !dims3 || !origin3 || !spacing3) return;
    int32_t nx = dims3[0], ny = dims3[1], nz = dims3[2];
    if (nx < 2 || ny < 2 || nz < 2) return;
    int64_t ntot = (int64_t)nx * (int64_t)ny * (int64_t)nz;
    if (ntot > LUT_MAX_CELLS) return;
    if (spacing3[0] <= 0.0f || spacing3[1] <= 0.0f || spacing3[2] <= 0.0f) return;

#ifdef _EE
    volatile float *dst = (volatile float *)0x70000000u;
    for (int32_t i = 0; i < (int32_t)ntot; ++i) dst[i] = grid_f32[i];
#else
    memcpy(s_lut_host, grid_f32, (size_t)ntot * sizeof(float));
#endif

    s_lut_nx = nx; s_lut_ny = ny; s_lut_nz = nz;
    s_lut_stride_z = nx * ny;
    s_lut_ox = origin3[0]; s_lut_oy = origin3[1]; s_lut_oz = origin3[2];
    s_lut_bx = origin3[0] + (float)(nx - 1) * spacing3[0];
    s_lut_by = origin3[1] + (float)(ny - 1) * spacing3[1];
    s_lut_bz = origin3[2] + (float)(nz - 1) * spacing3[2];
    s_lut_isx = 1.0f / spacing3[0];
    s_lut_isy = 1.0f / spacing3[1];
    s_lut_isz = 1.0f / spacing3[2];
    s_lut_ready = 1;
}

static inline float clamp01f(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

static inline int clamp_u8(int x) {
    return x < 0 ? 0 : (x > 255 ? 255 : x);
}

static inline int32_t pack_rgba32(int r, int g, int b, int a) {
    uint32_t u = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
    return (int32_t)u;
}

static inline float fast_rsqrtf(float x) {
#ifdef _EE
    float r, one = 1.0f;
    __asm__("rsqrt.s %0, %1, %2" : "=f"(r) : "f"(one), "f"(x));
    return r;
#else
    return 1.0f / sqrtf(x);
#endif
}

#ifdef _EE
static ps2_sdf_node_c s_ee_nodes[64] __attribute__((aligned(16)));
#endif

static inline void align_nodes(const ps2_sdf_node_c *src, int32_t nc,
                               ps2_sdf_node_c *dst, const ps2_sdf_node_c **out_ptr) {
    if (((uintptr_t)src & 15u) == 0u) {
        *out_ptr = src;
    } else {
        int32_t n = nc > 64 ? 64 : nc;
        memcpy(dst, src, (size_t)n * sizeof(ps2_sdf_node_c));
        *out_ptr = dst;
    }
}

#ifdef _EE

static const float s_c_qtr[4] __attribute__((aligned(16))) = {0.25f, 0.0f, 0.0f, 0.0f};

#define VU0_LOAD_LOCAL(vx, vy, vz) \
    "lqc2 $vf1,  0(%[px])\n\t" \
    "lqc2 $vf2,  0(%[py])\n\t" \
    "lqc2 $vf3,  0(%[pz])\n\t" \
    "lqc2 $vf20, 16(%[nd])\n\t" \
    "vsubx.xyzw " vx ", $vf1, $vf20x\n\t" \
    "vsuby.xyzw " vy ", $vf2, $vf20y\n\t" \
    "vsubz.xyzw " vz ", $vf3, $vf20z\n\t"

#define VU0_SUB_TR_REGS(vx, vy, vz) \
    "lqc2 $vf20, 16(%[nd])\n\t" \
    "vsubx.xyzw " vx ", $vf1, $vf20x\n\t" \
    "vsuby.xyzw " vy ", $vf2, $vf20y\n\t" \
    "vsubz.xyzw " vz ", $vf3, $vf20z\n\t"

#define VU0_ROTATE_LOCAL \
    "lqc2 $vf21, 32(%[nd])\n\t" \
    "lqc2 $vf22, 48(%[nd])\n\t" \
    "lqc2 $vf23, 64(%[nd])\n\t" \
    "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" \
    "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" \
    "vmulz.xyzw $vf11, $vf6, $vf21z\n\t" \
    "vadd.xyzw  $vf7,  $vf7, $vf10\n\t" \
    "vadd.xyzw  $vf7,  $vf7, $vf11\n\t" \
    "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" \
    "vmuly.xyzw $vf10, $vf5, $vf22y\n\t" \
    "vmulz.xyzw $vf11, $vf6, $vf22z\n\t" \
    "vadd.xyzw  $vf8,  $vf8, $vf10\n\t" \
    "vadd.xyzw  $vf8,  $vf8, $vf11\n\t" \
    "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" \
    "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" \
    "vmulz.xyzw $vf11, $vf6, $vf23z\n\t" \
    "vadd.xyzw  $vf9,  $vf9, $vf10\n\t" \
    "vadd.xyzw  $vf9,  $vf9, $vf11\n\t"

#define VU0_BOX_CORE \
    "lqc2 $vf24, 80(%[nd])\n\t" \
    "vabs.xyzw $vf7, $vf7\n\t" \
    "vabs.xyzw $vf8, $vf8\n\t" \
    "vabs.xyzw $vf9, $vf9\n\t" \
    "vsubx.xyzw $vf7, $vf7, $vf24x\n\t" \
    "vsuby.xyzw $vf8, $vf8, $vf24y\n\t" \
    "vsubz.xyzw $vf9, $vf9, $vf24z\n\t" \
    "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t" \
    "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t" \
    "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t" \
    "vmul.xyzw $vf10, $vf10, $vf10\n\t" \
    "vmul.xyzw $vf11, $vf11, $vf11\n\t" \
    "vmul.xyzw $vf12, $vf12, $vf12\n\t" \
    "vadd.xyzw $vf10, $vf10, $vf11\n\t" \
    "vadd.xyzw $vf10, $vf10, $vf12\n\t" \
    "vsub.xyzw $vf13, $vf13, $vf13\n\t" \
    "vsqrt $Q, $vf10x\n\t" \
    "vmax.xyzw   $vf14, $vf8,  $vf9\n\t" \
    "vmax.xyzw   $vf14, $vf7,  $vf14\n\t" \
    "vminix.xyzw $vf14, $vf14, $vf0x\n\t" \
    "vwaitq\n\t" "vaddq.x $vf13, $vf13, $Q\n\t" \
    "vsqrt $Q, $vf10y\n\t" "vwaitq\n\t" "vaddq.y $vf13, $vf13, $Q\n\t" \
    "vsqrt $Q, $vf10z\n\t" "vwaitq\n\t" "vaddq.z $vf13, $vf13, $Q\n\t" \
    "vsqrt $Q, $vf10w\n\t" "vwaitq\n\t" "vaddq.w $vf13, $vf13, $Q\n\t" \
    "vadd.xyzw   $vf13, $vf13, $vf14\n\t"

#define VU0_TORUS_CORE_HEAD \
    "lqc2 $vf24, 80(%[nd])\n\t" \
    "vmul.xyzw $vf10, $vf7, $vf7\n\t" \
    "vmul.xyzw $vf11, $vf9, $vf9\n\t" \
    "vadd.xyzw $vf10, $vf10, $vf11\n\t" \
    "vsub.xyzw $vf12, $vf12, $vf12\n\t" \
    "vsqrt $Q, $vf10x\n\t" \
    "vmul.xyzw $vf11, $vf8,  $vf8\n\t" \
    "vwaitq\n\t" "vaddq.x $vf12, $vf12, $Q\n\t" \
    "vsqrt $Q, $vf10y\n\t" "vwaitq\n\t" "vaddq.y $vf12, $vf12, $Q\n\t" \
    "vsqrt $Q, $vf10z\n\t" "vwaitq\n\t" "vaddq.z $vf12, $vf12, $Q\n\t" \
    "vsqrt $Q, $vf10w\n\t" "vwaitq\n\t" "vaddq.w $vf12, $vf12, $Q\n\t" \
    "vsubx.xyzw $vf12, $vf12, $vf24x\n\t" \
    "vmul.xyzw $vf12, $vf12, $vf12\n\t" \
    "vadd.xyzw $vf10, $vf12, $vf11\n\t" \
    "vsub.xyzw $vf13, $vf13, $vf13\n\t" \
    "vsqrt $Q, $vf10x\n\t" "vwaitq\n\t" "vaddq.x $vf13, $vf13, $Q\n\t" \
    "vsqrt $Q, $vf10y\n\t" "vwaitq\n\t" "vaddq.y $vf13, $vf13, $Q\n\t" \
    "vsqrt $Q, $vf10z\n\t" "vwaitq\n\t" "vaddq.z $vf13, $vf13, $Q\n\t" \
    "vsqrt $Q, $vf10w\n\t" "vwaitq\n\t" "vaddq.w $vf13, $vf13, $Q\n\t" \
    "vsuby.xyzw $vf13, $vf13, $vf24y\n\t"

static inline void vu0_sphere4(const float *px4, const float *py4, const float *pz4,
                               const ps2_sdf_node_c *n, float *out4) {
    __asm__ volatile (
        "lqc2 $vf1, 0(%[px])\n\t"
        "lqc2 $vf2, 0(%[py])\n\t"
        "lqc2 $vf3, 0(%[pz])\n\t"
        "lqc2 $vf20, 16(%[nd])\n\t"
        "lqc2 $vf24, 80(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmul.xyzw $vf10, $vf4, $vf4\n\t"
        "vmul.xyzw $vf11, $vf5, $vf5\n\t"
        "vmul.xyzw $vf12, $vf6, $vf6\n\t"
        "vadd.xyzw $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw $vf10, $vf10, $vf12\n\t"
        "vsub.xyzw $vf13, $vf13, $vf13\n\t"
        "vsqrt $Q, $vf10x\n\t" "vwaitq\n\t" "vaddq.x $vf13, $vf13, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t" "vwaitq\n\t" "vaddq.y $vf13, $vf13, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t" "vwaitq\n\t" "vaddq.z $vf13, $vf13, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t" "vwaitq\n\t" "vaddq.w $vf13, $vf13, $Q\n\t"
        "vsubx.xyzw $vf13, $vf13, $vf24x\n\t"
        "sqc2 $vf13, 0(%[out])\n\t"
        : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
    );
}

static inline void vu0_box4(const float *px4, const float *py4, const float *pz4,
                            const ps2_sdf_node_c *n, int is_round, float *out4) {
    if (n->is_id) {
        if (is_round) {
            __asm__ volatile (
                VU0_LOAD_LOCAL("$vf7", "$vf8", "$vf9")
                VU0_BOX_CORE
                "vsubw.xyzw $vf13, $vf13, $vf24w\n\t"
                "sqc2 $vf13, 0(%[out])\n\t"
                : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
            );
        } else {
            __asm__ volatile (
                VU0_LOAD_LOCAL("$vf7", "$vf8", "$vf9")
                VU0_BOX_CORE
                "sqc2 $vf13, 0(%[out])\n\t"
                : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
            );
        }
    } else {
        if (is_round) {
            __asm__ volatile (
                VU0_LOAD_LOCAL("$vf4", "$vf5", "$vf6")
                VU0_ROTATE_LOCAL
                VU0_BOX_CORE
                "vsubw.xyzw $vf13, $vf13, $vf24w\n\t"
                "sqc2 $vf13, 0(%[out])\n\t"
                : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
            );
        } else {
            __asm__ volatile (
                VU0_LOAD_LOCAL("$vf4", "$vf5", "$vf6")
                VU0_ROTATE_LOCAL
                VU0_BOX_CORE
                "sqc2 $vf13, 0(%[out])\n\t"
                : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
            );
        }
    }
}

static inline void vu0_torus4(const float *px4, const float *py4, const float *pz4,
                              const ps2_sdf_node_c *n, float *out4) {
    if (n->is_id) {
        __asm__ volatile (
            VU0_LOAD_LOCAL("$vf7", "$vf8", "$vf9")
            VU0_TORUS_CORE_HEAD
            "sqc2 $vf13, 0(%[out])\n\t"
            : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
        );
    } else {
        __asm__ volatile (
            VU0_LOAD_LOCAL("$vf4", "$vf5", "$vf6")
            VU0_ROTATE_LOCAL
            VU0_TORUS_CORE_HEAD
            "sqc2 $vf13, 0(%[out])\n\t"
            : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n), [out]"r"(out4) : "memory"
        );
    }
}

static inline void vu0_smooth_bin4(float *a, const float *b, float k, float c4, int mode) {
    float kc[4] __attribute__((aligned(16))) = {k, c4, 0.0f, 0.0f};
    if (mode == 0) {
        __asm__ volatile (
            "lqc2 $vf10, 0(%[a])\n\t" "lqc2 $vf11, 0(%[b])\n\t" "lqc2 $vf24, 0(%[kc])\n\t"
            "vsub.xyzw  $vf13, $vf13, $vf13\n\t" "vaddx.xyzw $vf13, $vf13, $vf24x\n\t"
            "vsub.xyzw  $vf12, $vf10, $vf11\n\t" "vabs.xyzw  $vf12, $vf12\n\t"
            "vsub.xyzw  $vf12, $vf13, $vf12\n\t" "vmaxx.xyzw $vf12, $vf12, $vf0x\n\t"
            "vmul.xyzw  $vf12, $vf12, $vf12\n\t" "vmuly.xyzw $vf12, $vf12, $vf24y\n\t"
            "vmini.xyzw $vf10, $vf10, $vf11\n\t" "vsub.xyzw  $vf10, $vf10, $vf12\n\t"
            "sqc2 $vf10, 0(%[a])\n\t"
            : : [a]"r"(a), [b]"r"(b), [kc]"r"(kc) : "memory"
        );
    } else if (mode == 1) {
        __asm__ volatile (
            "lqc2 $vf10, 0(%[a])\n\t" "lqc2 $vf11, 0(%[b])\n\t" "lqc2 $vf24, 0(%[kc])\n\t"
            "vsub.xyzw  $vf13, $vf13, $vf13\n\t" "vaddx.xyzw $vf13, $vf13, $vf24x\n\t"
            "vsub.xyzw  $vf12, $vf10, $vf11\n\t" "vabs.xyzw  $vf12, $vf12\n\t"
            "vsub.xyzw  $vf12, $vf13, $vf12\n\t" "vmaxx.xyzw $vf12, $vf12, $vf0x\n\t"
            "vmul.xyzw  $vf12, $vf12, $vf12\n\t" "vmuly.xyzw $vf12, $vf12, $vf24y\n\t"
            "vmax.xyzw  $vf10, $vf10, $vf11\n\t" "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
            "sqc2 $vf10, 0(%[a])\n\t"
            : : [a]"r"(a), [b]"r"(b), [kc]"r"(kc) : "memory"
        );
    } else {
        __asm__ volatile (
            "lqc2 $vf10, 0(%[a])\n\t" "lqc2 $vf11, 0(%[b])\n\t" "lqc2 $vf24, 0(%[kc])\n\t"
            "vsub.xyzw  $vf14, $vf14, $vf14\n\t" "vsub.xyzw  $vf11, $vf14, $vf11\n\t"
            "vsub.xyzw  $vf13, $vf13, $vf13\n\t" "vaddx.xyzw $vf13, $vf13, $vf24x\n\t"
            "vsub.xyzw  $vf12, $vf10, $vf11\n\t" "vabs.xyzw  $vf12, $vf12\n\t"
            "vsub.xyzw  $vf12, $vf13, $vf12\n\t" "vmaxx.xyzw $vf12, $vf12, $vf0x\n\t"
            "vmul.xyzw  $vf12, $vf12, $vf12\n\t" "vmuly.xyzw $vf12, $vf12, $vf24y\n\t"
            "vmax.xyzw  $vf10, $vf10, $vf11\n\t" "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
            "sqc2 $vf10, 0(%[a])\n\t"
            : : [a]"r"(a), [b]"r"(b), [kc]"r"(kc) : "memory"
        );
    }
}

#endif /* _EE */

static PS2_NOINLINE void eval_lut_local4(const float *lx4, const float *ly4, const float *lz4, float *out4) {
    if (!s_lut_ready) {
        out4[0] = out4[1] = out4[2] = out4[3] = 100.0f;
        return;
    }
    const float *lut = lut_ptr();
    const int32_t nx = s_lut_nx, sz = s_lut_stride_z;
    const int32_t nx2 = nx - 2, ny2 = s_lut_ny - 2, nz2 = s_lut_nz - 2;
    const float fnx = (float)(nx - 1), fny = (float)(s_lut_ny - 1), fnz = (float)(s_lut_nz - 1);
    const float ox = s_lut_ox, oy = s_lut_oy, oz = s_lut_oz;
    const float bx = s_lut_bx, by = s_lut_by, bz = s_lut_bz;
    const float isx = s_lut_isx, isy = s_lut_isy, isz = s_lut_isz;

    for (int lane = 0; lane < 4; ++lane) {
        float fx = lx4[lane], fy = ly4[lane], fz = lz4[lane];
        float cx = fx < ox ? ox : (fx > bx ? bx : fx);
        float cy = fy < oy ? oy : (fy > by ? by : fy);
        float cz = fz < oz ? oz : (fz > bz ? bz : fz);
        float dx = fx - cx, dy = fy - cy, dz = fz - cz;
        float dbox2 = dx*dx + dy*dy + dz*dz;

        float gx = (cx - ox) * isx; if (gx < 0.0f) gx = 0.0f; else if (gx > fnx) gx = fnx;
        float gy = (cy - oy) * isy; if (gy < 0.0f) gy = 0.0f; else if (gy > fny) gy = fny;
        float gz = (cz - oz) * isz; if (gz < 0.0f) gz = 0.0f; else if (gz > fnz) gz = fnz;

        int32_t i0 = (int32_t)gx; if (i0 > nx2) i0 = nx2;
        int32_t j0 = (int32_t)gy; if (j0 > ny2) j0 = ny2;
        int32_t k0 = (int32_t)gz; if (k0 > nz2) k0 = nz2;
        float tx = gx - (float)i0, ty = gy - (float)j0, tz = gz - (float)k0;

        const float *g = lut + (k0 * sz + j0 * nx + i0);
        float c00 = g[0]  + (g[1]      - g[0])  * tx;
        float c10 = g[nx] + (g[nx + 1] - g[nx]) * tx;
        float c01 = g[sz] + (g[sz + 1] - g[sz]) * tx;
        float c11 = g[sz + nx] + (g[sz + nx + 1] - g[sz + nx]) * tx;
        float c0  = c00 + (c10 - c00) * ty;
        float c1  = c01 + (c11 - c01) * ty;
        float vin = c0  + (c1  - c0)  * tz;

        if (dbox2 > 0.0f) {
            float vp = vin > 0.0f ? vin : 0.0f;
            out4[lane] = sqrtf(dbox2 + vp * vp);
        } else {
            out4[lane] = vin;
        }
    }
}

static inline void eval_lut4_world(const float *px4, const float *py4, const float *pz4,
                                   const ps2_sdf_node_c *n, float *out4) {
    float lx4[4] __attribute__((aligned(16)));
    float ly4[4] __attribute__((aligned(16)));
    float lz4[4] __attribute__((aligned(16)));
#ifdef _EE
    if (n->is_id) {
        __asm__ volatile (
            VU0_LOAD_LOCAL("$vf7", "$vf8", "$vf9")
            "sqc2 $vf7, 0(%[lx])\n\t" "sqc2 $vf8, 0(%[ly])\n\t" "sqc2 $vf9, 0(%[lz])\n\t"
            : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n),
                [lx]"r"(lx4), [ly]"r"(ly4), [lz]"r"(lz4) : "memory"
        );
    } else {
        __asm__ volatile (
            VU0_LOAD_LOCAL("$vf4", "$vf5", "$vf6")
            VU0_ROTATE_LOCAL
            "sqc2 $vf7, 0(%[lx])\n\t" "sqc2 $vf8, 0(%[ly])\n\t" "sqc2 $vf9, 0(%[lz])\n\t"
            : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [nd]"r"(n),
                [lx]"r"(lx4), [ly]"r"(ly4), [lz]"r"(lz4) : "memory"
        );
    }
#else
    for (int lane = 0; lane < 4; ++lane) {
        float dx = px4[lane] - n->pos[0], dy = py4[lane] - n->pos[1], dz = pz4[lane] - n->pos[2];
        if (n->is_id) { lx4[lane] = dx; ly4[lane] = dy; lz4[lane] = dz; }
        else {
            lx4[lane] = n->inv_r0[0]*dx + n->inv_r0[1]*dy + n->inv_r0[2]*dz;
            ly4[lane] = n->inv_r1[0]*dx + n->inv_r1[1]*dy + n->inv_r1[2]*dz;
            lz4[lane] = n->inv_r2[0]*dx + n->inv_r2[1]*dy + n->inv_r2[2]*dz;
        }
    }
#endif
    eval_lut_local4(lx4, ly4, lz4, out4);
}

#ifdef _EE

static inline int check_cop2_fast_scene(const ps2_sdf_node_c *nodes, int32_t nc) {
    if (nc == 3 &&
        nodes[0].opcode == OP_ROUND_BOX &&
        nodes[1].opcode == OP_SPHERE &&
        nodes[2].opcode == OP_SMOOTH_SUBTRACT &&
        nodes[0].is_id != 0 &&
        nodes[0].pos[0] == 0.0f && nodes[0].pos[1] == 0.0f && nodes[0].pos[2] == 0.0f) {
        return 5;
    }
    if (nc == 5 &&
        nodes[0].opcode == OP_ROUND_BOX &&
        nodes[1].opcode == OP_SPHERE &&
        nodes[2].opcode == OP_SMOOTH_SUBTRACT &&
        nodes[3].opcode == OP_SPHERE &&
        nodes[4].opcode == OP_SMOOTH_UNION &&
        nodes[1].pos[0] == nodes[3].pos[0] &&
        nodes[1].pos[1] == nodes[3].pos[1] &&
        nodes[1].pos[2] == nodes[3].pos[2]) {
        if (nodes[0].is_id != 0 &&
            nodes[0].pos[0] == 0.0f && nodes[0].pos[1] == 0.0f && nodes[0].pos[2] == 0.0f) {
            return 4;
        }
        return 3;
    }
    if (nc == 7 &&
        nodes[0].opcode == OP_ROUND_BOX &&
        nodes[1].opcode == OP_SPHERE &&
        nodes[2].opcode == OP_SMOOTH_SUBTRACT &&
        nodes[3].opcode == OP_TORUS &&
        nodes[4].opcode == OP_SMOOTH_UNION &&
        nodes[5].opcode == OP_TORUS &&
        nodes[6].opcode == OP_SMOOTH_UNION) {
        return 2;
    }
    int depth = 0;
    for (int32_t i = 0; i < nc; ++i) {
        int op = nodes[i].opcode;
        if (op == OP_SPHERE || op == OP_BOX || op == OP_ROUND_BOX || op == OP_TORUS || op == OP_GRID) {
            depth++;
            if (depth > 4) return 0;
        } else if (op == OP_ONION || op == OP_ROUND || op == OP_INVERT) {
            if (depth < 1) return 0;
        } else if (op >= OP_UNION && op <= OP_SMOOTH_SUBTRACT) {
            if (depth < 2) return 0;
            depth--;
        } else {
            return 0;
        }
    }
    return depth == 1;
}

/* Ultra-fast 8-vsqrt interleaved COP2 evaluator for the 3-node carved RoundBox CSG:
 * [0:RoundBox (centered at origin, identity rot), 1:CavitySphere, 2:SmoothSub].
 * Assumes $vf1,$vf2,$vf3 = (px4,py4,pz4) and $vf19 = s_c_qtr already loaded.
 * Leaves final distance in $vf15; preserves $vf1..$vf3, $vf19, $vf26..$vf30.
 */
static inline void eval4_cop2_carve3_local_loaded(const ps2_sdf_node_c *n) {
    __asm__ volatile (
        "lqc2 $vf31,  80(%[nd])\n\t"
        "vabs.xyzw  $vf7,  $vf1\n\t"  "vabs.xyzw $vf8, $vf2\n\t"  "vabs.xyzw $vf9, $vf3\n\t"
        "vsubx.xyzw $vf7,  $vf7, $vf31x\n\t"
        "vsuby.xyzw $vf8,  $vf8, $vf31y\n\t"
        "vsubz.xyzw $vf9,  $vf9, $vf31z\n\t"
        "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t"
        "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t"
        "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t"
        "vmul.xyzw  $vf10, $vf10, $vf10\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmul.xyzw  $vf12, $vf12, $vf12\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
        "vmax.xyzw  $vf14, $vf8,  $vf9\n\t"
        "vmax.xyzw  $vf14, $vf7,  $vf14\n\t"
        "vminix.xyzw $vf14, $vf14, $vf0x\n\t"

        /* Hide CavitySphere sqdist & param loads inside Box 4x vsqrt delays */
        "vsub.xyzw $vf15, $vf15, $vf15\n\t"
        "vsqrt $Q, $vf10x\n\t"
        "lqc2 $vf20, 144(%[nd])\n\t"   /* Cav center */
        "lqc2 $vf24, 208(%[nd])\n\t"   /* R_cav */
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t"
        "vmul.xyzw $vf11, $vf4, $vf4\n\t"
        "vmul.xyzw $vf5,  $vf5, $vf5\n\t"
        "vmul.xyzw $vf6,  $vf6, $vf6\n\t"
        "vadd.xyzw $vf11, $vf11, $vf5\n\t"
        "vadd.xyzw $vf11, $vf11, $vf6\n\t"
        "vwaitq\n\t" "vaddq.y $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t"
        "lqc2 $vf20, 336(%[nd])\n\t"   /* k2 */
        "lqc2 $vf21, 368(%[nd])\n\t"   /* inv_k2 (.z) */
        "vwaitq\n\t" "vaddq.z $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t"
        "vsub.xyzw $vf16, $vf16, $vf16\n\t"
        "vsub.xyzw $vf12, $vf12, $vf12\n\t"
        "vaddx.xyzw $vf12, $vf12, $vf20x\n\t"
        "vwaitq\n\t" "vaddq.w $vf15, $vf15, $Q\n\t"

        /* Hide Box finalize inside CavitySphere 4x vsqrt delays */
        "vsqrt $Q, $vf11x\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf14\n\t"
        "vsubw.xyzw $vf15, $vf15, $vf31w\n\t"
        "vwaitq\n\t" "vaddq.x $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11y\n\t" "vwaitq\n\t" "vaddq.y $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11z\n\t" "vwaitq\n\t" "vaddq.z $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11w\n\t" "vwaitq\n\t" "vaddq.w $vf16, $vf16, $Q\n\t"

        /* d_cav = $vf16 - R_cav */
        "vsubx.xyzw $vf17, $vf16, $vf24x\n\t"

        /* SmoothSubtract(Box:$vf15, Cav:$vf17, n[2]) -> $vf15 */
        "vsub.xyzw  $vf10, $vf10, $vf10\n\t"
        "vsub.xyzw  $vf17, $vf10, $vf17\n\t"
        "vsub.xyzw  $vf11, $vf15, $vf17\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf12, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf21z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmax.xyzw  $vf15, $vf15, $vf17\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf11\n\t"
        : : [nd]"r"(n), "m"(*(const ps2_sdf_node_c (*)[3])n)
    );
}

/* Ultra-fast 8-vsqrt interleaved COP2 evaluator for the 5-node dynamic morph CSG:
 * [0:RoundBox, 1:CavitySphere, 2:SmoothSub, 3:CoreSphere (same center), 4:SmoothUnion].
 * Shares a single 4-vsqrt distance calculation across both concentric spheres.
 * Assumes $vf1,$vf2,$vf3 = (px4,py4,pz4) and $vf19 = s_c_qtr already loaded.
 * Leaves final distance in $vf15; preserves $vf1..$vf3, $vf19, $vf26..$vf30.
 */
static inline void eval4_cop2_morph5_local_loaded(const ps2_sdf_node_c *n) {
    __asm__ volatile (
        "lqc2 $vf31,  80(%[nd])\n\t"
        "vabs.xyzw  $vf7,  $vf1\n\t"  "vabs.xyzw $vf8, $vf2\n\t"  "vabs.xyzw $vf9, $vf3\n\t"
        "vsubx.xyzw $vf7,  $vf7, $vf31x\n\t"
        "vsuby.xyzw $vf8,  $vf8, $vf31y\n\t"
        "vsubz.xyzw $vf9,  $vf9, $vf31z\n\t"
        "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t"
        "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t"
        "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t"
        "vmul.xyzw  $vf10, $vf10, $vf10\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmul.xyzw  $vf12, $vf12, $vf12\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
        "vmax.xyzw  $vf14, $vf8,  $vf9\n\t"
        "vmax.xyzw  $vf14, $vf7,  $vf14\n\t"
        "vminix.xyzw $vf14, $vf14, $vf0x\n\t"

        /* Hide Sphere sqdist & param loads inside Box 4x vsqrt delays */
        "vsub.xyzw $vf15, $vf15, $vf15\n\t"
        "vsqrt $Q, $vf10x\n\t"
        "lqc2 $vf20, 144(%[nd])\n\t"
        "lqc2 $vf24, 208(%[nd])\n\t"   /* R_cav */
        "lqc2 $vf25, 464(%[nd])\n\t"   /* R_core */
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t"
        "vmul.xyzw $vf11, $vf4, $vf4\n\t"
        "vmul.xyzw $vf5,  $vf5, $vf5\n\t"
        "vmul.xyzw $vf6,  $vf6, $vf6\n\t"
        "vadd.xyzw $vf11, $vf11, $vf5\n\t"
        "vadd.xyzw $vf11, $vf11, $vf6\n\t"
        "vwaitq\n\t" "vaddq.y $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t"
        "lqc2 $vf20, 336(%[nd])\n\t"   /* k2 */
        "lqc2 $vf21, 368(%[nd])\n\t"   /* inv_k2 (.z) */
        "lqc2 $vf22, 592(%[nd])\n\t"   /* k4 */
        "lqc2 $vf23, 624(%[nd])\n\t"   /* inv_k4 (.z) */
        "vwaitq\n\t" "vaddq.z $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t"
        "vsub.xyzw $vf16, $vf16, $vf16\n\t"
        "vsub.xyzw $vf12, $vf12, $vf12\n\t"
        "vaddx.xyzw $vf12, $vf12, $vf20x\n\t"
        "vwaitq\n\t" "vaddq.w $vf15, $vf15, $Q\n\t"

        /* Hide Box finalize inside Sphere 4x vsqrt delays */
        "vsqrt $Q, $vf11x\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf14\n\t"
        "vsubw.xyzw $vf15, $vf15, $vf31w\n\t"
        "vsub.xyzw  $vf13, $vf13, $vf13\n\t"
        "vaddx.xyzw $vf13, $vf13, $vf22x\n\t"
        "vwaitq\n\t" "vaddq.x $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11y\n\t" "vwaitq\n\t" "vaddq.y $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11z\n\t" "vwaitq\n\t" "vaddq.z $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11w\n\t" "vwaitq\n\t" "vaddq.w $vf16, $vf16, $Q\n\t"

        /* d_cav = $vf16 - R_cav, d_core = $vf16 - R_core */
        "vsubx.xyzw $vf17, $vf16, $vf24x\n\t"
        "vsubx.xyzw $vf18, $vf16, $vf25x\n\t"

        /* SmoothSubtract(Box:$vf15, Cav:$vf17, n[2]) -> $vf15 */
        "vsub.xyzw  $vf10, $vf10, $vf10\n\t"
        "vsub.xyzw  $vf17, $vf10, $vf17\n\t"
        "vsub.xyzw  $vf11, $vf15, $vf17\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf12, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf21z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmax.xyzw  $vf15, $vf15, $vf17\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf11\n\t"

        /* SmoothUnion(Carved:$vf15, Core:$vf18, n[4]) -> $vf15 */
        "vsub.xyzw  $vf11, $vf15, $vf18\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf13, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf23z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmini.xyzw $vf15, $vf15, $vf18\n\t"
        "vsub.xyzw  $vf15, $vf15, $vf11\n\t"
        : : [nd]"r"(n), "m"(*(const ps2_sdf_node_c (*)[5])n)
    );
}

static PS2_NOINLINE void eval4_cop2_morph5_loaded(const ps2_sdf_node_c *n) {
    __asm__ volatile (
        "lqc2 $vf20,  16(%[nd])\n\t"
        "lqc2 $vf21,  32(%[nd])\n\t"
        "lqc2 $vf22,  48(%[nd])\n\t"
        "lqc2 $vf23,  64(%[nd])\n\t"
        "lqc2 $vf31,  80(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" "vmulz.xyzw $vf11, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf10\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf11\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf10, $vf5, $vf22y\n\t" "vmulz.xyzw $vf11, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf10\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf11\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" "vmulz.xyzw $vf11, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf10\n\t"  "vadd.xyzw  $vf9,  $vf9, $vf11\n\t"
        "vabs.xyzw  $vf7,  $vf7\n\t"  "vabs.xyzw $vf8, $vf8\n\t"  "vabs.xyzw $vf9, $vf9\n\t"
        "vsubx.xyzw $vf7,  $vf7, $vf31x\n\t"
        "vsuby.xyzw $vf8,  $vf8, $vf31y\n\t"
        "vsubz.xyzw $vf9,  $vf9, $vf31z\n\t"
        "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t"
        "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t"
        "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t"
        "vmul.xyzw  $vf10, $vf10, $vf10\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmul.xyzw  $vf12, $vf12, $vf12\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
        "vmax.xyzw  $vf14, $vf8,  $vf9\n\t"
        "vmax.xyzw  $vf14, $vf7,  $vf14\n\t"
        "vminix.xyzw $vf14, $vf14, $vf0x\n\t"

        /* Hide Sphere sqdist & param loads inside Box 4x vsqrt delays */
        "vsub.xyzw $vf15, $vf15, $vf15\n\t"
        "vsqrt $Q, $vf10x\n\t"
        "lqc2 $vf20, 144(%[nd])\n\t"
        "lqc2 $vf24, 208(%[nd])\n\t"   /* R_cav */
        "lqc2 $vf25, 464(%[nd])\n\t"   /* R_core */
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t"
        "vmul.xyzw $vf11, $vf4, $vf4\n\t"
        "vmul.xyzw $vf5,  $vf5, $vf5\n\t"
        "vmul.xyzw $vf6,  $vf6, $vf6\n\t"
        "vadd.xyzw $vf11, $vf11, $vf5\n\t"
        "vadd.xyzw $vf11, $vf11, $vf6\n\t"
        "vwaitq\n\t" "vaddq.y $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t"
        "lqc2 $vf20, 336(%[nd])\n\t"   /* k2 */
        "lqc2 $vf21, 368(%[nd])\n\t"   /* inv_k2 (.z) */
        "lqc2 $vf22, 592(%[nd])\n\t"   /* k4 */
        "lqc2 $vf23, 624(%[nd])\n\t"   /* inv_k4 (.z) */
        "vwaitq\n\t" "vaddq.z $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t"
        "vsub.xyzw $vf16, $vf16, $vf16\n\t"
        "vsub.xyzw $vf12, $vf12, $vf12\n\t"
        "vaddx.xyzw $vf12, $vf12, $vf20x\n\t"
        "vwaitq\n\t" "vaddq.w $vf15, $vf15, $Q\n\t"

        /* Hide Box finalize inside Sphere 4x vsqrt delays */
        "vsqrt $Q, $vf11x\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf14\n\t"
        "vsubw.xyzw $vf15, $vf15, $vf31w\n\t"
        "vsub.xyzw  $vf13, $vf13, $vf13\n\t"
        "vaddx.xyzw $vf13, $vf13, $vf22x\n\t"
        "vwaitq\n\t" "vaddq.x $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11y\n\t" "vwaitq\n\t" "vaddq.y $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11z\n\t" "vwaitq\n\t" "vaddq.z $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11w\n\t" "vwaitq\n\t" "vaddq.w $vf16, $vf16, $Q\n\t"

        /* d_cav = $vf16 - R_cav, d_core = $vf16 - R_core */
        "vsubx.xyzw $vf17, $vf16, $vf24x\n\t"
        "vsubx.xyzw $vf18, $vf16, $vf25x\n\t"

        /* SmoothSubtract(Box:$vf15, Cav:$vf17, n[2]) -> $vf15 */
        "vsub.xyzw  $vf10, $vf10, $vf10\n\t"
        "vsub.xyzw  $vf17, $vf10, $vf17\n\t"
        "vsub.xyzw  $vf11, $vf15, $vf17\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf12, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf21z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmax.xyzw  $vf15, $vf15, $vf17\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf11\n\t"

        /* SmoothUnion(Carved:$vf15, Core:$vf18, n[4]) -> $vf15 */
        "vsub.xyzw  $vf11, $vf15, $vf18\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf13, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf23z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmini.xyzw $vf15, $vf15, $vf18\n\t"
        "vsub.xyzw  $vf15, $vf15, $vf11\n\t"
        : : [nd]"r"(n), "m"(*(const ps2_sdf_node_c (*)[5])n)
    );
}

static PS2_NOINLINE void eval4_cop2_hero7_loaded(const ps2_sdf_node_c *n) {
    __asm__ volatile (
        "lqc2 $vf20,  16(%[nd])\n\t"
        "lqc2 $vf21,  32(%[nd])\n\t"
        "lqc2 $vf22,  48(%[nd])\n\t"
        "lqc2 $vf23,  64(%[nd])\n\t"
        "lqc2 $vf31,  80(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" "vmulz.xyzw $vf11, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf10\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf11\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf10, $vf5, $vf22y\n\t" "vmulz.xyzw $vf11, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf10\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf11\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" "vmulz.xyzw $vf11, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf10\n\t"  "vadd.xyzw  $vf9,  $vf9, $vf11\n\t"
        "vabs.xyzw  $vf7,  $vf7\n\t"  "vabs.xyzw $vf8, $vf8\n\t"  "vabs.xyzw $vf9, $vf9\n\t"
        "vsubx.xyzw $vf7,  $vf7, $vf31x\n\t"
        "vsuby.xyzw $vf8,  $vf8, $vf31y\n\t"
        "vsubz.xyzw $vf9,  $vf9, $vf31z\n\t"
        "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t"
        "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t"
        "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t"
        "vmul.xyzw  $vf10, $vf10, $vf10\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmul.xyzw  $vf12, $vf12, $vf12\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
        "vmax.xyzw  $vf14, $vf8,  $vf9\n\t"
        "vmax.xyzw  $vf14, $vf7,  $vf14\n\t"
        "vminix.xyzw $vf14, $vf14, $vf0x\n\t"

        "lqc2 $vf20, 144(%[nd])\n\t"
        "lqc2 $vf25, 208(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmul.xyzw  $vf11, $vf4, $vf4\n\t" "vmul.xyzw $vf5, $vf5, $vf5\n\t" "vmul.xyzw $vf6, $vf6, $vf6\n\t"
        "vadd.xyzw  $vf11, $vf11, $vf5\n\t" "vadd.xyzw $vf11, $vf11, $vf6\n\t"

        "vsub.xyzw $vf15, $vf15, $vf15\n\t"
        "vsqrt $Q, $vf10x\n\t"
        "lqc2 $vf20, 400(%[nd])\n\t"
        "lqc2 $vf21, 416(%[nd])\n\t"
        "lqc2 $vf22, 432(%[nd])\n\t"
        "lqc2 $vf23, 448(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf12, $vf5, $vf21y\n\t" "vmulz.xyzw $vf13, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf12\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf13\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf12, $vf5, $vf22y\n\t"
        "vwaitq\n\t" "vaddq.y $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t"
        "vmulz.xyzw $vf13, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf12\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf13\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf12, $vf5, $vf23y\n\t" "vmulz.xyzw $vf13, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf12\n\t"
        "vwaitq\n\t" "vaddq.z $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf13\n\t"
        "vmul.xyzw  $vf12, $vf7, $vf7\n\t"
        "vmul.xyzw  $vf9,  $vf9, $vf9\n\t"
        "vadd.xyzw  $vf12, $vf12, $vf9\n\t"
        "vmul.xyzw  $vf13, $vf8,  $vf8\n\t"
        "vwaitq\n\t" "vaddq.w $vf15, $vf15, $Q\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf14\n\t"
        "vsubw.xyzw $vf15, $vf15, $vf31w\n\t"

        "vsub.xyzw $vf16, $vf16, $vf16\n\t"
        "vsqrt $Q, $vf11x\n\t"
        "lqc2 $vf20, 656(%[nd])\n\t"
        "lqc2 $vf21, 672(%[nd])\n\t"
        "lqc2 $vf22, 688(%[nd])\n\t"
        "lqc2 $vf23, 704(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11y\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" "vmulz.xyzw $vf14, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf10\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf14\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf10, $vf5, $vf22y\n\t"
        "vwaitq\n\t" "vaddq.y $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11z\n\t"
        "vmulz.xyzw $vf14, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf10\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf14\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" "vmulz.xyzw $vf14, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf10\n\t"
        "vwaitq\n\t" "vaddq.z $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11w\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf14\n\t"
        "vmul.xyzw  $vf21, $vf7, $vf7\n\t"
        "vmul.xyzw  $vf9,  $vf9, $vf9\n\t"
        "vadd.xyzw  $vf21, $vf21, $vf9\n\t"
        "vmul.xyzw  $vf22, $vf8,  $vf8\n\t"
        "vwaitq\n\t" "vaddq.w $vf16, $vf16, $Q\n\t"
        "vsubx.xyzw $vf16, $vf16, $vf25x\n\t"

        "vsub.xyzw $vf14, $vf14, $vf14\n\t"
        "vsqrt $Q, $vf12x\n\t"
        "lqc2 $vf20, 336(%[nd])\n\t"
        "lqc2 $vf23, 368(%[nd])\n\t"
        "vsub.xyzw  $vf10, $vf10, $vf10\n\t"
        "vsub.xyzw  $vf16, $vf10, $vf16\n\t"
        "vaddx.xyzw $vf10, $vf10, $vf20x\n\t"
        "vsub.xyzw  $vf11, $vf15, $vf16\n\t"
        "vwaitq\n\t" "vaddq.x $vf14, $vf14, $Q\n\t"
        "vsqrt $Q, $vf12y\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf10, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf23z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vwaitq\n\t" "vaddq.y $vf14, $vf14, $Q\n\t"
        "vsqrt $Q, $vf12z\n\t"
        "vmax.xyzw  $vf15, $vf15, $vf16\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf11\n\t"
        "lqc2 $vf24, 464(%[nd])\n\t"
        "lqc2 $vf25, 720(%[nd])\n\t"
        "vwaitq\n\t" "vaddq.z $vf14, $vf14, $Q\n\t"
        "vsqrt $Q, $vf12w\n\t"
        "vsub.xyzw $vf17, $vf17, $vf17\n\t"
        "vsub.xyzw $vf23, $vf23, $vf23\n\t"
        "vwaitq\n\t" "vaddq.w $vf14, $vf14, $Q\n\t"
        "vsubx.xyzw $vf14, $vf14, $vf24x\n\t"
        "vmul.xyzw  $vf14, $vf14, $vf14\n\t"
        "vadd.xyzw  $vf14, $vf14, $vf13\n\t"

        "vsqrt $Q, $vf14x\n\t" "vwaitq\n\t" "vaddq.x $vf17, $vf17, $Q\n\t"
        "vsqrt $Q, $vf14y\n\t" "vwaitq\n\t" "vaddq.y $vf17, $vf17, $Q\n\t"
        "vsqrt $Q, $vf14z\n\t" "vwaitq\n\t" "vaddq.z $vf17, $vf17, $Q\n\t"
        "vsqrt $Q, $vf14w\n\t" "vwaitq\n\t" "vaddq.w $vf17, $vf17, $Q\n\t"
        "vsuby.xyzw $vf17, $vf17, $vf24y\n\t"

        "vsqrt $Q, $vf21x\n\t"
        "lqc2 $vf20, 592(%[nd])\n\t"
        "lqc2 $vf24, 624(%[nd])\n\t"
        "vsub.xyzw  $vf10, $vf10, $vf10\n\t"
        "vaddx.xyzw $vf10, $vf10, $vf20x\n\t"
        "vsub.xyzw  $vf11, $vf15, $vf17\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf10, $vf11\n\t"
        "vwaitq\n\t" "vaddq.x $vf23, $vf23, $Q\n\t"
        "vsqrt $Q, $vf21y\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf24z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmini.xyzw $vf15, $vf15, $vf17\n\t"
        "vsub.xyzw  $vf15, $vf15, $vf11\n\t"
        "lqc2 $vf20, 848(%[nd])\n\t"
        "vwaitq\n\t" "vaddq.y $vf23, $vf23, $Q\n\t"
        "vsqrt $Q, $vf21z\n\t"
        "lqc2 $vf24, 880(%[nd])\n\t"
        "vsub.xyzw $vf18, $vf18, $vf18\n\t"
        "vwaitq\n\t" "vaddq.z $vf23, $vf23, $Q\n\t"
        "vsqrt $Q, $vf21w\n\t"
        "vsub.xyzw $vf10, $vf10, $vf10\n\t"
        "vaddx.xyzw $vf10, $vf10, $vf20x\n\t"
        "vwaitq\n\t" "vaddq.w $vf23, $vf23, $Q\n\t"
        "vsubx.xyzw $vf23, $vf23, $vf25x\n\t"
        "vmul.xyzw  $vf23, $vf23, $vf23\n\t"
        "vadd.xyzw  $vf23, $vf23, $vf22\n\t"

        "vsqrt $Q, $vf23x\n\t" "vwaitq\n\t" "vaddq.x $vf18, $vf18, $Q\n\t"
        "vsqrt $Q, $vf23y\n\t" "vwaitq\n\t" "vaddq.y $vf18, $vf18, $Q\n\t"
        "vsqrt $Q, $vf23z\n\t" "vwaitq\n\t" "vaddq.z $vf18, $vf18, $Q\n\t"
        "vsqrt $Q, $vf23w\n\t" "vwaitq\n\t" "vaddq.w $vf18, $vf18, $Q\n\t"
        "vsuby.xyzw $vf18, $vf18, $vf25y\n\t"

        "vsub.xyzw  $vf11, $vf15, $vf18\n\t"
        "vabs.xyzw  $vf11, $vf11\n\t"
        "vsub.xyzw  $vf11, $vf10, $vf11\n\t"
        "vmaxx.xyzw $vf11, $vf11, $vf0x\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmulz.xyzw $vf11, $vf11, $vf24z\n\t"
        "vmulx.xyzw $vf11, $vf11, $vf19x\n\t"
        "vmini.xyzw $vf15, $vf15, $vf18\n\t"
        "vsub.xyzw  $vf15, $vf15, $vf11\n\t"
        : : [nd]"r"(n), "m"(*(const ps2_sdf_node_c (*)[7])n)
    );
}

#define VU0_PUSH_SP(sp_val) \
    do { \
        if ((sp_val) == 0)      __asm__ volatile ("vaddx.xyzw $vf15, $vf13, $vf0x"); \
        else if ((sp_val) == 1) __asm__ volatile ("vaddx.xyzw $vf16, $vf13, $vf0x"); \
        else if ((sp_val) == 2) __asm__ volatile ("vaddx.xyzw $vf17, $vf13, $vf0x"); \
        else                    __asm__ volatile ("vaddx.xyzw $vf18, $vf13, $vf0x"); \
    } while (0)

#define VU0_UNARY_SP(sp_val, insn) \
    do { \
        if ((sp_val) == 1)      __asm__ volatile (insn("$vf15") : : [nd]"r"(n), "m"(*n)); \
        else if ((sp_val) == 2) __asm__ volatile (insn("$vf16") : : [nd]"r"(n), "m"(*n)); \
        else if ((sp_val) == 3) __asm__ volatile (insn("$vf17") : : [nd]"r"(n), "m"(*n)); \
        else                    __asm__ volatile (insn("$vf18") : : [nd]"r"(n), "m"(*n)); \
    } while (0)

#define VU0_UNARY_OP_NOARG(sp_val, op_body) \
    do { \
        if ((sp_val) == 1)      __asm__ volatile (op_body("$vf15")); \
        else if ((sp_val) == 2) __asm__ volatile (op_body("$vf16")); \
        else if ((sp_val) == 3) __asm__ volatile (op_body("$vf17")); \
        else                    __asm__ volatile (op_body("$vf18")); \
    } while (0)

#define VU0_ONION_ASM(r) "lqc2 $vf24, 80(%[nd])\n\t" "vabs.xyzw " r ", " r "\n\t" "vsubx.xyzw " r ", " r ", $vf24x"
#define VU0_ROUND_ASM(r) "lqc2 $vf24, 80(%[nd])\n\t" "vsubx.xyzw " r ", " r ", $vf24x"
#define VU0_INV_ASM(r)   "vsub.xyzw $vf14, $vf14, $vf14\n\t" "vsub.xyzw " r ", $vf14, " r

#define VU0_BIN_CASE_N(va, vb, body) \
    __asm__ volatile (body(va, vb) : : [nd]"r"(n), "m"(*n))

#define VU0_BIN_CASE_NOARG(va, vb, body) \
    __asm__ volatile (body(va, vb))

#define VU0_DISPATCH_BIN(sp_val, body) \
    do { \
        if ((sp_val) == 2)      VU0_BIN_CASE_N("$vf15", "$vf16", body); \
        else if ((sp_val) == 3) VU0_BIN_CASE_N("$vf16", "$vf17", body); \
        else                    VU0_BIN_CASE_N("$vf17", "$vf18", body); \
    } while (0)

#define VU0_DISPATCH_BIN_NOARG(sp_val, body) \
    do { \
        if ((sp_val) == 2)      VU0_BIN_CASE_NOARG("$vf15", "$vf16", body); \
        else if ((sp_val) == 3) VU0_BIN_CASE_NOARG("$vf16", "$vf17", body); \
        else                    VU0_BIN_CASE_NOARG("$vf17", "$vf18", body); \
    } while (0)

#define VU0_UNION_ASM(va, vb) "vmini.xyzw " va ", " va ", " vb
#define VU0_ISECT_ASM(va, vb) "vmax.xyzw " va ", " va ", " vb
#define VU0_SUB_ASM(va, vb) \
    "vsub.xyzw $vf14, $vf14, $vf14\n\t" \
    "vsub.xyzw " vb ", $vf14, " vb "\n\t" \
    "vmax.xyzw " va ", " va ", " vb

#define VU0_SMU_ASM(va, vb) \
    "lqc2 $vf24, 80(%[nd])\n\t" \
    "lqc2 $vf25, 112(%[nd])\n\t" \
    "vsub.xyzw  $vf13, $vf13, $vf13\n\t" \
    "vaddx.xyzw $vf13, $vf13, $vf24x\n\t" \
    "vsub.xyzw  $vf12, " va ", " vb "\n\t" \
    "vabs.xyzw  $vf12, $vf12\n\t" \
    "vsub.xyzw  $vf12, $vf13, $vf12\n\t" \
    "vmaxx.xyzw $vf12, $vf12, $vf0x\n\t" \
    "vmul.xyzw  $vf12, $vf12, $vf12\n\t" \
    "vmulz.xyzw $vf12, $vf12, $vf25z\n\t" \
    "vmulx.xyzw $vf12, $vf12, $vf19x\n\t" \
    "vmini.xyzw " va ", " va ", " vb "\n\t" \
    "vsub.xyzw  " va ", " va ", $vf12"

#define VU0_SMI_ASM(va, vb) \
    "lqc2 $vf24, 80(%[nd])\n\t" \
    "lqc2 $vf25, 112(%[nd])\n\t" \
    "vsub.xyzw  $vf13, $vf13, $vf13\n\t" \
    "vaddx.xyzw $vf13, $vf13, $vf24x\n\t" \
    "vsub.xyzw  $vf12, " va ", " vb "\n\t" \
    "vabs.xyzw  $vf12, $vf12\n\t" \
    "vsub.xyzw  $vf12, $vf13, $vf12\n\t" \
    "vmaxx.xyzw $vf12, $vf12, $vf0x\n\t" \
    "vmul.xyzw  $vf12, $vf12, $vf12\n\t" \
    "vmulz.xyzw $vf12, $vf12, $vf25z\n\t" \
    "vmulx.xyzw $vf12, $vf12, $vf19x\n\t" \
    "vmax.xyzw  " va ", " va ", " vb "\n\t" \
    "vadd.xyzw  " va ", " va ", $vf12"

#define VU0_SMS_ASM(va, vb) \
    "lqc2 $vf24, 80(%[nd])\n\t" \
    "lqc2 $vf25, 112(%[nd])\n\t" \
    "vsub.xyzw  $vf14, $vf14, $vf14\n\t" \
    "vsub.xyzw  " vb ", $vf14, " vb "\n\t" \
    "vsub.xyzw  $vf13, $vf13, $vf13\n\t" \
    "vaddx.xyzw $vf13, $vf13, $vf24x\n\t" \
    "vsub.xyzw  $vf12, " va ", " vb "\n\t" \
    "vabs.xyzw  $vf12, $vf12\n\t" \
    "vsub.xyzw  $vf12, $vf13, $vf12\n\t" \
    "vmaxx.xyzw $vf12, $vf12, $vf0x\n\t" \
    "vmul.xyzw  $vf12, $vf12, $vf12\n\t" \
    "vmulz.xyzw $vf12, $vf12, $vf25z\n\t" \
    "vmulx.xyzw $vf12, $vf12, $vf19x\n\t" \
    "vmax.xyzw  " va ", " va ", " vb "\n\t" \
    "vadd.xyzw  " va ", " va ", $vf12"

/* Assumes $vf1,$vf2,$vf3 = (px4,py4,pz4) and $vf19 = s_c_qtr already loaded.
 * Leaves final distance vector in $vf15; preserves $vf19 and $vf26..$vf31.
 */
static PS2_NOINLINE void eval4_fast_ee_loaded(const ps2_sdf_node_c *nodes, int32_t nc) {
    float lx4[4] __attribute__((aligned(16)));
    float ly4[4] __attribute__((aligned(16)));
    float lz4[4] __attribute__((aligned(16)));
    float lt4[4] __attribute__((aligned(16)));
    int sp = 0;

    for (int32_t i = 0; i < nc; ++i) {
        const ps2_sdf_node_c *n = &nodes[i];
        int op = n->opcode;
        if (op == OP_GRID) {
            if (n->is_id) {
                __asm__ volatile (
                    VU0_SUB_TR_REGS("$vf7", "$vf8", "$vf9")
                    "sqc2 $vf7, 0(%[lx])\n\t" "sqc2 $vf8, 0(%[ly])\n\t" "sqc2 $vf9, 0(%[lz])\n\t"
                    : "=m"(*(float (*)[4])lx4), "=m"(*(float (*)[4])ly4), "=m"(*(float (*)[4])lz4)
                    : [nd]"r"(n), "m"(*n), [lx]"r"(lx4), [ly]"r"(ly4), [lz]"r"(lz4)
                );
            } else {
                __asm__ volatile (
                    VU0_SUB_TR_REGS("$vf4", "$vf5", "$vf6")
                    VU0_ROTATE_LOCAL
                    "sqc2 $vf7, 0(%[lx])\n\t" "sqc2 $vf8, 0(%[ly])\n\t" "sqc2 $vf9, 0(%[lz])\n\t"
                    : "=m"(*(float (*)[4])lx4), "=m"(*(float (*)[4])ly4), "=m"(*(float (*)[4])lz4)
                    : [nd]"r"(n), "m"(*n), [lx]"r"(lx4), [ly]"r"(ly4), [lz]"r"(lz4)
                );
            }
            eval_lut_local4(lx4, ly4, lz4, lt4);
            __asm__ volatile ("lqc2 $vf13, 0(%[lt])" : : [lt]"r"(lt4), "m"(*(const float (*)[4])lt4));
            VU0_PUSH_SP(sp); sp++;
        } else if (op == OP_ROUND_BOX) {
            if (n->is_id) {
                __asm__ volatile (
                    VU0_SUB_TR_REGS("$vf7", "$vf8", "$vf9")
                    VU0_BOX_CORE
                    "vsubw.xyzw $vf13, $vf13, $vf24w\n\t"
                    : : [nd]"r"(n), "m"(*n)
                );
            } else {
                __asm__ volatile (
                    VU0_SUB_TR_REGS("$vf4", "$vf5", "$vf6")
                    VU0_ROTATE_LOCAL
                    VU0_BOX_CORE
                    "vsubw.xyzw $vf13, $vf13, $vf24w\n\t"
                    : : [nd]"r"(n), "m"(*n)
                );
            }
            VU0_PUSH_SP(sp); sp++;
        } else if (op == OP_BOX) {
            if (n->is_id) {
                __asm__ volatile (
                    VU0_SUB_TR_REGS("$vf7", "$vf8", "$vf9")
                    VU0_BOX_CORE
                    : : [nd]"r"(n), "m"(*n)
                );
            } else {
                __asm__ volatile (
                    VU0_SUB_TR_REGS("$vf4", "$vf5", "$vf6")
                    VU0_ROTATE_LOCAL
                    VU0_BOX_CORE
                    : : [nd]"r"(n), "m"(*n)
                );
            }
            VU0_PUSH_SP(sp); sp++;
        } else if (op == OP_SPHERE) {
            __asm__ volatile (
                "lqc2 $vf20, 16(%[nd])\n\t" "lqc2 $vf24, 80(%[nd])\n\t"
                "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
                "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
                "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
                "vmul.xyzw $vf10, $vf4, $vf4\n\t" "vmul.xyzw $vf11, $vf5, $vf5\n\t" "vmul.xyzw $vf12, $vf6, $vf6\n\t"
                "vadd.xyzw $vf10, $vf10, $vf11\n\t" "vadd.xyzw $vf10, $vf10, $vf12\n\t"
                "vsub.xyzw $vf13, $vf13, $vf13\n\t"
                "vsqrt $Q, $vf10x\n\t" "vwaitq\n\t" "vaddq.x $vf13, $vf13, $Q\n\t"
                "vsqrt $Q, $vf10y\n\t" "vwaitq\n\t" "vaddq.y $vf13, $vf13, $Q\n\t"
                "vsqrt $Q, $vf10z\n\t" "vwaitq\n\t" "vaddq.z $vf13, $vf13, $Q\n\t"
                "vsqrt $Q, $vf10w\n\t" "vwaitq\n\t" "vaddq.w $vf13, $vf13, $Q\n\t"
                "vsubx.xyzw $vf13, $vf13, $vf24x\n\t"
                : : [nd]"r"(n), "m"(*n)
            );
            VU0_PUSH_SP(sp); sp++;
        } else if (op == OP_TORUS) {
            if (n->is_id) {
                __asm__ volatile (VU0_SUB_TR_REGS("$vf7", "$vf8", "$vf9") VU0_TORUS_CORE_HEAD : : [nd]"r"(n), "m"(*n));
            } else {
                __asm__ volatile (VU0_SUB_TR_REGS("$vf4", "$vf5", "$vf6") VU0_ROTATE_LOCAL VU0_TORUS_CORE_HEAD : : [nd]"r"(n), "m"(*n));
            }
            VU0_PUSH_SP(sp); sp++;
        } else if (op == OP_SMOOTH_UNION) {
            VU0_DISPATCH_BIN(sp, VU0_SMU_ASM); sp--;
        } else if (op == OP_SMOOTH_SUBTRACT) {
            VU0_DISPATCH_BIN(sp, VU0_SMS_ASM); sp--;
        } else if (op == OP_SMOOTH_INTERSECT) {
            VU0_DISPATCH_BIN(sp, VU0_SMI_ASM); sp--;
        } else if (op == OP_UNION) {
            VU0_DISPATCH_BIN_NOARG(sp, VU0_UNION_ASM); sp--;
        } else if (op == OP_INTERSECT) {
            VU0_DISPATCH_BIN_NOARG(sp, VU0_ISECT_ASM); sp--;
        } else if (op == OP_SUBTRACT) {
            VU0_DISPATCH_BIN_NOARG(sp, VU0_SUB_ASM); sp--;
        } else if (op == OP_ONION) {
            VU0_UNARY_SP(sp, VU0_ONION_ASM);
        } else if (op == OP_ROUND) {
            VU0_UNARY_SP(sp, VU0_ROUND_ASM);
        } else if (op == OP_INVERT) {
            VU0_UNARY_OP_NOARG(sp, VU0_INV_ASM);
        }
    }
}

static inline void eval4_fast_ee_mode(const float *px4, const float *py4, const float *pz4,
                                      const ps2_sdf_node_c *nodes, int32_t nc, int mode, float *out4) {
    __asm__ volatile (
        "lqc2 $vf1,  0(%[px])\n\t"
        "lqc2 $vf2,  0(%[py])\n\t"
        "lqc2 $vf3,  0(%[pz])\n\t"
        "lqc2 $vf19, 0(%[qtr])\n\t"
        : : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4), [qtr]"r"(s_c_qtr),
            "m"(*(const float (*)[4])px4), "m"(*(const float (*)[4])py4),
            "m"(*(const float (*)[4])pz4), "m"(*(const float (*)[4])s_c_qtr)
    );
    if (mode == 5)      eval4_cop2_carve3_local_loaded(nodes);
    else if (mode == 4) eval4_cop2_morph5_local_loaded(nodes);
    else if (mode == 3) eval4_cop2_morph5_loaded(nodes);
    else if (mode == 2) eval4_cop2_hero7_loaded(nodes);
    else                eval4_fast_ee_loaded(nodes, nc);
    __asm__ volatile ("sqc2 $vf15, 0(%[out])" : "=m"(*(float (*)[4])out4) : [out]"r"(out4));
}

static inline void eval4_fast_ee(const float *px4, const float *py4, const float *pz4,
                                 const ps2_sdf_node_c *nodes, int32_t nc, float *out4) {
    eval4_fast_ee_mode(px4, py4, pz4, nodes, nc, 1, out4);
}

#endif /* _EE */

static PS2_NOINLINE void eval_node_scalar4(const float *px4, const float *py4, const float *pz4,
                                     const ps2_sdf_node_c *n, float *out4) {
    int op = n->opcode;
    for (int lane = 0; lane < 4; ++lane) {
        float dx = px4[lane] - n->pos[0], dy = py4[lane] - n->pos[1], dz = pz4[lane] - n->pos[2];
        float lx, ly, lz;
        if (n->is_id) { lx = dx; ly = dy; lz = dz; }
        else {
            lx = n->inv_r0[0]*dx + n->inv_r0[1]*dy + n->inv_r0[2]*dz;
            ly = n->inv_r1[0]*dx + n->inv_r1[1]*dy + n->inv_r1[2]*dz;
            lz = n->inv_r2[0]*dx + n->inv_r2[1]*dy + n->inv_r2[2]*dz;
        }
        if (op == OP_SPHERE) {
            out4[lane] = sqrtf(dx*dx + dy*dy + dz*dz) - n->params[0];
        } else if (op == OP_BOX || op == OP_ROUND_BOX) {
            float qx = fabsf(lx) - n->params[0], qy = fabsf(ly) - n->params[1], qz = fabsf(lz) - n->params[2];
            float mqx = qx > 0.0f ? qx : 0.0f, mqy = qy > 0.0f ? qy : 0.0f, mqz = qz > 0.0f ? qz : 0.0f;
            float m1 = qy > qz ? qy : qz, m2 = qx > m1 ? qx : m1;
            float d = sqrtf(mqx*mqx + mqy*mqy + mqz*mqz) + (m2 < 0.0f ? m2 : 0.0f);
            if (op == OP_ROUND_BOX) d -= n->params[3];
            out4[lane] = d;
        } else if (op == OP_TORUS) {
            float r2 = sqrtf(lx*lx + lz*lz) - n->params[0];
            out4[lane] = sqrtf(r2*r2 + ly*ly) - n->params[1];
        } else if (op == OP_CAPSULE) {
            float pax = lx - n->params[0], pay = ly - n->params[1], paz = lz - n->params[2];
            float bax = n->params[3] - n->params[0], bay = n->params[4] - n->params[1], baz = n->params[5] - n->params[2];
            float den = bax*bax + bay*bay + baz*baz; if (den < 1.0e-12f) den = 1.0e-12f;
            float h = clamp01f((pax*bax + pay*bay + paz*baz) / den);
            float ex = pax - bax*h, ey = pay - bay*h, ez = paz - baz*h;
            out4[lane] = sqrtf(ex*ex + ey*ey + ez*ez) - n->params[6];
        } else {
            out4[lane] = 100.0f;
        }
    }
}

static PS2_NOINLINE void eval4_aligned(const float *px4, const float *py4, const float *pz4,
                                 const ps2_sdf_node_c *nodes, int32_t nc, float *out4) {
    float sd4[16][4] __attribute__((aligned(16)));
    int sp = 0;
    for (int32_t i = 0; i < nc; ++i) {
        const ps2_sdf_node_c *n = &nodes[i];
        int op = n->opcode;
        if (op == OP_GRID) {
            eval_lut4_world(px4, py4, pz4, n, sd4[sp]);
            sp++;
        } else if (op <= OP_TORUS && op >= OP_SPHERE) {
#ifdef _EE
            if (op == OP_SPHERE)           vu0_sphere4(px4, py4, pz4, n, sd4[sp]);
            else if (op == OP_ROUND_BOX)   vu0_box4(px4, py4, pz4, n, 1, sd4[sp]);
            else if (op == OP_BOX)         vu0_box4(px4, py4, pz4, n, 0, sd4[sp]);
            else if (op == OP_TORUS)       vu0_torus4(px4, py4, pz4, n, sd4[sp]);
            else                           eval_node_scalar4(px4, py4, pz4, n, sd4[sp]);
#else
            eval_node_scalar4(px4, py4, pz4, n, sd4[sp]);
#endif
            sp++;
        } else if (op == OP_ONION) {
            float r = n->params[0];
            for (int l = 0; l < 4; ++l) sd4[sp-1][l] = fabsf(sd4[sp-1][l]) - r;
        } else if (op == OP_ROUND) {
            float r = n->params[0];
            for (int l = 0; l < 4; ++l) sd4[sp-1][l] -= r;
        } else if (op == OP_INVERT) {
            for (int l = 0; l < 4; ++l) sd4[sp-1][l] = -sd4[sp-1][l];
        } else if (op == OP_UNION) {
#ifdef _EE
            __asm__ volatile ("lqc2 $vf10, 0(%[a])\n\t" "lqc2 $vf11, 0(%[b])\n\t" "vmini.xyzw $vf10, $vf10, $vf11\n\t" "sqc2 $vf10, 0(%[a])" : : [a]"r"(sd4[sp-2]), [b]"r"(sd4[sp-1]) : "memory");
#else
            float *a = sd4[sp-2], *b = sd4[sp-1];
            for (int l = 0; l < 4; ++l) a[l] = (a[l] <= b[l]) ? a[l] : b[l];
#endif
            sp--;
        } else if (op == OP_INTERSECT) {
#ifdef _EE
            __asm__ volatile ("lqc2 $vf10, 0(%[a])\n\t" "lqc2 $vf11, 0(%[b])\n\t" "vmax.xyzw $vf10, $vf10, $vf11\n\t" "sqc2 $vf10, 0(%[a])" : : [a]"r"(sd4[sp-2]), [b]"r"(sd4[sp-1]) : "memory");
#else
            float *a = sd4[sp-2], *b = sd4[sp-1];
            for (int l = 0; l < 4; ++l) a[l] = (a[l] >= b[l]) ? a[l] : b[l];
#endif
            sp--;
        } else if (op == OP_SUBTRACT) {
#ifdef _EE
            __asm__ volatile ("lqc2 $vf10, 0(%[a])\n\t" "lqc2 $vf11, 0(%[b])\n\t" "vsub.xyzw $vf12, $vf12, $vf12\n\t" "vsub.xyzw $vf11, $vf12, $vf11\n\t" "vmax.xyzw $vf10, $vf10, $vf11\n\t" "sqc2 $vf10, 0(%[a])" : : [a]"r"(sd4[sp-2]), [b]"r"(sd4[sp-1]) : "memory");
#else
            float *a = sd4[sp-2], *b = sd4[sp-1];
            for (int l = 0; l < 4; ++l) { float nb = -b[l]; a[l] = (a[l] >= nb) ? a[l] : nb; }
#endif
            sp--;
        } else if (op == OP_SMOOTH_UNION) {
#ifdef _EE
            vu0_smooth_bin4(sd4[sp-2], sd4[sp-1], n->params[0], 0.25f * n->inv_k, 0);
#else
            float *a = sd4[sp-2], *b = sd4[sp-1], k = n->params[0], c4 = 0.25f * n->inv_k;
            for (int l = 0; l < 4; ++l) { float m = k - fabsf(a[l] - b[l]); if (m < 0.0f) m = 0.0f; a[l] = (a[l] <= b[l] ? a[l] : b[l]) - m*m*c4; }
#endif
            sp--;
        } else if (op == OP_SMOOTH_INTERSECT) {
#ifdef _EE
            vu0_smooth_bin4(sd4[sp-2], sd4[sp-1], n->params[0], 0.25f * n->inv_k, 1);
#else
            float *a = sd4[sp-2], *b = sd4[sp-1], k = n->params[0], c4 = 0.25f * n->inv_k;
            for (int l = 0; l < 4; ++l) { float m = k - fabsf(a[l] - b[l]); if (m < 0.0f) m = 0.0f; a[l] = (a[l] >= b[l] ? a[l] : b[l]) + m*m*c4; }
#endif
            sp--;
        } else if (op == OP_SMOOTH_SUBTRACT) {
#ifdef _EE
            vu0_smooth_bin4(sd4[sp-2], sd4[sp-1], n->params[0], 0.25f * n->inv_k, 2);
#else
            float *a = sd4[sp-2], *b = sd4[sp-1], k = n->params[0], c4 = 0.25f * n->inv_k;
            for (int l = 0; l < 4; ++l) { float nb = -b[l]; float m = k - fabsf(a[l] - nb); if (m < 0.0f) m = 0.0f; a[l] = (a[l] >= nb ? a[l] : nb) + m*m*c4; }
#endif
            sp--;
        }
    }
    if (sp >= 1) { out4[0] = sd4[0][0]; out4[1] = sd4[0][1]; out4[2] = sd4[0][2]; out4[3] = sd4[0][3]; }
    else { out4[0] = out4[1] = out4[2] = out4[3] = 100.0f; }
}

void ps2_sdf_eval4_c(const float *px4, const float *py4, const float *pz4,
                     const ps2_sdf_node_c *nodes, int32_t nc, float *out_d4) {
    ps2_sdf_node_c a_nodes[64] __attribute__((aligned(16)));
    const ps2_sdf_node_c *np = NULL;
    float ax[4] __attribute__((aligned(16))), ay[4] __attribute__((aligned(16))),
          az[4] __attribute__((aligned(16))), ad[4] __attribute__((aligned(16)));
    if (!px4 || !py4 || !pz4 || !nodes || !out_d4 || nc < 1 || nc > 64) return;
    align_nodes(nodes, nc, a_nodes, &np);
    if ((((uintptr_t)px4 | (uintptr_t)py4 | (uintptr_t)pz4 | (uintptr_t)out_d4) & 15u) == 0u) {
        eval4_aligned(px4, py4, pz4, np, nc, out_d4);
    } else {
        memcpy(ax, px4, 16); memcpy(ay, py4, 16); memcpy(az, pz4, 16);
        eval4_aligned(ax, ay, az, np, nc, ad);
        memcpy(out_d4, ad, 16);
    }
}

void ps2_sdf_eval_batch_c(const float *points_xyz, int32_t count,
                          const ps2_sdf_node_c *nodes, int32_t nc, float *out_distances) {
    ps2_sdf_node_c a_nodes[64] __attribute__((aligned(16)));
    const ps2_sdf_node_c *np = NULL;
    float px4[4] __attribute__((aligned(16))), py4[4] __attribute__((aligned(16))),
          pz4[4] __attribute__((aligned(16))), d4[4]  __attribute__((aligned(16)));
    int32_t i = 0;

    if (!points_xyz || !nodes || !out_distances || count < 1 || nc < 1 || nc > 64) return;
    align_nodes(nodes, nc, a_nodes, &np);

    for (; i + 4 <= count; i += 4) {
        const float *p = points_xyz + i * 3;
        px4[0] = p[0]; px4[1] = p[3]; px4[2] = p[6]; px4[3] = p[9];
        py4[0] = p[1]; py4[1] = p[4]; py4[2] = p[7]; py4[3] = p[10];
        pz4[0] = p[2]; pz4[1] = p[5]; pz4[2] = p[8]; pz4[3] = p[11];
        eval4_aligned(px4, py4, pz4, np, nc, d4);
        out_distances[i] = d4[0]; out_distances[i+1] = d4[1]; out_distances[i+2] = d4[2]; out_distances[i+3] = d4[3];
    }
    if (i < count) {
        int32_t rem = count - i;
        for (int32_t l = 0; l < 4; ++l) {
            const float *p = points_xyz + (i + (l < rem ? l : rem - 1)) * 3;
            px4[l] = p[0]; py4[l] = p[1]; pz4[l] = p[2];
        }
        eval4_aligned(px4, py4, pz4, np, nc, d4);
        for (int32_t l = 0; l < rem; ++l) out_distances[i + l] = d4[l];
    }
}

#ifdef _EE
static PS2_NOINLINE void eval_mat4_morph5(const float *px4, const float *py4, const float *pz4,
                                          const ps2_sdf_node_c *n, float *out_mat4) {
    float b4[4] __attribute__((aligned(16))), r4[4] __attribute__((aligned(16)));
    __asm__ volatile (
        "lqc2 $vf1, 0(%[px])\n\t" "lqc2 $vf2, 0(%[py])\n\t" "lqc2 $vf3, 0(%[pz])\n\t"
        "lqc2 $vf20,  16(%[nd])\n\t"
        "lqc2 $vf21,  32(%[nd])\n\t"
        "lqc2 $vf22,  48(%[nd])\n\t"
        "lqc2 $vf23,  64(%[nd])\n\t"
        "lqc2 $vf31,  80(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" "vmulz.xyzw $vf11, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf10\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf11\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf10, $vf5, $vf22y\n\t" "vmulz.xyzw $vf11, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf10\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf11\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" "vmulz.xyzw $vf11, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf10\n\t"  "vadd.xyzw  $vf9,  $vf9, $vf11\n\t"
        "vabs.xyzw  $vf7,  $vf7\n\t"  "vabs.xyzw $vf8, $vf8\n\t"  "vabs.xyzw $vf9, $vf9\n\t"
        "vsubx.xyzw $vf7,  $vf7, $vf31x\n\t"
        "vsuby.xyzw $vf8,  $vf8, $vf31y\n\t"
        "vsubz.xyzw $vf9,  $vf9, $vf31z\n\t"
        "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t"
        "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t"
        "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t"
        "vmul.xyzw  $vf10, $vf10, $vf10\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmul.xyzw  $vf12, $vf12, $vf12\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
        "vmax.xyzw  $vf14, $vf8,  $vf9\n\t"
        "vmax.xyzw  $vf14, $vf7,  $vf14\n\t"
        "vminix.xyzw $vf14, $vf14, $vf0x\n\t"

        "vsub.xyzw $vf15, $vf15, $vf15\n\t"
        "vsqrt $Q, $vf10x\n\t"
        "lqc2 $vf20, 144(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t"
        "vmul.xyzw $vf11, $vf4, $vf4\n\t"
        "vmul.xyzw $vf5,  $vf5, $vf5\n\t"
        "vmul.xyzw $vf6,  $vf6, $vf6\n\t"
        "vadd.xyzw $vf11, $vf11, $vf5\n\t"
        "vadd.xyzw $vf11, $vf11, $vf6\n\t"
        "vwaitq\n\t" "vaddq.y $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t"
        "vsub.xyzw $vf16, $vf16, $vf16\n\t"
        "vwaitq\n\t" "vaddq.z $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t" "vwaitq\n\t" "vaddq.w $vf15, $vf15, $Q\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf14\n\t"
        "vsubw.xyzw $vf15, $vf15, $vf31w\n\t"
        "sqc2 $vf15, 0(%[ob])\n\t"

        "vsqrt $Q, $vf11x\n\t" "vwaitq\n\t" "vaddq.x $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11y\n\t" "vwaitq\n\t" "vaddq.y $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11z\n\t" "vwaitq\n\t" "vaddq.z $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11w\n\t" "vwaitq\n\t" "vaddq.w $vf16, $vf16, $Q\n\t"
        "sqc2 $vf16, 0(%[or])\n\t"
        : "=m"(*(float (*)[4])b4), "=m"(*(float (*)[4])r4)
        : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4),
          [nd]"r"(n), [ob]"r"(b4), [or]"r"(r4),
          "m"(*(const float (*)[4])px4), "m"(*(const float (*)[4])py4),
          "m"(*(const float (*)[4])pz4), "m"(*(const ps2_sdf_node_c (*)[5])n)
    );
    const float rcav = n[1].params[0], rcor = n[3].params[0];
    const float k2 = n[2].params[0], ik2 = n[2].inv_k;
    const float k4 = n[4].params[0], ik4 = n[4].inv_k;
    const float m0 = n[0].mat_id, m1 = n[1].mat_id, m3 = n[3].mat_id;
    for (int l = 0; l < 4; ++l) {
        float a = b4[l], b = -(r4[l] - rcav);
        float h = (k2 - fabsf(a - b)) * ik2; if (h < 0.0f) h = 0.0f;
        float rr = (a >= b) ? (0.5f * h) : (1.0f - 0.5f * h);
        float d_sub = (a >= b ? a : b) + h * h * k2 * 0.25f;
        float m_sub = m0 + (m1 - m0) * rr;

        float dc = r4[l] - rcor;
        float h4 = (k4 - fabsf(d_sub - dc)) * ik4; if (h4 < 0.0f) h4 = 0.0f;
        float w4 = (d_sub <= dc) ? (0.5f * h4) : (1.0f - 0.5f * h4);
        out_mat4[l] = m_sub + (m3 - m_sub) * w4;
    }
}

static PS2_NOINLINE void eval_mat4_hero7(const float *px4, const float *py4, const float *pz4,
                                         const ps2_sdf_node_c *n, float *out_mat4) {
    float b4[4] __attribute__((aligned(16))), s4[4] __attribute__((aligned(16))),
          t14[4] __attribute__((aligned(16))), t24[4] __attribute__((aligned(16)));
    __asm__ volatile (
        "lqc2 $vf1, 0(%[px])\n\t" "lqc2 $vf2, 0(%[py])\n\t" "lqc2 $vf3, 0(%[pz])\n\t"
        "lqc2 $vf20,  16(%[nd])\n\t"
        "lqc2 $vf21,  32(%[nd])\n\t"
        "lqc2 $vf22,  48(%[nd])\n\t"
        "lqc2 $vf23,  64(%[nd])\n\t"
        "lqc2 $vf31,  80(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" "vmulz.xyzw $vf11, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf10\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf11\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf10, $vf5, $vf22y\n\t" "vmulz.xyzw $vf11, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf10\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf11\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" "vmulz.xyzw $vf11, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf10\n\t"  "vadd.xyzw  $vf9,  $vf9, $vf11\n\t"
        "vabs.xyzw  $vf7,  $vf7\n\t"  "vabs.xyzw $vf8, $vf8\n\t"  "vabs.xyzw $vf9, $vf9\n\t"
        "vsubx.xyzw $vf7,  $vf7, $vf31x\n\t"
        "vsuby.xyzw $vf8,  $vf8, $vf31y\n\t"
        "vsubz.xyzw $vf9,  $vf9, $vf31z\n\t"
        "vmaxx.xyzw $vf10, $vf7, $vf0x\n\t"
        "vmaxx.xyzw $vf11, $vf8, $vf0x\n\t"
        "vmaxx.xyzw $vf12, $vf9, $vf0x\n\t"
        "vmul.xyzw  $vf10, $vf10, $vf10\n\t"
        "vmul.xyzw  $vf11, $vf11, $vf11\n\t"
        "vmul.xyzw  $vf12, $vf12, $vf12\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf11\n\t"
        "vadd.xyzw  $vf10, $vf10, $vf12\n\t"
        "vmax.xyzw  $vf14, $vf8,  $vf9\n\t"
        "vmax.xyzw  $vf14, $vf7,  $vf14\n\t"
        "vminix.xyzw $vf14, $vf14, $vf0x\n\t"

        "lqc2 $vf20, 144(%[nd])\n\t"
        "lqc2 $vf25, 208(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vmul.xyzw  $vf11, $vf4, $vf4\n\t" "vmul.xyzw $vf5, $vf5, $vf5\n\t" "vmul.xyzw $vf6, $vf6, $vf6\n\t"
        "vadd.xyzw  $vf11, $vf11, $vf5\n\t" "vadd.xyzw $vf11, $vf11, $vf6\n\t"

        "vsub.xyzw $vf15, $vf15, $vf15\n\t"
        "vsqrt $Q, $vf10x\n\t"
        "lqc2 $vf20, 400(%[nd])\n\t"
        "lqc2 $vf21, 416(%[nd])\n\t"
        "lqc2 $vf22, 432(%[nd])\n\t"
        "lqc2 $vf23, 448(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10y\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf12, $vf5, $vf21y\n\t" "vmulz.xyzw $vf13, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf12\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf13\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf12, $vf5, $vf22y\n\t"
        "vwaitq\n\t" "vaddq.y $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10z\n\t"
        "vmulz.xyzw $vf13, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf12\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf13\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf12, $vf5, $vf23y\n\t" "vmulz.xyzw $vf13, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf12\n\t"
        "vwaitq\n\t" "vaddq.z $vf15, $vf15, $Q\n\t"
        "vsqrt $Q, $vf10w\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf13\n\t"
        "vmul.xyzw  $vf12, $vf7, $vf7\n\t"
        "vmul.xyzw  $vf9,  $vf9, $vf9\n\t"
        "vadd.xyzw  $vf12, $vf12, $vf9\n\t"
        "vmul.xyzw  $vf13, $vf8,  $vf8\n\t"
        "vwaitq\n\t" "vaddq.w $vf15, $vf15, $Q\n\t"
        "vadd.xyzw  $vf15, $vf15, $vf14\n\t"
        "vsubw.xyzw $vf15, $vf15, $vf31w\n\t"
        "sqc2 $vf15, 0(%[ob])\n\t"

        "vsub.xyzw $vf16, $vf16, $vf16\n\t"
        "vsqrt $Q, $vf11x\n\t"
        "lqc2 $vf20, 656(%[nd])\n\t"
        "lqc2 $vf21, 672(%[nd])\n\t"
        "lqc2 $vf22, 688(%[nd])\n\t"
        "lqc2 $vf23, 704(%[nd])\n\t"
        "vsubx.xyzw $vf4, $vf1, $vf20x\n\t"
        "vsuby.xyzw $vf5, $vf2, $vf20y\n\t"
        "vsubz.xyzw $vf6, $vf3, $vf20z\n\t"
        "vwaitq\n\t" "vaddq.x $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11y\n\t"
        "vmulx.xyzw $vf7,  $vf4, $vf21x\n\t" "vmuly.xyzw $vf10, $vf5, $vf21y\n\t" "vmulz.xyzw $vf14, $vf6, $vf21z\n\t"
        "vadd.xyzw  $vf7,  $vf7, $vf10\n\t"  "vadd.xyzw  $vf7,  $vf7, $vf14\n\t"
        "vmulx.xyzw $vf8,  $vf4, $vf22x\n\t" "vmuly.xyzw $vf10, $vf5, $vf22y\n\t"
        "vwaitq\n\t" "vaddq.y $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11z\n\t"
        "vmulz.xyzw $vf14, $vf6, $vf22z\n\t"
        "vadd.xyzw  $vf8,  $vf8, $vf10\n\t"  "vadd.xyzw  $vf8,  $vf8, $vf14\n\t"
        "vmulx.xyzw $vf9,  $vf4, $vf23x\n\t" "vmuly.xyzw $vf10, $vf5, $vf23y\n\t" "vmulz.xyzw $vf14, $vf6, $vf23z\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf10\n\t"
        "vwaitq\n\t" "vaddq.z $vf16, $vf16, $Q\n\t"
        "vsqrt $Q, $vf11w\n\t"
        "vadd.xyzw  $vf9,  $vf9, $vf14\n\t"
        "vmul.xyzw  $vf21, $vf7, $vf7\n\t"
        "vmul.xyzw  $vf9,  $vf9, $vf9\n\t"
        "vadd.xyzw  $vf21, $vf21, $vf9\n\t"
        "vmul.xyzw  $vf22, $vf8,  $vf8\n\t"
        "vwaitq\n\t" "vaddq.w $vf16, $vf16, $Q\n\t"
        "vsubx.xyzw $vf16, $vf16, $vf25x\n\t"
        "sqc2 $vf16, 0(%[os])\n\t"

        "lqc2 $vf24, 464(%[nd])\n\t"
        "lqc2 $vf25, 720(%[nd])\n\t"
        "vsub.xyzw $vf14, $vf14, $vf14\n\t"
        "vsqrt $Q, $vf12x\n\t" "vwaitq\n\t" "vaddq.x $vf14, $vf14, $Q\n\t"
        "vsqrt $Q, $vf12y\n\t" "vwaitq\n\t" "vaddq.y $vf14, $vf14, $Q\n\t"
        "vsqrt $Q, $vf12z\n\t" "vwaitq\n\t" "vaddq.z $vf14, $vf14, $Q\n\t"
        "vsqrt $Q, $vf12w\n\t" "vwaitq\n\t" "vaddq.w $vf14, $vf14, $Q\n\t"
        "vsubx.xyzw $vf14, $vf14, $vf24x\n\t"
        "vmul.xyzw  $vf14, $vf14, $vf14\n\t"
        "vadd.xyzw  $vf14, $vf14, $vf13\n\t"
        "vsub.xyzw $vf17, $vf17, $vf17\n\t"
        "vsqrt $Q, $vf14x\n\t" "vwaitq\n\t" "vaddq.x $vf17, $vf17, $Q\n\t"
        "vsqrt $Q, $vf14y\n\t" "vwaitq\n\t" "vaddq.y $vf17, $vf17, $Q\n\t"
        "vsqrt $Q, $vf14z\n\t" "vwaitq\n\t" "vaddq.z $vf17, $vf17, $Q\n\t"
        "vsqrt $Q, $vf14w\n\t" "vwaitq\n\t" "vaddq.w $vf17, $vf17, $Q\n\t"
        "vsuby.xyzw $vf17, $vf17, $vf24y\n\t"
        "sqc2 $vf17, 0(%[ot1])\n\t"

        "vsub.xyzw $vf23, $vf23, $vf23\n\t"
        "vsqrt $Q, $vf21x\n\t" "vwaitq\n\t" "vaddq.x $vf23, $vf23, $Q\n\t"
        "vsqrt $Q, $vf21y\n\t" "vwaitq\n\t" "vaddq.y $vf23, $vf23, $Q\n\t"
        "vsqrt $Q, $vf21z\n\t" "vwaitq\n\t" "vaddq.z $vf23, $vf23, $Q\n\t"
        "vsqrt $Q, $vf21w\n\t" "vwaitq\n\t" "vaddq.w $vf23, $vf23, $Q\n\t"
        "vsubx.xyzw $vf23, $vf23, $vf25x\n\t"
        "vmul.xyzw  $vf23, $vf23, $vf23\n\t"
        "vadd.xyzw  $vf23, $vf23, $vf22\n\t"
        "vsub.xyzw $vf18, $vf18, $vf18\n\t"
        "vsqrt $Q, $vf23x\n\t" "vwaitq\n\t" "vaddq.x $vf18, $vf18, $Q\n\t"
        "vsqrt $Q, $vf23y\n\t" "vwaitq\n\t" "vaddq.y $vf18, $vf18, $Q\n\t"
        "vsqrt $Q, $vf23z\n\t" "vwaitq\n\t" "vaddq.z $vf18, $vf18, $Q\n\t"
        "vsqrt $Q, $vf23w\n\t" "vwaitq\n\t" "vaddq.w $vf18, $vf18, $Q\n\t"
        "vsuby.xyzw $vf18, $vf18, $vf25y\n\t"
        "sqc2 $vf18, 0(%[ot2])\n\t"
        : "=m"(*(float (*)[4])b4), "=m"(*(float (*)[4])s4),
          "=m"(*(float (*)[4])t14), "=m"(*(float (*)[4])t24)
        : [px]"r"(px4), [py]"r"(py4), [pz]"r"(pz4),
          [nd]"r"(n), [ob]"r"(b4), [os]"r"(s4), [ot1]"r"(t14), [ot2]"r"(t24),
          "m"(*(const float (*)[4])px4), "m"(*(const float (*)[4])py4),
          "m"(*(const float (*)[4])pz4), "m"(*(const ps2_sdf_node_c (*)[7])n)
    );
    const float k2 = n[2].params[0], ik2 = n[2].inv_k;
    const float k4 = n[4].params[0], ik4 = n[4].inv_k;
    const float k6 = n[6].params[0], ik6 = n[6].inv_k;
    const float m0 = n[0].mat_id, m1 = n[1].mat_id, m3 = n[3].mat_id, m5 = n[5].mat_id;
    for (int l = 0; l < 4; ++l) {
        float a = b4[l], b = -s4[l];
        float h = (k2 - fabsf(a - b)) * ik2; if (h < 0.0f) h = 0.0f;
        float rr = (a >= b) ? (0.5f * h) : (1.0f - 0.5f * h);
        float d_sub = (a >= b ? a : b) + h * h * k2 * 0.25f;
        float m_sub = m0 + (m1 - m0) * rr;

        float h4 = (k4 - fabsf(d_sub - t14[l])) * ik4; if (h4 < 0.0f) h4 = 0.0f;
        float r4 = (d_sub <= t14[l]) ? (0.5f * h4) : (1.0f - 0.5f * h4);
        float d_u1 = (d_sub <= t14[l] ? d_sub : t14[l]) - h4 * h4 * k4 * 0.25f;
        float m_u1 = m_sub + (m3 - m_sub) * r4;

        float h6 = (k6 - fabsf(d_u1 - t24[l])) * ik6; if (h6 < 0.0f) h6 = 0.0f;
        float r6 = (d_u1 <= t24[l]) ? (0.5f * h6) : (1.0f - 0.5f * h6);
        out_mat4[l] = m_u1 + (m5 - m_u1) * r6;
    }
}
#endif

static PS2_NOINLINE void eval_mat4(const float *px4, const float *py4, const float *pz4,
                             const ps2_sdf_node_c *nodes, int32_t nc, float *out_mat4) {
    float sd4[16][4] __attribute__((aligned(16)));
    float sm4[16][4] __attribute__((aligned(16)));
    int sp = 0;
    for (int32_t i = 0; i < nc; ++i) {
        const ps2_sdf_node_c *n = &nodes[i];
        int op = n->opcode;
        if (op == OP_GRID) {
            eval_lut4_world(px4, py4, pz4, n, sd4[sp]);
            float m = n->mat_id;
            sm4[sp][0] = sm4[sp][1] = sm4[sp][2] = sm4[sp][3] = m;
            sp++;
        } else if (op <= OP_TORUS && op >= OP_SPHERE) {
#ifdef _EE
            if (op == OP_SPHERE)           vu0_sphere4(px4, py4, pz4, n, sd4[sp]);
            else if (op == OP_ROUND_BOX)   vu0_box4(px4, py4, pz4, n, 1, sd4[sp]);
            else if (op == OP_BOX)         vu0_box4(px4, py4, pz4, n, 0, sd4[sp]);
            else if (op == OP_TORUS)       vu0_torus4(px4, py4, pz4, n, sd4[sp]);
            else                           eval_node_scalar4(px4, py4, pz4, n, sd4[sp]);
#else
            eval_node_scalar4(px4, py4, pz4, n, sd4[sp]);
#endif
            float m = n->mat_id;
            sm4[sp][0] = sm4[sp][1] = sm4[sp][2] = sm4[sp][3] = m;
            sp++;
        } else if (op == OP_ONION) {
            float r = n->params[0];
            for (int l = 0; l < 4; ++l) sd4[sp-1][l] = fabsf(sd4[sp-1][l]) - r;
        } else if (op == OP_ROUND) {
            float r = n->params[0];
            for (int l = 0; l < 4; ++l) sd4[sp-1][l] -= r;
        } else if (op == OP_INVERT) {
            for (int l = 0; l < 4; ++l) sd4[sp-1][l] = -sd4[sp-1][l];
        } else if (op == OP_UNION) {
            for (int l = 0; l < 4; ++l) { if (sd4[sp-1][l] < sd4[sp-2][l]) { sd4[sp-2][l] = sd4[sp-1][l]; sm4[sp-2][l] = sm4[sp-1][l]; } }
            sp--;
        } else if (op == OP_INTERSECT) {
            for (int l = 0; l < 4; ++l) { if (sd4[sp-1][l] > sd4[sp-2][l]) { sd4[sp-2][l] = sd4[sp-1][l]; sm4[sp-2][l] = sm4[sp-1][l]; } }
            sp--;
        } else if (op == OP_SUBTRACT) {
            for (int l = 0; l < 4; ++l) { float nb = -sd4[sp-1][l]; if (nb > sd4[sp-2][l]) { sd4[sp-2][l] = nb; sm4[sp-2][l] = sm4[sp-1][l]; } }
            sp--;
        } else if (op == OP_SMOOTH_UNION) {
            float k = n->params[0], ik = n->inv_k;
            for (int l = 0; l < 4; ++l) {
                float a = sd4[sp-2][l], b = sd4[sp-1][l], ma = sm4[sp-2][l], mb = sm4[sp-1][l];
                float h = (k - fabsf(a - b)) * ik; if (h < 0.0f) h = 0.0f;
                float rr = (a <= b) ? (0.5f * h) : (1.0f - 0.5f * h);
                sd4[sp-2][l] = (a <= b ? a : b) - h * h * k * 0.25f;
                sm4[sp-2][l] = ma + (mb - ma) * rr;
            }
            sp--;
        } else if (op == OP_SMOOTH_INTERSECT) {
            float k = n->params[0], ik = n->inv_k;
            for (int l = 0; l < 4; ++l) {
                float a = sd4[sp-2][l], b = sd4[sp-1][l], ma = sm4[sp-2][l], mb = sm4[sp-1][l];
                float h = (k - fabsf(a - b)) * ik; if (h < 0.0f) h = 0.0f;
                float rr = (a >= b) ? (0.5f * h) : (1.0f - 0.5f * h);
                sd4[sp-2][l] = (a >= b ? a : b) + h * h * k * 0.25f;
                sm4[sp-2][l] = ma + (mb - ma) * rr;
            }
            sp--;
        } else if (op == OP_SMOOTH_SUBTRACT) {
            float k = n->params[0], ik = n->inv_k;
            for (int l = 0; l < 4; ++l) {
                float a = sd4[sp-2][l], b = -sd4[sp-1][l], ma = sm4[sp-2][l], mb = sm4[sp-1][l];
                float h = (k - fabsf(a - b)) * ik; if (h < 0.0f) h = 0.0f;
                float rr = (a >= b) ? (0.5f * h) : (1.0f - 0.5f * h);
                sd4[sp-2][l] = (a >= b ? a : b) + h * h * k * 0.25f;
                sm4[sp-2][l] = ma + (mb - ma) * rr;
            }
            sp--;
        }
    }
    if (sp >= 1) { out_mat4[0] = sm4[0][0]; out_mat4[1] = sm4[0][1]; out_mat4[2] = sm4[0][2]; out_mat4[3] = sm4[0][3]; }
    else { out_mat4[0] = out_mat4[1] = out_mat4[2] = out_mat4[3] = 1.0f; }
}

static inline int ray_sphere(float rox, float roy, float roz,
                             float rdx, float rdy, float rdz,
                             float cx, float cy, float cz, float r,
                             float *t0, float *t1) {
    float ocx = rox - cx, ocy = roy - cy, ocz = roz - cz;
    float b = ocx*rdx + ocy*rdy + ocz*rdz;
    float c = ocx*ocx + ocy*ocy + ocz*ocz - r*r;
    float disc = b*b - c;
    if (disc < 0.0f) return 0;
    float sq = sqrtf(disc);
    float hi = -b + sq;
    if (hi <= 0.0f) return 0;
    float lo = -b - sq;
    *t0 = lo > 0.0f ? lo : 0.0f;
    *t1 = hi;
    return 1;
}

static PS2_NOINLINE void march4_impostor(
    float rox, float roy, float roz,
    const float *rdx4, const float *rdy4, const float *rdz4,
    float *t4, const float *t1_4, uint8_t *active,
    int max_steps, float eps, float omega,
    const ps2_sdf_node_c *np, int32_t nc, int fast_ee,
    uint8_t *hit4, float *dmin4, float *tmin4, float *dhit4
) {
    float d4[4] __attribute__((aligned(16)));
    for (int l = 0; l < 4; ++l) { hit4[l] = 0; dmin4[l] = 100.0f; tmin4[l] = t4[l]; dhit4[l] = 100.0f; }

#ifdef _EE
    if (fast_ee) {
        float ro4[4] __attribute__((aligned(16))) = {rox, roy, roz, 0.0f};
        __asm__ volatile (
            "lqc2 $vf19, 0(%[qtr])\n\t"
            "lqc2 $vf27, 0(%[rx])\n\t"
            "lqc2 $vf28, 0(%[ry])\n\t"
            "lqc2 $vf29, 0(%[rz])\n\t"
            "lqc2 $vf30, 0(%[ro])\n\t"
            : : [qtr]"r"(s_c_qtr), [rx]"r"(rdx4), [ry]"r"(rdy4), [rz]"r"(rdz4), [ro]"r"(ro4),
                "m"(*(const float (*)[4])s_c_qtr), "m"(*(const float (*)[4])rdx4),
                "m"(*(const float (*)[4])rdy4), "m"(*(const float (*)[4])rdz4),
                "m"(*(const float (*)[4])ro4)
        );
        for (int s = 0; s < max_steps; ++s) {
            if (!(active[0] | active[1] | active[2] | active[3])) break;
            __asm__ volatile (
                "lqc2       $vf26, 0(%[t4])\n\t"
                "vmul.xyzw  $vf1,  $vf26, $vf27\n\t"
                "vmul.xyzw  $vf2,  $vf26, $vf28\n\t"
                "vmul.xyzw  $vf3,  $vf26, $vf29\n\t"
                "vaddx.xyzw $vf1,  $vf1,  $vf30x\n\t"
                "vaddy.xyzw $vf2,  $vf2,  $vf30y\n\t"
                "vaddz.xyzw $vf3,  $vf3,  $vf30z\n\t"
                : : [t4]"r"(t4), "m"(*(const float (*)[4])t4)
            );
            if (fast_ee == 5)      eval4_cop2_carve3_local_loaded(np);
            else if (fast_ee == 4) eval4_cop2_morph5_local_loaded(np);
            else if (fast_ee == 3) eval4_cop2_morph5_loaded(np);
            else if (fast_ee == 2) eval4_cop2_hero7_loaded(np);
            else                   eval4_fast_ee_loaded(np, nc);
            __asm__ volatile ("sqc2 $vf15, 0(%[out])" : "=m"(*(float (*)[4])d4) : [out]"r"(d4));
            for (int l = 0; l < 4; ++l) {
                if (!active[l]) continue;
                float d = d4[l];
                if (d < dmin4[l]) { dmin4[l] = d; tmin4[l] = t4[l]; }
                if (d <= eps) { hit4[l] = 1; dhit4[l] = d; active[l] = 0; }
                else {
                    t4[l] += (d > 0.03f ? d * omega : d);
                    if (t4[l] > t1_4[l]) active[l] = 0;
                }
            }
        }
        for (int l = 0; l < 4; ++l) {
            if (!hit4[l]) dhit4[l] = dmin4[l];
        }
        return;
    }
#else
    (void)fast_ee;
#endif

    float px4[4] __attribute__((aligned(16)));
    float py4[4] __attribute__((aligned(16)));
    float pz4[4] __attribute__((aligned(16)));
    for (int s = 0; s < max_steps; ++s) {
        if (!(active[0] | active[1] | active[2] | active[3])) break;
        for (int l = 0; l < 4; ++l) {
            px4[l] = rox + t4[l] * rdx4[l];
            py4[l] = roy + t4[l] * rdy4[l];
            pz4[l] = roz + t4[l] * rdz4[l];
        }
        eval4_aligned(px4, py4, pz4, np, nc, d4);
        for (int l = 0; l < 4; ++l) {
            if (!active[l]) continue;
            float d = d4[l];
            if (d < dmin4[l]) { dmin4[l] = d; tmin4[l] = t4[l]; }
            if (d <= eps) { hit4[l] = 1; dhit4[l] = d; active[l] = 0; }
            else {
                t4[l] += (d > 0.03f ? d * omega : d);
                if (t4[l] > t1_4[l]) active[l] = 0;
            }
        }
    }
    for (int l = 0; l < 4; ++l) {
        if (!hit4[l]) dhit4[l] = dmin4[l];
    }
}

typedef struct {
    float rox, roy, roz;
    const float *dir_c3, *rgt_c3, *upv_c3;
    float tan_box, inv_w, inv_h;
    float hcx, hcy, hcz, hero_r;
    float ldx, ldy, ldz;
    float eps_fine, aa_world;
    const ps2_sdf_node_c *np;
    int32_t nc;
    int fast_ee;
    int32_t w, h;
    int32_t *out_rgba;
} imp_ctx_t;

static inline uint32_t pix_luma(uint32_t c) {
    return (c & 255u) + 2u * ((c >> 8) & 255u) + ((c >> 16) & 255u);
}

static PS2_NOINLINE void trace_and_shade_bundle(const imp_ctx_t *ctx, const int *bx, const int *by,
                                                int b_cnt, float tile_seed, int max_steps) {
    float px4[4] __attribute__((aligned(16))), py4[4] __attribute__((aligned(16))),
          pz4[4] __attribute__((aligned(16))), d4[4]  __attribute__((aligned(16)));
    float rdx4[4] __attribute__((aligned(16))), rdy4[4] __attribute__((aligned(16))),
          rdz4[4] __attribute__((aligned(16))), t4[4]   __attribute__((aligned(16)));
    float t1_4[4], dmin4[4], tmin4[4], dhit4[4];
    uint8_t act4[4], hit4[4];

    for (int l = 0; l < 4; ++l) {
        int idx_s = l < b_cnt ? l : b_cnt - 1;
        int ix = bx[idx_s], iy = by[idx_s];
        float u = ((float)ix * ctx->inv_w - 1.0f) * ctx->tan_box;
        float v = (1.0f - (float)iy * ctx->inv_h) * ctx->tan_box;
        float rdx = ctx->dir_c3[0] + u*ctx->rgt_c3[0] + v*ctx->upv_c3[0];
        float rdy = ctx->dir_c3[1] + u*ctx->rgt_c3[1] + v*ctx->upv_c3[1];
        float rdz = ctx->dir_c3[2] + u*ctx->rgt_c3[2] + v*ctx->upv_c3[2];
        float il  = fast_rsqrtf(rdx*rdx + rdy*rdy + rdz*rdz);
        rdx4[l] = rdx * il; rdy4[l] = rdy * il; rdz4[l] = rdz * il;
        if (l < b_cnt && ray_sphere(ctx->rox, ctx->roy, ctx->roz,
                                    rdx4[l], rdy4[l], rdz4[l],
                                    ctx->hcx, ctx->hcy, ctx->hcz, ctx->hero_r,
                                    &t4[l], &t1_4[l])) {
            if (tile_seed > t4[l]) t4[l] = tile_seed;
            act4[l] = (t4[l] <= t1_4[l]) ? 1 : 0;
        } else {
            t4[l] = 0.0f; t1_4[l] = 0.0f; act4[l] = 0;
        }
    }

    march4_impostor(ctx->rox, ctx->roy, ctx->roz, rdx4, rdy4, rdz4, t4, t1_4, act4,
                    max_steps, ctx->eps_fine, 1.25f, ctx->np, ctx->nc, ctx->fast_ee,
                    hit4, dmin4, tmin4, dhit4);

    float h_x4[4] __attribute__((aligned(16))), h_y4[4] __attribute__((aligned(16))),
          h_z4[4] __attribute__((aligned(16))), m4[4] __attribute__((aligned(16)));
    float nx4[4], ny4[4], nz4[4], sh4[4], ao4[4];
    int has_any = 0, has_hit = 0, first_act = -1;

    for (int l = 0; l < b_cnt; ++l) {
        if (!hit4[l] && dmin4[l] >= ctx->aa_world) {
            h_x4[l] = 0.0f; h_y4[l] = 0.0f; h_z4[l] = 0.0f;
            sh4[l] = 0.0f; ao4[l] = 0.6f;
            continue;
        }
        has_any = 1;
        if (hit4[l]) has_hit = 1;
        if (first_act < 0) first_act = l;
        float tu = hit4[l] ? t4[l] : tmin4[l];
        float hx = ctx->rox + tu*rdx4[l], hy = ctx->roy + tu*rdy4[l], hz = ctx->roz + tu*rdz4[l];
        h_x4[l] = hx; h_y4[l] = hy; h_z4[l] = hz;

        /* Single eval4: 3-pt forward diff normal + lane-3 self-shadow tap */
        const float EPS = 2.8e-3f;
        const float st1 = 0.22f;
        px4[0] = hx + EPS; px4[1] = hx;       px4[2] = hx;       px4[3] = hx + st1*ctx->ldx;
        py4[0] = hy;       py4[1] = hy + EPS; py4[2] = hy;       py4[3] = hy + st1*ctx->ldy;
        pz4[0] = hz;       pz4[1] = hz;       pz4[2] = hz + EPS; pz4[3] = hz + st1*ctx->ldz;
#ifdef _EE
        if (ctx->fast_ee) eval4_fast_ee_mode(px4, py4, pz4, ctx->np, ctx->nc, ctx->fast_ee, d4);
        else              eval4_aligned(px4, py4, pz4, ctx->np, ctx->nc, d4);
#else
        eval4_aligned(px4, py4, pz4, ctx->np, ctx->nc, d4);
#endif
        float dc = dhit4[l];
        float nx = d4[0] - dc, ny = d4[1] - dc, nz = d4[2] - dc;
        float nlen = fast_rsqrtf(nx*nx + ny*ny + nz*nz + 1.0e-18f);
        nx *= nlen; ny *= nlen; nz *= nlen;
        nx4[l] = nx; ny4[l] = ny; nz4[l] = nz;

        float ndl = nx*ctx->ldx + ny*ctx->ldy + nz*ctx->ldz;
        if (ndl > 0.01f) {
            float dc_clamped = dc < 0.0f ? dc : 0.0f;
            sh4[l] = clamp01f(5.8f * (d4[3] - dc_clamped) / st1);
        } else {
            sh4[l] = 0.0f;
        }
    }

    if (!has_any) return;
    for (int l = 0; l < b_cnt; ++l) {
        if (!hit4[l] && dmin4[l] >= ctx->aa_world) {
            h_x4[l] = h_x4[first_act]; h_y4[l] = h_y4[first_act]; h_z4[l] = h_z4[first_act];
            nx4[l]  = nx4[first_act];  ny4[l]  = ny4[first_act];  nz4[l]  = nz4[first_act];
        }
    }
    for (int l = b_cnt; l < 4; ++l) {
        h_x4[l] = h_x4[first_act]; h_y4[l] = h_y4[first_act]; h_z4[l] = h_z4[first_act];
        nx4[l]  = nx4[first_act];  ny4[l]  = ny4[first_act];  nz4[l]  = nz4[first_act];
    }

    /* 1 batched eval4 call for all 4 pixels' AO cavities (skipped for pure AA fringe bundles) */
    if (has_hit) {
        const float ao_s = 0.14f;
        for (int l = 0; l < 4; ++l) {
            px4[l] = h_x4[l] + ao_s * nx4[l];
            py4[l] = h_y4[l] + ao_s * ny4[l];
            pz4[l] = h_z4[l] + ao_s * nz4[l];
        }
#ifdef _EE
        if (ctx->fast_ee) eval4_fast_ee_mode(px4, py4, pz4, ctx->np, ctx->nc, ctx->fast_ee, d4);
        else              eval4_aligned(px4, py4, pz4, ctx->np, ctx->nc, d4);
#else
        eval4_aligned(px4, py4, pz4, ctx->np, ctx->nc, d4);
#endif
        for (int l = 0; l < b_cnt; ++l) ao4[l] = 0.08f + 0.92f * clamp01f(d4[l] / ao_s);
    } else {
        for (int l = 0; l < b_cnt; ++l) ao4[l] = 0.55f + 0.35f * clamp01f(ny4[l]);
    }

#ifdef _EE
    if (ctx->fast_ee == 3 || ctx->fast_ee == 4) eval_mat4_morph5(h_x4, h_y4, h_z4, ctx->np, m4);
    else if (ctx->fast_ee == 2)                 eval_mat4_hero7(h_x4, h_y4, h_z4, ctx->np, m4);
    else                                        eval_mat4(h_x4, h_y4, h_z4, ctx->np, ctx->nc, m4);
#else
    eval_mat4(h_x4, h_y4, h_z4, ctx->np, ctx->nc, m4);
#endif

    for (int l = 0; l < b_cnt; ++l) {
        if (!hit4[l] && dmin4[l] >= ctx->aa_world) continue;
        int ix = bx[l], iy = by[l];
        float nx = nx4[l], ny = ny4[l], nz = nz4[l];
        float rdx = rdx4[l], rdy = rdy4[l], rdz = rdz4[l];
        float sh = sh4[l], ao = ao4[l];
        float mt = m4[l] <= 1.0f ? 0.0f : (m4[l] >= 2.0f ? 1.0f : m4[l] - 1.0f);

        /* Warm machined bronze-gold billet vs electric azure-cyan gyro rings */
        float br = 0.94f + (0.05f - 0.94f) * mt;
        float bg = 0.54f + (0.72f - 0.54f) * mt;
        float bb = 0.13f + (1.00f - 0.13f) * mt;

        float ndl = nx*ctx->ldx + ny*ctx->ldy + nz*ctx->ldz; if (ndl < 0.0f) ndl = 0.0f;
        float hvx = ctx->ldx - rdx, hvy = ctx->ldy - rdy, hvz = ctx->ldz - rdz;
        float hvl = fast_rsqrtf(hvx*hvx + hvy*hvy + hvz*hvz + 1.0e-12f);
        float ndh = (nx*hvx + ny*hvy + nz*hvz) * hvl; if (ndh < 0.0f) ndh = 0.0f;
        float sp2 = ndh*ndh, sp4 = sp2*sp2, sp8 = sp4*sp4, spec = sp8*sp8 * sh;
        float f1 = clamp01f(1.0f - (-(nx*rdx + ny*rdy + nz*rdz)));
        float rim = f1*f1*f1 * (0.35f + 0.65f * (ny > 0.0f ? ny : 0.0f));
        float sky_b = clamp01f(0.5f + 0.5f * ny) * ao;

        float rr = br * (0.10f*ao + 1.08f*ndl*sh + 0.06f*sky_b) + 0.62f*spec*1.00f + 0.48f*rim*0.16f;
        float rg = bg * (0.10f*ao + 1.08f*ndl*sh + 0.14f*sky_b) + 0.62f*spec*0.93f + 0.48f*rim*0.74f;
        float rb = bb * (0.10f*ao + 1.08f*ndl*sh + 0.28f*sky_b) + 0.62f*spec*0.80f + 0.48f*rim*1.00f;

        float tr = (rr * 1.48f) / (rr + 0.52f); if (tr > 1.0f) tr = 1.0f;
        float tg = (rg * 1.48f) / (rg + 0.52f); if (tg > 1.0f) tg = 1.0f;
        float tb = (rb * 1.48f) / (rb + 0.52f); if (tb > 1.0f) tb = 1.0f;

        float gr = tr * (1.80f - 0.80f * tr);
        float gg = tg * (1.80f - 0.80f * tg);
        float gb = tb * (1.80f - 0.80f * tb);
        float dit = (float)(((ix & 1) << 1) | (iy & 1)) * 0.8f - 1.2f;

        int ir = clamp_u8((int)(gr * 255.0f + dit + 0.5f));
        int ig = clamp_u8((int)(gg * 255.0f + dit + 0.5f));
        int ib = clamp_u8((int)(gb * 255.0f + dit + 0.5f));
        int ia = 128;
        if (!hit4[l]) {
            float cov = clamp01f(1.0f - dmin4[l] / ctx->aa_world);
            ia = (int)(128.0f * cov + 0.5f);
            if (ia < 3) continue;
        }
        ctx->out_rgba[iy * ctx->w + ix] = pack_rgba32(ir, ig, ib, ia);
    }
}

/* L1-cache-resident 4x4 tile raymarcher + 4-wide COP2 shading & per-row eval_mat4.
 * For real-time impostor sizes (w >= 32, h >= 32), evaluates a Quincunx 50%
 * lattice in 4x2 half-tile COP2 bundles, then exact-raymarches silhouette/hole
 * odd pixels in 4-ray SIMD bundles and uses edge-directed interpolation inside.
 */
void ps2_sdf_render_impostor_c(int32_t w, int32_t h,
                               const float *ro3, const float *dir_c3,
                               const float *rgt_c3, const float *upv_c3,
                               float tan_box, const float *ldir3,
                               const ps2_sdf_node_c *nodes, int32_t nc,
                               const float *hero_c3, float hero_r, int32_t *out_rgba) {
#ifdef _EE
    const ps2_sdf_node_c *np = NULL;
    float coarse_t[34 * 34], coarse_d[34 * 34];

    if (w < 4 || h < 4 || w > 128 || h > 128 || !ro3 || !nodes || !out_rgba || nc < 1 || nc > 64) return;
    align_nodes(nodes, nc, s_ee_nodes, &np);
    const int fast_ee = check_cop2_fast_scene(np, nc);
#else
    ps2_sdf_node_c a_nodes[64] __attribute__((aligned(16)));
    const ps2_sdf_node_c *np = NULL;
    float coarse_t[34 * 34], coarse_d[34 * 34];

    if (w < 4 || h < 4 || w > 128 || h > 128 || !ro3 || !nodes || !out_rgba || nc < 1 || nc > 64) return;
    align_nodes(nodes, nc, a_nodes, &np);
    const int fast_ee = 0;
#endif
    memset(out_rgba, 0, (size_t)w * (size_t)h * sizeof(int32_t));

    const float rox = ro3[0], roy = ro3[1], roz = ro3[2];
    const float hcx = hero_c3[0], hcy = hero_c3[1], hcz = hero_c3[2];
    const float ll = fast_rsqrtf(ldir3[0]*ldir3[0] + ldir3[1]*ldir3[1] + ldir3[2]*ldir3[2] + 1.0e-12f);
    const float ldx = ldir3[0]*ll, ldy = ldir3[1]*ll, ldz = ldir3[2]*ll;

    const float inv_w = 2.0f / (float)(w - 1), inv_h = 2.0f / (float)(h - 1);
    const float c_dist = sqrtf((rox-hcx)*(rox-hcx) + (roy-hcy)*(roy-hcy) + (roz-hcz)*(roz-hcz));
    const float px_world = (2.14f * tan_box * c_dist) / (float)h;
    const float aa_world = px_world * 0.48f;
    const float eps_fine = px_world * 0.11f > 2.6e-3f ? px_world * 0.11f : 2.6e-3f;
    const int quincunx = (w >= 32 && h >= 32);

    const imp_ctx_t ctx = {
        rox, roy, roz, dir_c3, rgt_c3, upv_c3,
        tan_box, inv_w, inv_h, hcx, hcy, hcz, hero_r,
        ldx, ldy, ldz, eps_fine, aa_world, np, nc, fast_ee,
        w, h, out_rgba
    };

    /* Phase 1: Coarse 4x4 corner grid batched in 4-wide VU0 calls */
    const int gx = (w + 3) >> 2, gy = (h + 3) >> 2;
    const int cw = gx + 1, n_coarse = cw * (gy + 1);

    for (int idx = 0; idx < n_coarse; idx += 4) {
        float b_rdx[4] __attribute__((aligned(16))), b_rdy[4] __attribute__((aligned(16))),
              b_rdz[4] __attribute__((aligned(16))), b_t0[4]  __attribute__((aligned(16)));
        float b_t1[4], b_dmin[4], b_tmin[4], b_dhit[4];
        uint8_t b_act[4], b_hit[4];
        int rem = n_coarse - idx; if (rem > 4) rem = 4;

        for (int l = 0; l < 4; ++l) {
            int k = idx + (l < rem ? l : rem - 1);
            int cx = k % cw, cy = k / cw;
            int sx = cx * 4; if (sx > w - 1) sx = w - 1;
            int sy = cy * 4; if (sy > h - 1) sy = h - 1;
            float u = ((float)sx * inv_w - 1.0f) * tan_box;
            float v = (1.0f - (float)sy * inv_h) * tan_box;
            float rdx = dir_c3[0] + u*rgt_c3[0] + v*upv_c3[0];
            float rdy = dir_c3[1] + u*rgt_c3[1] + v*upv_c3[1];
            float rdz = dir_c3[2] + u*rgt_c3[2] + v*upv_c3[2];
            float il  = fast_rsqrtf(rdx*rdx + rdy*rdy + rdz*rdz);
            b_rdx[l] = rdx * il; b_rdy[l] = rdy * il; b_rdz[l] = rdz * il;
            if (l < rem && ray_sphere(rox, roy, roz, b_rdx[l], b_rdy[l], b_rdz[l], hcx, hcy, hcz, hero_r, &b_t0[l], &b_t1[l])) {
                b_act[l] = 1;
            } else { b_act[l] = 0; b_t0[l] = 0.0f; b_t1[l] = 0.0f; }
        }
        march4_impostor(rox, roy, roz, b_rdx, b_rdy, b_rdz, b_t0, b_t1, b_act,
                        10, 1.4e-2f, 1.25f, np, nc, fast_ee, b_hit, b_dmin, b_tmin, b_dhit);
        for (int l = 0; l < rem; ++l) {
            coarse_t[idx + l] = b_hit[l] ? b_t0[l] : -1.0f;
            coarse_d[idx + l] = b_hit[l] ? 0.0f    : b_dmin[l];
        }
    }

    /* Phase 2: Stack-local 4x4 tiles */
    for (int ty = 0; ty < gy; ++ty) {
        int y0 = ty * 4, y_end = y0 + 4; if (y_end > h) y_end = h;
        for (int tx = 0; tx < gx; ++tx) {
            int x0 = tx * 4, x_end = x0 + 4; if (x_end > w) x_end = w;
            int n_act_x = x_end - x0;

            float c00 = coarse_t[ty*cw + tx],       c10 = coarse_t[ty*cw + tx + 1];
            float c01 = coarse_t[(ty+1)*cw + tx],   c11 = coarse_t[(ty+1)*cw + tx + 1];
            float d00 = coarse_d[ty*cw + tx],       d10 = coarse_d[ty*cw + tx + 1];
            float d01 = coarse_d[(ty+1)*cw + tx],   d11 = coarse_d[(ty+1)*cw + tx + 1];
            float dmin_cell = fminf(fminf(d00, d10), fminf(d01, d11));
            if (c00 < 0.0f && c10 < 0.0f && c01 < 0.0f && c11 < 0.0f && dmin_cell > px_world * 3.2f) continue;

            float tile_seed = 0.0f;
            if (c00 > 0.0f && c10 > 0.0f && c01 > 0.0f && c11 > 0.0f) {
                float tmin = fminf(fminf(c00, c10), fminf(c01, c11));
                float tmax = fmaxf(fmaxf(c00, c10), fmaxf(c01, c11));
                if (tmax - tmin < 0.55f && tmin > 0.16f) tile_seed = tmin - 0.14f;
            }

            const int step_y = quincunx ? 2 : 1;
            for (int ry = y0; ry < y_end; ry += step_y) {
                int bx[4], by[4], b_cnt = 0;
                if (quincunx) {
                    for (int dy = 0; dy < 2 && (ry + dy) < y_end; ++dy) {
                        int iy = ry + dy;
                        int xoff = iy & 1;
                        for (int ix = x0 + xoff; ix < x_end; ix += 2) {
                            bx[b_cnt] = ix; by[b_cnt] = iy; b_cnt++;
                        }
                    }
                } else {
                    for (int l = 0; l < n_act_x; ++l) { bx[l] = x0 + l; by[l] = ry; }
                    b_cnt = n_act_x;
                }
                if (b_cnt > 0) trace_and_shade_bundle(&ctx, bx, by, b_cnt, tile_seed, 11);
            }
        }
    }

    if (quincunx) {
        /* Phase 3: Exact-raymarch silhouette/edge odd pixels; edge-directed blend inside */
        int sil_x[4], sil_y[4], sil_cnt = 0;
        for (int iy = 0; iy < h; ++iy) {
            int start_x = (iy & 1) ^ 1;
            for (int ix = start_x; ix < w; ix += 2) {
                uint32_t nb[4];
                nb[0] = (ix > 0)     ? (uint32_t)out_rgba[iy * w + ix - 1]     : 0u;
                nb[1] = (ix + 1 < w) ? (uint32_t)out_rgba[iy * w + ix + 1]     : 0u;
                nb[2] = (iy > 0)     ? (uint32_t)out_rgba[(iy - 1) * w + ix]   : 0u;
                nb[3] = (iy + 1 < h) ? (uint32_t)out_rgba[(iy + 1) * w + ix]   : 0u;

                uint32_t a[4], sum_a = 0u;
                int hit_cnt = 0;
                for (int k = 0; k < 4; ++k) {
                    a[k] = (nb[k] >> 24) & 255u;
                    sum_a += a[k];
                    if (a[k] > 0u) hit_cnt++;
                }
                if (hit_cnt == 0 || (hit_cnt == 1 && sum_a < 104u)) continue;

                uint32_t lh = pix_luma(nb[0]), rh = pix_luma(nb[1]);
                uint32_t uh = pix_luma(nb[2]), dh_l = pix_luma(nb[3]);
                uint32_t dh = (lh > rh) ? (lh - rh) : (rh - lh);
                uint32_t dv = (uh > dh_l) ? (uh - dh_l) : (dh_l - uh);

                if (hit_cnt < 4) {
                    sil_x[sil_cnt] = ix; sil_y[sil_cnt] = iy; sil_cnt++;
                    if (sil_cnt == 4) {
                        trace_and_shade_bundle(&ctx, sil_x, sil_y, 4, 0.0f, 10);
                        sil_cnt = 0;
                    }
                } else {
                    uint32_t c0, c1, c2, c3;
                    int ir, ig, ib, ia;
                    if (dh * 4u < dv * 3u) {
                        c0 = nb[0]; c1 = nb[1];
                        uint32_t sa = a[0] + a[1];
                        ir = (int)(((c0&255u)*a[0] + (c1&255u)*a[1]) / sa);
                        ig = (int)((((c0>>8)&255u)*a[0] + ((c1>>8)&255u)*a[1]) / sa);
                        ib = (int)((((c0>>16)&255u)*a[0] + ((c1>>16)&255u)*a[1]) / sa);
                        ia = (int)((sa + 1u) >> 1);
                    } else if (dv * 4u < dh * 3u) {
                        c2 = nb[2]; c3 = nb[3];
                        uint32_t sa = a[2] + a[3];
                        ir = (int)(((c2&255u)*a[2] + (c3&255u)*a[3]) / sa);
                        ig = (int)((((c2>>8)&255u)*a[2] + ((c3>>8)&255u)*a[3]) / sa);
                        ib = (int)((((c2>>16)&255u)*a[2] + ((c3>>16)&255u)*a[3]) / sa);
                        ia = (int)((sa + 1u) >> 1);
                    } else {
                        ir = (int)(((nb[0]&255u)*a[0] + (nb[1]&255u)*a[1] + (nb[2]&255u)*a[2] + (nb[3]&255u)*a[3]) / sum_a);
                        ig = (int)((((nb[0]>>8)&255u)*a[0] + ((nb[1]>>8)&255u)*a[1] + ((nb[2]>>8)&255u)*a[2] + ((nb[3]>>8)&255u)*a[3]) / sum_a);
                        ib = (int)((((nb[0]>>16)&255u)*a[0] + ((nb[1]>>16)&255u)*a[1] + ((nb[2]>>16)&255u)*a[2] + ((nb[3]>>16)&255u)*a[3]) / sum_a);
                        ia = (int)((sum_a + 2u) >> 2);
                    }
                    out_rgba[iy * w + ix] = pack_rgba32(ir, ig, ib, ia);
                }
            }
        }
        if (sil_cnt > 0) trace_and_shade_bundle(&ctx, sil_x, sil_y, sil_cnt, 0.0f, 10);
    }
}

void ps2_sdf_render_orb_c(int32_t w, int32_t h,
                          const float *ro3, const float *dir_c3,
                          const float *rgt_c3, const float *upv_c3,
                          float tan_box, const float *orb_c3, float orb_r,
                          const float *ldir3, int32_t *out_rgba) {
    if (w < 2 || h < 2 || !ro3 || !orb_c3 || !ldir3 || !out_rgba) return;
    const float rox = ro3[0], roy = ro3[1], roz = ro3[2];
    const float ocx = orb_c3[0], ocy = orb_c3[1], ocz = orb_c3[2];
    const float dx_c = rox - ocx, dy_c = roy - ocy, dz_c = roz - ocz;
    const float dc2 = dx_c*dx_c + dy_c*dy_c + dz_c*dz_c;
    const float cc_r2 = dc2 - orb_r*orb_r;
    const float c_dist = sqrtf(dc2);
    const float px_w = (2.14f * tan_box * c_dist) / (float)h;
    const float inv_r = 1.0f / (orb_r > 1.0e-5f ? orb_r : 1.0f);
    const float ll = fast_rsqrtf(ldir3[0]*ldir3[0] + ldir3[1]*ldir3[1] + ldir3[2]*ldir3[2] + 1.0e-12f);
    const float ldx = ldir3[0]*ll, ldy = ldir3[1]*ll, ldz = ldir3[2]*ll;
    const float inv_w = 2.0f / (float)(w - 1), inv_h = 2.0f / (float)(h - 1);
    const float r_eff = orb_r + px_w;
    const float denom_sq = dc2 - r_eff * r_eff;
    const float uv_max2 = denom_sq > 1.0e-4f ? (r_eff * r_eff) / denom_sq * 1.06f : 1.0e6f;

    for (int iy = 0; iy < h; ++iy) {
        float v = (1.0f - (float)iy * inv_h) * tan_box;
        float v2 = v * v;
        for (int ix = 0; ix < w; ++ix) {
            float u = ((float)ix * inv_w - 1.0f) * tan_box;
            if (u * u + v2 > uv_max2) { out_rgba[iy * w + ix] = 0; continue; }
            float rdx = dir_c3[0] + u*rgt_c3[0] + v*upv_c3[0];
            float rdy = dir_c3[1] + u*rgt_c3[1] + v*upv_c3[1];
            float rdz = dir_c3[2] + u*rgt_c3[2] + v*upv_c3[2];
            float il = fast_rsqrtf(rdx*rdx + rdy*rdy + rdz*rdz);
            rdx *= il; rdy *= il; rdz *= il;

            float b = dx_c*rdx + dy_c*rdy + dz_c*rdz;
            float disc = b*b - cc_r2;
            float d_edge = 0.0f;
            float t_hit;
            int hit = 1;
            if (disc >= 0.0f) {
                t_hit = -b - sqrtf(disc);
                if (t_hit < 0.0f) t_hit = 0.0f;
            } else {
                float rp2 = dc2 - b*b;
                float r_perp = sqrtf(rp2 > 0.0f ? rp2 : 0.0f);
                d_edge = r_perp - orb_r;
                if (d_edge >= px_w) { out_rgba[iy * w + ix] = 0; continue; }
                t_hit = -b;
                hit = 0;
            }

            float nx = (rox + t_hit*rdx - ocx) * inv_r;
            float ny = (roy + t_hit*rdy - ocy) * inv_r;
            float nz = (roz + t_hit*rdz - ocz) * inv_r;
            if (!hit) {
                float nl = fast_rsqrtf(nx*nx + ny*ny + nz*nz + 1.0e-12f);
                nx *= nl; ny *= nl; nz *= nl;
            }

            float ndl = nx*ldx + ny*ldy + nz*ldz; if (ndl < 0.0f) ndl = 0.0f;
            float vr = nx*rdx + ny*rdy + nz*rdz;
            float rx = rdx - 2.0f*vr*nx, ry = rdy - 2.0f*vr*ny;
            float hvx = ldx - rdx, hvy = ldy - rdy, hvz = ldz - rdz;
            float hvl = fast_rsqrtf(hvx*hvx + hvy*hvy + hvz*hvz + 1.0e-12f);
            float ndh = (nx*hvx + ny*hvy + nz*hvz) * hvl; if (ndh < 0.0f) ndh = 0.0f;
            float sp2 = ndh*ndh, sp4 = sp2*sp2, sp8 = sp4*sp4, spec = sp8*sp8*sp8;
            float f1 = clamp01f(1.0f - (-vr));
            float fres = 0.18f + 0.82f * f1*f1*f1;

            /* Sleek algebraic chrome studio reflection (zero int-cast stalls) */
            float er, eg, eb;
            if (ry >= 0.0f) {
                float ht = clamp01f(1.0f - ry * 3.4f);
                er = 0.06f + 0.62f * ht * ht;
                eg = 0.18f + 0.72f * ht;
                eb = 0.48f + 0.52f * ht;
            } else {
                float gt = clamp01f(1.0f + ry * 2.8f);
                float gl = (gt * gt * gt) * clamp01f(1.0f - fabsf(rx) * 1.4f);
                er = 0.04f + 0.28f * gt * gt + 0.18f * gl;
                eg = 0.07f + 0.42f * gt * gt + 0.46f * gl;
                eb = 0.14f + 0.62f * gt * gt + 0.72f * gl;
            }

            float rr = 0.88f * (0.10f + 0.92f*ndl) + fres * (0.72f * er + 0.25f * 0.14f) + 1.15f * spec * 1.00f;
            float rg = 0.20f * (0.10f + 0.92f*ndl) + fres * (0.72f * eg + 0.25f * 0.80f) + 1.15f * spec * 0.95f;
            float rb = 0.18f * (0.10f + 0.92f*ndl) + fres * (0.72f * eb + 0.25f * 1.00f) + 1.15f * spec * 0.88f;
            float tr = (rr * 1.38f) / (rr + 0.48f); if (tr > 1.0f) tr = 1.0f;
            float tg = (rg * 1.38f) / (rg + 0.48f); if (tg > 1.0f) tg = 1.0f;
            float tb = (rb * 1.38f) / (rb + 0.48f); if (tb > 1.0f) tb = 1.0f;

            int ir = clamp_u8((int)((tr*(1.80f-0.80f*tr)) * 255.0f + 0.5f));
            int ig = clamp_u8((int)((tg*(1.80f-0.80f*tg)) * 255.0f + 0.5f));
            int ib = clamp_u8((int)((tb*(1.80f-0.80f*tb)) * 255.0f + 0.5f));
            int ia = 128;
            if (!hit) {
                float cov = clamp01f(1.0f - d_edge / px_w);
                ia = (int)(128.0f * cov + 0.5f);
                if (ia < 3) { out_rgba[iy * w + ix] = 0; continue; }
            }
            out_rgba[iy * w + ix] = pack_rgba32(ir, ig, ib, ia);
        }
    }
}

/* ========================================================================= */
/* Adaptive 2-Level Octree + Surface Nets Real-Time Mesh Extractor           */
/* Uses 4-wide COP2 VU0 evaluation on PS2 EE + 1-step Newton isosurface snap */
/* ========================================================================= */
static float    s_sn_phi[33 * 33 * 33];
static uint16_t s_sn_cgen[33 * 33 * 33];
static int32_t  s_sn_vid[32 * 32 * 32];
static uint16_t s_sn_vgen[32 * 32 * 32];
static int32_t  s_sn_active_cells[8192];
static int16_t  s_sn_blocks[512 * 3];
static int16_t  s_sn_subs[4096 * 3];
static float    s_sn_smooth[4096 * 3];
static uint16_t s_sn_deg[4096];
static uint16_t s_sn_gen = 0;

static void build_multires_axis(float *g, int n, float lo, float hi,
                                int has_bevel, float bevel_c, float bevel_off,
                                int has_focus, float focus_c, float focus_r) {
    const int M = 48;
    float cdf[49];
    const float span = hi - lo;
    const float du = span / (float)M;
    const float inv_fr = has_focus ? (1.0f / (focus_r * 0.88f + 0.08f)) : 0.0f;
    cdf[0] = 0.0f;
    for (int i = 0; i < M; ++i) {
        float u = lo + ((float)i + 0.5f) * du;
        float w = 0.78f;
        if (has_bevel) {
            float d1 = (u - (bevel_c + bevel_off)) * 4.8f;
            float d2 = (u - (bevel_c - bevel_off)) * 4.8f;
            w += 0.55f / (1.0f + d1 * d1) + 0.55f / (1.0f + d2 * d2);
        }
        if (has_focus) {
            float df = (u - focus_c) * inv_fr;
            float df2 = df * df;
            w += 1.15f / (1.0f + df2 * df2);
        }
        cdf[i + 1] = cdf[i] + w;
    }
    const float total = cdf[M];
    g[0] = lo;
    g[n] = hi;
    int j = 0;
    for (int i = 1; i < n; ++i) {
        float target = total * ((float)i / (float)n);
        while (j + 1 < M && cdf[j + 1] < target) j++;
        float c0 = cdf[j], c1 = cdf[j + 1];
        float t = (c1 > c0 + 1.0e-12f) ? ((target - c0) / (c1 - c0)) : 0.0f;
        g[i] = lo + ((float)j + t) * du;
    }
}

static inline void accum_quad_ring(const float *pos, int32_t a, int32_t b, int32_t max_sm) {
    if (a < max_sm && b < max_sm) {
        s_sn_smooth[a * 3 + 0] += pos[b * 3 + 0];
        s_sn_smooth[a * 3 + 1] += pos[b * 3 + 1];
        s_sn_smooth[a * 3 + 2] += pos[b * 3 + 2];
        s_sn_deg[a]++;
        s_sn_smooth[b * 3 + 0] += pos[a * 3 + 0];
        s_sn_smooth[b * 3 + 1] += pos[a * 3 + 1];
        s_sn_smooth[b * 3 + 2] += pos[a * 3 + 2];
        s_sn_deg[b]++;
    }
}

static inline void eval4_mesh_scene(
    const float px[4], const float py[4], const float pz[4],
    const ps2_sdf_node_c *nodes, int32_t nc, int fast_ee, float d[4])
{
#if defined(_EE)
    if (fast_ee > 0) {
        __asm__ volatile (
            "lqc2 $vf1, 0(%[px])\n\t"
            "lqc2 $vf2, 0(%[py])\n\t"
            "lqc2 $vf3, 0(%[pz])\n\t"
            : : [px]"r"(px), [py]"r"(py), [pz]"r"(pz),
                "m"(*(const float (*)[4])px), "m"(*(const float (*)[4])py), "m"(*(const float (*)[4])pz)
        );
        if (fast_ee == 5)      eval4_cop2_carve3_local_loaded(nodes);
        else if (fast_ee == 4) eval4_cop2_morph5_local_loaded(nodes);
        else if (fast_ee == 3) eval4_cop2_morph5_loaded(nodes);
        else if (fast_ee == 2) eval4_cop2_hero7_loaded(nodes);
        else                   eval4_fast_ee_loaded(nodes, nc);
        __asm__ volatile ("sqc2 $vf15, 0(%[out])" : "=m"(*(float (*)[4])d) : [out]"r"(d));
        return;
    }
#else
    (void)fast_ee;
#endif
    eval4_aligned(px, py, pz, nodes, nc, d);
}

static inline void eval_mat4_mesh_scene(
    const float px[4], const float py[4], const float pz[4],
    const ps2_sdf_node_c *nodes, int32_t nc, int fast_ee, float m[4])
{
#if defined(_EE)
    if (fast_ee == 3 || fast_ee == 4) eval_mat4_morph5(px, py, pz, nodes, m);
    else if (fast_ee == 2)            eval_mat4_hero7(px, py, pz, nodes, m);
    else                              eval_mat4(px, py, pz, nodes, nc, m);
#else
    (void)fast_ee;
    eval_mat4(px, py, pz, nodes, nc, m);
#endif
}

PS2_NOINLINE void ps2_sdf_extract_mesh_c(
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
    int32_t *out_nt)
{
    if (!out_nv || !out_nt) return;
    *out_nv = 0;
    *out_nt = 0;
    if (!nodes || node_count < 1 || node_count > 64 || !center3 || half_extent <= 0.0f) return;
    if (grid_n < 4 || grid_n > 32 || (grid_n & 3) != 0) return;
    if (max_verts < 1 || max_tris < 1 || !out_pos_xyz || !out_nrm_xyz || !out_mat || !out_tris) return;

    const ps2_sdf_node_c *np = nodes;
    int fast_ee = 0;
#if defined(_EE)
    memcpy(s_ee_nodes, nodes, (size_t)node_count * sizeof(ps2_sdf_node_c));
    np = s_ee_nodes;
    fast_ee = check_cop2_fast_scene(np, node_count);
    if (fast_ee > 0) {
        __asm__ volatile ("lqc2 $vf19, 0(%[cq])" : : [cq]"r"(s_c_qtr), "m"(s_c_qtr));
    }
#endif

    s_sn_gen++;
    if (s_sn_gen == 0) {
        memset(s_sn_cgen, 0, sizeof(s_sn_cgen));
        memset(s_sn_vgen, 0, sizeof(s_sn_vgen));
        s_sn_gen = 1;
    }
    const uint16_t gen = s_sn_gen;

    const int n1 = grid_n + 1;
    const int n1_2 = n1 * n1;
    const int n_2 = grid_n * grid_n;
    const float avg_step = (2.0f * half_extent) / (float)grid_n;

    /* Build multiresolution focused grid planes gx, gy, gz (zero T-junctions) */
    float gx[33], gy[33], gz[33];
    int has_bevel = (np[0].opcode == OP_ROUND_BOX && np[0].is_id != 0);
    int has_focus = (node_count >= 2 && np[1].opcode == OP_SPHERE);
    float bcx = has_bevel ? np[0].pos[0] : center3[0];
    float bcy = has_bevel ? np[0].pos[1] : center3[1];
    float bcz = has_bevel ? np[0].pos[2] : center3[2];
    float br  = has_bevel ? np[0].params[3] : 0.0f;
    float fcx = has_focus ? np[1].pos[0] : center3[0];
    float fcy = has_focus ? np[1].pos[1] : center3[1];
    float fcz = has_focus ? np[1].pos[2] : center3[2];
    float fr  = has_focus ? np[1].params[0] : 0.5f;

    build_multires_axis(gx, grid_n, center3[0] - half_extent, center3[0] + half_extent,
                        has_bevel, bcx, np[0].params[0] + 0.5f * br, has_focus, fcx, fr);
    build_multires_axis(gy, grid_n, center3[1] - half_extent, center3[1] + half_extent,
                        has_bevel, bcy, np[0].params[1] + 0.5f * br, has_focus, fcy, fr);
    build_multires_axis(gz, grid_n, center3[2] - half_extent, center3[2] + half_extent,
                        has_bevel, bcz, np[0].params[2] + 0.5f * br, has_focus, fcz, fr);

    /* Level 1 Octree: cull 4x4x4 non-uniform cell blocks */
    const int nb = grid_n >> 2;
    int n_blk = 0;
    float qx[4] __attribute__((aligned(16))), qy[4] __attribute__((aligned(16))),
          qz[4] __attribute__((aligned(16))), qd[4] __attribute__((aligned(16)));
    float qr[4];
    int16_t bq[4][3];
    int qcnt = 0;

    for (int bz = 0; bz < nb; ++bz) {
        int z0 = bz * 4;
        float cz = 0.5f * (gz[z0] + gz[z0 + 4]);
        float hz = 0.5f * (gz[z0 + 4] - gz[z0]);
        for (int by = 0; by < nb; ++by) {
            int y0 = by * 4;
            float cy = 0.5f * (gy[y0] + gy[y0 + 4]);
            float hy = 0.5f * (gy[y0 + 4] - gy[y0]);
            for (int bx = 0; bx < nb; ++bx) {
                int x0 = bx * 4;
                float cx = 0.5f * (gx[x0] + gx[x0 + 4]);
                float hx = 0.5f * (gx[x0 + 4] - gx[x0]);
                qx[qcnt] = cx; qy[qcnt] = cy; qz[qcnt] = cz;
                qr[qcnt] = sqrtf(hx*hx + hy*hy + hz*hz) * 1.10f + 0.03f;
                bq[qcnt][0] = (int16_t)x0;
                bq[qcnt][1] = (int16_t)y0;
                bq[qcnt][2] = (int16_t)z0;
                qcnt++;
                if (qcnt == 4) {
                    eval4_mesh_scene(qx, qy, qz, np, node_count, fast_ee, qd);
                    for (int l = 0; l < 4; ++l) {
                        if (fabsf(qd[l]) <= qr[l] && n_blk < 512) {
                            s_sn_blocks[n_blk * 3 + 0] = bq[l][0];
                            s_sn_blocks[n_blk * 3 + 1] = bq[l][1];
                            s_sn_blocks[n_blk * 3 + 2] = bq[l][2];
                            n_blk++;
                        }
                    }
                    qcnt = 0;
                }
            }
        }
    }
    if (qcnt > 0) {
        for (int l = qcnt; l < 4; ++l) { qx[l] = qx[qcnt-1]; qy[l] = qy[qcnt-1]; qz[l] = qz[qcnt-1]; }
        eval4_mesh_scene(qx, qy, qz, np, node_count, fast_ee, qd);
        for (int l = 0; l < qcnt; ++l) {
            if (fabsf(qd[l]) <= qr[l] && n_blk < 512) {
                s_sn_blocks[n_blk * 3 + 0] = bq[l][0];
                s_sn_blocks[n_blk * 3 + 1] = bq[l][1];
                s_sn_blocks[n_blk * 3 + 2] = bq[l][2];
                n_blk++;
            }
        }
    }

    /* Level 2 Octree: cull 2x2x2 non-uniform sub-blocks inside surviving 4x4x4 blocks */
    int n_sub = 0;
    for (int bi = 0; bi < n_blk; ++bi) {
        int bx0 = s_sn_blocks[bi * 3 + 0];
        int by0 = s_sn_blocks[bi * 3 + 1];
        int bz0 = s_sn_blocks[bi * 3 + 2];
        for (int half = 0; half < 2; ++half) {
            int sz = bz0 + half * 2;
            float cz = 0.5f * (gz[sz] + gz[sz + 2]);
            float hz = 0.5f * (gz[sz + 2] - gz[sz]);
            for (int l = 0; l < 4; ++l) {
                int sx = bx0 + (l & 1) * 2;
                int sy = by0 + ((l >> 1) & 1) * 2;
                float hx = 0.5f * (gx[sx + 2] - gx[sx]);
                float hy = 0.5f * (gy[sy + 2] - gy[sy]);
                qx[l] = 0.5f * (gx[sx] + gx[sx + 2]);
                qy[l] = 0.5f * (gy[sy] + gy[sy + 2]);
                qz[l] = cz;
                qr[l] = sqrtf(hx*hx + hy*hy + hz*hz) * 1.12f + 0.025f;
            }
            eval4_mesh_scene(qx, qy, qz, np, node_count, fast_ee, qd);
            for (int l = 0; l < 4; ++l) {
                if (fabsf(qd[l]) <= qr[l] && n_sub < 4096) {
                    s_sn_subs[n_sub * 3 + 0] = (int16_t)(bx0 + (l & 1) * 2);
                    s_sn_subs[n_sub * 3 + 1] = (int16_t)(by0 + ((l >> 1) & 1) * 2);
                    s_sn_subs[n_sub * 3 + 2] = (int16_t)sz;
                    n_sub++;
                }
            }
        }
    }

    /* Stage 3: Batched 4-wide sparse corner evaluation for surviving 2x2x2 sub-blocks */
    int cidx_q[4];
    qcnt = 0;
    for (int si = 0; si < n_sub; ++si) {
        int sx = s_sn_subs[si * 3 + 0];
        int sy = s_sn_subs[si * 3 + 1];
        int sz = s_sn_subs[si * 3 + 2];
        for (int dz = 0; dz <= 2; ++dz) {
            int cz_i = sz + dz;
            float pz = gz[cz_i];
            int z_off = cz_i * n1_2;
            for (int dy = 0; dy <= 2; ++dy) {
                int cy_i = sy + dy;
                float py = gy[cy_i];
                int yz_off = z_off + cy_i * n1;
                for (int dx = 0; dx <= 2; ++dx) {
                    int cx_i = sx + dx;
                    int cidx = yz_off + cx_i;
                    if (s_sn_cgen[cidx] == gen) continue;
                    s_sn_cgen[cidx] = gen;
                    cidx_q[qcnt] = cidx;
                    qx[qcnt] = gx[cx_i];
                    qy[qcnt] = py;
                    qz[qcnt] = pz;
                    qcnt++;
                    if (qcnt == 4) {
                        eval4_mesh_scene(qx, qy, qz, np, node_count, fast_ee, qd);
                        s_sn_phi[cidx_q[0]] = qd[0];
                        s_sn_phi[cidx_q[1]] = qd[1];
                        s_sn_phi[cidx_q[2]] = qd[2];
                        s_sn_phi[cidx_q[3]] = qd[3];
                        qcnt = 0;
                    }
                }
            }
        }
    }
    if (qcnt > 0) {
        for (int l = qcnt; l < 4; ++l) { qx[l] = qx[qcnt-1]; qy[l] = qy[qcnt-1]; qz[l] = qz[qcnt-1]; }
        eval4_mesh_scene(qx, qy, qz, np, node_count, fast_ee, qd);
        for (int l = 0; l < qcnt; ++l) s_sn_phi[cidx_q[l]] = qd[l];
    }

    /* Stage 4: Surface Nets dual vertex placement in non-uniform sign-changing cells */
    static const uint8_t k_edges[12][2] = {
        {0,1}, {2,3}, {4,5}, {6,7},
        {0,2}, {1,3}, {4,6}, {5,7},
        {0,4}, {1,5}, {2,6}, {3,7}
    };
    static const float k_cpos[8][3] = {
        {0.0f,0.0f,0.0f}, {1.0f,0.0f,0.0f}, {0.0f,1.0f,0.0f}, {1.0f,1.0f,0.0f},
        {0.0f,0.0f,1.0f}, {1.0f,0.0f,1.0f}, {0.0f,1.0f,1.0f}, {1.0f,1.0f,1.0f}
    };

    int32_t nv = 0;
    int n_act = 0;
    for (int si = 0; si < n_sub; ++si) {
        int sx = s_sn_subs[si * 3 + 0];
        int sy = s_sn_subs[si * 3 + 1];
        int sz = s_sn_subs[si * 3 + 2];
        for (int dz = 0; dz < 2; ++dz) {
            int iz = sz + dz;
            float z0 = gz[iz], dz_c = gz[iz + 1] - z0;
            for (int dy = 0; dy < 2; ++dy) {
                int iy = sy + dy;
                float y0 = gy[iy], dy_c = gy[iy + 1] - y0;
                for (int dx = 0; dx < 2; ++dx) {
                    int ix = sx + dx;
                    int b000 = iz * n1_2 + iy * n1 + ix;
                    float c[8];
                    c[0] = s_sn_phi[b000];
                    c[1] = s_sn_phi[b000 + 1];
                    c[2] = s_sn_phi[b000 + n1];
                    c[3] = s_sn_phi[b000 + n1 + 1];
                    c[4] = s_sn_phi[b000 + n1_2];
                    c[5] = s_sn_phi[b000 + n1_2 + 1];
                    c[6] = s_sn_phi[b000 + n1_2 + n1];
                    c[7] = s_sn_phi[b000 + n1_2 + n1 + 1];

                    int mask = 0;
                    for (int k = 0; k < 8; ++k) {
                        if (c[k] < 0.0f) mask |= (1 << k);
                    }
                    if (mask == 0 || mask == 255) continue;
                    if (nv >= max_verts || n_act >= 8192) continue;

                    float px_s = 0.0f, py_s = 0.0f, pz_s = 0.0f;
                    int ecnt = 0;
                    for (int e = 0; e < 12; ++e) {
                        int a = k_edges[e][0], b = k_edges[e][1];
                        if (((mask >> a) & 1) != ((mask >> b) & 1)) {
                            float denom = c[a] - c[b];
                            float t = fabsf(denom) > 1.0e-12f ? (c[a] / denom) : 0.5f;
                            if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
                            px_s += k_cpos[a][0] + t * (k_cpos[b][0] - k_cpos[a][0]);
                            py_s += k_cpos[a][1] + t * (k_cpos[b][1] - k_cpos[a][1]);
                            pz_s += k_cpos[a][2] + t * (k_cpos[b][2] - k_cpos[a][2]);
                            ecnt++;
                        }
                    }
                    float inv_e = ecnt > 0 ? (1.0f / (float)ecnt) : 0.5f;
                    float x0 = gx[ix], dx_c = gx[ix + 1] - x0;
                    out_pos_xyz[nv * 3 + 0] = x0 + (px_s * inv_e) * dx_c;
                    out_pos_xyz[nv * 3 + 1] = y0 + (py_s * inv_e) * dy_c;
                    out_pos_xyz[nv * 3 + 2] = z0 + (pz_s * inv_e) * dz_c;

                    int cell_idx = iz * n_2 + iy * grid_n + ix;
                    s_sn_vid[cell_idx] = nv;
                    s_sn_vgen[cell_idx] = gen;
                    s_sn_active_cells[n_act++] = (iz << 10) | (iy << 5) | ix;
                    nv++;
                }
            }
        }
    }

    /* Stage 5: Emit outward-oriented quads & accumulate 1-ring elastic relaxation graph */
    const int32_t max_sm = nv < 4096 ? nv : 4096;
    if (max_sm > 0) {
        memset(s_sn_smooth, 0, (size_t)max_sm * 3 * sizeof(float));
        memset(s_sn_deg, 0, (size_t)max_sm * sizeof(uint16_t));
    }
    int32_t nt = 0;
    for (int k = 0; k < n_act; ++k) {
        int packed = s_sn_active_cells[k];
        int ix = packed & 31;
        int iy = (packed >> 5) & 31;
        int iz = (packed >> 10) & 31;

        int c000 = iz * n1_2 + iy * n1 + ix;
        int neg0 = (s_sn_phi[c000] < 0.0f);

        /* +X edge: (ix,iy,iz) -> (ix+1,iy,iz) */
        if (iy > 0 && iz > 0 && neg0 != (s_sn_phi[c000 + 1] < 0.0f)) {
            int i0 = (iz - 1) * n_2 + (iy - 1) * grid_n + ix;
            int i1 = (iz - 1) * n_2 +  iy      * grid_n + ix;
            int i2 =  iz      * n_2 +  iy      * grid_n + ix;
            int i3 =  iz      * n_2 + (iy - 1) * grid_n + ix;
            if (s_sn_vgen[i0] == gen && s_sn_vgen[i1] == gen &&
                s_sn_vgen[i2] == gen && s_sn_vgen[i3] == gen && nt + 2 <= max_tris) {
                int32_t v0 = s_sn_vid[i0], v1 = s_sn_vid[i1], v2 = s_sn_vid[i2], v3 = s_sn_vid[i3];
                accum_quad_ring(out_pos_xyz, v0, v1, max_sm);
                accum_quad_ring(out_pos_xyz, v1, v2, max_sm);
                accum_quad_ring(out_pos_xyz, v2, v3, max_sm);
                accum_quad_ring(out_pos_xyz, v3, v0, max_sm);
                if (neg0) {
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v1; out_tris[nt*3+2] = v2; nt++;
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v2; out_tris[nt*3+2] = v3; nt++;
                } else {
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v2; out_tris[nt*3+2] = v1; nt++;
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v3; out_tris[nt*3+2] = v2; nt++;
                }
            }
        }

        /* +Y edge: (ix,iy,iz) -> (ix,iy+1,iz) */
        if (ix > 0 && iz > 0 && neg0 != (s_sn_phi[c000 + n1] < 0.0f)) {
            int i0 = (iz - 1) * n_2 + iy * grid_n + (ix - 1);
            int i1 =  iz      * n_2 + iy * grid_n + (ix - 1);
            int i2 =  iz      * n_2 + iy * grid_n +  ix;
            int i3 = (iz - 1) * n_2 + iy * grid_n +  ix;
            if (s_sn_vgen[i0] == gen && s_sn_vgen[i1] == gen &&
                s_sn_vgen[i2] == gen && s_sn_vgen[i3] == gen && nt + 2 <= max_tris) {
                int32_t v0 = s_sn_vid[i0], v1 = s_sn_vid[i1], v2 = s_sn_vid[i2], v3 = s_sn_vid[i3];
                accum_quad_ring(out_pos_xyz, v0, v1, max_sm);
                accum_quad_ring(out_pos_xyz, v1, v2, max_sm);
                accum_quad_ring(out_pos_xyz, v2, v3, max_sm);
                accum_quad_ring(out_pos_xyz, v3, v0, max_sm);
                if (neg0) {
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v1; out_tris[nt*3+2] = v2; nt++;
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v2; out_tris[nt*3+2] = v3; nt++;
                } else {
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v2; out_tris[nt*3+2] = v1; nt++;
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v3; out_tris[nt*3+2] = v2; nt++;
                }
            }
        }

        /* +Z edge: (ix,iy,iz) -> (ix,iy,iz+1) */
        if (ix > 0 && iy > 0 && neg0 != (s_sn_phi[c000 + n1_2] < 0.0f)) {
            int i0 = iz * n_2 + (iy - 1) * grid_n + (ix - 1);
            int i1 = iz * n_2 + (iy - 1) * grid_n +  ix;
            int i2 = iz * n_2 +  iy      * grid_n +  ix;
            int i3 = iz * n_2 +  iy      * grid_n + (ix - 1);
            if (s_sn_vgen[i0] == gen && s_sn_vgen[i1] == gen &&
                s_sn_vgen[i2] == gen && s_sn_vgen[i3] == gen && nt + 2 <= max_tris) {
                int32_t v0 = s_sn_vid[i0], v1 = s_sn_vid[i1], v2 = s_sn_vid[i2], v3 = s_sn_vid[i3];
                accum_quad_ring(out_pos_xyz, v0, v1, max_sm);
                accum_quad_ring(out_pos_xyz, v1, v2, max_sm);
                accum_quad_ring(out_pos_xyz, v2, v3, max_sm);
                accum_quad_ring(out_pos_xyz, v3, v0, max_sm);
                if (neg0) {
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v1; out_tris[nt*3+2] = v2; nt++;
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v2; out_tris[nt*3+2] = v3; nt++;
                } else {
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v2; out_tris[nt*3+2] = v1; nt++;
                    out_tris[nt*3+0] = v0; out_tris[nt*3+1] = v3; out_tris[nt*3+2] = v2; nt++;
                }
            }
        }
    }

    /* Stage 6: Elastic Surface Nets relaxation + 4-wide exact analytic normal & Newton snap */
    for (int32_t v = 0; v < max_sm; ++v) {
        if (s_sn_deg[v] > 0) {
            float inv_d = 1.0f / (float)s_sn_deg[v];
            float ax = s_sn_smooth[v * 3 + 0] * inv_d;
            float ay = s_sn_smooth[v * 3 + 1] * inv_d;
            float az = s_sn_smooth[v * 3 + 2] * inv_d;
            out_pos_xyz[v * 3 + 0] = out_pos_xyz[v * 3 + 0] * 0.78f + ax * 0.22f;
            out_pos_xyz[v * 3 + 1] = out_pos_xyz[v * 3 + 1] * 0.78f + ay * 0.22f;
            out_pos_xyz[v * 3 + 2] = out_pos_xyz[v * 3 + 2] * 0.78f + az * 0.22f;
        }
    }

    const float eps = avg_step * 0.14f;
    const float max_snap = avg_step * 0.72f;
    for (int32_t v = 0; v < nv; v += 4) {
        float px[4] __attribute__((aligned(16))), py[4] __attribute__((aligned(16))),
              pz[4] __attribute__((aligned(16)));
        float px_e[4] __attribute__((aligned(16))), py_e[4] __attribute__((aligned(16))),
              pz_e[4] __attribute__((aligned(16)));
        float d0[4] __attribute__((aligned(16))), dx[4] __attribute__((aligned(16))),
              dy[4] __attribute__((aligned(16))), dz[4] __attribute__((aligned(16)));
        float mt[4];
        int rem = nv - v; if (rem > 4) rem = 4;

        for (int l = 0; l < 4; ++l) {
            int32_t vi = v + (l < rem ? l : rem - 1);
            px[l] = out_pos_xyz[vi * 3 + 0];
            py[l] = out_pos_xyz[vi * 3 + 1];
            pz[l] = out_pos_xyz[vi * 3 + 2];
            px_e[l] = px[l] + eps;
            py_e[l] = py[l] + eps;
            pz_e[l] = pz[l] + eps;
        }
        eval4_mesh_scene(px,   py,   pz,   np, node_count, fast_ee, d0);
        eval4_mesh_scene(px_e, py,   pz,   np, node_count, fast_ee, dx);
        eval4_mesh_scene(px,   py_e, pz,   np, node_count, fast_ee, dy);
        eval4_mesh_scene(px,   py,   pz_e, np, node_count, fast_ee, dz);

        for (int l = 0; l < 4; ++l) {
            float nx = dx[l] - d0[l], ny = dy[l] - d0[l], nz = dz[l] - d0[l];
            float il = fast_rsqrtf(nx*nx + ny*ny + nz*nz + 1.0e-12f);
            nx *= il; ny *= il; nz *= il;
            float corr = d0[l];
            if (corr > max_snap) corr = max_snap;
            else if (corr < -max_snap) corr = -max_snap;
            px[l] -= corr * nx;
            py[l] -= corr * ny;
            pz[l] -= corr * nz;
            if (l < rem) {
                int32_t vi = v + l;
                int32_t cell = s_sn_active_cells[vi];
                int cix = cell & 31, ciy = (cell >> 5) & 31, ciz = cell >> 10;
                if (px[l] < gx[cix]) px[l] = gx[cix]; else if (px[l] > gx[cix + 1]) px[l] = gx[cix + 1];
                if (py[l] < gy[ciy]) py[l] = gy[ciy]; else if (py[l] > gy[ciy + 1]) py[l] = gy[ciy + 1];
                if (pz[l] < gz[ciz]) pz[l] = gz[ciz]; else if (pz[l] > gz[ciz + 1]) pz[l] = gz[ciz + 1];
                out_pos_xyz[vi * 3 + 0] = px[l];
                out_pos_xyz[vi * 3 + 1] = py[l];
                out_pos_xyz[vi * 3 + 2] = pz[l];
                out_nrm_xyz[vi * 3 + 0] = nx;
                out_nrm_xyz[vi * 3 + 1] = ny;
                out_nrm_xyz[vi * 3 + 2] = nz;
            }
        }
        if (fast_ee >= 3 && fast_ee <= 5) {
            const float sx = np[1].pos[0], sy = np[1].pos[1], sz = np[1].pos[2];
            const float rcav = np[1].params[0], k2 = np[2].params[0];
            const float r_lo = rcav - 0.35f * k2, r_hi = rcav + 0.65f * k2;
            const float r_lo2 = r_lo > 0.0f ? (r_lo * r_lo) : 0.0f;
            const float inv_w2 = 1.0f / (r_hi * r_hi - r_lo2 + 1.0e-6f);
            const float m0 = np[0].mat_id, m1 = np[1].mat_id;
            for (int l = 0; l < rem; ++l) {
                float dxm = px[l] - sx, dym = py[l] - sy, dzm = pz[l] - sz;
                float rs2 = dxm*dxm + dym*dym + dzm*dzm;
                float t = (rs2 - r_lo2) * inv_w2;
                if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
                out_mat[v + l] = m1 + (m0 - m1) * t;
            }
        } else {
            eval_mat4_mesh_scene(px, py, pz, np, node_count, fast_ee, mt);
            for (int l = 0; l < rem; ++l) out_mat[v + l] = mt[l];
        }
    }

    *out_nv = nv;
    *out_nt = nt;
}
