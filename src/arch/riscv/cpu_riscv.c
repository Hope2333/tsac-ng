/*
 * cpu_riscv.c — RISC-V Vector Extension (RVV) SIMD acceleration for TSAC.
 *
 * RISC-V baseline: RV64GC (IMAFDC) + Linux ABI
 * Optional: V (Vector Extension) 1.0+ for SIMD via C intrinsics
 *
 * RVV C intrinsics API: v0.12+/v1.0 (__riscv_v* prefix)
 * Compile with: -march=rv64gcv (for RVV support)
 */

#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/auxv.h>

#ifdef __riscv

/* Detect RISC-V RVV via Linux AT_HWCAP ('V' extension bit) */
int riscv_has_rvv = 0;

int cpu_arch_init(void) {
    unsigned long hwcap = getauxval(AT_HWCAP);
    riscv_has_rvv = (hwcap & (1UL << ('v' - 'a'))) ? 1 : 0;
    return 0; /* RISC-V baseline always works (scalar) */
}

const char *cpu_arch_name(void) {
    if (riscv_has_rvv) return "RISC-V RVV";
    return "RISC-V scalar";
}

/* Get RVV detection result for external dispatch */
int riscv_rvv_available(void) {
    return riscv_has_rvv;
}

/* ================================================================ */
/*  Scalar fallback implementations (for non-RVV or as fallback)      */
/* ================================================================ */

static void conv1d_scalar(float *o, const float *x, const float *w, const float *b,
                          int T, int K, int Ci, int Co) {
    int P = K/2;
    for (int oc = 0; oc < Co; oc++)
        for (int oi = 0; oi < T; oi++) {
            float s = b ? b[oc] : 0;
            for (int ic = 0; ic < Ci; ic++)
                for (int j = 0; j < K; j++) {
                    int ii = oi + j - P;
                    if (ii >= 0 && ii < T)
                        s += x[ic*T+ii] * w[oc*Ci*K + ic*K + j];
                }
            o[oc*T+oi] = s;
        }
}

static void snake_scalar(float *o, const float *x, const float *a, int n, int C) {
    for (int i = 0; i < n; i++) {
        float v = x[i], al = a[i%C];
        if (al < 1e-6f) al = 1e-6f;
        float sa = sinf(al*v);
        o[i] = v + sa*sa/al;
    }
}

static void add_scalar(float *o, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) {
        o[i] = a[i] + b[i];
    }
}

/* ================================================================ */
/*  RVV SIMD implementations using C intrinsics (v0.12+/v1.0)         */
/* ================================================================ */

#ifdef __riscv_v
#include <riscv_vector.h>

/*
 * Conv1D with RVV vectorization
 * Performs 1D convolution with vectorized inner loops
 */
void conv1d_rvv(float *o, const float *x, const float *w, const float *b,
                int T, int K, int Ci, int Co) {
    int P = K/2;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    ptrdiff_t x_stride = (ptrdiff_t)T * (ptrdiff_t)sizeof(float);
    ptrdiff_t w_stride = (ptrdiff_t)K * (ptrdiff_t)sizeof(float);

    for (int oc = 0; oc < Co; oc++) {
        float bias = b ? b[oc] : 0.0f;
        vfloat32m1_t vbias = __riscv_vfmv_s_f_f32m1(bias, 1);
        for (int oi = 0; oi < T; oi++) {
            vfloat32m1_t sum = vzero;

            for (int ic = 0; ic < Ci; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(Ci - ic));

                for (int j = 0; j < K; j++) {
                    int ii = oi + j - P;
                    if (ii >= 0 && ii < T) {
                        vfloat32m1_t xv = __riscv_vlse32_v_f32m1(&x[ic*T + ii], x_stride, vl);
                        vfloat32m1_t wv = __riscv_vlse32_v_f32m1(&w[oc*Ci*K + ic*K + j], w_stride, vl);
                        sum = __riscv_vfmacc_vv_f32m1_tu(sum, xv, wv, vl);
                    }
                }
                ic += (int)vl;
            }

            /* Horizontal reduction across all accumulated lanes plus scalar bias */
            size_t red_vl = __riscv_vsetvl_e32m1(Ci > 0 ? (size_t)Ci : 0);
            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(sum, vbias, red_vl);
            o[oc*T+oi] = __riscv_vfmv_f_s_f32m1_f32(red);
        }
    }
}

/*
 * Snake activation with RVV vectorization
 * Note: sinf has no RVV intrinsic, so we use a scalar loop for that part
 */
void snake_rvv(float *o, const float *x, const float *a, int n, int C) {
    float alpha_buf[64];
    float sin_buf[64]; /* Buffer for scalar sinf computation */

    for (int i = 0; i < n; ) {
        size_t rem = (size_t)(n - i);
        size_t vl = __riscv_vsetvl_e32m1(rem > 64 ? 64 : rem);

        /* Load input and alpha values */
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);

        /* Build alpha vector (alpha values repeat every C elements) */
        for (size_t k = 0; k < vl; k++) {
            alpha_buf[k] = a[(i + (int)k) % C];
        }
        vfloat32m1_t va = __riscv_vle32_v_f32m1(alpha_buf, vl);

        /* Clamp alpha to minimum value */
        va = __riscv_vfmax_vf_f32m1(va, 1e-6f, vl);

        /* Compute alpha * x */
        vfloat32m1_t av = __riscv_vfmul_vv_f32m1(va, vx, vl);

        /* sinf has no RVV intrinsic — compute sin(alpha * x)^2 in scalar */
        __riscv_vse32_v_f32m1(sin_buf, av, vl);
        for (size_t k = 0; k < vl; k++) {
            float s = sinf(sin_buf[k]);
            sin_buf[k] = s * s;
        }

        vfloat32m1_t vsin2 = __riscv_vle32_v_f32m1(sin_buf, vl);
        vfloat32m1_t res = __riscv_vfadd_vv_f32m1(
            vx, __riscv_vfdiv_vv_f32m1(vsin2, va, vl), vl);
        __riscv_vse32_v_f32m1(o + i, res, vl);
        i += (int)vl;
    }
}

/*
 * Element-wise addition with RVV vectorization
 */
void add_rvv(float *o, const float *a, const float *b, int n) {
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t av = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t bv = __riscv_vle32_v_f32m1(b + i, vl);
        vfloat32m1_t res = __riscv_vfadd_vv_f32m1(av, bv, vl);

        __riscv_vse32_v_f32m1(o + i, res, vl);
        i += (int)vl;
    }
}

#else /* __riscv_v not defined */

/* RVV not available at compile time - use scalar fallbacks */
void conv1d_rvv(float *o, const float *x, const float *w, const float *b,
                int T, int K, int Ci, int Co) {
    conv1d_scalar(o, x, w, b, T, K, Ci, Co);
}

void snake_rvv(float *o, const float *x, const float *a, int n, int C) {
    snake_scalar(o, x, a, n, C);
}

void add_rvv(float *o, const float *a, const float *b, int n) {
    add_scalar(o, a, b, n);
}

#endif /* __riscv_v */

/* ================================================================ */
/*  Exported functions (runtime dispatchable)                         */
/* ================================================================ */

void conv1d_riscv(float *o, const float *x, const float *w, const float *b,
                  int T, int K, int Ci, int Co) {
#ifdef __riscv_v
    if (riscv_has_rvv) {
        conv1d_rvv(o, x, w, b, T, K, Ci, Co);
        return;
    }
#endif
    conv1d_scalar(o, x, w, b, T, K, Ci, Co);
}

void snake_riscv(float *o, const float *x, const float *a, int n, int C) {
#ifdef __riscv_v
    if (riscv_has_rvv) {
        snake_rvv(o, x, a, n, C);
        return;
    }
#endif
    snake_scalar(o, x, a, n, C);
}

void add_riscv(float *o, const float *a, const float *b, int n) {
#ifdef __riscv_v
    if (riscv_has_rvv) {
        add_rvv(o, a, b, n);
        return;
    }
#endif
    add_scalar(o, a, b, n);
}

#else /* not __riscv - stub implementations */

int cpu_arch_init(void) { return -1; }
const char *cpu_arch_name(void) { return "not RISC-V"; }
int riscv_rvv_available(void) { return 0; }

void conv1d_riscv(float *o, const float *x, const float *w, const float *b,
                  int T, int K, int Ci, int Co) {
    (void)o; (void)x; (void)w; (void)b; (void)T; (void)K; (void)Ci; (void)Co;
}

void snake_riscv(float *o, const float *x, const float *a, int n, int C) {
    (void)o; (void)x; (void)a; (void)n; (void)C;
}

void add_riscv(float *o, const float *a, const float *b, int n) {
    (void)o; (void)a; (void)b; (void)n;
}

void conv1d_rvv(float *o, const float *x, const float *w, const float *b,
                int T, int K, int Ci, int Co) {
    (void)o; (void)x; (void)w; (void)b; (void)T; (void)K; (void)Ci; (void)Co;
}

void snake_rvv(float *o, const float *x, const float *a, int n, int C) {
    (void)o; (void)x; (void)a; (void)n; (void)C;
}

void add_rvv(float *o, const float *a, const float *b, int n) {
    (void)o; (void)a; (void)b; (void)n;
}

#endif /* __riscv */
