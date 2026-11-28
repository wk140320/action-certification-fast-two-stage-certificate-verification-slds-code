#ifndef R262_MULTIDIM_VERIFIER_H
#define R262_MULTIDIM_VERIFIER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define R262_MAX_K 4
#define R262_MAX_A 4
#define R262_MAX_T 32
#define R262_MAX_N1 64
#define R262_MAX_N2 64
#define R262_MAX_CELLS_2D 512

#define R262_OK 0
#define R262_ERR_INVALID_INPUT -1
#define R262_ERR_MEM -3
#define R262_ERR_SIMPLEX -6
#define R262_NEED_MPFR_FALLBACK 101

#define R262_MODE_MPFR128 1
#define R262_MODE_M1_DIRF64 3

typedef struct {
    int K;
    int has_markov_memory;
    /* Initial 2D Gaussian N(mu0, Sig0) */
    double mu0[2];
    double Sig0[4]; /* row-major 2x2 */
    /* Per-mode 2D dynamics: x_t = A_m x_{t-1} + c_m + N(0, Q_m) */
    double A[R262_MAX_K * 4];
    double c[R262_MAX_K * 2];
    double Q[R262_MAX_K * 4];
    /* Per-mode 2D observation: y_t = C_m x_t + d_m + delta + N(0, s * R_m) */
    double C[R262_MAX_K * 4];
    double d[R262_MAX_K * 2];
    double R[R262_MAX_K * 4];
    double p_z0[R262_MAX_K];
    /* 2D state-dependent softmax gate: kappa1*x1 + kappa2*x2 + b */
    double kappa1[R262_MAX_K * R262_MAX_K];
    double kappa2[R262_MAX_K * R262_MAX_K];
    double b_gate[R262_MAX_K * R262_MAX_K];
    /* Optional Rao-Blackwellized auxiliary subspace per-step mode likelihood bounds */
    int has_aux_rb;
    double aux_w_lo[R262_MAX_T * R262_MAX_K];
    double aux_w_hi[R262_MAX_T * R262_MAX_K];
} R262Model2D;

typedef struct {
    int K;
    int num_actions;
    double loss[R262_MAX_A * R262_MAX_K];
} R262RiskSpec;

typedef struct {
    int status;
    int decision;
    int certified;
    int target_action;
    int mode_used;
    int used_fallback;
    double H_lo[R262_MAX_A * R262_MAX_A];
    double H_hi[R262_MAX_A * R262_MAX_A];
    long long simplex_checks;
    double wall_ms;
    double stage1_ms;
    double fallback_ms;
} R262Result2D;

/* Verify a 2D-state SLDS on parameter box [s_a, s_b] x [d1_a, d1_b] x [d2_a, d2_b].
   y_seq has length 2*T (interleaved [y_{0,0}, y_{0,1}, y_{1,0}, y_{1,1}, ...]).
   Per-step 2D tensor grid: n1[t] slabs on axis 1 (u1/v1) x n2[t] slabs on axis 2 (u2/v2). */
int r262_verify_box_2d_state(
    const R262Model2D *model,
    const R262RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n1_step,
    const double *u1_all,
    const double *v1_all,
    const int *n2_step,
    const double *u2_all,
    const double *v2_all,
    double s_a, double s_b,
    double d1_a, double d1_b,
    double d2_a, double d2_b,
    int target_action,
    int verifier_mode,
    R262Result2D *out_res
);

void r262_warmup_tables(void);
int r262_fenv_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* R262_MULTIDIM_VERIFIER_H */
