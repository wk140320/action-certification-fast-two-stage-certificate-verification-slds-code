#ifndef R252_ENGINE_H
#define R252_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define R252_MAX_K 8
#define R252_MAX_A 8
#define R252_MAX_T 64
#define R252_MAX_CELLS_STEP 512

#define R252_OK 0
#define R252_ERR_INVALID_INPUT -1
#define R252_ERR_DOMAIN -2
#define R252_ERR_MEM -3
#define R252_ERR_MPFR_FLAG -4
#define R252_ERR_INVERTED_INTERVAL -5
#define R252_ERR_SIMPLEX -6
#define R252_ERR_NOT_CERTIFIED -7

/* DP feature bitflags */
#define R252_DP_CONVEX_SOFTMAX (1 << 0)
#define R252_DP_SIGNED_SENS    (1 << 1)
#define R252_DP_AFFINE_CELL    (1 << 2)
#define R252_DP_CONTRIB_MAP    (1 << 3)

/* Independent verifier special-function modes */
#define R252_VER_PURE_MPFR     0  /* 100% native GNU mpfr_erfc & mpfr_exp at prec bits */
#define R252_VER_PROVEN_KNOT_Q 1  /* 44-digit MPFR-built Knot-Taylor Q table + rigorous 5th-deriv Lagrange rem + CF/Mills */

typedef struct {
    int K;
    int has_markov_memory;
    double mu0;
    double var0;
    double a[R252_MAX_K];
    double c[R252_MAX_K];
    double q[R252_MAX_K];
    double r[R252_MAX_K];
    double C_obs[R252_MAX_K];
    double d_obs[R252_MAX_K];
    double p_z0[R252_MAX_K];
    double kappa[R252_MAX_K * R252_MAX_K];
    double b_gate[R252_MAX_K * R252_MAX_K];
} R252Model1D;

typedef struct {
    int K;
    int num_actions;
    double loss[R252_MAX_A * R252_MAX_K];
} R252RiskSpec;

typedef struct {
    int status;
    int decision;
    int certified;
    int target_action; /* -1 for all pairs; >=0 verifies only (target_action, b) */
    int mpfr_prec;
    int verifier_mode;
    double H_lo[R252_MAX_A * R252_MAX_A];
    double H_hi[R252_MAX_A * R252_MAX_A];
    double DH_lo[R252_MAX_A * R252_MAX_A];
    double DH_hi[R252_MAX_A * R252_MAX_A];
    double c1_lo[R252_MAX_A * R252_MAX_A];
    double c1_hi[R252_MAX_A * R252_MAX_A];
    double c2_lo[R252_MAX_A * R252_MAX_A];
    double c2_hi[R252_MAX_A * R252_MAX_A];
    double c3_lo[R252_MAX_A * R252_MAX_A];
    double c3_hi[R252_MAX_A * R252_MAX_A];
    double R_lo[R252_MAX_A * R252_MAX_A];
    double R_hi[R252_MAX_A * R252_MAX_A];
    double H_raw_lo[R252_MAX_A * R252_MAX_A];
    double H_raw_hi[R252_MAX_A * R252_MAX_A];
    /* Backward dual sensitivity & wrapping-excess diagnostics per (t, m) */
    double step_wrap_excess[R252_MAX_T];
    double step_mode_wrap_excess[R252_MAX_T * R252_MAX_K];
    double step_osc_contrib[R252_MAX_T];
    long long simplex_checks;
    long long tail_checks;
    long long erfc_calls;
    long long exp_calls;
    double wall_ms;
} R252DPResult;

typedef struct {
    double s_a;
    double s_b;
    double alpha_step;
    int use_affine;
    uint64_t aff_step_mask;       /* Bit t = 1 if step t uses affine (Vc,Vb,Ve); 0 defaults to all-steps if use_affine!=0 */
    uint32_t aff_mode_mask;       /* Bit m = 1 if mode m uses affine moments; 0 defaults to all-modes if use_affine!=0 */
    int target_action;
    const int *n_cells_step;      /* [T] */
    const double *partitions_u;   /* sum_t n_cells_step[t] */
    const double *partitions_v;   /* sum_t n_cells_step[t] */
} R252SegmentSpec;

typedef struct {
    double s;
    int expected_decision;
    int use_affine;
    uint64_t aff_step_mask;
    uint32_t aff_mode_mask;
    const int *n_cells_step;      /* [T] */
    const double *partitions_u;   /* sum_t n_cells_step[t] */
    const double *partitions_v;   /* sum_t n_cells_step[t] */
} R252WitnessSpec;

typedef struct {
    int verified;
    int status;
    int cert_type;     /* 1 = CERTIFIED_CONSTANT, 2 = INCONSISTENT */
    int decision;      /* verified decision if cert_type == 1, else -1 */
    int dec_w1;        /* witness 1 decision if cert_type == 2 */
    int dec_w2;        /* witness 2 decision if cert_type == 2 */
    int verifier_mode;
    int mpfr_prec;
    int enable_cross_seg_reuse;
    int n_segments_checked;
    int failed_index;
    char reason[256];
    double worst_H_lo;
    double worst_H_hi;
    long long simplex_checks;
    long long tail_checks;
    long long erfc_calls;
    long long exp_calls;
    long long cache_step_hits;
    long long cache_ep_hits;
    long long aff_steps_evaluated;
    long long noaff_steps_evaluated;
    double verify_ms;
} R252VerifyReport;

/* Fast untrusted f64 search engine with step/mode selective affine & backward dual error contributions */
int r252_f64_dp_solve(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_val,
    int target_action,
    int dp_flags,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    double *out_cell_contrib, /* nullable; size sum_t n_cells_step[t] */
    double *out_step_contrib, /* nullable; size T */
    R252DPResult *out_res
);

int r252_f64_dp_taylor_param(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_a,
    double s_b,
    double alpha_step,
    int target_action,
    int dp_flags,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    double *out_cell_contrib, /* nullable; size sum_t n_cells_step[t] */
    double *out_step_contrib, /* nullable; size T */
    R252DPResult *out_res
);

int r252_f64_dp_box(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_a,
    double s_b,
    int target_action,
    int dp_flags,
    double *out_cell_contrib,
    double *out_step_contrib,
    R252DPResult *out_res
);

int r252_gaussian_moment_ranges(
    const R252Model1D *model,
    const double *y_seq,
    int T,
    double s_min,
    double s_max,
    double n_sigma,
    double *out_step_lo,
    double *out_step_hi
);

/* Clean-room independent MPFR trusted verifier with Route 1 (aff_step_mask / aff_mode_mask) and Route 2 (cross-segment reuse) */
int r252_verify_point_dp(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_val,
    int target_action,
    int use_affine,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    int verifier_mode,
    int mpfr_prec,
    R252DPResult *out_res
);

int r252_verify_segment_taylor(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_a,
    double s_b,
    double alpha_step,
    int target_action,
    int use_affine,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    int verifier_mode,
    int mpfr_prec,
    R252DPResult *out_res
);

int r252_verify_constant_certificate(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    double s_min,
    double s_max,
    int target_decision,
    const R252SegmentSpec *segments,
    int n_segments,
    int verifier_mode,
    int mpfr_prec,
    int enable_cross_seg_reuse,
    R252VerifyReport *out_rep
);

int r252_verify_witness_certificate(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    double s_min,
    double s_max,
    const R252WitnessSpec *w1,
    const R252WitnessSpec *w2,
    int verifier_mode,
    int mpfr_prec,
    R252VerifyReport *out_rep
);

/* R256 Joint 2D (s, delta) extensions: delta in [delta_a, delta_b] shifts y_t^{eff} = y_t - delta */
typedef struct {
    double s_a;
    double s_b;
    double delta_a;
    double delta_b;
    double alpha_step;
    int use_affine;
    uint64_t aff_step_mask;
    uint32_t aff_mode_mask;
    int target_action;
    const int *n_cells_step;
    const double *partitions_u;
    const double *partitions_v;
} R256SegmentSpec2D;

typedef struct {
    double s;
    double delta;
    int expected_decision;
    int use_affine;
    uint64_t aff_step_mask;
    uint32_t aff_mode_mask;
    const int *n_cells_step;
    const double *partitions_u;
    const double *partitions_v;
} R256WitnessSpec2D;

int r256_f64_dp_solve_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_val,
    double delta_a,
    double delta_b,
    int target_action,
    int dp_flags,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    double *out_cell_contrib,
    double *out_step_contrib,
    R252DPResult *out_res
);

int r256_f64_dp_taylor_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_a,
    double s_b,
    double delta_a,
    double delta_b,
    double alpha_step,
    int target_action,
    int dp_flags,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    double *out_cell_contrib,
    double *out_step_contrib,
    R252DPResult *out_res
);

int r256_f64_dp_box_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_a,
    double s_b,
    double delta_a,
    double delta_b,
    int target_action,
    int dp_flags,
    double *out_cell_contrib,
    double *out_step_contrib,
    R252DPResult *out_res
);

int r256_verify_point_dp_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_val,
    double delta_a,
    double delta_b,
    int target_action,
    int use_affine,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    int verifier_mode,
    int mpfr_prec,
    R252DPResult *out_res
);

int r256_verify_segment_taylor_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    const int *n_cells_step,
    const double *partitions_u,
    const double *partitions_v,
    double s_a,
    double s_b,
    double delta_a,
    double delta_b,
    double alpha_step,
    int target_action,
    int use_affine,
    uint64_t aff_step_mask,
    uint32_t aff_mode_mask,
    int verifier_mode,
    int mpfr_prec,
    R252DPResult *out_res
);

int r256_verify_constant_certificate_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    double s_min,
    double s_max,
    double delta_min,
    double delta_max,
    int target_decision,
    const R256SegmentSpec2D *segments,
    int n_segments,
    int verifier_mode,
    int mpfr_prec,
    int enable_cross_seg_reuse,
    R252VerifyReport *out_rep
);

int r256_verify_witness_certificate_2d(
    const R252Model1D *model,
    const R252RiskSpec *risk,
    const double *y_seq,
    int T,
    double s_min,
    double s_max,
    double delta_min,
    double delta_max,
    const R256WitnessSpec2D *w1,
    const R256WitnessSpec2D *w2,
    int verifier_mode,
    int mpfr_prec,
    R252VerifyReport *out_rep
);

#ifdef __cplusplus
}
#endif

#endif /* R252_ENGINE_H */
