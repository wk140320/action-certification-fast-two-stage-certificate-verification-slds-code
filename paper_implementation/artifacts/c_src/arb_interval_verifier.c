#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
#include "filter_engine.h"
#include <float.h>
#include <math.h>
#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arf.h>
#include <flint/arb.h>
#include <flint/arb_hypgeom.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * R266 Clean-Room Multi-Sensor Conditionally-Independent Auxiliary Emission Fusion
 * ----------------------------------------------------------------------------
 * Model: 1D continuous dynamical core x_t in R^1 + (d_aux)-dim auxiliary sensor
 * emissions y_t^(aux) | (z_t = m, s) ~ prod_{j=1}^{d_aux} N(mu_{m,j}, s * r_{m,j})
 * conditionally independent given discrete mode z_t and scale s in [s_a, s_b].
 *
 * ZERO Python floating-point preprocessing. ZERO libm calls in Stage-1.
 * Both MPFR-128 (miv_compute_aux_step_weights) and Stage-1 Fiv (fiv_compute_aux_step_weights)
 * compute rigorous outward-rounded unimodal bounds over s in [s_a, s_b] DIRECTLY
 * from raw sensor arrays (y_aux, mu_aux, r_aux) and normalize step t by an exact
 * common power-of-2 factor 2^shift across all modes m (bit-exact, preserving sign H_ab).
 * ============================================================================ */
#define R266_MAX_AUX_D 16
static _Thread_local int    g_aux_enabled = 0;
static _Thread_local int    g_aux_invalid = 0;
static _Thread_local int    g_aux_T = 0;
static _Thread_local int    g_aux_K = 0;
static _Thread_local int    g_aux_d = 0;
static _Thread_local double g_aux_y[R252_MAX_T * R266_MAX_AUX_D];
static _Thread_local double g_aux_mu[R252_MAX_K * R266_MAX_AUX_D];
static _Thread_local double g_aux_r[R252_MAX_K * R266_MAX_AUX_D];
static _Thread_local int    g_aux_cur_t = 0;
static _Thread_local int    g_aux_step_shift[R252_MAX_T];
static _Thread_local int    g_aux_has_fp = 0;
static _Thread_local uint64_t g_aux_fp = 0ULL;

static uint64_t r267_fnv1a_model_y(const R252Model1D *m, const double *y_seq, int T) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = (const uint8_t *)m;
    for (size_t i = 0; i < sizeof(R252Model1D); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    if (y_seq && T > 0) {
        const uint8_t *py = (const uint8_t *)y_seq;
        for (size_t i = 0; i < (size_t)T * sizeof(double); ++i) { h ^= py[i]; h *= 1099511628211ULL; }
    }
    return h;
}

void r267_clear_aux(void) {
    g_aux_enabled = 0;
    g_aux_invalid = 0;
    g_aux_T = 0; g_aux_K = 0; g_aux_d = 0;
    g_aux_has_fp = 0; g_aux_fp = 0ULL;
}

/* Fail-closed API: returns R252_OK on valid config/clear, R252_ERR_INVALID_INPUT on invalid config
   and arms sticky g_aux_invalid=1 so subsequent verifier calls fail-closed until explicitly cleared. */
int r267_set_aux_raw(
    int enabled, int T, int K, int d_aux,
    const double *y_aux, const double *mu_aux, const double *r_aux
) {
    g_aux_enabled = 0;
    g_aux_T = 0; g_aux_K = 0; g_aux_d = 0;
    if (!enabled) {
        g_aux_invalid = 0;
        g_aux_has_fp = 0; g_aux_fp = 0ULL;
        return R252_OK;
    }
    g_aux_invalid = 1;
    if (!y_aux || !mu_aux || !r_aux) return R252_ERR_INVALID_INPUT;
    if (T < 1 || T > R252_MAX_T || K < 2 || K > R252_MAX_K || d_aux < 1 || d_aux > R266_MAX_AUX_D) return R252_ERR_INVALID_INPUT;
    for (int t = 0; t < T * d_aux; ++t) {
        if (!isfinite(y_aux[t])) return R252_ERR_INVALID_INPUT;
        g_aux_y[t] = y_aux[t];
    }
    for (int i = 0; i < K * d_aux; ++i) {
        if (!isfinite(mu_aux[i]) || !isfinite(r_aux[i]) || r_aux[i] <= 0.0) return R252_ERR_INVALID_INPUT;
        g_aux_mu[i] = mu_aux[i];
        g_aux_r[i]  = r_aux[i];
    }
    g_aux_T = T; g_aux_K = K; g_aux_d = d_aux;
    g_aux_has_fp = 0; g_aux_fp = 0ULL;
    g_aux_enabled = 1;
    g_aux_invalid = 0;
    return R252_OK;
}

int r267_set_aux_bound(
    int enabled, const R252Model1D *model, const double *y_seq,
    int T, int K, int d_aux,
    const double *y_aux, const double *mu_aux, const double *r_aux
) {
    if (!enabled) { r267_clear_aux(); return R252_OK; }
    if (!model || !y_seq) { r267_clear_aux(); g_aux_invalid = 1; return R252_ERR_INVALID_INPUT; }
    int rc = r267_set_aux_raw(1, T, K, d_aux, y_aux, mu_aux, r_aux);
    if (rc == R252_OK) {
        g_aux_fp = r267_fnv1a_model_y(model, y_seq, T);
        g_aux_has_fp = 1;
    }
    return rc;
}
/* Backward-compatible symbol alias forwarding to fail-closed r267_set_aux_raw */
int r266_set_aux_raw(int enabled, int T, int K, int d_aux, const double *y_aux, const double *mu_aux, const double *r_aux) {
    return r267_set_aux_raw(enabled, T, K, d_aux, y_aux, mu_aux, r_aux);
}


/* ============================================================================
 * R252 Standalone Clean-Room Trusted Verifier (Pure GNU MPFR Directed Rounding)
 * Zero unproven special-function approximations. Zero shared search logic.
 * Supports:
 *   Mode 0 (R252_VER_PURE_MPFR):    100% native GNU mpfr_erfc & mpfr_exp
 *   Mode 1 (R252_VER_PROVEN_KNOT_Q): MPFR-256 Knot-Taylor Q table (exact binary step 1/256)
 *                                    + proven 5th-deriv Lagrange rem + alternating CF + Mills
 * ============================================================================ */

typedef struct {
    mpfr_t lo;
    mpfr_t hi;
} Miv;

static double v_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1000.0 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

static void miv_init(Miv *x, mpfr_prec_t prec) {
    mpfr_init2(x->lo, prec);
    mpfr_init2(x->hi, prec);
    mpfr_set_zero(x->lo, 1);
    mpfr_set_zero(x->hi, 1);
}

static void miv_clear(Miv *x) {
    mpfr_clear(x->lo);
    mpfr_clear(x->hi);
}

static void miv_set(Miv *dst, const Miv *src) {
    mpfr_set(dst->lo, src->lo, MPFR_RNDD);
    mpfr_set(dst->hi, src->hi, MPFR_RNDU);
}

static void miv_set_d(Miv *dst, double lo, double hi) {
    mpfr_set_d(dst->lo, lo, MPFR_RNDD);
    mpfr_set_d(dst->hi, hi, MPFR_RNDU);
}

static void miv_set_pt_d(Miv *dst, double v) {
    mpfr_set_d(dst->lo, v, MPFR_RNDD);
    mpfr_set_d(dst->hi, v, MPFR_RNDU);
}

typedef struct {
    int initialized;
    mpfr_prec_t prec;
    mpfr_t tmp1, tmp2, mn, mx, tlo, thi, zero, one, half, mz, ks_sl, ks_acc;
    Miv md_b, e_arg;
    Miv q_xk, q_h, q_h2, q_h3, q_h4, q_t1, q_t2, q_t3, q_t4, q_poly;
    Miv q_xiv, q_x2, q_nh, q_ex, q_phi, q_denom, q_hi, q_rl, q_px, q_cf, q_nc, q_one, q_riv, q_miv;
    Miv qi_hi, qi_lo, cp_qp, ci_cl, ci_ch;
    Miv pdf_diff, pdf_d2, pdf_twov, pdf_ratio, pdf_arg, pdf_ex, pdf_pv, pdf_den, pdf_last_var;
    int pdf_var_valid;
    Miv ks_lam, ks_diff, ks_term;
} VScratch;

static _Thread_local VScratch g_vs = {0};

static VScratch *get_vscratch(mpfr_prec_t prec) {
    if (!g_vs.initialized || g_vs.prec != prec) {
        if (g_vs.initialized) {
            mpfr_clears(g_vs.tmp1, g_vs.tmp2, g_vs.mn, g_vs.mx, g_vs.tlo, g_vs.thi,
                        g_vs.zero, g_vs.one, g_vs.half, g_vs.mz, g_vs.ks_sl, g_vs.ks_acc, (mpfr_ptr)0);
            miv_clear(&g_vs.md_b); miv_clear(&g_vs.e_arg);
            miv_clear(&g_vs.q_xk); miv_clear(&g_vs.q_h); miv_clear(&g_vs.q_h2); miv_clear(&g_vs.q_h3); miv_clear(&g_vs.q_h4);
            miv_clear(&g_vs.q_t1); miv_clear(&g_vs.q_t2); miv_clear(&g_vs.q_t3); miv_clear(&g_vs.q_t4); miv_clear(&g_vs.q_poly);
            miv_clear(&g_vs.q_xiv); miv_clear(&g_vs.q_x2); miv_clear(&g_vs.q_nh); miv_clear(&g_vs.q_ex); miv_clear(&g_vs.q_phi);
            miv_clear(&g_vs.q_denom); miv_clear(&g_vs.q_hi); miv_clear(&g_vs.q_rl); miv_clear(&g_vs.q_px); miv_clear(&g_vs.q_cf);
            miv_clear(&g_vs.q_nc); miv_clear(&g_vs.q_one); miv_clear(&g_vs.q_riv); miv_clear(&g_vs.q_miv);
            miv_clear(&g_vs.qi_hi); miv_clear(&g_vs.qi_lo); miv_clear(&g_vs.cp_qp); miv_clear(&g_vs.ci_cl); miv_clear(&g_vs.ci_ch);
            miv_clear(&g_vs.pdf_diff); miv_clear(&g_vs.pdf_d2); miv_clear(&g_vs.pdf_twov); miv_clear(&g_vs.pdf_ratio);
            miv_clear(&g_vs.pdf_arg); miv_clear(&g_vs.pdf_ex); miv_clear(&g_vs.pdf_pv); miv_clear(&g_vs.pdf_den);
            miv_clear(&g_vs.pdf_last_var);
            miv_clear(&g_vs.ks_lam); miv_clear(&g_vs.ks_diff); miv_clear(&g_vs.ks_term);
        }
        mpfr_inits2(prec, g_vs.tmp1, g_vs.tmp2, g_vs.mn, g_vs.mx, g_vs.tlo, g_vs.thi,
                    g_vs.zero, g_vs.one, g_vs.half, g_vs.mz, g_vs.ks_sl, g_vs.ks_acc, (mpfr_ptr)0);
        mpfr_set_zero(g_vs.zero, 1);
        mpfr_set_d(g_vs.one, 1.0, MPFR_RNDN);
        mpfr_set_d(g_vs.half, 0.5, MPFR_RNDN);
        miv_init(&g_vs.md_b, prec); miv_init(&g_vs.e_arg, prec);
        miv_init(&g_vs.q_xk, prec); miv_init(&g_vs.q_h, prec); miv_init(&g_vs.q_h2, prec); miv_init(&g_vs.q_h3, prec); miv_init(&g_vs.q_h4, prec);
        miv_init(&g_vs.q_t1, prec); miv_init(&g_vs.q_t2, prec); miv_init(&g_vs.q_t3, prec); miv_init(&g_vs.q_t4, prec); miv_init(&g_vs.q_poly, prec);
        miv_init(&g_vs.q_xiv, prec); miv_init(&g_vs.q_x2, prec); miv_init(&g_vs.q_nh, prec); miv_init(&g_vs.q_ex, prec); miv_init(&g_vs.q_phi, prec);
        miv_init(&g_vs.q_denom, prec); miv_init(&g_vs.q_hi, prec); miv_init(&g_vs.q_rl, prec); miv_init(&g_vs.q_px, prec); miv_init(&g_vs.q_cf, prec);
        miv_init(&g_vs.q_nc, prec); miv_init(&g_vs.q_one, prec); miv_init(&g_vs.q_riv, prec); miv_init(&g_vs.q_miv, prec);
        miv_set_pt_d(&g_vs.q_one, 1.0);
        miv_init(&g_vs.qi_hi, prec); miv_init(&g_vs.qi_lo, prec); miv_init(&g_vs.cp_qp, prec); miv_init(&g_vs.ci_cl, prec); miv_init(&g_vs.ci_ch, prec);
        miv_init(&g_vs.pdf_diff, prec); miv_init(&g_vs.pdf_d2, prec); miv_init(&g_vs.pdf_twov, prec); miv_init(&g_vs.pdf_ratio, prec);
        miv_init(&g_vs.pdf_arg, prec); miv_init(&g_vs.pdf_ex, prec); miv_init(&g_vs.pdf_pv, prec); miv_init(&g_vs.pdf_den, prec);
        miv_init(&g_vs.pdf_last_var, prec); g_vs.pdf_var_valid = 0;
        miv_init(&g_vs.ks_lam, prec); miv_init(&g_vs.ks_diff, prec); miv_init(&g_vs.ks_term, prec);
        g_vs.prec = prec;
        g_vs.initialized = 1;
    }
    return &g_vs;
}

static void miv_neg(Miv *z, const Miv *a) {
    if (z == a) {
        VScratch *vs = get_vscratch(mpfr_get_prec(a->lo));
        mpfr_neg(vs->tmp1, a->hi, MPFR_RNDD);
        mpfr_neg(z->hi, a->lo, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
    } else {
        mpfr_neg(z->lo, a->hi, MPFR_RNDD);
        mpfr_neg(z->hi, a->lo, MPFR_RNDU);
    }
}

/* ============================================================================
 * FLINT 3.6.0 / Arb-128 Ball-Arithmetic Primitives
 * Every interval endpoint operation is executed via FLINT's certified ball
 * arithmetic (arb_add, arb_sub, arb_mul, arb_div, arb_sqr, arb_sqrtpos,
 * arb_exp, arb_hypgeom_erfc) at precision prec = 128 bits, with certified
 * lower/upper bounds extracted via arb_get_lbound_arf / arb_get_ubound_arf.
 * ============================================================================ */
typedef struct {
    int initialized;
    arb_t a, b, c, d;
    arf_t fl, fh;
} ArbScratch;

static _Thread_local ArbScratch g_arb = {0};

static inline ArbScratch *get_arb_scratch(void) {
    if (!g_arb.initialized) {
        arb_init(g_arb.a);
        arb_init(g_arb.b);
        arb_init(g_arb.c);
        arb_init(g_arb.d);
        arf_init(g_arb.fl);
        arf_init(g_arb.fh);
        g_arb.initialized = 1;
    }
    return &g_arb;
}

static inline void arb_mul_pt_lbound(mpfr_t out_lo, const mpfr_t x, const mpfr_t y, slong prec) {
    ArbScratch *as = get_arb_scratch();
    arf_set_mpfr(arb_midref(as->a), x); mag_zero(arb_radref(as->a));
    arf_set_mpfr(arb_midref(as->b), y); mag_zero(arb_radref(as->b));
    arb_mul(as->c, as->a, as->b, prec);
    arb_get_lbound_arf(as->fl, as->c, prec);
    arf_get_mpfr(out_lo, as->fl, MPFR_RNDD);
}

static inline void arb_mul_pt_ubound(mpfr_t out_hi, const mpfr_t x, const mpfr_t y, slong prec) {
    ArbScratch *as = get_arb_scratch();
    arf_set_mpfr(arb_midref(as->a), x); mag_zero(arb_radref(as->a));
    arf_set_mpfr(arb_midref(as->b), y); mag_zero(arb_radref(as->b));
    arb_mul(as->c, as->a, as->b, prec);
    arb_get_ubound_arf(as->fh, as->c, prec);
    arf_get_mpfr(out_hi, as->fh, MPFR_RNDU);
}

static inline void arb_div_pt_lbound(mpfr_t out_lo, const mpfr_t x, const mpfr_t y, slong prec) {
    ArbScratch *as = get_arb_scratch();
    arf_set_mpfr(arb_midref(as->a), x); mag_zero(arb_radref(as->a));
    arf_set_mpfr(arb_midref(as->b), y); mag_zero(arb_radref(as->b));
    arb_div(as->c, as->a, as->b, prec);
    arb_get_lbound_arf(as->fl, as->c, prec);
    arf_get_mpfr(out_lo, as->fl, MPFR_RNDD);
}

static inline void arb_div_pt_ubound(mpfr_t out_hi, const mpfr_t x, const mpfr_t y, slong prec) {
    ArbScratch *as = get_arb_scratch();
    arf_set_mpfr(arb_midref(as->a), x); mag_zero(arb_radref(as->a));
    arf_set_mpfr(arb_midref(as->b), y); mag_zero(arb_radref(as->b));
    arb_div(as->c, as->a, as->b, prec);
    arb_get_ubound_arf(as->fh, as->c, prec);
    arf_get_mpfr(out_hi, as->fh, MPFR_RNDU);
}

static void miv_add(Miv *z, const Miv *a, const Miv *b) {
    mpfr_add(z->lo, a->lo, b->lo, MPFR_RNDD);
    mpfr_add(z->hi, a->hi, b->hi, MPFR_RNDU);
}

static void miv_sub(Miv *z, const Miv *a, const Miv *b) {
    if (z == a && z == b) {
        VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
        mpfr_sub(vs->tmp1, a->lo, b->hi, MPFR_RNDD);
        mpfr_sub(vs->tmp2, a->hi, b->lo, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
        mpfr_set(z->hi, vs->tmp2, MPFR_RNDU);
    } else if (z == b) {
        VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
        mpfr_sub(vs->tmp1, a->lo, b->hi, MPFR_RNDD);
        mpfr_sub(z->hi, a->hi, b->lo, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
    } else {
        mpfr_sub(z->lo, a->lo, b->hi, MPFR_RNDD);
        mpfr_sub(z->hi, a->hi, b->lo, MPFR_RNDU);
    }
}

static void miv_mul(Miv *z, const Miv *a, const Miv *b) {
    if (mpfr_nan_p(a->lo) || mpfr_nan_p(a->hi) || mpfr_nan_p(b->lo) || mpfr_nan_p(b->hi)) {
        mpfr_set_nan(z->lo); mpfr_set_nan(z->hi); return;
    }
    int a_lo_sgn = mpfr_sgn(a->lo), a_hi_sgn = mpfr_sgn(a->hi);
    int b_lo_sgn = mpfr_sgn(b->lo), b_hi_sgn = mpfr_sgn(b->hi);
    if ((a_lo_sgn == 0 && a_hi_sgn == 0) || (b_lo_sgn == 0 && b_hi_sgn == 0)) {
        miv_set_pt_d(z, 0.0);
        return;
    }
    slong prec = (slong)mpfr_get_prec(z->lo);
    VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
    if (mpfr_number_p(a->lo) && mpfr_number_p(a->hi) && mpfr_number_p(b->lo) && mpfr_number_p(b->hi)) {
        if (a_lo_sgn >= 0) {
            if (b_lo_sgn >= 0) {
                arb_mul_pt_lbound(vs->tlo, a->lo, b->lo, prec);
                arb_mul_pt_ubound(vs->thi, a->hi, b->hi, prec);
            } else if (b_hi_sgn <= 0) {
                arb_mul_pt_lbound(vs->tlo, a->hi, b->lo, prec);
                arb_mul_pt_ubound(vs->thi, a->lo, b->hi, prec);
            } else {
                arb_mul_pt_lbound(vs->tlo, a->hi, b->lo, prec);
                arb_mul_pt_ubound(vs->thi, a->hi, b->hi, prec);
            }
            mpfr_set(z->lo, vs->tlo, MPFR_RNDD);
            mpfr_set(z->hi, vs->thi, MPFR_RNDU);
            return;
        }
        if (a_hi_sgn <= 0) {
            if (b_lo_sgn >= 0) {
                arb_mul_pt_lbound(vs->tlo, a->lo, b->hi, prec);
                arb_mul_pt_ubound(vs->thi, a->hi, b->lo, prec);
            } else if (b_hi_sgn <= 0) {
                arb_mul_pt_lbound(vs->tlo, a->hi, b->hi, prec);
                arb_mul_pt_ubound(vs->thi, a->lo, b->lo, prec);
            } else {
                arb_mul_pt_lbound(vs->tlo, a->lo, b->hi, prec);
                arb_mul_pt_ubound(vs->thi, a->lo, b->lo, prec);
            }
            mpfr_set(z->lo, vs->tlo, MPFR_RNDD);
            mpfr_set(z->hi, vs->thi, MPFR_RNDU);
            return;
        }
        if (b_lo_sgn >= 0) {
            arb_mul_pt_lbound(vs->tlo, a->lo, b->hi, prec);
            arb_mul_pt_ubound(vs->thi, a->hi, b->hi, prec);
            mpfr_set(z->lo, vs->tlo, MPFR_RNDD);
            mpfr_set(z->hi, vs->thi, MPFR_RNDU);
            return;
        }
        if (b_hi_sgn <= 0) {
            arb_mul_pt_lbound(vs->tlo, a->hi, b->lo, prec);
            arb_mul_pt_ubound(vs->thi, a->lo, b->lo, prec);
            mpfr_set(z->lo, vs->tlo, MPFR_RNDD);
            mpfr_set(z->hi, vs->thi, MPFR_RNDU);
            return;
        }
        const mpfr_t *av[2] = { &a->lo, &a->hi };
        const mpfr_t *bv[2] = { &b->lo, &b->hi };
        int first = 1;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                if (mpfr_sgn(*av[i]) == 0 || mpfr_sgn(*bv[j]) == 0) {
                    mpfr_set_zero(vs->tlo, 1); mpfr_set_zero(vs->thi, 1);
                } else {
                    arb_mul_pt_lbound(vs->tlo, *av[i], *bv[j], prec);
                    arb_mul_pt_ubound(vs->thi, *av[i], *bv[j], prec);
                }
                if (first) {
                    mpfr_set(vs->mn, vs->tlo, MPFR_RNDD); mpfr_set(vs->mx, vs->thi, MPFR_RNDU);
                    first = 0;
                } else {
                    mpfr_min(vs->mn, vs->mn, vs->tlo, MPFR_RNDD); mpfr_max(vs->mx, vs->mx, vs->thi, MPFR_RNDU);
                }
            }
        }
        mpfr_set(z->lo, vs->mn, MPFR_RNDD);
        mpfr_set(z->hi, vs->mx, MPFR_RNDU);
        return;
    }
    const mpfr_t *av[2] = { &a->lo, &a->hi };
    const mpfr_t *bv[2] = { &b->lo, &b->hi };
    int first = 1;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            if (mpfr_sgn(*av[i]) == 0 || mpfr_sgn(*bv[j]) == 0) {
                mpfr_set_zero(vs->tlo, 1); mpfr_set_zero(vs->thi, 1);
            } else {
                mpfr_mul(vs->tlo, *av[i], *bv[j], MPFR_RNDD);
                mpfr_mul(vs->thi, *av[i], *bv[j], MPFR_RNDU);
            }
            if (first) {
                mpfr_set(vs->mn, vs->tlo, MPFR_RNDD); mpfr_set(vs->mx, vs->thi, MPFR_RNDU);
                first = 0;
            } else {
                mpfr_min(vs->mn, vs->mn, vs->tlo, MPFR_RNDD); mpfr_max(vs->mx, vs->mx, vs->thi, MPFR_RNDU);
            }
        }
    }
    mpfr_set(z->lo, vs->mn, MPFR_RNDD);
    mpfr_set(z->hi, vs->mx, MPFR_RNDU);
}

static void miv_mul_d(Miv *z, const Miv *a, double c) {
    VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
    miv_set_pt_d(&vs->md_b, c);
    miv_mul(z, a, &vs->md_b);
}

static void miv_sqr(Miv *z, const Miv *a) {
    slong prec = (slong)mpfr_get_prec(z->lo);
    VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
    if (mpfr_number_p(a->lo) && mpfr_number_p(a->hi)) {
        if (mpfr_sgn(a->lo) >= 0) {
            arb_mul_pt_lbound(vs->tmp1, a->lo, a->lo, prec);
            arb_mul_pt_ubound(z->hi, a->hi, a->hi, prec);
            mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
        } else if (mpfr_sgn(a->hi) <= 0) {
            arb_mul_pt_lbound(vs->tmp1, a->hi, a->hi, prec);
            arb_mul_pt_ubound(z->hi, a->lo, a->lo, prec);
            mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
        } else {
            arb_mul_pt_ubound(vs->tmp1, a->lo, a->lo, prec);
            arb_mul_pt_ubound(vs->tmp2, a->hi, a->hi, prec);
            mpfr_set_zero(z->lo, 1);
            mpfr_max(z->hi, vs->tmp1, vs->tmp2, MPFR_RNDU);
        }
        return;
    }
    if (mpfr_sgn(a->lo) >= 0) {
        mpfr_sqr(vs->tmp1, a->lo, MPFR_RNDD);
        mpfr_sqr(z->hi, a->hi, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
    } else if (mpfr_sgn(a->hi) <= 0) {
        mpfr_sqr(vs->tmp1, a->hi, MPFR_RNDD);
        mpfr_sqr(z->hi, a->lo, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
    } else {
        mpfr_sqr(vs->tmp1, a->lo, MPFR_RNDU);
        mpfr_sqr(vs->tmp2, a->hi, MPFR_RNDU);
        mpfr_set_zero(z->lo, 1);
        mpfr_max(z->hi, vs->tmp1, vs->tmp2, MPFR_RNDU);
    }
}

static int miv_div(Miv *z, const Miv *a, const Miv *b) {
    int b_lo_sgn = mpfr_sgn(b->lo), b_hi_sgn = mpfr_sgn(b->hi);
    if (b_lo_sgn <= 0 && b_hi_sgn >= 0) return R252_ERR_DOMAIN;
    int a_lo_sgn = mpfr_sgn(a->lo), a_hi_sgn = mpfr_sgn(a->hi);
    slong prec = (slong)mpfr_get_prec(z->lo);
    VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
    if (mpfr_number_p(a->lo) && mpfr_number_p(a->hi) && mpfr_number_p(b->lo) && mpfr_number_p(b->hi)) {
        if (b_lo_sgn > 0) {
            if (a_lo_sgn >= 0) {
                arb_div_pt_lbound(vs->tlo, a->lo, b->hi, prec);
                arb_div_pt_ubound(vs->thi, a->hi, b->lo, prec);
            } else if (a_hi_sgn <= 0) {
                arb_div_pt_lbound(vs->tlo, a->lo, b->lo, prec);
                arb_div_pt_ubound(vs->thi, a->hi, b->hi, prec);
            } else {
                arb_div_pt_lbound(vs->tlo, a->lo, b->lo, prec);
                arb_div_pt_ubound(vs->thi, a->hi, b->lo, prec);
            }
            mpfr_set(z->lo, vs->tlo, MPFR_RNDD);
            mpfr_set(z->hi, vs->thi, MPFR_RNDU);
            return R252_OK;
        }
        const mpfr_t *av[2] = { &a->lo, &a->hi };
        const mpfr_t *bv[2] = { &b->lo, &b->hi };
        int first = 1;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                arb_div_pt_lbound(vs->tlo, *av[i], *bv[j], prec);
                arb_div_pt_ubound(vs->thi, *av[i], *bv[j], prec);
                if (first) {
                    mpfr_set(vs->mn, vs->tlo, MPFR_RNDD); mpfr_set(vs->mx, vs->thi, MPFR_RNDU);
                    first = 0;
                } else {
                    mpfr_min(vs->mn, vs->mn, vs->tlo, MPFR_RNDD); mpfr_max(vs->mx, vs->mx, vs->thi, MPFR_RNDU);
                }
            }
        }
        mpfr_set(z->lo, vs->mn, MPFR_RNDD);
        mpfr_set(z->hi, vs->mx, MPFR_RNDU);
        return R252_OK;
    }
    const mpfr_t *av[2] = { &a->lo, &a->hi };
    const mpfr_t *bv[2] = { &b->lo, &b->hi };
    int first = 1;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            mpfr_div(vs->tlo, *av[i], *bv[j], MPFR_RNDD);
            mpfr_div(vs->thi, *av[i], *bv[j], MPFR_RNDU);
            if (first) {
                mpfr_set(vs->mn, vs->tlo, MPFR_RNDD); mpfr_set(vs->mx, vs->thi, MPFR_RNDU);
                first = 0;
            } else {
                mpfr_min(vs->mn, vs->mn, vs->tlo, MPFR_RNDD); mpfr_max(vs->mx, vs->mx, vs->thi, MPFR_RNDU);
            }
        }
    }
    mpfr_set(z->lo, vs->mn, MPFR_RNDD);
    mpfr_set(z->hi, vs->mx, MPFR_RNDU);
    return R252_OK;
}

static int miv_sqrt(Miv *z, const Miv *a) {
    if (mpfr_sgn(a->lo) < 0) return R252_ERR_DOMAIN;
    slong prec = (slong)mpfr_get_prec(z->lo);
    if (mpfr_number_p(a->lo) && mpfr_number_p(a->hi)) {
        ArbScratch *as = get_arb_scratch();
        VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
        arf_set_mpfr(arb_midref(as->a), a->lo); mag_zero(arb_radref(as->a));
        arb_sqrtpos(as->c, as->a, prec);
        arb_get_lbound_arf(as->fl, as->c, prec);
        arf_get_mpfr(vs->tmp1, as->fl, MPFR_RNDD);
        arf_set_mpfr(arb_midref(as->b), a->hi); mag_zero(arb_radref(as->b));
        arb_sqrtpos(as->d, as->b, prec);
        arb_get_ubound_arf(as->fh, as->d, prec);
        arf_get_mpfr(z->hi, as->fh, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
        if (mpfr_sgn(z->lo) < 0) mpfr_set_zero(z->lo, 1);
        return R252_OK;
    }
    VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
    mpfr_sqrt(vs->tmp1, a->lo, MPFR_RNDD);
    mpfr_sqrt(z->hi, a->hi, MPFR_RNDU);
    mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
    return R252_OK;
}

static void miv_exp(Miv *z, const Miv *a, long long *exp_cnt) {
    if (exp_cnt) (*exp_cnt) += 2;
    slong prec = (slong)mpfr_get_prec(z->lo);
    if (mpfr_number_p(a->lo) && mpfr_number_p(a->hi) && mpfr_cmp_d(a->lo, -1000.0) >= 0) {
        ArbScratch *as = get_arb_scratch();
        VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
        arf_set_mpfr(arb_midref(as->a), a->lo); mag_zero(arb_radref(as->a));
        arb_exp(as->c, as->a, prec);
        arb_get_lbound_arf(as->fl, as->c, prec);
        arf_get_mpfr(vs->tmp1, as->fl, MPFR_RNDD);
        arf_set_mpfr(arb_midref(as->b), a->hi); mag_zero(arb_radref(as->b));
        arb_exp(as->d, as->b, prec);
        arb_get_ubound_arf(as->fh, as->d, prec);
        arf_get_mpfr(z->hi, as->fh, MPFR_RNDU);
        mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
        if (mpfr_sgn(z->lo) < 0) mpfr_set_zero(z->lo, 1);
        return;
    }
    VScratch *vs = get_vscratch(mpfr_get_prec(z->lo));
    if (mpfr_cmp_d(a->lo, -1000.0) < 0) mpfr_set_zero(vs->tmp1, 1);
    else mpfr_exp(vs->tmp1, a->lo, MPFR_RNDD);
    if (mpfr_cmp_d(a->hi, -1000.0) < 0) {
        miv_set_pt_d(&vs->e_arg, -1000.0);
        mpfr_exp(z->hi, vs->e_arg.lo, MPFR_RNDU);
    } else {
        mpfr_exp(z->hi, a->hi, MPFR_RNDU);
    }
    mpfr_set(z->lo, vs->tmp1, MPFR_RNDD);
}

/* ============================================================================
 * Proven Knot-Taylor Q Table (Mode 1, Step = 1/256 = 2^-8, exact in IEEE/MPFR)
 * ============================================================================ */

#define Q_KNOT_INV_STEP 256
#define Q_KNOT_MAX 1792 /* 1792 / 256 = 7.0 exactly */

typedef struct {
    int initialized;
    mpfr_prec_t built_prec;
    Miv inv_s2p;
    Miv inv_sq2;
    Miv two_pi;
    mpfr_t q_gt_28_hi;
    mpfr_t exp_m90_hi;
    Miv q0[Q_KNOT_MAX + 1];
    Miv c1[Q_KNOT_MAX + 1];
    Miv c2[Q_KNOT_MAX + 1];
    Miv c3[Q_KNOT_MAX + 1];
    Miv c4[Q_KNOT_MAX + 1];
    mpfr_t r5[Q_KNOT_MAX + 1];
} ProvenQTable;

static ProvenQTable g_qtab = {0};

static void ensure_q_table(mpfr_prec_t prec) {
    if (g_qtab.initialized && g_qtab.built_prec >= prec) return;
    if (g_qtab.initialized) {
        miv_clear(&g_qtab.inv_s2p); miv_clear(&g_qtab.inv_sq2); miv_clear(&g_qtab.two_pi);
        mpfr_clear(g_qtab.q_gt_28_hi); mpfr_clear(g_qtab.exp_m90_hi);
        for (int k = 0; k <= Q_KNOT_MAX; ++k) {
            miv_clear(&g_qtab.q0[k]); miv_clear(&g_qtab.c1[k]); miv_clear(&g_qtab.c2[k]);
            miv_clear(&g_qtab.c3[k]); miv_clear(&g_qtab.c4[k]); mpfr_clear(g_qtab.r5[k]);
        }
    }
    mpfr_prec_t p_hi = (prec < 256) ? 256 : (prec + 64);
    miv_init(&g_qtab.inv_s2p, prec);
    miv_init(&g_qtab.inv_sq2, prec);
    miv_init(&g_qtab.two_pi, prec);
    mpfr_init2(g_qtab.q_gt_28_hi, prec);
    mpfr_init2(g_qtab.exp_m90_hi, prec);

    Miv pi_h, two_pi_h, s2p_h, sq2_h, inv_s2p_h, inv_sq2_h, one_h;
    miv_init(&pi_h, p_hi); miv_init(&two_pi_h, p_hi); miv_init(&s2p_h, p_hi);
    miv_init(&sq2_h, p_hi); miv_init(&inv_s2p_h, p_hi); miv_init(&inv_sq2_h, p_hi); miv_init(&one_h, p_hi);
    mpfr_set_d(one_h.lo, 1.0, MPFR_RNDD); mpfr_set_d(one_h.hi, 1.0, MPFR_RNDU);
    mpfr_const_pi(pi_h.lo, MPFR_RNDD); mpfr_const_pi(pi_h.hi, MPFR_RNDU);
    miv_mul_d(&two_pi_h, &pi_h, 2.0);
    miv_sqrt(&s2p_h, &two_pi_h);
    miv_div(&inv_s2p_h, &one_h, &s2p_h);
    Miv two_h; miv_init(&two_h, p_hi); miv_set_pt_d(&two_h, 2.0);
    miv_sqrt(&sq2_h, &two_h);
    miv_div(&inv_sq2_h, &one_h, &sq2_h);

    miv_set(&g_qtab.two_pi, &two_pi_h);
    miv_set(&g_qtab.inv_s2p, &inv_s2p_h);
    miv_set(&g_qtab.inv_sq2, &inv_sq2_h);
    {
        mpfr_t m392, ex28, num28;
        mpfr_inits2(p_hi, m392, ex28, num28, (mpfr_ptr)0);
        mpfr_set_d(m392, -392.0, MPFR_RNDU);
        mpfr_exp(ex28, m392, MPFR_RNDU);
        mpfr_mul(num28, inv_s2p_h.hi, ex28, MPFR_RNDU);
        mpfr_div_ui(g_qtab.q_gt_28_hi, num28, 28, MPFR_RNDU);
        mpfr_set_d(m392, -90.0, MPFR_RNDU);
        mpfr_exp(g_qtab.exp_m90_hi, m392, MPFR_RNDU);
        mpfr_clears(m392, ex28, num28, (mpfr_ptr)0);
    }

    double hs = 1.0 / (2.0 * (double)Q_KNOT_INV_STEP); /* 1/512 exact binary */
    Miv hs_h, hs5_120_h;
    miv_init(&hs_h, p_hi); miv_init(&hs5_120_h, p_hi);
    miv_set_pt_d(&hs_h, hs);
    mpfr_pow_ui(hs5_120_h.lo, hs_h.lo, 5, MPFR_RNDD);
    mpfr_pow_ui(hs5_120_h.hi, hs_h.hi, 5, MPFR_RNDU);
    mpfr_div_ui(hs5_120_h.lo, hs5_120_h.lo, 120, MPFR_RNDD);
    mpfr_div_ui(hs5_120_h.hi, hs5_120_h.hi, 120, MPFR_RNDU);

    Miv xk, xk2, xk3, nhalf, ex, phi, q_k, z_arg, one_mx2, x3_3x, three_x, c1_h, c2_h, c3_h, c4_h;
    miv_init(&xk, p_hi); miv_init(&xk2, p_hi); miv_init(&xk3, p_hi); miv_init(&nhalf, p_hi);
    miv_init(&ex, p_hi); miv_init(&phi, p_hi); miv_init(&q_k, p_hi); miv_init(&z_arg, p_hi);
    miv_init(&one_mx2, p_hi); miv_init(&x3_3x, p_hi); miv_init(&three_x, p_hi);
    miv_init(&c1_h, p_hi); miv_init(&c2_h, p_hi); miv_init(&c3_h, p_hi); miv_init(&c4_h, p_hi);

    Miv xmin, xmax, xm2, xm4, sxm2, poly_d5, ex_min, d5_ex, cap_poly, three_h, d5_max, r5_h;
    miv_init(&xmin, p_hi); miv_init(&xmax, p_hi); miv_init(&xm2, p_hi); miv_init(&xm4, p_hi);
    miv_init(&sxm2, p_hi); miv_init(&poly_d5, p_hi); miv_init(&ex_min, p_hi); miv_init(&d5_ex, p_hi);
    miv_init(&cap_poly, p_hi); miv_init(&three_h, p_hi); miv_init(&d5_max, p_hi); miv_init(&r5_h, p_hi);
    miv_set_pt_d(&three_h, 3.0);

    for (int k = 0; k <= Q_KNOT_MAX; ++k) {
        miv_init(&g_qtab.q0[k], prec); miv_init(&g_qtab.c1[k], prec); miv_init(&g_qtab.c2[k], prec);
        miv_init(&g_qtab.c3[k], prec); miv_init(&g_qtab.c4[k], prec); mpfr_init2(g_qtab.r5[k], prec);

        double xd = (double)k / (double)Q_KNOT_INV_STEP;
        miv_set_pt_d(&xk, xd);
        miv_sqr(&xk2, &xk);
        miv_mul(&xk3, &xk2, &xk);
        miv_mul_d(&nhalf, &xk2, -0.5);
        mpfr_exp(ex.lo, nhalf.lo, MPFR_RNDD); mpfr_exp(ex.hi, nhalf.hi, MPFR_RNDU);
        miv_mul(&phi, &inv_s2p_h, &ex);

        if (k == 0) {
            miv_set_pt_d(&q_k, 0.5);
        } else {
            ArbScratch *as = get_arb_scratch();
            miv_mul(&z_arg, &xk, &inv_sq2_h);
            arf_set_mpfr(arb_midref(as->a), z_arg.hi); mag_zero(arb_radref(as->a));
            arb_hypgeom_erfc(as->c, as->a, (slong)p_hi);
            arb_mul_2exp_si(as->c, as->c, -1);
            arb_get_lbound_arf(as->fl, as->c, (slong)p_hi);
            arf_get_mpfr(q_k.lo, as->fl, MPFR_RNDD);
            arf_set_mpfr(arb_midref(as->b), z_arg.lo); mag_zero(arb_radref(as->b));
            arb_hypgeom_erfc(as->d, as->b, (slong)p_hi);
            arb_mul_2exp_si(as->d, as->d, -1);
            arb_get_ubound_arf(as->fh, as->d, (slong)p_hi);
            arf_get_mpfr(q_k.hi, as->fh, MPFR_RNDU);
        }

        miv_neg(&c1_h, &phi);
        miv_mul(&c2_h, &phi, &xk); mpfr_div_2ui(c2_h.lo, c2_h.lo, 1, MPFR_RNDD); mpfr_div_2ui(c2_h.hi, c2_h.hi, 1, MPFR_RNDU);
        miv_sub(&one_mx2, &one_h, &xk2);
        miv_mul(&c3_h, &phi, &one_mx2); mpfr_div_ui(c3_h.lo, c3_h.lo, 6, MPFR_RNDD); mpfr_div_ui(c3_h.hi, c3_h.hi, 6, MPFR_RNDU);
        miv_mul_d(&three_x, &xk, 3.0);
        miv_sub(&x3_3x, &xk3, &three_x);
        miv_mul(&c4_h, &phi, &x3_3x); mpfr_div_ui(c4_h.lo, c4_h.lo, 24, MPFR_RNDD); mpfr_div_ui(c4_h.hi, c4_h.hi, 24, MPFR_RNDU);

        miv_sub(&xmin, &xk, &hs_h); if (mpfr_sgn(xmin.lo) < 0) miv_set_pt_d(&xmin, 0.0);
        miv_add(&xmax, &xk, &hs_h);
        miv_sqr(&xm2, &xmax); miv_sqr(&xm4, &xm2); miv_mul_d(&sxm2, &xm2, 6.0);
        miv_add(&poly_d5, &xm4, &sxm2); miv_add(&poly_d5, &poly_d5, &three_h);
        miv_sqr(&nhalf, &xmin); miv_mul_d(&nhalf, &nhalf, -0.5);
        mpfr_exp(ex_min.lo, nhalf.lo, MPFR_RNDD); mpfr_exp(ex_min.hi, nhalf.hi, MPFR_RNDU);
        miv_mul(&d5_ex, &poly_d5, &ex_min);
        mpfr_min(cap_poly.hi, three_h.hi, d5_ex.hi, MPFR_RNDU);
        mpfr_set(cap_poly.lo, cap_poly.hi, MPFR_RNDD);
        miv_mul(&d5_max, &inv_s2p_h, &cap_poly);
        miv_mul(&r5_h, &d5_max, &hs5_120_h);

        miv_set(&g_qtab.q0[k], &q_k);
        miv_set(&g_qtab.c1[k], &c1_h);
        miv_set(&g_qtab.c2[k], &c2_h);
        miv_set(&g_qtab.c3[k], &c3_h);
        miv_set(&g_qtab.c4[k], &c4_h);
        mpfr_set(g_qtab.r5[k], r5_h.hi, MPFR_RNDU);
    }

    miv_clear(&pi_h); miv_clear(&two_pi_h); miv_clear(&s2p_h); miv_clear(&sq2_h);
    miv_clear(&inv_s2p_h); miv_clear(&inv_sq2_h); miv_clear(&one_h); miv_clear(&two_h);
    miv_clear(&hs_h); miv_clear(&hs5_120_h);
    miv_clear(&xk); miv_clear(&xk2); miv_clear(&xk3); miv_clear(&nhalf); miv_clear(&ex);
    miv_clear(&phi); miv_clear(&q_k); miv_clear(&z_arg); miv_clear(&one_mx2);
    miv_clear(&x3_3x); miv_clear(&three_x); miv_clear(&c1_h); miv_clear(&c2_h); miv_clear(&c3_h); miv_clear(&c4_h);
    miv_clear(&xmin); miv_clear(&xmax); miv_clear(&xm2); miv_clear(&xm4); miv_clear(&sxm2);
    miv_clear(&poly_d5); miv_clear(&ex_min); miv_clear(&d5_ex); miv_clear(&cap_poly);
    miv_clear(&three_h); miv_clear(&d5_max); miv_clear(&r5_h);

    g_qtab.built_prec = prec;
    g_qtab.initialized = 1;
}

static int miv_q_pos_pt(Miv *out, const mpfr_t x, int verifier_mode, mpfr_prec_t prec, long long *erfc_cnt, long long *exp_cnt) {
    ensure_q_table(prec);
    int sg = mpfr_sgn(x);
    if (sg < 0) return R252_ERR_DOMAIN;
    if (sg == 0) { miv_set_pt_d(out, 0.5); return R252_OK; }
    VScratch *vs = get_vscratch(prec);

    if (verifier_mode == R252_VER_PROVEN_KNOT_Q && mpfr_cmp_d(x, 28.0) > 0) {
        mpfr_set_zero(out->lo, 1);
        mpfr_min(out->hi, g_qtab.q_gt_28_hi, vs->half, MPFR_RNDU);
        return R252_OK;
    }

    /* Proven Mills calculus bracket for x > 40 (Q(40) ~ 1.4e-349, avoids asymptotic erfc spikes) */
    if (mpfr_cmp_d(x, 40.0) > 0) {
        if (mpfr_cmp_d(x, 1200.0) > 0) {
            mpfr_set_zero(out->lo, 1);
            mpfr_min(out->hi, g_qtab.q_gt_28_hi, vs->half, MPFR_RNDU);
            return R252_OK;
        }
        mpfr_set(vs->q_xiv.lo, x, MPFR_RNDD); mpfr_set(vs->q_xiv.hi, x, MPFR_RNDU);
        miv_sqr(&vs->q_x2, &vs->q_xiv); miv_mul_d(&vs->q_nh, &vs->q_x2, -0.5);
        miv_exp(&vs->q_ex, &vs->q_nh, exp_cnt);
        miv_mul(&vs->q_phi, &g_qtab.inv_s2p, &vs->q_ex);
        mpfr_add_ui(vs->q_denom.lo, vs->q_x2.lo, 1, MPFR_RNDD);
        mpfr_add_ui(vs->q_denom.hi, vs->q_x2.hi, 1, MPFR_RNDU);
        miv_div(&vs->q_rl, &vs->q_xiv, &vs->q_denom); miv_mul(&vs->q_px, &vs->q_phi, &vs->q_rl);
        miv_div(&vs->q_hi, &vs->q_phi, &vs->q_xiv);
        mpfr_set(out->lo, vs->q_px.lo, MPFR_RNDD);
        mpfr_min(out->hi, vs->q_hi.hi, vs->half, MPFR_RNDU);
        if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
        return R252_OK;
    }

    if (verifier_mode == R252_VER_PURE_MPFR || mpfr_cmp_d(x, 7.0) > 0) {
        if (verifier_mode == R252_VER_PROVEN_KNOT_Q && mpfr_cmp_d(x, 16.0) > 0) {
            mpfr_set(vs->q_xiv.lo, x, MPFR_RNDD); mpfr_set(vs->q_xiv.hi, x, MPFR_RNDU);
            miv_sqr(&vs->q_x2, &vs->q_xiv); miv_mul_d(&vs->q_nh, &vs->q_x2, -0.5);
            miv_exp(&vs->q_ex, &vs->q_nh, exp_cnt);
            miv_mul(&vs->q_phi, &g_qtab.inv_s2p, &vs->q_ex);
            mpfr_add_ui(vs->q_denom.lo, vs->q_x2.lo, 1, MPFR_RNDD);
            mpfr_add_ui(vs->q_denom.hi, vs->q_x2.hi, 1, MPFR_RNDU);
            miv_div(&vs->q_rl, &vs->q_xiv, &vs->q_denom); miv_mul(&vs->q_px, &vs->q_phi, &vs->q_rl);
            miv_div(&vs->q_hi, &vs->q_phi, &vs->q_xiv);
            mpfr_set(out->lo, vs->q_px.lo, MPFR_RNDD);
            mpfr_min(out->hi, vs->q_hi.hi, vs->half, MPFR_RNDU);
            if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
            return R252_OK;
        }
        if (verifier_mode == R252_VER_PROVEN_KNOT_Q) {
            /* Alternating Stieltjes CF on (7, 16] (M=8 gives <1e-22 above 10.5, M=14 on (7,10.5]) */
            mpfr_set(vs->q_xiv.lo, x, MPFR_RNDD); mpfr_set(vs->q_xiv.hi, x, MPFR_RNDU);
            miv_sqr(&vs->q_x2, &vs->q_xiv); miv_mul_d(&vs->q_nh, &vs->q_x2, -0.5);
            miv_exp(&vs->q_ex, &vs->q_nh, exp_cnt);
            miv_mul(&vs->q_phi, &g_qtab.inv_s2p, &vs->q_ex);
            const int M_CF = (mpfr_cmp_d(x, 10.5) > 0) ? 8 : 14;
            miv_set_pt_d(&vs->q_miv, (double)M_CF);
            mpfr_set_zero(vs->q_cf.lo, 1);
            mpfr_div(vs->q_cf.hi, vs->q_miv.hi, vs->q_xiv.lo, MPFR_RNDU);
            for (int m = M_CF - 1; m >= 1; --m) {
                miv_set_pt_d(&vs->q_miv, (double)m);
                miv_add(&vs->q_denom, &vs->q_xiv, &vs->q_cf);
                miv_div(&vs->q_nc, &vs->q_miv, &vs->q_denom);
                miv_set(&vs->q_cf, &vs->q_nc);
            }
            miv_add(&vs->q_denom, &vs->q_xiv, &vs->q_cf);
            miv_div(&vs->q_riv, &vs->q_one, &vs->q_denom);
            miv_mul(out, &vs->q_phi, &vs->q_riv);
            mpfr_max(out->lo, out->lo, vs->zero, MPFR_RNDD);
            mpfr_min(out->hi, out->hi, vs->half, MPFR_RNDU);
            if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
            return R252_OK;
        }
        /* FLINT / Arb-128 native arb_hypgeom_erfc */
        if (erfc_cnt) (*erfc_cnt) += 2;
        ArbScratch *as = get_arb_scratch();
        arb_mul_pt_lbound(vs->tmp1, x, g_qtab.inv_sq2.lo, (slong)prec);
        arb_mul_pt_ubound(vs->tmp2, x, g_qtab.inv_sq2.hi, (slong)prec);
        arf_set_mpfr(arb_midref(as->a), vs->tmp2); mag_zero(arb_radref(as->a));
        arb_hypgeom_erfc(as->c, as->a, (slong)prec);
        arb_mul_2exp_si(as->c, as->c, -1);
        arb_get_lbound_arf(as->fl, as->c, (slong)prec);
        arf_get_mpfr(out->lo, as->fl, MPFR_RNDD);
        arf_set_mpfr(arb_midref(as->b), vs->tmp1); mag_zero(arb_radref(as->b));
        arb_hypgeom_erfc(as->d, as->b, (slong)prec);
        arb_mul_2exp_si(as->d, as->d, -1);
        arb_get_ubound_arf(as->fh, as->d, (slong)prec);
        arf_get_mpfr(out->hi, as->fh, MPFR_RNDU);
        mpfr_max(out->lo, out->lo, vs->zero, MPFR_RNDD);
        mpfr_min(out->hi, out->hi, vs->half, MPFR_RNDU);
        if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
        return R252_OK;
    }

    /* R252_VER_PROVEN_KNOT_Q for x in (0, 7.0] */
    double xd = mpfr_get_d(x, MPFR_RNDN);
    int k = (int)(xd * (double)Q_KNOT_INV_STEP + 0.5);
    if (k < 0) k = 0;
    if (k > Q_KNOT_MAX) k = Q_KNOT_MAX;
    double hs = 1.0 / (2.0 * (double)Q_KNOT_INV_STEP);
    while (k < Q_KNOT_MAX && mpfr_cmp_d(x, (double)k / (double)Q_KNOT_INV_STEP + hs) > 0) ++k;
    while (k > 0 && mpfr_cmp_d(x, (double)k / (double)Q_KNOT_INV_STEP - hs) < 0) --k;

    miv_set_pt_d(&vs->q_xk, (double)k / (double)Q_KNOT_INV_STEP);
    mpfr_sub(vs->q_h.lo, x, vs->q_xk.hi, MPFR_RNDD);
    mpfr_sub(vs->q_h.hi, x, vs->q_xk.lo, MPFR_RNDU);
    miv_sqr(&vs->q_h2, &vs->q_h); miv_mul(&vs->q_h3, &vs->q_h2, &vs->q_h); miv_sqr(&vs->q_h4, &vs->q_h2);
    miv_mul(&vs->q_t1, &g_qtab.c1[k], &vs->q_h);
    miv_mul(&vs->q_t2, &g_qtab.c2[k], &vs->q_h2);
    miv_mul(&vs->q_t3, &g_qtab.c3[k], &vs->q_h3);
    miv_mul(&vs->q_t4, &g_qtab.c4[k], &vs->q_h4);
    miv_set(&vs->q_poly, &g_qtab.q0[k]);
    miv_add(&vs->q_poly, &vs->q_poly, &vs->q_t1);
    miv_add(&vs->q_poly, &vs->q_poly, &vs->q_t2);
    miv_add(&vs->q_poly, &vs->q_poly, &vs->q_t3);
    miv_add(&vs->q_poly, &vs->q_poly, &vs->q_t4);
    mpfr_sub(out->lo, vs->q_poly.lo, g_qtab.r5[k], MPFR_RNDD);
    mpfr_add(out->hi, vs->q_poly.hi, g_qtab.r5[k], MPFR_RNDU);
    mpfr_max(out->lo, out->lo, vs->zero, MPFR_RNDD);
    mpfr_min(out->hi, out->hi, vs->half, MPFR_RNDU);
    if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
    return R252_OK;
}

static int miv_q_pos_iv(Miv *out, const Miv *x, int vmode, mpfr_prec_t prec, long long *erfc_cnt, long long *exp_cnt) {
    VScratch *vs = get_vscratch(prec);
    int rc = miv_q_pos_pt(&vs->qi_hi, x->hi, vmode, prec, erfc_cnt, exp_cnt);
    if (rc == R252_OK) rc = miv_q_pos_pt(&vs->qi_lo, x->lo, vmode, prec, erfc_cnt, exp_cnt);
    if (rc == R252_OK) {
        mpfr_set(out->lo, vs->qi_hi.lo, MPFR_RNDD);
        mpfr_set(out->hi, vs->qi_lo.hi, MPFR_RNDU);
        if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
    }
    return rc;
}

static int miv_norm_cdf_pt(Miv *out, const mpfr_t z, int vmode, mpfr_prec_t prec, long long *erfc_cnt, long long *exp_cnt) {
    if (mpfr_nan_p(z)) return R252_ERR_INVALID_INPUT;
    if (!mpfr_number_p(z)) {
        miv_set_pt_d(out, (mpfr_sgn(z) > 0) ? 1.0 : 0.0);
        return R252_OK;
    }
    VScratch *vs = get_vscratch(prec);
    if (mpfr_sgn(z) >= 0) {
        int rc = miv_q_pos_pt(&vs->cp_qp, z, vmode, prec, erfc_cnt, exp_cnt);
        if (rc == R252_OK) {
            mpfr_sub(out->lo, vs->one, vs->cp_qp.hi, MPFR_RNDD);
            mpfr_sub(out->hi, vs->one, vs->cp_qp.lo, MPFR_RNDU);
            mpfr_max(out->lo, out->lo, vs->zero, MPFR_RNDD);
            mpfr_min(out->hi, out->hi, vs->one, MPFR_RNDU);
            if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
        }
        return rc;
    }
    mpfr_neg(vs->mz, z, MPFR_RNDU);
    return miv_q_pos_pt(out, vs->mz, vmode, prec, erfc_cnt, exp_cnt);
}

static int miv_norm_cdf_iv(Miv *out, const Miv *z, int vmode, mpfr_prec_t prec, long long *erfc_cnt, long long *exp_cnt) {
    VScratch *vs = get_vscratch(prec);
    int rc = miv_norm_cdf_pt(&vs->ci_cl, z->lo, vmode, prec, erfc_cnt, exp_cnt);
    if (rc == R252_OK) rc = miv_norm_cdf_pt(&vs->ci_ch, z->hi, vmode, prec, erfc_cnt, exp_cnt);
    if (rc == R252_OK) {
        mpfr_set(out->lo, vs->ci_cl.lo, MPFR_RNDD);
        mpfr_set(out->hi, vs->ci_ch.hi, MPFR_RNDU);
        if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
    }
    return rc;
}

/* Exact Normal Slab P(X in [u, v]) with full unimodal mu treatment (including half-unbounded mu!) */
static int miv_norm_slab(
    Miv *out, double u_d, int u_inf, double v_d, int v_inf,
    const Miv *mu, const Miv *sig, int vmode, mpfr_prec_t prec,
    long long *erfc_cnt, long long *exp_cnt
) {
    if (u_inf && v_inf) { miv_set_pt_d(out, 1.0); return R252_OK; }
    if (mpfr_nan_p(mu->lo) || mpfr_nan_p(mu->hi) || mpfr_nan_p(sig->lo) || mpfr_nan_p(sig->hi)) return R252_ERR_MPFR_FLAG;
    int lo_fin = mpfr_number_p(mu->lo) != 0;
    int hi_fin = mpfr_number_p(mu->hi) != 0;
    if (v_inf) {
        if (!lo_fin && !hi_fin) { miv_set_d(out, 0.0, 1.0); return R252_OK; }
        if (!hi_fin) {
            Miv mu_pt; miv_init(&mu_pt, prec);
            mpfr_set(mu_pt.lo, mu->lo, MPFR_RNDD); mpfr_set(mu_pt.hi, mu->lo, MPFR_RNDU);
            int rc = miv_norm_slab(out, u_d, 0, v_d, 1, &mu_pt, sig, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) mpfr_set_d(out->hi, 1.0, MPFR_RNDU);
            miv_clear(&mu_pt);
            return rc;
        }
        if (!lo_fin) {
            Miv mu_pt; miv_init(&mu_pt, prec);
            mpfr_set(mu_pt.lo, mu->hi, MPFR_RNDD); mpfr_set(mu_pt.hi, mu->hi, MPFR_RNDU);
            int rc = miv_norm_slab(out, u_d, 0, v_d, 1, &mu_pt, sig, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) mpfr_set_zero(out->lo, 1);
            miv_clear(&mu_pt);
            return rc;
        }
        Miv u_iv, num, z; miv_init(&u_iv, prec); miv_init(&num, prec); miv_init(&z, prec);
        miv_set_pt_d(&u_iv, u_d); miv_sub(&num, &u_iv, mu);
        int rc = miv_div(&z, &num, sig);
        if (rc == R252_OK) {
            if (mpfr_sgn(z.lo) >= 0) rc = miv_q_pos_iv(out, &z, vmode, prec, erfc_cnt, exp_cnt);
            else {
                Miv c, one; miv_init(&c, prec); miv_init(&one, prec); miv_set_pt_d(&one, 1.0);
                rc = miv_norm_cdf_iv(&c, &z, vmode, prec, erfc_cnt, exp_cnt);
                if (rc == R252_OK) {
                    miv_sub(out, &one, &c);
                    mpfr_t zr; mpfr_init2(zr, prec); mpfr_set_zero(zr, 1);
                    mpfr_max(out->lo, out->lo, zr, MPFR_RNDD);
                    mpfr_min(out->hi, out->hi, one.hi, MPFR_RNDU);
                    if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
                    mpfr_clear(zr);
                }
                miv_clear(&c); miv_clear(&one);
            }
        }
        miv_clear(&u_iv); miv_clear(&num); miv_clear(&z);
        return rc;
    }
    if (u_inf) {
        if (!lo_fin && !hi_fin) { miv_set_d(out, 0.0, 1.0); return R252_OK; }
        if (!lo_fin) {
            Miv mu_pt; miv_init(&mu_pt, prec);
            mpfr_set(mu_pt.lo, mu->hi, MPFR_RNDD); mpfr_set(mu_pt.hi, mu->hi, MPFR_RNDU);
            int rc = miv_norm_slab(out, u_d, 1, v_d, 0, &mu_pt, sig, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) mpfr_set_d(out->hi, 1.0, MPFR_RNDU);
            miv_clear(&mu_pt);
            return rc;
        }
        if (!hi_fin) {
            Miv mu_pt; miv_init(&mu_pt, prec);
            mpfr_set(mu_pt.lo, mu->lo, MPFR_RNDD); mpfr_set(mu_pt.hi, mu->lo, MPFR_RNDU);
            int rc = miv_norm_slab(out, u_d, 1, v_d, 0, &mu_pt, sig, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) mpfr_set_zero(out->lo, 1);
            miv_clear(&mu_pt);
            return rc;
        }
        Miv v_iv, num, z; miv_init(&v_iv, prec); miv_init(&num, prec); miv_init(&z, prec);
        miv_set_pt_d(&v_iv, v_d); miv_sub(&num, &v_iv, mu);
        int rc = miv_div(&z, &num, sig);
        if (rc == R252_OK) rc = miv_norm_cdf_iv(out, &z, vmode, prec, erfc_cnt, exp_cnt);
        miv_clear(&v_iv); miv_clear(&num); miv_clear(&z);
        return rc;
    }

    Miv u_iv, v_iv, mid_iv;
    miv_init(&u_iv, prec); miv_init(&v_iv, prec); miv_init(&mid_iv, prec);
    miv_set_pt_d(&u_iv, u_d); miv_set_pt_d(&v_iv, v_d);
    miv_add(&mid_iv, &u_iv, &v_iv);
    mpfr_div_2ui(mid_iv.lo, mid_iv.lo, 1, MPFR_RNDD);
    mpfr_div_2ui(mid_iv.hi, mid_iv.hi, 1, MPFR_RNDU);

    if (!lo_fin || !hi_fin) {
        int rc = R252_OK;
        Miv mu_q; miv_init(&mu_q, prec);
        if (!lo_fin && !hi_fin) {
            miv_set(&mu_q, &mid_iv);
            rc = miv_norm_slab(out, u_d, 0, v_d, 0, &mu_q, sig, vmode, prec, erfc_cnt, exp_cnt);
        } else if (!lo_fin) {
            if (mpfr_cmp(mu->hi, mid_iv.lo) <= 0) {
                mpfr_set(mu_q.lo, mu->hi, MPFR_RNDD); mpfr_set(mu_q.hi, mu->hi, MPFR_RNDU);
                rc = miv_norm_slab(out, u_d, 0, v_d, 0, &mu_q, sig, vmode, prec, erfc_cnt, exp_cnt);
            } else {
                Miv span, half_w, zpk, qpk, one, two_q;
                miv_init(&span, prec); miv_init(&half_w, prec); miv_init(&zpk, prec);
                miv_init(&qpk, prec); miv_init(&one, prec); miv_init(&two_q, prec);
                miv_set_pt_d(&one, 1.0); miv_sub(&span, &v_iv, &u_iv);
                mpfr_div_2ui(half_w.hi, span.hi, 1, MPFR_RNDU); mpfr_set(half_w.lo, half_w.hi, MPFR_RNDD);
                mpfr_div(zpk.hi, half_w.hi, sig->lo, MPFR_RNDU);
                rc = miv_q_pos_pt(&qpk, zpk.hi, vmode, prec, erfc_cnt, exp_cnt);
                if (rc == R252_OK) {
                    mpfr_mul_2ui(two_q.lo, qpk.lo, 1, MPFR_RNDD);
                    mpfr_sub(out->hi, one.hi, two_q.lo, MPFR_RNDU);
                    mpfr_min(out->hi, out->hi, one.hi, MPFR_RNDU);
                }
                miv_clear(&span); miv_clear(&half_w); miv_clear(&zpk); miv_clear(&qpk); miv_clear(&one); miv_clear(&two_q);
            }
        } else {
            if (mpfr_cmp(mu->lo, mid_iv.hi) >= 0) {
                mpfr_set(mu_q.lo, mu->lo, MPFR_RNDD); mpfr_set(mu_q.hi, mu->lo, MPFR_RNDU);
                rc = miv_norm_slab(out, u_d, 0, v_d, 0, &mu_q, sig, vmode, prec, erfc_cnt, exp_cnt);
            } else {
                Miv span, half_w, zpk, qpk, one, two_q;
                miv_init(&span, prec); miv_init(&half_w, prec); miv_init(&zpk, prec);
                miv_init(&qpk, prec); miv_init(&one, prec); miv_init(&two_q, prec);
                miv_set_pt_d(&one, 1.0); miv_sub(&span, &v_iv, &u_iv);
                mpfr_div_2ui(half_w.hi, span.hi, 1, MPFR_RNDU); mpfr_set(half_w.lo, half_w.hi, MPFR_RNDD);
                mpfr_div(zpk.hi, half_w.hi, sig->lo, MPFR_RNDU);
                rc = miv_q_pos_pt(&qpk, zpk.hi, vmode, prec, erfc_cnt, exp_cnt);
                if (rc == R252_OK) {
                    mpfr_mul_2ui(two_q.lo, qpk.lo, 1, MPFR_RNDD);
                    mpfr_sub(out->hi, one.hi, two_q.lo, MPFR_RNDU);
                    mpfr_min(out->hi, out->hi, one.hi, MPFR_RNDU);
                }
                miv_clear(&span); miv_clear(&half_w); miv_clear(&zpk); miv_clear(&qpk); miv_clear(&one); miv_clear(&two_q);
            }
        }
        mpfr_set_zero(out->lo, 1);
        if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
        miv_clear(&mu_q); miv_clear(&u_iv); miv_clear(&v_iv); miv_clear(&mid_iv);
        return rc;
    }

    /* Fixed/point-mu inner helper avoiding dependency when mu is non-point */
    int rc = R252_OK;
    if (mpfr_cmp(mu->lo, mu->hi) == 0) {
        if (mpfr_cmp(&u_iv.lo[0], mu->hi) >= 0) {
            Miv nu, nv, zu, zv, qu, qv;
            miv_init(&nu, prec); miv_init(&nv, prec); miv_init(&zu, prec); miv_init(&zv, prec);
            miv_init(&qu, prec); miv_init(&qv, prec);
            miv_sub(&nu, &u_iv, mu); miv_sub(&nv, &v_iv, mu);
            rc = miv_div(&zu, &nu, sig);
            if (rc == R252_OK) rc = miv_div(&zv, &nv, sig);
            if (rc == R252_OK) rc = miv_q_pos_iv(&qu, &zu, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) rc = miv_q_pos_iv(&qv, &zv, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) {
                miv_sub(out, &qu, &qv);
                mpfr_t zr, one; mpfr_inits2(prec, zr, one, (mpfr_ptr)0);
                mpfr_set_zero(zr, 1); mpfr_set_d(one, 1.0, MPFR_RNDU);
                mpfr_max(out->lo, out->lo, zr, MPFR_RNDD); mpfr_min(out->hi, out->hi, one, MPFR_RNDU);
                if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
                mpfr_clears(zr, one, (mpfr_ptr)0);
            }
            miv_clear(&nu); miv_clear(&nv); miv_clear(&zu); miv_clear(&zv); miv_clear(&qu); miv_clear(&qv);
        } else if (mpfr_cmp(&v_iv.hi[0], mu->lo) <= 0) {
            Miv nv, nu, mzv, mzu, q2, q1;
            miv_init(&nv, prec); miv_init(&nu, prec); miv_init(&mzv, prec); miv_init(&mzu, prec);
            miv_init(&q2, prec); miv_init(&q1, prec);
            miv_sub(&nv, mu, &v_iv); miv_sub(&nu, mu, &u_iv);
            rc = miv_div(&mzv, &nv, sig);
            if (rc == R252_OK) rc = miv_div(&mzu, &nu, sig);
            if (rc == R252_OK) rc = miv_q_pos_iv(&q2, &mzv, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) rc = miv_q_pos_iv(&q1, &mzu, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) {
                miv_sub(out, &q2, &q1);
                mpfr_t zr, one; mpfr_inits2(prec, zr, one, (mpfr_ptr)0);
                mpfr_set_zero(zr, 1); mpfr_set_d(one, 1.0, MPFR_RNDU);
                mpfr_max(out->lo, out->lo, zr, MPFR_RNDD); mpfr_min(out->hi, out->hi, one, MPFR_RNDU);
                if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
                mpfr_clears(zr, one, (mpfr_ptr)0);
            }
            miv_clear(&nv); miv_clear(&nu); miv_clear(&mzv); miv_clear(&mzu); miv_clear(&q2); miv_clear(&q1);
        } else {
            Miv nu, nv, zu, zv, cu, cv;
            miv_init(&nu, prec); miv_init(&nv, prec); miv_init(&zu, prec); miv_init(&zv, prec);
            miv_init(&cu, prec); miv_init(&cv, prec);
            miv_sub(&nu, &u_iv, mu); miv_sub(&nv, &v_iv, mu);
            rc = miv_div(&zu, &nu, sig);
            if (rc == R252_OK) rc = miv_div(&zv, &nv, sig);
            if (rc == R252_OK) rc = miv_norm_cdf_iv(&cu, &zu, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) rc = miv_norm_cdf_iv(&cv, &zv, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) {
                miv_sub(out, &cv, &cu);
                mpfr_t zr, one; mpfr_inits2(prec, zr, one, (mpfr_ptr)0);
                mpfr_set_zero(zr, 1); mpfr_set_d(one, 1.0, MPFR_RNDU);
                mpfr_max(out->lo, out->lo, zr, MPFR_RNDD); mpfr_min(out->hi, out->hi, one, MPFR_RNDU);
                if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
                mpfr_clears(zr, one, (mpfr_ptr)0);
            }
            miv_clear(&nu); miv_clear(&nv); miv_clear(&zu); miv_clear(&zv); miv_clear(&cu); miv_clear(&cv);
        }
        miv_clear(&u_iv); miv_clear(&v_iv); miv_clear(&mid_iv);
        return rc;
    }

    Miv mu_l, mu_r, pl, pr;
    miv_init(&mu_l, prec); miv_init(&mu_r, prec); miv_init(&pl, prec); miv_init(&pr, prec);
    mpfr_set(mu_l.lo, mu->lo, MPFR_RNDD); mpfr_set(mu_l.hi, mu->lo, MPFR_RNDU);
    mpfr_set(mu_r.lo, mu->hi, MPFR_RNDD); mpfr_set(mu_r.hi, mu->hi, MPFR_RNDU);
    rc = miv_norm_slab(&pl, u_d, 0, v_d, 0, &mu_l, sig, vmode, prec, erfc_cnt, exp_cnt);
    if (rc == R252_OK) rc = miv_norm_slab(&pr, u_d, 0, v_d, 0, &mu_r, sig, vmode, prec, erfc_cnt, exp_cnt);
    if (rc == R252_OK) {
        mpfr_min(out->lo, pl.lo, pr.lo, MPFR_RNDD);
        if (mpfr_cmp(mu->hi, mid_iv.lo) <= 0) {
            mpfr_set(out->hi, pr.hi, MPFR_RNDU);
        } else if (mpfr_cmp(mu->lo, mid_iv.hi) >= 0) {
            mpfr_set(out->hi, pl.hi, MPFR_RNDU);
        } else {
            Miv span, half_w, zpk, qpk, one, two_q;
            miv_init(&span, prec); miv_init(&half_w, prec); miv_init(&zpk, prec);
            miv_init(&qpk, prec); miv_init(&one, prec); miv_init(&two_q, prec);
            miv_set_pt_d(&one, 1.0); miv_sub(&span, &v_iv, &u_iv);
            mpfr_div_2ui(half_w.hi, span.hi, 1, MPFR_RNDU);
            mpfr_div(zpk.hi, half_w.hi, sig->lo, MPFR_RNDU);
            rc = miv_q_pos_pt(&qpk, zpk.hi, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) {
                mpfr_mul_2ui(two_q.lo, qpk.lo, 1, MPFR_RNDD);
                mpfr_sub(out->hi, one.hi, two_q.lo, MPFR_RNDU);
                mpfr_min(out->hi, out->hi, one.hi, MPFR_RNDU);
            }
            miv_clear(&span); miv_clear(&half_w); miv_clear(&zpk); miv_clear(&qpk); miv_clear(&one); miv_clear(&two_q);
        }
        if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
    }
    miv_clear(&mu_l); miv_clear(&mu_r); miv_clear(&pl); miv_clear(&pr);
    miv_clear(&u_iv); miv_clear(&v_iv); miv_clear(&mid_iv);
    return rc;
}

static int miv_norm_pdf(Miv *out, const Miv *x, const Miv *mu, const Miv *var, mpfr_prec_t prec, long long *exp_cnt) {
    ensure_q_table(prec);
    VScratch *vs = get_vscratch(prec);
    int same_var = (vs->pdf_var_valid && mpfr_equal_p(var->lo, vs->pdf_last_var.lo) && mpfr_equal_p(var->hi, vs->pdf_last_var.hi));
    if (!same_var) {
        miv_mul_d(&vs->pdf_twov, var, 2.0);
        miv_mul(&vs->pdf_pv, &g_qtab.two_pi, var);
        int rc_s = miv_sqrt(&vs->pdf_den, &vs->pdf_pv);
        if (rc_s != R252_OK) return rc_s;
        miv_set(&vs->pdf_last_var, var);
        vs->pdf_var_valid = 1;
    }
    miv_sub(&vs->pdf_diff, x, mu); miv_sqr(&vs->pdf_d2, &vs->pdf_diff);
    int rc = miv_div(&vs->pdf_ratio, &vs->pdf_d2, &vs->pdf_twov);
    if (rc == R252_OK) {
        if (mpfr_cmp_d(vs->pdf_ratio.lo, 90.0) > 0) {
            mpfr_set_zero(vs->pdf_ex.lo, 1);
            mpfr_set(vs->pdf_ex.hi, g_qtab.exp_m90_hi, MPFR_RNDU);
        } else {
            miv_neg(&vs->pdf_arg, &vs->pdf_ratio); miv_exp(&vs->pdf_ex, &vs->pdf_arg, exp_cnt);
        }
        rc = miv_div(out, &vs->pdf_ex, &vs->pdf_den);
    }
    return rc;
}

/* Batch contiguous-partition Normal slabs sharing interior boundary knot evaluations */
static int miv_norm_partition_slabs(
    Miv *out, const double *u_cur, const double *v_cur, int n_cur,
    const Miv *mu, const Miv *sig, int vmode, mpfr_prec_t prec,
    long long *erfc_cnt, long long *exp_cnt
) {
    int lo_fin = mpfr_number_p(mu->lo) != 0;
    int hi_fin = mpfr_number_p(mu->hi) != 0;
    int contig = (n_cur >= 3 && (isinf(u_cur[0]) && u_cur[0] < 0.0) && (isinf(v_cur[n_cur - 1]) && v_cur[n_cur - 1] > 0.0));
    for (int i = 0; contig && i < n_cur - 1; ++i) {
        if (u_cur[i + 1] != v_cur[i]) contig = 0;
    }
    if (!contig || !lo_fin || !hi_fin) {
        for (int i = 0; i < n_cur; ++i) {
            int ui = isinf(u_cur[i]) && u_cur[i] < 0.0, vi = isinf(v_cur[i]) && v_cur[i] > 0.0;
            int rc = miv_norm_slab(&out[i], u_cur[i], ui, v_cur[i], vi, mu, sig, vmode, prec, erfc_cnt, exp_cnt);
            if (rc != R252_OK) return rc;
        }
        return R252_OK;
    }

    int is_pt = (mpfr_cmp(mu->lo, mu->hi) == 0);
    int n_edges = n_cur - 1;
    static _Thread_local struct {
        int cap_cur, cap_edges, init_scalars, init_const;
        mpfr_prec_t prec;
        Miv *pl, *pr, *qr;
        int *ir;
        Miv e_iv, diff_iv, z_iv, u_iv, v_iv, mid_iv, span, hw, zpk, qpk;
        mpfr_t q_ge_105_hi, inv_sq2pi, inv_sq2pi_lo;
    } sb = {0};

    if (!sb.init_const) {
        mpfr_init2(sb.q_ge_105_hi, 256);
        mpfr_init2(sb.inv_sq2pi, 256);
        mpfr_init2(sb.inv_sq2pi_lo, 256);
        mpfr_t c_t, c_sq2, c_pi, c_pi_hi;
        mpfr_inits2(256, c_t, c_sq2, c_pi, c_pi_hi, (mpfr_ptr)0);
        mpfr_set_d(c_t, 10.5, MPFR_RNDD);
        mpfr_set_d(c_sq2, 2.0, MPFR_RNDU);
        mpfr_sqrt(c_sq2, c_sq2, MPFR_RNDU);
        mpfr_div(c_t, c_t, c_sq2, MPFR_RNDD);
        mpfr_erfc(sb.q_ge_105_hi, c_t, MPFR_RNDU);
        mpfr_div_2ui(sb.q_ge_105_hi, sb.q_ge_105_hi, 1, MPFR_RNDU);
        mpfr_const_pi(c_pi, MPFR_RNDD);
        mpfr_mul_2ui(c_pi, c_pi, 1, MPFR_RNDD);
        mpfr_sqrt(c_pi, c_pi, MPFR_RNDD);
        mpfr_ui_div(sb.inv_sq2pi, 1, c_pi, MPFR_RNDU);
        mpfr_const_pi(c_pi_hi, MPFR_RNDU);
        mpfr_mul_2ui(c_pi_hi, c_pi_hi, 1, MPFR_RNDU);
        mpfr_sqrt(c_pi_hi, c_pi_hi, MPFR_RNDU);
        mpfr_ui_div(sb.inv_sq2pi_lo, 1, c_pi_hi, MPFR_RNDD);
        mpfr_clears(c_t, c_sq2, c_pi, c_pi_hi, (mpfr_ptr)0);
        sb.init_const = 1;
    }

    if (sb.init_scalars && sb.prec != prec) {
        miv_clear(&sb.e_iv); miv_clear(&sb.diff_iv); miv_clear(&sb.z_iv);
        miv_clear(&sb.u_iv); miv_clear(&sb.v_iv); miv_clear(&sb.mid_iv);
        miv_clear(&sb.span); miv_clear(&sb.hw); miv_clear(&sb.zpk); miv_clear(&sb.qpk);
        for (int i = 0; i < sb.cap_cur; ++i) { miv_clear(&sb.pl[i]); miv_clear(&sb.pr[i]); }
        for (int r = 0; r < sb.cap_edges; ++r) miv_clear(&sb.qr[r]);
        free(sb.pl); free(sb.pr); free(sb.qr); free(sb.ir);
        sb.pl = NULL; sb.pr = NULL; sb.qr = NULL; sb.ir = NULL;
        sb.cap_cur = 0; sb.cap_edges = 0; sb.init_scalars = 0;
    }
    if (!sb.init_scalars) {
        miv_init(&sb.e_iv, prec); miv_init(&sb.diff_iv, prec); miv_init(&sb.z_iv, prec);
        miv_init(&sb.u_iv, prec); miv_init(&sb.v_iv, prec); miv_init(&sb.mid_iv, prec);
        miv_init(&sb.span, prec); miv_init(&sb.hw, prec); miv_init(&sb.zpk, prec); miv_init(&sb.qpk, prec);
        sb.prec = prec; sb.init_scalars = 1;
    }
    if (n_cur > sb.cap_cur) {
        int old = sb.cap_cur, nc_cap = (n_cur > 64) ? n_cur + 16 : 64;
        sb.pl = (Miv *)realloc(sb.pl, (size_t)nc_cap * sizeof(Miv));
        sb.pr = (Miv *)realloc(sb.pr, (size_t)nc_cap * sizeof(Miv));
        if (!sb.pl || !sb.pr) return R252_ERR_MEM;
        for (int i = old; i < nc_cap; ++i) { miv_init(&sb.pl[i], prec); miv_init(&sb.pr[i], prec); }
        sb.cap_cur = nc_cap;
    }
    if (n_edges > sb.cap_edges) {
        int old = sb.cap_edges, ne_cap = (n_edges > 64) ? n_edges + 16 : 64;
        sb.qr = (Miv *)realloc(sb.qr, (size_t)ne_cap * sizeof(Miv));
        sb.ir = (int *)realloc(sb.ir, (size_t)ne_cap * sizeof(int));
        if (!sb.qr || !sb.ir) return R252_ERR_MEM;
        for (int r = old; r < ne_cap; ++r) miv_init(&sb.qr[r], prec);
        sb.cap_edges = ne_cap;
    }
    Miv *pl = sb.pl, *pr = is_pt ? NULL : sb.pr, *qr = sb.qr;
    int *ir = sb.ir;

    VScratch *vs = get_vscratch(prec);
    int rc = R252_OK;

    for (int pass = 0; pass < (is_pt ? 1 : 2) && rc == R252_OK; ++pass) {
        const mpfr_t *mp = (pass == 0) ? &mu->lo : &mu->hi;
        Miv *dst = (pass == 0) ? pl : pr;
        for (int r = 0; r < n_edges && rc == R252_OK; ++r) {
            miv_set_pt_d(&sb.e_iv, v_cur[r]);
            if (mpfr_cmp(sb.e_iv.lo, *mp) >= 0) {
                ir[r] = 1;
                mpfr_sub(sb.diff_iv.lo, sb.e_iv.lo, *mp, MPFR_RNDD);
                mpfr_sub(sb.diff_iv.hi, sb.e_iv.hi, *mp, MPFR_RNDU);
            } else {
                ir[r] = 0;
                mpfr_sub(sb.diff_iv.lo, *mp, sb.e_iv.hi, MPFR_RNDD);
                mpfr_sub(sb.diff_iv.hi, *mp, sb.e_iv.lo, MPFR_RNDU);
                mpfr_max(sb.diff_iv.lo, sb.diff_iv.lo, vs->zero, MPFR_RNDD);
                mpfr_max(sb.diff_iv.hi, sb.diff_iv.hi, sb.diff_iv.lo, MPFR_RNDU);
            }
            rc = miv_div(&sb.z_iv, &sb.diff_iv, sig);
            if (rc == R252_OK) {
                if (vmode != R252_VER_PURE_MPFR && mpfr_number_p(sb.z_iv.lo) && mpfr_number_p(sb.z_iv.hi)) {
                    if (mpfr_cmp_d(sb.z_iv.lo, 28.0) >= 0) {
                        mpfr_set_zero(qr[r].lo, 1);
                        mpfr_set(qr[r].hi, g_qtab.q_gt_28_hi, MPFR_RNDU);
                    } else if (mpfr_cmp_d(sb.z_iv.lo, 13.5) >= 0) {
                        mpfr_set_zero(qr[r].lo, 1);
                        mpfr_set(qr[r].hi, g_qtab.exp_m90_hi, MPFR_RNDU);
                    } else if (mpfr_cmp_d(sb.z_iv.lo, 10.5) >= 0) {
                        mpfr_set_zero(qr[r].lo, 1);
                        mpfr_set(qr[r].hi, sb.q_ge_105_hi, MPFR_RNDU);
                    } else if (mpfr_cmp_d(sb.z_iv.lo, 8.5) >= 0 && mpfr_number_p(sb.z_iv.hi)) {
                        /* Classical Mills bracket: phi(z)*z/(z^2+1) < Q(z) < phi(z)/z for all z > 0 */
                        mpfr_sqr(vs->tmp1, sb.z_iv.lo, MPFR_RNDD);
                        mpfr_mul_d(vs->tmp1, vs->tmp1, -0.5, MPFR_RNDU);
                        mpfr_exp(vs->tmp1, vs->tmp1, MPFR_RNDU);
                        if (exp_cnt) (*exp_cnt)++;
                        mpfr_mul(vs->tmp1, vs->tmp1, sb.inv_sq2pi, MPFR_RNDU);
                        mpfr_div(qr[r].hi, vs->tmp1, sb.z_iv.lo, MPFR_RNDU);
                        mpfr_sqr(vs->tmp1, sb.z_iv.hi, MPFR_RNDU);
                        mpfr_mul_d(vs->tmp2, vs->tmp1, -0.5, MPFR_RNDD);
                        mpfr_exp(vs->tmp2, vs->tmp2, MPFR_RNDD);
                        if (exp_cnt) (*exp_cnt)++;
                        mpfr_add_ui(vs->tmp1, vs->tmp1, 1, MPFR_RNDU);
                        mpfr_mul(vs->tmp2, vs->tmp2, sb.z_iv.hi, MPFR_RNDD);
                        mpfr_mul(vs->tmp2, vs->tmp2, sb.inv_sq2pi_lo, MPFR_RNDD);
                        mpfr_div(qr[r].lo, vs->tmp2, vs->tmp1, MPFR_RNDD);
                    } else {
                        mpfr_sub(vs->tmp1, sb.z_iv.hi, sb.z_iv.lo, MPFR_RNDU);
                        mpfr_add_d(vs->tmp2, sb.z_iv.lo, 1.0, MPFR_RNDU);
                        mpfr_mul_d(vs->tmp2, vs->tmp2, 1e-22, MPFR_RNDD);
                        if (mpfr_sgn(vs->tmp1) >= 0 && mpfr_cmp(vs->tmp1, vs->tmp2) <= 0) {
                            rc = miv_q_pos_pt(&qr[r], sb.z_iv.lo, vmode, prec, erfc_cnt, exp_cnt);
                            if (rc == R252_OK && mpfr_sgn(vs->tmp1) > 0) {
                                mpfr_mul_d(vs->tmp2, vs->tmp1, 0.4, MPFR_RNDU);
                                mpfr_sub(qr[r].lo, qr[r].lo, vs->tmp2, MPFR_RNDD);
                                mpfr_max(qr[r].lo, qr[r].lo, vs->zero, MPFR_RNDD);
                            }
                        } else {
                            rc = miv_q_pos_iv(&qr[r], &sb.z_iv, vmode, prec, erfc_cnt, exp_cnt);
                        }
                    }
                } else {
                    rc = miv_q_pos_iv(&qr[r], &sb.z_iv, vmode, prec, erfc_cnt, exp_cnt);
                }
            }
        }
        if (rc != R252_OK) break;
        if (ir[0]) {
            mpfr_sub(dst[0].lo, vs->one, qr[0].hi, MPFR_RNDD);
            mpfr_sub(dst[0].hi, vs->one, qr[0].lo, MPFR_RNDU);
        } else {
            miv_set(&dst[0], &qr[0]);
        }
        mpfr_max(dst[0].lo, dst[0].lo, vs->zero, MPFR_RNDD);
        mpfr_min(dst[0].hi, dst[0].hi, vs->one, MPFR_RNDU);
        if (mpfr_cmp(dst[0].lo, dst[0].hi) > 0) mpfr_set(dst[0].hi, dst[0].lo, MPFR_RNDU);

        for (int i = 1; i < n_cur - 1; ++i) {
            if (ir[i - 1]) {
                miv_sub(&dst[i], &qr[i - 1], &qr[i]);
            } else if (!ir[i]) {
                miv_sub(&dst[i], &qr[i], &qr[i - 1]);
            } else {
                mpfr_sub(vs->tmp1, vs->one, qr[i - 1].hi, MPFR_RNDD);
                mpfr_sub(dst[i].lo, vs->tmp1, qr[i].hi, MPFR_RNDD);
                mpfr_sub(vs->tmp2, vs->one, qr[i - 1].lo, MPFR_RNDU);
                mpfr_sub(dst[i].hi, vs->tmp2, qr[i].lo, MPFR_RNDU);
            }
            mpfr_max(dst[i].lo, dst[i].lo, vs->zero, MPFR_RNDD);
            mpfr_min(dst[i].hi, dst[i].hi, vs->one, MPFR_RNDU);
            if (mpfr_cmp(dst[i].lo, dst[i].hi) > 0) mpfr_set(dst[i].hi, dst[i].lo, MPFR_RNDU);
        }

        if (ir[n_edges - 1]) {
            miv_set(&dst[n_cur - 1], &qr[n_edges - 1]);
        } else {
            mpfr_sub(dst[n_cur - 1].lo, vs->one, qr[n_edges - 1].hi, MPFR_RNDD);
            mpfr_sub(dst[n_cur - 1].hi, vs->one, qr[n_edges - 1].lo, MPFR_RNDU);
        }
        mpfr_max(dst[n_cur - 1].lo, dst[n_cur - 1].lo, vs->zero, MPFR_RNDD);
        mpfr_min(dst[n_cur - 1].hi, dst[n_cur - 1].hi, vs->one, MPFR_RNDU);
        if (mpfr_cmp(dst[n_cur - 1].lo, dst[n_cur - 1].hi) > 0) mpfr_set(dst[n_cur - 1].hi, dst[n_cur - 1].lo, MPFR_RNDU);
    }

    if (rc == R252_OK) {
        if (is_pt) {
            for (int i = 0; i < n_cur; ++i) miv_set(&out[i], &pl[i]);
        } else {
            mpfr_min(out[0].lo, pl[0].lo, pr[0].lo, MPFR_RNDD);
            mpfr_max(out[0].hi, pl[0].hi, pr[0].hi, MPFR_RNDU);
            mpfr_min(out[n_cur - 1].lo, pl[n_cur - 1].lo, pr[n_cur - 1].lo, MPFR_RNDD);
            mpfr_max(out[n_cur - 1].hi, pl[n_cur - 1].hi, pr[n_cur - 1].hi, MPFR_RNDU);
            for (int i = 1; i < n_cur - 1 && rc == R252_OK; ++i) {
                mpfr_min(out[i].lo, pl[i].lo, pr[i].lo, MPFR_RNDD);
                miv_set_pt_d(&sb.u_iv, u_cur[i]); miv_set_pt_d(&sb.v_iv, v_cur[i]);
                miv_add(&sb.mid_iv, &sb.u_iv, &sb.v_iv);
                mpfr_div_2ui(sb.mid_iv.lo, sb.mid_iv.lo, 1, MPFR_RNDD);
                mpfr_div_2ui(sb.mid_iv.hi, sb.mid_iv.hi, 1, MPFR_RNDU);
                if (mpfr_cmp(mu->hi, sb.mid_iv.lo) <= 0) {
                    mpfr_set(out[i].hi, pr[i].hi, MPFR_RNDU);
                } else if (mpfr_cmp(mu->lo, sb.mid_iv.hi) >= 0) {
                    mpfr_set(out[i].hi, pl[i].hi, MPFR_RNDU);
                } else {
                    miv_sub(&sb.span, &sb.v_iv, &sb.u_iv);
                    mpfr_div_2ui(sb.hw.hi, sb.span.hi, 1, MPFR_RNDU);
                    mpfr_div(sb.zpk.hi, sb.hw.hi, sig->lo, MPFR_RNDU);
                    rc = miv_q_pos_pt(&sb.qpk, sb.zpk.hi, vmode, prec, erfc_cnt, exp_cnt);
                    if (rc == R252_OK) {
                        mpfr_mul_2ui(vs->tmp1, sb.qpk.lo, 1, MPFR_RNDD);
                        mpfr_sub(out[i].hi, vs->one, vs->tmp1, MPFR_RNDU);
                        mpfr_min(out[i].hi, out[i].hi, vs->one, MPFR_RNDU);
                    }
                }
                if (mpfr_cmp(out[i].lo, out[i].hi) > 0) mpfr_set(out[i].hi, out[i].lo, MPFR_RNDU);
            }
        }
    }

    return rc;
}

static int miv_quad_range(Miv *out, const Miv *c2, const Miv *c1, const Miv *c0, double u_d, double v_d, mpfr_prec_t prec) {
    Miv u, v, xst, cl, ch, xv, res, two_c2, neg_c1, t1, t2;
    miv_init(&u, prec); miv_init(&v, prec); miv_init(&xst, prec); miv_init(&cl, prec);
    miv_init(&ch, prec); miv_init(&xv, prec); miv_init(&res, prec);
    miv_init(&two_c2, prec); miv_init(&neg_c1, prec); miv_init(&t1, prec); miv_init(&t2, prec);
    miv_set_pt_d(&u, u_d); miv_set_pt_d(&v, v_d);

    mpfr_t mn, mx; mpfr_inits2(prec, mn, mx, (mpfr_ptr)0);
    const Miv *pts[2] = { &u, &v };
    for (int k = 0; k < 2; ++k) {
        miv_sqr(&t2, pts[k]); miv_mul(&t2, c2, &t2); miv_mul(&t1, c1, pts[k]);
        miv_add(&res, &t2, &t1); miv_add(&res, &res, c0);
        if (k == 0) { mpfr_set(mn, res.lo, MPFR_RNDD); mpfr_set(mx, res.hi, MPFR_RNDU); }
        else { mpfr_min(mn, mn, res.lo, MPFR_RNDD); mpfr_max(mx, mx, res.hi, MPFR_RNDU); }
    }
    if (mpfr_sgn(c2->hi) < 0 || mpfr_sgn(c2->lo) > 0) {
        miv_neg(&neg_c1, c1); miv_mul_d(&two_c2, c2, 2.0);
        if (miv_div(&xst, &neg_c1, &two_c2) == R252_OK) {
            mpfr_max(cl.lo, u.lo, xst.lo, MPFR_RNDD); mpfr_min(ch.hi, v.hi, xst.hi, MPFR_RNDU);
            if (mpfr_cmp(cl.lo, ch.hi) <= 0) {
                mpfr_set(xv.lo, cl.lo, MPFR_RNDD); mpfr_set(xv.hi, ch.hi, MPFR_RNDU);
                miv_sqr(&t2, &xv); miv_mul(&t2, c2, &t2); miv_mul(&t1, c1, &xv);
                miv_add(&res, &t2, &t1); miv_add(&res, &res, c0);
                mpfr_min(mn, mn, res.lo, MPFR_RNDD); mpfr_max(mx, mx, res.hi, MPFR_RNDU);
            }
        } else {
            miv_set_d(&xv, u_d, v_d);
            miv_sqr(&t2, &xv); miv_mul(&t2, c2, &t2); miv_mul(&t1, c1, &xv);
            miv_add(&res, &t2, &t1); miv_add(&res, &res, c0);
            mpfr_min(mn, mn, res.lo, MPFR_RNDD); mpfr_max(mx, mx, res.hi, MPFR_RNDU);
        }
    } else {
        miv_set_d(&xv, u_d, v_d);
        miv_sqr(&t2, &xv); miv_mul(&t2, c2, &t2); miv_mul(&t1, c1, &xv);
        miv_add(&res, &t2, &t1); miv_add(&res, &res, c0);
        mpfr_min(mn, mn, res.lo, MPFR_RNDD); mpfr_max(mx, mx, res.hi, MPFR_RNDU);
    }
    mpfr_set(out->lo, mn, MPFR_RNDD); mpfr_set(out->hi, mx, MPFR_RNDU);
    mpfr_clears(mn, mx, (mpfr_ptr)0);
    miv_clear(&u); miv_clear(&v); miv_clear(&xst); miv_clear(&cl); miv_clear(&ch);
    miv_clear(&xv); miv_clear(&res); miv_clear(&two_c2); miv_clear(&neg_c1); miv_clear(&t1); miv_clear(&t2);
    return R252_OK;
}

/* ============================================================================
 * Softmax Gate Bounds & Audited Simplex Check
 * ============================================================================ */

static int audit_simplex_interval(const Miv *p_arr, int n, long long *simplex_checks) {
    if (simplex_checks) (*simplex_checks)++;
    mpfr_t sl, sh; mpfr_prec_t prec = mpfr_get_prec(p_arr[0].lo);
    mpfr_inits2(prec, sl, sh, (mpfr_ptr)0);
    mpfr_set_zero(sl, 1); mpfr_set_zero(sh, 1);
    for (int i = 0; i < n; ++i) {
        if (mpfr_nan_p(p_arr[i].lo) || mpfr_nan_p(p_arr[i].hi) ||
            mpfr_sgn(p_arr[i].lo) < 0 || mpfr_cmp(p_arr[i].lo, p_arr[i].hi) > 0) {
            mpfr_clears(sl, sh, (mpfr_ptr)0);
            return R252_ERR_SIMPLEX;
        }
        mpfr_add(sl, sl, p_arr[i].lo, MPFR_RNDD);
        mpfr_add(sh, sh, p_arr[i].hi, MPFR_RNDU);
    }
    if (mpfr_cmp_d(sl, 1.0) > 0 || mpfr_cmp_d(sh, 1.0) < 0) {
        mpfr_clears(sl, sh, (mpfr_ptr)0);
        return R252_ERR_SIMPLEX;
    }
    mpfr_clears(sl, sh, (mpfr_ptr)0);
    return R252_OK;
}

static int audit_partitions(const int *n_cells_step, const double *pu, const double *pv, int T, int *out_off, int *out_tot, int *out_max_n) {
    if (!n_cells_step || !pu || !pv || !out_off || !out_tot || !out_max_n) return R252_ERR_INVALID_INPUT;
    int tot = 0, mx = 0;
    for (int t = 0; t < T; ++t) {
        int nc = n_cells_step[t];
        if (nc < 3 || nc > R252_MAX_CELLS_STEP) return R252_ERR_INVALID_INPUT;
        const double *us = pu + tot, *vs = pv + tot;
        if (!(isinf(us[0]) && us[0] < 0.0) || !(isinf(vs[nc - 1]) && vs[nc - 1] > 0.0)) return R252_ERR_INVALID_INPUT;
        for (int i = 0; i < nc; ++i) {
            if (!(us[i] < vs[i])) return R252_ERR_INVALID_INPUT;
            if (i + 1 < nc && (!isfinite(vs[i]) || us[i + 1] != vs[i])) return R252_ERR_INVALID_INPUT;
        }
        out_off[t] = tot;
        tot += nc;
        if (nc > mx) mx = nc;
    }
    *out_tot = tot;
    *out_max_n = mx;
    return R252_OK;
}

static int normalize_pz0(const double *pz, int K, Miv *out, mpfr_prec_t prec, long long *sc) {
    Miv tot, w; miv_init(&tot, prec); miv_init(&w, prec);
    miv_set_pt_d(&tot, 0.0);
    for (int k = 0; k < K; ++k) {
        if (!isfinite(pz[k]) || pz[k] < 0.0) { miv_clear(&tot); miv_clear(&w); return R252_ERR_INVALID_INPUT; }
        miv_set_pt_d(&w, pz[k]); miv_add(&tot, &tot, &w);
    }
    if (mpfr_sgn(tot.lo) <= 0) { miv_clear(&tot); miv_clear(&w); return R252_ERR_DOMAIN; }
    for (int k = 0; k < K; ++k) {
        miv_set_pt_d(&w, pz[k]);
        miv_div(&out[k], &w, &tot);
        mpfr_t zr, one; mpfr_inits2(prec, zr, one, (mpfr_ptr)0);
        mpfr_set_zero(zr, 1); mpfr_set_d(one, 1.0, MPFR_RNDU);
        mpfr_max(out[k].lo, out[k].lo, zr, MPFR_RNDD); mpfr_min(out[k].hi, out[k].hi, one, MPFR_RNDU);
        mpfr_clears(zr, one, (mpfr_ptr)0);
    }
    miv_clear(&tot); miv_clear(&w);
    return audit_simplex_interval(out, K, sc);
}

static int miv_softmax_point(Miv *out, const Miv *x, const Miv *k_iv, const Miv *b_iv, int K, mpfr_prec_t prec, long long *exp_cnt) {
    Miv lgs[R252_MAX_K], exps[R252_MAX_K], sum, tmp;
    miv_init(&sum, prec); miv_init(&tmp, prec);
    mpfr_t mx; mpfr_init2(mx, prec);
    for (int m = 0; m < K; ++m) {
        miv_init(&lgs[m], prec); miv_init(&exps[m], prec);
        miv_mul(&tmp, &k_iv[m], x); miv_add(&lgs[m], &tmp, &b_iv[m]);
        if (m == 0 || mpfr_cmp(lgs[m].hi, mx) > 0) mpfr_set(mx, lgs[m].hi, MPFR_RNDU);
    }
    miv_set_pt_d(&sum, 0.0);
    for (int m = 0; m < K; ++m) {
        Miv sh; miv_init(&sh, prec);
        mpfr_sub(sh.lo, lgs[m].lo, mx, MPFR_RNDD); mpfr_sub(sh.hi, lgs[m].hi, mx, MPFR_RNDU);
        miv_exp(&exps[m], &sh, exp_cnt); miv_add(&sum, &sum, &exps[m]);
        miv_clear(&sh);
    }
    mpfr_t zr, one; mpfr_inits2(prec, zr, one, (mpfr_ptr)0); mpfr_set_zero(zr, 1); mpfr_set_d(one, 1.0, MPFR_RNDU);
    int rc = R252_OK;
    for (int m = 0; m < K && rc == R252_OK; ++m) {
        rc = miv_div(&out[m], &exps[m], &sum);
        mpfr_max(out[m].lo, out[m].lo, zr, MPFR_RNDD); mpfr_min(out[m].hi, out[m].hi, one, MPFR_RNDU);
        if (mpfr_cmp(out[m].lo, out[m].hi) > 0) mpfr_set(out[m].hi, out[m].lo, MPFR_RNDU);
    }
    mpfr_clears(mx, zr, one, (mpfr_ptr)0); miv_clear(&sum); miv_clear(&tmp);
    for (int m = 0; m < K; ++m) { miv_clear(&lgs[m]); miv_clear(&exps[m]); }
    return rc;
}

static int miv_softmax_cell(Miv *pi_out, double u_d, int u_inf, double v_d, int v_inf, const Miv *k_iv, const Miv *b_iv, int K, mpfr_prec_t prec, long long *exp_cnt) {
    if (u_inf && v_inf) {
        for (int m = 0; m < K; ++m) miv_set_d(&pi_out[m], 0.0, 1.0);
        return R252_OK;
    }
    if (u_inf || v_inf) {
        Miv pt_x; miv_init(&pt_x, prec); miv_set_pt_d(&pt_x, u_inf ? v_d : u_d);
        mpfr_t s_lo, s_hi, zr, one; mpfr_inits2(prec, s_lo, s_hi, zr, one, (mpfr_ptr)0);
        mpfr_set_zero(zr, 1); mpfr_set_d(one, 1.0, MPFR_RNDU);
        for (int m = 0; m < K; ++m) {
            mpfr_set_d(s_lo, 1.0, MPFR_RNDD); mpfr_set_d(s_hi, 1.0, MPFR_RNDU);
            int shi_inf = 0;
            for (int r = 0; r < K; ++r) {
                if (r == m) continue;
                Miv dk, db, val, ex; miv_init(&dk, prec); miv_init(&db, prec); miv_init(&val, prec); miv_init(&ex, prec);
                miv_sub(&dk, &k_iv[r], &k_iv[m]); miv_sub(&db, &b_iv[r], &b_iv[m]);
                miv_mul(&val, &dk, &pt_x); miv_add(&val, &val, &db);
                if (u_inf) {
                    if (mpfr_sgn(dk.lo) < 0) shi_inf = 1;
                    else { miv_exp(&ex, &val, exp_cnt); mpfr_add(s_hi, s_hi, ex.hi, MPFR_RNDU); }
                    if (mpfr_sgn(dk.hi) <= 0) {
                        miv_exp(&ex, (mpfr_sgn(dk.lo) == 0 && mpfr_sgn(dk.hi) == 0) ? &db : &val, exp_cnt);
                        mpfr_add(s_lo, s_lo, ex.lo, MPFR_RNDD);
                    }
                } else {
                    if (mpfr_sgn(dk.hi) > 0) shi_inf = 1;
                    else { miv_exp(&ex, &val, exp_cnt); mpfr_add(s_hi, s_hi, ex.hi, MPFR_RNDU); }
                    if (mpfr_sgn(dk.lo) >= 0) {
                        miv_exp(&ex, (mpfr_sgn(dk.lo) == 0 && mpfr_sgn(dk.hi) == 0) ? &db : &val, exp_cnt);
                        mpfr_add(s_lo, s_lo, ex.lo, MPFR_RNDD);
                    }
                }
                miv_clear(&dk); miv_clear(&db); miv_clear(&val); miv_clear(&ex);
            }
            if (shi_inf) mpfr_set_zero(pi_out[m].lo, 1);
            else mpfr_ui_div(pi_out[m].lo, 1, s_hi, MPFR_RNDD);
            mpfr_ui_div(pi_out[m].hi, 1, s_lo, MPFR_RNDU);
            mpfr_max(pi_out[m].lo, pi_out[m].lo, zr, MPFR_RNDD); mpfr_min(pi_out[m].hi, pi_out[m].hi, one, MPFR_RNDU);
            if (mpfr_cmp(pi_out[m].lo, pi_out[m].hi) > 0) mpfr_set(pi_out[m].hi, pi_out[m].lo, MPFR_RNDU);
        }
        mpfr_clears(s_lo, s_hi, zr, one, (mpfr_ptr)0); miv_clear(&pt_x);
        return R252_OK;
    }

    Miv x_iv, u_pt, v_pt, l_iv[R252_MAX_K], one, pu[R252_MAX_K], pv[R252_MAX_K];
    miv_init(&x_iv, prec); miv_init(&u_pt, prec); miv_init(&v_pt, prec); miv_init(&one, prec);
    miv_set_d(&x_iv, u_d, v_d); miv_set_pt_d(&u_pt, u_d); miv_set_pt_d(&v_pt, v_d); miv_set_pt_d(&one, 1.0);
    for (int m = 0; m < K; ++m) {
        miv_init(&l_iv[m], prec); miv_init(&pu[m], prec); miv_init(&pv[m], prec);
        Miv tmp; miv_init(&tmp, prec); miv_mul(&tmp, &k_iv[m], &x_iv); miv_add(&l_iv[m], &tmp, &b_iv[m]);
        miv_clear(&tmp);
    }
    mpfr_t zr, one_d; mpfr_inits2(prec, zr, one_d, (mpfr_ptr)0); mpfr_set_zero(zr, 1); mpfr_set_d(one_d, 1.0, MPFR_RNDU);
    for (int m = 0; m < K; ++m) {
        Miv ex, diff, sum_iv; miv_init(&ex, prec); miv_init(&diff, prec); miv_init(&sum_iv, prec);
        miv_set_pt_d(&sum_iv, 1.0); int ov = 0;
        for (int r = 0; r < K; ++r) {
            if (r == m) continue;
            miv_sub(&diff, &l_iv[r], &l_iv[m]);
            if (mpfr_cmp_d(diff.hi, 1000.0) > 0) ov = 1;
            miv_exp(&ex, &diff, exp_cnt); miv_add(&sum_iv, &sum_iv, &ex);
        }
        if (ov) { mpfr_set_zero(pi_out[m].lo, 1); mpfr_ui_div(pi_out[m].hi, 1, sum_iv.lo, MPFR_RNDU); }
        else miv_div(&pi_out[m], &one, &sum_iv);
        mpfr_max(pi_out[m].lo, pi_out[m].lo, zr, MPFR_RNDD); mpfr_min(pi_out[m].hi, pi_out[m].hi, one_d, MPFR_RNDU);
        miv_clear(&ex); miv_clear(&diff); miv_clear(&sum_iv);
    }

    int rc = miv_softmax_point(pu, &u_pt, k_iv, b_iv, K, prec, exp_cnt);
    if (rc == R252_OK) rc = miv_softmax_point(pv, &v_pt, k_iv, b_iv, K, prec, exp_cnt);
    if (rc == R252_OK) {
        mpfr_t c_lo; mpfr_init2(c_lo, prec);
        Miv dfu, dfv, fu, fv, fm, dfm, fl, dfl, fh, dfh, xp, trm, dk, db, arg, ex, prd, sp, sn, t1, t2, flb, pub;
        miv_init(&dfu, prec); miv_init(&dfv, prec); miv_init(&fu, prec); miv_init(&fv, prec);
        miv_init(&fm, prec); miv_init(&dfm, prec); miv_init(&fl, prec); miv_init(&dfl, prec);
        miv_init(&fh, prec); miv_init(&dfh, prec); miv_init(&xp, prec); miv_init(&trm, prec);
        miv_init(&dk, prec); miv_init(&db, prec); miv_init(&arg, prec); miv_init(&ex, prec); miv_init(&prd, prec);
        miv_init(&sp, prec); miv_init(&sn, prec); miv_init(&t1, prec); miv_init(&t2, prec); miv_init(&flb, prec); miv_init(&pub, prec);

        #define EVAL_F_DF(XV, FO, DFO) do { \
            miv_set_pt_d(&xp, (XV)); miv_set_pt_d(&(FO), 0.0); miv_set_pt_d(&(DFO), 0.0); \
            for (int jj = 0; jj < K; ++jj) { \
                if (jj == m) continue; \
                miv_sub(&dk, &k_iv[jj], &k_iv[m]); miv_sub(&db, &b_iv[jj], &b_iv[m]); \
                miv_mul(&trm, &dk, &xp); miv_add(&arg, &trm, &db); \
                if (mpfr_cmp_d(arg.hi, 1000.0) > 0) { miv_set_pt_d(&(FO), INFINITY); miv_set_d(&(DFO), -INFINITY, INFINITY); break; } \
                miv_exp(&ex, &arg, exp_cnt); miv_add(&(FO), &(FO), &ex); miv_mul(&prd, &dk, &ex); miv_add(&(DFO), &(DFO), &prd); \
            } \
        } while (0)

        for (int m = 0; m < K; ++m) {
            mpfr_min(c_lo, pu[m].lo, pv[m].lo, MPFR_RNDD);
            mpfr_max(pi_out[m].lo, pi_out[m].lo, c_lo, MPFR_RNDD);
            double lx = u_d, hx = v_d;
            EVAL_F_DF(u_d, fu, dfu); EVAL_F_DF(v_d, fv, dfv);
            if (mpfr_number_p(dfu.lo) && mpfr_number_p(dfv.hi)) {
                if (mpfr_sgn(dfu.lo) >= 0) mpfr_min(pi_out[m].hi, pi_out[m].hi, pu[m].hi, MPFR_RNDU);
                else if (mpfr_sgn(dfv.hi) <= 0) mpfr_min(pi_out[m].hi, pi_out[m].hi, pv[m].hi, MPFR_RNDU);
                else {
                    for (int it = 0; it < 28; ++it) {
                        double mid = 0.5 * (lx + hx); if (mid <= lx || mid >= hx) break;
                        EVAL_F_DF(mid, fm, dfm);
                        if (mpfr_number_p(dfm.hi) && mpfr_sgn(dfm.hi) <= 0) lx = mid;
                        else if (mpfr_number_p(dfm.lo) && mpfr_sgn(dfm.lo) >= 0) hx = mid;
                        else break;
                    }
                    EVAL_F_DF(lx, fl, dfl); EVAL_F_DF(hx, fh, dfh);
                    if (mpfr_number_p(fl.lo) && mpfr_number_p(dfl.lo) && mpfr_number_p(fh.lo) && mpfr_number_p(dfh.hi)) {
                        { mpfr_t lxm, hxm, dh; mpfr_inits2(prec, lxm, hxm, dh, (mpfr_ptr)0);
                          mpfr_set_d(lxm, lx, MPFR_RNDN); mpfr_set_d(hxm, hx, MPFR_RNDN);
                          mpfr_sub(dh, hxm, lxm, MPFR_RNDU);
                          mpfr_set_zero(sp.lo, 1); mpfr_set(sp.hi, dh, MPFR_RNDU);
                          mpfr_neg(sn.lo, dh, MPFR_RNDD); mpfr_set_zero(sn.hi, 1);
                          mpfr_clears(lxm, hxm, dh, (mpfr_ptr)0); }
                        miv_mul(&t1, &dfl, &sp); miv_add(&t1, &fl, &t1);
                        miv_mul(&t2, &dfh, &sn); miv_add(&t2, &fh, &t2);
                        mpfr_max(flb.lo, t1.lo, t2.lo, MPFR_RNDD); mpfr_max(flb.lo, flb.lo, zr, MPFR_RNDD);
                        mpfr_add_ui(flb.lo, flb.lo, 1, MPFR_RNDD);
                        mpfr_ui_div(pub.hi, 1, flb.lo, MPFR_RNDU);
                        mpfr_min(pi_out[m].hi, pi_out[m].hi, pub.hi, MPFR_RNDU);
                    }
                }
            }
            mpfr_max(pi_out[m].hi, pi_out[m].hi, pi_out[m].lo, MPFR_RNDU);
        }
        #undef EVAL_F_DF
        mpfr_clear(c_lo);
        miv_clear(&dfu); miv_clear(&dfv); miv_clear(&fu); miv_clear(&fv); miv_clear(&fm); miv_clear(&dfm);
        miv_clear(&fl); miv_clear(&dfl); miv_clear(&fh); miv_clear(&dfh); miv_clear(&xp); miv_clear(&trm);
        miv_clear(&dk); miv_clear(&db); miv_clear(&arg); miv_clear(&ex); miv_clear(&prd);
        miv_clear(&sp); miv_clear(&sn); miv_clear(&t1); miv_clear(&t2); miv_clear(&flb); miv_clear(&pub);
    }
    mpfr_clears(zr, one_d, (mpfr_ptr)0); miv_clear(&x_iv); miv_clear(&u_pt); miv_clear(&v_pt); miv_clear(&one);
    for (int m = 0; m < K; ++m) { miv_clear(&l_iv[m]); miv_clear(&pu[m]); miv_clear(&pv[m]); }
    return rc;
}

static int miv_softmax_cell_dual(Miv *pi_mid, Miv *pi_box, Miv *dpi_box, double u_d, double v_d, const Miv *k_iv, const Miv *b_iv, int K, mpfr_prec_t prec, long long *exp_cnt) {
    Miv x_mid; miv_init(&x_mid, prec); miv_set_pt_d(&x_mid, 0.5 * (u_d + v_d));
    int rc = miv_softmax_point(pi_mid, &x_mid, k_iv, b_iv, K, prec, exp_cnt);
    if (rc == R252_OK) rc = miv_softmax_cell(pi_box, u_d, 0, v_d, 0, k_iv, b_iv, K, prec, exp_cnt);
    if (rc == R252_OK) {
        if (K == 2) {
            Miv one, quarter, om, p_end, prod_u, prod_v, g_iv, dk;
            miv_init(&one, prec); miv_init(&quarter, prec); miv_init(&om, prec);
            miv_init(&p_end, prec); miv_init(&prod_u, prec); miv_init(&prod_v, prec); miv_init(&g_iv, prec); miv_init(&dk, prec);
            miv_set_pt_d(&one, 1.0); miv_set_pt_d(&quarter, 0.25);
            mpfr_sub(om.lo, one.lo, pi_box[0].lo, MPFR_RNDD); mpfr_sub(om.hi, one.hi, pi_box[0].lo, MPFR_RNDU);
            mpfr_mul(prod_u.lo, pi_box[0].lo, om.lo, MPFR_RNDD); mpfr_mul(prod_u.hi, pi_box[0].lo, om.hi, MPFR_RNDU);
            mpfr_sub(om.lo, one.lo, pi_box[0].hi, MPFR_RNDD); mpfr_sub(om.hi, one.hi, pi_box[0].hi, MPFR_RNDU);
            mpfr_mul(prod_v.lo, pi_box[0].hi, om.lo, MPFR_RNDD); mpfr_mul(prod_v.hi, pi_box[0].hi, om.hi, MPFR_RNDU);
            mpfr_min(g_iv.lo, prod_u.lo, prod_v.lo, MPFR_RNDD);
            if (mpfr_cmp_d(pi_box[0].lo, 0.5) <= 0 && mpfr_cmp_d(pi_box[0].hi, 0.5) >= 0) {
                mpfr_set(g_iv.hi, quarter.hi, MPFR_RNDU);
            } else {
                mpfr_max(g_iv.hi, prod_u.hi, prod_v.hi, MPFR_RNDU);
            }
            miv_sub(&dk, &k_iv[0], &k_iv[1]);
            miv_mul(&dpi_box[0], &g_iv, &dk);
            miv_neg(&dpi_box[1], &dpi_box[0]);
            miv_clear(&one); miv_clear(&quarter); miv_clear(&om); miv_clear(&p_end);
            miv_clear(&prod_u); miv_clear(&prod_v); miv_clear(&g_iv); miv_clear(&dk);
        } else {
            Miv u_pt, v_pt, pu[R252_MAX_K], pv[R252_MAX_K], kbar, term;
            miv_init(&u_pt, prec); miv_init(&v_pt, prec); miv_init(&kbar, prec); miv_init(&term, prec);
            miv_set_pt_d(&u_pt, u_d); miv_set_pt_d(&v_pt, v_d);
            for (int r = 0; r < K; ++r) { miv_init(&pu[r], prec); miv_init(&pv[r], prec); }
            rc = miv_softmax_point(pu, &u_pt, k_iv, b_iv, K, prec, exp_cnt);
            if (rc == R252_OK) rc = miv_softmax_point(pv, &v_pt, k_iv, b_iv, K, prec, exp_cnt);
            if (rc == R252_OK) {
                mpfr_t kb_l, kb_h; mpfr_inits2(prec, kb_l, kb_h, (mpfr_ptr)0);
                mpfr_set_zero(kb_l, 1); mpfr_set_zero(kb_h, 1);
                for (int r = 0; r < K; ++r) {
                    miv_mul(&term, &k_iv[r], &pu[r]); mpfr_add(kb_l, kb_l, term.lo, MPFR_RNDD);
                    miv_mul(&term, &k_iv[r], &pv[r]); mpfr_add(kb_h, kb_h, term.hi, MPFR_RNDU);
                }
                mpfr_set(kbar.lo, kb_l, MPFR_RNDD); mpfr_set(kbar.hi, kb_h, MPFR_RNDU);
                if (mpfr_cmp(kbar.lo, kbar.hi) > 0) mpfr_set(kbar.hi, kbar.lo, MPFR_RNDU);
                for (int m = 0; m < K; ++m) {
                    miv_sub(&term, &k_iv[m], &kbar);
                    miv_mul(&dpi_box[m], &pi_box[m], &term);
                }
                mpfr_clears(kb_l, kb_h, (mpfr_ptr)0);
            }
            for (int r = 0; r < K; ++r) { miv_clear(&pu[r]); miv_clear(&pv[r]); }
            miv_clear(&u_pt); miv_clear(&v_pt); miv_clear(&kbar); miv_clear(&term);
        }
    }
    miv_clear(&x_mid);
    return rc;
}

/* Pure-MPFR Knapsack Lagrangian Bound with Simplex Audit + Proven IEEE-754 Auxiliary Weak-Duality */
typedef struct { double val; int idx; } VKnapItem;
static int v_cmp_item(const void *a, const void *b) {
    double da = ((const VKnapItem *)a)->val, db = ((const VKnapItem *)b)->val;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}
static inline void v_sort_items(VKnapItem *arr, int n) {
    if (n <= 64) {
        for (int i = 1; i < n; ++i) {
            VKnapItem key = arr[i];
            int j = i - 1;
            while (j >= 0 && arr[j].val > key.val) {
                arr[j + 1] = arr[j];
                --j;
            }
            arr[j + 1] = key;
        }
    } else {
        qsort(arr, (size_t)n, sizeof(VKnapItem), v_cmp_item);
    }
}
static inline double knap_pad_dn(double v) { return v - (fabs(v) * 2e-15 + 1e-305); }
static inline double knap_pad_up(double v) { return v + (fabs(v) * 2e-15 + 1e-305); }

static int miv_knapsack_bound_ex(
    Miv *out, int n, const Miv *v_arr, const Miv *p_arr, mpfr_prec_t prec, long long *sc,
    int do_simplex_audit, int allow_ieee_aux
) {
    int rc = R252_OK;
    if (do_simplex_audit) {
        rc = audit_simplex_interval(p_arr, n, sc);
        if (rc != R252_OK) return rc;
    }
    VScratch *vs = get_vscratch(prec);
    int all_zero = 1;
    mpfr_set_zero(vs->ks_sl, 1);
    for (int i = 0; i < n; ++i) {
        if (all_zero && (mpfr_sgn(v_arr[i].lo) != 0 || mpfr_sgn(v_arr[i].hi) != 0)) all_zero = 0;
        if (mpfr_nan_p(v_arr[i].lo) || mpfr_nan_p(v_arr[i].hi) || mpfr_cmp(v_arr[i].lo, v_arr[i].hi) > 0) {
            return R252_ERR_INVERTED_INTERVAL;
        }
        mpfr_add(vs->ks_sl, vs->ks_sl, p_arr[i].lo, MPFR_RNDD);
    }
    if (all_zero) { miv_set_pt_d(out, 0.0); return R252_OK; }

    double vl_d[R252_MAX_CELLS_STEP], vh_d[R252_MAX_CELLS_STEP];
    VKnapItem il[R252_MAX_CELLS_STEP], ih[R252_MAX_CELLS_STEP];
    double vmax = 0.0;
    int can_ieee = 0; (void)allow_ieee_aux;
    for (int i = 0; i < n; ++i) {
        double vli = mpfr_get_d(v_arr[i].lo, MPFR_RNDD);
        double vhi = mpfr_get_d(v_arr[i].hi, MPFR_RNDU);
        vl_d[i] = vli; vh_d[i] = vhi;
        il[i].idx = i; il[i].val = vli;
        ih[i].idx = i; ih[i].val = vhi;
        if (can_ieee) {
            double av = fmax(fabs(vli), fabs(vhi));
            if (!isfinite(av) || av > 1e140) can_ieee = 0;
            else if (av > vmax) vmax = av;
        }
    }
    if (can_ieee && vmax > 0.0 && vmax < 1e-180) can_ieee = 0;

    v_sort_items(il, n);
    v_sort_items(ih, n);

    double rem = 1.0 - mpfr_get_d(vs->ks_sl, MPFR_RNDN);
    if (rem < 0.0) rem = 0.0;
    double r1 = rem; int k_min = il[n - 1].idx;
    double pl_d[R252_MAX_CELLS_STEP], ph_d[R252_MAX_CELLS_STEP];
    for (int i = 0; i < n; ++i) {
        double pli = mpfr_get_d(p_arr[i].lo, MPFR_RNDD);
        double phi = mpfr_get_d(p_arr[i].hi, MPFR_RNDU);
        if (pli < 0.0) pli = 0.0;
        if (phi > 1.0) phi = 1.0;
        if (!isfinite(pli) || !isfinite(phi)) can_ieee = 0;
        pl_d[i] = pli; ph_d[i] = phi;
    }
    for (int r = 0; r < n; ++r) {
        int idx = il[r].idx;
        double cap = ph_d[idx] - pl_d[idx];
        if (r1 <= cap + 1e-18) { k_min = idx; break; }
        r1 -= cap;
    }
    double r2 = rem; int k_max = ih[0].idx;
    for (int r = n - 1; r >= 0; --r) {
        int idx = ih[r].idx;
        double cap = ph_d[idx] - pl_d[idx];
        if (r2 <= cap + 1e-18) { k_max = idx; break; }
        r2 -= cap;
    }

    if (can_ieee) {
        double lam_lo = vl_d[k_min];
        double lam_hi = vh_d[k_max];
        if (isfinite(lam_lo) && isfinite(lam_hi)) {
            double acc_lo = lam_lo;
            double acc_hi = lam_hi;
            for (int i = 0; i < n; ++i) {
                if (pl_d[i] == 0.0 && ph_d[i] == 0.0) continue;
                double d_lo = knap_pad_dn(vl_d[i] - lam_lo);
                double t_lo = knap_pad_dn(((d_lo >= 0.0) ? pl_d[i] : ph_d[i]) * d_lo);
                acc_lo = knap_pad_dn(acc_lo + t_lo);
                double d_hi = knap_pad_up(vh_d[i] - lam_hi);
                double t_hi = knap_pad_up(((d_hi >= 0.0) ? ph_d[i] : pl_d[i]) * d_hi);
                acc_hi = knap_pad_up(acc_hi + t_hi);
            }
            if (isfinite(acc_lo) && isfinite(acc_hi) && acc_lo <= acc_hi) {
                mpfr_set_d(out->lo, acc_lo, MPFR_RNDD);
                mpfr_set_d(out->hi, acc_hi, MPFR_RNDU);
                return R252_OK;
            }
        }
    }

    mpfr_set(vs->ks_lam.lo, v_arr[k_min].lo, MPFR_RNDD); mpfr_set(vs->ks_lam.hi, v_arr[k_min].lo, MPFR_RNDU);
    if (!mpfr_number_p(vs->ks_lam.lo)) miv_set_pt_d(&vs->ks_lam, 0.0);
    mpfr_set(vs->ks_acc, vs->ks_lam.lo, MPFR_RNDD);
    for (int i = 0; i < n; ++i) {
        if (mpfr_sgn(p_arr[i].lo) == 0 && mpfr_sgn(p_arr[i].hi) == 0 && mpfr_number_p(v_arr[i].lo)) continue;
        miv_sub(&vs->ks_diff, &v_arr[i], &vs->ks_lam);
        miv_mul(&vs->ks_term, &vs->ks_diff, &p_arr[i]);
        mpfr_add(vs->ks_acc, vs->ks_acc, vs->ks_term.lo, MPFR_RNDD);
    }
    mpfr_set(out->lo, vs->ks_acc, MPFR_RNDD);

    mpfr_set(vs->ks_lam.lo, v_arr[k_max].hi, MPFR_RNDD); mpfr_set(vs->ks_lam.hi, v_arr[k_max].hi, MPFR_RNDU);
    if (!mpfr_number_p(vs->ks_lam.hi)) miv_set_pt_d(&vs->ks_lam, 0.0);
    mpfr_set(vs->ks_acc, vs->ks_lam.hi, MPFR_RNDU);
    for (int i = 0; i < n; ++i) {
        if (mpfr_sgn(p_arr[i].lo) == 0 && mpfr_sgn(p_arr[i].hi) == 0 && mpfr_number_p(v_arr[i].hi)) continue;
        miv_sub(&vs->ks_diff, &v_arr[i], &vs->ks_lam);
        miv_mul(&vs->ks_term, &vs->ks_diff, &p_arr[i]);
        mpfr_add(vs->ks_acc, vs->ks_acc, vs->ks_term.hi, MPFR_RNDU);
    }
    mpfr_set(out->hi, vs->ks_acc, MPFR_RNDU);

    if (mpfr_cmp(out->lo, out->hi) > 0) return R252_ERR_INVERTED_INTERVAL;
    return R252_OK;
}

static inline int miv_knapsack_bound(Miv *out, int n, const Miv *v_arr, const Miv *p_arr, mpfr_prec_t prec, long long *sc) {
    return miv_knapsack_bound_ex(out, n, v_arr, p_arr, prec, sc, 1, 0);
}

/* ============================================================================
 * Step Tensors & Analytical Tail Residuals
 * ============================================================================ */

typedef struct {
    int n_prev;
    int n_cur;
    Miv *W_lik;      /* K * n_prev */
    Miv *P_post;     /* K * n_prev * n_cur */
    Miv *K_prob;     /* K * n_prev * n_cur */
    Miv *a_cells;    /* K * n_cur */
    Miv *Kr1_tail;   /* K * n_prev * 2 */
    Miv *W_mid;      /* K * n_prev (aff) */
    Miv *dW_dx;      /* K * n_prev (aff) */
    Miv *P_mid;      /* K * n_prev * n_cur (aff) */
    Miv *M1_mid;     /* K * n_prev * n_cur (aff) */
    Miv *pdf_edges;  /* K * n_prev * (n_cur - 1) (aff) */
    Miv *dE_pos;     /* K * n_prev * n_cur (aff) */
    Miv *dE_neg;     /* K * n_prev * n_cur (aff) */
} StepTensor;

static void free_step_tensor(StepTensor *st, int K) {
    if (!st) return;
    size_t skp = (size_t)K * (size_t)st->n_prev;
    size_t skc = (size_t)K * (size_t)st->n_cur;
    size_t skpc = skp * (size_t)st->n_cur;
    size_t skpe = skp * (size_t)(st->n_cur - 1);
    if (st->W_lik) { for (size_t i = 0; i < skp; ++i) miv_clear(&st->W_lik[i]); free(st->W_lik); }
    if (st->P_post) { for (size_t i = 0; i < skpc; ++i) miv_clear(&st->P_post[i]); free(st->P_post); }
    if (st->K_prob) { for (size_t i = 0; i < skpc; ++i) miv_clear(&st->K_prob[i]); free(st->K_prob); }
    if (st->a_cells) { for (size_t i = 0; i < skc; ++i) miv_clear(&st->a_cells[i]); free(st->a_cells); }
    if (st->Kr1_tail) { for (size_t i = 0; i < skp * 2; ++i) miv_clear(&st->Kr1_tail[i]); free(st->Kr1_tail); }
    if (st->W_mid) { for (size_t i = 0; i < skp; ++i) miv_clear(&st->W_mid[i]); free(st->W_mid); }
    if (st->dW_dx) { for (size_t i = 0; i < skp; ++i) miv_clear(&st->dW_dx[i]); free(st->dW_dx); }
    if (st->P_mid) { for (size_t i = 0; i < skpc; ++i) miv_clear(&st->P_mid[i]); free(st->P_mid); }
    if (st->M1_mid) { for (size_t i = 0; i < skpc; ++i) miv_clear(&st->M1_mid[i]); free(st->M1_mid); }
    if (st->pdf_edges) { for (size_t i = 0; i < skpe; ++i) miv_clear(&st->pdf_edges[i]); free(st->pdf_edges); }
    if (st->dE_pos) { for (size_t i = 0; i < skpc; ++i) miv_clear(&st->dE_pos[i]); free(st->dE_pos); }
    if (st->dE_neg) { for (size_t i = 0; i < skpc; ++i) miv_clear(&st->dE_neg[i]); free(st->dE_neg); }
    memset(st, 0, sizeof(*st));
}

static inline void miv_set_shifted_y(Miv *y_iv, double y_t, double delta_a, double delta_b, mpfr_prec_t prec) {
    if (delta_a == 0.0 && delta_b == 0.0) {
        miv_set_pt_d(y_iv, y_t);
        return;
    }
    Miv y_pt, d_iv;
    miv_init(&y_pt, prec); miv_init(&d_iv, prec);
    miv_set_pt_d(&y_pt, y_t);
    if (delta_a == delta_b) miv_set_pt_d(&d_iv, delta_a);
    else miv_set_d(&d_iv, delta_a, delta_b);
    miv_sub(y_iv, &y_pt, &d_iv);
    miv_clear(&y_pt); miv_clear(&d_iv);
}


/* Independent MPFR-128 directed-rounding exact unimodal bounds on
   w_t(m; s) = prod_{j=0}^{d_aux-1} N(y_{t,j}; mu_{m,j}, s * r_{m,j}) over s in [s_a, s_b]. */
static int miv_eval_aux_1d_gauss(
    Miv *out, const Miv *e2, const Miv *r_iv, const Miv *s_iv, mpfr_prec_t prec, long long *exp_cnt
) {
    Miv sr, two_sr, two_pi_sr, sq, inv_sq, neg_arg, ex;
    miv_init(&sr, prec); miv_init(&two_sr, prec); miv_init(&two_pi_sr, prec);
    miv_init(&sq, prec); miv_init(&inv_sq, prec); miv_init(&neg_arg, prec); miv_init(&ex, prec);
    miv_mul(&sr, s_iv, r_iv);
    miv_mul_d(&two_sr, &sr, 2.0);
    miv_mul(&two_pi_sr, &g_qtab.two_pi, &sr);
    int rc = miv_sqrt(&sq, &two_pi_sr);
    Miv one_iv; miv_init(&one_iv, prec); miv_set_pt_d(&one_iv, 1.0);
    if (rc == R252_OK) rc = miv_div(&inv_sq, &one_iv, &sq);
    if (rc == R252_OK) rc = miv_div(&neg_arg, e2, &two_sr);
    if (rc == R252_OK) {
        Miv neg; miv_init(&neg, prec);
        miv_neg(&neg, &neg_arg);
        miv_exp(&ex, &neg, exp_cnt);
        miv_mul(out, &inv_sq, &ex);
        if (mpfr_sgn(out->lo) < 0) mpfr_set_zero(out->lo, 1);
        miv_clear(&neg);
    }
    miv_clear(&sr); miv_clear(&two_sr); miv_clear(&two_pi_sr);
    miv_clear(&sq); miv_clear(&inv_sq); miv_clear(&neg_arg); miv_clear(&ex); miv_clear(&one_iv);
    return rc;
}

static int miv_compute_aux_step_weights(
    int t, int K, const Miv *s_iv, mpfr_prec_t prec, Miv *w_out, long long *exp_cnt
) {
    if (g_aux_invalid) return R252_ERR_INVALID_INPUT;
    if (!g_aux_enabled) return R252_OK;
    if (t < 0 || t >= g_aux_T || K != g_aux_K) return R252_ERR_INVALID_INPUT;
    Miv sa_pt, sb_pt, yj, muj, diff, e2, rj, s_star, fa, fb, fstar, sstar_clamped, prod, tmp;
    miv_init(&sa_pt, prec); miv_init(&sb_pt, prec);
    miv_init(&yj, prec); miv_init(&muj, prec); miv_init(&diff, prec); miv_init(&e2, prec);
    miv_init(&rj, prec); miv_init(&s_star, prec); miv_init(&fa, prec); miv_init(&fb, prec);
    miv_init(&fstar, prec); miv_init(&sstar_clamped, prec); miv_init(&prod, prec); miv_init(&tmp, prec);
    mpfr_set(sa_pt.lo, s_iv->lo, MPFR_RNDD); mpfr_set(sa_pt.hi, s_iv->lo, MPFR_RNDU);
    mpfr_set(sb_pt.lo, s_iv->hi, MPFR_RNDD); mpfr_set(sb_pt.hi, s_iv->hi, MPFR_RNDU);

    int rc = R252_OK;
    for (int m = 0; m < K && rc == R252_OK; ++m) {
        miv_set_pt_d(&prod, 1.0);
        for (int j = 0; j < g_aux_d && rc == R252_OK; ++j) {
            miv_set_pt_d(&yj, g_aux_y[t * g_aux_d + j]);
            miv_set_pt_d(&muj, g_aux_mu[m * g_aux_d + j]);
            miv_set_pt_d(&rj, g_aux_r[m * g_aux_d + j]);
            miv_sub(&diff, &yj, &muj);
            miv_sqr(&e2, &diff);
            rc = miv_eval_aux_1d_gauss(&fa, &e2, &rj, &sa_pt, prec, exp_cnt);
            if (rc == R252_OK) {
                if (mpfr_equal_p(s_iv->lo, s_iv->hi)) {
                    miv_set(&fb, &fa);
                } else {
                    rc = miv_eval_aux_1d_gauss(&fb, &e2, &rj, &sb_pt, prec, exp_cnt);
                }
            }
            if (rc == R252_OK) {
                /* Unimodal in s: min is ALWAYS at endpoint s_a or s_b */
                mpfr_min(tmp.lo, fa.lo, fb.lo, MPFR_RNDD);
                mpfr_max(tmp.hi, fa.hi, fb.hi, MPFR_RNDU);
                /* Check if stationary point s* = e^2 / r can lie strictly inside (s_a, s_b) */
                if (!mpfr_equal_p(s_iv->lo, s_iv->hi)) {
                    rc = miv_div(&s_star, &e2, &rj);
                    if (rc == R252_OK && mpfr_cmp(s_star.hi, s_iv->lo) > 0 && mpfr_cmp(s_star.lo, s_iv->hi) < 0) {
                        mpfr_max(sstar_clamped.lo, s_star.lo, s_iv->lo, MPFR_RNDD);
                        mpfr_min(sstar_clamped.hi, s_star.hi, s_iv->hi, MPFR_RNDU);
                        if (mpfr_cmp(sstar_clamped.lo, sstar_clamped.hi) <= 0) {
                            rc = miv_eval_aux_1d_gauss(&fstar, &e2, &rj, &sstar_clamped, prec, exp_cnt);
                            if (rc == R252_OK) mpfr_max(tmp.hi, tmp.hi, fstar.hi, MPFR_RNDU);
                        }
                    }
                }
            }
            if (rc == R252_OK) {
                Miv next_p; miv_init(&next_p, prec);
                miv_mul(&next_p, &prod, &tmp);
                miv_set(&prod, &next_p);
                miv_clear(&next_p);
            }
        }
        miv_set(&w_out[m], &prod);
    }

    miv_clear(&sa_pt); miv_clear(&sb_pt); miv_clear(&yj); miv_clear(&muj);
    miv_clear(&diff); miv_clear(&e2); miv_clear(&rj); miv_clear(&s_star);
    miv_clear(&fa); miv_clear(&fb); miv_clear(&fstar); miv_clear(&sstar_clamped);
    miv_clear(&prod); miv_clear(&tmp);
    return rc;
}

static int compute_step_tensor(
    const R252Model1D *model, double y_t, double delta_a, double delta_b,
    const double *up, const double *vp, int n_prev,
    const double *uc, const double *vc, int n_cur,
    const Miv *s_iv, int compute_taylor, int compute_affine, uint32_t eff_mode_mask,
    int vmode, mpfr_prec_t prec, StepTensor *st,
    long long *simplex_checks, long long *tail_checks, long long *erfc_cnt, long long *exp_cnt
) {
    memset(st, 0, sizeof(*st));
    st->n_prev = n_prev; st->n_cur = n_cur;
    int K = model->K;
    size_t skp = (size_t)K * (size_t)n_prev, skc = (size_t)K * (size_t)n_cur;
    size_t skpc = skp * (size_t)n_cur, skpe = skp * (size_t)(n_cur - 1);

    st->W_lik = (Miv *)malloc(skp * sizeof(Miv));
    st->P_post = (Miv *)malloc(skpc * sizeof(Miv));
    st->K_prob = (Miv *)malloc(skpc * sizeof(Miv));
    if (compute_taylor) {
        st->a_cells = (Miv *)malloc(skc * sizeof(Miv));
        st->Kr1_tail = (Miv *)malloc(skp * 2 * sizeof(Miv));
    }
    if (compute_affine) {
        st->W_mid = (Miv *)malloc(skp * sizeof(Miv));
        st->dW_dx = (Miv *)malloc(skp * sizeof(Miv));
        st->P_mid = (Miv *)malloc(skpc * sizeof(Miv));
        st->M1_mid = (Miv *)malloc(skpc * sizeof(Miv));
        st->pdf_edges = (Miv *)malloc(skpe * sizeof(Miv));
        st->dE_pos = (Miv *)malloc(skpc * sizeof(Miv));
        st->dE_neg = (Miv *)malloc(skpc * sizeof(Miv));
    }
    if (!st->W_lik || !st->P_post || !st->K_prob ||
        (compute_taylor && (!st->a_cells || !st->Kr1_tail)) ||
        (compute_affine && (!st->W_mid || !st->dW_dx || !st->P_mid || !st->M1_mid || !st->pdf_edges || !st->dE_pos || !st->dE_neg))) {
        free_step_tensor(st, K); return R252_ERR_MEM;
    }
    for (size_t i = 0; i < skp; ++i) {
        miv_init(&st->W_lik[i], prec);
        if (compute_affine) { miv_init(&st->W_mid[i], prec); miv_init(&st->dW_dx[i], prec); }
    }
    for (size_t i = 0; i < skpc; ++i) {
        miv_init(&st->P_post[i], prec); miv_init(&st->K_prob[i], prec);
        if (compute_affine) {
            miv_init(&st->P_mid[i], prec); miv_init(&st->M1_mid[i], prec);
            miv_init(&st->dE_pos[i], prec); miv_init(&st->dE_neg[i], prec);
        }
    }
    if (compute_taylor) {
        for (size_t i = 0; i < skc; ++i) miv_init(&st->a_cells[i], prec);
        for (size_t i = 0; i < skp * 2; ++i) miv_init(&st->Kr1_tail[i], prec);
    }
    if (compute_affine) for (size_t i = 0; i < skpe; ++i) miv_init(&st->pdf_edges[i], prec);

    ensure_q_table(prec);
    int rc = R252_OK;
    Miv y_iv, two_s_iv, two_s2_iv, inv_e_iv, two_over_e, sixteen_over_e2, one_iv;
    Miv aux_w[R252_MAX_K];
    for (int mk = 0; mk < K; ++mk) { miv_init(&aux_w[mk], prec); miv_set_pt_d(&aux_w[mk], 1.0); }
    if (g_aux_enabled) {
        int rc_aux = miv_compute_aux_step_weights(g_aux_cur_t, K, s_iv, prec, aux_w, exp_cnt);
        if (rc_aux != R252_OK) {
            for (int mk = 0; mk < K; ++mk) miv_clear(&aux_w[mk]);
            free_step_tensor(st, K);
            return rc_aux;
        }
    }
    miv_init(&y_iv, prec); miv_init(&two_s_iv, prec); miv_init(&two_s2_iv, prec);
    miv_init(&inv_e_iv, prec); miv_init(&two_over_e, prec); miv_init(&sixteen_over_e2, prec); miv_init(&one_iv, prec);
    miv_set_shifted_y(&y_iv, y_t, delta_a, delta_b, prec); miv_set_pt_d(&one_iv, 1.0);
    miv_mul_d(&two_s_iv, s_iv, 2.0); miv_sqr(&two_s2_iv, &two_s_iv);
    { Miv ev, e2; miv_init(&ev, prec); miv_init(&e2, prec); miv_exp(&ev, &one_iv, exp_cnt); miv_div(&inv_e_iv, &one_iv, &ev);
      miv_mul_d(&two_over_e, &inv_e_iv, 2.0); miv_sqr(&e2, &inv_e_iv); miv_mul_d(&sixteen_over_e2, &e2, 16.0);
      miv_clear(&ev); miv_clear(&e2); }

    Miv sq_s, sq_2, sq_2s; miv_init(&sq_s, prec); miv_init(&sq_2, prec); miv_init(&sq_2s, prec);
    rc = miv_sqrt(&sq_s, s_iv);
    if (rc == R252_OK) { Miv two_iv; miv_init(&two_iv, prec); miv_set_pt_d(&two_iv, 2.0); rc = miv_sqrt(&sq_2, &two_iv); miv_clear(&two_iv); }
    if (rc == R252_OK) miv_mul(&sq_2s, &sq_s, &sq_2);

    mpfr_t zero_z, ph_s, nh_s; mpfr_inits2(prec, zero_z, ph_s, nh_s, (mpfr_ptr)0); mpfr_set_zero(zero_z, 1);
    Miv pdf_me_buf[R252_MAX_CELLS_STEP], xr_s, xb_s, dm_t_s, ediff_s, p1_s, p2_s;
    if (compute_affine) {
        for (int r = 0; r < n_cur - 1; ++r) miv_init(&pdf_me_buf[r], prec);
        miv_init(&xr_s, prec); miv_init(&xb_s, prec); miv_init(&dm_t_s, prec);
        miv_init(&ediff_s, prec); miv_init(&p1_s, prec); miv_init(&p2_s, prec);
    }

    for (int m = 0; m < K && rc == R252_OK; ++m) {
        int mode_aff = compute_affine && (((eff_mode_mask >> m) & 1U) != 0U);
        Miv am, cm, qm, rm, Cm, dm, v_obs, C2, C2q, S_inn, v_star, sig_star, kg, one_mkC, ymd, kg_ymd;
        miv_init(&am, prec); miv_init(&cm, prec); miv_init(&qm, prec); miv_init(&rm, prec); miv_init(&Cm, prec); miv_init(&dm, prec);
        miv_init(&v_obs, prec); miv_init(&C2, prec); miv_init(&C2q, prec); miv_init(&S_inn, prec);
        miv_init(&v_star, prec); miv_init(&sig_star, prec); miv_init(&kg, prec); miv_init(&one_mkC, prec);
        miv_init(&ymd, prec); miv_init(&kg_ymd, prec);
        miv_set_pt_d(&am, model->a[m]); miv_set_pt_d(&cm, model->c[m]); miv_set_pt_d(&qm, model->q[m]);
        miv_set_pt_d(&rm, model->r[m]); miv_set_pt_d(&Cm, model->C_obs[m]); miv_set_pt_d(&dm, model->d_obs[m]);

        miv_mul(&v_obs, s_iv, &rm); miv_sqr(&C2, &Cm); miv_mul(&C2q, &C2, &qm); miv_add(&S_inn, &C2q, &v_obs);
        { Miv num; miv_init(&num, prec); miv_mul(&num, &qm, &v_obs); rc = miv_div(&v_star, &num, &S_inn); miv_clear(&num); }
        if (rc == R252_OK) rc = miv_sqrt(&sig_star, &v_star);
        if (rc == R252_OK) { Miv num; miv_init(&num, prec); miv_mul(&num, &qm, &Cm); rc = miv_div(&kg, &num, &S_inn); miv_clear(&num); }
        if (rc == R252_OK) rc = miv_div(&one_mkC, &v_obs, &S_inn);
        miv_sub(&ymd, &y_iv, &dm); miv_mul(&kg_ymd, &kg, &ymd);

        Miv nmax; miv_init(&nmax, prec);
        if (mode_aff && rc == R252_OK) {
            Miv pt0; miv_init(&pt0, prec); miv_set_pt_d(&pt0, 0.0);
            rc = miv_norm_pdf(&nmax, &pt0, &pt0, &v_star, prec, exp_cnt);
            miv_clear(&pt0);
        }

        Miv v_obs2, S_inn2, sig_star2, kg2, one_mkC2, kg_ymd2;
        miv_init(&v_obs2, prec); miv_init(&S_inn2, prec); miv_init(&sig_star2, prec);
        miv_init(&kg2, prec); miv_init(&one_mkC2, prec); miv_init(&kg_ymd2, prec);
        if (compute_taylor && model->C_obs[m] != 0.0 && rc == R252_OK) {
            miv_mul_d(&v_obs2, &v_obs, 2.0); miv_add(&S_inn2, &C2q, &v_obs2);
            Miv vs2, num; miv_init(&vs2, prec); miv_init(&num, prec);
            miv_mul(&num, &qm, &v_obs2); rc = miv_div(&vs2, &num, &S_inn2);
            if (rc == R252_OK) rc = miv_sqrt(&sig_star2, &vs2);
            miv_mul(&num, &qm, &Cm);
            if (rc == R252_OK) rc = miv_div(&kg2, &num, &S_inn2);
            if (rc == R252_OK) rc = miv_div(&one_mkC2, &v_obs2, &S_inn2);
            miv_mul(&kg_ymd2, &kg2, &ymd);
            miv_clear(&vs2); miv_clear(&num);
        }

        if (compute_taylor && rc == R252_OK) {
            Miv qA, qC, qE, t2; miv_init(&qA, prec); miv_init(&qC, prec); miv_init(&qE, prec); miv_init(&t2, prec);
            rc = miv_div(&qA, &C2, &rm);
            miv_mul(&t2, &Cm, &ymd); miv_mul_d(&t2, &t2, -2.0);
            if (rc == R252_OK) rc = miv_div(&qC, &t2, &rm);
            miv_sqr(&t2, &ymd);
            if (rc == R252_OK) rc = miv_div(&qE, &t2, &rm);
            for (int i = 0; i < n_cur && rc == R252_OK; ++i) {
                int ui_inf = isinf(uc[i]) && uc[i] < 0.0, vi_inf = isinf(vc[i]) && vc[i] > 0.0;
                Miv *dst = &st->a_cells[m * n_cur + i];
                if (model->C_obs[m] == 0.0) {
                    miv_set(dst, &qE);
                    mpfr_max(dst->lo, dst->lo, zero_z, MPFR_RNDD); mpfr_max(dst->hi, dst->hi, dst->lo, MPFR_RNDU);
                } else if (!ui_inf && !vi_inf) {
                    Miv x_iv, cx_iv, z_iv, z2_iv;
                    miv_init(&x_iv, prec); miv_init(&cx_iv, prec); miv_init(&z_iv, prec); miv_init(&z2_iv, prec);
                    miv_set_d(&x_iv, uc[i], vc[i]);
                    miv_mul(&cx_iv, &Cm, &x_iv);
                    miv_sub(&z_iv, &ymd, &cx_iv);
                    miv_sqr(&z2_iv, &z_iv);
                    rc = miv_div(dst, &z2_iv, &rm);
                    mpfr_max(dst->lo, dst->lo, zero_z, MPFR_RNDD); mpfr_max(dst->hi, dst->hi, dst->lo, MPFR_RNDU);
                    miv_clear(&x_iv); miv_clear(&cx_iv); miv_clear(&z_iv); miv_clear(&z2_iv);
                } else {
                    Miv x0; miv_init(&x0, prec); rc = miv_div(&x0, &ymd, &Cm);
                    mpfr_t mn_r; mpfr_init2(mn_r, prec); mpfr_set_zero(mn_r, 1);
                    if (ui_inf && !vi_inf && mpfr_cmp_d(x0.lo, vc[i]) > 0) {
                        Miv vr; miv_init(&vr, prec); rc = miv_quad_range(&vr, &qA, &qC, &qE, vc[i], vc[i], prec);
                        mpfr_max(mn_r, zero_z, vr.lo, MPFR_RNDD); miv_clear(&vr);
                    } else if (vi_inf && !ui_inf && mpfr_cmp_d(x0.hi, uc[i]) < 0) {
                        Miv vr; miv_init(&vr, prec); rc = miv_quad_range(&vr, &qA, &qC, &qE, uc[i], uc[i], prec);
                        mpfr_max(mn_r, zero_z, vr.lo, MPFR_RNDD); miv_clear(&vr);
                    }
                    mpfr_set(dst->lo, mn_r, MPFR_RNDD); mpfr_set_inf(dst->hi, 1);
                    mpfr_clear(mn_r); miv_clear(&x0);
                }
            }
            miv_clear(&qA); miv_clear(&qC); miv_clear(&qE); miv_clear(&t2);
        }

        for (int j = 0; j < n_prev && rc == R252_OK; ++j) {
            int uj_inf = isinf(up[j]) && up[j] < 0.0, vj_inf = isinf(vp[j]) && vp[j] > 0.0;
            Miv mu_pr, t_end; miv_init(&mu_pr, prec); miv_init(&t_end, prec);
            if (uj_inf || vj_inf) {
                if (model->a[m] == 0.0) miv_set(&mu_pr, &cm);
                else if (uj_inf && vj_inf) miv_set_d(&mu_pr, -INFINITY, INFINITY);
                else if (uj_inf) {
                    Miv vpiv; miv_init(&vpiv, prec); miv_set_pt_d(&vpiv, vp[j]);
                    miv_mul(&t_end, &am, &vpiv); miv_add(&t_end, &t_end, &cm);
                    mpfr_set_inf(mu_pr.lo, (model->a[m] > 0.0) ? -1 : 1);
                    if (model->a[m] > 0.0) { mpfr_set_inf(mu_pr.lo, -1); mpfr_set(mu_pr.hi, t_end.hi, MPFR_RNDU); }
                    else { mpfr_set(mu_pr.lo, t_end.lo, MPFR_RNDD); mpfr_set_inf(mu_pr.hi, 1); }
                    miv_clear(&vpiv);
                } else {
                    Miv upiv; miv_init(&upiv, prec); miv_set_pt_d(&upiv, up[j]);
                    miv_mul(&t_end, &am, &upiv); miv_add(&t_end, &t_end, &cm);
                    if (model->a[m] > 0.0) { mpfr_set(mu_pr.lo, t_end.lo, MPFR_RNDD); mpfr_set_inf(mu_pr.hi, 1); }
                    else { mpfr_set_inf(mu_pr.lo, -1); mpfr_set(mu_pr.hi, t_end.hi, MPFR_RNDU); }
                    miv_clear(&upiv);
                }
            } else {
                Miv x_iv, prod; miv_init(&x_iv, prec); miv_init(&prod, prec);
                miv_set_d(&x_iv, up[j], vp[j]); miv_mul(&prod, &am, &x_iv); miv_add(&mu_pr, &prod, &cm);
                miv_clear(&x_iv); miv_clear(&prod);
            }
            miv_clear(&t_end);

            /* Helper lambda-style block for W_lik and m_star at (S_in, sq_fac, one_mk, kg_y) */
            Miv m_star, m_star_mid, W_lik2, m_star2;
            miv_init(&m_star, prec); miv_init(&m_star_mid, prec); miv_init(&W_lik2, prec); miv_init(&m_star2, prec);

            #define CALC_W_MS(S_IN, SQ_FAC, ONE_MK, KG_Y, W_OUT, MS_OUT) do { \
                if (mpfr_nan_p(mu_pr.lo) || mpfr_nan_p(mu_pr.hi)) { rc = R252_ERR_MPFR_FLAG; } else if (!mpfr_number_p(mu_pr.lo) || !mpfr_number_p(mu_pr.hi)) { \
                    if (model->C_obs[m] == 0.0) { \
                        Miv rl; miv_init(&rl, prec); \
                        rc = miv_norm_pdf(&rl, &y_iv, &dm, &(S_IN), prec, exp_cnt); \
                        if (rc == R252_OK) miv_mul(&(W_OUT), &(SQ_FAC), &rl); \
                        miv_clear(&rl); \
                    } else { \
                        Miv rl, ep, yep; miv_init(&rl, prec); miv_init(&ep, prec); miv_init(&yep, prec); \
                        if (mpfr_number_p(mu_pr.lo)) { \
                            mpfr_set(ep.lo, mu_pr.lo, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.lo, MPFR_RNDU); \
                            miv_mul(&yep, &Cm, &ep); miv_add(&yep, &yep, &dm); \
                            int take_ep = (model->C_obs[m] > 0.0) ? (mpfr_cmp(y_iv.hi, yep.lo) < 0) : (mpfr_cmp(y_iv.lo, yep.hi) > 0); \
                            rc = miv_norm_pdf(&rl, &y_iv, take_ep ? &yep : &y_iv, &(S_IN), prec, exp_cnt); \
                        } else if (mpfr_number_p(mu_pr.hi)) { \
                            mpfr_set(ep.lo, mu_pr.hi, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.hi, MPFR_RNDU); \
                            miv_mul(&yep, &Cm, &ep); miv_add(&yep, &yep, &dm); \
                            int take_ep = (model->C_obs[m] > 0.0) ? (mpfr_cmp(y_iv.lo, yep.hi) > 0) : (mpfr_cmp(y_iv.hi, yep.lo) < 0); \
                            rc = miv_norm_pdf(&rl, &y_iv, take_ep ? &yep : &y_iv, &(S_IN), prec, exp_cnt); \
                        } else { \
                            rc = miv_norm_pdf(&rl, &y_iv, &y_iv, &(S_IN), prec, exp_cnt); \
                        } \
                        if (rc == R252_OK) { Miv tmp; miv_init(&tmp, prec); miv_mul(&tmp, &(SQ_FAC), &rl); mpfr_set_zero((W_OUT).lo, 1); mpfr_set((W_OUT).hi, tmp.hi, MPFR_RNDU); miv_clear(&tmp); } \
                        miv_clear(&rl); miv_clear(&ep); miv_clear(&yep); \
                    } \
                    mpfr_set_inf((MS_OUT).lo, -1); mpfr_set_inf((MS_OUT).hi, 1); \
                    if (mpfr_number_p(mu_pr.lo)) { \
                        Miv ep, t; miv_init(&ep, prec); miv_init(&t, prec); \
                        mpfr_set(ep.lo, mu_pr.lo, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.lo, MPFR_RNDU); \
                        miv_mul(&t, &(ONE_MK), &ep); miv_add(&t, &t, &(KG_Y)); \
                        mpfr_set((MS_OUT).lo, t.lo, MPFR_RNDD); miv_clear(&ep); miv_clear(&t); \
                    } else if (mpfr_number_p(mu_pr.hi)) { \
                        Miv ep, t; miv_init(&ep, prec); miv_init(&t, prec); \
                        mpfr_set(ep.lo, mu_pr.hi, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.hi, MPFR_RNDU); \
                        miv_mul(&t, &(ONE_MK), &ep); miv_add(&t, &t, &(KG_Y)); \
                        mpfr_set((MS_OUT).hi, t.hi, MPFR_RNDU); miv_clear(&ep); miv_clear(&t); \
                    } \
                } else { \
                    Miv yhp, p1, p2, l1, l2, l_rng, pk, t; \
                    miv_init(&yhp, prec); miv_init(&p1, prec); miv_init(&p2, prec); \
                    miv_init(&l1, prec); miv_init(&l2, prec); miv_init(&l_rng, prec); miv_init(&pk, prec); miv_init(&t, prec); \
                    miv_mul(&yhp, &Cm, &mu_pr); miv_add(&yhp, &yhp, &dm); \
                    mpfr_set(p1.lo, yhp.lo, MPFR_RNDD); mpfr_set(p1.hi, yhp.lo, MPFR_RNDU); \
                    mpfr_set(p2.lo, yhp.hi, MPFR_RNDD); mpfr_set(p2.hi, yhp.hi, MPFR_RNDU); \
                    rc = miv_norm_pdf(&l1, &y_iv, &p1, &(S_IN), prec, exp_cnt); \
                    if (rc == R252_OK) rc = miv_norm_pdf(&l2, &y_iv, &p2, &(S_IN), prec, exp_cnt); \
                    if (rc == R252_OK) { \
                        mpfr_min(l_rng.lo, l1.lo, l2.lo, MPFR_RNDD); \
                        if (mpfr_cmp(yhp.lo, y_iv.hi) <= 0 && mpfr_cmp(yhp.hi, y_iv.lo) >= 0) { \
                            rc = miv_norm_pdf(&pk, &y_iv, &y_iv, &(S_IN), prec, exp_cnt); \
                            mpfr_set(l_rng.hi, pk.hi, MPFR_RNDU); \
                        } else mpfr_max(l_rng.hi, l1.hi, l2.hi, MPFR_RNDU); \
                        if (rc == R252_OK) miv_mul(&(W_OUT), &(SQ_FAC), &l_rng); \
                    } \
                    miv_mul(&t, &(ONE_MK), &mu_pr); miv_add(&(MS_OUT), &t, &(KG_Y)); \
                    miv_clear(&yhp); miv_clear(&p1); miv_clear(&p2); miv_clear(&l1); miv_clear(&l2); \
                    miv_clear(&l_rng); miv_clear(&pk); miv_clear(&t); \
                } \
            } while (0)

            CALC_W_MS(S_inn, sq_s, one_mkC, kg_ymd, st->W_lik[m * n_prev + j], m_star);
            if (mode_aff && !uj_inf && !vj_inf && rc == R252_OK) {
                Miv yhp, diff_y, ca, prod, sl, mid_iv, mu_mid, yh_mid, rl, t;
                miv_init(&yhp, prec); miv_init(&diff_y, prec); miv_init(&ca, prec); miv_init(&prod, prec);
                miv_init(&sl, prec); miv_init(&mid_iv, prec); miv_init(&mu_mid, prec); miv_init(&yh_mid, prec);
                miv_init(&rl, prec); miv_init(&t, prec);
                miv_mul(&yhp, &Cm, &mu_pr); miv_add(&yhp, &yhp, &dm);
                miv_sub(&diff_y, &y_iv, &yhp); miv_mul(&ca, &Cm, &am); miv_mul(&prod, &ca, &diff_y);
                rc = miv_div(&sl, &prod, &S_inn);
                if (rc == R252_OK) miv_mul(&st->dW_dx[m * n_prev + j], &st->W_lik[m * n_prev + j], &sl);
                miv_set_pt_d(&mid_iv, 0.5 * (up[j] + vp[j]));
                miv_mul(&mu_mid, &am, &mid_iv); miv_add(&mu_mid, &mu_mid, &cm);
                miv_mul(&yh_mid, &Cm, &mu_mid); miv_add(&yh_mid, &yh_mid, &dm);
                if (rc == R252_OK) rc = miv_norm_pdf(&rl, &y_iv, &yh_mid, &S_inn, prec, exp_cnt);
                if (rc == R252_OK) miv_mul(&st->W_mid[m * n_prev + j], &sq_s, &rl);
                miv_mul(&t, &one_mkC, &mu_mid); miv_add(&m_star_mid, &t, &kg_ymd);
                miv_clear(&yhp); miv_clear(&diff_y); miv_clear(&ca); miv_clear(&prod); miv_clear(&sl);
                miv_clear(&mid_iv); miv_clear(&mu_mid); miv_clear(&yh_mid); miv_clear(&rl); miv_clear(&t);
            }

            size_t row_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)n_cur;
            if (rc == R252_OK && g_aux_enabled) {
                Miv aux_tmp; miv_init(&aux_tmp, prec);
                miv_mul(&aux_tmp, &st->W_lik[m * n_prev + j], &aux_w[m]); miv_set(&st->W_lik[m * n_prev + j], &aux_tmp);
                if (mode_aff && !uj_inf && !vj_inf) {
                    miv_mul(&aux_tmp, &st->W_mid[m * n_prev + j], &aux_w[m]); miv_set(&st->W_mid[m * n_prev + j], &aux_tmp);
                    miv_mul(&aux_tmp, &st->dW_dx[m * n_prev + j], &aux_w[m]); miv_set(&st->dW_dx[m * n_prev + j], &aux_tmp);
                }
                miv_clear(&aux_tmp);
            }
            if (rc == R252_OK) rc = miv_norm_partition_slabs(&st->P_post[row_off], uc, vc, n_cur, &m_star, &sig_star, vmode, prec, erfc_cnt, exp_cnt);
            if (rc == R252_OK) {
                for (int i = 0; i < n_cur; ++i) {
                    miv_mul(&st->K_prob[row_off + i], &st->W_lik[m * n_prev + j], &st->P_post[row_off + i]);
                }
            }
            if (mode_aff && !uj_inf && !vj_inf && rc == R252_OK) {
                rc = miv_norm_partition_slabs(&st->P_mid[row_off], uc, vc, n_cur, &m_star_mid, &sig_star, vmode, prec, erfc_cnt, exp_cnt);
            }
            if (rc == R252_OK) rc = audit_simplex_interval(&st->P_post[row_off], n_cur, simplex_checks);

            if (mode_aff && !uj_inf && !vj_inf && rc == R252_OK) {
                size_t e_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)(n_cur - 1);
                int ms_fin = mpfr_number_p(m_star.lo) && mpfr_number_p(m_star.hi);
                for (int r = 0; r < n_cur - 1 && rc == R252_OK; ++r) {
                    miv_set_pt_d(&xr_s, vc[r]);
                    rc = miv_norm_pdf(&pdf_me_buf[r], &xr_s, &m_star_mid, &v_star, prec, exp_cnt);
                    if (rc == R252_OK) {
                        if (ms_fin) rc = miv_norm_pdf(&st->pdf_edges[e_off + r], &xr_s, &m_star, &v_star, prec, exp_cnt);
                        else { mpfr_set_zero(st->pdf_edges[e_off + r].lo, 1); mpfr_set(st->pdf_edges[e_off + r].hi, nmax.hi, MPFR_RNDU); }
                    }
                }
                for (int i = 1; i < n_cur - 1 && rc == R252_OK; ++i) {
                    miv_set_pt_d(&xb_s, 0.5 * (uc[i] + vc[i]));
                    miv_sub(&dm_t_s, &m_star_mid, &xb_s); miv_mul(&p1_s, &dm_t_s, &st->P_mid[row_off + i]);
                    miv_sub(&ediff_s, &pdf_me_buf[i - 1], &pdf_me_buf[i]); miv_mul(&p2_s, &v_star, &ediff_s);
                    miv_add(&st->M1_mid[row_off + i], &p1_s, &p2_s);

                    const Miv *pbu = &st->pdf_edges[e_off + i - 1], *pbv = &st->pdf_edges[e_off + i];
                    Miv *ps = &st->dE_pos[row_off + i], *ng = &st->dE_neg[row_off + i];
                    if (mpfr_number_p(m_star.lo) && mpfr_cmp_d(m_star.lo, vc[i]) >= 0) {
                        miv_set_pt_d(ps, 0.0); miv_sub(ng, pbv, pbu);
                        mpfr_max(ng->lo, ng->lo, zero_z, MPFR_RNDD); mpfr_max(ng->hi, ng->hi, ng->lo, MPFR_RNDU);
                    } else if (mpfr_number_p(m_star.hi) && mpfr_cmp_d(m_star.hi, uc[i]) <= 0) {
                        miv_set_pt_d(ng, 0.0); miv_sub(ps, pbu, pbv);
                        mpfr_max(ps->lo, ps->lo, zero_z, MPFR_RNDD); mpfr_max(ps->hi, ps->hi, ps->lo, MPFR_RNDU);
                    } else {
                        mpfr_sub(ph_s, nmax.hi, pbv->lo, MPFR_RNDU); mpfr_sub(nh_s, nmax.hi, pbu->lo, MPFR_RNDU);
                        mpfr_max(ph_s, ph_s, zero_z, MPFR_RNDU); mpfr_max(nh_s, nh_s, zero_z, MPFR_RNDU);
                        mpfr_set_zero(ps->lo, 1); mpfr_set(ps->hi, ph_s, MPFR_RNDU);
                        mpfr_set_zero(ng->lo, 1); mpfr_set(ng->hi, nh_s, MPFR_RNDU);
                    }
                }
            }

            if (compute_taylor && rc == R252_OK) {
                if (model->C_obs[m] != 0.0) {
                    CALC_W_MS(S_inn2, sq_2s, one_mkC2, kg_ymd2, W_lik2, m_star2);
                }
                for (int ts = 0; ts < 2 && rc == R252_OK; ++ts) {
                    if (tail_checks) (*tail_checks)++;
                    int ti = (ts == 0) ? 0 : (n_cur - 1);
                    size_t tidx = ((size_t)m * (size_t)n_prev + (size_t)j) * 2 + (size_t)ts;
                    const Miv *ac = &st->a_cells[m * n_cur + ti];
                    if (model->C_obs[m] == 0.0) {
                        miv_mul(&st->Kr1_tail[tidx], ac, &st->K_prob[row_off + ti]);
                    } else {
                        mpfr_mul(st->Kr1_tail[tidx].lo, ac->lo, st->K_prob[row_off + ti].lo, MPFR_RNDD);
                        Miv um, ues, c1t, sl2, kp2, u1;
                        miv_init(&um, prec); miv_init(&ues, prec); miv_init(&c1t, prec);
                        miv_init(&sl2, prec); miv_init(&kp2, prec); miv_init(&u1, prec);
                        miv_div(&um, ac, &two_s_iv);
                        if (mpfr_cmp_d(um.lo, 2.0) >= 0) {
                            Miv ul, nh, ex; miv_init(&ul, prec); miv_init(&nh, prec); miv_init(&ex, prec);
                            mpfr_set(ul.lo, um.lo, MPFR_RNDD); mpfr_set(ul.hi, um.lo, MPFR_RNDU);
                            miv_mul_d(&nh, &ul, -0.5); miv_exp(&ex, &nh, exp_cnt); miv_mul(&ues, &ul, &ex);
                            miv_clear(&ul); miv_clear(&nh); miv_clear(&ex);
                        } else miv_set(&ues, &two_over_e);
                        miv_mul(&c1t, &two_s_iv, &ues);
                        int ui_inf = isinf(uc[ti]) && uc[ti] < 0.0, vi_inf = isinf(vc[ti]) && vc[ti] > 0.0;
                        rc = miv_norm_slab(&sl2, uc[ti], ui_inf, vc[ti], vi_inf, &m_star2, &sig_star2, vmode, prec, erfc_cnt, exp_cnt);
                        if (rc == R252_OK) {
                            miv_mul(&kp2, &W_lik2, &sl2); miv_mul(&u1, &c1t, &kp2);
                            mpfr_max(st->Kr1_tail[tidx].hi, u1.hi, st->Kr1_tail[tidx].lo, MPFR_RNDU);
                        }
                        miv_clear(&um); miv_clear(&ues); miv_clear(&c1t); miv_clear(&sl2); miv_clear(&kp2); miv_clear(&u1);
                    }
                }
            }
            #undef CALC_W_MS
            miv_clear(&m_star); miv_clear(&m_star_mid); miv_clear(&W_lik2); miv_clear(&m_star2); miv_clear(&mu_pr);
        }
        miv_clear(&am); miv_clear(&cm); miv_clear(&qm); miv_clear(&rm); miv_clear(&Cm); miv_clear(&dm);
        miv_clear(&v_obs); miv_clear(&C2); miv_clear(&C2q); miv_clear(&S_inn); miv_clear(&v_star);
        miv_clear(&sig_star); miv_clear(&kg); miv_clear(&one_mkC); miv_clear(&ymd); miv_clear(&kg_ymd);
        miv_clear(&nmax); miv_clear(&v_obs2); miv_clear(&S_inn2); miv_clear(&sig_star2);
        miv_clear(&kg2); miv_clear(&one_mkC2); miv_clear(&kg_ymd2);
    }

    mpfr_clears(zero_z, ph_s, nh_s, (mpfr_ptr)0);
    if (compute_affine) {
        for (int r = 0; r < n_cur - 1; ++r) miv_clear(&pdf_me_buf[r]);
        miv_clear(&xr_s); miv_clear(&xb_s); miv_clear(&dm_t_s);
        miv_clear(&ediff_s); miv_clear(&p1_s); miv_clear(&p2_s);
    }
    miv_clear(&y_iv); miv_clear(&two_s_iv); miv_clear(&two_s2_iv);
    miv_clear(&inv_e_iv); miv_clear(&two_over_e); miv_clear(&sixteen_over_e2); miv_clear(&one_iv);
    miv_clear(&sq_s); miv_clear(&sq_2); miv_clear(&sq_2s);
    for (int mk = 0; mk < K; ++mk) miv_clear(&aux_w[mk]);
    if (rc != R252_OK) free_step_tensor(st, K);
    return rc;
}

static int compute_sb_tails(
    const R252Model1D *model, double y_t, double delta_a, double delta_b,
    const double *up, const double *vp, int n_prev,
    const double *uc, const double *vc, int n_cur,
    const Miv *s_b_iv, const Miv *a_cells, int vmode, mpfr_prec_t prec,
    Miv *Ksb_out, Miv *Kr2sb_out,
    long long *tail_checks, long long *erfc_cnt, long long *exp_cnt
) {
    ensure_q_table(prec);
    int K = model->K;
    int rc = R252_OK;
    Miv y_iv, two_sb, two_sb2, inv_e_iv, sixteen_over_e2, one_iv, sq_s, sq_2, sq_2s;
    miv_init(&y_iv, prec); miv_init(&two_sb, prec); miv_init(&two_sb2, prec);
    miv_init(&inv_e_iv, prec); miv_init(&sixteen_over_e2, prec); miv_init(&one_iv, prec);
    miv_init(&sq_s, prec); miv_init(&sq_2, prec); miv_init(&sq_2s, prec);
    miv_set_shifted_y(&y_iv, y_t, delta_a, delta_b, prec); miv_set_pt_d(&one_iv, 1.0);
    miv_mul_d(&two_sb, s_b_iv, 2.0); miv_sqr(&two_sb2, &two_sb);
    { Miv ev, e2; miv_init(&ev, prec); miv_init(&e2, prec); miv_exp(&ev, &one_iv, exp_cnt);
      miv_div(&inv_e_iv, &one_iv, &ev); miv_sqr(&e2, &inv_e_iv); miv_mul_d(&sixteen_over_e2, &e2, 16.0);
      miv_clear(&ev); miv_clear(&e2); }
    rc = miv_sqrt(&sq_s, s_b_iv);
    if (rc == R252_OK) { Miv t2; miv_init(&t2, prec); miv_set_pt_d(&t2, 2.0); rc = miv_sqrt(&sq_2, &t2); miv_clear(&t2); }
    if (rc == R252_OK) miv_mul(&sq_2s, &sq_s, &sq_2);

    for (int m = 0; m < K && rc == R252_OK; ++m) {
        Miv am, cm, qm, rm, Cm, dm, v_obs, C2, C2q, S_inn, sig_star, kg, one_mkC, ymd, kg_ymd;
        Miv v_obs2, S_inn2, sig_star2, kg2, one_mkC2, kg_ymd2;
        miv_init(&am, prec); miv_init(&cm, prec); miv_init(&qm, prec); miv_init(&rm, prec); miv_init(&Cm, prec); miv_init(&dm, prec);
        miv_init(&v_obs, prec); miv_init(&C2, prec); miv_init(&C2q, prec); miv_init(&S_inn, prec);
        miv_init(&sig_star, prec); miv_init(&kg, prec); miv_init(&one_mkC, prec); miv_init(&ymd, prec); miv_init(&kg_ymd, prec);
        miv_init(&v_obs2, prec); miv_init(&S_inn2, prec); miv_init(&sig_star2, prec);
        miv_init(&kg2, prec); miv_init(&one_mkC2, prec); miv_init(&kg_ymd2, prec);
        miv_set_pt_d(&am, model->a[m]); miv_set_pt_d(&cm, model->c[m]); miv_set_pt_d(&qm, model->q[m]);
        miv_set_pt_d(&rm, model->r[m]); miv_set_pt_d(&Cm, model->C_obs[m]); miv_set_pt_d(&dm, model->d_obs[m]);

        miv_mul(&v_obs, s_b_iv, &rm); miv_sqr(&C2, &Cm); miv_mul(&C2q, &C2, &qm); miv_add(&S_inn, &C2q, &v_obs);
        { Miv num, vs; miv_init(&num, prec); miv_init(&vs, prec); miv_mul(&num, &qm, &v_obs);
          rc = miv_div(&vs, &num, &S_inn); if (rc == R252_OK) rc = miv_sqrt(&sig_star, &vs); miv_clear(&num); miv_clear(&vs); }
        if (rc == R252_OK) { Miv num; miv_init(&num, prec); miv_mul(&num, &qm, &Cm); rc = miv_div(&kg, &num, &S_inn); miv_clear(&num); }
        if (rc == R252_OK) rc = miv_div(&one_mkC, &v_obs, &S_inn);
        miv_sub(&ymd, &y_iv, &dm); miv_mul(&kg_ymd, &kg, &ymd);

        miv_mul_d(&v_obs2, &v_obs, 2.0); miv_add(&S_inn2, &C2q, &v_obs2);
        { Miv num, vs2; miv_init(&num, prec); miv_init(&vs2, prec); miv_mul(&num, &qm, &v_obs2);
          if (rc == R252_OK) rc = miv_div(&vs2, &num, &S_inn2);
          if (rc == R252_OK) rc = miv_sqrt(&sig_star2, &vs2); miv_clear(&num); miv_clear(&vs2); }
        if (rc == R252_OK) { Miv num; miv_init(&num, prec); miv_mul(&num, &qm, &Cm); rc = miv_div(&kg2, &num, &S_inn2); miv_clear(&num); }
        if (rc == R252_OK) rc = miv_div(&one_mkC2, &v_obs2, &S_inn2);
        miv_mul(&kg_ymd2, &kg2, &ymd);

        for (int j = 0; j < n_prev && rc == R252_OK; ++j) {
            int uj_inf = isinf(up[j]) && up[j] < 0.0, vj_inf = isinf(vp[j]) && vp[j] > 0.0;
            Miv mu_pr, t_end; miv_init(&mu_pr, prec); miv_init(&t_end, prec);
            if (uj_inf || vj_inf) {
                if (model->a[m] == 0.0) miv_set(&mu_pr, &cm);
                else if (uj_inf && vj_inf) miv_set_d(&mu_pr, -INFINITY, INFINITY);
                else if (uj_inf) {
                    Miv vpiv; miv_init(&vpiv, prec); miv_set_pt_d(&vpiv, vp[j]);
                    miv_mul(&t_end, &am, &vpiv); miv_add(&t_end, &t_end, &cm);
                    if (model->a[m] > 0.0) { mpfr_set_inf(mu_pr.lo, -1); mpfr_set(mu_pr.hi, t_end.hi, MPFR_RNDU); }
                    else { mpfr_set(mu_pr.lo, t_end.lo, MPFR_RNDD); mpfr_set_inf(mu_pr.hi, 1); }
                    miv_clear(&vpiv);
                } else {
                    Miv upiv; miv_init(&upiv, prec); miv_set_pt_d(&upiv, up[j]);
                    miv_mul(&t_end, &am, &upiv); miv_add(&t_end, &t_end, &cm);
                    if (model->a[m] > 0.0) { mpfr_set(mu_pr.lo, t_end.lo, MPFR_RNDD); mpfr_set_inf(mu_pr.hi, 1); }
                    else { mpfr_set_inf(mu_pr.lo, -1); mpfr_set(mu_pr.hi, t_end.hi, MPFR_RNDU); }
                    miv_clear(&upiv);
                }
            } else {
                Miv x_iv, prod; miv_init(&x_iv, prec); miv_init(&prod, prec);
                miv_set_d(&x_iv, up[j], vp[j]); miv_mul(&prod, &am, &x_iv); miv_add(&mu_pr, &prod, &cm);
                miv_clear(&x_iv); miv_clear(&prod);
            }
            miv_clear(&t_end);

            Miv W1, ms1, W2, ms2; miv_init(&W1, prec); miv_init(&ms1, prec); miv_init(&W2, prec); miv_init(&ms2, prec);
            #define CALC_SB(S_IN, SQ_F, ONEMK, KGY, WO, MSO) do { \
                if (!mpfr_number_p(mu_pr.lo) || !mpfr_number_p(mu_pr.hi)) { \
                    Miv rl; miv_init(&rl, prec); \
                    if (model->C_obs[m] == 0.0) { rc = miv_norm_pdf(&rl, &y_iv, &dm, &(S_IN), prec, exp_cnt); miv_mul(&(WO), &(SQ_F), &rl); } \
                    else { \
                        if (mpfr_number_p(mu_pr.lo)) { \
                            Miv ep, yep; miv_init(&ep, prec); miv_init(&yep, prec); \
                            mpfr_set(ep.lo, mu_pr.lo, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.lo, MPFR_RNDU); \
                            miv_mul(&yep, &Cm, &ep); miv_add(&yep, &yep, &dm); \
                            int tep = (model->C_obs[m] > 0.0) ? (mpfr_cmp(y_iv.hi, yep.lo) < 0) : (mpfr_cmp(y_iv.lo, yep.hi) > 0); \
                            rc = miv_norm_pdf(&rl, &y_iv, tep ? &yep : &y_iv, &(S_IN), prec, exp_cnt); miv_clear(&ep); miv_clear(&yep); \
                        } else if (mpfr_number_p(mu_pr.hi)) { \
                            Miv ep, yep; miv_init(&ep, prec); miv_init(&yep, prec); \
                            mpfr_set(ep.lo, mu_pr.hi, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.hi, MPFR_RNDU); \
                            miv_mul(&yep, &Cm, &ep); miv_add(&yep, &yep, &dm); \
                            int tep = (model->C_obs[m] > 0.0) ? (mpfr_cmp(y_iv.lo, yep.hi) > 0) : (mpfr_cmp(y_iv.hi, yep.lo) < 0); \
                            rc = miv_norm_pdf(&rl, &y_iv, tep ? &yep : &y_iv, &(S_IN), prec, exp_cnt); miv_clear(&ep); miv_clear(&yep); \
                        } else rc = miv_norm_pdf(&rl, &y_iv, &y_iv, &(S_IN), prec, exp_cnt); \
                        Miv t; miv_init(&t, prec); miv_mul(&t, &(SQ_F), &rl); mpfr_set_zero((WO).lo, 1); mpfr_set((WO).hi, t.hi, MPFR_RNDU); miv_clear(&t); \
                    } \
                    mpfr_set_inf((MSO).lo, -1); mpfr_set_inf((MSO).hi, 1); \
                    if (mpfr_number_p(mu_pr.lo)) { \
                        Miv ep, t; miv_init(&ep, prec); miv_init(&t, prec); mpfr_set(ep.lo, mu_pr.lo, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.lo, MPFR_RNDU); \
                        miv_mul(&t, &(ONEMK), &ep); miv_add(&t, &t, &(KGY)); mpfr_set((MSO).lo, t.lo, MPFR_RNDD); miv_clear(&ep); miv_clear(&t); \
                    } else if (mpfr_number_p(mu_pr.hi)) { \
                        Miv ep, t; miv_init(&ep, prec); miv_init(&t, prec); mpfr_set(ep.lo, mu_pr.hi, MPFR_RNDD); mpfr_set(ep.hi, mu_pr.hi, MPFR_RNDU); \
                        miv_mul(&t, &(ONEMK), &ep); miv_add(&t, &t, &(KGY)); mpfr_set((MSO).hi, t.hi, MPFR_RNDU); miv_clear(&ep); miv_clear(&t); \
                    } \
                    miv_clear(&rl); \
                } else { \
                    Miv yhp, p1, p2, l1, l2, lr, pk, t; miv_init(&yhp, prec); miv_init(&p1, prec); miv_init(&p2, prec); \
                    miv_init(&l1, prec); miv_init(&l2, prec); miv_init(&lr, prec); miv_init(&pk, prec); miv_init(&t, prec); \
                    miv_mul(&yhp, &Cm, &mu_pr); miv_add(&yhp, &yhp, &dm); \
                    mpfr_set(p1.lo, yhp.lo, MPFR_RNDD); mpfr_set(p1.hi, yhp.lo, MPFR_RNDU); \
                    mpfr_set(p2.lo, yhp.hi, MPFR_RNDD); mpfr_set(p2.hi, yhp.hi, MPFR_RNDU); \
                    rc = miv_norm_pdf(&l1, &y_iv, &p1, &(S_IN), prec, exp_cnt); \
                    if (rc == R252_OK) rc = miv_norm_pdf(&l2, &y_iv, &p2, &(S_IN), prec, exp_cnt); \
                    if (rc == R252_OK) { \
                        mpfr_min(lr.lo, l1.lo, l2.lo, MPFR_RNDD); \
                        if (mpfr_cmp(yhp.lo, y_iv.hi) <= 0 && mpfr_cmp(yhp.hi, y_iv.lo) >= 0) { \
                            rc = miv_norm_pdf(&pk, &y_iv, &y_iv, &(S_IN), prec, exp_cnt); mpfr_set(lr.hi, pk.hi, MPFR_RNDU); \
                        } else mpfr_max(lr.hi, l1.hi, l2.hi, MPFR_RNDU); \
                        if (rc == R252_OK) miv_mul(&(WO), &(SQ_F), &lr); \
                    } \
                    miv_mul(&t, &(ONEMK), &mu_pr); miv_add(&(MSO), &t, &(KGY)); \
                    miv_clear(&yhp); miv_clear(&p1); miv_clear(&p2); miv_clear(&l1); miv_clear(&l2); miv_clear(&lr); miv_clear(&pk); miv_clear(&t); \
                } \
            } while (0)

            CALC_SB(S_inn, sq_s, one_mkC, kg_ymd, W1, ms1);
            if (rc == R252_OK) CALC_SB(S_inn2, sq_2s, one_mkC2, kg_ymd2, W2, ms2);
            #undef CALC_SB

            for (int ts = 0; ts < 2 && rc == R252_OK; ++ts) {
                if (tail_checks) (*tail_checks)++;
                int ti = (ts == 0) ? 0 : (n_cur - 1);
                size_t tidx = ((size_t)m * (size_t)n_prev + (size_t)j) * 2 + (size_t)ts;
                int ui_inf = isinf(uc[ti]) && uc[ti] < 0.0, vi_inf = isinf(vc[ti]) && vc[ti] > 0.0;
                Miv sl1, sl2; miv_init(&sl1, prec); miv_init(&sl2, prec);
                rc = miv_norm_slab(&sl1, uc[ti], ui_inf, vc[ti], vi_inf, &ms1, &sig_star, vmode, prec, erfc_cnt, exp_cnt);
                if (rc == R252_OK) {
                    miv_mul(&Ksb_out[tidx], &W1, &sl1);
                    const Miv *ac = &a_cells[m * n_cur + ti];
                    if (model->C_obs[m] == 0.0) {
                        Miv ac2; miv_init(&ac2, prec); miv_sqr(&ac2, ac);
                        miv_mul(&Kr2sb_out[tidx], &ac2, &Ksb_out[tidx]);
                        miv_clear(&ac2);
                    } else {
                        rc = miv_norm_slab(&sl2, uc[ti], ui_inf, vc[ti], vi_inf, &ms2, &sig_star2, vmode, prec, erfc_cnt, exp_cnt);
                        if (rc == R252_OK) {
                            Miv um, ues2, c2t, kp2, ac_l2; miv_init(&um, prec); miv_init(&ues2, prec);
                            miv_init(&c2t, prec); miv_init(&kp2, prec); miv_init(&ac_l2, prec);
                            miv_div(&um, ac, &two_sb);
                            if (mpfr_cmp_d(um.lo, 4.0) >= 0) {
                                Miv ul, ul2, nh, ex; miv_init(&ul, prec); miv_init(&ul2, prec); miv_init(&nh, prec); miv_init(&ex, prec);
                                mpfr_set(ul.lo, um.lo, MPFR_RNDD); mpfr_set(ul.hi, um.lo, MPFR_RNDU);
                                miv_sqr(&ul2, &ul); miv_mul_d(&nh, &ul, -0.5); miv_exp(&ex, &nh, exp_cnt);
                                miv_mul(&ues2, &ul2, &ex);
                                miv_clear(&ul); miv_clear(&ul2); miv_clear(&nh); miv_clear(&ex);
                            } else miv_set(&ues2, &sixteen_over_e2);
                            miv_mul(&c2t, &two_sb2, &ues2);
                            miv_mul(&kp2, &W2, &sl2);
                            miv_mul(&Kr2sb_out[tidx], &c2t, &kp2);
                            mpfr_sqr(ac_l2.lo, ac->lo, MPFR_RNDD);
                            mpfr_mul(Kr2sb_out[tidx].lo, ac_l2.lo, Ksb_out[tidx].lo, MPFR_RNDD);
                            mpfr_max(Kr2sb_out[tidx].hi, Kr2sb_out[tidx].hi, Kr2sb_out[tidx].lo, MPFR_RNDU);
                            miv_clear(&um); miv_clear(&ues2); miv_clear(&c2t); miv_clear(&kp2); miv_clear(&ac_l2);
                        }
                    }
                }
                miv_clear(&sl1); miv_clear(&sl2);
            }
            miv_clear(&W1); miv_clear(&ms1); miv_clear(&W2); miv_clear(&ms2); miv_clear(&mu_pr);
        }
        miv_clear(&am); miv_clear(&cm); miv_clear(&qm); miv_clear(&rm); miv_clear(&Cm); miv_clear(&dm);
        miv_clear(&v_obs); miv_clear(&C2); miv_clear(&C2q); miv_clear(&S_inn); miv_clear(&sig_star);
        miv_clear(&kg); miv_clear(&one_mkC); miv_clear(&ymd); miv_clear(&kg_ymd);
        miv_clear(&v_obs2); miv_clear(&S_inn2); miv_clear(&sig_star2); miv_clear(&kg2); miv_clear(&one_mkC2); miv_clear(&kg_ymd2);
    }

    miv_clear(&y_iv); miv_clear(&two_sb); miv_clear(&two_sb2); miv_clear(&inv_e_iv); miv_clear(&sixteen_over_e2);
    miv_clear(&one_iv); miv_clear(&sq_s); miv_clear(&sq_2); miv_clear(&sq_2s);
    return rc;
}

/* ============================================================================
 * Core Single Point Verifier & Segment Taylor + L3-R3 Verifier
 * ============================================================================ */

static int run_affine_step_update(
    const R252Model1D *model, const Miv *s_pt,
    const double *up, const double *vp, int n_prev,
    const double *uc, const double *vc, int n_cur,
    const StepTensor *st, const Miv *pi_t, const Miv *pim_t, const Miv *dpi_t,
    int k_rows, int K, uint32_t eff_mode_mask, const Miv *V0_next_m, mpfr_prec_t prec,
    const Miv *V0_std, Miv *V0_out,
    Miv *Vc_cur, Miv *Vb_cur, Miv *Ve_cur,
    Miv *Vc_nxt, Miv *Vb_nxt, Miv *Ve_nxt,
    long long *sc
) {
    int rc = R252_OK;
    Miv sm[R252_MAX_K], Em_mid[R252_MAX_K], dEm_box[R252_MAX_K], Em_box[R252_MAX_K];
    Miv uj, vj, spj, delj, sym_del, em_c, lin, prod, sjump, sbeta, srem, der, dd;
    Miv psum, dprod, bfac, tp, tn, g_mid, dg_box, p1, p2, p3, term, slp, v_aff, vi;
    Miv cp, bp, gc, db, rs, am, rm, qm, Cm, sr, c2, c2q, S, ui, vip, sp_i;
    mpfr_t w_aff, w_std, cmid, bmid;
    miv_init(&uj, prec); miv_init(&vj, prec); miv_init(&spj, prec); miv_init(&delj, prec); miv_init(&sym_del, prec);
    miv_init(&em_c, prec); miv_init(&lin, prec); miv_init(&prod, prec); miv_init(&sjump, prec); miv_init(&sbeta, prec);
    miv_init(&srem, prec); miv_init(&der, prec); miv_init(&dd, prec); miv_init(&psum, prec); miv_init(&dprod, prec);
    miv_init(&bfac, prec); miv_init(&tp, prec); miv_init(&tn, prec); miv_init(&g_mid, prec); miv_init(&dg_box, prec);
    miv_init(&p1, prec); miv_init(&p2, prec); miv_init(&p3, prec); miv_init(&term, prec); miv_init(&slp, prec);
    miv_init(&v_aff, prec); miv_init(&vi, prec); miv_init(&cp, prec); miv_init(&bp, prec); miv_init(&gc, prec);
    miv_init(&db, prec); miv_init(&rs, prec); miv_init(&am, prec); miv_init(&rm, prec); miv_init(&qm, prec);
    miv_init(&Cm, prec); miv_init(&sr, prec); miv_init(&c2, prec); miv_init(&c2q, prec); miv_init(&S, prec);
    miv_init(&ui, prec); miv_init(&vip, prec); miv_init(&sp_i, prec);
    mpfr_inits2(prec, w_aff, w_std, cmid, bmid, (mpfr_ptr)0);

    Miv *dv_arr = (Miv *)malloc((size_t)K * (size_t)(n_cur - 1) * sizeof(Miv));
    Miv *dl_c = (Miv *)malloc((size_t)n_cur * sizeof(Miv));
    Miv *dr_c = (Miv *)malloc((size_t)n_cur * sizeof(Miv));
    Miv *comb_aff = (Miv *)malloc((size_t)n_cur * sizeof(Miv));
    for (int i = 0; i < K * (n_cur - 1); ++i) miv_init(&dv_arr[i], prec);
    for (int i = 0; i < n_cur; ++i) { miv_init(&dl_c[i], prec); miv_init(&dr_c[i], prec); miv_init(&comb_aff[i], prec); }
    for (int m = 0; m < K; ++m) {
        miv_init(&sm[m], prec); miv_init(&Em_mid[m], prec); miv_init(&dEm_box[m], prec); miv_init(&Em_box[m], prec);
        miv_set_pt_d(&am, model->a[m]); miv_set_pt_d(&rm, model->r[m]); miv_set_pt_d(&qm, model->q[m]); miv_set_pt_d(&Cm, model->C_obs[m]);
        miv_mul(&sr, s_pt, &rm); miv_sqr(&c2, &Cm); miv_mul(&c2q, &c2, &qm); miv_add(&S, &c2q, &sr);
        miv_div(&sm[m], &sr, &S); miv_mul(&sm[m], &am, &sm[m]);
        for (int r = 0; r < n_cur - 1; ++r) miv_sub(&dv_arr[m * (n_cur - 1) + r], &Vc_cur[m * n_cur + r + 1], &Vc_cur[m * n_cur + r]);
    }
    for (int i = 1; i < n_cur - 1; ++i) {
        double mid_i = 0.5 * (uc[i] + vc[i]);
        miv_set_pt_d(&ui, uc[i]); miv_set_pt_d(&vip, vc[i]); miv_set_pt_d(&sp_i, mid_i);
        miv_sub(&dl_c[i], &sp_i, &ui);
        miv_sub(&dr_c[i], &vip, &sp_i);
    }
    for (int kp = 0; kp < k_rows; ++kp) {
        for (int j = 0; j < n_prev; ++j) miv_set(&V0_out[kp * n_prev + j], &V0_std[kp * n_prev + j]);
        for (int ts = 0; ts < 2; ++ts) {
            int j = (ts == 0) ? 0 : (n_prev - 1);
            miv_set_pt_d(&Vc_nxt[kp * n_prev + j], 0.0); miv_set_pt_d(&Vb_nxt[kp * n_prev + j], 0.0);
            miv_set(&Ve_nxt[kp * n_prev + j], &V0_std[kp * n_prev + j]);
        }
    }

    for (int j = 1; j < n_prev - 1 && rc == R252_OK; ++j) {
        double mid_j = 0.5 * (up[j] + vp[j]);
        miv_set_pt_d(&uj, up[j]); miv_set_pt_d(&vj, vp[j]); miv_set_pt_d(&spj, mid_j);
        /* Exact asymmetric enclosure of [up[j] - mid_j, vp[j] - mid_j] around double expansion center mid_j */
        miv_sub(&delj, &spj, &uj); /* mid_j - up[j] >= 0 */
        Miv dr_j; miv_init(&dr_j, prec); miv_sub(&dr_j, &vj, &spj); /* vp[j] - mid_j >= 0 */
        mpfr_t rad_j; mpfr_init2(rad_j, prec);
        mpfr_max(rad_j, delj.hi, dr_j.hi, MPFR_RNDU);
        mpfr_neg(sym_del.lo, rad_j, MPFR_RNDD); mpfr_set(sym_del.hi, rad_j, MPFR_RNDU);
        mpfr_clear(rad_j); miv_clear(&dr_j);

        for (int m = 0; m < K && rc == R252_OK; ++m) {
            if (!((eff_mode_mask >> m) & 1U)) continue;
            size_t row_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)n_cur;
            size_t e_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)(n_cur - 1);
            for (int i = 0; i < n_cur; ++i) miv_add(&comb_aff[i], &Vc_cur[m * n_cur + i], &Ve_cur[m * n_cur + i]);
            rc = miv_knapsack_bound(&em_c, n_cur, comb_aff, &st->P_mid[row_off], prec, sc);
            miv_set_pt_d(&lin, 0.0);
            for (int i = 1; i < n_cur - 1 && rc == R252_OK; ++i) {
                miv_mul(&prod, &Vb_cur[m * n_cur + i], &st->M1_mid[row_off + i]); miv_add(&lin, &lin, &prod);
            }
            miv_add(&Em_mid[m], &em_c, &lin);

            miv_set_pt_d(&sjump, 0.0); miv_set_pt_d(&sbeta, 0.0); miv_set_pt_d(&srem, 0.0);
            for (int r = 0; r < n_cur - 1; ++r) {
                miv_mul(&prod, &st->pdf_edges[e_off + r], &dv_arr[m * (n_cur - 1) + r]);
                miv_add(&sjump, &sjump, &prod);
            }
            /* Tail cells i=0, n_cur-1: range enclosure via pointwise fixed c(x)=E0(x)/P0(x) in [e_lo,e_hi] chord MVT */
            miv_mul(&prod, &st->pdf_edges[e_off + 0], &Ve_cur[m * n_cur + 0]); miv_sub(&srem, &srem, &prod);
            miv_mul(&prod, &st->pdf_edges[e_off + n_cur - 2], &Ve_cur[m * n_cur + n_cur - 1]); miv_add(&srem, &srem, &prod);
            for (int i = 1; i < n_cur - 1; ++i) {
                miv_mul(&psum, &dl_c[i], &st->pdf_edges[e_off + i - 1]);
                miv_mul(&dprod, &dr_c[i], &st->pdf_edges[e_off + i]);
                miv_add(&dprod, &psum, &dprod);
                miv_sub(&bfac, &st->P_post[row_off + i], &dprod);
                miv_mul(&prod, &Vb_cur[m * n_cur + i], &bfac); miv_add(&sbeta, &sbeta, &prod);
                miv_mul(&tp, &st->dE_pos[row_off + i], &Ve_cur[m * n_cur + i]);
                miv_mul(&tn, &st->dE_neg[row_off + i], &Ve_cur[m * n_cur + i]);
                miv_add(&srem, &srem, &tp); miv_sub(&srem, &srem, &tn);
            }
            miv_add(&der, &sjump, &sbeta); miv_add(&der, &der, &srem);
            miv_mul(&dEm_box[m], &sm[m], &der);
            miv_mul(&dd, &dEm_box[m], &sym_del); miv_add(&Em_box[m], &Em_mid[m], &dd);
        }
        for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
            miv_set_pt_d(&g_mid, 0.0); miv_set_pt_d(&dg_box, 0.0);
            for (int m = 0; m < K; ++m) {
                size_t pidx = ((size_t)kp * (size_t)n_prev + (size_t)j) * (size_t)K + (size_t)m;
                size_t widx = (size_t)m * (size_t)n_prev + (size_t)j;
                if ((eff_mode_mask >> m) & 1U) {
                    miv_mul(&p1, &pim_t[pidx], &st->W_mid[widx]); miv_mul(&term, &p1, &Em_mid[m]); miv_add(&g_mid, &g_mid, &term);
                    miv_mul(&p1, &dpi_t[pidx], &st->W_lik[widx]); miv_mul(&p1, &p1, &Em_box[m]);
                    miv_mul(&p2, &pi_t[pidx], &st->dW_dx[widx]);  miv_mul(&p2, &p2, &Em_box[m]);
                    miv_mul(&p3, &pi_t[pidx], &st->W_lik[widx]);  miv_mul(&p3, &p3, &dEm_box[m]);
                    miv_add(&dg_box, &dg_box, &p1); miv_add(&dg_box, &dg_box, &p2); miv_add(&dg_box, &dg_box, &p3);
                } else {
                    miv_mul(&term, &pi_t[pidx], &V0_next_m[widx]);
                    miv_add(&g_mid, &g_mid, &term);
                }
            }
            miv_mul(&slp, &dg_box, &sym_del); miv_add(&v_aff, &g_mid, &slp);
            const Miv *v_std = &V0_std[kp * n_prev + j];
            mpfr_max(vi.lo, v_std->lo, v_aff.lo, MPFR_RNDD); mpfr_min(vi.hi, v_std->hi, v_aff.hi, MPFR_RNDU);
            if (mpfr_cmp(vi.lo, vi.hi) > 0) miv_set(&vi, v_std);
            miv_set(&V0_out[kp * n_prev + j], &vi);

            mpfr_sub(w_aff, v_aff.hi, v_aff.lo, MPFR_RNDU); mpfr_sub(w_std, v_std->hi, v_std->lo, MPFR_RNDU);
            if (mpfr_cmp(w_aff, w_std) <= 0) {
                mpfr_add(cmid, g_mid.lo, g_mid.hi, MPFR_RNDN); mpfr_div_2ui(cmid, cmid, 1, MPFR_RNDN);
                mpfr_add(bmid, dg_box.lo, dg_box.hi, MPFR_RNDN); mpfr_div_2ui(bmid, bmid, 1, MPFR_RNDN);
                mpfr_set(cp.lo, cmid, MPFR_RNDD); mpfr_set(cp.hi, cmid, MPFR_RNDU);
                mpfr_set(bp.lo, bmid, MPFR_RNDD); mpfr_set(bp.hi, bmid, MPFR_RNDU);
                miv_sub(&gc, &g_mid, &cp); miv_sub(&db, &dg_box, &bp); miv_mul(&rs, &db, &sym_del);
                miv_add(&Ve_nxt[kp * n_prev + j], &gc, &rs);
                miv_set(&Vc_nxt[kp * n_prev + j], &cp); miv_set(&Vb_nxt[kp * n_prev + j], &bp);
            } else {
                mpfr_add(cmid, vi.lo, vi.hi, MPFR_RNDN); mpfr_div_2ui(cmid, cmid, 1, MPFR_RNDN);
                mpfr_set(cp.lo, cmid, MPFR_RNDD); mpfr_set(cp.hi, cmid, MPFR_RNDU);
                miv_set(&Vc_nxt[kp * n_prev + j], &cp); miv_set_pt_d(&Vb_nxt[kp * n_prev + j], 0.0);
                miv_sub(&Ve_nxt[kp * n_prev + j], &vi, &cp);
            }
        }
    }

    for (int i = 0; i < K * (n_cur - 1); ++i) miv_clear(&dv_arr[i]);
    free(dv_arr);
    for (int i = 0; i < n_cur; ++i) { miv_clear(&dl_c[i]); miv_clear(&dr_c[i]); miv_clear(&comb_aff[i]); }
    free(dl_c); free(dr_c); free(comb_aff);
    for (int m = 0; m < K; ++m) { miv_clear(&sm[m]); miv_clear(&Em_mid[m]); miv_clear(&dEm_box[m]); miv_clear(&Em_box[m]); }
    mpfr_clears(w_aff, w_std, cmid, bmid, (mpfr_ptr)0);
    miv_clear(&uj); miv_clear(&vj); miv_clear(&spj); miv_clear(&delj); miv_clear(&sym_del);
    miv_clear(&em_c); miv_clear(&lin); miv_clear(&prod); miv_clear(&sjump); miv_clear(&sbeta);
    miv_clear(&srem); miv_clear(&der); miv_clear(&dd); miv_clear(&psum); miv_clear(&dprod);
    miv_clear(&bfac); miv_clear(&tp); miv_clear(&tn); miv_clear(&g_mid); miv_clear(&dg_box);
    miv_clear(&p1); miv_clear(&p2); miv_clear(&p3); miv_clear(&term); miv_clear(&slp);
    miv_clear(&v_aff); miv_clear(&vi); miv_clear(&cp); miv_clear(&bp); miv_clear(&gc);
    miv_clear(&db); miv_clear(&rs); miv_clear(&am); miv_clear(&rm); miv_clear(&qm);
    miv_clear(&Cm); miv_clear(&sr); miv_clear(&c2); miv_clear(&c2q); miv_clear(&S);
    miv_clear(&ui); miv_clear(&vip); miv_clear(&sp_i);
    return rc;
}


/* ============================================================================
 * Route 2: Cross-Segment Sigma-Invariant Cache & Endpoint Result Cache
 * ============================================================================ */
#define R252_MAX_X0_CACHE 16
#define R252_MAX_GATE_CACHE 64
#define R252_MAX_EP_CACHE 64

typedef struct {
    int used;
    int n0;
    int has_m1;
    double *u0;
    double *v0;
    Miv pz0[R252_MAX_K];
    Miv *p_x0;
    Miv *M1_x0;
} R252X0CacheEntry;

typedef struct {
    int used;
    int np;
    int k_rows;
    int K;
    int has_dual;
    double *up;
    double *vp;
    Miv *pi_step;
    Miv *pi_mid;
    Miv *dpi_box;
} R252GateCacheEntry;

typedef struct {
    int used;
    double s_val;
    double delta_a;
    double delta_b;
    int tot_cells;
    int T;
    int target_action;
    uint64_t eff_step_mask;
    uint32_t eff_mode_mask;
    int n_cells_step[R252_MAX_T];
    double *pu;
    double *pv;
    Miv H[R252_MAX_A][R252_MAX_A];
    R252DPResult res;
} R252EpCacheEntry;

typedef struct {
    int enabled;
    mpfr_prec_t prec;
    long long cache_step_hits;
    long long cache_ep_hits;
    long long aff_steps_evaluated;
    long long noaff_steps_evaluated;
    R252X0CacheEntry x0_entries[R252_MAX_X0_CACHE];
    R252GateCacheEntry gate_entries[R252_MAX_GATE_CACHE];
    R252EpCacheEntry ep_entries[R252_MAX_EP_CACHE];
} R252ReuseCache;

static void r252_reuse_cache_init(R252ReuseCache *c, int enabled, mpfr_prec_t prec) {
    memset(c, 0, sizeof(*c));
    c->enabled = enabled;
    c->prec = prec;
}

static void r252_reuse_cache_clear(R252ReuseCache *c, int K, int A) {
    if (!c) return;
    for (int idx = 0; idx < R252_MAX_X0_CACHE; ++idx) {
        R252X0CacheEntry *e = &c->x0_entries[idx];
        if (!e->used) continue;
        for (int k = 0; k < K; ++k) miv_clear(&e->pz0[k]);
        for (int i = 0; i < e->n0; ++i) {
            miv_clear(&e->p_x0[i]);
            if (e->M1_x0) miv_clear(&e->M1_x0[i]);
        }
        free(e->p_x0); free(e->M1_x0); free(e->u0); free(e->v0);
        e->used = 0;
    }
    for (int idx = 0; idx < R252_MAX_GATE_CACHE; ++idx) {
        R252GateCacheEntry *e = &c->gate_entries[idx];
        if (!e->used) continue;
        size_t szp = (size_t)e->k_rows * (size_t)e->np * (size_t)e->K;
        for (size_t i = 0; i < szp; ++i) {
            miv_clear(&e->pi_step[i]);
            if (e->pi_mid) miv_clear(&e->pi_mid[i]);
            if (e->dpi_box) miv_clear(&e->dpi_box[i]);
        }
        free(e->pi_step); free(e->pi_mid); free(e->dpi_box); free(e->up); free(e->vp);
        e->used = 0;
    }
    for (int idx = 0; idx < R252_MAX_EP_CACHE; ++idx) {
        R252EpCacheEntry *e = &c->ep_entries[idx];
        if (!e->used) continue;
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&e->H[a][b]);
        free(e->pu); free(e->pv);
        e->used = 0;
    }
}

static int r252_get_or_build_x0_slabs(
    R252ReuseCache *cache, const R252Model1D *model, int K, int n0,
    const double *u0, const double *v0, int need_m1, int vmode, mpfr_prec_t prec,
    Miv *pz0_out, Miv *p_x0_out, Miv *M1_x0_out,
    long long *sc, long long *erfc_cnt, long long *exp_cnt
) {
    int hit_idx = -1, free_idx = -1;
    if (cache && cache->enabled) {
        for (int idx = 0; idx < R252_MAX_X0_CACHE; ++idx) {
            R252X0CacheEntry *e = &cache->x0_entries[idx];
            if (!e->used) { if (free_idx < 0) free_idx = idx; continue; }
            if (e->n0 == n0 &&
                memcmp(e->u0, u0, (size_t)n0 * sizeof(double)) == 0 &&
                memcmp(e->v0, v0, (size_t)n0 * sizeof(double)) == 0 &&
                (!need_m1 || e->has_m1)) {
                hit_idx = idx;
                break;
            }
        }
        if (hit_idx >= 0) {
            R252X0CacheEntry *e = &cache->x0_entries[hit_idx];
            for (int k = 0; k < K; ++k) miv_set(&pz0_out[k], &e->pz0[k]);
            for (int i = 0; i < n0; ++i) {
                miv_set(&p_x0_out[i], &e->p_x0[i]);
                if (need_m1 && M1_x0_out) miv_set(&M1_x0_out[i], &e->M1_x0[i]);
            }
            cache->cache_step_hits++;
            return R252_OK;
        }
    }

    int rc = normalize_pz0(model->p_z0, K, pz0_out, prec, sc);
    if (rc != R252_OK) return rc;
    Miv mu0, sig0, var0; miv_init(&mu0, prec); miv_init(&sig0, prec); miv_init(&var0, prec);
    miv_set_pt_d(&mu0, model->mu0); miv_set_pt_d(&var0, model->var0);
    rc = miv_sqrt(&sig0, &var0);
    for (int i = 0; i < n0 && rc == R252_OK; ++i) {
        int ui = isinf(u0[i]) && u0[i] < 0.0, vi = isinf(v0[i]) && v0[i] > 0.0;
        rc = miv_norm_slab(&p_x0_out[i], u0[i], ui, v0[i], vi, &mu0, &sig0, vmode, prec, erfc_cnt, exp_cnt);
        if (rc == R252_OK && need_m1 && M1_x0_out && !ui && !vi) {
            Miv xb, dm, t1, ui_iv, vi_iv, p_u, p_v, pd;
            miv_init(&xb, prec); miv_init(&dm, prec); miv_init(&t1, prec); miv_init(&ui_iv, prec); miv_init(&vi_iv, prec);
            miv_init(&p_u, prec); miv_init(&p_v, prec); miv_init(&pd, prec);
            miv_set_pt_d(&xb, 0.5 * (u0[i] + v0[i])); miv_set_pt_d(&ui_iv, u0[i]); miv_set_pt_d(&vi_iv, v0[i]);
            miv_sub(&dm, &mu0, &xb); miv_mul(&t1, &dm, &p_x0_out[i]);
            rc = miv_norm_pdf(&p_u, &ui_iv, &mu0, &var0, prec, exp_cnt);
            if (rc == R252_OK) rc = miv_norm_pdf(&p_v, &vi_iv, &mu0, &var0, prec, exp_cnt);
            if (rc == R252_OK) { miv_sub(&pd, &p_v, &p_u); miv_mul(&pd, &var0, &pd); miv_sub(&M1_x0_out[i], &t1, &pd); }
            miv_clear(&xb); miv_clear(&dm); miv_clear(&t1); miv_clear(&ui_iv); miv_clear(&vi_iv);
            miv_clear(&p_u); miv_clear(&p_v); miv_clear(&pd);
        } else if (need_m1 && M1_x0_out) miv_set_pt_d(&M1_x0_out[i], 0.0);
    }
    if (rc == R252_OK) rc = audit_simplex_interval(p_x0_out, n0, sc);
    miv_clear(&mu0); miv_clear(&sig0); miv_clear(&var0);

    if (rc == R252_OK && cache && cache->enabled && free_idx >= 0) {
        R252X0CacheEntry *e = &cache->x0_entries[free_idx];
        e->used = 1; e->n0 = n0; e->has_m1 = (need_m1 && M1_x0_out != NULL) ? 1 : 0;
        e->u0 = (double *)malloc((size_t)n0 * sizeof(double));
        e->v0 = (double *)malloc((size_t)n0 * sizeof(double));
        memcpy(e->u0, u0, (size_t)n0 * sizeof(double));
        memcpy(e->v0, v0, (size_t)n0 * sizeof(double));
        for (int k = 0; k < K; ++k) { miv_init(&e->pz0[k], prec); miv_set(&e->pz0[k], &pz0_out[k]); }
        e->p_x0 = (Miv *)malloc((size_t)n0 * sizeof(Miv));
        e->M1_x0 = e->has_m1 ? (Miv *)malloc((size_t)n0 * sizeof(Miv)) : NULL;
        for (int i = 0; i < n0; ++i) {
            miv_init(&e->p_x0[i], prec); miv_set(&e->p_x0[i], &p_x0_out[i]);
            if (e->has_m1) { miv_init(&e->M1_x0[i], prec); miv_set(&e->M1_x0[i], &M1_x0_out[i]); }
        }
    }
    return rc;
}

static int r252_get_or_build_gate_step(
    R252ReuseCache *cache, int k_rows, int K, int np,
    const double *up, const double *vp, int need_dual,
    const Miv k_mat[R252_MAX_K][R252_MAX_K], const Miv b_mat[R252_MAX_K][R252_MAX_K],
    mpfr_prec_t prec, Miv *pi_step_out, Miv *pi_mid_out, Miv *dpi_box_out,
    long long *sc, long long *exp_cnt
) {
    size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
    int hit_idx = -1, free_idx = -1;
    if (cache && cache->enabled) {
        for (int idx = 0; idx < R252_MAX_GATE_CACHE; ++idx) {
            R252GateCacheEntry *e = &cache->gate_entries[idx];
            if (!e->used) { if (free_idx < 0) free_idx = idx; continue; }
            if (e->np == np && e->k_rows == k_rows && e->K == K &&
                memcmp(e->up, up, (size_t)np * sizeof(double)) == 0 &&
                memcmp(e->vp, vp, (size_t)np * sizeof(double)) == 0 &&
                (!need_dual || e->has_dual)) {
                hit_idx = idx;
                break;
            }
        }
        if (hit_idx >= 0) {
            R252GateCacheEntry *e = &cache->gate_entries[hit_idx];
            for (size_t i = 0; i < szp; ++i) {
                miv_set(&pi_step_out[i], &e->pi_step[i]);
                if (need_dual && pi_mid_out && dpi_box_out) {
                    miv_set(&pi_mid_out[i], &e->pi_mid[i]);
                    miv_set(&dpi_box_out[i], &e->dpi_box[i]);
                }
            }
            cache->cache_step_hits++;
            return R252_OK;
        }
    }

    int rc = R252_OK;
    Miv p_tmp[R252_MAX_K], pm_tmp[R252_MAX_K], dp_tmp[R252_MAX_K];
    for (int m = 0; m < K; ++m) { miv_init(&p_tmp[m], prec); miv_init(&pm_tmp[m], prec); miv_init(&dp_tmp[m], prec); }
    for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
        for (int j = 0; j < np && rc == R252_OK; ++j) {
            int j_inf = (isinf(up[j]) && up[j] < 0.0) || (isinf(vp[j]) && vp[j] > 0.0);
            if (need_dual && !j_inf) rc = miv_softmax_cell_dual(pm_tmp, p_tmp, dp_tmp, up[j], vp[j], k_mat[kp], b_mat[kp], K, prec, exp_cnt);
            else {
                rc = miv_softmax_cell(p_tmp, up[j], isinf(up[j]) && up[j] < 0.0, vp[j], isinf(vp[j]) && vp[j] > 0.0, k_mat[kp], b_mat[kp], K, prec, exp_cnt);
                if (need_dual) for (int m = 0; m < K; ++m) { miv_set(&pm_tmp[m], &p_tmp[m]); miv_set_pt_d(&dp_tmp[m], 0.0); }
            }
            if (rc == R252_OK) rc = audit_simplex_interval(p_tmp, K, sc);
            for (int m = 0; m < K; ++m) {
                size_t pidx = ((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m;
                miv_set(&pi_step_out[pidx], &p_tmp[m]);
                if (need_dual && pi_mid_out && dpi_box_out) {
                    miv_set(&pi_mid_out[pidx], &pm_tmp[m]);
                    miv_set(&dpi_box_out[pidx], &dp_tmp[m]);
                }
            }
        }
    }
    for (int m = 0; m < K; ++m) { miv_clear(&p_tmp[m]); miv_clear(&pm_tmp[m]); miv_clear(&dp_tmp[m]); }

    if (rc == R252_OK && cache && cache->enabled && free_idx >= 0) {
        R252GateCacheEntry *e = &cache->gate_entries[free_idx];
        e->used = 1; e->np = np; e->k_rows = k_rows; e->K = K;
        e->has_dual = (need_dual && pi_mid_out != NULL && dpi_box_out != NULL) ? 1 : 0;
        e->up = (double *)malloc((size_t)np * sizeof(double));
        e->vp = (double *)malloc((size_t)np * sizeof(double));
        memcpy(e->up, up, (size_t)np * sizeof(double));
        memcpy(e->vp, vp, (size_t)np * sizeof(double));
        e->pi_step = (Miv *)malloc(szp * sizeof(Miv));
        e->pi_mid = e->has_dual ? (Miv *)malloc(szp * sizeof(Miv)) : NULL;
        e->dpi_box = e->has_dual ? (Miv *)malloc(szp * sizeof(Miv)) : NULL;
        for (size_t i = 0; i < szp; ++i) {
            miv_init(&e->pi_step[i], prec); miv_set(&e->pi_step[i], &pi_step_out[i]);
            if (e->has_dual) {
                miv_init(&e->pi_mid[i], prec); miv_set(&e->pi_mid[i], &pi_mid_out[i]);
                miv_init(&e->dpi_box[i], prec); miv_set(&e->dpi_box[i], &dpi_box_out[i]);
            }
        }
    }
    return rc;
}

static int r267_validate_1d_inputs(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T, int target_action
) {
    if (!model || !risk || !y_seq) return R252_ERR_INVALID_INPUT;
    int K = model->K, A = risk->num_actions;
    if (K < 2 || K > R252_MAX_K || A < 2 || A > R252_MAX_A || T < 1 || T > R252_MAX_T || risk->K != K) return R252_ERR_INVALID_INPUT;
    if (target_action < -1 || target_action >= A) return R252_ERR_INVALID_INPUT;
    if (!isfinite(model->mu0) || !isfinite(model->var0) || model->var0 <= 0.0) return R252_ERR_INVALID_INPUT;
    double pz_sum = 0.0;
    for (int m = 0; m < K; ++m) {
        if (!isfinite(model->a[m]) || !isfinite(model->c[m]) ||
            !isfinite(model->q[m]) || model->q[m] <= 0.0 ||
            !isfinite(model->r[m]) || model->r[m] <= 0.0 ||
            !isfinite(model->C_obs[m]) || !isfinite(model->d_obs[m]) ||
            !isfinite(model->p_z0[m]) || model->p_z0[m] < 0.0) return R252_ERR_INVALID_INPUT;
        pz_sum += model->p_z0[m];
    }
    if (!(pz_sum > 0.0) || !isfinite(pz_sum)) return R252_ERR_INVALID_INPUT;
    int k_rows = model->has_markov_memory ? K : 1;
    for (int kp = 0; kp < k_rows; ++kp) {
        for (int m = 0; m < K; ++m) {
            if (!isfinite(model->kappa[kp * R252_MAX_K + m]) || !isfinite(model->b_gate[kp * R252_MAX_K + m]))
                return R252_ERR_INVALID_INPUT;
        }
    }
    for (int a = 0; a < A; ++a) {
        for (int m = 0; m < K; ++m) {
            if (!isfinite(risk->loss[a * R252_MAX_K + m])) return R252_ERR_INVALID_INPUT;
        }
    }
    for (int t = 0; t < T; ++t) {
        if (!isfinite(y_seq[t])) return R252_ERR_INVALID_INPUT;
    }
    if (g_aux_enabled && g_aux_has_fp && r267_fnv1a_model_y(model, y_seq, T) != g_aux_fp) return R252_ERR_INVALID_INPUT;
    return R252_OK;
}

static void r267_zero_dp_err(R252DPResult *out_res, int rc) {
    if (!out_res) return;
    memset(out_res, 0, sizeof(*out_res));
    out_res->status = rc;
    out_res->decision = -1;
    out_res->certified = 0;
    for (int i = 0; i < R252_MAX_A * R252_MAX_A; ++i) { out_res->H_lo[i] = -INFINITY; out_res->H_hi[i] = INFINITY; }
}

static void r267_zero_rep_err(R252VerifyReport *out_rep, int cert_type, int rc, const char *msg) {
    if (!out_rep) return;
    memset(out_rep, 0, sizeof(*out_rep));
    out_rep->verified = 0;
    out_rep->status = rc;
    out_rep->cert_type = cert_type;
    out_rep->decision = -1;
    out_rep->dec_w1 = -1;
    out_rep->dec_w2 = -1;
    out_rep->failed_index = -1;
    out_rep->worst_H_lo = INFINITY;
    out_rep->worst_H_hi = -INFINITY;
    if (msg) snprintf(out_rep->reason, sizeof(out_rep->reason), "%s", msg);
}

static int verify_point_or_box_internal(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    int vmode, mpfr_prec_t prec, R252ReuseCache *cache,
    Miv H_out[R252_MAX_A][R252_MAX_A], R252DPResult *out_res
) {
    double t0 = v_now_ms();
    memset(out_res, 0, sizeof(*out_res));
    out_res->decision = -1; out_res->target_action = target_action;
    out_res->mpfr_prec = (int)prec; out_res->verifier_mode = vmode;
    for (int i = 0; i < R252_MAX_A * R252_MAX_A; ++i) {
        out_res->H_lo[i] = -INFINITY; out_res->H_hi[i] = INFINITY;
    }

    int K = model->K, A = risk->num_actions;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || K != g_aux_K))) {
        out_res->status = R252_ERR_INVALID_INPUT;
        return out_res->status;
    }
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK ||
        !isfinite(s_a) || !isfinite(s_b) || s_a <= 0.0 || s_a > s_b ||
        !isfinite(delta_a) || !isfinite(delta_b) || delta_a > delta_b) {
        out_res->status = R252_ERR_INVALID_INPUT; return out_res->status;
    }
    int off[R252_MAX_T], tot_cells = 0, max_n = 0;
    int rc = audit_partitions(n_cells_step, pu, pv, T, off, &tot_cells, &max_n);
    if (rc != R252_OK) { out_res->status = rc; return rc; }

    mpfr_clear_flags();
    long long sc = 0, tc = 0, erfc_cnt = 0, exp_cnt = 0;
    Miv s_iv; miv_init(&s_iv, prec);
    if (s_a == s_b) miv_set_pt_d(&s_iv, s_a);
    else miv_set_d(&s_iv, s_a, s_b);
    uint64_t eff_step_mask = use_affine ? ((aff_step_mask == 0ULL) ? (~0ULL) : aff_step_mask) : 0ULL;
    uint32_t eff_mode_mask = use_affine ? ((aff_mode_mask == 0U) ? (~0U) : aff_mode_mask) : 0U;
    use_affine = (eff_step_mask != 0ULL && eff_mode_mask != 0U) ? 1 : 0;

    Miv pz0[R252_MAX_K]; for (int k = 0; k < K; ++k) miv_init(&pz0[k], prec);
    int n0 = n_cells_step[0];
    Miv *p_x0 = (Miv *)malloc((size_t)n0 * sizeof(Miv));
    Miv *M1_x0 = use_affine ? (Miv *)malloc((size_t)n0 * sizeof(Miv)) : NULL;
    for (int i = 0; i < n0; ++i) { miv_init(&p_x0[i], prec); if (M1_x0) miv_init(&M1_x0[i], prec); }
    rc = r252_get_or_build_x0_slabs(cache, model, K, n0, pu, pv, use_affine, vmode, prec,
                                    pz0, p_x0, M1_x0, &sc, &erfc_cnt, &exp_cnt);

    int k_rows = model->has_markov_memory ? K : 1;
    Miv k_mat[R252_MAX_K][R252_MAX_K], b_mat[R252_MAX_K][R252_MAX_K];
    for (int k = 0; k < K; ++k) for (int m = 0; m < K; ++m) {
        miv_init(&k_mat[k][m], prec); miv_init(&b_mat[k][m], prec);
        miv_set_pt_d(&k_mat[k][m], model->kappa[k * R252_MAX_K + m]);
        miv_set_pt_d(&b_mat[k][m], model->b_gate[k * R252_MAX_K + m]);
    }

    Miv **pi_step = (Miv **)calloc((size_t)T, sizeof(Miv *));
    Miv **pi_mid = use_affine ? (Miv **)calloc((size_t)T, sizeof(Miv *)) : NULL;
    Miv **dpi_box = use_affine ? (Miv **)calloc((size_t)T, sizeof(Miv *)) : NULL;
    StepTensor *sts = (StepTensor *)calloc((size_t)T, sizeof(StepTensor));

    for (int t = 0; t < T && rc == R252_OK; ++t) {
        int po = (t == 0) ? 0 : off[t - 1];
        int np = n_cells_step[(t == 0) ? 0 : (t - 1)], nc = n_cells_step[t];
        const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];
        size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
        pi_step[t] = (Miv *)malloc(szp * sizeof(Miv));
        if (use_affine) { pi_mid[t] = (Miv *)malloc(szp * sizeof(Miv)); dpi_box[t] = (Miv *)malloc(szp * sizeof(Miv)); }
        for (size_t i = 0; i < szp; ++i) {
            miv_init(&pi_step[t][i], prec);
            if (use_affine) { miv_init(&pi_mid[t][i], prec); miv_init(&dpi_box[t][i], prec); }
        }
        int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
        if (cache) { if (aff_t) cache->aff_steps_evaluated++; else cache->noaff_steps_evaluated++; }
        rc = r252_get_or_build_gate_step(cache, k_rows, K, np, up, vp, aff_t, k_mat, b_mat, prec,
                                         pi_step[t], aff_t ? pi_mid[t] : NULL, aff_t ? dpi_box[t] : NULL, &sc, &exp_cnt);
        if (rc == R252_OK) { g_aux_cur_t = t; rc = compute_step_tensor(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc, &s_iv, 0, aff_t, eff_mode_mask, vmode, prec, &sts[t], &sc, &tc, &erfc_cnt, &exp_cnt); }
    }

    size_t sz_buf = (size_t)K * (size_t)max_n;
    Miv *V_cur = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *V_nxt = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *V_std = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *Vc_cur = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Vb_cur = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Ve_cur = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Vc_nxt = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Vb_nxt = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Ve_nxt = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *comb_aff = use_affine ? (Miv *)malloc((size_t)n0 * sizeof(Miv)) : NULL;
    for (size_t i = 0; i < sz_buf; ++i) {
        miv_init(&V_cur[i], prec); miv_init(&V_nxt[i], prec); miv_init(&V_std[i], prec);
        if (use_affine) {
            miv_init(&Vc_cur[i], prec); miv_init(&Vb_cur[i], prec); miv_init(&Ve_cur[i], prec);
            miv_init(&Vc_nxt[i], prec); miv_init(&Vb_nxt[i], prec); miv_init(&Ve_nxt[i], prec);
        }
    }
    if (comb_aff) for (int i = 0; i < n0; ++i) miv_init(&comb_aff[i], prec);

    for (int a = 0; a < A && rc == R252_OK; ++a) {
        for (int b = 0; b < A && rc == R252_OK; ++b) {
            if (a == b) { miv_set_pt_d(&H_out[a][b], 0.0); out_res->H_lo[a * R252_MAX_A + b] = 0.0; out_res->H_hi[a * R252_MAX_A + b] = 0.0; continue; }
            if (target_action >= 0 && a != target_action) continue;
            if (target_action < 0 && b < a) continue;

            int n_term = n_cells_step[T - 1];
            for (int m = 0; m < K; ++m) {
                Miv lb_iv, la_iv, dl_iv;
                miv_init(&lb_iv, prec); miv_init(&la_iv, prec); miv_init(&dl_iv, prec);
                miv_set_pt_d(&lb_iv, risk->loss[b * R252_MAX_K + m]);
                miv_set_pt_d(&la_iv, risk->loss[a * R252_MAX_K + m]);
                miv_sub(&dl_iv, &lb_iv, &la_iv);
                for (int i = 0; i < n_term; ++i) {
                    miv_set(&V_cur[m * n_term + i], &dl_iv);
                    if (use_affine) {
                        int itl = (i == 0 || i == n_term - 1);
                        if (itl) {
                            miv_set_pt_d(&Vc_cur[m * n_term + i], 0.0);
                            miv_set_pt_d(&Vb_cur[m * n_term + i], 0.0);
                            miv_set(&Ve_cur[m * n_term + i], &dl_iv);
                        } else {
                            miv_set(&Vc_cur[m * n_term + i], &dl_iv);
                            miv_set_pt_d(&Vb_cur[m * n_term + i], 0.0);
                            miv_set_pt_d(&Ve_cur[m * n_term + i], 0.0);
                        }
                    }
                }
                miv_clear(&lb_iv); miv_clear(&la_iv); miv_clear(&dl_iv);
            }

            for (int t = T - 1; t >= 0 && rc == R252_OK; --t) {
                int np = sts[t].n_prev, nc = sts[t].n_cur;
                int po = (t == 0) ? 0 : off[t - 1];
                const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];
                for (int m = 0; m < K && rc == R252_OK; ++m) {
                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        Miv sl; miv_init(&sl, prec);
                        size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                        rc = miv_knapsack_bound(&sl, nc, &V_cur[m * nc], &sts[t].P_post[row_off], prec, &sc);
                        if (rc == R252_OK) miv_mul(&V_nxt[m * np + j], &sts[t].W_lik[m * np + j], &sl);
                        miv_clear(&sl);
                    }
                }
                Miv mvals[R252_MAX_K], prow[R252_MAX_K];
                for (int m = 0; m < K; ++m) { miv_init(&mvals[m], prec); miv_init(&prow[m], prec); }
                for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        for (int m = 0; m < K; ++m) {
                            miv_set(&mvals[m], &V_nxt[m * np + j]);
                            miv_set(&prow[m], &pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m]);
                        }
                        rc = miv_knapsack_bound(&V_std[kp * np + j], K, mvals, prow, prec, &sc);
                    }
                }
                for (int m = 0; m < K; ++m) { miv_clear(&mvals[m]); miv_clear(&prow[m]); }
                int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
                if (rc == R252_OK && aff_t) {
                    rc = run_affine_step_update(model, &s_iv, up, vp, np, uc, vc, nc, &sts[t],
                                                pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, V_nxt, prec,
                                                V_std, V_cur, Vc_cur, Vb_cur, Ve_cur, Vc_nxt, Vb_nxt, Ve_nxt, &sc);
                    if (rc == R252_OK) for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                        miv_set(&Vc_cur[kp * np + j], &Vc_nxt[kp * np + j]);
                        miv_set(&Vb_cur[kp * np + j], &Vb_nxt[kp * np + j]);
                        miv_set(&Ve_cur[kp * np + j], &Ve_nxt[kp * np + j]);
                    }
                } else if (rc == R252_OK) {
                    for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) miv_set(&V_cur[kp * np + j], &V_std[kp * np + j]);
                    if (use_affine) {
                        mpfr_t cmid; mpfr_init2(cmid, prec);
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            if (j == 0 || j == np - 1) {
                                miv_set_pt_d(&Vc_cur[kp * np + j], 0.0);
                                miv_set_pt_d(&Vb_cur[kp * np + j], 0.0);
                                miv_set(&Ve_cur[kp * np + j], &V_cur[kp * np + j]);
                            } else {
                                mpfr_add(cmid, V_cur[kp * np + j].lo, V_cur[kp * np + j].hi, MPFR_RNDN);
                                mpfr_div_2ui(cmid, cmid, 1, MPFR_RNDN);
                                mpfr_set(Vc_cur[kp * np + j].lo, cmid, MPFR_RNDD);
                                mpfr_set(Vc_cur[kp * np + j].hi, cmid, MPFR_RNDU);
                                miv_set_pt_d(&Vb_cur[kp * np + j], 0.0);
                                miv_sub(&Ve_cur[kp * np + j], &V_cur[kp * np + j], &Vc_cur[kp * np + j]);
                            }
                        }
                        mpfr_clear(cmid);
                    }
                }
                if (!model->has_markov_memory && rc == R252_OK) {
                    for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) {
                        miv_set(&V_cur[m * np + j], &V_cur[j]);
                        if (use_affine) { miv_set(&Vc_cur[m * np + j], &Vc_cur[j]); miv_set(&Vb_cur[m * np + j], &Vb_cur[j]); miv_set(&Ve_cur[m * np + j], &Ve_cur[j]); }
                    }
                }
            }

            if (rc == R252_OK) {
                Miv h0; miv_init(&h0, prec);
                if (model->has_markov_memory) {
                    miv_set_pt_d(&h0, 0.0);
                    Miv pk, pr; miv_init(&pk, prec); miv_init(&pr, prec);
                    for (int k0 = 0; k0 < K && rc == R252_OK; ++k0) {
                        rc = miv_knapsack_bound(&pk, n0, &V_cur[k0 * n0], p_x0, prec, &sc);
                        if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                            for (int i = 0; i < n0; ++i) miv_add(&comb_aff[i], &Vc_cur[k0 * n0 + i], &Ve_cur[k0 * n0 + i]);
                            Miv aff0, lin0, pt; miv_init(&aff0, prec); miv_init(&lin0, prec); miv_init(&pt, prec);
                            rc = miv_knapsack_bound(&aff0, n0, comb_aff, p_x0, prec, &sc);
                            miv_set_pt_d(&lin0, 0.0);
                            for (int i = 1; i < n0 - 1; ++i) { miv_mul(&pt, &Vb_cur[k0 * n0 + i], &M1_x0[i]); miv_add(&lin0, &lin0, &pt); }
                            miv_add(&aff0, &aff0, &lin0);
                            mpfr_max(pk.lo, pk.lo, aff0.lo, MPFR_RNDD); mpfr_min(pk.hi, pk.hi, aff0.hi, MPFR_RNDU);
                            if (mpfr_cmp(pk.lo, pk.hi) > 0) rc = miv_knapsack_bound(&pk, n0, &V_cur[k0 * n0], p_x0, prec, &sc);
                            miv_clear(&aff0); miv_clear(&lin0); miv_clear(&pt);
                        }
                        miv_mul(&pr, &pz0[k0], &pk); miv_add(&h0, &h0, &pr);
                    }
                    miv_clear(&pk); miv_clear(&pr);
                } else {
                    rc = miv_knapsack_bound(&h0, n0, V_cur, p_x0, prec, &sc);
                    if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                        for (int i = 0; i < n0; ++i) miv_add(&comb_aff[i], &Vc_cur[i], &Ve_cur[i]);
                        Miv aff0, lin0, pt; miv_init(&aff0, prec); miv_init(&lin0, prec); miv_init(&pt, prec);
                        rc = miv_knapsack_bound(&aff0, n0, comb_aff, p_x0, prec, &sc);
                        miv_set_pt_d(&lin0, 0.0);
                        for (int i = 1; i < n0 - 1; ++i) { miv_mul(&pt, &Vb_cur[i], &M1_x0[i]); miv_add(&lin0, &lin0, &pt); }
                        miv_add(&aff0, &aff0, &lin0);
                        mpfr_max(h0.lo, h0.lo, aff0.lo, MPFR_RNDD); mpfr_min(h0.hi, h0.hi, aff0.hi, MPFR_RNDU);
                        if (mpfr_cmp(h0.lo, h0.hi) > 0) rc = miv_knapsack_bound(&h0, n0, V_cur, p_x0, prec, &sc);
                        miv_clear(&aff0); miv_clear(&lin0); miv_clear(&pt);
                    }
                }
                if (rc == R252_OK) {
                    miv_set(&H_out[a][b], &h0); miv_neg(&H_out[b][a], &h0);
                    out_res->H_lo[a * R252_MAX_A + b] = mpfr_get_d(h0.lo, MPFR_RNDD);
                    out_res->H_hi[a * R252_MAX_A + b] = mpfr_get_d(h0.hi, MPFR_RNDU);
                    out_res->H_lo[b * R252_MAX_A + a] = mpfr_get_d(H_out[b][a].lo, MPFR_RNDD);
                    out_res->H_hi[b * R252_MAX_A + a] = mpfr_get_d(H_out[b][a].hi, MPFR_RNDU);
                }
                miv_clear(&h0);
            }
        }
    }

    if (rc == R252_OK && mpfr_nanflag_p()) rc = R252_ERR_MPFR_FLAG;
    if (rc == R252_OK) {
        if (target_action >= 0) {
            int ok = 1;
            for (int b = 0; b < A; ++b) if (b != target_action && !(mpfr_sgn(H_out[target_action][b].lo) > 0)) ok = 0;
            out_res->certified = ok; out_res->decision = ok ? target_action : -1;
        } else {
            int dec = -1, cert = 0;
            for (int a = 0; a < A; ++a) {
                int ok = 1;
                for (int b = 0; b < A; ++b) if (b != a && !(mpfr_sgn(H_out[a][b].lo) > 0)) ok = 0;
                if (ok) { if (dec == -1) { dec = a; cert = 1; } else { cert = 0; dec = -1; break; } }
            }
            out_res->certified = cert; out_res->decision = dec;
        }
    }

    for (size_t i = 0; i < sz_buf; ++i) {
        miv_clear(&V_cur[i]); miv_clear(&V_nxt[i]); miv_clear(&V_std[i]);
        if (use_affine) { miv_clear(&Vc_cur[i]); miv_clear(&Vb_cur[i]); miv_clear(&Ve_cur[i]); miv_clear(&Vc_nxt[i]); miv_clear(&Vb_nxt[i]); miv_clear(&Ve_nxt[i]); }
    }
    free(V_cur); free(V_nxt); free(V_std); free(Vc_cur); free(Vb_cur); free(Ve_cur); free(Vc_nxt); free(Vb_nxt); free(Ve_nxt);
    if (comb_aff) { for (int i = 0; i < n0; ++i) miv_clear(&comb_aff[i]); free(comb_aff); }
    for (int t = 0; t < T; ++t) {
        if (pi_step[t]) {
            int np = (t == 0) ? n_cells_step[0] : n_cells_step[t - 1];
            size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
            for (size_t i = 0; i < szp; ++i) {
                miv_clear(&pi_step[t][i]);
                if (use_affine) { miv_clear(&pi_mid[t][i]); miv_clear(&dpi_box[t][i]); }
            }
            free(pi_step[t]); if (pi_mid) free(pi_mid[t]); if (dpi_box) free(dpi_box[t]);
        }
        free_step_tensor(&sts[t], K);
    }
    free(pi_step); free(pi_mid); free(dpi_box); free(sts);
    for (int k = 0; k < K; ++k) { miv_clear(&pz0[k]); for (int m = 0; m < K; ++m) { miv_clear(&k_mat[k][m]); miv_clear(&b_mat[k][m]); } }
    for (int i = 0; i < n0; ++i) { miv_clear(&p_x0[i]); if (M1_x0) miv_clear(&M1_x0[i]); }
    free(p_x0); free(M1_x0); miv_clear(&s_iv);
    out_res->status = rc; out_res->simplex_checks = sc; out_res->tail_checks = tc;
    out_res->erfc_calls = erfc_cnt; out_res->exp_calls = exp_cnt; out_res->wall_ms = v_now_ms() - t0;
    return rc;
}

static void miv_pow3(Miv *out, const Miv *x, mpfr_prec_t prec) {
    mpfr_t l2, h2; mpfr_inits2(prec, l2, h2, (mpfr_ptr)0);
    mpfr_sqr(l2, x->lo, (mpfr_sgn(x->lo) >= 0) ? MPFR_RNDD : MPFR_RNDU);
    mpfr_sqr(h2, x->hi, (mpfr_sgn(x->hi) >= 0) ? MPFR_RNDU : MPFR_RNDD);
    mpfr_mul(out->lo, x->lo, l2, MPFR_RNDD);
    mpfr_mul(out->hi, x->hi, h2, MPFR_RNDU);
    mpfr_clears(l2, h2, (mpfr_ptr)0);
}

static void mpfr_l3_r3_envelope(
    Miv *out, const Miv *H_raw, const Miv *H_a, const Miv *H_b,
    const Miv *h0, const Miv *c2, const Miv *c3, const Miv *R,
    double s_a, double s_b, double hs_center, int T, double alpha_step, mpfr_prec_t prec, long long *exp_cnt
) {
    mpfr_prec_t hp = (prec < 160) ? 160 : prec;
    Miv sa_iv, sb_iv, ua, ub, hs_iv, uh, ta, tb, one, two;
    miv_init(&sa_iv, hp); miv_init(&sb_iv, hp); miv_init(&ua, hp); miv_init(&ub, hp);
    miv_init(&hs_iv, hp); miv_init(&uh, hp); miv_init(&ta, hp); miv_init(&tb, hp);
    miv_init(&one, hp); miv_init(&two, hp);
    miv_set_pt_d(&sa_iv, s_a); miv_set_pt_d(&sb_iv, s_b); miv_set_pt_d(&one, 1.0); miv_set_pt_d(&two, 2.0);
    { Miv d1, d2; miv_init(&d1, hp); miv_init(&d2, hp);
      miv_mul(&d1, &two, &sb_iv); miv_div(&ua, &one, &d1);
      miv_mul(&d2, &two, &sa_iv); miv_div(&ub, &one, &d2);
      /* Use the exact caller expansion center hs_center (zero hs_d vs hs_f mismatch!) */
      if (!(isfinite(hs_center) && hs_center >= s_a && hs_center <= s_b)) {
          miv_set(out, H_raw);
          miv_clear(&d1); miv_clear(&d2);
          miv_clear(&sa_iv); miv_clear(&sb_iv); miv_clear(&ua); miv_clear(&ub); miv_clear(&hs_iv);
          miv_clear(&uh); miv_clear(&ta); miv_clear(&tb); miv_clear(&one); miv_clear(&two);
          return;
      }
      miv_set_pt_d(&hs_iv, hs_center); miv_mul(&d1, &two, &hs_iv); miv_div(&uh, &one, &d1);
      miv_sub(&ta, &ua, &uh); miv_sub(&tb, &ub, &uh);
      miv_clear(&d1); miv_clear(&d2); }
    if (!(mpfr_sgn(ta.hi) < 0 && mpfr_sgn(tb.lo) > 0)) {
        miv_set(out, H_raw);
        miv_clear(&sa_iv); miv_clear(&sb_iv); miv_clear(&ua); miv_clear(&ub); miv_clear(&hs_iv);
        miv_clear(&uh); miv_clear(&ta); miv_clear(&tb); miv_clear(&one); miv_clear(&two);
        return;
    }

    Miv h_a_h, h_b_h, h0_h, c2_h, c3_h, r_h, T_iv, al_iv, Tal;
    miv_init(&h_a_h, hp); miv_init(&h_b_h, hp); miv_init(&h0_h, hp); miv_init(&c2_h, hp);
    miv_init(&c3_h, hp); miv_init(&r_h, hp); miv_init(&T_iv, hp); miv_init(&al_iv, hp); miv_init(&Tal, hp);
    miv_set(&h_a_h, H_a); miv_set(&h_b_h, H_b); miv_set(&h0_h, h0); miv_set(&c2_h, c2); miv_set(&c3_h, c3); miv_set(&r_h, R);
    miv_set_pt_d(&T_iv, (double)T); miv_set_pt_d(&al_iv, alpha_step); miv_mul(&Tal, &T_iv, &al_iv);

    Miv pa, pb, exa, exb, Fa_orig, Fb_orig, Fa, Fb;
    miv_init(&pa, hp); miv_init(&pb, hp); miv_init(&exa, hp); miv_init(&exb, hp);
    miv_init(&Fa_orig, hp); miv_init(&Fb_orig, hp); miv_init(&Fa, hp); miv_init(&Fb, hp);
    miv_mul(&pa, &Tal, &ta); miv_exp(&exa, &pa, exp_cnt); miv_mul(&Fa_orig, &exa, &h_b_h);
    miv_mul(&pb, &Tal, &tb); miv_exp(&exb, &pb, exp_cnt); miv_mul(&Fb_orig, &exb, &h_a_h);
    miv_set(&Fa, &Fa_orig); miv_set(&Fb, &Fb_orig);

    mpfr_t c3m_v, dc3_rad, r_max, r_ep, t1, t2, t3, t4;
    mpfr_inits2(hp, c3m_v, dc3_rad, r_max, r_ep, t1, t2, t3, t4, (mpfr_ptr)0);
    mpfr_add(c3m_v, c3_h.lo, c3_h.hi, MPFR_RNDN); mpfr_div_2ui(c3m_v, c3m_v, 1, MPFR_RNDN);
    mpfr_sub(t1, c3_h.hi, c3m_v, MPFR_RNDU); mpfr_sub(t2, c3m_v, c3_h.lo, MPFR_RNDU);
    mpfr_max(dc3_rad, t1, t2, MPFR_RNDU);
    mpfr_abs(t1, r_h.lo, MPFR_RNDU); mpfr_abs(t2, r_h.hi, MPFR_RNDU); mpfr_max(r_max, t1, t2, MPFR_RNDU);
    Miv c3_mid_iv, ta3, tb3; miv_init(&c3_mid_iv, hp); miv_init(&ta3, hp); miv_init(&tb3, hp);
    mpfr_set(c3_mid_iv.lo, c3m_v, MPFR_RNDD); mpfr_set(c3_mid_iv.hi, c3m_v, MPFR_RNDU);
    if (mpfr_sgn(c3m_v) != 0 || mpfr_sgn(dc3_rad) > 0) {
        miv_pow3(&ta3, &ta, hp); miv_pow3(&tb3, &tb, hp);
        Miv mt; miv_init(&mt, hp);
        miv_mul(&mt, &c3_mid_iv, &ta3); miv_sub(&Fa, &Fa, &mt);
        miv_mul(&mt, &c3_mid_iv, &tb3); miv_sub(&Fb, &Fb, &mt);
        mpfr_abs(t1, ta.lo, MPFR_RNDU); mpfr_abs(t2, ta.hi, MPFR_RNDU); mpfr_max(t3, t1, t2, MPFR_RNDU);
        mpfr_abs(t1, tb.lo, MPFR_RNDU); mpfr_abs(t2, tb.hi, MPFR_RNDU); mpfr_max(t4, t1, t2, MPFR_RNDU);
        mpfr_max(t3, t3, t4, MPFR_RNDU); mpfr_pow_ui(t4, t3, 3, MPFR_RNDU);
        mpfr_fma(r_ep, dc3_rad, t4, r_max, MPFR_RNDU);
        miv_clear(&mt);
    } else mpfr_set(r_ep, r_max, MPFR_RNDU);

    Miv diff_ab, ndiff_ab, dm0, dma, dmb;
    miv_init(&diff_ab, hp); miv_init(&ndiff_ab, hp); miv_init(&dm0, hp); miv_init(&dma, hp); miv_init(&dmb, hp);
    miv_sub(&diff_ab, &ta, &tb); miv_neg(&ndiff_ab, &diff_ab);
    miv_mul(&dm0, &ta, &tb); miv_mul(&dma, &ta, &diff_ab); miv_mul(&dmb, &tb, &ndiff_ab);
    if (!(mpfr_sgn(dma.lo) > 0 && mpfr_sgn(dm0.hi) < 0 && mpfr_sgn(dmb.lo) > 0)) {
        miv_set(out, H_raw);
    } else {
        Miv sum_tatb, pm_c2, pm_c1, p0_c2, p0_c1, pp_c2, pp_c1, ntb, nsum, nta;
        miv_init(&sum_tatb, hp); miv_init(&pm_c2, hp); miv_init(&pm_c1, hp); miv_init(&p0_c2, hp);
        miv_init(&p0_c1, hp); miv_init(&pp_c2, hp); miv_init(&pp_c1, hp);
        miv_init(&ntb, hp); miv_init(&nsum, hp); miv_init(&nta, hp);
        miv_add(&sum_tatb, &ta, &tb); miv_neg(&ntb, &tb); miv_neg(&nsum, &sum_tatb); miv_neg(&nta, &ta);
        miv_div(&pm_c2, &one, &dma); miv_div(&pm_c1, &ntb, &dma);
        miv_div(&p0_c2, &one, &dm0); miv_div(&p0_c1, &nsum, &dm0);
        miv_div(&pp_c2, &one, &dmb); miv_div(&pp_c1, &nta, &dmb);

        Miv g3_min, half_iv; miv_init(&g3_min, hp); miv_init(&half_iv, hp);
        miv_set_pt_d(&half_iv, 0.5);
        /* -2/(3*sqrt(3)) outward */
        { Miv thr, sq3, neg2; miv_init(&thr, hp); miv_init(&sq3, hp); miv_init(&neg2, hp);
          miv_set_pt_d(&thr, 3.0); miv_sqrt(&sq3, &thr); miv_mul(&sq3, &thr, &sq3);
          miv_set_pt_d(&neg2, -2.0); miv_div(&g3_min, &neg2, &sq3);
          miv_clear(&thr); miv_clear(&sq3); miv_clear(&neg2); }

        mpfr_t glob_lo, glob_hi; mpfr_inits2(hp, glob_lo, glob_hi, (mpfr_ptr)0);
        mpfr_set_inf(glob_lo, 1); mpfr_set_inf(glob_hi, -1);

        const int M_HALF = 16;
        for (int side = 0; side < 2; ++side) {
            Miv te, Fe_o; miv_init(&te, hp); miv_init(&Fe_o, hp);
            miv_set(&te, (side == 0) ? &ta : &tb);
            miv_set(&Fe_o, (side == 0) ? &Fa_orig : &Fb_orig);
            mpfr_t h_s, h_e; mpfr_inits2(hp, h_s, h_e, (mpfr_ptr)0);
            if (side == 0) { mpfr_set(h_s, ta.lo, MPFR_RNDD); mpfr_set_zero(h_e, 1); }
            else { mpfr_set_zero(h_s, 1); mpfr_set(h_e, tb.hi, MPFR_RNDU); }

            Miv te2, te3; miv_init(&te2, hp); miv_init(&te3, hp);
            miv_sqr(&te2, &te); miv_pow3(&te3, &te, hp);

            for (int k = 0; k < M_HALF; ++k) {
                Miv tk, tk2, tk3, pm, p0, pp, Fk, pr, z0;
                miv_init(&tk, hp); miv_init(&tk2, hp); miv_init(&tk3, hp);
                miv_init(&pm, hp); miv_init(&p0, hp); miv_init(&pp, hp); miv_init(&Fk, hp); miv_init(&pr, hp); miv_init(&z0, hp);
                miv_set_pt_d(&z0, 0.0);

                mpfr_t sp_d, sp_u, df; mpfr_inits2(hp, sp_d, sp_u, df, (mpfr_ptr)0);
                mpfr_sub(sp_d, h_e, h_s, MPFR_RNDD); mpfr_sub(sp_u, h_e, h_s, MPFR_RNDU);
                if (k == 0) mpfr_set(tk.lo, h_s, MPFR_RNDD);
                else { mpfr_mul_si(df, sp_d, k, MPFR_RNDD); mpfr_div_si(df, df, M_HALF, MPFR_RNDD); mpfr_add(tk.lo, h_s, df, MPFR_RNDD); }
                if (k == M_HALF - 1) mpfr_set(tk.hi, h_e, MPFR_RNDU);
                else { mpfr_mul_si(df, sp_u, k + 1, MPFR_RNDU); mpfr_div_si(df, df, M_HALF, MPFR_RNDU); mpfr_add(tk.hi, h_s, df, MPFR_RNDU); }
                mpfr_clears(sp_d, sp_u, df, (mpfr_ptr)0);

                miv_sqr(&tk2, &tk); miv_pow3(&tk3, &tk, hp);
                /* pm = pm_c2*tk2 + pm_c1*tk */
                miv_mul(&pm, &pm_c2, &tk2); miv_mul(&pr, &pm_c1, &tk); miv_add(&pm, &pm, &pr);
                miv_mul(&p0, &p0_c2, &tk2); miv_mul(&pr, &p0_c1, &tk); miv_add(&p0, &p0, &pr); miv_add(&p0, &p0, &one);
                miv_mul(&pp, &pp_c2, &tk2); miv_mul(&pr, &pp_c1, &tk); miv_add(&pp, &pp, &pr);

                miv_mul(&Fk, &pm, &Fa); miv_mul(&pr, &p0, &h0_h); miv_add(&Fk, &Fk, &pr);
                miv_mul(&pr, &pp, &Fb); miv_add(&Fk, &Fk, &pr);
                if (mpfr_sgn(c3m_v) != 0) { miv_mul(&pr, &c3_mid_iv, &tk3); miv_add(&Fk, &Fk, &pr); }

                mpfr_t ta1, ta2_x, tla, rloc, pm_m, pp_m, remk;
                mpfr_inits2(hp, ta1, ta2_x, tla, rloc, pm_m, pp_m, remk, (mpfr_ptr)0);
                mpfr_abs(ta1, tk.lo, MPFR_RNDU); mpfr_abs(ta2_x, tk.hi, MPFR_RNDU); mpfr_max(tla, ta1, ta2_x, MPFR_RNDU);
                if (mpfr_sgn(dc3_rad) > 0) { mpfr_pow_ui(ta1, tla, 3, MPFR_RNDU); mpfr_fma(rloc, dc3_rad, ta1, r_max, MPFR_RNDU); }
                else mpfr_set(rloc, r_max, MPFR_RNDU);
                mpfr_abs(ta1, pm.lo, MPFR_RNDU); mpfr_abs(ta2_x, pm.hi, MPFR_RNDU); mpfr_max(pm_m, ta1, ta2_x, MPFR_RNDU);
                mpfr_abs(ta1, pp.lo, MPFR_RNDU); mpfr_abs(ta2_x, pp.hi, MPFR_RNDU); mpfr_max(pp_m, ta1, ta2_x, MPFR_RNDU);
                mpfr_add(ta1, pm_m, pp_m, MPFR_RNDU); mpfr_fma(remk, ta1, r_ep, rloc, MPFR_RNDU);
                mpfr_sub(Fk.lo, Fk.lo, remk, MPFR_RNDD); mpfr_add(Fk.hi, Fk.hi, remk, MPFR_RNDU);
                mpfr_clears(ta1, ta2_x, tla, rloc, pm_m, pp_m, remk, (mpfr_ptr)0);

                /* Convex Secant2 */
                {
                    Miv th_r, th_l, th_h, oml, omh, la, lb, lin, g2, g3, sec, q2, q3, thr, r4d;
                    miv_init(&th_r, hp); miv_init(&th_l, hp); miv_init(&th_h, hp); miv_init(&oml, hp); miv_init(&omh, hp);
                    miv_init(&la, hp); miv_init(&lb, hp); miv_init(&lin, hp); miv_init(&g2, hp); miv_init(&g3, hp);
                    miv_init(&sec, hp); miv_init(&q2, hp); miv_init(&q3, hp); miv_init(&thr, hp); miv_init(&r4d, hp);
                    miv_div(&th_r, &tk, &te);
                    mpfr_t thl_v, thh_v; mpfr_inits2(hp, thl_v, thh_v, (mpfr_ptr)0);
                    mpfr_max(thl_v, z0.lo, th_r.lo, MPFR_RNDD); mpfr_min(thl_v, thl_v, one.hi, MPFR_RNDD);
                    mpfr_max(thh_v, z0.lo, th_r.hi, MPFR_RNDU); mpfr_min(thh_v, thh_v, one.hi, MPFR_RNDU);
                    if (mpfr_cmp(thl_v, thh_v) > 0) { mpfr_set_zero(thl_v, 1); mpfr_set_d(thh_v, 1.0, MPFR_RNDU); }
                    mpfr_set(th_l.lo, thl_v, MPFR_RNDD); mpfr_set(th_l.hi, thl_v, MPFR_RNDU);
                    mpfr_set(th_h.lo, thh_v, MPFR_RNDD); mpfr_set(th_h.hi, thh_v, MPFR_RNDU);

                    miv_sub(&oml, &one, &th_l); miv_sub(&omh, &one, &th_h);
                    miv_mul(&la, &oml, &h0_h); miv_mul(&pr, &th_l, &Fe_o); miv_add(&la, &la, &pr);
                    miv_mul(&lb, &omh, &h0_h); miv_mul(&pr, &th_h, &Fe_o); miv_add(&lb, &lb, &pr);
                    mpfr_min(lin.lo, la.lo, lb.lo, MPFR_RNDD); mpfr_max(lin.hi, la.hi, lb.hi, MPFR_RNDU);

                    Miv g2a, g2b, m1; miv_init(&g2a, hp); miv_init(&g2b, hp); miv_init(&m1, hp);
                    miv_sub(&m1, &th_l, &one); miv_mul(&g2a, &th_l, &m1);
                    miv_sub(&m1, &th_h, &one); miv_mul(&g2b, &th_h, &m1);
                    mpfr_min(g2.lo, g2a.lo, g2b.lo, MPFR_RNDD); mpfr_max(g2.hi, g2a.hi, g2b.hi, MPFR_RNDU);
                    if (mpfr_cmp_d(thl_v, 0.5) <= 0 && mpfr_cmp_d(thh_v, 0.5) >= 0) mpfr_set_d(g2.lo, -0.25, MPFR_RNDD);
                    mpfr_t q25; mpfr_init2(q25, hp); mpfr_set_d(q25, -0.25, MPFR_RNDD);
                    mpfr_max(g2.lo, g2.lo, q25, MPFR_RNDD); mpfr_min(g2.hi, g2.hi, z0.hi, MPFR_RNDU);
                    mpfr_clear(q25);

                    miv_mul(&q2, &te2, &g2); miv_mul(&pr, &c2_h, &q2); miv_add(&sec, &lin, &pr);

                    Miv g3a, g3b, sq_t; miv_init(&g3a, hp); miv_init(&g3b, hp); miv_init(&sq_t, hp);
                    miv_sqr(&sq_t, &th_l); miv_sub(&m1, &sq_t, &one); miv_mul(&g3a, &th_l, &m1);
                    miv_sqr(&sq_t, &th_h); miv_sub(&m1, &sq_t, &one); miv_mul(&g3b, &th_h, &m1);
                    mpfr_min(g3.lo, g3a.lo, g3b.lo, MPFR_RNDD); mpfr_max(g3.hi, g3a.hi, g3b.hi, MPFR_RNDU);
                    if (mpfr_cmp_d(thl_v, 0.5773502692) <= 0 && mpfr_cmp_d(thh_v, 0.5773502691) >= 0) mpfr_set(g3.lo, g3_min.lo, MPFR_RNDD);
                    mpfr_max(g3.lo, g3.lo, g3_min.lo, MPFR_RNDD); mpfr_min(g3.hi, g3.hi, z0.hi, MPFR_RNDU);

                    miv_mul(&q3, &te3, &g3); miv_mul(&pr, &c3_h, &q3); miv_add(&sec, &sec, &pr);
                    Miv th_iv; miv_init(&th_iv, hp); mpfr_set(th_iv.lo, thl_v, MPFR_RNDD); mpfr_set(th_iv.hi, thh_v, MPFR_RNDU);
                    miv_mul(&thr, &th_iv, &r_h); miv_sub(&r4d, &r_h, &thr); miv_add(&sec, &sec, &r4d);

                    mpfr_t il, ih; mpfr_inits2(hp, il, ih, (mpfr_ptr)0);
                    mpfr_max(il, Fk.lo, sec.lo, MPFR_RNDD); mpfr_min(ih, Fk.hi, sec.hi, MPFR_RNDU);
                    if (mpfr_cmp(il, ih) <= 0) { mpfr_set(Fk.lo, il, MPFR_RNDD); mpfr_set(Fk.hi, ih, MPFR_RNDU); }
                    mpfr_clears(il, ih, thl_v, thh_v, (mpfr_ptr)0);
                    miv_clear(&g2a); miv_clear(&g2b); miv_clear(&m1); miv_clear(&g3a); miv_clear(&g3b); miv_clear(&sq_t); miv_clear(&th_iv);
                    miv_clear(&th_r); miv_clear(&th_l); miv_clear(&th_h); miv_clear(&oml); miv_clear(&omh);
                    miv_clear(&la); miv_clear(&lb); miv_clear(&lin); miv_clear(&g2); miv_clear(&g3);
                    miv_clear(&sec); miv_clear(&q2); miv_clear(&q3); miv_clear(&thr); miv_clear(&r4d);
                }

                /* Unscale exp(-T*alpha*tk) * Fk */
                Miv nTal, arg_u, un, Hk; miv_init(&nTal, hp); miv_init(&arg_u, hp); miv_init(&un, hp); miv_init(&Hk, hp);
                miv_neg(&nTal, &Tal); miv_mul(&arg_u, &nTal, &tk); miv_exp(&un, &arg_u, exp_cnt); miv_mul(&Hk, &un, &Fk);
                mpfr_min(glob_lo, glob_lo, Hk.lo, MPFR_RNDD); mpfr_max(glob_hi, glob_hi, Hk.hi, MPFR_RNDU);
                miv_clear(&nTal); miv_clear(&arg_u); miv_clear(&un); miv_clear(&Hk);
                miv_clear(&tk); miv_clear(&tk2); miv_clear(&tk3); miv_clear(&pm); miv_clear(&p0); miv_clear(&pp); miv_clear(&Fk); miv_clear(&pr); miv_clear(&z0);
            }
            miv_clear(&te); miv_clear(&Fe_o); miv_clear(&te2); miv_clear(&te3);
            mpfr_clears(h_s, h_e, (mpfr_ptr)0);
        }

        mpfr_max(out->lo, H_raw->lo, glob_lo, MPFR_RNDD);
        mpfr_min(out->hi, H_raw->hi, glob_hi, MPFR_RNDU);
        if (mpfr_cmp(out->lo, out->hi) > 0) miv_set(out, H_raw);

        mpfr_clears(glob_lo, glob_hi, (mpfr_ptr)0);
        miv_clear(&sum_tatb); miv_clear(&pm_c2); miv_clear(&pm_c1); miv_clear(&p0_c2); miv_clear(&p0_c1);
        miv_clear(&pp_c2); miv_clear(&pp_c1); miv_clear(&ntb); miv_clear(&nsum); miv_clear(&nta);
        miv_clear(&g3_min); miv_clear(&half_iv);
    }

    mpfr_clears(c3m_v, dc3_rad, r_max, r_ep, t1, t2, t3, t4, (mpfr_ptr)0);
    miv_clear(&c3_mid_iv); miv_clear(&ta3); miv_clear(&tb3);
    miv_clear(&diff_ab); miv_clear(&ndiff_ab); miv_clear(&dm0); miv_clear(&dma); miv_clear(&dmb);
    miv_clear(&pa); miv_clear(&pb); miv_clear(&exa); miv_clear(&exb);
    miv_clear(&Fa_orig); miv_clear(&Fb_orig); miv_clear(&Fa); miv_clear(&Fb);
    miv_clear(&h_a_h); miv_clear(&h_b_h); miv_clear(&h0_h); miv_clear(&c2_h); miv_clear(&c3_h); miv_clear(&r_h);
    miv_clear(&T_iv); miv_clear(&al_iv); miv_clear(&Tal);
    miv_clear(&sa_iv); miv_clear(&sb_iv); miv_clear(&ua); miv_clear(&ub); miv_clear(&hs_iv);
    miv_clear(&uh); miv_clear(&ta); miv_clear(&tb); miv_clear(&one); miv_clear(&two);
}

static int verify_segment_internal(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, double alpha_step, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    const Miv H_a_in[R252_MAX_A][R252_MAX_A], const Miv H_b_in[R252_MAX_A][R252_MAX_A],
    int vmode, mpfr_prec_t prec, R252ReuseCache *cache, R252DPResult *out_res
) {
    double t0 = v_now_ms();
    memset(out_res, 0, sizeof(*out_res));
    out_res->decision = -1; out_res->target_action = target_action;
    out_res->mpfr_prec = (int)prec; out_res->verifier_mode = vmode;
    for (int i = 0; i < R252_MAX_A * R252_MAX_A; ++i) { out_res->H_lo[i] = -INFINITY; out_res->H_hi[i] = INFINITY; }

    int K = model->K, A = risk->num_actions;
    if (g_aux_invalid || g_aux_enabled) {
        out_res->status = R252_ERR_INVALID_INPUT;
        return out_res->status;
    }
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK ||
        !isfinite(s_a) || !isfinite(s_b) || s_a <= 0.0 || s_a >= s_b ||
        !isfinite(delta_a) || !isfinite(delta_b) || delta_a > delta_b || !isfinite(alpha_step)) {
        out_res->status = R252_ERR_INVALID_INPUT; return out_res->status;
    }
    int off[R252_MAX_T], tot_cells = 0, max_n = 0;
    int rc = audit_partitions(n_cells_step, pu, pv, T, off, &tot_cells, &max_n);
    if (rc != R252_OK) { out_res->status = rc; return rc; }

    mpfr_clear_flags();
    long long sc = 0, tc = 0, erfc_cnt = 0, exp_cnt = 0;

    double hs_d_seg = 0.5 * (s_a + s_b);
    Miv s_a_iv, s_b_iv, s_seg_iv, u_a_iv, u_b_iv, hat_u_iv, hat_s_iv, du_iv;
    Miv tau_iv, tau2_iv, tau3_iv, tau4_iv, tau5_iv, tau6_iv;
    Miv one_iv, half_iv, sixth_iv, alpha_iv, abs_alpha_iv, alpha2_iv, exp_du_alpha_iv, tail_exp_fac;
    miv_init(&s_a_iv, prec); miv_init(&s_b_iv, prec); miv_init(&s_seg_iv, prec);
    miv_init(&u_a_iv, prec); miv_init(&u_b_iv, prec); miv_init(&hat_u_iv, prec); miv_init(&hat_s_iv, prec); miv_init(&du_iv, prec);
    miv_init(&tau_iv, prec); miv_init(&tau2_iv, prec); miv_init(&tau3_iv, prec); miv_init(&tau4_iv, prec);
    miv_init(&tau5_iv, prec); miv_init(&tau6_iv, prec);
    miv_init(&one_iv, prec); miv_init(&half_iv, prec); miv_init(&sixth_iv, prec);
    miv_init(&alpha_iv, prec); miv_init(&abs_alpha_iv, prec); miv_init(&alpha2_iv, prec);
    miv_init(&exp_du_alpha_iv, prec); miv_init(&tail_exp_fac, prec);

    miv_set_pt_d(&one_iv, 1.0); miv_set_pt_d(&half_iv, 0.5);
    { Miv six; miv_init(&six, prec); miv_set_pt_d(&six, 6.0); miv_div(&sixth_iv, &one_iv, &six); miv_clear(&six); }
    miv_set_pt_d(&s_a_iv, s_a); miv_set_pt_d(&s_b_iv, s_b); miv_set_d(&s_seg_iv, s_a, s_b);
    miv_set_pt_d(&alpha_iv, alpha_step); miv_set_pt_d(&abs_alpha_iv, fabs(alpha_step)); miv_sqr(&alpha2_iv, &alpha_iv);
    { Miv two_sa, two_sb, dl, dr, two_hs;
      miv_init(&two_sa, prec); miv_init(&two_sb, prec); miv_init(&dl, prec); miv_init(&dr, prec); miv_init(&two_hs, prec);
      miv_mul_d(&two_sa, &s_a_iv, 2.0); miv_mul_d(&two_sb, &s_b_iv, 2.0);
      miv_div(&u_a_iv, &one_iv, &two_sb); miv_div(&u_b_iv, &one_iv, &two_sa);
      hs_d_seg = 1.0 / (mpfr_get_d(u_a_iv.lo, MPFR_RNDN) + mpfr_get_d(u_b_iv.hi, MPFR_RNDN));
      if (!(hs_d_seg >= s_a && hs_d_seg <= s_b)) hs_d_seg = 0.5 * (s_a + s_b);
      miv_set_pt_d(&hat_s_iv, hs_d_seg); miv_mul_d(&two_hs, &hat_s_iv, 2.0); miv_div(&hat_u_iv, &one_iv, &two_hs);
      miv_sub(&dl, &hat_u_iv, &u_a_iv); miv_sub(&dr, &u_b_iv, &hat_u_iv);
      mpfr_t mx_d; mpfr_init2(mx_d, prec); mpfr_max(mx_d, dl.hi, dr.hi, MPFR_RNDU);
      mpfr_set_zero(du_iv.lo, 1); mpfr_set(du_iv.hi, mx_d, MPFR_RNDU);
      mpfr_neg(tau_iv.lo, mx_d, MPFR_RNDD); mpfr_set(tau_iv.hi, mx_d, MPFR_RNDU);
      miv_sqr(&tau2_iv, &tau_iv); miv_mul(&tau3_iv, &tau2_iv, &tau_iv); miv_sqr(&tau4_iv, &tau2_iv);
      miv_mul(&tau5_iv, &tau4_iv, &tau_iv); miv_mul(&tau6_iv, &tau4_iv, &tau2_iv);
      mpfr_clear(mx_d); miv_clear(&two_sa); miv_clear(&two_sb); miv_clear(&dl); miv_clear(&dr); miv_clear(&two_hs); }
    { Miv da, half_t2; miv_init(&da, prec); miv_init(&half_t2, prec);
      miv_mul(&da, &du_iv, &abs_alpha_iv); miv_exp(&exp_du_alpha_iv, &da, &exp_cnt);
      miv_mul(&half_t2, &half_iv, &tau2_iv); miv_mul(&tail_exp_fac, &half_t2, &exp_du_alpha_iv);
      miv_clear(&da); miv_clear(&half_t2); }

    uint64_t eff_step_mask = use_affine ? ((aff_step_mask == 0ULL) ? (~0ULL) : aff_step_mask) : 0ULL;
    uint32_t eff_mode_mask = use_affine ? ((aff_mode_mask == 0U) ? (~0U) : aff_mode_mask) : 0U;
    use_affine = (eff_step_mask != 0ULL && eff_mode_mask != 0U) ? 1 : 0;

    Miv pz0[R252_MAX_K]; for (int k = 0; k < K; ++k) miv_init(&pz0[k], prec);
    int n0 = n_cells_step[0];
    Miv *p_x0 = (Miv *)malloc((size_t)n0 * sizeof(Miv));
    Miv *M1_x0 = use_affine ? (Miv *)malloc((size_t)n0 * sizeof(Miv)) : NULL;
    for (int i = 0; i < n0; ++i) { miv_init(&p_x0[i], prec); if (M1_x0) miv_init(&M1_x0[i], prec); }
    rc = r252_get_or_build_x0_slabs(cache, model, K, n0, pu, pv, use_affine, vmode, prec,
                                    pz0, p_x0, M1_x0, &sc, &erfc_cnt, &exp_cnt);

    int k_rows = model->has_markov_memory ? K : 1;
    Miv k_mat[R252_MAX_K][R252_MAX_K], b_mat[R252_MAX_K][R252_MAX_K];
    for (int k = 0; k < K; ++k) for (int m = 0; m < K; ++m) {
        miv_init(&k_mat[k][m], prec); miv_init(&b_mat[k][m], prec);
        miv_set_pt_d(&k_mat[k][m], model->kappa[k * R252_MAX_K + m]);
        miv_set_pt_d(&b_mat[k][m], model->b_gate[k * R252_MAX_K + m]);
    }

    Miv **pi_step = (Miv **)calloc((size_t)T, sizeof(Miv *));
    Miv **pi_mid = use_affine ? (Miv **)calloc((size_t)T, sizeof(Miv *)) : NULL;
    Miv **dpi_box = use_affine ? (Miv **)calloc((size_t)T, sizeof(Miv *)) : NULL;
    StepTensor *st_hat = (StepTensor *)calloc((size_t)T, sizeof(StepTensor));
    StepTensor *st_box = (StepTensor *)calloc((size_t)T, sizeof(StepTensor));
    Miv **Ksb_step = (Miv **)calloc((size_t)T, sizeof(Miv *));
    Miv **Kr2sb_step = (Miv **)calloc((size_t)T, sizeof(Miv *));

    for (int t = 0; t < T && rc == R252_OK; ++t) {
        int po = (t == 0) ? 0 : off[t - 1];
        int np = n_cells_step[(t == 0) ? 0 : (t - 1)], nc = n_cells_step[t];
        const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];
        size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
        pi_step[t] = (Miv *)malloc(szp * sizeof(Miv));
        if (use_affine) { pi_mid[t] = (Miv *)malloc(szp * sizeof(Miv)); dpi_box[t] = (Miv *)malloc(szp * sizeof(Miv)); }
        for (size_t i = 0; i < szp; ++i) {
            miv_init(&pi_step[t][i], prec);
            if (use_affine) { miv_init(&pi_mid[t][i], prec); miv_init(&dpi_box[t][i], prec); }
        }
        int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
        if (cache) { if (aff_t) cache->aff_steps_evaluated++; else cache->noaff_steps_evaluated++; }
        rc = r252_get_or_build_gate_step(cache, k_rows, K, np, up, vp, aff_t, k_mat, b_mat, prec,
                                         pi_step[t], aff_t ? pi_mid[t] : NULL, aff_t ? dpi_box[t] : NULL, &sc, &exp_cnt);
        if (rc == R252_OK) { g_aux_cur_t = t; rc = compute_step_tensor(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc, &hat_s_iv, 1, aff_t, eff_mode_mask, vmode, prec, &st_hat[t], &sc, &tc, &erfc_cnt, &exp_cnt); }
        if (rc == R252_OK) { g_aux_cur_t = t; rc = compute_step_tensor(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc, &s_seg_iv, 0, 0, 0U, vmode, prec, &st_box[t], &sc, &tc, &erfc_cnt, &exp_cnt); }
        if (rc == R252_OK) {
            size_t skt = (size_t)K * (size_t)np * 2;
            Ksb_step[t] = (Miv *)malloc(skt * sizeof(Miv)); Kr2sb_step[t] = (Miv *)malloc(skt * sizeof(Miv));
            for (size_t i = 0; i < skt; ++i) { miv_init(&Ksb_step[t][i], prec); miv_init(&Kr2sb_step[t][i], prec); }
            rc = compute_sb_tails(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc, &s_b_iv, st_hat[t].a_cells, vmode, prec, Ksb_step[t], Kr2sb_step[t], &tc, &erfc_cnt, &exp_cnt);
        }
    }

    size_t sz_buf = (size_t)K * (size_t)max_n;
    Miv *V0_cur = (Miv *)malloc(sz_buf * sizeof(Miv)), *V0_nxt = (Miv *)malloc(sz_buf * sizeof(Miv)), *V0_std = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *Vbox_cur = (Miv *)malloc(sz_buf * sizeof(Miv)), *Vbox_nxt = (Miv *)malloc(sz_buf * sizeof(Miv)), *Vbox_std = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *c1_cur = (Miv *)malloc(sz_buf * sizeof(Miv)), *c1_nxt = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *c2_cur = (Miv *)malloc(sz_buf * sizeof(Miv)), *c2_nxt = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *c3_cur = (Miv *)malloc(sz_buf * sizeof(Miv)), *c3_nxt = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *R_cur = (Miv *)malloc(sz_buf * sizeof(Miv)), *R_nxt = (Miv *)malloc(sz_buf * sizeof(Miv));
    Miv *Vc_cur = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Vb_cur = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Ve_cur = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Vc_nxt = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Vb_nxt = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *Ve_nxt = use_affine ? (Miv *)malloc(sz_buf * sizeof(Miv)) : NULL;
    Miv *comb_c1 = (Miv *)malloc((size_t)max_n * sizeof(Miv)), *comb_c2 = (Miv *)malloc((size_t)max_n * sizeof(Miv));
    Miv *comb_c3 = (Miv *)malloc((size_t)max_n * sizeof(Miv)), *comb_R = (Miv *)malloc((size_t)max_n * sizeof(Miv));
    Miv *comb_aff = use_affine ? (Miv *)malloc((size_t)n0 * sizeof(Miv)) : NULL;
    Miv *maxB_i = (Miv *)malloc((size_t)max_n * sizeof(Miv)), *w_ab_i = (Miv *)malloc((size_t)max_n * sizeof(Miv));
    int *cap_needed = (int *)malloc((size_t)max_n * sizeof(int));

    for (size_t i = 0; i < sz_buf; ++i) {
        miv_init(&V0_cur[i], prec); miv_init(&V0_nxt[i], prec); miv_init(&V0_std[i], prec);
        miv_init(&Vbox_cur[i], prec); miv_init(&Vbox_nxt[i], prec); miv_init(&Vbox_std[i], prec);
        miv_init(&c1_cur[i], prec); miv_init(&c1_nxt[i], prec); miv_init(&c2_cur[i], prec); miv_init(&c2_nxt[i], prec);
        miv_init(&c3_cur[i], prec); miv_init(&c3_nxt[i], prec); miv_init(&R_cur[i], prec); miv_init(&R_nxt[i], prec);
        if (use_affine) {
            miv_init(&Vc_cur[i], prec); miv_init(&Vb_cur[i], prec); miv_init(&Ve_cur[i], prec);
            miv_init(&Vc_nxt[i], prec); miv_init(&Vb_nxt[i], prec); miv_init(&Ve_nxt[i], prec);
        }
    }
    for (int i = 0; i < max_n; ++i) {
        miv_init(&comb_c1[i], prec); miv_init(&comb_c2[i], prec); miv_init(&comb_c3[i], prec); miv_init(&comb_R[i], prec);
        miv_init(&maxB_i[i], prec); miv_init(&w_ab_i[i], prec);
    }
    if (comb_aff) for (int i = 0; i < n0; ++i) miv_init(&comb_aff[i], prec);

    Miv H_fin[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_init(&H_fin[a][b], prec);
    mpfr_t zero_z; mpfr_init2(zero_z, prec); mpfr_set_zero(zero_z, 1);
    /* Hoisted scratch variables for zero per-iteration heap allocations inside (a,b,t,i,j) loops */
    Miv h_boxB, h_c1t, h_c2t2, h_c3t3, h_poly, h_rcnd, h_btay, h_Bi_c;
    Miv h_av, h_reff, h_ta1, h_fac, h_tc1;
    Miv h_ta, h_ta2, h_ta3, h_ht2, h_st3, h_tmp, h_t4, h_t5, h_t6, h_z1, h_z2, h_z3, h_rp, h_i4, h_i5;
    Miv h_wiv, h_exw, h_hw2, h_sw3, h_rho, h_rbx, h_tre;
    Miv h_e0, h_e1, h_e2, h_e3, h_eR, h_eb;
    Miv h_exw2, h_tb, h_tc, h_sye;
    mpfr_t h_rl, h_rh, h_a1, h_a2, h_amx, h_alm, h_ahm, h_mxa, h_wab;
    mpfr_t h_w2c, h_w3c, h_pc, h_c2v, h_c1v, h_cu, h_emg, h_hw2l, h_sw3l;
    miv_init(&h_boxB, prec); miv_init(&h_c1t, prec); miv_init(&h_c2t2, prec); miv_init(&h_c3t3, prec);
    miv_init(&h_poly, prec); miv_init(&h_rcnd, prec); miv_init(&h_btay, prec); miv_init(&h_Bi_c, prec);
    miv_init(&h_av, prec); miv_init(&h_reff, prec); miv_init(&h_ta1, prec); miv_init(&h_fac, prec); miv_init(&h_tc1, prec);
    miv_init(&h_ta, prec); miv_init(&h_ta2, prec); miv_init(&h_ta3, prec); miv_init(&h_ht2, prec); miv_init(&h_st3, prec);
    miv_init(&h_tmp, prec); miv_init(&h_t4, prec); miv_init(&h_t5, prec); miv_init(&h_t6, prec);
    miv_init(&h_z1, prec); miv_init(&h_z2, prec); miv_init(&h_z3, prec); miv_init(&h_rp, prec); miv_init(&h_i4, prec); miv_init(&h_i5, prec);
    miv_init(&h_wiv, prec); miv_init(&h_exw, prec); miv_init(&h_hw2, prec); miv_init(&h_sw3, prec);
    miv_init(&h_rho, prec); miv_init(&h_rbx, prec); miv_init(&h_tre, prec);
    miv_init(&h_e0, prec); miv_init(&h_e1, prec); miv_init(&h_e2, prec); miv_init(&h_e3, prec); miv_init(&h_eR, prec); miv_init(&h_eb, prec);
    miv_init(&h_exw2, prec); miv_init(&h_tb, prec); miv_init(&h_tc, prec); miv_init(&h_sye, prec);
    mpfr_inits2(prec, h_rl, h_rh, h_a1, h_a2, h_amx, h_alm, h_ahm, h_mxa, h_wab,
                h_w2c, h_w3c, h_pc, h_c2v, h_c1v, h_cu, h_emg, h_hw2l, h_sw3l, (mpfr_ptr)0);

    for (int a = 0; a < A && rc == R252_OK; ++a) {
        for (int b = 0; b < A && rc == R252_OK; ++b) {
            if (a == b) { miv_set_pt_d(&H_fin[a][b], 0.0); out_res->H_lo[a * R252_MAX_A + b] = 0.0; out_res->H_hi[a * R252_MAX_A + b] = 0.0; continue; }
            if (target_action >= 0 && a != target_action) continue;
            if (target_action < 0 && b < a) continue;

            int n_term = n_cells_step[T - 1];
            for (int m = 0; m < K; ++m) {
                Miv lb_iv, la_iv, dl_iv;
                miv_init(&lb_iv, prec); miv_init(&la_iv, prec); miv_init(&dl_iv, prec);
                miv_set_pt_d(&lb_iv, risk->loss[b * R252_MAX_K + m]);
                miv_set_pt_d(&la_iv, risk->loss[a * R252_MAX_K + m]);
                miv_sub(&dl_iv, &lb_iv, &la_iv);
                for (int i = 0; i < n_term; ++i) {
                    miv_set(&V0_cur[m * n_term + i], &dl_iv); miv_set(&Vbox_cur[m * n_term + i], &dl_iv);
                    miv_set_pt_d(&c1_cur[m * n_term + i], 0.0); miv_set_pt_d(&c2_cur[m * n_term + i], 0.0);
                    miv_set_pt_d(&c3_cur[m * n_term + i], 0.0); miv_set_pt_d(&R_cur[m * n_term + i], 0.0);
                    if (use_affine) {
                        int itl = (i == 0 || i == n_term - 1);
                        if (itl) {
                            miv_set_pt_d(&Vc_cur[m * n_term + i], 0.0); miv_set_pt_d(&Vb_cur[m * n_term + i], 0.0);
                            miv_set(&Ve_cur[m * n_term + i], &dl_iv);
                        } else {
                            miv_set(&Vc_cur[m * n_term + i], &dl_iv); miv_set_pt_d(&Vb_cur[m * n_term + i], 0.0);
                            miv_set_pt_d(&Ve_cur[m * n_term + i], 0.0);
                        }
                    }
                }
                miv_clear(&lb_iv); miv_clear(&la_iv); miv_clear(&dl_iv);
            }

            for (int t = T - 1; t >= 0 && rc == R252_OK; --t) {
                int np = st_hat[t].n_prev, nc = st_hat[t].n_cur;
                int po = (t == 0) ? 0 : off[t - 1];
                const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];
                Miv scale_B, scale_C; miv_init(&scale_B, prec); miv_init(&scale_C, prec);
                if (alpha_step == 0.0) { miv_set_pt_d(&scale_B, 1.0); miv_set_pt_d(&scale_C, 1.0); }
                else {
                    Miv arg, ex, inv; miv_init(&arg, prec); miv_init(&ex, prec); miv_init(&inv, prec);
                    miv_mul_d(&arg, &du_iv, (double)(T - 1 - t)); miv_mul(&arg, &arg, &abs_alpha_iv);
                    miv_exp(&ex, &arg, &exp_cnt); miv_div(&inv, &one_iv, &ex);
                    mpfr_set(scale_B.lo, inv.lo, MPFR_RNDD); mpfr_set(scale_B.hi, ex.hi, MPFR_RNDU);
                    miv_mul_d(&arg, &du_iv, (double)(T - t)); miv_mul(&arg, &arg, &abs_alpha_iv);
                    miv_exp(&ex, &arg, &exp_cnt); miv_div(&inv, &one_iv, &ex);
                    mpfr_set(scale_C.lo, inv.lo, MPFR_RNDD); mpfr_set(scale_C.hi, ex.hi, MPFR_RNDU);
                    miv_clear(&arg); miv_clear(&ex); miv_clear(&inv);
                }

                for (int m = 0; m < K && rc == R252_OK; ++m) {
                    for (int i = 0; i < nc && rc == R252_OK; ++i) {
                        const Miv *V0i = &V0_cur[m * nc + i], *c1i = &c1_cur[m * nc + i];
                        const Miv *c2i = &c2_cur[m * nc + i], *c3i = &c3_cur[m * nc + i];
                        Miv *Ri = &R_cur[m * nc + i];
                        miv_mul(&h_boxB, &scale_B, &Vbox_cur[m * nc + i]);
                        miv_mul(&h_c1t, c1i, &tau_iv); miv_mul(&h_c2t2, c2i, &tau2_iv); miv_mul(&h_c3t3, c3i, &tau3_iv);
                        miv_add(&h_poly, V0i, &h_c1t); miv_add(&h_poly, &h_poly, &h_c2t2); miv_add(&h_poly, &h_poly, &h_c3t3);
                        miv_sub(&h_rcnd, &h_boxB, &h_poly);
                        mpfr_max(h_rl, Ri->lo, h_rcnd.lo, MPFR_RNDD); mpfr_min(h_rh, Ri->hi, h_rcnd.hi, MPFR_RNDU);
                        if (mpfr_cmp(h_rl, h_rh) <= 0) { mpfr_set(Ri->lo, h_rl, MPFR_RNDD); mpfr_set(Ri->hi, h_rh, MPFR_RNDU); }
                        miv_add(&h_btay, &h_poly, Ri);
                        mpfr_max(h_rl, h_btay.lo, h_boxB.lo, MPFR_RNDD); mpfr_min(h_rh, h_btay.hi, h_boxB.hi, MPFR_RNDU);
                        if (mpfr_cmp(h_rl, h_rh) <= 0) { mpfr_set(h_Bi_c.lo, h_rl, MPFR_RNDD); mpfr_set(h_Bi_c.hi, h_rh, MPFR_RNDU); }
                        else miv_set(&h_Bi_c, &h_boxB);
                        mpfr_abs(h_a1, h_Bi_c.lo, MPFR_RNDU); mpfr_abs(h_a2, h_Bi_c.hi, MPFR_RNDU); mpfr_max(h_amx, h_a1, h_a2, MPFR_RNDU);
                        mpfr_set(maxB_i[i].lo, h_amx, MPFR_RNDD); mpfr_set(maxB_i[i].hi, h_amx, MPFR_RNDU);

                        if (i == 0 || i == nc - 1) {
                            cap_needed[i] = 0;
                            miv_mul(&h_av, &alpha_iv, V0i); miv_add(&comb_c1[i], c1i, &h_av);
                            miv_set_pt_d(&comb_c2[i], 0.0); miv_set_pt_d(&comb_c3[i], 0.0);
                            miv_add(&h_reff, &h_c2t2, &h_c3t3); miv_add(&h_reff, &h_reff, Ri);
                            miv_mul(&h_ta1, &tau_iv, &alpha_iv); miv_add(&h_fac, &one_iv, &h_ta1); miv_mul(&h_fac, &h_fac, &h_reff);
                            miv_mul(&h_tc1, &tau2_iv, &alpha_iv); miv_mul(&h_tc1, &h_tc1, c1i); miv_add(&comb_R[i], &h_fac, &h_tc1);
                        } else {
                            miv_sub(&h_ta, &st_hat[t].a_cells[m * nc + i], &alpha_iv);
                            miv_sqr(&h_ta2, &h_ta); miv_mul(&h_ta3, &h_ta2, &h_ta); miv_mul(&h_ht2, &half_iv, &h_ta2); miv_mul(&h_st3, &sixth_iv, &h_ta3);

                            miv_mul(&h_tmp, &h_ta, V0i); miv_sub(&comb_c1[i], c1i, &h_tmp);
                            miv_mul(&h_tmp, &h_ta, c1i); miv_sub(&comb_c2[i], c2i, &h_tmp); miv_mul(&h_tmp, &h_ht2, V0i); miv_add(&comb_c2[i], &comb_c2[i], &h_tmp);
                            miv_mul(&h_tmp, &h_ta, c2i); miv_sub(&comb_c3[i], c3i, &h_tmp); miv_mul(&h_tmp, &h_ht2, c1i); miv_add(&comb_c3[i], &comb_c3[i], &h_tmp);
                            miv_mul(&h_tmp, &h_st3, V0i); miv_sub(&comb_c3[i], &comb_c3[i], &h_tmp);

                            miv_mul(&h_z1, &tau_iv, &h_ta); miv_mul(&h_z2, &tau2_iv, &h_ht2); miv_mul(&h_z3, &tau3_iv, &h_st3);
                            miv_sub(&h_fac, &one_iv, &h_z1); miv_add(&h_fac, &h_fac, &h_z2); miv_sub(&h_fac, &h_fac, &h_z3);
                            miv_mul(&h_rp, &h_fac, Ri);
                            miv_mul(&h_i4, &h_ta, c3i); miv_mul(&h_tmp, &h_ht2, c2i); miv_sub(&h_i4, &h_i4, &h_tmp); miv_mul(&h_tmp, &h_st3, c1i); miv_add(&h_i4, &h_i4, &h_tmp);
                            miv_mul(&h_t4, &tau4_iv, &h_i4);
                            miv_mul(&h_i5, &h_ht2, c3i); miv_mul(&h_tmp, &h_st3, c2i); miv_sub(&h_i5, &h_i5, &h_tmp); miv_mul(&h_t5, &tau5_iv, &h_i5);
                            miv_mul(&h_t6, &h_st3, c3i); miv_mul(&h_t6, &h_t6, &tau6_iv);
                            miv_sub(&comb_R[i], &h_rp, &h_t4); miv_add(&comb_R[i], &comb_R[i], &h_t5); miv_sub(&comb_R[i], &comb_R[i], &h_t6);

                            mpfr_abs(h_alm, h_ta.lo, MPFR_RNDU); mpfr_abs(h_ahm, h_ta.hi, MPFR_RNDU); mpfr_max(h_mxa, h_alm, h_ahm, MPFR_RNDU);
                            mpfr_mul(h_wab, du_iv.hi, h_mxa, MPFR_RNDU);
                            if (mpfr_cmp_d(h_wab, 1.5) <= 0) {
                                cap_needed[i] = 0;
                                mpfr_set(h_wiv.lo, h_wab, MPFR_RNDD); mpfr_set(h_wiv.hi, h_wab, MPFR_RNDU);
                                miv_exp(&h_exw, &h_wiv, &exp_cnt);
                                miv_sqr(&h_hw2, &h_wiv); miv_mul(&h_hw2, &half_iv, &h_hw2);
                                miv_sqr(&h_z2, &h_wiv); miv_mul(&h_sw3, &h_z2, &h_wiv); miv_mul(&h_sw3, &sixth_iv, &h_sw3);
                                miv_sub(&h_rho, &h_exw, &one_iv); miv_sub(&h_rho, &h_rho, &h_wiv); miv_sub(&h_rho, &h_rho, &h_hw2); miv_sub(&h_rho, &h_rho, &h_sw3);
                                mpfr_max(h_rho.hi, h_rho.hi, zero_z, MPFR_RNDU);
                                mpfr_neg(h_rbx.lo, h_rho.hi, MPFR_RNDD); mpfr_set(h_rbx.hi, h_rho.hi, MPFR_RNDU);
                                miv_mul(&h_tre, &h_rbx, &maxB_i[i]); miv_add(&comb_R[i], &comb_R[i], &h_tre);
                            } else {
                                cap_needed[i] = 1;
                                mpfr_set(w_ab_i[i].lo, h_wab, MPFR_RNDD); mpfr_set(w_ab_i[i].hi, h_wab, MPFR_RNDU);
                            }
                        }
                    }

                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                        const Miv *pv_hat = &st_hat[t].P_post[row_off], *wm_hat = &st_hat[t].W_lik[m * np + j];
                        const Miv *pv_box = &st_box[t].P_post[row_off], *wm_box = &st_box[t].W_lik[m * np + j];
                        int use_fast_aux = (vmode != R252_VER_PURE_MPFR);
                        rc = miv_knapsack_bound(&h_e0, nc, &V0_cur[m * nc], pv_hat, prec, &sc);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&h_e1, nc, comb_c1, pv_hat, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&h_e2, nc, comb_c2, pv_hat, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&h_e3, nc, comb_c3, pv_hat, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&h_eR, nc, comb_R,  pv_hat, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&h_eb, nc, &Vbox_cur[m * nc], pv_box, prec, &sc, 1, use_fast_aux);
                        if (rc == R252_OK) {
                            miv_mul(&V0_nxt[m * np + j], wm_hat, &h_e0);
                            miv_mul(&c1_nxt[m * np + j], wm_hat, &h_e1);
                            miv_mul(&c2_nxt[m * np + j], wm_hat, &h_e2);
                            miv_mul(&c3_nxt[m * np + j], wm_hat, &h_e3);
                            miv_mul(&R_nxt[m * np + j],  wm_hat, &h_eR);
                            miv_mul(&Vbox_nxt[m * np + j], wm_box, &h_eb);

                            for (int i = 1; i < nc - 1; ++i) {
                                if (!cap_needed[i]) continue;
                                const Miv *kiv = &st_box[t].K_prob[row_off + i], *khat = &st_hat[t].K_prob[row_off + i];
                                if (mpfr_sgn(kiv->hi) == 0 && mpfr_sgn(khat->hi) == 0) continue;
                                mpfr_sqr(h_w2c, w_ab_i[i].hi, MPFR_RNDU); mpfr_div_2ui(h_w2c, h_w2c, 1, MPFR_RNDU);
                                mpfr_pow_ui(h_w3c, w_ab_i[i].hi, 3, MPFR_RNDU); mpfr_mul(h_w3c, h_w3c, sixth_iv.hi, MPFR_RNDU);
                                mpfr_add(h_pc, one_iv.hi, w_ab_i[i].hi, MPFR_RNDU); mpfr_add(h_pc, h_pc, h_w2c, MPFR_RNDU); mpfr_add(h_pc, h_pc, h_w3c, MPFR_RNDU);
                                mpfr_mul(h_c2v, exp_du_alpha_iv.hi, kiv->hi, MPFR_RNDU); mpfr_fma(h_c2v, h_pc, khat->hi, h_c2v, MPFR_RNDU);
                                if (mpfr_cmp_d(w_ab_i[i].hi, 25.0) <= 0) {
                                    miv_exp(&h_exw2, &w_ab_i[i], &exp_cnt);
                                    mpfr_sqr(h_hw2l, w_ab_i[i].lo, MPFR_RNDD); mpfr_div_2ui(h_hw2l, h_hw2l, 1, MPFR_RNDD);
                                    mpfr_pow_ui(h_sw3l, w_ab_i[i].lo, 3, MPFR_RNDD); mpfr_mul(h_sw3l, h_sw3l, sixth_iv.lo, MPFR_RNDD);
                                    mpfr_sub(h_c1v, h_exw2.hi, one_iv.lo, MPFR_RNDU); mpfr_sub(h_c1v, h_c1v, w_ab_i[i].lo, MPFR_RNDU);
                                    mpfr_sub(h_c1v, h_c1v, h_hw2l, MPFR_RNDU); mpfr_sub(h_c1v, h_c1v, h_sw3l, MPFR_RNDU);
                                    if (mpfr_sgn(h_c1v) < 0) mpfr_set_zero(h_c1v, 1);
                                    mpfr_mul(h_c1v, h_c1v, khat->hi, MPFR_RNDU);
                                    mpfr_min(h_cu, h_c1v, h_c2v, MPFR_RNDU);
                                } else mpfr_set(h_cu, h_c2v, MPFR_RNDU);
                                mpfr_mul(h_emg, h_cu, maxB_i[i].hi, MPFR_RNDU);
                                mpfr_sub(R_nxt[m * np + j].lo, R_nxt[m * np + j].lo, h_emg, MPFR_RNDD);
                                mpfr_add(R_nxt[m * np + j].hi, R_nxt[m * np + j].hi, h_emg, MPFR_RNDU);
                            }

                            for (int ts = 0; ts < 2; ++ts) {
                                int ti = (ts == 0) ? 0 : (nc - 1);
                                size_t tidx = ((size_t)m * (size_t)np + (size_t)j) * 2 + (size_t)ts;
                                const Miv *kr1 = &st_hat[t].Kr1_tail[tidx], *ksb = &Ksb_step[t][tidx], *kr2sb = &Kr2sb_step[t][tidx];
                                miv_mul(&h_ta, kr1, &V0_cur[m * nc + ti]); miv_sub(&c1_nxt[m * np + j], &c1_nxt[m * np + j], &h_ta);
                                miv_mul(&h_ta, &c2_cur[m * nc + ti], &tau2_iv); miv_mul(&h_tb, &c3_cur[m * nc + ti], &tau3_iv);
                                miv_add(&h_reff, &h_ta, &h_tb); miv_add(&h_reff, &h_reff, &R_cur[m * nc + ti]);
                                miv_mul(&h_ta, &tau_iv, kr1); miv_mul(&h_ta, &h_ta, &h_reff); miv_sub(&R_nxt[m * np + j], &R_nxt[m * np + j], &h_ta);
                                miv_mul(&h_tb, &tau2_iv, kr1); miv_mul(&h_tb, &h_tb, &c1_cur[m * nc + ti]); miv_sub(&R_nxt[m * np + j], &R_nxt[m * np + j], &h_tb);
                                miv_mul(&h_ta, &alpha2_iv, ksb); miv_add(&h_tc, kr2sb, &h_ta);
                                miv_mul(&h_tb, &tail_exp_fac, &maxB_i[ti]); miv_mul(&h_sye, &h_tb, &h_tc);
                                mpfr_neg(h_sye.lo, h_sye.hi, MPFR_RNDD); miv_add(&R_nxt[m * np + j], &R_nxt[m * np + j], &h_sye);
                            }
                        }
                    }
                }

                Miv mv0[R252_MAX_K], mc1[R252_MAX_K], mc2[R252_MAX_K], mc3[R252_MAX_K], mR[R252_MAX_K], mbox[R252_MAX_K], prow[R252_MAX_K];
                for (int m = 0; m < K; ++m) {
                    miv_init(&mv0[m], prec); miv_init(&mc1[m], prec); miv_init(&mc2[m], prec);
                    miv_init(&mc3[m], prec); miv_init(&mR[m], prec); miv_init(&mbox[m], prec); miv_init(&prow[m], prec);
                }
                for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        for (int m = 0; m < K; ++m) {
                            miv_set(&mv0[m], &V0_nxt[m * np + j]); miv_set(&mc1[m], &c1_nxt[m * np + j]);
                            miv_set(&mc2[m], &c2_nxt[m * np + j]); miv_set(&mc3[m], &c3_nxt[m * np + j]);
                            miv_set(&mR[m],  &R_nxt[m * np + j]);  miv_set(&mbox[m], &Vbox_nxt[m * np + j]);
                            miv_set(&prow[m], &pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m]);
                        }
                        int use_fast_aux = (vmode != R252_VER_PURE_MPFR);
                        rc = miv_knapsack_bound(&V0_std[kp * np + j], K, mv0, prow, prec, &sc);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&Vbox_std[kp * np + j], K, mbox, prow, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&c1_cur[kp * np + j], K, mc1, prow, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&c2_cur[kp * np + j], K, mc2, prow, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&c3_cur[kp * np + j], K, mc3, prow, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) rc = miv_knapsack_bound_ex(&R_cur[kp * np + j],  K, mR,  prow, prec, &sc, 0, use_fast_aux);
                        if (rc == R252_OK) miv_set(&Vbox_cur[kp * np + j], &Vbox_std[kp * np + j]);
                    }
                }
                for (int m = 0; m < K; ++m) { miv_clear(&mv0[m]); miv_clear(&mc1[m]); miv_clear(&mc2[m]); miv_clear(&mc3[m]); miv_clear(&mR[m]); miv_clear(&mbox[m]); miv_clear(&prow[m]); }

                int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
                if (rc == R252_OK && aff_t) {
                    rc = run_affine_step_update(model, &hat_s_iv, up, vp, np, uc, vc, nc, &st_hat[t],
                                                pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, V0_nxt, prec,
                                                V0_std, V0_cur, Vc_cur, Vb_cur, Ve_cur, Vc_nxt, Vb_nxt, Ve_nxt, &sc);
                    if (rc == R252_OK) for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                        miv_set(&Vc_cur[kp * np + j], &Vc_nxt[kp * np + j]);
                        miv_set(&Vb_cur[kp * np + j], &Vb_nxt[kp * np + j]);
                        miv_set(&Ve_cur[kp * np + j], &Ve_nxt[kp * np + j]);
                    }
                } else if (rc == R252_OK) {
                    for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) miv_set(&V0_cur[kp * np + j], &V0_std[kp * np + j]);
                    if (use_affine) {
                        mpfr_t cmid; mpfr_init2(cmid, prec);
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            if (j == 0 || j == np - 1) {
                                miv_set_pt_d(&Vc_cur[kp * np + j], 0.0);
                                miv_set_pt_d(&Vb_cur[kp * np + j], 0.0);
                                miv_set(&Ve_cur[kp * np + j], &V0_cur[kp * np + j]);
                            } else {
                                mpfr_add(cmid, V0_cur[kp * np + j].lo, V0_cur[kp * np + j].hi, MPFR_RNDN);
                                mpfr_div_2ui(cmid, cmid, 1, MPFR_RNDN);
                                mpfr_set(Vc_cur[kp * np + j].lo, cmid, MPFR_RNDD);
                                mpfr_set(Vc_cur[kp * np + j].hi, cmid, MPFR_RNDU);
                                miv_set_pt_d(&Vb_cur[kp * np + j], 0.0);
                                miv_sub(&Ve_cur[kp * np + j], &V0_cur[kp * np + j], &Vc_cur[kp * np + j]);
                            }
                        }
                        mpfr_clear(cmid);
                    }
                }

                if (!model->has_markov_memory && rc == R252_OK) {
                    for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) {
                        miv_set(&V0_cur[m * np + j], &V0_cur[j]); miv_set(&Vbox_cur[m * np + j], &Vbox_cur[j]);
                        miv_set(&c1_cur[m * np + j], &c1_cur[j]); miv_set(&c2_cur[m * np + j], &c2_cur[j]);
                        miv_set(&c3_cur[m * np + j], &c3_cur[j]); miv_set(&R_cur[m * np + j],  &R_cur[j]);
                        if (use_affine) { miv_set(&Vc_cur[m * np + j], &Vc_cur[j]); miv_set(&Vb_cur[m * np + j], &Vb_cur[j]); miv_set(&Ve_cur[m * np + j], &Ve_cur[j]); }
                    }
                }
                if (rc == R252_OK) {
                    for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                        size_t idx = (size_t)kp * (size_t)np + (size_t)j;
                        miv_mul(&h_boxB, &scale_C, &Vbox_cur[idx]);
                        miv_mul(&h_c1t, &c1_cur[idx], &tau_iv); miv_mul(&h_c2t2, &c2_cur[idx], &tau2_iv); miv_mul(&h_c3t3, &c3_cur[idx], &tau3_iv);
                        miv_add(&h_poly, &V0_cur[idx], &h_c1t); miv_add(&h_poly, &h_poly, &h_c2t2); miv_add(&h_poly, &h_poly, &h_c3t3);
                        miv_sub(&h_rcnd, &h_boxB, &h_poly);
                        mpfr_max(h_rl, R_cur[idx].lo, h_rcnd.lo, MPFR_RNDD); mpfr_min(h_rh, R_cur[idx].hi, h_rcnd.hi, MPFR_RNDU);
                        if (mpfr_cmp(h_rl, h_rh) <= 0) { mpfr_set(R_cur[idx].lo, h_rl, MPFR_RNDD); mpfr_set(R_cur[idx].hi, h_rh, MPFR_RNDU); }
                    }
                    if (!model->has_markov_memory) for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) miv_set(&R_cur[m * np + j], &R_cur[j]);
                }
                miv_clear(&scale_B); miv_clear(&scale_C);
            }

            if (rc == R252_OK) {
                Miv h0, hbox, c1p, c2p, c3p, rp;
                miv_init(&h0, prec); miv_init(&hbox, prec); miv_init(&c1p, prec); miv_init(&c2p, prec); miv_init(&c3p, prec); miv_init(&rp, prec);
                if (model->has_markov_memory) {
                    miv_set_pt_d(&h0, 0.0); miv_set_pt_d(&hbox, 0.0); miv_set_pt_d(&c1p, 0.0);
                    miv_set_pt_d(&c2p, 0.0); miv_set_pt_d(&c3p, 0.0); miv_set_pt_d(&rp, 0.0);
                    Miv p0, pb, p1, p2, p3, pr, prod;
                    miv_init(&p0, prec); miv_init(&pb, prec); miv_init(&p1, prec); miv_init(&p2, prec); miv_init(&p3, prec); miv_init(&pr, prec); miv_init(&prod, prec);
                    for (int k0 = 0; k0 < K && rc == R252_OK; ++k0) {
                        rc = miv_knapsack_bound(&p0, n0, &V0_cur[k0 * n0], p_x0, prec, &sc);
                        if (rc == R252_OK) rc = miv_knapsack_bound(&pb, n0, &Vbox_cur[k0 * n0], p_x0, prec, &sc);
                        if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                            for (int i = 0; i < n0; ++i) miv_add(&comb_aff[i], &Vc_cur[k0 * n0 + i], &Ve_cur[k0 * n0 + i]);
                            Miv aff0, lin0, pt; miv_init(&aff0, prec); miv_init(&lin0, prec); miv_init(&pt, prec);
                            rc = miv_knapsack_bound(&aff0, n0, comb_aff, p_x0, prec, &sc);
                            miv_set_pt_d(&lin0, 0.0);
                            for (int i = 1; i < n0 - 1; ++i) { miv_mul(&pt, &Vb_cur[k0 * n0 + i], &M1_x0[i]); miv_add(&lin0, &lin0, &pt); }
                            miv_add(&aff0, &aff0, &lin0);
                            mpfr_max(p0.lo, p0.lo, aff0.lo, MPFR_RNDD); mpfr_min(p0.hi, p0.hi, aff0.hi, MPFR_RNDU);
                            if (mpfr_cmp(p0.lo, p0.hi) > 0) rc = miv_knapsack_bound(&p0, n0, &V0_cur[k0 * n0], p_x0, prec, &sc);
                            miv_clear(&aff0); miv_clear(&lin0); miv_clear(&pt);
                        }
                        if (rc == R252_OK) rc = miv_knapsack_bound(&p1, n0, &c1_cur[k0 * n0], p_x0, prec, &sc);
                        if (rc == R252_OK) rc = miv_knapsack_bound(&p2, n0, &c2_cur[k0 * n0], p_x0, prec, &sc);
                        if (rc == R252_OK) rc = miv_knapsack_bound(&p3, n0, &c3_cur[k0 * n0], p_x0, prec, &sc);
                        if (rc == R252_OK) rc = miv_knapsack_bound(&pr, n0, &R_cur[k0 * n0],  p_x0, prec, &sc);
                        miv_mul(&prod, &pz0[k0], &p0); miv_add(&h0, &h0, &prod);
                        miv_mul(&prod, &pz0[k0], &pb); miv_add(&hbox, &hbox, &prod);
                        miv_mul(&prod, &pz0[k0], &p1); miv_add(&c1p, &c1p, &prod);
                        miv_mul(&prod, &pz0[k0], &p2); miv_add(&c2p, &c2p, &prod);
                        miv_mul(&prod, &pz0[k0], &p3); miv_add(&c3p, &c3p, &prod);
                        miv_mul(&prod, &pz0[k0], &pr); miv_add(&rp, &rp, &prod);
                    }
                    miv_clear(&p0); miv_clear(&pb); miv_clear(&p1); miv_clear(&p2); miv_clear(&p3); miv_clear(&pr); miv_clear(&prod);
                } else {
                    rc = miv_knapsack_bound(&h0, n0, V0_cur, p_x0, prec, &sc);
                    if (rc == R252_OK) rc = miv_knapsack_bound(&hbox, n0, Vbox_cur, p_x0, prec, &sc);
                    if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                        for (int i = 0; i < n0; ++i) miv_add(&comb_aff[i], &Vc_cur[i], &Ve_cur[i]);
                        Miv aff0, lin0, pt; miv_init(&aff0, prec); miv_init(&lin0, prec); miv_init(&pt, prec);
                        rc = miv_knapsack_bound(&aff0, n0, comb_aff, p_x0, prec, &sc);
                        miv_set_pt_d(&lin0, 0.0);
                        for (int i = 1; i < n0 - 1; ++i) { miv_mul(&pt, &Vb_cur[i], &M1_x0[i]); miv_add(&lin0, &lin0, &pt); }
                        miv_add(&aff0, &aff0, &lin0);
                        mpfr_max(h0.lo, h0.lo, aff0.lo, MPFR_RNDD); mpfr_min(h0.hi, h0.hi, aff0.hi, MPFR_RNDU);
                        if (mpfr_cmp(h0.lo, h0.hi) > 0) rc = miv_knapsack_bound(&h0, n0, V0_cur, p_x0, prec, &sc);
                        miv_clear(&aff0); miv_clear(&lin0); miv_clear(&pt);
                    }
                    if (rc == R252_OK) rc = miv_knapsack_bound(&c1p, n0, c1_cur, p_x0, prec, &sc);
                    if (rc == R252_OK) rc = miv_knapsack_bound(&c2p, n0, c2_cur, p_x0, prec, &sc);
                    if (rc == R252_OK) rc = miv_knapsack_bound(&c3p, n0, c3_cur, p_x0, prec, &sc);
                    if (rc == R252_OK) rc = miv_knapsack_bound(&rp,  n0, R_cur,  p_x0, prec, &sc);
                }

                if (rc == R252_OK) {
                    const int M_SUB = 32, HALF_SUB = 16;
                    Miv H_raw; miv_init(&H_raw, prec);
                    mpfr_set_inf(H_raw.lo, 1); mpfr_set_inf(H_raw.hi, -1);
                    for (int sk = 0; sk < M_SUB; ++sk) {
                        int kl = sk - HALF_SUB, kh = kl + 1;
                        Miv tk, t2k, t3k, c1t, c2t, c3t, Fk, ba, exu, Hk;
                        miv_init(&tk, prec); miv_init(&t2k, prec); miv_init(&t3k, prec); miv_init(&c1t, prec);
                        miv_init(&c2t, prec); miv_init(&c3t, prec); miv_init(&Fk, prec); miv_init(&ba, prec);
                        miv_init(&exu, prec); miv_init(&Hk, prec);
                        mpfr_mul_si(tk.lo, du_iv.hi, kl, MPFR_RNDD); mpfr_div_si(tk.lo, tk.lo, HALF_SUB, MPFR_RNDD);
                        mpfr_mul_si(tk.hi, du_iv.hi, kh, MPFR_RNDU); mpfr_div_si(tk.hi, tk.hi, HALF_SUB, MPFR_RNDU);
                        if (kl == 0) mpfr_set_zero(tk.lo, 1); if (kh == 0) mpfr_set_zero(tk.hi, 1);
                        miv_sqr(&t2k, &tk); miv_pow3(&t3k, &tk, prec);
                        miv_mul(&c1t, &c1p, &tk); miv_mul(&c2t, &c2p, &t2k); miv_mul(&c3t, &c3p, &t3k);
                        miv_add(&Fk, &h0, &c1t); miv_add(&Fk, &Fk, &c2t); miv_add(&Fk, &Fk, &c3t); miv_add(&Fk, &Fk, &rp);
                        { Miv t_iv, al_iv, ntal; miv_init(&t_iv, prec); miv_init(&al_iv, prec); miv_init(&ntal, prec);
                          miv_set_pt_d(&t_iv, (double)T); miv_set_pt_d(&al_iv, -alpha_step); miv_mul(&ntal, &t_iv, &al_iv);
                          miv_mul(&ba, &tk, &ntal); miv_clear(&t_iv); miv_clear(&al_iv); miv_clear(&ntal); }
                        miv_exp(&exu, &ba, &exp_cnt); miv_mul(&Hk, &exu, &Fk);
                        mpfr_min(H_raw.lo, H_raw.lo, Hk.lo, MPFR_RNDD); mpfr_max(H_raw.hi, H_raw.hi, Hk.hi, MPFR_RNDU);
                        miv_clear(&tk); miv_clear(&t2k); miv_clear(&t3k); miv_clear(&c1t); miv_clear(&c2t); miv_clear(&c3t);
                        miv_clear(&Fk); miv_clear(&ba); miv_clear(&exu); miv_clear(&Hk);
                    }
                    mpfr_t rl, rh; mpfr_inits2(prec, rl, rh, (mpfr_ptr)0);
                    mpfr_max(rl, H_raw.lo, hbox.lo, MPFR_RNDD); mpfr_min(rh, H_raw.hi, hbox.hi, MPFR_RNDU);
                    if (mpfr_cmp(rl, rh) <= 0) { mpfr_set(H_raw.lo, rl, MPFR_RNDD); mpfr_set(H_raw.hi, rh, MPFR_RNDU); }
                    mpfr_clears(rl, rh, (mpfr_ptr)0);

                    mpfr_l3_r3_envelope(&H_fin[a][b], &H_raw, &H_a_in[a][b], &H_b_in[a][b], &h0, &c2p, &c3p, &rp,
                                        s_a, s_b, hs_d_seg, T, alpha_step, prec, &exp_cnt);
                    miv_neg(&H_fin[b][a], &H_fin[a][b]);
                    out_res->H_lo[a * R252_MAX_A + b] = mpfr_get_d(H_fin[a][b].lo, MPFR_RNDD);
                    out_res->H_hi[a * R252_MAX_A + b] = mpfr_get_d(H_fin[a][b].hi, MPFR_RNDU);
                    out_res->H_lo[b * R252_MAX_A + a] = mpfr_get_d(H_fin[b][a].lo, MPFR_RNDD);
                    out_res->H_hi[b * R252_MAX_A + a] = mpfr_get_d(H_fin[b][a].hi, MPFR_RNDU);
                    out_res->H_raw_lo[a * R252_MAX_A + b] = mpfr_get_d(H_raw.lo, MPFR_RNDD);
                    out_res->H_raw_hi[a * R252_MAX_A + b] = mpfr_get_d(H_raw.hi, MPFR_RNDU);
                    out_res->DH_lo[a * R252_MAX_A + b] = mpfr_get_d(h0.lo, MPFR_RNDD);
                    out_res->DH_hi[a * R252_MAX_A + b] = mpfr_get_d(h0.hi, MPFR_RNDU);
                    miv_clear(&H_raw);
                }
                miv_clear(&h0); miv_clear(&hbox); miv_clear(&c1p); miv_clear(&c2p); miv_clear(&c3p); miv_clear(&rp);
            }
        }
    }

    if (rc == R252_OK && mpfr_nanflag_p()) rc = R252_ERR_MPFR_FLAG;
    if (rc == R252_OK) {
        if (target_action >= 0) {
            int ok = 1;
            for (int b = 0; b < A; ++b) if (b != target_action && !(mpfr_sgn(H_fin[target_action][b].lo) > 0)) ok = 0;
            out_res->certified = ok; out_res->decision = ok ? target_action : -1;
        } else {
            int dec = -1, cert = 0;
            for (int a = 0; a < A; ++a) {
                int ok = 1;
                for (int b = 0; b < A; ++b) if (b != a && !(mpfr_sgn(H_fin[a][b].lo) > 0)) ok = 0;
                if (ok) { if (dec == -1) { dec = a; cert = 1; } else { cert = 0; dec = -1; break; } }
            }
            out_res->certified = cert; out_res->decision = dec;
        }
    }

    mpfr_clear(zero_z);
    miv_clear(&h_boxB); miv_clear(&h_c1t); miv_clear(&h_c2t2); miv_clear(&h_c3t3);
    miv_clear(&h_poly); miv_clear(&h_rcnd); miv_clear(&h_btay); miv_clear(&h_Bi_c);
    miv_clear(&h_av); miv_clear(&h_reff); miv_clear(&h_ta1); miv_clear(&h_fac); miv_clear(&h_tc1);
    miv_clear(&h_ta); miv_clear(&h_ta2); miv_clear(&h_ta3); miv_clear(&h_ht2); miv_clear(&h_st3);
    miv_clear(&h_tmp); miv_clear(&h_t4); miv_clear(&h_t5); miv_clear(&h_t6);
    miv_clear(&h_z1); miv_clear(&h_z2); miv_clear(&h_z3); miv_clear(&h_rp); miv_clear(&h_i4); miv_clear(&h_i5);
    miv_clear(&h_wiv); miv_clear(&h_exw); miv_clear(&h_hw2); miv_clear(&h_sw3);
    miv_clear(&h_rho); miv_clear(&h_rbx); miv_clear(&h_tre);
    miv_clear(&h_e0); miv_clear(&h_e1); miv_clear(&h_e2); miv_clear(&h_e3); miv_clear(&h_eR); miv_clear(&h_eb);
    miv_clear(&h_exw2); miv_clear(&h_tb); miv_clear(&h_tc); miv_clear(&h_sye);
    mpfr_clears(h_rl, h_rh, h_a1, h_a2, h_amx, h_alm, h_ahm, h_mxa, h_wab,
                h_w2c, h_w3c, h_pc, h_c2v, h_c1v, h_cu, h_emg, h_hw2l, h_sw3l, (mpfr_ptr)0);
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H_fin[a][b]);
    for (size_t i = 0; i < sz_buf; ++i) {
        miv_clear(&V0_cur[i]); miv_clear(&V0_nxt[i]); miv_clear(&V0_std[i]);
        miv_clear(&Vbox_cur[i]); miv_clear(&Vbox_nxt[i]); miv_clear(&Vbox_std[i]);
        miv_clear(&c1_cur[i]); miv_clear(&c1_nxt[i]); miv_clear(&c2_cur[i]); miv_clear(&c2_nxt[i]);
        miv_clear(&c3_cur[i]); miv_clear(&c3_nxt[i]); miv_clear(&R_cur[i]); miv_clear(&R_nxt[i]);
        if (use_affine) { miv_clear(&Vc_cur[i]); miv_clear(&Vb_cur[i]); miv_clear(&Ve_cur[i]); miv_clear(&Vc_nxt[i]); miv_clear(&Vb_nxt[i]); miv_clear(&Ve_nxt[i]); }
    }
    free(V0_cur); free(V0_nxt); free(V0_std); free(Vbox_cur); free(Vbox_nxt); free(Vbox_std);
    free(c1_cur); free(c1_nxt); free(c2_cur); free(c2_nxt); free(c3_cur); free(c3_nxt); free(R_cur); free(R_nxt);
    free(Vc_cur); free(Vb_cur); free(Ve_cur); free(Vc_nxt); free(Vb_nxt); free(Ve_nxt);
    for (int i = 0; i < max_n; ++i) {
        miv_clear(&comb_c1[i]); miv_clear(&comb_c2[i]); miv_clear(&comb_c3[i]); miv_clear(&comb_R[i]);
        miv_clear(&maxB_i[i]); miv_clear(&w_ab_i[i]);
    }
    free(comb_c1); free(comb_c2); free(comb_c3); free(comb_R);
    free(maxB_i); free(w_ab_i); free(cap_needed);
    if (comb_aff) { for (int i = 0; i < n0; ++i) miv_clear(&comb_aff[i]); free(comb_aff); }

    for (int t = 0; t < T; ++t) {
        int np = (t == 0) ? n_cells_step[0] : n_cells_step[t - 1];
        if (pi_step[t]) {
            size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
            for (size_t i = 0; i < szp; ++i) {
                miv_clear(&pi_step[t][i]);
                if (use_affine) { miv_clear(&pi_mid[t][i]); miv_clear(&dpi_box[t][i]); }
            }
            free(pi_step[t]); if (pi_mid) free(pi_mid[t]); if (dpi_box) free(dpi_box[t]);
        }
        if (Ksb_step[t]) {
            size_t skt = (size_t)K * (size_t)np * 2;
            for (size_t i = 0; i < skt; ++i) { miv_clear(&Ksb_step[t][i]); miv_clear(&Kr2sb_step[t][i]); }
            free(Ksb_step[t]); free(Kr2sb_step[t]);
        }
        free_step_tensor(&st_hat[t], K);
        free_step_tensor(&st_box[t], K);
    }
    free(pi_step); free(pi_mid); free(dpi_box); free(st_hat); free(st_box); free(Ksb_step); free(Kr2sb_step);
    for (int k = 0; k < K; ++k) {
        miv_clear(&pz0[k]);
        for (int m = 0; m < K; ++m) { miv_clear(&k_mat[k][m]); miv_clear(&b_mat[k][m]); }
    }
    for (int i = 0; i < n0; ++i) { miv_clear(&p_x0[i]); if (M1_x0) miv_clear(&M1_x0[i]); }
    free(p_x0); free(M1_x0);
    miv_clear(&s_a_iv); miv_clear(&s_b_iv); miv_clear(&s_seg_iv);
    miv_clear(&u_a_iv); miv_clear(&u_b_iv); miv_clear(&hat_u_iv); miv_clear(&hat_s_iv); miv_clear(&du_iv);
    miv_clear(&tau_iv); miv_clear(&tau2_iv); miv_clear(&tau3_iv); miv_clear(&tau4_iv);
    miv_clear(&tau5_iv); miv_clear(&tau6_iv);
    miv_clear(&one_iv); miv_clear(&half_iv); miv_clear(&sixth_iv);
    miv_clear(&alpha_iv); miv_clear(&abs_alpha_iv); miv_clear(&alpha2_iv);
    miv_clear(&exp_du_alpha_iv); miv_clear(&tail_exp_fac);

    out_res->status = rc; out_res->simplex_checks = sc; out_res->tail_checks = tc;
    out_res->erfc_calls = erfc_cnt; out_res->exp_calls = exp_cnt; out_res->wall_ms = v_now_ms() - t0;
    return rc;
}

typedef struct { int idx; double sa; double sb; } SegOrderItem;
static int cmp_seg_order(const void *a, const void *b) {
    const SegOrderItem *sa = (const SegOrderItem *)a, *sb = (const SegOrderItem *)b;
    if (sa->sa < sb->sa) return -1;
    if (sa->sa > sb->sa) return 1;
    if (sa->sb < sb->sb) return -1;
    if (sa->sb > sb->sb) return 1;
    return 0;
}



/* ============================================================================
 * R261 Progressive Precision Kernels:
 *   verifier_mode == 0: R252_VER_PURE_MPFR (MPFR-128 native erfc/exp)
 *   verifier_mode == 1: R252_VER_PROVEN_KNOT_Q (MPFR-128 Proven Knot-Q)
 *   verifier_mode == 2: R261_VER_PROG_MPFR64 (Progressive MPFR-64 -> MPFR-128)
 *   verifier_mode == 3: R261_VER_PROG_F64_DIRECTED (M1: Directed-f64-Proven -> MPFR-128)
 *   verifier_mode == 4: R261_VER_PROG_F64_TWOSTAGE (M1-2Stage: Dir-f64 NoAff -> Dir-f64 Aff -> MPFR-128 Aff)
 * ============================================================================ */
#define R261_VER_PROG_MPFR64       2
#define R261_VER_PROG_F64_DIRECTED 3
#define R261_VER_PROG_F64_TWOSTAGE 4

#include "directed_float64_interval.h"

static _Thread_local int    g_r261_stage1_calls   = 0;
static _Thread_local int    g_r261_fallback_calls = 0;
static _Thread_local double g_r261_stage1_ms      = 0.0;
static _Thread_local double g_r261_fallback_ms    = 0.0;

void r261_reset_stats(void) {
    g_r261_stage1_calls = 0;
    g_r261_fallback_calls = 0;
    g_r261_stage1_ms = 0.0;
    g_r261_fallback_ms = 0.0;
}

void r261_get_stats(int *stage1_calls, int *fallback_calls, double *stage1_ms, double *fallback_ms, int *fenv_ok) {
    r261_ensure_f64_tables();
    if (stage1_calls) *stage1_calls = g_r261_stage1_calls;
    if (fallback_calls) *fallback_calls = g_r261_fallback_calls;
    if (stage1_ms) *stage1_ms = g_r261_stage1_ms;
    if (fallback_ms) *fallback_ms = g_r261_fallback_ms;
    if (fenv_ok) *fenv_ok = g_ftab.fenv_ok;
}

void r261_warmup_tables(void) {
    r261_ensure_f64_tables();
}

static int r261_miv_provably_false(const Miv H[R252_MAX_A][R252_MAX_A], int A, int target_action) {
    if (target_action < 0 || target_action >= A) return 0;
    for (int b = 0; b < A; ++b) {
        if (b == target_action) continue;
        if (mpfr_sgn(H[target_action][b].hi) < 0) return 1;
    }
    return 0;
}

static int r261_dispatch_point_or_box(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    int verifier_mode, mpfr_prec_t prec128, R252ReuseCache *cache,
    Miv H_out[R252_MAX_A][R252_MAX_A], R252DPResult *out_res
) {
    if (verifier_mode == R261_VER_PROG_F64_DIRECTED || verifier_mode == R261_VER_PROG_F64_TWOSTAGE || verifier_mode == 5) {
        g_r261_stage1_calls++;
        Fiv H_fiv[R252_MAX_A][R252_MAX_A];
        int H_sh[R252_MAX_A][R252_MAX_A];
        memset(H_sh, 0, sizeof(H_sh));
        R252DPResult r0;
        memset(&r0, 0, sizeof(r0));
        double pre_ms = 0.0;
        long long pre_sc = 0, pre_tc = 0;

        /* Optional Stage 0 (mode 4): Try Directed-f64 NoAff first when affine was requested */
        if (verifier_mode == R261_VER_PROG_F64_TWOSTAGE && use_affine && delta_a == delta_b) {
            int rc0 = fiv_verify_point_or_box_internal(
                model, risk, y_seq, T, n_cells_step, pu, pv,
                s_a, s_b, delta_a, delta_b, target_action, 0,
                0ULL, 0U, H_fiv, H_sh, &r0
            );
            pre_ms = r0.wall_ms;
            pre_sc = r0.simplex_checks;
            pre_tc = r0.tail_checks;
            g_r261_stage1_ms += r0.wall_ms;
            if (rc0 == R252_OK && r0.certified) {
                int A = risk->num_actions;
                for (int a = 0; a < A; ++a) {
                    for (int b = 0; b < A; ++b) {
                        if (a == b) { miv_set_pt_d(&H_out[a][b], 0.0); continue; }
                        if (target_action >= 0 && a != target_action && b != target_action) continue;
                        fiv_to_miv_scaled(&H_out[a][b], H_fiv[a][b], H_sh[a][b]);
                    }
                }
                *out_res = r0;
                out_res->verifier_mode = verifier_mode;
                return R252_OK;
            }
            if (rc0 != R252_OK && rc0 != R261_NEED_MPFR_FALLBACK) {
                *out_res = r0;
                out_res->verifier_mode = verifier_mode;
                return rc0;
            }
            /* Otherwise escalate cleanly to Directed-f64 with requested affine settings */
        }

        R252DPResult r1; memset(&r1, 0, sizeof(r1));
        int rc1 = fiv_verify_point_or_box_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_fiv, H_sh, &r1
        );
        g_r261_stage1_ms += r1.wall_ms;
        if (rc1 == R252_OK) {
            int A = risk->num_actions;
            for (int a = 0; a < A; ++a) {
                for (int b = 0; b < A; ++b) {
                    if (a == b) { miv_set_pt_d(&H_out[a][b], 0.0); continue; }
                    if (target_action >= 0 && a != target_action && b != target_action) continue;
                    fiv_to_miv_scaled(&H_out[a][b], H_fiv[a][b], H_sh[a][b]);
                }
            }
            *out_res = r1;
            out_res->wall_ms += pre_ms;
            out_res->simplex_checks += pre_sc;
            out_res->tail_checks += pre_tc;
            out_res->verifier_mode = verifier_mode;
            return R252_OK;
        }
        if (verifier_mode == 5 && rc1 == R261_NEED_MPFR_FALLBACK) { *out_res = r1; out_res->status = R261_NEED_MPFR_FALLBACK; out_res->certified = 0; out_res->decision = -1; out_res->verifier_mode = 5; return R261_NEED_MPFR_FALLBACK; }
        if (rc1 != R261_NEED_MPFR_FALLBACK) {
            *out_res = r1;
            out_res->wall_ms += pre_ms;
            out_res->verifier_mode = verifier_mode;
            return rc1;
        }
        /* Seamless MPFR-128 Fallback (full cost accounted!) */
        g_r261_fallback_calls++;
        int rc2 = verify_point_or_box_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, target_action, use_affine,
            aff_step_mask, aff_mode_mask, R252_VER_PROVEN_KNOT_Q, prec128, cache, H_out, out_res
        );
        g_r261_fallback_ms += out_res->wall_ms;
        out_res->wall_ms += pre_ms + r1.wall_ms;
        out_res->simplex_checks += pre_sc + r1.simplex_checks;
        out_res->tail_checks += pre_tc + r1.tail_checks;
        out_res->verifier_mode = verifier_mode;
        return rc2;
    }
    if (verifier_mode == R261_VER_PROG_MPFR64) {
        g_r261_stage1_calls++;
        int A = risk->num_actions;
        Miv H64[R252_MAX_A][R252_MAX_A];
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_init(&H64[a][b], 64);
        R252DPResult r1; memset(&r1, 0, sizeof(r1));
        int rc1 = verify_point_or_box_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, target_action, use_affine,
            aff_step_mask, aff_mode_mask, R252_VER_PROVEN_KNOT_Q, 64, NULL, H64, &r1
        );
        g_r261_stage1_ms += r1.wall_ms;
        int decisive = (rc1 == R252_OK && (r1.certified || r261_miv_provably_false((const Miv (*)[R252_MAX_A])H64, A, target_action)));
        if (decisive) {
            for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_set(&H_out[a][b], &H64[a][b]);
            for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H64[a][b]);
            *out_res = r1;
            out_res->verifier_mode = verifier_mode;
            return R252_OK;
        }
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H64[a][b]);
        if (rc1 == R252_ERR_INVALID_INPUT) {
            *out_res = r1;
            out_res->verifier_mode = verifier_mode;
            return rc1;
        }
        g_r261_fallback_calls++;
        int rc2 = verify_point_or_box_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, target_action, use_affine,
            aff_step_mask, aff_mode_mask, R252_VER_PROVEN_KNOT_Q, prec128, cache, H_out, out_res
        );
        g_r261_fallback_ms += out_res->wall_ms;
        out_res->wall_ms += r1.wall_ms;
        out_res->simplex_checks += r1.simplex_checks;
        out_res->tail_checks += r1.tail_checks;
        out_res->erfc_calls += r1.erfc_calls;
        out_res->exp_calls += r1.exp_calls;
        out_res->verifier_mode = verifier_mode;
        return rc2;
    }
    int rc_m = verify_point_or_box_internal(
        model, risk, y_seq, T, n_cells_step, pu, pv,
        s_a, s_b, delta_a, delta_b, target_action, use_affine,
        aff_step_mask, aff_mode_mask, verifier_mode, prec128, cache, H_out, out_res
    );
    if (0 && rc_m == R252_OK && delta_a < delta_b && use_affine && !g_aux_enabled) {
        Fiv H_fiv[R252_MAX_A][R252_MAX_A];
        int H_sh[R252_MAX_A][R252_MAX_A];
        memset(H_sh, 0, sizeof(H_sh));
        R252DPResult rf;
        memset(&rf, 0, sizeof(rf));
        int rcf = fiv_verify_point_or_box_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_fiv, H_sh, &rf
        );
        if (rcf == R252_OK || rcf == R261_NEED_MPFR_FALLBACK) {
            int A = risk->num_actions;
            Miv hm; miv_init(&hm, prec128);
            for (int a = 0; a < A; ++a) {
                for (int b = 0; b < A; ++b) {
                    if (a == b) continue;
                    if (target_action >= 0 && a != target_action && b != target_action) continue;
                    if (!fiv_ok(H_fiv[a][b])) continue;
                    fiv_to_miv_scaled(&hm, H_fiv[a][b], H_sh[a][b]);
                    if (mpfr_cmp(hm.lo, H_out[a][b].hi) <= 0 && mpfr_cmp(H_out[a][b].lo, hm.hi) <= 0) {
                        mpfr_max(H_out[a][b].lo, H_out[a][b].lo, hm.lo, MPFR_RNDD);
                        mpfr_min(H_out[a][b].hi, H_out[a][b].hi, hm.hi, MPFR_RNDU);
                        out_res->H_lo[a * R252_MAX_A + b] = mpfr_get_d(H_out[a][b].lo, MPFR_RNDD);
                        out_res->H_hi[a * R252_MAX_A + b] = mpfr_get_d(H_out[a][b].hi, MPFR_RNDU);
                    }
                }
            }
            miv_clear(&hm);
            if (target_action >= 0) {
                int ok = 1;
                for (int b = 0; b < A; ++b) if (b != target_action && !(mpfr_sgn(H_out[target_action][b].lo) > 0)) ok = 0;
                if (ok) { out_res->certified = 1; out_res->decision = target_action; }
            } else {
                int dec = -1, cert = 0;
                for (int a = 0; a < A; ++a) {
                    int ok = 1;
                    for (int b = 0; b < A; ++b) if (b != a && !(mpfr_sgn(H_out[a][b].lo) > 0)) ok = 0;
                    if (ok) { if (dec == -1) { dec = a; cert = 1; } else { cert = 0; dec = -1; break; } }
                }
                if (cert) { out_res->certified = 1; out_res->decision = dec; }
            }
        }
        out_res->wall_ms += rf.wall_ms;
    }
    return rc_m;
}

static int r261_dispatch_point(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_val, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    int verifier_mode, mpfr_prec_t prec128, R252ReuseCache *cache,
    Miv H_out[R252_MAX_A][R252_MAX_A], R252DPResult *out_res
) {
    return r261_dispatch_point_or_box(
        model, risk, y_seq, T, n_cells_step, pu, pv,
        s_val, s_val, delta_a, delta_b, target_action, use_affine,
        aff_step_mask, aff_mode_mask, verifier_mode, prec128, cache, H_out, out_res
    );
}

static int r261_dispatch_segment(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, double alpha_step, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    const Miv H_a_in[R252_MAX_A][R252_MAX_A], const Miv H_b_in[R252_MAX_A][R252_MAX_A],
    int verifier_mode, mpfr_prec_t prec128, R252ReuseCache *cache, R252DPResult *out_res
) {
    if (verifier_mode == R261_VER_PROG_F64_DIRECTED || verifier_mode == R261_VER_PROG_F64_TWOSTAGE || verifier_mode == 5) {
        g_r261_stage1_calls++;
        R252DPResult r0;
        memset(&r0, 0, sizeof(r0));
        double pre_ms = 0.0;
        long long pre_sc = 0, pre_tc = 0, pre_exp = 0;

        if (verifier_mode == R261_VER_PROG_F64_TWOSTAGE && use_affine && delta_a == delta_b) {
            int rc0 = fiv_verify_segment_internal(
                model, risk, y_seq, T, n_cells_step, pu, pv,
                s_a, s_b, delta_a, delta_b, alpha_step, target_action, 0,
                0ULL, 0U, H_a_in, H_b_in, prec128, &r0
            );
            pre_ms = r0.wall_ms;
            pre_sc = r0.simplex_checks;
            pre_tc = r0.tail_checks;
            pre_exp = r0.exp_calls;
            g_r261_stage1_ms += r0.wall_ms;
            if (rc0 == R252_OK && r0.certified) {
                *out_res = r0;
                out_res->verifier_mode = verifier_mode;
                return R252_OK;
            }
            if (rc0 != R252_OK && rc0 != R261_NEED_MPFR_FALLBACK) {
                *out_res = r0;
                out_res->verifier_mode = verifier_mode;
                return rc0;
            }
        }

        R252DPResult r1; memset(&r1, 0, sizeof(r1));
        int rc1 = fiv_verify_segment_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_a_in, H_b_in, prec128, &r1
        );
        g_r261_stage1_ms += r1.wall_ms;
        if (rc1 == R252_OK) {
            *out_res = r1;
            out_res->wall_ms += pre_ms;
            out_res->simplex_checks += pre_sc;
            out_res->tail_checks += pre_tc;
            out_res->exp_calls += pre_exp;
            out_res->verifier_mode = verifier_mode;
            return R252_OK;
        }
        if (verifier_mode == 5 && rc1 == R261_NEED_MPFR_FALLBACK) { *out_res = r1; out_res->status = R261_NEED_MPFR_FALLBACK; out_res->certified = 0; out_res->decision = -1; out_res->verifier_mode = 5; return R261_NEED_MPFR_FALLBACK; }
        if (rc1 != R261_NEED_MPFR_FALLBACK) {
            *out_res = r1;
            out_res->wall_ms += pre_ms;
            out_res->verifier_mode = verifier_mode;
            return rc1;
        }
        g_r261_fallback_calls++;
        int rc2 = verify_segment_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_a_in, H_b_in,
            R252_VER_PROVEN_KNOT_Q, prec128, cache, out_res
        );
        g_r261_fallback_ms += out_res->wall_ms;
        out_res->wall_ms += pre_ms + r1.wall_ms;
        out_res->simplex_checks += pre_sc + r1.simplex_checks;
        out_res->tail_checks += pre_tc + r1.tail_checks;
        out_res->exp_calls += pre_exp + r1.exp_calls;
        out_res->verifier_mode = verifier_mode;
        return rc2;
    }
    if (verifier_mode == R261_VER_PROG_MPFR64) {
        g_r261_stage1_calls++;
        R252DPResult r1; memset(&r1, 0, sizeof(r1));
        int rc1 = verify_segment_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_a_in, H_b_in,
            R252_VER_PROVEN_KNOT_Q, 64, NULL, &r1
        );
        g_r261_stage1_ms += r1.wall_ms;
        if (rc1 == R252_OK && r1.certified) {
            *out_res = r1;
            out_res->verifier_mode = verifier_mode;
            return R252_OK;
        }
        if (rc1 == R252_ERR_INVALID_INPUT) {
            *out_res = r1;
            out_res->verifier_mode = verifier_mode;
            return rc1;
        }
        g_r261_fallback_calls++;
        int rc2 = verify_segment_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_a_in, H_b_in,
            R252_VER_PROVEN_KNOT_Q, prec128, cache, out_res
        );
        g_r261_fallback_ms += out_res->wall_ms;
        out_res->wall_ms += r1.wall_ms;
        out_res->simplex_checks += r1.simplex_checks;
        out_res->tail_checks += r1.tail_checks;
        out_res->erfc_calls += r1.erfc_calls;
        out_res->exp_calls += r1.exp_calls;
        out_res->verifier_mode = verifier_mode;
        return rc2;
    }
    int rc_m = verify_segment_internal(
        model, risk, y_seq, T, n_cells_step, pu, pv,
        s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
        aff_step_mask, aff_mode_mask, H_a_in, H_b_in,
        verifier_mode, prec128, cache, out_res
    );
    if (0 && rc_m == R252_OK && !out_res->certified && delta_a < delta_b && use_affine && !g_aux_enabled) {
        R252DPResult rf;
        memset(&rf, 0, sizeof(rf));
        int rcf = fiv_verify_segment_internal(
            model, risk, y_seq, T, n_cells_step, pu, pv,
            s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
            aff_step_mask, aff_mode_mask, H_a_in, H_b_in, prec128, &rf
        );
        if (rcf == R252_OK && rf.certified) {
            int A = risk->num_actions;
            for (int i = 0; i < A * R252_MAX_A; ++i) {
                if (rf.H_lo[i] > out_res->H_lo[i]) out_res->H_lo[i] = rf.H_lo[i];
                if (rf.H_hi[i] < out_res->H_hi[i]) out_res->H_hi[i] = rf.H_hi[i];
            }
            out_res->certified = 1;
            out_res->decision = rf.decision;
        }
        out_res->wall_ms += rf.wall_ms;
    }
    return rc_m;
}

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
) {
    if (out_res) r267_zero_dp_err(out_res, R252_ERR_INVALID_INPUT);
    if (!model || !risk || !y_seq || !n_cells_step || !partitions_u || !partitions_v || !out_res) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK) return R252_ERR_INVALID_INPUT;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    int A = risk->num_actions;
    Miv H[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_init(&H[a][b], prec);
    int rc = r261_dispatch_point(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                   s_val, 0.0, 0.0, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                   verifier_mode, prec, NULL, H, out_res);
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H[a][b]);
    return rc;
}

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
) {
    if (out_res) r267_zero_dp_err(out_res, R252_ERR_INVALID_INPUT);
    if (!model || !risk || !y_seq || !n_cells_step || !partitions_u || !partitions_v || !out_res) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK) return R252_ERR_INVALID_INPUT;
    if (s_a == s_b || alpha_step < 0.0 || g_aux_enabled) {
        mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
        int A = risk->num_actions;
        Miv H[R252_MAX_A][R252_MAX_A];
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_init(&H[a][b], prec);
        int rc = r261_dispatch_point_or_box(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                              s_a, s_b, 0.0, 0.0, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                              verifier_mode, prec, NULL, H, out_res);
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H[a][b]);
        return rc;
    }
    double t0 = v_now_ms();
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    int A = risk->num_actions;
    Miv H_a[R252_MAX_A][R252_MAX_A], H_b[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_init(&H_a[a][b], prec); miv_init(&H_b[a][b], prec); }
    R252DPResult pt_a, pt_b;
    int rc = r261_dispatch_point(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                   s_a, 0.0, 0.0, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                   (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, NULL, H_a, &pt_a);
    if (rc == R252_OK) {
        rc = r261_dispatch_point(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                   s_b, 0.0, 0.0, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                   (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, NULL, H_b, &pt_b);
    }
    if (rc == R252_OK) {
        rc = r261_dispatch_segment(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                     s_a, s_b, 0.0, 0.0, alpha_step, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                     (const Miv (*)[R252_MAX_A])H_a, (const Miv (*)[R252_MAX_A])H_b,
                                     verifier_mode, prec, NULL, out_res);
        out_res->simplex_checks += pt_a.simplex_checks + pt_b.simplex_checks;
        out_res->tail_checks += pt_a.tail_checks + pt_b.tail_checks;
        out_res->erfc_calls += pt_a.erfc_calls + pt_b.erfc_calls;
        out_res->exp_calls += pt_a.exp_calls + pt_b.exp_calls;
        out_res->wall_ms = v_now_ms() - t0;
    } else {
        *out_res = pt_a;
        out_res->status = rc;
        out_res->certified = 0;
        out_res->decision = -1;
    }
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H_a[a][b]); miv_clear(&H_b[a][b]); }
    return rc;
}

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
) {
    if (out_rep) r267_zero_rep_err(out_rep, 1, R252_ERR_INVALID_INPUT, "invalid inputs or auxiliary state");
    if (!model || !risk || !y_seq || !segments || !out_rep) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_decision) != R252_OK) return R252_ERR_INVALID_INPUT;
    double t0 = v_now_ms();
    memset(out_rep, 0, sizeof(*out_rep));
    out_rep->cert_type = 1;
    out_rep->decision = -1;
    out_rep->dec_w1 = -1; out_rep->dec_w2 = -1;
    out_rep->failed_index = -1;
    out_rep->verifier_mode = verifier_mode;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    out_rep->mpfr_prec = (int)prec;
    out_rep->enable_cross_seg_reuse = enable_cross_seg_reuse;
    out_rep->worst_H_lo = INFINITY;
    out_rep->worst_H_hi = -INFINITY;

    int K = model->K, A = risk->num_actions;
    if (T < 1 || T > R252_MAX_T || n_segments < 1 || target_decision < 0 || target_decision >= A ||
        !isfinite(s_min) || !isfinite(s_max) || s_min <= 0.0 || s_min > s_max) {
        out_rep->status = R252_ERR_INVALID_INPUT;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "invalid top-level inputs");
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    SegOrderItem *ord = (SegOrderItem *)malloc((size_t)n_segments * sizeof(SegOrderItem));
    if (!ord) { out_rep->status = R252_ERR_MEM; return R252_ERR_MEM; }
    for (int i = 0; i < n_segments; ++i) {
        if (!isfinite(segments[i].s_a) || !isfinite(segments[i].s_b) || segments[i].s_a <= 0.0 || segments[i].s_a > segments[i].s_b) {
            free(ord); out_rep->status = R252_ERR_INVALID_INPUT; out_rep->failed_index = i;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "non-finite or invalid segment interval at seg %d", i);
            out_rep->verify_ms = v_now_ms() - t0;
            return out_rep->status;
        }
        ord[i].idx = i; ord[i].sa = segments[i].s_a; ord[i].sb = segments[i].s_b;
    }
    qsort(ord, (size_t)n_segments, sizeof(SegOrderItem), cmp_seg_order);

    if (ord[0].sa > s_min) {
        free(ord); out_rep->status = R252_ERR_INVALID_INPUT;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "cover does not start at s_min");
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }
    double covered_hi = ord[0].sa;
    for (int i = 0; i < n_segments; ++i) {
        if (!isfinite(ord[i].sa) || !isfinite(ord[i].sb) || ord[i].sa > ord[i].sb || ord[i].sa > covered_hi) {
            free(ord); out_rep->status = R252_ERR_INVALID_INPUT; out_rep->failed_index = ord[i].idx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "cover gap or invalid interval at seg %d", ord[i].idx);
            out_rep->verify_ms = v_now_ms() - t0;
            return out_rep->status;
        }
        if (ord[i].sb > covered_hi) covered_hi = ord[i].sb;
    }
    if (covered_hi < s_max) {
        free(ord); out_rep->status = R252_ERR_INVALID_INPUT;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "cover ends at %.12g < s_max=%.12g", covered_hi, s_max);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    R252ReuseCache cache;
    r252_reuse_cache_init(&cache, enable_cross_seg_reuse != 0, prec);

    Miv H_a[R252_MAX_A][R252_MAX_A], H_b[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) {
        miv_init(&H_a[a][b], prec); miv_init(&H_b[a][b], prec);
    }

    int all_ok = 1;
    int final_rc = R252_OK;

    for (int k = 0; k < n_segments; ++k) {
        int sidx = ord[k].idx;
        const R252SegmentSpec *sg = &segments[sidx];
        int ta = (sg->target_action >= 0) ? sg->target_action : target_decision;
        R252DPResult pt_a, pt_b, tp_r;

        if (sg->s_a == sg->s_b || sg->alpha_step < 0.0 || g_aux_enabled) {
            int rc = r261_dispatch_point_or_box(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                                  sg->s_a, sg->s_b, 0.0, 0.0, ta, sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                                  (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, &cache, H_a, &pt_a);
            out_rep->simplex_checks += pt_a.simplex_checks; out_rep->tail_checks += pt_a.tail_checks;
            out_rep->erfc_calls += pt_a.erfc_calls; out_rep->exp_calls += pt_a.exp_calls;
            out_rep->n_segments_checked++;
            if (rc != R252_OK || !pt_a.certified || pt_a.decision != target_decision) {
                all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
                snprintf(out_rep->reason, sizeof(out_rep->reason),
                         (sg->s_a == sg->s_b) ? "point seg %d failed certification" : "box seg %d [%.12g, %.12g] failed certification",
                         sidx, sg->s_a, sg->s_b);
                break;
            }
            for (int b = 0; b < A; ++b) if (b != target_decision) {
                if (pt_a.H_lo[target_decision * R252_MAX_A + b] < out_rep->worst_H_lo) out_rep->worst_H_lo = pt_a.H_lo[target_decision * R252_MAX_A + b];
                if (pt_a.H_hi[target_decision * R252_MAX_A + b] > out_rep->worst_H_hi) out_rep->worst_H_hi = pt_a.H_hi[target_decision * R252_MAX_A + b];
            }
            continue;
        }

        int rc = r261_dispatch_point(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                       sg->s_a, 0.0, 0.0, ta, sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                       (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, &cache, H_a, &pt_a);
        out_rep->simplex_checks += pt_a.simplex_checks; out_rep->tail_checks += pt_a.tail_checks;
        out_rep->erfc_calls += pt_a.erfc_calls; out_rep->exp_calls += pt_a.exp_calls;
        if (rc != R252_OK || !pt_a.certified || pt_a.decision != target_decision) {
            all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "seg %d left endpoint s=%.12g failed", sidx, sg->s_a);
            break;
        }

        rc = r261_dispatch_point(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                   sg->s_b, 0.0, 0.0, ta, sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                   (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, &cache, H_b, &pt_b);
        out_rep->simplex_checks += pt_b.simplex_checks; out_rep->tail_checks += pt_b.tail_checks;
        out_rep->erfc_calls += pt_b.erfc_calls; out_rep->exp_calls += pt_b.exp_calls;
        if (rc != R252_OK || !pt_b.certified || pt_b.decision != target_decision) {
            all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "seg %d right endpoint s=%.12g failed", sidx, sg->s_b);
            break;
        }

        rc = r261_dispatch_segment(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                     sg->s_a, sg->s_b, 0.0, 0.0, sg->alpha_step, ta, sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                     (const Miv (*)[R252_MAX_A])H_a, (const Miv (*)[R252_MAX_A])H_b,
                                     verifier_mode, prec, &cache, &tp_r);
        out_rep->simplex_checks += tp_r.simplex_checks; out_rep->tail_checks += tp_r.tail_checks;
        out_rep->erfc_calls += tp_r.erfc_calls; out_rep->exp_calls += tp_r.exp_calls;
        out_rep->n_segments_checked++;
        if (rc != R252_OK || !tp_r.certified || tp_r.decision != target_decision) {
            all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "seg %d [%.12g, %.12g] failed L3-R3 margin", sidx, sg->s_a, sg->s_b);
            break;
        }
        for (int b = 0; b < A; ++b) if (b != target_decision) {
            if (tp_r.H_lo[target_decision * R252_MAX_A + b] < out_rep->worst_H_lo) out_rep->worst_H_lo = tp_r.H_lo[target_decision * R252_MAX_A + b];
            if (tp_r.H_hi[target_decision * R252_MAX_A + b] > out_rep->worst_H_hi) out_rep->worst_H_hi = tp_r.H_hi[target_decision * R252_MAX_A + b];
        }
    }

    out_rep->cache_step_hits = cache.cache_step_hits;
    out_rep->cache_ep_hits = cache.cache_ep_hits;
    out_rep->aff_steps_evaluated = cache.aff_steps_evaluated;
    out_rep->noaff_steps_evaluated = cache.noaff_steps_evaluated;
    r252_reuse_cache_clear(&cache, K, A);

    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) {
        miv_clear(&H_a[a][b]); miv_clear(&H_b[a][b]);
    }
    free(ord);
    out_rep->verified = all_ok;
    out_rep->status = final_rc;
    if (all_ok) {
        out_rep->decision = target_decision;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "OK");
    }
    out_rep->verify_ms = v_now_ms() - t0;
    return final_rc;
}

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
) {
    if (out_rep) r267_zero_rep_err(out_rep, 2, R252_ERR_INVALID_INPUT, "invalid witness inputs or auxiliary state");
    if (!model || !risk || !y_seq || !w1 || !w2 || !out_rep) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, -1) != R252_OK) return R252_ERR_INVALID_INPUT;
    double t0 = v_now_ms();
    memset(out_rep, 0, sizeof(*out_rep));
    out_rep->cert_type = 2;
    out_rep->decision = -1;
    out_rep->dec_w1 = -1; out_rep->dec_w2 = -1;
    out_rep->failed_index = -1;
    out_rep->verifier_mode = verifier_mode;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    out_rep->mpfr_prec = (int)prec;
    out_rep->worst_H_lo = INFINITY;
    out_rep->worst_H_hi = -INFINITY;

    int K = model->K, A = risk->num_actions;
    if (T < 1 || T > R252_MAX_T || !isfinite(s_min) || !isfinite(s_max) || s_min <= 0.0 || s_min > s_max ||
        !isfinite(w1->s) || !isfinite(w2->s) || w1->s < s_min || w1->s > s_max || w2->s < s_min || w2->s > s_max) {
        out_rep->status = R252_ERR_INVALID_INPUT;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "witness parameter outside [s_min, s_max]");
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    R252ReuseCache cache;
    r252_reuse_cache_init(&cache, 1, prec);

    Miv H1[R252_MAX_A][R252_MAX_A], H2[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_init(&H1[a][b], prec); miv_init(&H2[a][b], prec); }
    R252DPResult r1, r2;
    int t1 = (w1->expected_decision >= 0 && w1->expected_decision < A) ? w1->expected_decision : -1;
    int rc1 = r261_dispatch_point(model, risk, y_seq, T, w1->n_cells_step, w1->partitions_u, w1->partitions_v,
                                    w1->s, 0.0, 0.0, t1, w1->use_affine, w1->aff_step_mask, w1->aff_mode_mask,
                                    verifier_mode, prec, &cache, H1, &r1);
    out_rep->simplex_checks += r1.simplex_checks; out_rep->tail_checks += r1.tail_checks;
    out_rep->erfc_calls += r1.erfc_calls; out_rep->exp_calls += r1.exp_calls;
    if (rc1 != R252_OK || !r1.certified) {
        r252_reuse_cache_clear(&cache, K, A);
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
        out_rep->status = (rc1 != R252_OK) ? rc1 : R252_ERR_NOT_CERTIFIED;
        out_rep->failed_index = 0;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "witness 1 at s=%.12g failed to certify", w1->s);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    int t2 = (w2->expected_decision >= 0 && w2->expected_decision < A) ? w2->expected_decision : -1;
    int rc2 = r261_dispatch_point(model, risk, y_seq, T, w2->n_cells_step, w2->partitions_u, w2->partitions_v,
                                    w2->s, 0.0, 0.0, t2, w2->use_affine, w2->aff_step_mask, w2->aff_mode_mask,
                                    verifier_mode, prec, &cache, H2, &r2);
    out_rep->simplex_checks += r2.simplex_checks; out_rep->tail_checks += r2.tail_checks;
    out_rep->erfc_calls += r2.erfc_calls; out_rep->exp_calls += r2.exp_calls;
    out_rep->cache_step_hits = cache.cache_step_hits;
    out_rep->cache_ep_hits = cache.cache_ep_hits;
    out_rep->aff_steps_evaluated = cache.aff_steps_evaluated;
    out_rep->noaff_steps_evaluated = cache.noaff_steps_evaluated;
    r252_reuse_cache_clear(&cache, K, A);
    if (rc2 != R252_OK || !r2.certified) {
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
        out_rep->status = (rc2 != R252_OK) ? rc2 : R252_ERR_NOT_CERTIFIED;
        out_rep->failed_index = 1;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "witness 2 at s=%.12g failed to certify", w2->s);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    out_rep->dec_w1 = r1.decision;
    out_rep->dec_w2 = r2.decision;
    out_rep->n_segments_checked = 2;
    if (r1.decision == r2.decision) {
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
        out_rep->status = R252_ERR_NOT_CERTIFIED;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "both witnesses certify same decision %d", r1.decision);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    double m1 = INFINITY, m2 = INFINITY;
    for (int b = 0; b < A; ++b) {
        if (b != r1.decision && r1.H_lo[r1.decision * R252_MAX_A + b] < m1) m1 = r1.H_lo[r1.decision * R252_MAX_A + b];
        if (b != r2.decision && r2.H_lo[r2.decision * R252_MAX_A + b] < m2) m2 = r2.H_lo[r2.decision * R252_MAX_A + b];
    }
    out_rep->worst_H_lo = (m1 < m2) ? m1 : m2;
    out_rep->worst_H_hi = (m1 > m2) ? m1 : m2;
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
    out_rep->verified = 1;
    out_rep->status = R252_OK;
    snprintf(out_rep->reason, sizeof(out_rep->reason), "OK");
    out_rep->verify_ms = v_now_ms() - t0;
    return R252_OK;
}

typedef struct { int idx; double da; double db; double sa; double sb; } SegOrderItem2D;
static int cmp_seg_order_2d(const void *a, const void *b) {
    const SegOrderItem2D *x = (const SegOrderItem2D *)a, *y = (const SegOrderItem2D *)b;
    if (x->da < y->da) return -1;
    if (x->da > y->da) return 1;
    if (x->db < y->db) return -1;
    if (x->db > y->db) return 1;
    if (x->sa < y->sa) return -1;
    if (x->sa > y->sa) return 1;
    if (x->sb < y->sb) return -1;
    if (x->sb > y->sb) return 1;
    return 0;
}
static int cmp_dbl_asc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    if (x < y) return -1;
    if (x > y) return 1;
    return 0;
}

int r256_verify_point_dp_2d(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *partitions_u, const double *partitions_v,
    double s_val, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    int verifier_mode, int mpfr_prec, R252DPResult *out_res
) {
    if (out_res) r267_zero_dp_err(out_res, R252_ERR_INVALID_INPUT);
    if (!model || !risk || !y_seq || !n_cells_step || !partitions_u || !partitions_v || !out_res) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK) return R252_ERR_INVALID_INPUT;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    int A = risk->num_actions;
    Miv H[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_init(&H[a][b], prec);
    int rc = r261_dispatch_point(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                   s_val, delta_a, delta_b, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                   verifier_mode, prec, NULL, H, out_res);
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H[a][b]);
    return rc;
}

int r256_verify_segment_taylor_2d(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *partitions_u, const double *partitions_v,
    double s_a, double s_b, double delta_a, double delta_b, double alpha_step,
    int target_action, int use_affine, uint64_t aff_step_mask, uint32_t aff_mode_mask,
    int verifier_mode, int mpfr_prec, R252DPResult *out_res
) {
    if (out_res) r267_zero_dp_err(out_res, R252_ERR_INVALID_INPUT);
    if (!model || !risk || !y_seq || !n_cells_step || !partitions_u || !partitions_v || !out_res) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK) return R252_ERR_INVALID_INPUT;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    int A = risk->num_actions;
    if (s_a == s_b || alpha_step < 0.0 || g_aux_enabled) {
        Miv H[R252_MAX_A][R252_MAX_A];
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_init(&H[a][b], prec);
        int rc = r261_dispatch_point_or_box(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                              s_a, s_b, delta_a, delta_b, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                              verifier_mode, prec, NULL, H, out_res);
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H[a][b]);
        return rc;
    }
    double t0 = v_now_ms();
    Miv H_a[R252_MAX_A][R252_MAX_A], H_b[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_init(&H_a[a][b], prec); miv_init(&H_b[a][b], prec); }
    R252DPResult pt_a, pt_b;
    int rc = r261_dispatch_point(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                   s_a, delta_a, delta_b, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                   (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, NULL, H_a, &pt_a);
    if (rc == R252_OK) {
        rc = r261_dispatch_point(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                   s_b, delta_a, delta_b, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                   (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, NULL, H_b, &pt_b);
    }
    if (rc == R252_OK) {
        rc = r261_dispatch_segment(model, risk, y_seq, T, n_cells_step, partitions_u, partitions_v,
                                     s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine, aff_step_mask, aff_mode_mask,
                                     (const Miv (*)[R252_MAX_A])H_a, (const Miv (*)[R252_MAX_A])H_b,
                                     verifier_mode, prec, NULL, out_res);
        out_res->simplex_checks += pt_a.simplex_checks + pt_b.simplex_checks;
        out_res->tail_checks += pt_a.tail_checks + pt_b.tail_checks;
        out_res->erfc_calls += pt_a.erfc_calls + pt_b.erfc_calls;
        out_res->exp_calls += pt_a.exp_calls + pt_b.exp_calls;
        out_res->wall_ms = v_now_ms() - t0;
    } else {
        *out_res = pt_a;
        out_res->status = rc;
        out_res->certified = 0;
        out_res->decision = -1;
    }
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H_a[a][b]); miv_clear(&H_b[a][b]); }
    return rc;
}

int r256_verify_constant_certificate_2d(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    double s_min, double s_max, double delta_min, double delta_max,
    int target_decision, const R256SegmentSpec2D *segments, int n_segments,
    int verifier_mode, int mpfr_prec, int enable_cross_seg_reuse, R252VerifyReport *out_rep
) {
    if (out_rep) r267_zero_rep_err(out_rep, 1, R252_ERR_INVALID_INPUT, "invalid inputs or auxiliary state");
    if (!model || !risk || !y_seq || !segments || !out_rep) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_decision) != R252_OK) return R252_ERR_INVALID_INPUT;
    double t0 = v_now_ms();
    memset(out_rep, 0, sizeof(*out_rep));
    out_rep->cert_type = 1;
    out_rep->decision = -1;
    out_rep->dec_w1 = -1; out_rep->dec_w2 = -1;
    out_rep->failed_index = -1;
    out_rep->verifier_mode = verifier_mode;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    out_rep->mpfr_prec = (int)prec;
    out_rep->enable_cross_seg_reuse = enable_cross_seg_reuse;
    out_rep->worst_H_lo = INFINITY;
    out_rep->worst_H_hi = -INFINITY;

    int K = model->K, A = risk->num_actions;
    if (T < 1 || T > R252_MAX_T || n_segments < 1 || target_decision < 0 || target_decision >= A ||
        !isfinite(s_min) || !isfinite(s_max) || s_min <= 0.0 || s_min > s_max ||
        !isfinite(delta_min) || !isfinite(delta_max) || delta_min > delta_max) {
        out_rep->status = R252_ERR_INVALID_INPUT;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "invalid top-level 2D inputs");
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    SegOrderItem2D *ord = (SegOrderItem2D *)malloc((size_t)n_segments * sizeof(SegOrderItem2D));
    double *d_pts = (double *)malloc((size_t)(2 * n_segments + 2) * sizeof(double));
    SegOrderItem *slab_s = (SegOrderItem *)malloc((size_t)n_segments * sizeof(SegOrderItem));
    if (!ord || !d_pts || !slab_s) {
        free(ord); free(d_pts); free(slab_s);
        out_rep->status = R252_ERR_MEM;
        return R252_ERR_MEM;
    }

    int nd = 0;
    d_pts[nd++] = delta_min;
    d_pts[nd++] = delta_max;
    for (int i = 0; i < n_segments; ++i) {
        double sa = segments[i].s_a, sb = segments[i].s_b;
        double da = segments[i].delta_a, db = segments[i].delta_b;
        if (!isfinite(sa) || !isfinite(sb) || sa <= 0.0 || sa > sb ||
            !isfinite(da) || !isfinite(db) || da > db) {
            out_rep->status = R252_ERR_INVALID_INPUT; out_rep->failed_index = i;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "invalid 2D rectangle at seg %d", i);
            free(ord); free(d_pts); free(slab_s);
            out_rep->verify_ms = v_now_ms() - t0;
            return out_rep->status;
        }
        ord[i].idx = i; ord[i].da = da; ord[i].db = db; ord[i].sa = sa; ord[i].sb = sb;
        if (da > delta_min && da < delta_max) d_pts[nd++] = da;
        if (db > delta_min && db < delta_max) d_pts[nd++] = db;
    }

    qsort(d_pts, (size_t)nd, sizeof(double), cmp_dbl_asc);
    int nd_u = 0;
    for (int i = 0; i < nd; ++i) {
        if (nd_u == 0 || d_pts[i] > d_pts[nd_u - 1]) d_pts[nd_u++] = d_pts[i];
    }

    int n_slabs = (delta_min == delta_max) ? 1 : (nd_u - 1);
    for (int k = 0; k < n_slabs; ++k) {
        double d0 = (delta_min == delta_max) ? delta_min : d_pts[k];
        double d1 = (delta_min == delta_max) ? delta_max : d_pts[k + 1];
        int ns = 0;
        for (int i = 0; i < n_segments; ++i) {
            if (segments[i].delta_a <= d0 && segments[i].delta_b >= d1) {
                slab_s[ns].idx = i;
                slab_s[ns].sa = segments[i].s_a;
                slab_s[ns].sb = segments[i].s_b;
                ns++;
            }
        }
        if (ns == 0) {
            out_rep->status = R252_ERR_INVALID_INPUT;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "2D cover gap: no segment covers delta slab [%.12g, %.12g]", d0, d1);
            free(ord); free(d_pts); free(slab_s);
            out_rep->verify_ms = v_now_ms() - t0;
            return out_rep->status;
        }
        qsort(slab_s, (size_t)ns, sizeof(SegOrderItem), cmp_seg_order);
        if (slab_s[0].sa > s_min) {
            out_rep->status = R252_ERR_INVALID_INPUT; out_rep->failed_index = slab_s[0].idx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "2D cover gap at s_min=%.12g in delta slab [%.12g, %.12g]", s_min, d0, d1);
            free(ord); free(d_pts); free(slab_s);
            out_rep->verify_ms = v_now_ms() - t0;
            return out_rep->status;
        }
        double cov = slab_s[0].sa;
        for (int j = 0; j < ns; ++j) {
            if (slab_s[j].sa > cov) {
                out_rep->status = R252_ERR_INVALID_INPUT; out_rep->failed_index = slab_s[j].idx;
                snprintf(out_rep->reason, sizeof(out_rep->reason), "2D s-cover gap after %.12g at seg %d in delta [%.12g, %.12g]", cov, slab_s[j].idx, d0, d1);
                free(ord); free(d_pts); free(slab_s);
                out_rep->verify_ms = v_now_ms() - t0;
                return out_rep->status;
            }
            if (slab_s[j].sb > cov) cov = slab_s[j].sb;
        }
        if (cov < s_max) {
            out_rep->status = R252_ERR_INVALID_INPUT;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "2D cover ends at %.12g < s_max=%.12g in delta [%.12g, %.12g]", cov, s_max, d0, d1);
            free(ord); free(d_pts); free(slab_s);
            out_rep->verify_ms = v_now_ms() - t0;
            return out_rep->status;
        }
    }

    qsort(ord, (size_t)n_segments, sizeof(SegOrderItem2D), cmp_seg_order_2d);
    R252ReuseCache cache;
    r252_reuse_cache_init(&cache, enable_cross_seg_reuse != 0, prec);

    Miv H_a[R252_MAX_A][R252_MAX_A], H_b[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) {
        miv_init(&H_a[a][b], prec); miv_init(&H_b[a][b], prec);
    }

    int all_ok = 1;
    int final_rc = R252_OK;
    int has_prev_hb = 0, prev_ta = -2;
    const R256SegmentSpec2D *prev_sg = NULL;
    R252DPResult prev_pt_b;
    memset(&prev_pt_b, 0, sizeof(prev_pt_b));

    for (int k = 0; k < n_segments; ++k) {
        int sidx = ord[k].idx;
        const R256SegmentSpec2D *sg = &segments[sidx];
        int ta = (sg->target_action >= 0) ? sg->target_action : target_decision;
        R252DPResult pt_a, pt_b, tp_r;

        if (sg->s_a == sg->s_b || sg->alpha_step < 0.0 || g_aux_enabled) {
            has_prev_hb = 0;
            int rc = r261_dispatch_point_or_box(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                                  sg->s_a, sg->s_b, sg->delta_a, sg->delta_b, ta,
                                                  sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                                  (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, &cache, H_a, &pt_a);
            out_rep->simplex_checks += pt_a.simplex_checks; out_rep->tail_checks += pt_a.tail_checks;
            out_rep->erfc_calls += pt_a.erfc_calls; out_rep->exp_calls += pt_a.exp_calls;
            out_rep->n_segments_checked++;
            if (rc != R252_OK || !pt_a.certified || pt_a.decision != target_decision) {
                all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
                snprintf(out_rep->reason, sizeof(out_rep->reason), "2D box/pt seg %d [%.8g,%.8g]x[%.8g,%.8g] failed", sidx, sg->s_a, sg->s_b, sg->delta_a, sg->delta_b);
                break;
            }
            for (int b = 0; b < A; ++b) if (b != target_decision) {
                if (pt_a.H_lo[target_decision * R252_MAX_A + b] < out_rep->worst_H_lo) out_rep->worst_H_lo = pt_a.H_lo[target_decision * R252_MAX_A + b];
                if (pt_a.H_hi[target_decision * R252_MAX_A + b] > out_rep->worst_H_hi) out_rep->worst_H_hi = pt_a.H_hi[target_decision * R252_MAX_A + b];
            }
            continue;
        }

        int can_reuse_hb = 0;
        if (enable_cross_seg_reuse && has_prev_hb && prev_sg &&
            sg->s_a == prev_sg->s_b && sg->delta_a == prev_sg->delta_a && sg->delta_b == prev_sg->delta_b &&
            ta == prev_ta && sg->use_affine == prev_sg->use_affine &&
            sg->aff_step_mask == prev_sg->aff_step_mask && sg->aff_mode_mask == prev_sg->aff_mode_mask) {
            int same_part = 1, tot_c = 0;
            for (int t_i = 0; t_i < T; ++t_i) {
                if (sg->n_cells_step[t_i] != prev_sg->n_cells_step[t_i]) { same_part = 0; break; }
                tot_c += sg->n_cells_step[t_i];
            }
            if (same_part &&
                memcmp(sg->partitions_u, prev_sg->partitions_u, (size_t)tot_c * sizeof(double)) == 0 &&
                memcmp(sg->partitions_v, prev_sg->partitions_v, (size_t)tot_c * sizeof(double)) == 0) {
                can_reuse_hb = 1;
            }
        }
        int rc = R252_OK;
        if (can_reuse_hb) {
            for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_set(&H_a[a][b], &H_b[a][b]);
            pt_a = prev_pt_b;
            cache.cache_ep_hits++;
        } else {
            rc = r261_dispatch_point(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                       sg->s_a, sg->delta_a, sg->delta_b, ta, sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                       (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, &cache, H_a, &pt_a);
            out_rep->simplex_checks += pt_a.simplex_checks; out_rep->tail_checks += pt_a.tail_checks;
            out_rep->erfc_calls += pt_a.erfc_calls; out_rep->exp_calls += pt_a.exp_calls;
            if (rc != R252_OK || !pt_a.certified || pt_a.decision != target_decision) {
                all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
                snprintf(out_rep->reason, sizeof(out_rep->reason), "2D seg %d left endpoint s=%.8g delta=[%.8g,%.8g] failed", sidx, sg->s_a, sg->delta_a, sg->delta_b);
                break;
            }
        }

        rc = r261_dispatch_point(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                   sg->s_b, sg->delta_a, sg->delta_b, ta, sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                   (verifier_mode == R261_VER_PROG_F64_TWOSTAGE ? R261_VER_PROG_F64_DIRECTED : verifier_mode), prec, &cache, H_b, &pt_b);
        if (rc == R252_OK && pt_b.certified && pt_b.decision == target_decision) {
            has_prev_hb = 1; prev_sg = sg; prev_ta = ta; prev_pt_b = pt_b;
        } else {
            has_prev_hb = 0;
        }
        out_rep->simplex_checks += pt_b.simplex_checks; out_rep->tail_checks += pt_b.tail_checks;
        out_rep->erfc_calls += pt_b.erfc_calls; out_rep->exp_calls += pt_b.exp_calls;
        if (rc != R252_OK || !pt_b.certified || pt_b.decision != target_decision) {
            all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "2D seg %d right endpoint s=%.8g delta=[%.8g,%.8g] failed", sidx, sg->s_b, sg->delta_a, sg->delta_b);
            break;
        }

        rc = r261_dispatch_segment(model, risk, y_seq, T, sg->n_cells_step, sg->partitions_u, sg->partitions_v,
                                     sg->s_a, sg->s_b, sg->delta_a, sg->delta_b, sg->alpha_step, ta,
                                     sg->use_affine, sg->aff_step_mask, sg->aff_mode_mask,
                                     (const Miv (*)[R252_MAX_A])H_a, (const Miv (*)[R252_MAX_A])H_b,
                                     verifier_mode, prec, &cache, &tp_r);
        out_rep->simplex_checks += tp_r.simplex_checks; out_rep->tail_checks += tp_r.tail_checks;
        out_rep->erfc_calls += tp_r.erfc_calls; out_rep->exp_calls += tp_r.exp_calls;
        out_rep->n_segments_checked++;
        if (rc != R252_OK || !tp_r.certified || tp_r.decision != target_decision) {
            all_ok = 0; final_rc = (rc != R252_OK) ? rc : R252_ERR_NOT_CERTIFIED; out_rep->failed_index = sidx;
            snprintf(out_rep->reason, sizeof(out_rep->reason), "2D seg %d [%.8g,%.8g]x[%.8g,%.8g] failed L3-R3 margin", sidx, sg->s_a, sg->s_b, sg->delta_a, sg->delta_b);
            break;
        }
        for (int b = 0; b < A; ++b) if (b != target_decision) {
            if (tp_r.H_lo[target_decision * R252_MAX_A + b] < out_rep->worst_H_lo) out_rep->worst_H_lo = tp_r.H_lo[target_decision * R252_MAX_A + b];
            if (tp_r.H_hi[target_decision * R252_MAX_A + b] > out_rep->worst_H_hi) out_rep->worst_H_hi = tp_r.H_hi[target_decision * R252_MAX_A + b];
        }
    }

    out_rep->cache_step_hits = cache.cache_step_hits;
    out_rep->cache_ep_hits = cache.cache_ep_hits;
    out_rep->aff_steps_evaluated = cache.aff_steps_evaluated;
    out_rep->noaff_steps_evaluated = cache.noaff_steps_evaluated;
    r252_reuse_cache_clear(&cache, K, A);

    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H_a[a][b]); miv_clear(&H_b[a][b]); }
    free(ord); free(d_pts); free(slab_s);
    out_rep->verified = all_ok;
    out_rep->status = final_rc;
    if (all_ok) {
        out_rep->decision = target_decision;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "OK");
    }
    out_rep->verify_ms = v_now_ms() - t0;
    return final_rc;
}

int r256_verify_witness_certificate_2d(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    double s_min, double s_max, double delta_min, double delta_max,
    const R256WitnessSpec2D *w1, const R256WitnessSpec2D *w2,
    int verifier_mode, int mpfr_prec, R252VerifyReport *out_rep
) {
    if (out_rep) r267_zero_rep_err(out_rep, 2, R252_ERR_INVALID_INPUT, "invalid witness inputs or auxiliary state");
    if (!model || !risk || !y_seq || !w1 || !w2 || !out_rep) return R252_ERR_INVALID_INPUT;
    if (g_aux_invalid || (g_aux_enabled && (T != g_aux_T || model->K != g_aux_K))) return R252_ERR_INVALID_INPUT;
    if (r267_validate_1d_inputs(model, risk, y_seq, T, -1) != R252_OK) return R252_ERR_INVALID_INPUT;
    double t0 = v_now_ms();
    memset(out_rep, 0, sizeof(*out_rep));
    out_rep->cert_type = 2;
    out_rep->decision = -1;
    out_rep->dec_w1 = -1; out_rep->dec_w2 = -1;
    out_rep->failed_index = -1;
    out_rep->verifier_mode = verifier_mode;
    mpfr_prec_t prec = (mpfr_prec < 128) ? 128 : (mpfr_prec_t)mpfr_prec;
    out_rep->mpfr_prec = (int)prec;
    out_rep->worst_H_lo = INFINITY;
    out_rep->worst_H_hi = -INFINITY;

    int K = model->K, A = risk->num_actions;
    if (T < 1 || T > R252_MAX_T || !isfinite(s_min) || !isfinite(s_max) || s_min <= 0.0 || s_min > s_max ||
        !isfinite(delta_min) || !isfinite(delta_max) || delta_min > delta_max ||
        !isfinite(w1->s) || !isfinite(w2->s) || w1->s < s_min || w1->s > s_max || w2->s < s_min || w2->s > s_max ||
        !isfinite(w1->delta) || !isfinite(w2->delta) || w1->delta < delta_min || w1->delta > delta_max ||
        w2->delta < delta_min || w2->delta > delta_max) {
        out_rep->status = R252_ERR_INVALID_INPUT;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "2D witness parameter outside [s_min, s_max] x [delta_min, delta_max]");
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    R252ReuseCache cache;
    r252_reuse_cache_init(&cache, 1, prec);

    Miv H1[R252_MAX_A][R252_MAX_A], H2[R252_MAX_A][R252_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_init(&H1[a][b], prec); miv_init(&H2[a][b], prec); }
    R252DPResult r1, r2;
    int t1 = (w1->expected_decision >= 0 && w1->expected_decision < A) ? w1->expected_decision : -1;
    int rc1 = r261_dispatch_point(model, risk, y_seq, T, w1->n_cells_step, w1->partitions_u, w1->partitions_v,
                                    w1->s, w1->delta, w1->delta, t1, w1->use_affine, w1->aff_step_mask, w1->aff_mode_mask,
                                    verifier_mode, prec, &cache, H1, &r1);
    out_rep->simplex_checks += r1.simplex_checks; out_rep->tail_checks += r1.tail_checks;
    out_rep->erfc_calls += r1.erfc_calls; out_rep->exp_calls += r1.exp_calls;
    if (rc1 != R252_OK || !r1.certified) {
        r252_reuse_cache_clear(&cache, K, A);
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
        out_rep->status = (rc1 != R252_OK) ? rc1 : R252_ERR_NOT_CERTIFIED;
        out_rep->failed_index = 0;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "2D witness 1 (s=%.8g, delta=%.8g) failed to certify", w1->s, w1->delta);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    int t2 = (w2->expected_decision >= 0 && w2->expected_decision < A) ? w2->expected_decision : -1;
    int rc2 = r261_dispatch_point(model, risk, y_seq, T, w2->n_cells_step, w2->partitions_u, w2->partitions_v,
                                    w2->s, w2->delta, w2->delta, t2, w2->use_affine, w2->aff_step_mask, w2->aff_mode_mask,
                                    verifier_mode, prec, &cache, H2, &r2);
    out_rep->simplex_checks += r2.simplex_checks; out_rep->tail_checks += r2.tail_checks;
    out_rep->erfc_calls += r2.erfc_calls; out_rep->exp_calls += r2.exp_calls;
    out_rep->cache_step_hits = cache.cache_step_hits;
    out_rep->cache_ep_hits = cache.cache_ep_hits;
    out_rep->aff_steps_evaluated = cache.aff_steps_evaluated;
    out_rep->noaff_steps_evaluated = cache.noaff_steps_evaluated;
    r252_reuse_cache_clear(&cache, K, A);
    if (rc2 != R252_OK || !r2.certified) {
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
        out_rep->status = (rc2 != R252_OK) ? rc2 : R252_ERR_NOT_CERTIFIED;
        out_rep->failed_index = 1;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "2D witness 2 (s=%.8g, delta=%.8g) failed to certify", w2->s, w2->delta);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    out_rep->dec_w1 = r1.decision;
    out_rep->dec_w2 = r2.decision;
    out_rep->n_segments_checked = 2;
    if (r1.decision == r2.decision) {
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
        out_rep->status = R252_ERR_NOT_CERTIFIED;
        snprintf(out_rep->reason, sizeof(out_rep->reason), "both 2D witnesses certify same decision %d", r1.decision);
        out_rep->verify_ms = v_now_ms() - t0;
        return out_rep->status;
    }

    double m1 = INFINITY, m2 = INFINITY;
    for (int b = 0; b < A; ++b) {
        if (b != r1.decision && r1.H_lo[r1.decision * R252_MAX_A + b] < m1) m1 = r1.H_lo[r1.decision * R252_MAX_A + b];
        if (b != r2.decision && r2.H_lo[r2.decision * R252_MAX_A + b] < m2) m2 = r2.H_lo[r2.decision * R252_MAX_A + b];
    }
    out_rep->worst_H_lo = (m1 < m2) ? m1 : m2;
    out_rep->worst_H_hi = (m1 > m2) ? m1 : m2;
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_clear(&H1[a][b]); miv_clear(&H2[a][b]); }
    out_rep->verified = 1;
    out_rep->status = R252_OK;
    snprintf(out_rep->reason, sizeof(out_rep->reason), "OK");
    out_rep->verify_ms = v_now_ms() - t0;
    return R252_OK;
}


typedef struct {
    int T;
    int K;
    int d_aux;
    const double *y_aux;
    const double *mu_aux;
    const double *r_aux;
} R267AuxSpec;

typedef struct {
    int enabled, invalid, T, K, d, has_fp;
    uint64_t fp;
    double y[R252_MAX_T * R266_MAX_AUX_D];
    double mu[R252_MAX_K * R266_MAX_AUX_D];
    double r[R252_MAX_K * R266_MAX_AUX_D];
} R267AuxSnap;

static int r267_aux_push(R267AuxSnap *snap, const R267AuxSpec *aux, const R252Model1D *model, const double *y_seq, int T) {
    snap->enabled = g_aux_enabled; snap->invalid = g_aux_invalid;
    snap->T = g_aux_T; snap->K = g_aux_K; snap->d = g_aux_d;
    snap->has_fp = g_aux_has_fp; snap->fp = g_aux_fp;
    if (snap->enabled) {
        memcpy(snap->y, g_aux_y, (size_t)snap->T * (size_t)snap->d * sizeof(double));
        memcpy(snap->mu, g_aux_mu, (size_t)snap->K * (size_t)snap->d * sizeof(double));
        memcpy(snap->r, g_aux_r, (size_t)snap->K * (size_t)snap->d * sizeof(double));
    }
    r267_clear_aux();
    if (!aux) return R252_OK;
    return r267_set_aux_bound(1, model, y_seq, aux->T, aux->K, aux->d_aux, aux->y_aux, aux->mu_aux, aux->r_aux);
    (void)T;
}

static void r267_aux_pop(const R267AuxSnap *snap) {
    r267_clear_aux();
    g_aux_enabled = snap->enabled; g_aux_invalid = snap->invalid;
    g_aux_T = snap->T; g_aux_K = snap->K; g_aux_d = snap->d;
    g_aux_has_fp = snap->has_fp; g_aux_fp = snap->fp;
    if (snap->enabled) {
        memcpy(g_aux_y, snap->y, (size_t)snap->T * (size_t)snap->d * sizeof(double));
        memcpy(g_aux_mu, snap->mu, (size_t)snap->K * (size_t)snap->d * sizeof(double));
        memcpy(g_aux_r, snap->r, (size_t)snap->K * (size_t)snap->d * sizeof(double));
    }
}

int r267_verify_point_dp_2d_aux(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_val, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask, int verifier_mode, int mpfr_prec,
    const R267AuxSpec *aux, R252DPResult *out_res
) {
    if (out_res) r267_zero_dp_err(out_res, R252_ERR_INVALID_INPUT);
    if (!model || !risk || !y_seq || !out_res) return R252_ERR_INVALID_INPUT;
    R267AuxSnap snap;
    int arc = r267_aux_push(&snap, aux, model, y_seq, T);
    int rc = (arc == R252_OK)
        ? r256_verify_point_dp_2d(model, risk, y_seq, T, n_cells_step, pu, pv, s_val, delta_a, delta_b, target_action, use_affine, aff_step_mask, aff_mode_mask, verifier_mode, mpfr_prec, out_res)
        : arc;
    r267_aux_pop(&snap);
    return rc;
}

int r267_verify_segment_taylor_2d_aux(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, double alpha_step,
    int target_action, int use_affine, uint64_t aff_step_mask, uint32_t aff_mode_mask,
    int verifier_mode, int mpfr_prec, const R267AuxSpec *aux, R252DPResult *out_res
) {
    if (out_res) r267_zero_dp_err(out_res, R252_ERR_INVALID_INPUT);
    if (!model || !risk || !y_seq || !out_res) return R252_ERR_INVALID_INPUT;
    R267AuxSnap snap;
    int arc = r267_aux_push(&snap, aux, model, y_seq, T);
    int rc = (arc == R252_OK)
        ? r256_verify_segment_taylor_2d(model, risk, y_seq, T, n_cells_step, pu, pv, s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine, aff_step_mask, aff_mode_mask, verifier_mode, mpfr_prec, out_res)
        : arc;
    r267_aux_pop(&snap);
    return rc;
}

int r267_verify_constant_certificate_2d_aux(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    double s_min, double s_max, double delta_min, double delta_max,
    int target_decision, const R256SegmentSpec2D *segments, int n_segments,
    int verifier_mode, int mpfr_prec, int enable_cross_seg_reuse,
    const R267AuxSpec *aux, R252VerifyReport *out_rep
) {
    if (out_rep) r267_zero_rep_err(out_rep, 1, R252_ERR_INVALID_INPUT, "invalid aux or certificate inputs");
    if (!model || !risk || !y_seq || !segments || !out_rep) return R252_ERR_INVALID_INPUT;
    R267AuxSnap snap;
    int arc = r267_aux_push(&snap, aux, model, y_seq, T);
    int rc = (arc == R252_OK)
        ? r256_verify_constant_certificate_2d(model, risk, y_seq, T, s_min, s_max, delta_min, delta_max, target_decision, segments, n_segments, verifier_mode, mpfr_prec, enable_cross_seg_reuse, out_rep)
        : arc;
    r267_aux_pop(&snap);
    return rc;
}

int r267_verify_witness_certificate_2d_aux(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    double s_min, double s_max, double delta_min, double delta_max,
    const R256WitnessSpec2D *w1, const R256WitnessSpec2D *w2,
    int verifier_mode, int mpfr_prec, const R267AuxSpec *aux, R252VerifyReport *out_rep
) {
    if (out_rep) r267_zero_rep_err(out_rep, 2, R252_ERR_INVALID_INPUT, "invalid aux or witness inputs");
    if (!model || !risk || !y_seq || !w1 || !w2 || !out_rep) return R252_ERR_INVALID_INPUT;
    R267AuxSnap snap;
    int arc = r267_aux_push(&snap, aux, model, y_seq, T);
    int rc = (arc == R252_OK)
        ? r256_verify_witness_certificate_2d(model, risk, y_seq, T, s_min, s_max, delta_min, delta_max, w1, w2, verifier_mode, mpfr_prec, out_rep)
        : arc;
    r267_aux_pop(&snap);
    return rc;
}
