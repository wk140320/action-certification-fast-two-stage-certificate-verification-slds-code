#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
/* ============================================================================
 * R262 Clean-Room Multi-Dimensional SLDS Verifier (2D Full-Coupled + RB High-Dim)
 * ============================================================================
 * Implements BOTH:
 *   - Mode 1 (R262_MODE_MPFR128): Independent arbitrary-precision MPFR-128 reference
 *   - Mode 3 (R262_MODE_M1_DIRF64): Zero-libm Hardware FE_UPWARD Directed-Rounding
 *             Kernel + MPFR-256 dyadic Knot-Taylor exp/Q tables + exact ldexp
 *             power-of-2 DP scaling + seamless automatic fallback to MPFR-128.
 * ============================================================================ */

#include "multidimensional_verifier.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1000.0 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

typedef struct { int idx; double val; } KnapItem;
static void sort_items(KnapItem *arr, int n) {
    for (int i = 1; i < n; ++i) {
        KnapItem key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j].val > key.val) { arr[j + 1] = arr[j]; --j; }
        arr[j + 1] = key;
    }
}

/* ============================================================================
 * Part 1: Hardware FE_UPWARD Interval Type (Fiv) & MPFR-256 Certified Tables
 * ============================================================================ */
typedef struct { double nl; double hi; } Fiv;

static inline Fiv fiv_pt(double v) { Fiv z = {-v, v}; return z; }
static inline Fiv fiv_make(double lo, double hi) { Fiv z = {-lo, hi}; return z; }
static inline int fiv_ok(Fiv a) {
    return isfinite(a.nl) && isfinite(a.hi) && ((-a.nl) <= a.hi) && (fabs(a.nl) < 1e290) && (fabs(a.hi) < 1e290);
}
static inline Fiv fiv_neg(Fiv a) { Fiv z = {a.hi, a.nl}; return z; }
static inline Fiv fiv_add(Fiv a, Fiv b) { Fiv z = {a.nl + b.nl, a.hi + b.hi}; return z; }
static inline Fiv fiv_sub(Fiv a, Fiv b) { Fiv z = {a.nl + b.hi, a.hi + b.nl}; return z; }
static inline Fiv fiv_mul_d(Fiv a, double c) {
    if (!isfinite(a.nl) || !isfinite(a.hi) || !isfinite(c)) { Fiv z = {NAN, NAN}; return z; }
    if (c == 0.0) return fiv_pt(0.0);
    if (c > 0.0) { Fiv z = {a.nl * c, a.hi * c}; return z; }
    double nc = -c; Fiv z = {a.hi * nc, a.nl * nc}; return z;
}
static inline double fiv_max_nan(double x, double y) {
    if (isnan(x) || isnan(y)) return NAN;
    return (x > y) ? x : y;
}
static inline double fiv_ldexp_exact(double v, int shift, int *ok) {
    if (!isfinite(v)) { *ok = 0; return NAN; }
    if (v == 0.0 || shift == 0) return v;
    int e = 0; frexp(v, &e);
    int new_e = e + shift;
    if ((shift < 0 && new_e < -1000) || (shift > 0 && new_e > 980)) { *ok = 0; return NAN; }
    return ldexp(v, shift);
}
static inline Fiv fiv_mul(Fiv a, Fiv b) {
    if (!isfinite(a.nl) || !isfinite(a.hi) || !isfinite(b.nl) || !isfinite(b.hi)) { Fiv z = {NAN, NAN}; return z; }
    if ((a.nl == 0.0 && a.hi == 0.0) || (b.nl == 0.0 && b.hi == 0.0)) return fiv_pt(0.0);
    if (a.nl <= 0.0 && b.nl <= 0.0) {
        Fiv z = {a.nl * (-b.nl), a.hi * b.hi}; return z;
    }
    double alo = -a.nl, ahi = a.hi, blo = -b.nl, bhi = b.hi;
    double hi = fiv_max_nan(fiv_max_nan(alo * blo, alo * bhi), fiv_max_nan(ahi * blo, ahi * bhi));
    double nl = fiv_max_nan(fiv_max_nan(a.nl * blo, a.nl * bhi), fiv_max_nan((-ahi) * blo, (-ahi) * bhi));
    Fiv z = {nl, hi}; return z;
}
static inline Fiv fiv_sqr(Fiv a) {
    if (!isfinite(a.nl) || !isfinite(a.hi)) { Fiv z = {NAN, NAN}; return z; }
    Fiv z;
    if (a.nl <= 0.0) { z.nl = a.nl * (-a.nl); z.hi = a.hi * a.hi; }
    else if (a.hi <= 0.0) { z.nl = a.hi * (-a.hi); z.hi = a.nl * a.nl; }
    else { z.nl = 0.0; double m1 = a.nl * a.nl, m2 = a.hi * a.hi; z.hi = fiv_max_nan(m1, m2); }
    return z;
}
static inline int fiv_div(Fiv *out, Fiv a, Fiv b) {
    if (b.nl < 0.0) {
        double blo = -b.nl, bhi = b.hi;
        if (!(blo > 1e-280 && isfinite(bhi))) return R262_NEED_MPFR_FALLBACK;
        if (a.nl <= 0.0) {
            out->nl = a.nl / bhi; out->hi = a.hi / blo;
            return fiv_ok(*out) ? R262_OK : R262_NEED_MPFR_FALLBACK;
        }
        Fiv inv = {(-1.0) / bhi, 1.0 / blo};
        *out = fiv_mul(a, inv);
        return fiv_ok(*out) ? R262_OK : R262_NEED_MPFR_FALLBACK;
    } else if (b.hi < 0.0) {
        return fiv_div(out, fiv_neg(a), fiv_neg(b));
    }
    return R262_NEED_MPFR_FALLBACK;
}
static inline int fiv_sqrt(Fiv *out, Fiv a) {
    if (!isfinite(a.nl) || !isfinite(a.hi) || a.nl > 0.0) return R262_NEED_MPFR_FALLBACK;
    double alo = -a.nl, sh = sqrt(a.hi), sl = 0.0;
    if (alo > 0.0) { double su = sqrt(alo); sl = nextafter(su, 0.0); if (sl < 0.0) sl = 0.0; }
    out->nl = -sl; out->hi = sh;
    return fiv_ok(*out) ? R262_OK : R262_NEED_MPFR_FALLBACK;
}

/* MPFR interval helper */
typedef struct { mpfr_t lo; mpfr_t hi; } Miv;
static void miv_init(Miv *x, mpfr_prec_t p) { mpfr_init2(x->lo, p); mpfr_init2(x->hi, p); mpfr_set_zero(x->lo, 1); mpfr_set_zero(x->hi, 1); }
static void miv_clear(Miv *x) { mpfr_clear(x->lo); mpfr_clear(x->hi); }
static void miv_set(Miv *d, const Miv *s) { mpfr_set(d->lo, s->lo, MPFR_RNDD); mpfr_set(d->hi, s->hi, MPFR_RNDU); }
static void miv_set_d(Miv *d, double lo, double hi) { mpfr_set_d(d->lo, lo, MPFR_RNDD); mpfr_set_d(d->hi, hi, MPFR_RNDU); }
static void miv_pt(Miv *d, double v) { miv_set_d(d, v, v); }
static void miv_neg(Miv *z, const Miv *a, mpfr_prec_t p) {
    mpfr_t t; mpfr_init2(t, p); mpfr_neg(t, a->hi, MPFR_RNDD); mpfr_neg(z->hi, a->lo, MPFR_RNDU); mpfr_set(z->lo, t, MPFR_RNDD); mpfr_clear(t);
}
static void miv_add(Miv *z, const Miv *a, const Miv *b) { mpfr_add(z->lo, a->lo, b->lo, MPFR_RNDD); mpfr_add(z->hi, a->hi, b->hi, MPFR_RNDU); }
static void miv_sub(Miv *z, const Miv *a, const Miv *b) { mpfr_sub(z->lo, a->lo, b->hi, MPFR_RNDD); mpfr_sub(z->hi, a->hi, b->lo, MPFR_RNDU); }
static void miv_mul(Miv *z, const Miv *a, const Miv *b, mpfr_prec_t p) {
    if (mpfr_nan_p(a->lo) || mpfr_nan_p(a->hi) || mpfr_nan_p(b->lo) || mpfr_nan_p(b->hi)) {
        mpfr_set_nan(z->lo); mpfr_set_nan(z->hi); return;
    }
    if ((mpfr_zero_p(a->lo) && mpfr_zero_p(a->hi)) || (mpfr_zero_p(b->lo) && mpfr_zero_p(b->hi))) {
        miv_pt(z, 0.0); return;
    }
    mpfr_t p1, p2, p3, p4, mn, mx;
    mpfr_inits2(p, p1, p2, p3, p4, mn, mx, (mpfr_ptr)0);
    mpfr_mul(p1, a->lo, b->lo, MPFR_RNDD); mpfr_mul(p2, a->lo, b->hi, MPFR_RNDD);
    mpfr_mul(p3, a->hi, b->lo, MPFR_RNDD); mpfr_mul(p4, a->hi, b->hi, MPFR_RNDD);
    if (mpfr_nan_p(p1) || mpfr_nan_p(p2) || mpfr_nan_p(p3) || mpfr_nan_p(p4)) {
        mpfr_set_nan(z->lo); mpfr_set_nan(z->hi);
        mpfr_clears(p1, p2, p3, p4, mn, mx, (mpfr_ptr)0);
        return;
    }
    mpfr_min(mn, p1, p2, MPFR_RNDD); mpfr_min(mn, mn, p3, MPFR_RNDD); mpfr_min(mn, mn, p4, MPFR_RNDD);
    mpfr_mul(p1, a->lo, b->lo, MPFR_RNDU); mpfr_mul(p2, a->lo, b->hi, MPFR_RNDU);
    mpfr_mul(p3, a->hi, b->lo, MPFR_RNDU); mpfr_mul(p4, a->hi, b->hi, MPFR_RNDU);
    if (mpfr_nan_p(p1) || mpfr_nan_p(p2) || mpfr_nan_p(p3) || mpfr_nan_p(p4)) {
        mpfr_set_nan(z->lo); mpfr_set_nan(z->hi);
        mpfr_clears(p1, p2, p3, p4, mn, mx, (mpfr_ptr)0);
        return;
    }
    mpfr_max(mx, p1, p2, MPFR_RNDU); mpfr_max(mx, mx, p3, MPFR_RNDU); mpfr_max(mx, mx, p4, MPFR_RNDU);
    mpfr_set(z->lo, mn, MPFR_RNDD); mpfr_set(z->hi, mx, MPFR_RNDU);
    mpfr_clears(p1, p2, p3, p4, mn, mx, (mpfr_ptr)0);
}
static void miv_sqr(Miv *z, const Miv *a, mpfr_prec_t p) {
    mpfr_t l2, h2; mpfr_inits2(p, l2, h2, (mpfr_ptr)0);
    if (mpfr_sgn(a->lo) >= 0) { mpfr_sqr(z->lo, a->lo, MPFR_RNDD); mpfr_sqr(z->hi, a->hi, MPFR_RNDU); }
    else if (mpfr_sgn(a->hi) <= 0) { mpfr_sqr(l2, a->hi, MPFR_RNDD); mpfr_sqr(h2, a->lo, MPFR_RNDU); mpfr_set(z->lo, l2, MPFR_RNDD); mpfr_set(z->hi, h2, MPFR_RNDU); }
    else { mpfr_sqr(l2, a->lo, MPFR_RNDU); mpfr_sqr(h2, a->hi, MPFR_RNDU); mpfr_set_zero(z->lo, 1); mpfr_max(z->hi, l2, h2, MPFR_RNDU); }
    mpfr_clears(l2, h2, (mpfr_ptr)0);
}
static int miv_div(Miv *z, const Miv *a, const Miv *b, mpfr_prec_t p) {
    if (mpfr_nan_p(a->lo) || mpfr_nan_p(a->hi) || mpfr_nan_p(b->lo) || mpfr_nan_p(b->hi)) return R262_ERR_INVALID_INPUT;
    if (mpfr_sgn(b->lo) <= 0 && mpfr_sgn(b->hi) >= 0) return R262_ERR_INVALID_INPUT;
    Miv inv; miv_init(&inv, p);
    mpfr_t one; mpfr_init2(one, p); mpfr_set_ui(one, 1, MPFR_RNDN);
    mpfr_div(inv.lo, one, b->hi, MPFR_RNDD); mpfr_div(inv.hi, one, b->lo, MPFR_RNDU);
    miv_mul(z, a, &inv, p);
    mpfr_clear(one); miv_clear(&inv);
    return R262_OK;
}
static int miv_sqrt(Miv *z, const Miv *a) {
    if (mpfr_nan_p(a->lo) || mpfr_nan_p(a->hi) || mpfr_sgn(a->lo) < 0) return R262_ERR_INVALID_INPUT;
    mpfr_sqrt(z->lo, a->lo, MPFR_RNDD); mpfr_sqrt(z->hi, a->hi, MPFR_RNDU);
    return R262_OK;
}
static void miv_exp(Miv *z, const Miv *a) { mpfr_exp(z->lo, a->lo, MPFR_RNDD); mpfr_exp(z->hi, a->hi, MPFR_RNDU); }

/* ============================================================================
 * Certified MPFR-256 Dyadic Tables (Zero libm trust for exp & Q)
 * ============================================================================ */
#define R262_EXP_MIN (-700)
#define R262_EXP_MAX (700)
#define R262_EXP_LEN (R262_EXP_MAX - R262_EXP_MIN + 1)
#define R262_FRAC_N 256
#define R262_Q_INV_STEP 256
#define R262_Q_MAX (7 * R262_Q_INV_STEP)

typedef struct {
    int initialized;
    int fenv_ok;
    Fiv exp_int[R262_EXP_LEN];
    Fiv exp_frac[R262_FRAC_N + 1];
    Fiv inv2, inv6, inv24;
    double exp_r5_hi, exp_m700_hi, q_gt_28_hi, q_ge_105_hi, exp_m90_hi;
    Fiv inv_s2p, two_pi;
    Fiv q0[R262_Q_MAX + 1], c1[R262_Q_MAX + 1], c2[R262_Q_MAX + 1], c3[R262_Q_MAX + 1], c4[R262_Q_MAX + 1];
    double r5[R262_Q_MAX + 1];
    Miv m_two_pi, m_inv_sq2;
} R262Tables;

static R262Tables g_tab = {0};

__attribute__((noinline))
static int fenv_selftest_inner(void) {
    volatile double a = 1.0, b = 1e-20, c = 3.0;
    double up1 = a + b, dn1 = -((-a) + (-b));
    if (!(up1 > 1.0 && dn1 == 1.0)) return 0;
    double i3h = a / c, i3l = -((-a) / c);
    if (!(i3l < i3h && i3l * 3.0 <= 1.0 && i3h * 3.0 >= 1.0)) return 0;
    double s2h = sqrt(2.0), s2l = nextafter(s2h, 0.0);
    if (!(s2h * s2h >= 2.0 && s2l < s2h)) return 0;
    return 1;
}

int r262_fenv_selftest(void) {
    int saved = fegetround();
    int ok = 0;
    if (fesetround(FE_UPWARD) == 0) { ok = fenv_selftest_inner(); fesetround(saved); }
    return ok;
}

void r262_warmup_tables(void) {
    if (g_tab.initialized) return;
    g_tab.fenv_ok = r262_fenv_selftest();

    const mpfr_prec_t P = 256;
    mpfr_t x, y, t1, t2;
    mpfr_inits2(P, x, y, t1, t2, (mpfr_ptr)0);

    for (int m = R262_EXP_MIN; m <= R262_EXP_MAX; ++m) {
        mpfr_set_si(x, m, MPFR_RNDN);
        mpfr_exp(y, x, MPFR_RNDD); double lo = mpfr_get_d(y, MPFR_RNDD);
        mpfr_exp(y, x, MPFR_RNDU); double hi = mpfr_get_d(y, MPFR_RNDU);
        g_tab.exp_int[m - R262_EXP_MIN] = fiv_make(lo, hi);
    }
    mpfr_set_si(x, -700, MPFR_RNDN); mpfr_exp(y, x, MPFR_RNDU); g_tab.exp_m700_hi = mpfr_get_d(y, MPFR_RNDU);
    mpfr_set_si(x, -90, MPFR_RNDN);  mpfr_exp(y, x, MPFR_RNDU); g_tab.exp_m90_hi  = mpfr_get_d(y, MPFR_RNDU);

    for (int j = 0; j <= R262_FRAC_N; ++j) {
        mpfr_set_d(x, (double)j / (double)R262_FRAC_N, MPFR_RNDN);
        mpfr_exp(y, x, MPFR_RNDD); double lo = mpfr_get_d(y, MPFR_RNDD);
        mpfr_exp(y, x, MPFR_RNDU); double hi = mpfr_get_d(y, MPFR_RNDU);
        g_tab.exp_frac[j] = fiv_make(lo, hi);
    }
    g_tab.inv2 = fiv_pt(0.5);
    mpfr_set_ui(x, 1, MPFR_RNDN);
    mpfr_div_ui(y, x, 6, MPFR_RNDD); double i6l = mpfr_get_d(y, MPFR_RNDD);
    mpfr_div_ui(y, x, 6, MPFR_RNDU); double i6h = mpfr_get_d(y, MPFR_RNDU);
    g_tab.inv6 = fiv_make(i6l, i6h);
    mpfr_div_ui(y, x, 24, MPFR_RNDD); double i24l = mpfr_get_d(y, MPFR_RNDD);
    mpfr_div_ui(y, x, 24, MPFR_RNDU); double i24h = mpfr_get_d(y, MPFR_RNDU);
    g_tab.inv24 = fiv_make(i24l, i24h);

    mpfr_set_d(x, 2049.0 / 1048576.0, MPFR_RNDU);
    mpfr_exp(y, x, MPFR_RNDU); mpfr_pow_ui(t1, x, 5, MPFR_RNDU);
    mpfr_mul(y, y, t1, MPFR_RNDU); mpfr_div_ui(y, y, 120, MPFR_RNDU);
    g_tab.exp_r5_hi = mpfr_get_d(y, MPFR_RNDU);

    /* pi, 2*pi, 1/sqrt(2*pi), 1/sqrt(2) */
    Miv pi_h, two_pi_h, s2p_h, inv_s2p_h, sq2_h, inv_sq2_h, one_h;
    miv_init(&pi_h, P); miv_init(&two_pi_h, P); miv_init(&s2p_h, P);
    miv_init(&inv_s2p_h, P); miv_init(&sq2_h, P); miv_init(&inv_sq2_h, P); miv_init(&one_h, P);
    miv_pt(&one_h, 1.0);
    mpfr_const_pi(pi_h.lo, MPFR_RNDD); mpfr_const_pi(pi_h.hi, MPFR_RNDU);
    mpfr_mul_ui(two_pi_h.lo, pi_h.lo, 2, MPFR_RNDD); mpfr_mul_ui(two_pi_h.hi, pi_h.hi, 2, MPFR_RNDU);
    miv_sqrt(&s2p_h, &two_pi_h); miv_div(&inv_s2p_h, &one_h, &s2p_h, P);
    Miv two_h; miv_init(&two_h, P); miv_pt(&two_h, 2.0);
    miv_sqrt(&sq2_h, &two_h); miv_div(&inv_sq2_h, &one_h, &sq2_h, P);

    g_tab.two_pi  = fiv_make(mpfr_get_d(two_pi_h.lo, MPFR_RNDD), mpfr_get_d(two_pi_h.hi, MPFR_RNDU));
    g_tab.inv_s2p = fiv_make(mpfr_get_d(inv_s2p_h.lo, MPFR_RNDD), mpfr_get_d(inv_s2p_h.hi, MPFR_RNDU));
    miv_init(&g_tab.m_two_pi, 128);  miv_set(&g_tab.m_two_pi, &two_pi_h);
    miv_init(&g_tab.m_inv_sq2, 128); miv_set(&g_tab.m_inv_sq2, &inv_sq2_h);

    /* Q(28) and Q(10.5) upper bounds */
    mpfr_set_d(t1, -392.0, MPFR_RNDU); mpfr_exp(t2, t1, MPFR_RNDU);
    mpfr_mul(t2, inv_s2p_h.hi, t2, MPFR_RNDU); mpfr_div_ui(t2, t2, 28, MPFR_RNDU);
    g_tab.q_gt_28_hi = mpfr_get_d(t2, MPFR_RNDU);

    mpfr_set_d(t1, 10.5, MPFR_RNDD); mpfr_mul(t1, t1, inv_sq2_h.lo, MPFR_RNDD);
    mpfr_erfc(y, t1, MPFR_RNDU); mpfr_div_2ui(y, y, 1, MPFR_RNDU);
    g_tab.q_ge_105_hi = mpfr_get_d(y, MPFR_RNDU);

    /* Q-knot Taylor table on [0, 7] with step 1/256 */
    Miv hs_h, hs5_120; miv_init(&hs_h, P); miv_init(&hs5_120, P);
    miv_pt(&hs_h, 1.0 / (2.0 * (double)R262_Q_INV_STEP));
    mpfr_pow_ui(hs5_120.lo, hs_h.lo, 5, MPFR_RNDD); mpfr_div_ui(hs5_120.lo, hs5_120.lo, 120, MPFR_RNDD);
    mpfr_pow_ui(hs5_120.hi, hs_h.hi, 5, MPFR_RNDU); mpfr_div_ui(hs5_120.hi, hs5_120.hi, 120, MPFR_RNDU);

    Miv xk, xk2, xk3, nh, ex, phi, qk, zarg, omx2, x3_3x, c1h, c2h, c3h, c4h;
    miv_init(&xk, P); miv_init(&xk2, P); miv_init(&xk3, P); miv_init(&nh, P); miv_init(&ex, P);
    miv_init(&phi, P); miv_init(&qk, P); miv_init(&zarg, P); miv_init(&omx2, P); miv_init(&x3_3x, P);
    miv_init(&c1h, P); miv_init(&c2h, P); miv_init(&c3h, P); miv_init(&c4h, P);
    for (int k = 0; k <= R262_Q_MAX; ++k) {
        double xd = (double)k / (double)R262_Q_INV_STEP;
        miv_pt(&xk, xd); miv_sqr(&xk2, &xk, P); miv_mul(&xk3, &xk2, &xk, P);
        mpfr_mul_d(nh.lo, xk2.hi, -0.5, MPFR_RNDD); mpfr_mul_d(nh.hi, xk2.lo, -0.5, MPFR_RNDU);
        miv_exp(&ex, &nh); miv_mul(&phi, &inv_s2p_h, &ex, P);
        miv_mul(&zarg, &xk, &inv_sq2_h, P);
        mpfr_erfc(qk.lo, zarg.hi, MPFR_RNDD); mpfr_div_2ui(qk.lo, qk.lo, 1, MPFR_RNDD);
        mpfr_erfc(qk.hi, zarg.lo, MPFR_RNDU); mpfr_div_2ui(qk.hi, qk.hi, 1, MPFR_RNDU);
        miv_neg(&c1h, &phi, P);
        miv_mul(&c2h, &xk, &phi, P); mpfr_div_2ui(c2h.lo, c2h.lo, 1, MPFR_RNDD); mpfr_div_2ui(c2h.hi, c2h.hi, 1, MPFR_RNDU);
        miv_sub(&omx2, &one_h, &xk2); miv_mul(&c3h, &omx2, &phi, P);
        mpfr_div_ui(c3h.lo, c3h.lo, 6, MPFR_RNDD); mpfr_div_ui(c3h.hi, c3h.hi, 6, MPFR_RNDU);
        mpfr_mul_ui(t1, xk.lo, 3, MPFR_RNDD); mpfr_mul_ui(t2, xk.hi, 3, MPFR_RNDU);
        mpfr_sub(x3_3x.lo, xk3.lo, t2, MPFR_RNDD); mpfr_sub(x3_3x.hi, xk3.hi, t1, MPFR_RNDU);
        miv_mul(&c4h, &x3_3x, &phi, P);
        mpfr_div_ui(c4h.lo, c4h.lo, 24, MPFR_RNDD); mpfr_div_ui(c4h.hi, c4h.hi, 24, MPFR_RNDU);

        double xmin = (xd - 1.0 / (2.0 * (double)R262_Q_INV_STEP)); if (xmin < 0.0) xmin = 0.0;
        double xmax = xd + 1.0 / (2.0 * (double)R262_Q_INV_STEP);
        mpfr_set_d(x, xmax, MPFR_RNDU);
        mpfr_pow_ui(t1, x, 4, MPFR_RNDU); mpfr_sqr(t2, x, MPFR_RNDU); mpfr_mul_ui(t2, t2, 6, MPFR_RNDU);
        mpfr_add(t1, t1, t2, MPFR_RNDU); mpfr_add_ui(t1, t1, 3, MPFR_RNDU); /* |H4(x)| <= x^4 + 6x^2 + 3 */
        mpfr_set_d(y, xmin, MPFR_RNDD); mpfr_sqr(y, y, MPFR_RNDD); mpfr_mul_d(y, y, -0.5, MPFR_RNDU);
        mpfr_exp(y, y, MPFR_RNDU); mpfr_mul(y, y, inv_s2p_h.hi, MPFR_RNDU);
        mpfr_mul(y, y, t1, MPFR_RNDU); mpfr_mul(y, y, hs5_120.hi, MPFR_RNDU);

        g_tab.q0[k] = fiv_make(mpfr_get_d(qk.lo, MPFR_RNDD),  mpfr_get_d(qk.hi, MPFR_RNDU));
        g_tab.c1[k] = fiv_make(mpfr_get_d(c1h.lo, MPFR_RNDD), mpfr_get_d(c1h.hi, MPFR_RNDU));
        g_tab.c2[k] = fiv_make(mpfr_get_d(c2h.lo, MPFR_RNDD), mpfr_get_d(c2h.hi, MPFR_RNDU));
        g_tab.c3[k] = fiv_make(mpfr_get_d(c3h.lo, MPFR_RNDD), mpfr_get_d(c3h.hi, MPFR_RNDU));
        g_tab.c4[k] = fiv_make(mpfr_get_d(c4h.lo, MPFR_RNDD), mpfr_get_d(c4h.hi, MPFR_RNDU));
        g_tab.r5[k] = mpfr_get_d(y, MPFR_RNDU);
    }

    miv_clear(&pi_h); miv_clear(&two_pi_h); miv_clear(&s2p_h); miv_clear(&inv_s2p_h);
    miv_clear(&sq2_h); miv_clear(&inv_sq2_h); miv_clear(&one_h); miv_clear(&two_h);
    miv_clear(&hs_h); miv_clear(&hs5_120); miv_clear(&xk); miv_clear(&xk2); miv_clear(&xk3);
    miv_clear(&nh); miv_clear(&ex); miv_clear(&phi); miv_clear(&qk); miv_clear(&zarg);
    miv_clear(&omx2); miv_clear(&x3_3x); miv_clear(&c1h); miv_clear(&c2h); miv_clear(&c3h); miv_clear(&c4h);
    mpfr_clears(x, y, t1, t2, (mpfr_ptr)0);
    g_tab.initialized = 1;
}

/* ============================================================================
 * Part 2: Fiv Special Functions (Zero libm) & 1D Slab/Knapsack Building Blocks
 * ============================================================================ */
static inline int fiv_exp_pt(Fiv *out, double x) {
    if (!isfinite(x)) { if (x < 0.0) { *out = fiv_pt(0.0); return R262_OK; } return R262_NEED_MPFR_FALLBACK; }
    if (x < -700.0) { out->nl = 0.0; out->hi = g_tab.exp_m700_hi; return R262_OK; }
    if (x > 650.0) return R262_NEED_MPFR_FALLBACK;
    int m = 0, j = 0;
    Fiv h;
    if (fabs(x) <= 1.0 / 512.0) { h = fiv_pt(x); }
    else {
        double mf = floor(x); m = (int)mf;
        if (m < R262_EXP_MIN || m > R262_EXP_MAX) return R262_NEED_MPFR_FALLBACK;
        Fiv f_iv = fiv_sub(fiv_pt(x), fiv_pt(mf));
        double fm = 0.5 * ((-f_iv.nl) + f_iv.hi);
        j = (int)(fm * (double)R262_FRAC_N + 0.5);
        if (j < 0) j = 0; if (j > R262_FRAC_N) j = R262_FRAC_N;
        h = fiv_sub(f_iv, fiv_pt((double)j / (double)R262_FRAC_N));
    }
    if (h.nl > (2049.0 / 1048576.0) || h.hi > (2049.0 / 1048576.0)) return R262_NEED_MPFR_FALLBACK;
    Fiv h2 = fiv_sqr(h), h3 = fiv_mul(h2, h), h4 = fiv_sqr(h2);
    Fiv poly = fiv_add(fiv_add(fiv_pt(1.0), h), fiv_add(fiv_mul(g_tab.inv2, h2), fiv_add(fiv_mul(g_tab.inv6, h3), fiv_mul(g_tab.inv24, h4))));
    poly.nl += g_tab.exp_r5_hi; poly.hi += g_tab.exp_r5_hi;
    if (poly.nl > 0.0) poly.nl = 0.0;
    *out = fiv_mul(fiv_mul(g_tab.exp_int[m - R262_EXP_MIN], g_tab.exp_frac[j]), poly);
    if (out->nl > 0.0) out->nl = 0.0;
    return fiv_ok(*out) ? R262_OK : R262_NEED_MPFR_FALLBACK;
}
static inline int fiv_exp(Fiv *out, Fiv x) {
    Fiv el, eh;
    int rc = fiv_exp_pt(&el, -x.nl); if (rc != R262_OK) return rc;
    if (-x.nl == x.hi) { *out = el; return R262_OK; }
    rc = fiv_exp_pt(&eh, x.hi); if (rc != R262_OK) return rc;
    out->nl = el.nl; out->hi = eh.hi;
    if ((-out->nl) > out->hi) out->hi = -out->nl;
    return fiv_ok(*out) ? R262_OK : R262_NEED_MPFR_FALLBACK;
}
static int fiv_q_pos_pt(Fiv *out, double x) {
    if (isnan(x) || x < 0.0) return R262_NEED_MPFR_FALLBACK;
    if (x == 0.0) { *out = fiv_pt(0.5); return R262_OK; }
    if (!isfinite(x)) { *out = fiv_pt(0.0); return R262_OK; }
    if (x >= 28.0) { out->nl = 0.0; out->hi = g_tab.q_gt_28_hi; return R262_OK; }
    if (x > 7.0) {
        Fiv xiv = fiv_pt(x), x2 = fiv_sqr(xiv), ex;
        int rc = fiv_exp(&ex, fiv_mul_d(x2, -0.5)); if (rc != R262_OK) return rc;
        Fiv phi = fiv_mul(g_tab.inv_s2p, ex);
        if (x > 16.0) {
            Fiv rl, qh;
            rc = fiv_div(&rl, xiv, fiv_add(x2, fiv_pt(1.0))); if (rc != R262_OK) return rc;
            rc = fiv_div(&qh, phi, xiv); if (rc != R262_OK) return rc;
            Fiv px = fiv_mul(phi, rl);
            out->nl = (px.nl > 0.0) ? 0.0 : px.nl;
            out->hi = (qh.hi < 0.5) ? qh.hi : 0.5;
            if ((-out->nl) > out->hi) out->hi = -out->nl;
            return R262_OK;
        }
        const int M_CF = (x > 10.5) ? 8 : 14;
        Fiv cf = {0.0, ((double)M_CF) / x};
        for (int m = M_CF - 1; m >= 1; --m) {
            rc = fiv_div(&cf, fiv_pt((double)m), fiv_add(xiv, cf)); if (rc != R262_OK) return rc;
        }
        Fiv riv; rc = fiv_div(&riv, fiv_pt(1.0), fiv_add(xiv, cf)); if (rc != R262_OK) return rc;
        *out = fiv_mul(phi, riv);
        if (out->nl > 0.0) out->nl = 0.0; if (out->hi > 0.5) out->hi = 0.5;
        if ((-out->nl) > out->hi) out->hi = -out->nl;
        return R262_OK;
    }
    int k = (int)(x * (double)R262_Q_INV_STEP + 0.5);
    if (k < 0) k = 0; if (k > R262_Q_MAX) k = R262_Q_MAX;
    double hs = 1.0 / (2.0 * (double)R262_Q_INV_STEP);
    while (k < R262_Q_MAX && x > (double)k / (double)R262_Q_INV_STEP + hs) ++k;
    while (k > 0 && x < (double)k / (double)R262_Q_INV_STEP - hs) --k;
    Fiv h = fiv_sub(fiv_pt(x), fiv_pt((double)k / (double)R262_Q_INV_STEP));
    Fiv h2 = fiv_sqr(h), h3 = fiv_mul(h2, h), h4 = fiv_sqr(h2);
    Fiv poly = g_tab.q0[k];
    poly = fiv_add(poly, fiv_mul(g_tab.c1[k], h));
    poly = fiv_add(poly, fiv_mul(g_tab.c2[k], h2));
    poly = fiv_add(poly, fiv_mul(g_tab.c3[k], h3));
    poly = fiv_add(poly, fiv_mul(g_tab.c4[k], h4));
    poly.nl += g_tab.r5[k]; poly.hi += g_tab.r5[k];
    if (poly.nl > 0.0) poly.nl = 0.0; if (poly.hi > 0.5) poly.hi = 0.5;
    if ((-poly.nl) > poly.hi) poly.hi = -poly.nl;
    *out = poly;
    return R262_OK;
}
static inline int fiv_q_pos_iv(Fiv *out, Fiv x) {
    Fiv qh, ql;
    int rc = fiv_q_pos_pt(&qh, x.hi); if (rc != R262_OK) return rc;
    if (-x.nl == x.hi) { *out = qh; return R262_OK; }
    rc = fiv_q_pos_pt(&ql, -x.nl); if (rc != R262_OK) return rc;
    out->nl = qh.nl; out->hi = ql.hi;
    if ((-out->nl) > out->hi) out->hi = -out->nl;
    return R262_OK;
}
static inline int fiv_norm_cdf_pt(Fiv *out, double z) {
    if (isnan(z)) return R262_NEED_MPFR_FALLBACK;
    if (!isfinite(z)) { *out = fiv_pt((z > 0.0) ? 1.0 : 0.0); return R262_OK; }
    if (z >= 0.0) {
        Fiv qp; int rc = fiv_q_pos_pt(&qp, z); if (rc != R262_OK) return rc;
        *out = fiv_sub(fiv_pt(1.0), qp);
        if (out->nl > 0.0) out->nl = 0.0; if (out->hi > 1.0) out->hi = 1.0;
        if ((-out->nl) > out->hi) out->hi = -out->nl;
        return R262_OK;
    }
    return fiv_q_pos_pt(out, -z);
}
static inline int fiv_norm_cdf_iv(Fiv *out, Fiv z) {
    Fiv cl, ch;
    int rc = fiv_norm_cdf_pt(&cl, -z.nl); if (rc != R262_OK) return rc;
    if (-z.nl == z.hi) { *out = cl; return R262_OK; }
    rc = fiv_norm_cdf_pt(&ch, z.hi); if (rc != R262_OK) return rc;
    out->nl = cl.nl; out->hi = ch.hi;
    if ((-out->nl) > out->hi) out->hi = -out->nl;
    return R262_OK;
}
static int fiv_norm_slab(Fiv *out, double u_d, int u_inf, double v_d, int v_inf, Fiv mu, Fiv inv_sig, double sig_lo) {
    if (u_inf && v_inf) { *out = fiv_pt(1.0); return R262_OK; }
    if (isnan(mu.nl) || isnan(mu.hi) || isnan(inv_sig.nl) || isnan(inv_sig.hi) || !isfinite(sig_lo) || sig_lo <= 0.0) return R262_NEED_MPFR_FALLBACK;
    int lf = isfinite(mu.nl), hf = isfinite(mu.hi);
    if (v_inf) {
        if (!lf && !hf) { *out = fiv_make(0.0, 1.0); return R262_OK; }
        if (!hf) { int rc = fiv_norm_slab(out, u_d, 0, v_d, 1, fiv_pt(-mu.nl), inv_sig, sig_lo); if (rc == R262_OK) out->hi = 1.0; return rc; }
        if (!lf) { int rc = fiv_norm_slab(out, u_d, 0, v_d, 1, fiv_pt(mu.hi), inv_sig, sig_lo); if (rc == R262_OK) out->nl = 0.0; return rc; }
        Fiv z = fiv_mul(fiv_sub(fiv_pt(u_d), mu), inv_sig);
        if ((-z.nl) >= 0.0) return fiv_q_pos_iv(out, z);
        Fiv c; int rc = fiv_norm_cdf_iv(&c, z); if (rc != R262_OK) return rc;
        *out = fiv_sub(fiv_pt(1.0), c);
        if (out->nl > 0.0) out->nl = 0.0; if (out->hi > 1.0) out->hi = 1.0;
        if ((-out->nl) > out->hi) out->hi = -out->nl;
        return R262_OK;
    }
    if (u_inf) {
        if (!lf && !hf) { *out = fiv_make(0.0, 1.0); return R262_OK; }
        if (!lf) { int rc = fiv_norm_slab(out, u_d, 1, v_d, 0, fiv_pt(mu.hi), inv_sig, sig_lo); if (rc == R262_OK) out->hi = 1.0; return rc; }
        if (!hf) { int rc = fiv_norm_slab(out, u_d, 1, v_d, 0, fiv_pt(-mu.nl), inv_sig, sig_lo); if (rc == R262_OK) out->nl = 0.0; return rc; }
        return fiv_norm_cdf_iv(out, fiv_mul(fiv_sub(fiv_pt(v_d), mu), inv_sig));
    }
    Fiv mid = fiv_mul_d(fiv_add(fiv_pt(u_d), fiv_pt(v_d)), 0.5);
    if (!lf || !hf) {
        int rc = R262_OK;
        if (!lf && !hf) rc = fiv_norm_slab(out, u_d, 0, v_d, 0, mid, inv_sig, sig_lo);
        else if (!lf && mu.hi <= (-mid.nl)) rc = fiv_norm_slab(out, u_d, 0, v_d, 0, fiv_pt(mu.hi), inv_sig, sig_lo);
        else if (!hf && (-mu.nl) >= mid.hi) rc = fiv_norm_slab(out, u_d, 0, v_d, 0, fiv_pt(-mu.nl), inv_sig, sig_lo);
        else {
            Fiv qpk; rc = fiv_q_pos_pt(&qpk, (0.5 * (v_d + (-u_d))) / sig_lo);
            if (rc == R262_OK) { out->hi = 1.0 + 2.0 * qpk.nl; if (out->hi > 1.0) out->hi = 1.0; }
        }
        out->nl = 0.0; if (out->hi < 0.0) out->hi = 0.0;
        return rc;
    }
    if ((-mu.nl) == mu.hi) {
        double mpt = mu.hi;
        if (u_d >= mpt) {
            Fiv qu, qv;
            int rc = fiv_q_pos_iv(&qu, fiv_mul(fiv_sub(fiv_pt(u_d), mu), inv_sig));
            if (rc == R262_OK) rc = fiv_q_pos_iv(&qv, fiv_mul(fiv_sub(fiv_pt(v_d), mu), inv_sig));
            if (rc == R262_OK) { *out = fiv_sub(qu, qv); if (out->nl > 0.0) out->nl = 0.0; if (out->hi > 1.0) out->hi = 1.0; if ((-out->nl) > out->hi) out->hi = -out->nl; }
            return rc;
        } else if (v_d <= mpt) {
            Fiv q2, q1;
            int rc = fiv_q_pos_iv(&q2, fiv_mul(fiv_sub(mu, fiv_pt(v_d)), inv_sig));
            if (rc == R262_OK) rc = fiv_q_pos_iv(&q1, fiv_mul(fiv_sub(mu, fiv_pt(u_d)), inv_sig));
            if (rc == R262_OK) { *out = fiv_sub(q2, q1); if (out->nl > 0.0) out->nl = 0.0; if (out->hi > 1.0) out->hi = 1.0; if ((-out->nl) > out->hi) out->hi = -out->nl; }
            return rc;
        } else {
            Fiv cu, cv;
            int rc = fiv_norm_cdf_iv(&cu, fiv_mul(fiv_sub(fiv_pt(u_d), mu), inv_sig));
            if (rc == R262_OK) rc = fiv_norm_cdf_iv(&cv, fiv_mul(fiv_sub(fiv_pt(v_d), mu), inv_sig));
            if (rc == R262_OK) { *out = fiv_sub(cv, cu); if (out->nl > 0.0) out->nl = 0.0; if (out->hi > 1.0) out->hi = 1.0; if ((-out->nl) > out->hi) out->hi = -out->nl; }
            return rc;
        }
    }
    Fiv pl, pr;
    int rc = fiv_norm_slab(&pl, u_d, 0, v_d, 0, fiv_pt(-mu.nl), inv_sig, sig_lo);
    if (rc == R262_OK) rc = fiv_norm_slab(&pr, u_d, 0, v_d, 0, fiv_pt(mu.hi), inv_sig, sig_lo);
    if (rc == R262_OK) {
        out->nl = (pl.nl > pr.nl) ? pl.nl : pr.nl;
        if (mu.hi <= (-mid.nl)) out->hi = pr.hi;
        else if ((-mu.nl) >= mid.hi) out->hi = pl.hi;
        else {
            Fiv qpk; rc = fiv_q_pos_pt(&qpk, (0.5 * (v_d + (-u_d))) / sig_lo);
            if (rc == R262_OK) { out->hi = 1.0 + 2.0 * qpk.nl; if (out->hi > 1.0) out->hi = 1.0; }
        }
        if ((-out->nl) > out->hi) out->hi = -out->nl;
    }
    return rc;
}

static int fiv_norm_partition_1d(Fiv *out, const double *u, const double *v, int n, Fiv mu, Fiv inv_sig, double sig_lo) {
    for (int i = 0; i < n; ++i) {
        int ui = isinf(u[i]) && u[i] < 0.0, vi = isinf(v[i]) && v[i] > 0.0;
        int rc = fiv_norm_slab(&out[i], u[i], ui, v[i], vi, mu, inv_sig, sig_lo);
        if (rc != R262_OK) return rc;
    }
    return R262_OK;
}

static int fiv_audit_simplex(const Fiv *p, int n, long long *sc) {
    if (sc) (*sc)++;
    double snl = 0.0, shi = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!fiv_ok(p[i]) || p[i].nl > 0.0) return R262_NEED_MPFR_FALLBACK;
        snl += p[i].nl; shi += p[i].hi;
    }
    if ((-snl) > 1.0 || shi < 1.0) return R262_NEED_MPFR_FALLBACK;
    return R262_OK;
}

typedef struct { int n; int all_zero; KnapItem il[R262_MAX_CELLS_2D]; KnapItem ih[R262_MAX_CELLS_2D]; } FivKnapPrep;
static int fiv_knap_prep(FivKnapPrep *pr, int n, const Fiv *v) {
    pr->n = n; int az = 1;
    for (int i = 0; i < n; ++i) {
        if (!fiv_ok(v[i])) return R262_NEED_MPFR_FALLBACK;
        double vl = -v[i].nl, vh = v[i].hi;
        if (az && (vl != 0.0 || vh != 0.0)) az = 0;
        pr->il[i].idx = i; pr->il[i].val = vl;
        pr->ih[i].idx = i; pr->ih[i].val = vh;
    }
    pr->all_zero = az;
    if (!az) { sort_items(pr->il, n); sort_items(pr->ih, n); }
    return R262_OK;
}
static int fiv_knap_eval(Fiv *out, const FivKnapPrep *pr, const Fiv *v, const Fiv *p) {
    int n = pr->n;
    if (pr->all_zero) { *out = fiv_pt(0.0); return R262_OK; }
    double sum_lo = 0.0;
    for (int i = 0; i < n; ++i) sum_lo += (-p[i].nl);
    double rem = 1.0 - sum_lo; if (rem < 0.0) rem = 0.0;
    double r1 = rem; int kmin = pr->il[n - 1].idx;
    for (int r = 0; r < n; ++r) {
        int idx = pr->il[r].idx; double cap = p[idx].hi + p[idx].nl;
        if (r1 <= cap + 1e-16) { kmin = idx; break; }
        r1 -= cap;
    }
    double r2 = rem; int kmax = pr->ih[0].idx;
    for (int r = n - 1; r >= 0; --r) {
        int idx = pr->ih[r].idx; double cap = p[idx].hi + p[idx].nl;
        if (r2 <= cap + 1e-16) { kmax = idx; break; }
        r2 -= cap;
    }
    Fiv laml = fiv_pt(-v[kmin].nl), lamh = fiv_pt(v[kmax].hi);
    double acc_nl = laml.nl, acc_hi = lamh.hi;
    for (int i = 0; i < n; ++i) {
        if (p[i].nl == 0.0 && p[i].hi == 0.0) continue;
        Fiv tl = fiv_mul(fiv_sub(v[i], laml), p[i]);
        Fiv th = fiv_mul(fiv_sub(v[i], lamh), p[i]);
        acc_nl += tl.nl; acc_hi += th.hi;
    }
    out->nl = acc_nl; out->hi = acc_hi;
    return fiv_ok(*out) ? R262_OK : R262_NEED_MPFR_FALLBACK;
}

/* Theorem 2B: Exact 2D Conditional-Gaussian Decomposition on Tensor Grid (n1 x n2) in Fiv */
static int fiv_norm2d_grid(
    Fiv *out, const double *u1, const double *v1, int n1,
    const double *u2, const double *v2, int n2,
    Fiv m1, Fiv m2, Fiv v11, Fiv c12, Fiv v22
) {
    Fiv sig1, inv_sig1;
    int rc = fiv_sqrt(&sig1, v11);
    if (rc == R262_OK) rc = fiv_div(&inv_sig1, fiv_pt(1.0), sig1);
    if (rc != R262_OK) return rc;

    Fiv p1[R262_MAX_N1], p2[R262_MAX_N2];
    rc = fiv_norm_partition_1d(p1, u1, v1, n1, m1, inv_sig1, -sig1.nl);
    if (rc != R262_OK) return rc;

    int is_diag = (c12.nl == 0.0 && c12.hi == 0.0);
    if (is_diag) {
        Fiv sig2, inv_sig2;
        rc = fiv_sqrt(&sig2, v22);
        if (rc == R262_OK) rc = fiv_div(&inv_sig2, fiv_pt(1.0), sig2);
        if (rc == R262_OK) rc = fiv_norm_partition_1d(p2, u2, v2, n2, m2, inv_sig2, -sig2.nl);
        if (rc != R262_OK) return rc;
        for (int i1 = 0; i1 < n1; ++i1)
            for (int i2 = 0; i2 < n2; ++i2)
                out[i1 * n2 + i2] = fiv_mul(p1[i1], p2[i2]);
        return R262_OK;
    }

    /* General correlated 2D Gaussian: beta = c12 / v11, v_cond = v22 - c12^2 / v11 */
    Fiv beta, c2_v1, v_cond, sig_c, inv_sig_c;
    rc = fiv_div(&beta, c12, v11);
    if (rc == R262_OK) rc = fiv_div(&c2_v1, fiv_sqr(c12), v11);
    if (rc == R262_OK) { v_cond = fiv_sub(v22, c2_v1); rc = fiv_sqrt(&sig_c, v_cond); }
    if (rc == R262_OK) rc = fiv_div(&inv_sig_c, fiv_pt(1.0), sig_c);
    if (rc != R262_OK) return rc;

    int m1_fin = isfinite(m1.nl) && isfinite(m1.hi);
    int m2_fin = isfinite(m2.nl) && isfinite(m2.hi);
    for (int i1 = 0; i1 < n1 && rc == R262_OK; ++i1) {
        if (p1[i1].nl == 0.0 && p1[i1].hi == 0.0) {
            for (int i2 = 0; i2 < n2; ++i2) out[i1 * n2 + i2] = fiv_pt(0.0);
            continue;
        }
        int u_inf = isinf(u1[i1]) && u1[i1] < 0.0;
        int v_inf = isinf(v1[i1]) && v1[i1] > 0.0;
        Fiv m2_cond;
        if (u_inf || v_inf || !m1_fin || !m2_fin) {
            m2_cond = fiv_make(-INFINITY, INFINITY);
        } else {
            Fiv x1_iv = fiv_make(u1[i1], v1[i1]);
            m2_cond = fiv_add(m2, fiv_mul(beta, fiv_sub(x1_iv, m1)));
        }
        rc = fiv_norm_partition_1d(p2, u2, v2, n2, m2_cond, inv_sig_c, -sig_c.nl);
        if (rc == R262_OK) {
            for (int i2 = 0; i2 < n2; ++i2) out[i1 * n2 + i2] = fiv_mul(p1[i1], p2[i2]);
        }
    }
    return rc;
}

static int fiv_softmax_2d_box(
    Fiv *pi_out, double u1, double v1, double u2, double v2,
    const Fiv *k1, const Fiv *k2, const Fiv *b, int K
) {
    int inf1 = (isinf(u1) && u1 < 0.0) || (isinf(v1) && v1 > 0.0);
    int inf2 = (isinf(u2) && u2 < 0.0) || (isinf(v2) && v2 > 0.0);
    if (inf1 || inf2) {
        /* Sound conservative bound on unbounded 2D tail box */
        for (int m = 0; m < K; ++m) pi_out[m] = fiv_make(0.0, 1.0);
        return R262_OK;
    }
    Fiv x1 = fiv_make(u1, v1), x2 = fiv_make(u2, v2);
    for (int m = 0; m < K; ++m) {
        Fiv sum = fiv_pt(1.0);
        int ov = 0;
        for (int r = 0; r < K; ++r) {
            if (r == m) continue;
            Fiv dk1 = fiv_sub(k1[r], k1[m]), dk2 = fiv_sub(k2[r], k2[m]), db = fiv_sub(b[r], b[m]);
            Fiv diff = fiv_add(fiv_add(fiv_mul(dk1, x1), fiv_mul(dk2, x2)), db);
            if (diff.hi > 600.0) { ov = 1; continue; }
            Fiv ex; int rc = fiv_exp(&ex, diff); if (rc != R262_OK) return rc;
            sum = fiv_add(sum, ex);
        }
        if (ov) { pi_out[m].nl = 0.0; pi_out[m].hi = 1.0 / (-sum.nl); }
        else { int rc = fiv_div(&pi_out[m], fiv_pt(1.0), sum); if (rc != R262_OK) return rc; }
        if (pi_out[m].nl > 0.0) pi_out[m].nl = 0.0;
        if (pi_out[m].hi > 1.0) pi_out[m].hi = 1.0;
        if ((-pi_out[m].nl) > pi_out[m].hi) pi_out[m].hi = -pi_out[m].nl;
    }
    return R262_OK;
}

/* ============================================================================
 * Part 3: M1 Hardware Directed-f64 2D-State Verifier Core
 * ============================================================================ */
/* Extended-interval affine bound for a*x where x = [u, v] may have +-inf endpoints */
static inline Fiv fiv_mul_ext(double c, double u, double v) {
    if (c == 0.0) return fiv_pt(0.0);
    int ui = isinf(u) && u < 0.0, vi = isinf(v) && v > 0.0;
    if (!ui && !vi) return fiv_mul_d(fiv_make(u, v), c);
    if (ui && vi) return fiv_make(-INFINITY, INFINITY);
    if (ui) {
        Fiv tv = fiv_mul_d(fiv_pt(v), c);
        return (c > 0.0) ? fiv_make(-INFINITY, tv.hi) : fiv_make(-tv.nl, INFINITY);
    }
    Fiv tu = fiv_mul_d(fiv_pt(u), c);
    return (c > 0.0) ? fiv_make(-tu.nl, INFINITY) : fiv_make(-INFINITY, tu.hi);
}
static inline Fiv fiv_add_ext(Fiv a, Fiv b) {
    double nl = (isinf(a.nl) || isinf(b.nl)) ? INFINITY : (a.nl + b.nl);
    double hi = (isinf(a.hi) || isinf(b.hi)) ? INFINITY : (a.hi + b.hi);
    Fiv z = {nl, hi}; return z;
}
static inline Fiv fiv_sub_ext(Fiv a, Fiv b) {
    double nl = (isinf(a.nl) || isinf(b.hi)) ? INFINITY : (a.nl + b.hi);
    double hi = (isinf(a.hi) || isinf(b.nl)) ? INFINITY : (a.hi + b.nl);
    Fiv z = {nl, hi}; return z;
}
/* Minimum distance from 0 to interval e (rounded DOWN under FE_UPWARD: return -nl >= 0) */
static inline double fiv_dist0_dn(Fiv e) {
    if (e.nl < 0.0) return -e.nl; /* e_lo > 0 -> dist >= e_lo */
    if (e.hi < 0.0) return -e.hi; /* e_hi < 0 -> dist >= -e_hi */
    return 0.0;
}

__attribute__((noinline))
static int verify_2d_fiv_upward_body(
    const R262Model2D *model, const R262RiskSpec *risk, const double *y_seq, int T,
    const int *n1_step, const double *u1_all, const double *v1_all,
    const int *n2_step, const double *u2_all, const double *v2_all,
    const int *off1, const int *off2, const int *ntot, int max_n,
    double s_a, double s_b, double d1_a, double d1_b, double d2_a, double d2_b,
    int target_action, Fiv H_out[R262_MAX_A][R262_MAX_A], R262Result2D *out_res, long long *sc_out
) {
    int K = model->K, A = risk->num_actions;


    int rc = R262_OK;
    long long sc = 0;
    Fiv s_iv = fiv_make(s_a, s_b), d1_iv = fiv_make(d1_a, d1_b), d2_iv = fiv_make(d2_a, d2_b);

    /* Initial distribution pz0 and 2D p_x0 */
    Fiv pz0[R262_MAX_K], ptot = fiv_pt(0.0);
    for (int k = 0; k < K; ++k) ptot = fiv_add(ptot, fiv_pt(model->p_z0[k]));
    for (int k = 0; k < K && rc == R262_OK; ++k) {
        rc = fiv_div(&pz0[k], fiv_pt(model->p_z0[k]), ptot);
        if (pz0[k].nl > 0.0) pz0[k].nl = 0.0; if (pz0[k].hi > 1.0) pz0[k].hi = 1.0;
    }
    if (rc == R262_OK) rc = fiv_audit_simplex(pz0, K, &sc);

    Fiv p_x0[R262_MAX_CELLS_2D];
    if (rc == R262_OK) {
        rc = fiv_norm2d_grid(p_x0, u1_all, v1_all, n1_step[0], u2_all, v2_all, n2_step[0],
                             fiv_pt(model->mu0[0]), fiv_pt(model->mu0[1]),
                             fiv_pt(model->Sig0[0]), fiv_pt(model->Sig0[1]), fiv_pt(model->Sig0[3]));
        if (rc == R262_OK) rc = fiv_audit_simplex(p_x0, ntot[0], &sc);
    }

    int k_rows = model->has_markov_memory ? K : 1;
    Fiv k1_mat[R262_MAX_K][R262_MAX_K], k2_mat[R262_MAX_K][R262_MAX_K], b_mat[R262_MAX_K][R262_MAX_K];
    for (int k = 0; k < K; ++k) for (int m = 0; m < K; ++m) {
        k1_mat[k][m] = fiv_pt(model->kappa1[k * R262_MAX_K + m]);
        k2_mat[k][m] = fiv_pt(model->kappa2[k * R262_MAX_K + m]);
        b_mat[k][m]  = fiv_pt(model->b_gate[k * R262_MAX_K + m]);
    }

    /* Precompute per-step gate pi_step[t], W_lik[t], P_post[t] */
    Fiv **pi_step = (Fiv **)calloc((size_t)T, sizeof(Fiv *));
    Fiv **W_step  = (Fiv **)calloc((size_t)T, sizeof(Fiv *));
    Fiv **P_step  = (Fiv **)calloc((size_t)T, sizeof(Fiv *));

    for (int t = 0; t < T && rc == R262_OK; ++t) {
        int tp = (t == 0) ? 0 : (t - 1);
        int np1 = n1_step[tp], np2 = n2_step[tp], np = ntot[tp];
        int nc1 = n1_step[t],  nc2 = n2_step[t],  nc = ntot[t];
        const double *up1 = u1_all + off1[tp], *vp1 = v1_all + off1[tp];
        const double *up2 = u2_all + off2[tp], *vp2 = v2_all + off2[tp];
        const double *uc1 = u1_all + off1[t],  *vc1 = v1_all + off1[t];
        const double *uc2 = u2_all + off2[t],  *vc2 = v2_all + off2[t];

        pi_step[t] = (Fiv *)malloc((size_t)k_rows * (size_t)np * (size_t)K * sizeof(Fiv));
        W_step[t]  = (Fiv *)malloc((size_t)K * (size_t)np * sizeof(Fiv));
        P_step[t]  = (Fiv *)malloc((size_t)K * (size_t)np * (size_t)nc * sizeof(Fiv));

        for (int kp = 0; kp < k_rows && rc == R262_OK; ++kp) {
            for (int j1 = 0; j1 < np1 && rc == R262_OK; ++j1) {
                for (int j2 = 0; j2 < np2 && rc == R262_OK; ++j2) {
                    int j = j1 * np2 + j2;
                    Fiv ptmp[R262_MAX_K];
                    rc = fiv_softmax_2d_box(ptmp, up1[j1], vp1[j1], up2[j2], vp2[j2], k1_mat[kp], k2_mat[kp], b_mat[kp], K);
                    if (rc == R262_OK) rc = fiv_audit_simplex(ptmp, K, &sc);
                    for (int m = 0; m < K; ++m) pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m] = ptmp[m];
                }
            }
        }

        Fiv y0 = fiv_sub(fiv_pt(y_seq[2 * t]), d1_iv);
        Fiv y1 = fiv_sub(fiv_pt(y_seq[2 * t + 1]), d2_iv);

        for (int m = 0; m < K && rc == R262_OK; ++m) {
            const double *Am = &model->A[m * 4], *cm = &model->c[m * 2], *Qm = &model->Q[m * 4];
            const double *Cm = &model->C[m * 4], *dm = &model->d[m * 2], *Rm = &model->R[m * 4];
            Fiv A00 = fiv_pt(Am[0]), A01 = fiv_pt(Am[1]), A10 = fiv_pt(Am[2]), A11 = fiv_pt(Am[3]);
            Fiv c0  = fiv_pt(cm[0]), c1v = fiv_pt(cm[1]);
            Fiv Q00 = fiv_pt(Qm[0]), Q01 = fiv_pt(Qm[1]), Q11 = fiv_pt(Qm[3]);
            Fiv C00 = fiv_pt(Cm[0]), C01 = fiv_pt(Cm[1]), C10 = fiv_pt(Cm[2]), C11 = fiv_pt(Cm[3]);
            Fiv d0  = fiv_pt(dm[0]), d1v = fiv_pt(dm[1]);
            Fiv sR00 = fiv_mul(s_iv, fiv_pt(Rm[0])), sR01 = fiv_mul(s_iv, fiv_pt(Rm[1])), sR11 = fiv_mul(s_iv, fiv_pt(Rm[3]));

            /* QC^T (2x2) */
            Fiv QCT00 = fiv_add(fiv_mul(Q00, C00), fiv_mul(Q01, C01));
            Fiv QCT01 = fiv_add(fiv_mul(Q00, C10), fiv_mul(Q01, C11));
            Fiv QCT10 = fiv_add(fiv_mul(Q01, C00), fiv_mul(Q11, C01));
            Fiv QCT11 = fiv_add(fiv_mul(Q01, C10), fiv_mul(Q11, C11));

            /* S = C*Q*C^T + s*R (2x2 symmetric) */
            Fiv S00 = fiv_add(fiv_add(fiv_mul(C00, QCT00), fiv_mul(C01, QCT10)), sR00);
            Fiv S01 = fiv_add(fiv_add(fiv_mul(C00, QCT01), fiv_mul(C01, QCT11)), sR01);
            Fiv S11 = fiv_add(fiv_add(fiv_mul(C10, QCT01), fiv_mul(C11, QCT11)), sR11);
            Fiv detS = fiv_sub(fiv_mul(S00, S11), fiv_sqr(S01));
            Fiv inv_detS, sq_detS, norm_c;
            rc = fiv_div(&inv_detS, fiv_pt(1.0), detS);
            if (rc == R262_OK) rc = fiv_sqrt(&sq_detS, detS);
            if (rc == R262_OK) rc = fiv_div(&norm_c, fiv_pt(1.0), fiv_mul(g_tab.two_pi, sq_detS));
            if (rc != R262_OK) break;

            Fiv Si00 = fiv_mul(S11, inv_detS), Si01 = fiv_mul(fiv_neg(S01), inv_detS), Si11 = fiv_mul(S00, inv_detS);

            /* Kalman gain Kg = QCT * S^-1 */
            Fiv K00 = fiv_add(fiv_mul(QCT00, Si00), fiv_mul(QCT01, Si01));
            Fiv K01 = fiv_add(fiv_mul(QCT00, Si01), fiv_mul(QCT01, Si11));
            Fiv K10 = fiv_add(fiv_mul(QCT10, Si00), fiv_mul(QCT11, Si01));
            Fiv K11 = fiv_add(fiv_mul(QCT10, Si01), fiv_mul(QCT11, Si11));

            /* I - Kg*C */
            Fiv M00 = fiv_sub(fiv_pt(1.0), fiv_add(fiv_mul(K00, C00), fiv_mul(K01, C10)));
            Fiv M01 = fiv_neg(fiv_add(fiv_mul(K00, C01), fiv_mul(K01, C11)));
            Fiv M10 = fiv_neg(fiv_add(fiv_mul(K10, C00), fiv_mul(K11, C10)));
            Fiv M11 = fiv_sub(fiv_pt(1.0), fiv_add(fiv_mul(K10, C01), fiv_mul(K11, C11)));

            /* Posterior covariance Sig* = M * Q */
            Fiv Ps00 = fiv_add(fiv_mul(M00, Q00), fiv_mul(M01, Q01));
            Fiv Ps01 = fiv_add(fiv_mul(M00, Q01), fiv_mul(M01, Q11));
            Fiv Ps11 = fiv_add(fiv_mul(M10, Q01), fiv_mul(M11, Q11));
            /* Exact zero detection for diagonal special case */
            if (Qm[1] == 0.0 && Rm[1] == 0.0 && Cm[1] == 0.0 && Cm[2] == 0.0) Ps01 = fiv_pt(0.0);

            Fiv ymd0 = fiv_sub(y0, d0), ymd1 = fiv_sub(y1, d1v);
            Fiv Ky0  = fiv_add(fiv_mul(K00, ymd0), fiv_mul(K01, ymd1));
            Fiv Ky1  = fiv_add(fiv_mul(K10, ymd0), fiv_mul(K11, ymd1));

            Fiv aux_w = fiv_pt(1.0);
            if (model->has_aux_rb) aux_w = fiv_make(model->aux_w_lo[t * R262_MAX_K + m], model->aux_w_hi[t * R262_MAX_K + m]);

            for (int j1 = 0; j1 < np1 && rc == R262_OK; ++j1) {
                int inf1 = (isinf(up1[j1]) && up1[j1] < 0.0) || (isinf(vp1[j1]) && vp1[j1] > 0.0);
                for (int j2 = 0; j2 < np2 && rc == R262_OK; ++j2) {
                    int inf2 = (isinf(up2[j2]) && up2[j2] < 0.0) || (isinf(vp2[j2]) && vp2[j2] > 0.0);
                    int j = j1 * np2 + j2;
                    Fiv ms0, ms1, w_val;
                    if (inf1 || inf2) {
                        /* Exact extended-interval half-line bounds for boundary cells (20,000x tighter than [0, norm_c.hi]!) */
                        Fiv mp0 = fiv_add_ext(fiv_add_ext(fiv_mul_ext(Am[0], up1[j1], vp1[j1]), fiv_mul_ext(Am[1], up2[j2], vp2[j2])), c0);
                        Fiv mp1 = fiv_add_ext(fiv_add_ext(fiv_mul_ext(Am[2], up1[j1], vp1[j1]), fiv_mul_ext(Am[3], up2[j2], vp2[j2])), c1v);
                        ms0 = fiv_add_ext(fiv_add_ext(fiv_mul_ext(M00.hi == -M00.nl ? M00.hi : 0.0, -mp0.nl, mp0.hi),
                                                      fiv_mul_ext(M01.hi == -M01.nl ? M01.hi : 0.0, -mp1.nl, mp1.hi)), Ky0);
                        /* Conservative sound fallback for ms0/ms1 when M is interval */
                        if (M00.hi != -M00.nl || M01.hi != -M01.nl) ms0 = fiv_make(-INFINITY, INFINITY);
                        ms1 = fiv_add_ext(fiv_add_ext(fiv_mul_ext(M10.hi == -M10.nl ? M10.hi : 0.0, -mp0.nl, mp0.hi),
                                                      fiv_mul_ext(M11.hi == -M11.nl ? M11.hi : 0.0, -mp1.nl, mp1.hi)), Ky1);
                        if (M10.hi != -M10.nl || M11.hi != -M11.nl) ms1 = fiv_make(-INFINITY, INFINITY);

                        Fiv e0 = fiv_sub_ext(ymd0, fiv_add_ext(fiv_mul_ext(Cm[0], -mp0.nl, mp0.hi), fiv_mul_ext(Cm[1], -mp1.nl, mp1.hi)));
                        Fiv e1 = fiv_sub_ext(ymd1, fiv_add_ext(fiv_mul_ext(Cm[2], -mp0.nl, mp0.hi), fiv_mul_ext(Cm[3], -mp1.nl, mp1.hi)));
                        double d0_lo = fiv_dist0_dn(e0), d1_lo = fiv_dist0_dn(e1);
                        /* Lower bound on e^T S^-1 e >= lambda_min(S^-1) * (d0_lo^2 + d1_lo^2), lambda_min(S^-1) >= 1/(S00_hi + S11_hi) */
                        double trS_hi = S00.hi + S11.hi;
                        double d2_sum_dn = -(((-d0_lo) * d0_lo) + ((-d1_lo) * d1_lo)); /* rounded DOWN under FE_UPWARD */
                        double q_lo = (trS_hi > 0.0 && d2_sum_dn > 0.0) ? -((-d2_sum_dn) / trS_hi) : 0.0;
                        Fiv ex_hi_iv;
                        if (q_lo > 180.0) { ex_hi_iv = fiv_make(0.0, g_tab.exp_m90_hi); }
                        else {
                            rc = fiv_exp_pt(&ex_hi_iv, -0.5 * q_lo);
                            if (rc != R262_OK) break;
                        }
                        w_val = fiv_make(0.0, norm_c.hi * ex_hi_iv.hi);
                    } else {
                        Fiv x0_iv = fiv_make(up1[j1], vp1[j1]), x1_iv = fiv_make(up2[j2], vp2[j2]);
                        Fiv mp0 = fiv_add(fiv_add(fiv_mul(A00, x0_iv), fiv_mul(A01, x1_iv)), c0);
                        Fiv mp1 = fiv_add(fiv_add(fiv_mul(A10, x0_iv), fiv_mul(A11, x1_iv)), c1v);
                        ms0 = fiv_add(fiv_add(fiv_mul(M00, mp0), fiv_mul(M01, mp1)), Ky0);
                        ms1 = fiv_add(fiv_add(fiv_mul(M10, mp0), fiv_mul(M11, mp1)), Ky1);

                        Fiv e0 = fiv_sub(ymd0, fiv_add(fiv_mul(C00, mp0), fiv_mul(C01, mp1)));
                        Fiv e1 = fiv_sub(ymd1, fiv_add(fiv_mul(C10, mp0), fiv_mul(C11, mp1)));
                        Fiv qf = fiv_add(fiv_add(fiv_mul(Si00, fiv_sqr(e0)), fiv_mul(Si11, fiv_sqr(e1))),
                                         fiv_mul_d(fiv_mul(Si01, fiv_mul(e0, e1)), 2.0));
                        if (qf.nl > 0.0) qf.nl = 0.0; /* PSD quadratic form >= 0 */
                        Fiv ex;
                        if ((-qf.nl) > 180.0) { ex.nl = 0.0; ex.hi = g_tab.exp_m90_hi; }
                        else { rc = fiv_exp(&ex, fiv_mul_d(qf, -0.5)); if (rc != R262_OK) break; }
                        w_val = fiv_mul(norm_c, ex);
                    }
                    W_step[t][m * np + j] = fiv_mul(w_val, aux_w);
                    size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                    rc = fiv_norm2d_grid(&P_step[t][row_off], uc1, vc1, nc1, uc2, vc2, nc2, ms0, ms1, Ps00, Ps01, Ps11);
                    if (rc == R262_OK) rc = fiv_audit_simplex(&P_step[t][row_off], nc, &sc);
                }
            }
        }
    }

    /* Backward DP over action pairs with exact ldexp power-of-2 scaling */
    Fiv *V_cur = (Fiv *)malloc((size_t)K * (size_t)max_n * sizeof(Fiv));
    Fiv *V_nxt = (Fiv *)malloc((size_t)K * (size_t)max_n * sizeof(Fiv));
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) {
        H_out[a][b] = fiv_pt(0.0);
        out_res->H_lo[a * R262_MAX_A + b] = -INFINITY;
        out_res->H_hi[a * R262_MAX_A + b] = INFINITY;
    }

    for (int a = 0; a < A && rc == R262_OK; ++a) {
        for (int b = 0; b < A && rc == R262_OK; ++b) {
            if (a == b) { out_res->H_lo[a * R262_MAX_A + b] = 0.0; out_res->H_hi[a * R262_MAX_A + b] = 0.0; continue; }
            if (target_action >= 0 && a != target_action) continue;
            if (target_action < 0 && b < a) continue;

            int n_term = ntot[T - 1];
            for (int m = 0; m < K; ++m) {
                Fiv dl_iv = fiv_sub(fiv_pt(risk->loss[b * R262_MAX_K + m]), fiv_pt(risk->loss[a * R262_MAX_K + m]));
                for (int i = 0; i < n_term; ++i) V_cur[m * n_term + i] = dl_iv;
            }
            int total_shift = 0;
            for (int t = T - 1; t >= 0 && rc == R262_OK; --t) {
                int np = ntot[(t == 0) ? 0 : (t - 1)], nc = ntot[t];
                for (int m = 0; m < K && rc == R262_OK; ++m) {
                    FivKnapPrep prep;
                    rc = fiv_knap_prep(&prep, nc, &V_cur[m * nc]);
                    for (int j = 0; j < np && rc == R262_OK; ++j) {
                        size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                        Fiv sl; rc = fiv_knap_eval(&sl, &prep, &V_cur[m * nc], &P_step[t][row_off]);
                        if (rc == R262_OK) V_nxt[m * np + j] = fiv_mul(W_step[t][m * np + j], sl);
                    }
                }
                for (int kp = 0; kp < k_rows && rc == R262_OK; ++kp) {
                    for (int j = 0; j < np && rc == R262_OK; ++j) {
                        Fiv mv[R262_MAX_K], pr[R262_MAX_K];
                        for (int m = 0; m < K; ++m) {
                            mv[m] = V_nxt[m * np + j];
                            pr[m] = pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m];
                        }
                        FivKnapPrep p2; rc = fiv_knap_prep(&p2, K, mv);
                        if (rc == R262_OK) rc = fiv_knap_eval(&V_cur[kp * np + j], &p2, mv, pr);
                    }
                }
                if (!model->has_markov_memory && rc == R262_OK) {
                    for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) V_cur[m * np + j] = V_cur[j];
                }
                if (rc == R262_OK) {
                    double vmax = 0.0;
                    for (int m = 0; m < K; ++m) for (int j = 0; j < np; ++j) {
                        double a1 = fabs(V_cur[m * np + j].nl), a2 = fabs(V_cur[m * np + j].hi);
                        if (a1 > vmax) vmax = a1; if (a2 > vmax) vmax = a2;
                    }
                    if (vmax > 0.0 && (vmax < 1e-40 || vmax > 1e40)) {
                        int ev = 0; frexp(vmax, &ev); int sh = -ev; total_shift += sh;
                        int ld_ok = 1;
                        for (int m = 0; m < K && ld_ok; ++m) for (int j = 0; j < np && ld_ok; ++j) {
                            V_cur[m * np + j].nl = fiv_ldexp_exact(V_cur[m * np + j].nl, sh, &ld_ok);
                            V_cur[m * np + j].hi = fiv_ldexp_exact(V_cur[m * np + j].hi, sh, &ld_ok);
                        }
                        if (!ld_ok) rc = R262_NEED_MPFR_FALLBACK;
                    }
                }
            }
            if (rc == R262_OK) {
                Fiv h0 = fiv_pt(0.0);
                int n0 = ntot[0];
                if (model->has_markov_memory) {
                    for (int k0 = 0; k0 < K && rc == R262_OK; ++k0) {
                        Fiv pk = fiv_pt(0.0); FivKnapPrep p0; rc = fiv_knap_prep(&p0, n0, &V_cur[k0 * n0]);
                        if (rc == R262_OK) rc = fiv_knap_eval(&pk, &p0, &V_cur[k0 * n0], p_x0);
                        if (rc == R262_OK) h0 = fiv_add(h0, fiv_mul(pz0[k0], pk));
                    }
                } else {
                    FivKnapPrep p0; rc = fiv_knap_prep(&p0, n0, V_cur);
                    if (rc == R262_OK) rc = fiv_knap_eval(&h0, &p0, V_cur, p_x0);
                }
                if (rc == R262_OK && fiv_ok(h0)) {
                    H_out[a][b] = h0; H_out[b][a] = fiv_neg(h0);
                    double unl = (total_shift != 0) ? ldexp(h0.nl, -total_shift) : h0.nl;
                    double uhi = (total_shift != 0) ? ldexp(h0.hi, -total_shift) : h0.hi;
                    out_res->H_lo[a * R262_MAX_A + b] = -unl; out_res->H_hi[a * R262_MAX_A + b] = uhi;
                    out_res->H_lo[b * R262_MAX_A + a] = -uhi; out_res->H_hi[b * R262_MAX_A + a] = unl;
                } else rc = R262_NEED_MPFR_FALLBACK;
            }
        }
    }


    free(V_cur); free(V_nxt);
    for (int t = 0; t < T; ++t) { free(pi_step[t]); free(W_step[t]); free(P_step[t]); }
    free(pi_step); free(W_step); free(P_step);
    *sc_out = sc;
    return rc;
}

static int verify_2d_fiv_core(
    const R262Model2D *model, const R262RiskSpec *risk, const double *y_seq, int T,
    const int *n1_step, const double *u1_all, const double *v1_all,
    const int *n2_step, const double *u2_all, const double *v2_all,
    double s_a, double s_b, double d1_a, double d1_b, double d2_a, double d2_b,
    int target_action, R262Result2D *out_res
) {
    r262_warmup_tables();
    if (!g_tab.fenv_ok) return R262_NEED_MPFR_FALLBACK;
    double t0 = now_ms();

    int K = model->K, A = risk->num_actions;
    int off1[R262_MAX_T], off2[R262_MAX_T], ntot[R262_MAX_T], max_n = 0;
    int c1 = 0, c2 = 0;
    for (int t = 0; t < T; ++t) {
        if (n1_step[t] < 3 || n1_step[t] > R262_MAX_N1 || n2_step[t] < 3 || n2_step[t] > R262_MAX_N2) return R262_ERR_INVALID_INPUT;
        ntot[t] = n1_step[t] * n2_step[t];
        if (ntot[t] > R262_MAX_CELLS_2D) return R262_ERR_INVALID_INPUT;
        if (ntot[t] > max_n) max_n = ntot[t];
        off1[t] = c1; c1 += n1_step[t];
        off2[t] = c2; c2 += n2_step[t];
    }

    (void)K;
    Fiv H_out[R262_MAX_A][R262_MAX_A];
    memset(H_out, 0, sizeof(H_out));
    long long sc = 0;
    int saved_rm = fegetround();
    if (fesetround(FE_UPWARD) != 0) return R262_NEED_MPFR_FALLBACK;
    __asm__ __volatile__("" ::: "memory");
    int rc = verify_2d_fiv_upward_body(
        model, risk, y_seq, T, n1_step, u1_all, v1_all, n2_step, u2_all, v2_all,
        off1, off2, ntot, max_n, s_a, s_b, d1_a, d1_b, d2_a, d2_b,
        target_action, H_out, out_res, &sc
    );
    __asm__ __volatile__("" ::: "memory");
    fesetround(saved_rm);

    if (rc == R262_OK) {
        if (target_action >= 0) {
            int ok = 1, pfalse = 0;
            for (int b = 0; b < A; ++b) {
                if (b == target_action) continue;
                if (!((-H_out[target_action][b].nl) > 0.0)) ok = 0;
                if (H_out[target_action][b].hi < 0.0) pfalse = 1;
            }
            if (ok) { out_res->certified = 1; out_res->decision = target_action; }
            else if (pfalse) { out_res->certified = 0; out_res->decision = -1; }
            else rc = R262_NEED_MPFR_FALLBACK;
        } else {
            int dec = -1, cert = 0;
            for (int a = 0; a < A; ++a) {
                int ok = 1;
                for (int b = 0; b < A; ++b) if (b != a && !((-H_out[a][b].nl) > 0.0)) ok = 0;
                if (ok) { if (dec == -1) { dec = a; cert = 1; } else { cert = 0; dec = -1; break; } }
            }
            if (cert) { out_res->certified = 1; out_res->decision = dec; }
            else rc = R262_NEED_MPFR_FALLBACK;
        }
    }


    out_res->status = rc; out_res->simplex_checks = sc; out_res->stage1_ms = now_ms() - t0;
    return rc;
}

/* ============================================================================
 * Part 4: Independent Arbitrary-Precision MPFR-128 2D-State Reference Core
 * ============================================================================ */
static void miv_norm_cdf_pt(Miv *out, const mpfr_t z, mpfr_prec_t p) {
    if (mpfr_nan_p(z)) { mpfr_set_nan(out->lo); mpfr_set_nan(out->hi); return; }
    if (!mpfr_number_p(z)) { miv_pt(out, mpfr_sgn(z) > 0 ? 1.0 : 0.0); return; }
    if (mpfr_cmp_d(z, 13.5) >= 0) {
        /* Sound MPFR outward bound: Phi(z) in [1 - exp(-90), 1] with exact MPFR_RNDD (STRICTLY < 1.0!) */
        mpfr_t em; mpfr_init2(em, p); mpfr_set_d(em, g_tab.exp_m90_hi, MPFR_RNDU);
        mpfr_ui_sub(out->lo, 1, em, MPFR_RNDD);
        mpfr_set_ui(out->hi, 1, MPFR_RNDU);
        mpfr_clear(em);
        return;
    }
    if (mpfr_cmp_d(z, -13.5) <= 0) { mpfr_set_zero(out->lo, 1); mpfr_set_d(out->hi, g_tab.exp_m90_hi, MPFR_RNDU); return; }
    mpfr_t a; mpfr_init2(a, p);
    if (mpfr_sgn(z) >= 0) {
        mpfr_mul(a, z, g_tab.m_inv_sq2.lo, MPFR_RNDD);
        mpfr_erfc(out->lo, a, MPFR_RNDU); mpfr_div_2ui(out->lo, out->lo, 1, MPFR_RNDU);
        mpfr_ui_sub(out->lo, 1, out->lo, MPFR_RNDD);
        mpfr_mul(a, z, g_tab.m_inv_sq2.hi, MPFR_RNDU);
        mpfr_erfc(out->hi, a, MPFR_RNDD); mpfr_div_2ui(out->hi, out->hi, 1, MPFR_RNDD);
        mpfr_ui_sub(out->hi, 1, out->hi, MPFR_RNDU);
    } else {
        mpfr_neg(a, z, MPFR_RNDU); mpfr_mul(a, a, g_tab.m_inv_sq2.hi, MPFR_RNDU);
        mpfr_erfc(out->lo, a, MPFR_RNDD); mpfr_div_2ui(out->lo, out->lo, 1, MPFR_RNDD);
        mpfr_neg(a, z, MPFR_RNDD); mpfr_mul(a, a, g_tab.m_inv_sq2.lo, MPFR_RNDD);
        mpfr_erfc(out->hi, a, MPFR_RNDU); mpfr_div_2ui(out->hi, out->hi, 1, MPFR_RNDU);
    }
    if (mpfr_sgn(out->lo) < 0) mpfr_set_zero(out->lo, 1);
    if (mpfr_cmp_ui(out->hi, 1) > 0) mpfr_set_ui(out->hi, 1, MPFR_RNDU);
    mpfr_clear(a);
}

static int miv_norm_slab(Miv *out, double ud, int ui, double vd, int vi, const Miv *mu, const Miv *inv_sig, mpfr_prec_t p) {
    if (ui && vi) { miv_pt(out, 1.0); return R262_OK; }
    if (mpfr_nan_p(mu->lo) || mpfr_nan_p(mu->hi) || mpfr_nan_p(inv_sig->lo) || mpfr_nan_p(inv_sig->hi)) return R262_ERR_INVALID_INPUT;
    int lf = mpfr_number_p(mu->lo), hf = mpfr_number_p(mu->hi);
    if (!lf || !hf) {
        if (!ui && !vi && mpfr_number_p(inv_sig->lo) && mpfr_sgn(inv_sig->lo) > 0 && isfinite(ud) && isfinite(vd) && vd > ud) {
            mpfr_t hw, zq, one_m; mpfr_inits2(p, hw, zq, one_m, (mpfr_ptr)0);
            Miv u_m, v_m, sp; miv_init(&u_m, p); miv_init(&v_m, p); miv_init(&sp, p);
            miv_pt(&u_m, ud); miv_pt(&v_m, vd); miv_sub(&sp, &v_m, &u_m);
            mpfr_div_2ui(hw, sp.hi, 1, MPFR_RNDU);
            mpfr_mul(zq, hw, inv_sig->lo, MPFR_RNDD); /* z_lo <= (vd-ud)/(2*sig_hi) */
            mpfr_neg(zq, zq, MPFR_RNDU);
            Miv q_iv; miv_init(&q_iv, p); miv_norm_cdf_pt(&q_iv, zq, p); /* Q(z_lo) >= Q(z) -> q_iv.lo <= Q(z) */
            mpfr_mul_2ui(q_iv.lo, q_iv.lo, 1, MPFR_RNDD);
            mpfr_ui_sub(one_m, 1, q_iv.lo, MPFR_RNDU);
            mpfr_set_zero(out->lo, 1);
            mpfr_set(out->hi, (mpfr_cmp_ui(one_m, 1) > 0) ? (mpfr_set_ui(one_m, 1, MPFR_RNDU), one_m) : one_m, MPFR_RNDU);
            if (mpfr_sgn(out->hi) < 0) mpfr_set_zero(out->hi, 1);
            miv_clear(&u_m); miv_clear(&v_m); miv_clear(&sp); miv_clear(&q_iv);
            mpfr_clears(hw, zq, one_m, (mpfr_ptr)0);
        } else {
            miv_set_d(out, 0.0, 1.0);
        }
        return R262_OK;
    }
    if (vi) {
        Miv uiv, diff, z, c1, c2; miv_init(&uiv, p); miv_init(&diff, p); miv_init(&z, p); miv_init(&c1, p); miv_init(&c2, p);
        miv_pt(&uiv, ud); miv_sub(&diff, &uiv, mu); miv_mul(&z, &diff, inv_sig, p);
        if (mpfr_nan_p(z.lo) || mpfr_nan_p(z.hi)) { miv_clear(&uiv); miv_clear(&diff); miv_clear(&z); miv_clear(&c1); miv_clear(&c2); return R262_ERR_INVALID_INPUT; }
        /* Direct positive upper tail Q(z) = Phi(-z) avoids 1 - (1 - eps) cancellation completely! */
        mpfr_t nz_hi, nz_lo; mpfr_inits2(p, nz_hi, nz_lo, (mpfr_ptr)0);
        mpfr_neg(nz_hi, z.hi, MPFR_RNDD); /* -z.hi <= -z => Phi(-z.hi) <= Q(z) */
        mpfr_neg(nz_lo, z.lo, MPFR_RNDU); /* -z.lo >= -z => Phi(-z.lo) >= Q(z) */
        miv_norm_cdf_pt(&c1, nz_hi, p);
        miv_norm_cdf_pt(&c2, nz_lo, p);
        mpfr_set(out->lo, c1.lo, MPFR_RNDD);
        mpfr_set(out->hi, c2.hi, MPFR_RNDU);
        if (mpfr_sgn(out->lo) < 0) mpfr_set_zero(out->lo, 1);
        if (mpfr_cmp_ui(out->hi, 1) > 0) mpfr_set_ui(out->hi, 1, MPFR_RNDU);
        mpfr_clears(nz_hi, nz_lo, (mpfr_ptr)0);
        miv_clear(&uiv); miv_clear(&diff); miv_clear(&z); miv_clear(&c1); miv_clear(&c2);
        return R262_OK;
    }
    if (ui) {
        Miv viv, diff, z, c1, c2; miv_init(&viv, p); miv_init(&diff, p); miv_init(&z, p); miv_init(&c1, p); miv_init(&c2, p);
        miv_pt(&viv, vd); miv_sub(&diff, &viv, mu); miv_mul(&z, &diff, inv_sig, p);
        miv_norm_cdf_pt(&c1, z.lo, p); miv_norm_cdf_pt(&c2, z.hi, p);
        mpfr_set(out->lo, c1.lo, MPFR_RNDD); mpfr_set(out->hi, c2.hi, MPFR_RNDU);
        miv_clear(&viv); miv_clear(&diff); miv_clear(&z); miv_clear(&c1); miv_clear(&c2);
        return R262_OK;
    }
    /* Finite slab [ud, vd]: evaluate at mu.lo and mu.hi + unimodal peak check */
    Miv uiv, viv, mpt, du, dv, zu, zv, cu, cv, pl, pr;
    miv_init(&uiv, p); miv_init(&viv, p); miv_init(&mpt, p); miv_init(&du, p); miv_init(&dv, p);
    miv_init(&zu, p); miv_init(&zv, p); miv_init(&cu, p); miv_init(&cv, p); miv_init(&pl, p); miv_init(&pr, p);
    miv_pt(&uiv, ud); miv_pt(&viv, vd);
    for (int pass = 0; pass < 2; ++pass) {
        Miv *dst = (pass == 0) ? &pl : &pr;
        if (pass == 0) { mpfr_set(mpt.lo, mu->lo, MPFR_RNDD); mpfr_set(mpt.hi, mu->lo, MPFR_RNDU); }
        else { mpfr_set(mpt.lo, mu->hi, MPFR_RNDD); mpfr_set(mpt.hi, mu->hi, MPFR_RNDU); }
        miv_sub(&du, &uiv, &mpt); miv_mul(&zu, &du, inv_sig, p);
        miv_sub(&dv, &viv, &mpt); miv_mul(&zv, &dv, inv_sig, p);
        Miv cu1, cu2, cv1, cv2; miv_init(&cu1, p); miv_init(&cu2, p); miv_init(&cv1, p); miv_init(&cv2, p);
        miv_norm_cdf_pt(&cu1, zu.lo, p); miv_norm_cdf_pt(&cu2, zu.hi, p);
        miv_norm_cdf_pt(&cv1, zv.lo, p); miv_norm_cdf_pt(&cv2, zv.hi, p);
        mpfr_sub(dst->lo, cv1.lo, cu2.hi, MPFR_RNDD); mpfr_sub(dst->hi, cv2.hi, cu1.lo, MPFR_RNDU);
        if (mpfr_sgn(dst->lo) < 0) mpfr_set_zero(dst->lo, 1);
        if (mpfr_cmp_ui(dst->hi, 1) > 0) mpfr_set_ui(dst->hi, 1, MPFR_RNDU);
        miv_clear(&cu1); miv_clear(&cu2); miv_clear(&cv1); miv_clear(&cv2);
    }
    mpfr_min(out->lo, pl.lo, pr.lo, MPFR_RNDD);
    Miv mid_iv; miv_init(&mid_iv, p);
    mpfr_add(mid_iv.lo, uiv.lo, viv.lo, MPFR_RNDD); mpfr_div_2ui(mid_iv.lo, mid_iv.lo, 1, MPFR_RNDD);
    mpfr_add(mid_iv.hi, uiv.hi, viv.hi, MPFR_RNDU); mpfr_div_2ui(mid_iv.hi, mid_iv.hi, 1, MPFR_RNDU);
    int le_mid = (mpfr_cmp(mu->hi, mid_iv.lo) <= 0);
    int ge_mid = (mpfr_cmp(mu->lo, mid_iv.hi) >= 0);
    miv_clear(&mid_iv);
    if (le_mid) mpfr_set(out->hi, pr.hi, MPFR_RNDU);
    else if (ge_mid) mpfr_set(out->hi, pl.hi, MPFR_RNDU);
    else {
        Miv hw, zpk, cpk; miv_init(&hw, p); miv_init(&zpk, p); miv_init(&cpk, p);
        mpfr_sub(hw.lo, viv.lo, uiv.hi, MPFR_RNDD); mpfr_sub(hw.hi, viv.hi, uiv.lo, MPFR_RNDU);
        mpfr_div_2ui(hw.lo, hw.lo, 1, MPFR_RNDD); mpfr_div_2ui(hw.hi, hw.hi, 1, MPFR_RNDU);
        miv_mul(&zpk, &hw, inv_sig, p);
        miv_norm_cdf_pt(&cpk, zpk.hi, p);
        mpfr_mul_ui(out->hi, cpk.hi, 2, MPFR_RNDU); mpfr_sub_ui(out->hi, out->hi, 1, MPFR_RNDU);
        if (mpfr_cmp_ui(out->hi, 1) > 0) mpfr_set_ui(out->hi, 1, MPFR_RNDU);
        miv_clear(&hw); miv_clear(&zpk); miv_clear(&cpk);
    }
    if (mpfr_cmp(out->lo, out->hi) > 0) mpfr_set(out->hi, out->lo, MPFR_RNDU);
    miv_clear(&uiv); miv_clear(&viv); miv_clear(&mpt); miv_clear(&du); miv_clear(&dv);
    miv_clear(&zu); miv_clear(&zv); miv_clear(&cu); miv_clear(&cv); miv_clear(&pl); miv_clear(&pr);
    return R262_OK;
}

static int miv_norm2d_grid(
    Miv *out, const double *u1, const double *v1, int n1, const double *u2, const double *v2, int n2,
    const Miv *m1, const Miv *m2, const Miv *v11, const Miv *c12, const Miv *v22, mpfr_prec_t p
) {
    Miv sig1, inv_sig1, one; miv_init(&sig1, p); miv_init(&inv_sig1, p); miv_init(&one, p); miv_pt(&one, 1.0);
    int rc = miv_sqrt(&sig1, v11); if (rc == R262_OK) rc = miv_div(&inv_sig1, &one, &sig1, p);
    Miv p1[R262_MAX_N1], p2[R262_MAX_N2];
    for (int i = 0; i < n1; ++i) miv_init(&p1[i], p);
    for (int i = 0; i < n2; ++i) miv_init(&p2[i], p);
    for (int i = 0; i < n1 && rc == R262_OK; ++i) rc = miv_norm_slab(&p1[i], u1[i], isinf(u1[i]) && u1[i] < 0, v1[i], isinf(v1[i]) && v1[i] > 0, m1, &inv_sig1, p);
    int is_diag = (mpfr_sgn(c12->lo) == 0 && mpfr_sgn(c12->hi) == 0);
    if (rc == R262_OK && is_diag) {
        Miv sig2, inv_sig2; miv_init(&sig2, p); miv_init(&inv_sig2, p);
        rc = miv_sqrt(&sig2, v22); if (rc == R262_OK) rc = miv_div(&inv_sig2, &one, &sig2, p);
        for (int i = 0; i < n2 && rc == R262_OK; ++i) rc = miv_norm_slab(&p2[i], u2[i], isinf(u2[i]) && u2[i] < 0, v2[i], isinf(v2[i]) && v2[i] > 0, m2, &inv_sig2, p);
        for (int i1 = 0; i1 < n1 && rc == R262_OK; ++i1)
            for (int i2 = 0; i2 < n2; ++i2) miv_mul(&out[i1 * n2 + i2], &p1[i1], &p2[i2], p);
        miv_clear(&sig2); miv_clear(&inv_sig2);
    } else if (rc == R262_OK) {
        Miv beta, c2, c2v1, vc, sc, isc, m2c, x1, dx, bdx;
        miv_init(&beta, p); miv_init(&c2, p); miv_init(&c2v1, p); miv_init(&vc, p); miv_init(&sc, p);
        miv_init(&isc, p); miv_init(&m2c, p); miv_init(&x1, p); miv_init(&dx, p); miv_init(&bdx, p);
        rc = miv_div(&beta, c12, v11, p); miv_sqr(&c2, c12, p);
        if (rc == R262_OK) rc = miv_div(&c2v1, &c2, v11, p);
        miv_sub(&vc, v22, &c2v1);
        if (rc == R262_OK) rc = miv_sqrt(&sc, &vc);
        if (rc == R262_OK) rc = miv_div(&isc, &one, &sc, p);
        int mf = mpfr_number_p(m1->lo) && mpfr_number_p(m1->hi) && mpfr_number_p(m2->lo) && mpfr_number_p(m2->hi);
        for (int i1 = 0; i1 < n1 && rc == R262_OK; ++i1) {
            int inf1 = (isinf(u1[i1]) && u1[i1] < 0) || (isinf(v1[i1]) && v1[i1] > 0);
            if (inf1 || !mf) miv_set_d(&m2c, -INFINITY, INFINITY);
            else { miv_set_d(&x1, u1[i1], v1[i1]); miv_sub(&dx, &x1, m1); miv_mul(&bdx, &beta, &dx, p); miv_add(&m2c, m2, &bdx); }
            for (int i2 = 0; i2 < n2 && rc == R262_OK; ++i2) {
                rc = miv_norm_slab(&p2[i2], u2[i2], isinf(u2[i2]) && u2[i2] < 0, v2[i2], isinf(v2[i2]) && v2[i2] > 0, &m2c, &isc, p);
                if (rc == R262_OK) miv_mul(&out[i1 * n2 + i2], &p1[i1], &p2[i2], p);
            }
        }
        miv_clear(&beta); miv_clear(&c2); miv_clear(&c2v1); miv_clear(&vc); miv_clear(&sc);
        miv_clear(&isc); miv_clear(&m2c); miv_clear(&x1); miv_clear(&dx); miv_clear(&bdx);
    }
    for (int i = 0; i < n1; ++i) miv_clear(&p1[i]);
    for (int i = 0; i < n2; ++i) miv_clear(&p2[i]);
    miv_clear(&sig1); miv_clear(&inv_sig1); miv_clear(&one);
    return rc;
}

static int miv_knap_eval(Miv *out, int n, const Miv *v, const Miv *p_arr, mpfr_prec_t p) {
    KnapItem il[R262_MAX_CELLS_2D], ih[R262_MAX_CELLS_2D];
    for (int i = 0; i < n; ++i) {
        il[i].idx = i; il[i].val = mpfr_get_d(v[i].lo, MPFR_RNDD);
        ih[i].idx = i; ih[i].val = mpfr_get_d(v[i].hi, MPFR_RNDU);
    }
    sort_items(il, n); sort_items(ih, n);
    double slo = 0.0; for (int i = 0; i < n; ++i) slo += mpfr_get_d(p_arr[i].lo, MPFR_RNDD);
    double rem = 1.0 - slo; if (rem < 0.0) rem = 0.0;
    double r1 = rem; int kmin = il[n - 1].idx;
    for (int r = 0; r < n; ++r) { int idx = il[r].idx; double cap = mpfr_get_d(p_arr[idx].hi, MPFR_RNDU) - mpfr_get_d(p_arr[idx].lo, MPFR_RNDD); if (r1 <= cap + 1e-16) { kmin = idx; break; } r1 -= cap; }
    double r2 = rem; int kmax = ih[0].idx;
    for (int r = n - 1; r >= 0; --r) { int idx = ih[r].idx; double cap = mpfr_get_d(p_arr[idx].hi, MPFR_RNDU) - mpfr_get_d(p_arr[idx].lo, MPFR_RNDD); if (r2 <= cap + 1e-16) { kmax = idx; break; } r2 -= cap; }
    Miv laml, lamh, diff, term; miv_init(&laml, p); miv_init(&lamh, p); miv_init(&diff, p); miv_init(&term, p);
    mpfr_set(laml.lo, v[kmin].lo, MPFR_RNDD); mpfr_set(laml.hi, v[kmin].lo, MPFR_RNDU);
    mpfr_set(lamh.lo, v[kmax].hi, MPFR_RNDD); mpfr_set(lamh.hi, v[kmax].hi, MPFR_RNDU);
    mpfr_set(out->lo, laml.lo, MPFR_RNDD); mpfr_set(out->hi, lamh.hi, MPFR_RNDU);
    for (int i = 0; i < n; ++i) {
        miv_sub(&diff, &v[i], &laml); miv_mul(&term, &diff, &p_arr[i], p); mpfr_add(out->lo, out->lo, term.lo, MPFR_RNDD);
        miv_sub(&diff, &v[i], &lamh); miv_mul(&term, &diff, &p_arr[i], p); mpfr_add(out->hi, out->hi, term.hi, MPFR_RNDU);
    }
    miv_clear(&laml); miv_clear(&lamh); miv_clear(&diff); miv_clear(&term);
    return R262_OK;
}

__attribute__((noinline))
static double r267_2d_boundary_qlo_upward_body(
    const double *Am, const double *cm, const double *Cm, const double *dm,
    double up1j, double vp1j, double up2j, double vp2j,
    double y0d, double y1d, double d1_a, double d1_b, double d2_a, double d2_b, double trS_hi
) {
    Fiv mp0 = fiv_add_ext(fiv_add_ext(fiv_mul_ext(Am[0], up1j, vp1j), fiv_mul_ext(Am[1], up2j, vp2j)), fiv_pt(cm[0]));
    Fiv mp1 = fiv_add_ext(fiv_add_ext(fiv_mul_ext(Am[2], up1j, vp1j), fiv_mul_ext(Am[3], up2j, vp2j)), fiv_pt(cm[1]));
    Fiv y0f = fiv_sub(fiv_pt(y0d), fiv_make(d1_a, d1_b));
    Fiv y1f = fiv_sub(fiv_pt(y1d), fiv_make(d2_a, d2_b));
    Fiv e0 = fiv_sub_ext(fiv_sub(y0f, fiv_pt(dm[0])), fiv_add_ext(fiv_mul_ext(Cm[0], -mp0.nl, mp0.hi), fiv_mul_ext(Cm[1], -mp1.nl, mp1.hi)));
    Fiv e1 = fiv_sub_ext(fiv_sub(y1f, fiv_pt(dm[1])), fiv_add_ext(fiv_mul_ext(Cm[2], -mp0.nl, mp0.hi), fiv_mul_ext(Cm[3], -mp1.nl, mp1.hi)));
    double d0_lo = fiv_dist0_dn(e0), d1_lo = fiv_dist0_dn(e1);
    double d2_sum_dn = -(((-d0_lo) * d0_lo) + ((-d1_lo) * d1_lo));
    return (trS_hi > 0.0 && d2_sum_dn > 0.0) ? -((-d2_sum_dn) / trS_hi) : 0.0;
}

static int r267_audit_1d_partition_2d(int n, const double *u, const double *v) {
    if (n < 3 || !u || !v) return R262_ERR_INVALID_INPUT;
    if (!(isinf(u[0]) && u[0] < 0.0)) return R262_ERR_INVALID_INPUT;
    if (!(isinf(v[n - 1]) && v[n - 1] > 0.0)) return R262_ERR_INVALID_INPUT;
    for (int i = 0; i < n; ++i) {
        if (isnan(u[i]) || isnan(v[i])) return R262_ERR_INVALID_INPUT;
        if (i > 0 && !isfinite(u[i])) return R262_ERR_INVALID_INPUT;
        if (i < n - 1 && !isfinite(v[i])) return R262_ERR_INVALID_INPUT;
        if (!(u[i] < v[i])) return R262_ERR_INVALID_INPUT;
        if (i + 1 < n && v[i] != u[i + 1]) return R262_ERR_INVALID_INPUT;
    }
    return R262_OK;
}

static int r267_check_spd_2x2(const double *M) {
    for (int i = 0; i < 4; ++i) if (!isfinite(M[i])) return 0;
    if (M[1] != M[2]) return 0;
    if (!(M[0] > 0.0 && M[3] > 0.0)) return 0;
    double det = M[0] * M[3] - M[1] * M[1];
    return (isfinite(det) && det > 0.0);
}

static int r267_validate_2d_inputs(
    const R262Model2D *model, const R262RiskSpec *risk, const double *y_seq, int T,
    const int *n1_step, const double *u1_all, const double *v1_all,
    const int *n2_step, const double *u2_all, const double *v2_all,
    double s_a, double s_b, double d1_a, double d1_b, double d2_a, double d2_b,
    int target_action
) {
    int K = model->K, A = risk->num_actions;
    if (K < 2 || K > R262_MAX_K || A < 2 || A > R262_MAX_A || T < 1 || T > R262_MAX_T || risk->K != K) return R262_ERR_INVALID_INPUT;
    if (target_action < -1 || target_action >= A) return R262_ERR_INVALID_INPUT;
    if (!isfinite(s_a) || !isfinite(s_b) || s_a <= 0.0 || s_a > s_b) return R262_ERR_INVALID_INPUT;
    if (!isfinite(d1_a) || !isfinite(d1_b) || d1_a > d1_b) return R262_ERR_INVALID_INPUT;
    if (!isfinite(d2_a) || !isfinite(d2_b) || d2_a > d2_b) return R262_ERR_INVALID_INPUT;
    if (!isfinite(model->mu0[0]) || !isfinite(model->mu0[1]) || !r267_check_spd_2x2(model->Sig0)) return R262_ERR_INVALID_INPUT;
    double pz_sum = 0.0;
    for (int m = 0; m < K; ++m) {
        for (int i = 0; i < 4; ++i) {
            if (!isfinite(model->A[m * 4 + i]) || !isfinite(model->C[m * 4 + i])) return R262_ERR_INVALID_INPUT;
        }
        for (int i = 0; i < 2; ++i) {
            if (!isfinite(model->c[m * 2 + i]) || !isfinite(model->d[m * 2 + i])) return R262_ERR_INVALID_INPUT;
        }
        if (!r267_check_spd_2x2(&model->Q[m * 4]) || !r267_check_spd_2x2(&model->R[m * 4])) return R262_ERR_INVALID_INPUT;
        if (!isfinite(model->p_z0[m]) || model->p_z0[m] < 0.0) return R262_ERR_INVALID_INPUT;
        pz_sum += model->p_z0[m];
    }
    if (!(pz_sum > 0.0) || !isfinite(pz_sum)) return R262_ERR_INVALID_INPUT;
    int k_rows = model->has_markov_memory ? K : 1;
    for (int kp = 0; kp < k_rows; ++kp) {
        for (int m = 0; m < K; ++m) {
            int idx = kp * R262_MAX_K + m;
            if (!isfinite(model->kappa1[idx]) || !isfinite(model->kappa2[idx]) || !isfinite(model->b_gate[idx]))
                return R262_ERR_INVALID_INPUT;
        }
    }
    for (int a = 0; a < A; ++a) for (int m = 0; m < K; ++m) {
        if (!isfinite(risk->loss[a * R262_MAX_K + m])) return R262_ERR_INVALID_INPUT;
    }
    for (int t = 0; t < T; ++t) {
        if (!isfinite(y_seq[2 * t]) || !isfinite(y_seq[2 * t + 1])) return R262_ERR_INVALID_INPUT;
        if (model->has_aux_rb) {
            for (int m = 0; m < K; ++m) {
                double lo = model->aux_w_lo[t * R262_MAX_K + m], hi = model->aux_w_hi[t * R262_MAX_K + m];
                if (!isfinite(lo) || !isfinite(hi) || lo < 0.0 || lo > hi) return R262_ERR_INVALID_INPUT;
            }
        }
    }
    int c1 = 0, c2 = 0;
    for (int t = 0; t < T; ++t) {
        if (n1_step[t] < 3 || n1_step[t] > R262_MAX_N1 || n2_step[t] < 3 || n2_step[t] > R262_MAX_N2) return R262_ERR_INVALID_INPUT;
        if (n1_step[t] * n2_step[t] > R262_MAX_CELLS_2D) return R262_ERR_INVALID_INPUT;
        if (r267_audit_1d_partition_2d(n1_step[t], u1_all + c1, v1_all + c1) != R262_OK) return R262_ERR_INVALID_INPUT;
        if (r267_audit_1d_partition_2d(n2_step[t], u2_all + c2, v2_all + c2) != R262_OK) return R262_ERR_INVALID_INPUT;
        c1 += n1_step[t]; c2 += n2_step[t];
    }
    return R262_OK;
}

static int miv_audit_simplex(const Miv *p_arr, int n, mpfr_prec_t prec, long long *sc) {
    mpfr_t sl, sh; mpfr_inits2(prec, sl, sh, (mpfr_ptr)0);
    mpfr_set_zero(sl, 1); mpfr_set_zero(sh, 1);
    int rc = R262_OK;
    for (int i = 0; i < n; ++i) {
        if (!mpfr_number_p(p_arr[i].lo) || !mpfr_number_p(p_arr[i].hi) ||
            mpfr_sgn(p_arr[i].lo) < 0 || mpfr_cmp_ui(p_arr[i].hi, 1) > 0 ||
            mpfr_cmp(p_arr[i].lo, p_arr[i].hi) > 0) {
            rc = R262_ERR_SIMPLEX; break;
        }
        mpfr_add(sl, sl, p_arr[i].lo, MPFR_RNDD);
        mpfr_add(sh, sh, p_arr[i].hi, MPFR_RNDU);
    }
    if (rc == R262_OK && (mpfr_cmp_ui(sl, 1) > 0 || mpfr_cmp_ui(sh, 1) < 0)) rc = R262_ERR_SIMPLEX;
    mpfr_clears(sl, sh, (mpfr_ptr)0);
    if (sc) (*sc)++;
    return rc;
}

static int verify_2d_mpfr_core(
    const R262Model2D *model, const R262RiskSpec *risk, const double *y_seq, int T,
    const int *n1_step, const double *u1_all, const double *v1_all,
    const int *n2_step, const double *u2_all, const double *v2_all,
    double s_a, double s_b, double d1_a, double d1_b, double d2_a, double d2_b,
    int target_action, R262Result2D *out_res
) {
    r262_warmup_tables();
    double t0 = now_ms();
    const mpfr_prec_t p = 128;
    int K = model->K, A = risk->num_actions;
    int off1[R262_MAX_T], off2[R262_MAX_T], ntot[R262_MAX_T], max_n = 0, c1 = 0, c2 = 0;
    for (int t = 0; t < T; ++t) {
        ntot[t] = n1_step[t] * n2_step[t]; if (ntot[t] > max_n) max_n = ntot[t];
        off1[t] = c1; c1 += n1_step[t]; off2[t] = c2; c2 += n2_step[t];
    }
    mpfr_clear_nanflag();
    long long sc = 0;
    int rc = R262_OK;
    Miv s_iv, d1_iv, d2_iv, one; miv_init(&s_iv, p); miv_init(&d1_iv, p); miv_init(&d2_iv, p); miv_init(&one, p);
    miv_set_d(&s_iv, s_a, s_b); miv_set_d(&d1_iv, d1_a, d1_b); miv_set_d(&d2_iv, d2_a, d2_b); miv_pt(&one, 1.0);

    Miv pz0[R262_MAX_K], ptot; miv_init(&ptot, p); miv_pt(&ptot, 0.0);
    for (int k = 0; k < K; ++k) { miv_init(&pz0[k], p); Miv t; miv_init(&t, p); miv_pt(&t, model->p_z0[k]); miv_add(&ptot, &ptot, &t); miv_clear(&t); }
    for (int k = 0; k < K && rc == R262_OK; ++k) { Miv t; miv_init(&t, p); miv_pt(&t, model->p_z0[k]); rc = miv_div(&pz0[k], &t, &ptot, p); miv_clear(&t); if (mpfr_sgn(pz0[k].lo) < 0) mpfr_set_zero(pz0[k].lo, 1); if (mpfr_cmp_ui(pz0[k].hi, 1) > 0) mpfr_set_ui(pz0[k].hi, 1, MPFR_RNDU); }
    if (rc == R262_OK) rc = miv_audit_simplex(pz0, K, p, &sc);
    miv_clear(&ptot);

    Miv *p_x0 = (Miv *)malloc((size_t)ntot[0] * sizeof(Miv));
    for (int i = 0; i < ntot[0]; ++i) miv_init(&p_x0[i], p);
    {
        Miv mu0, mu1, s00, s01, s11; miv_init(&mu0, p); miv_init(&mu1, p); miv_init(&s00, p); miv_init(&s01, p); miv_init(&s11, p);
        miv_pt(&mu0, model->mu0[0]); miv_pt(&mu1, model->mu0[1]); miv_pt(&s00, model->Sig0[0]); miv_pt(&s01, model->Sig0[1]); miv_pt(&s11, model->Sig0[3]);
        if (rc == R262_OK) rc = miv_norm2d_grid(p_x0, u1_all, v1_all, n1_step[0], u2_all, v2_all, n2_step[0], &mu0, &mu1, &s00, &s01, &s11, p);
        if (rc == R262_OK) rc = miv_audit_simplex(p_x0, ntot[0], p, &sc);
        miv_clear(&mu0); miv_clear(&mu1); miv_clear(&s00); miv_clear(&s01); miv_clear(&s11);
    }

    int k_rows = model->has_markov_memory ? K : 1;
    Miv **pi_step = (Miv **)calloc((size_t)T, sizeof(Miv *));
    Miv **W_step  = (Miv **)calloc((size_t)T, sizeof(Miv *));
    Miv **P_step  = (Miv **)calloc((size_t)T, sizeof(Miv *));

    for (int t = 0; t < T && rc == R262_OK; ++t) {
        int tp = (t == 0) ? 0 : (t - 1);
        int np1 = n1_step[tp], np2 = n2_step[tp], np = ntot[tp];
        int nc1 = n1_step[t],  nc2 = n2_step[t],  nc = ntot[t];
        const double *up1 = u1_all + off1[tp], *vp1 = v1_all + off1[tp], *up2 = u2_all + off2[tp], *vp2 = v2_all + off2[tp];
        const double *uc1 = u1_all + off1[t],  *vc1 = v1_all + off1[t],  *uc2 = u2_all + off2[t],  *vc2 = v2_all + off2[t];

        size_t szp = (size_t)k_rows * (size_t)np * (size_t)K, szw = (size_t)K * (size_t)np, szP = szw * (size_t)nc;
        pi_step[t] = (Miv *)malloc(szp * sizeof(Miv)); for (size_t i = 0; i < szp; ++i) miv_init(&pi_step[t][i], p);
        W_step[t]  = (Miv *)malloc(szw * sizeof(Miv)); for (size_t i = 0; i < szw; ++i) miv_init(&W_step[t][i], p);
        P_step[t]  = (Miv *)malloc(szP * sizeof(Miv)); for (size_t i = 0; i < szP; ++i) miv_init(&P_step[t][i], p);

        for (int kp = 0; kp < k_rows; ++kp) {
            for (int j1 = 0; j1 < np1; ++j1) for (int j2 = 0; j2 < np2; ++j2) {
                int j = j1 * np2 + j2;
                int inf1 = (isinf(up1[j1]) && up1[j1] < 0) || (isinf(vp1[j1]) && vp1[j1] > 0);
                int inf2 = (isinf(up2[j2]) && up2[j2] < 0) || (isinf(vp2[j2]) && vp2[j2] > 0);
                for (int m = 0; m < K; ++m) {
                    size_t pidx = ((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m;
                    if (inf1 || inf2) { miv_set_d(&pi_step[t][pidx], 0.0, 1.0); continue; }
                    Miv sum, x1, x2, dk1, dk2, db, t1, t2, df, ex;
                    miv_init(&sum, p); miv_init(&x1, p); miv_init(&x2, p); miv_init(&dk1, p); miv_init(&dk2, p);
                    miv_init(&db, p); miv_init(&t1, p); miv_init(&t2, p); miv_init(&df, p); miv_init(&ex, p);
                    miv_pt(&sum, 1.0); miv_set_d(&x1, up1[j1], vp1[j1]); miv_set_d(&x2, up2[j2], vp2[j2]);
                    for (int r = 0; r < K; ++r) {
                        if (r == m) continue;
                        { Miv ta, tb; miv_init(&ta, p); miv_init(&tb, p);
                          miv_pt(&ta, model->kappa1[kp * R262_MAX_K + r]); miv_pt(&tb, model->kappa1[kp * R262_MAX_K + m]); miv_sub(&dk1, &ta, &tb);
                          miv_pt(&ta, model->kappa2[kp * R262_MAX_K + r]); miv_pt(&tb, model->kappa2[kp * R262_MAX_K + m]); miv_sub(&dk2, &ta, &tb);
                          miv_pt(&ta, model->b_gate[kp * R262_MAX_K + r]); miv_pt(&tb, model->b_gate[kp * R262_MAX_K + m]); miv_sub(&db, &ta, &tb);
                          miv_clear(&ta); miv_clear(&tb); }
                        miv_mul(&t1, &dk1, &x1, p); miv_mul(&t2, &dk2, &x2, p);
                        miv_add(&df, &t1, &t2); miv_add(&df, &df, &db);
                        miv_exp(&ex, &df); miv_add(&sum, &sum, &ex);
                    }
                    if (rc == R262_OK) rc = miv_div(&pi_step[t][pidx], &one, &sum, p);
                    if (mpfr_sgn(pi_step[t][pidx].lo) < 0) mpfr_set_zero(pi_step[t][pidx].lo, 1);
                    if (mpfr_cmp_ui(pi_step[t][pidx].hi, 1) > 0) mpfr_set_ui(pi_step[t][pidx].hi, 1, MPFR_RNDU);
                    miv_clear(&sum); miv_clear(&x1); miv_clear(&x2); miv_clear(&dk1); miv_clear(&dk2);
                    miv_clear(&db); miv_clear(&t1); miv_clear(&t2); miv_clear(&df); miv_clear(&ex);
                }
                if (rc == R262_OK) rc = miv_audit_simplex(&pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K], K, p, &sc);
            }
        }

        Miv y0, y1, yt0, yt1; miv_init(&y0, p); miv_init(&y1, p); miv_init(&yt0, p); miv_init(&yt1, p);
        miv_pt(&yt0, y_seq[2 * t]); miv_pt(&yt1, y_seq[2 * t + 1]);
        miv_sub(&y0, &yt0, &d1_iv); miv_sub(&y1, &yt1, &d2_iv);
        miv_clear(&yt0); miv_clear(&yt1);

        for (int m = 0; m < K && rc == R262_OK; ++m) {
            const double *Am = &model->A[m * 4], *cm = &model->c[m * 2], *Qm = &model->Q[m * 4];
            const double *Cm = &model->C[m * 4], *dm = &model->d[m * 2], *Rm = &model->R[m * 4];
            Miv A00,A01,A10,A11,c0,c1v,Q00,Q01,Q11,C00,C01,C10,C11,d0,d1v,R00,R01,R11,sR00,sR01,sR11;
            Miv QCT00,QCT01,QCT10,QCT11,S00,S01,S11,detS,idetS,sqd,nc_iv,Si00,Si01,Si11;
            Miv K00,K01,K10,K11,M00,M01,M10,M11,Ps00,Ps01,Ps11,ymd0,ymd1,Ky0,Ky1,aux_w,t1,t2;
            #define MI(v) miv_init(&v, p)
            MI(A00);MI(A01);MI(A10);MI(A11);MI(c0);MI(c1v);MI(Q00);MI(Q01);MI(Q11);
            MI(C00);MI(C01);MI(C10);MI(C11);MI(d0);MI(d1v);MI(R00);MI(R01);MI(R11);MI(sR00);MI(sR01);MI(sR11);
            MI(QCT00);MI(QCT01);MI(QCT10);MI(QCT11);MI(S00);MI(S01);MI(S11);MI(detS);MI(idetS);MI(sqd);MI(nc_iv);
            MI(Si00);MI(Si01);MI(Si11);MI(K00);MI(K01);MI(K10);MI(K11);MI(M00);MI(M01);MI(M10);MI(M11);
            MI(Ps00);MI(Ps01);MI(Ps11);MI(ymd0);MI(ymd1);MI(Ky0);MI(Ky1);MI(aux_w);MI(t1);MI(t2);
            miv_pt(&A00,Am[0]);miv_pt(&A01,Am[1]);miv_pt(&A10,Am[2]);miv_pt(&A11,Am[3]);miv_pt(&c0,cm[0]);miv_pt(&c1v,cm[1]);
            miv_pt(&Q00,Qm[0]);miv_pt(&Q01,Qm[1]);miv_pt(&Q11,Qm[3]);miv_pt(&C00,Cm[0]);miv_pt(&C01,Cm[1]);miv_pt(&C10,Cm[2]);miv_pt(&C11,Cm[3]);
            miv_pt(&d0,dm[0]);miv_pt(&d1v,dm[1]);miv_pt(&R00,Rm[0]);miv_pt(&R01,Rm[1]);miv_pt(&R11,Rm[3]);
            miv_mul(&sR00,&s_iv,&R00,p);miv_mul(&sR01,&s_iv,&R01,p);miv_mul(&sR11,&s_iv,&R11,p);

            miv_mul(&t1,&Q00,&C00,p);miv_mul(&t2,&Q01,&C01,p);miv_add(&QCT00,&t1,&t2);
            miv_mul(&t1,&Q00,&C10,p);miv_mul(&t2,&Q01,&C11,p);miv_add(&QCT01,&t1,&t2);
            miv_mul(&t1,&Q01,&C00,p);miv_mul(&t2,&Q11,&C01,p);miv_add(&QCT10,&t1,&t2);
            miv_mul(&t1,&Q01,&C10,p);miv_mul(&t2,&Q11,&C11,p);miv_add(&QCT11,&t1,&t2);

            miv_mul(&t1,&C00,&QCT00,p);miv_mul(&t2,&C01,&QCT10,p);miv_add(&S00,&t1,&t2);miv_add(&S00,&S00,&sR00);
            miv_mul(&t1,&C00,&QCT01,p);miv_mul(&t2,&C01,&QCT11,p);miv_add(&S01,&t1,&t2);miv_add(&S01,&S01,&sR01);
            miv_mul(&t1,&C10,&QCT01,p);miv_mul(&t2,&C11,&QCT11,p);miv_add(&S11,&t1,&t2);miv_add(&S11,&S11,&sR11);

            miv_mul(&t1,&S00,&S11,p);miv_sqr(&t2,&S01,p);miv_sub(&detS,&t1,&t2);
            if (rc == R262_OK) rc = miv_div(&idetS,&one,&detS,p); if (rc == R262_OK) rc = miv_sqrt(&sqd,&detS); miv_mul(&t1,&g_tab.m_two_pi,&sqd,p); if (rc == R262_OK) rc = miv_div(&nc_iv,&one,&t1,p);
            miv_mul(&Si00,&S11,&idetS,p);miv_neg(&t1,&S01,p);miv_mul(&Si01,&t1,&idetS,p);miv_mul(&Si11,&S00,&idetS,p);

            miv_mul(&t1,&QCT00,&Si00,p);miv_mul(&t2,&QCT01,&Si01,p);miv_add(&K00,&t1,&t2);
            miv_mul(&t1,&QCT00,&Si01,p);miv_mul(&t2,&QCT01,&Si11,p);miv_add(&K01,&t1,&t2);
            miv_mul(&t1,&QCT10,&Si00,p);miv_mul(&t2,&QCT11,&Si01,p);miv_add(&K10,&t1,&t2);
            miv_mul(&t1,&QCT10,&Si01,p);miv_mul(&t2,&QCT11,&Si11,p);miv_add(&K11,&t1,&t2);

            miv_mul(&t1,&K00,&C00,p);miv_mul(&t2,&K01,&C10,p);miv_add(&t1,&t1,&t2);miv_sub(&M00,&one,&t1);
            miv_mul(&t1,&K00,&C01,p);miv_mul(&t2,&K01,&C11,p);miv_add(&t1,&t1,&t2);miv_neg(&M01,&t1,p);
            miv_mul(&t1,&K10,&C00,p);miv_mul(&t2,&K11,&C10,p);miv_add(&t1,&t1,&t2);miv_neg(&M10,&t1,p);
            miv_mul(&t1,&K10,&C01,p);miv_mul(&t2,&K11,&C11,p);miv_add(&t1,&t1,&t2);miv_sub(&M11,&one,&t1);

            miv_mul(&t1,&M00,&Q00,p);miv_mul(&t2,&M01,&Q01,p);miv_add(&Ps00,&t1,&t2);
            miv_mul(&t1,&M00,&Q01,p);miv_mul(&t2,&M01,&Q11,p);miv_add(&Ps01,&t1,&t2);
            miv_mul(&t1,&M10,&Q01,p);miv_mul(&t2,&M11,&Q11,p);miv_add(&Ps11,&t1,&t2);
            if (Qm[1] == 0.0 && Rm[1] == 0.0 && Cm[1] == 0.0 && Cm[2] == 0.0) miv_pt(&Ps01, 0.0);

            miv_sub(&ymd0,&y0,&d0); miv_sub(&ymd1,&y1,&d1v);
            miv_mul(&t1,&K00,&ymd0,p);miv_mul(&t2,&K01,&ymd1,p);miv_add(&Ky0,&t1,&t2);
            miv_mul(&t1,&K10,&ymd0,p);miv_mul(&t2,&K11,&ymd1,p);miv_add(&Ky1,&t1,&t2);
            if (model->has_aux_rb) miv_set_d(&aux_w, model->aux_w_lo[t * R262_MAX_K + m], model->aux_w_hi[t * R262_MAX_K + m]);
            else miv_pt(&aux_w, 1.0);

            for (int j1 = 0; j1 < np1 && rc == R262_OK; ++j1) {
                int inf1 = (isinf(up1[j1]) && up1[j1] < 0) || (isinf(vp1[j1]) && vp1[j1] > 0);
                for (int j2 = 0; j2 < np2 && rc == R262_OK; ++j2) {
                    int inf2 = (isinf(up2[j2]) && up2[j2] < 0) || (isinf(vp2[j2]) && vp2[j2] > 0);
                    int j = j1 * np2 + j2;
                    Miv ms0, ms1, wv; miv_init(&ms0, p); miv_init(&ms1, p); miv_init(&wv, p);
                    if (inf1 || inf2) {
                        /* Match exact extended-interval half-line bound on boundary cells */
                        mpfr_t trS_m; mpfr_init2(trS_m, p);
                        mpfr_add(trS_m, S00.hi, S11.hi, MPFR_RNDU);
                        double trS_hi = mpfr_get_d(trS_m, MPFR_RNDU);
                        mpfr_clear(trS_m);
                        int srm = fegetround();
                        double q_lo = 0.0;
                        if (fesetround(FE_UPWARD) == 0) {
                            __asm__ __volatile__("" ::: "memory");
                            q_lo = r267_2d_boundary_qlo_upward_body(Am, cm, Cm, dm, up1[j1], vp1[j1], up2[j2], vp2[j2], y_seq[2*t], y_seq[2*t+1], d1_a, d1_b, d2_a, d2_b, trS_hi);
                            __asm__ __volatile__("" ::: "memory");
                            fesetround(srm);
                        }

                        miv_set_d(&ms0, -INFINITY, INFINITY); miv_set_d(&ms1, -INFINITY, INFINITY);
                        mpfr_t ex_h, arg_h; mpfr_inits2(p, ex_h, arg_h, (mpfr_ptr)0);
                        mpfr_set_d(arg_h, -0.5 * q_lo, MPFR_RNDU);
                        mpfr_exp(ex_h, arg_h, MPFR_RNDU);
                        mpfr_set_zero(wv.lo, 1); mpfr_mul(wv.hi, nc_iv.hi, ex_h, MPFR_RNDU);
                        mpfr_clears(ex_h, arg_h, (mpfr_ptr)0);
                    } else {
                        Miv x0i,x1i,mp0,mp1,e0,e1,e02,e12,e01,qf,arg,ex;
                        MI(x0i);MI(x1i);MI(mp0);MI(mp1);MI(e0);MI(e1);MI(e02);MI(e12);MI(e01);MI(qf);MI(arg);MI(ex);
                        miv_set_d(&x0i, up1[j1], vp1[j1]); miv_set_d(&x1i, up2[j2], vp2[j2]);
                        miv_mul(&t1,&A00,&x0i,p);miv_mul(&t2,&A01,&x1i,p);miv_add(&mp0,&t1,&t2);miv_add(&mp0,&mp0,&c0);
                        miv_mul(&t1,&A10,&x0i,p);miv_mul(&t2,&A11,&x1i,p);miv_add(&mp1,&t1,&t2);miv_add(&mp1,&mp1,&c1v);
                        miv_mul(&t1,&M00,&mp0,p);miv_mul(&t2,&M01,&mp1,p);miv_add(&ms0,&t1,&t2);miv_add(&ms0,&ms0,&Ky0);
                        miv_mul(&t1,&M10,&mp0,p);miv_mul(&t2,&M11,&mp1,p);miv_add(&ms1,&t1,&t2);miv_add(&ms1,&ms1,&Ky1);
                        miv_mul(&t1,&C00,&mp0,p);miv_mul(&t2,&C01,&mp1,p);miv_add(&t1,&t1,&t2);miv_sub(&e0,&ymd0,&t1);
                        miv_mul(&t1,&C10,&mp0,p);miv_mul(&t2,&C11,&mp1,p);miv_add(&t1,&t1,&t2);miv_sub(&e1,&ymd1,&t1);
                        miv_sqr(&e02,&e0,p);miv_sqr(&e12,&e1,p);miv_mul(&e01,&e0,&e1,p);
                        miv_mul(&t1,&Si00,&e02,p);miv_mul(&t2,&Si11,&e12,p);miv_add(&qf,&t1,&t2);
                        miv_mul(&t1,&Si01,&e01,p);mpfr_mul_ui(t1.lo,t1.lo,2,MPFR_RNDD);mpfr_mul_ui(t1.hi,t1.hi,2,MPFR_RNDU);
                        miv_add(&qf,&qf,&t1);
                        if (mpfr_sgn(qf.lo) < 0) mpfr_set_zero(qf.lo, 1);
                        mpfr_mul_d(arg.lo, qf.hi, -0.5, MPFR_RNDD); mpfr_mul_d(arg.hi, qf.lo, -0.5, MPFR_RNDU);
                        miv_exp(&ex, &arg); miv_mul(&wv, &nc_iv, &ex, p);
                        miv_clear(&x0i);miv_clear(&x1i);miv_clear(&mp0);miv_clear(&mp1);miv_clear(&e0);miv_clear(&e1);
                        miv_clear(&e02);miv_clear(&e12);miv_clear(&e01);miv_clear(&qf);miv_clear(&arg);miv_clear(&ex);
                    }
                    miv_mul(&W_step[t][m * np + j], &wv, &aux_w, p);
                    size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                    if (rc == R262_OK) rc = miv_norm2d_grid(&P_step[t][row_off], uc1, vc1, nc1, uc2, vc2, nc2, &ms0, &ms1, &Ps00, &Ps01, &Ps11, p);
                    if (rc == R262_OK) rc = miv_audit_simplex(&P_step[t][row_off], nc, p, &sc);
                    miv_clear(&ms0); miv_clear(&ms1); miv_clear(&wv);
                }
            }
            #define MC(v) miv_clear(&v)
            MC(A00);MC(A01);MC(A10);MC(A11);MC(c0);MC(c1v);MC(Q00);MC(Q01);MC(Q11);
            MC(C00);MC(C01);MC(C10);MC(C11);MC(d0);MC(d1v);MC(R00);MC(R01);MC(R11);MC(sR00);MC(sR01);MC(sR11);
            MC(QCT00);MC(QCT01);MC(QCT10);MC(QCT11);MC(S00);MC(S01);MC(S11);MC(detS);MC(idetS);MC(sqd);MC(nc_iv);
            MC(Si00);MC(Si01);MC(Si11);MC(K00);MC(K01);MC(K10);MC(K11);MC(M00);MC(M01);MC(M10);MC(M11);
            MC(Ps00);MC(Ps01);MC(Ps11);MC(ymd0);MC(ymd1);MC(Ky0);MC(Ky1);MC(aux_w);MC(t1);MC(t2);
            #undef MI
            #undef MC
        }
        miv_clear(&y0); miv_clear(&y1);
    }

    Miv *V_cur = (Miv *)malloc((size_t)K * (size_t)max_n * sizeof(Miv));
    Miv *V_nxt = (Miv *)malloc((size_t)K * (size_t)max_n * sizeof(Miv));
    for (size_t i = 0; i < (size_t)K * (size_t)max_n; ++i) { miv_init(&V_cur[i], p); miv_init(&V_nxt[i], p); }
    Miv H_fin[R262_MAX_A][R262_MAX_A];
    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) { miv_init(&H_fin[a][b], p); miv_pt(&H_fin[a][b], 0.0); }

    for (int a = 0; a < A && rc == R262_OK; ++a) {
        for (int b = 0; b < A && rc == R262_OK; ++b) {
            if (a == b) { out_res->H_lo[a * R262_MAX_A + b] = 0.0; out_res->H_hi[a * R262_MAX_A + b] = 0.0; continue; }
            if (target_action >= 0 && a != target_action) continue;
            if (target_action < 0 && b < a) continue;
            int n_term = ntot[T - 1];
            for (int m = 0; m < K; ++m) {
                Miv lb_iv, la_iv, dl_iv; miv_init(&lb_iv, p); miv_init(&la_iv, p); miv_init(&dl_iv, p); miv_pt(&lb_iv, risk->loss[b * R262_MAX_K + m]); miv_pt(&la_iv, risk->loss[a * R262_MAX_K + m]); miv_sub(&dl_iv, &lb_iv, &la_iv);
                for (int i = 0; i < n_term; ++i) miv_set(&V_cur[m * n_term + i], &dl_iv);
                miv_clear(&lb_iv); miv_clear(&la_iv); miv_clear(&dl_iv);
            }
            for (int t = T - 1; t >= 0; --t) {
                int np = ntot[(t == 0) ? 0 : (t - 1)], nc = ntot[t];
                for (int m = 0; m < K; ++m) for (int j = 0; j < np; ++j) {
                    Miv sl; miv_init(&sl, p);
                    size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                    miv_knap_eval(&sl, nc, &V_cur[m * nc], &P_step[t][row_off], p);
                    miv_mul(&V_nxt[m * np + j], &W_step[t][m * np + j], &sl, p);
                    miv_clear(&sl);
                }
                for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                    Miv mv[R262_MAX_K], pr[R262_MAX_K];
                    for (int m = 0; m < K; ++m) {
                        miv_init(&mv[m], p); miv_init(&pr[m], p);
                        miv_set(&mv[m], &V_nxt[m * np + j]);
                        miv_set(&pr[m], &pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m]);
                    }
                    miv_knap_eval(&V_cur[kp * np + j], K, mv, pr, p);
                    for (int m = 0; m < K; ++m) { miv_clear(&mv[m]); miv_clear(&pr[m]); }
                }
                if (!model->has_markov_memory) for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) miv_set(&V_cur[m * np + j], &V_cur[j]);
            }
            Miv h0; miv_init(&h0, p); miv_pt(&h0, 0.0);
            int n0 = ntot[0];
            if (model->has_markov_memory) {
                for (int k0 = 0; k0 < K; ++k0) {
                    Miv pk, prd; miv_init(&pk, p); miv_init(&prd, p);
                    miv_knap_eval(&pk, n0, &V_cur[k0 * n0], p_x0, p);
                    miv_mul(&prd, &pz0[k0], &pk, p); miv_add(&h0, &h0, &prd);
                    miv_clear(&pk); miv_clear(&prd);
                }
            } else miv_knap_eval(&h0, n0, V_cur, p_x0, p);
            miv_set(&H_fin[a][b], &h0); miv_neg(&H_fin[b][a], &h0, p);
            out_res->H_lo[a * R262_MAX_A + b] = mpfr_get_d(H_fin[a][b].lo, MPFR_RNDD);
            out_res->H_hi[a * R262_MAX_A + b] = mpfr_get_d(H_fin[a][b].hi, MPFR_RNDU);
            out_res->H_lo[b * R262_MAX_A + a] = mpfr_get_d(H_fin[b][a].lo, MPFR_RNDD);
            out_res->H_hi[b * R262_MAX_A + a] = mpfr_get_d(H_fin[b][a].hi, MPFR_RNDU);
            miv_clear(&h0);
        }
    }

    if (rc == R262_OK && mpfr_nanflag_p()) rc = R262_ERR_INVALID_INPUT;
    out_res->simplex_checks = sc;
    if (rc == R262_OK) {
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

    for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H_fin[a][b]);
    for (size_t i = 0; i < (size_t)K * (size_t)max_n; ++i) { miv_clear(&V_cur[i]); miv_clear(&V_nxt[i]); }
    free(V_cur); free(V_nxt);
    for (int t = 0; t < T; ++t) {
        int np = ntot[(t == 0) ? 0 : (t - 1)], nc = ntot[t];
        size_t szp = (size_t)k_rows * (size_t)np * (size_t)K, szw = (size_t)K * (size_t)np, szP = szw * (size_t)nc;
        if (pi_step[t]) { for (size_t i = 0; i < szp; ++i) miv_clear(&pi_step[t][i]); free(pi_step[t]); }
        if (W_step[t])  { for (size_t i = 0; i < szw; ++i) miv_clear(&W_step[t][i]);  free(W_step[t]); }
        if (P_step[t])  { for (size_t i = 0; i < szP; ++i) miv_clear(&P_step[t][i]);  free(P_step[t]); }
    }
    free(pi_step); free(W_step); free(P_step);
    for (int i = 0; i < ntot[0]; ++i) miv_clear(&p_x0[i]); free(p_x0);
    for (int k = 0; k < K; ++k) miv_clear(&pz0[k]);
    miv_clear(&s_iv); miv_clear(&d1_iv); miv_clear(&d2_iv); miv_clear(&one);

    out_res->status = rc;
    out_res->fallback_ms = now_ms() - t0;
    return rc;
}

int r262_verify_box_2d_state(
    const R262Model2D *model, const R262RiskSpec *risk, const double *y_seq, int T,
    const int *n1_step, const double *u1_all, const double *v1_all,
    const int *n2_step, const double *u2_all, const double *v2_all,
    double s_a, double s_b, double d1_a, double d1_b, double d2_a, double d2_b,
    int target_action, int verifier_mode, R262Result2D *out_res
) {
    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->decision = -1; out_res->certified = 0; out_res->status = R262_ERR_INVALID_INPUT;
        for (int i = 0; i < R262_MAX_A * R262_MAX_A; ++i) { out_res->H_lo[i] = -INFINITY; out_res->H_hi[i] = INFINITY; }
    }
    if (!model || !risk || !y_seq || !n1_step || !u1_all || !v1_all || !n2_step || !u2_all || !v2_all || !out_res) return R262_ERR_INVALID_INPUT;
    out_res->target_action = target_action; out_res->mode_used = verifier_mode;
    double t0 = now_ms();
    int vrc = r267_validate_2d_inputs(model, risk, y_seq, T, n1_step, u1_all, v1_all, n2_step, u2_all, v2_all, s_a, s_b, d1_a, d1_b, d2_a, d2_b, target_action);
    if (vrc != R262_OK) { out_res->status = vrc; out_res->wall_ms = now_ms() - t0; return vrc; }

    if (verifier_mode == R262_MODE_M1_DIRF64 || verifier_mode == 4) {
        int rc1 = verify_2d_fiv_core(model, risk, y_seq, T, n1_step, u1_all, v1_all, n2_step, u2_all, v2_all,
                                     s_a, s_b, d1_a, d1_b, d2_a, d2_b, target_action, out_res);
        if (rc1 == R262_OK) {
            out_res->wall_ms = now_ms() - t0;
            return R262_OK;
        }
        if (verifier_mode == 4 || rc1 != R262_NEED_MPFR_FALLBACK) {
            out_res->certified = 0; out_res->decision = -1;
            out_res->status = rc1;
            out_res->wall_ms = now_ms() - t0;
            return rc1;
        }
        double s1_ms = out_res->stage1_ms;
        out_res->used_fallback = 1;
        int rc2 = verify_2d_mpfr_core(model, risk, y_seq, T, n1_step, u1_all, v1_all, n2_step, u2_all, v2_all,
                                      s_a, s_b, d1_a, d1_b, d2_a, d2_b, target_action, out_res);
        out_res->stage1_ms = s1_ms;
        out_res->wall_ms = now_ms() - t0;
        return rc2;
    }
    int rc = verify_2d_mpfr_core(model, risk, y_seq, T, n1_step, u1_all, v1_all, n2_step, u2_all, v2_all,
                                 s_a, s_b, d1_a, d1_b, d2_a, d2_b, target_action, out_res);
    out_res->wall_ms = now_ms() - t0;
    return rc;
}
