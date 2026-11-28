/* ============================================================================
 * R261 Clean-Room Progressive Directed-Rounding IEEE-754 Verifier Kernel (M1)
 * ============================================================================
 * Zero unproven libm approximations. Every elementary & special function
 * (+, -, *, /, sqrt, exp, Q) is rigorously outward-rounded:
 *   1. Arithmetic (+, -, *, /): Hardware IEEE-754 FE_UPWARD sign-flip
 *      interval arithmetic Fiv = { nl = -lo, hi = hi }, compiled with
 *      -frounding-math -fno-fast-math -fno-fp-contract=off, verified by
 *      runtime hardware FE_UPWARD self-test.
 *   2. sqrt([a, b]): Under FE_UPWARD, hi = sqrt(b) >= exact sqrt(b);
 *      lo = (a == 0) ? 0 : nextafter(sqrt(a), 0.0) <= exact sqrt(a).
 *   3. exp(x): Exact integer+dyadic split x = m + j/256 + h (|h| <= 1/512)
 *      using MPFR-256-certified outward-rounded Fiv tables exp_int[m+700],
 *      exp_frac[j], and degree-4 Taylor polynomial + proven Lagrange
 *      remainder |R5| <= exp(1/512)/120 * (1/512)^5. ZERO libm exp() calls.
 *   4. Q(x): Exact MPFR-256-certified outward-rounded projection of g_qtab
 *      (dyadic knots x_k = k/256 on [0, 7]), alternating Stieltjes CF on
 *      (7, 16], Mills bracket on (16, 28), and proven tail constants >= 28.
 *      ZERO libm erfc() calls.
 *   5. Automatic Fallback Contract: Any NaN/Inf, overflow/underflow guard
 *      (|x| > 1e250 or division by interval containing/near 0), simplex
 *      violation, or indeterminate root sign (0 in [H_lo, H_hi]) returns
 *      R261_NEED_MPFR_FALLBACK, triggering seamless full MPFR-128 replay.
 * ============================================================================ */

#ifndef R261_F64_DIRECTED_H
#define R261_F64_DIRECTED_H

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <mpfr.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R261_NEED_MPFR_FALLBACK 101

typedef struct {
    double nl; /* stores -lo, so lo = -nl */
    double hi; /* stores  hi */
} Fiv;

static inline Fiv fiv_pt(double v) {
    Fiv z; z.nl = -v; z.hi = v; return z;
}

static inline Fiv fiv_make(double lo, double hi) {
    Fiv z; z.nl = -lo; z.hi = hi; return z;
}

static inline double fiv_lo(Fiv a) { return -a.nl; }

static inline int fiv_ok(Fiv a) {
    return isfinite(a.nl) && isfinite(a.hi) && ((-a.nl) <= a.hi) &&
           (fabs(a.nl) < 1e290) && (fabs(a.hi) < 1e290);
}

static inline Fiv fiv_neg(Fiv a) {
    Fiv z; z.nl = a.hi; z.hi = a.nl; return z;
}

/* All operations below assume FPU rounding mode is FE_UPWARD */
static inline Fiv fiv_add(Fiv a, Fiv b) {
    Fiv z;
    z.nl = a.nl + b.nl;
    z.hi = a.hi + b.hi;
    return z;
}

static inline Fiv fiv_sub(Fiv a, Fiv b) {
    Fiv z;
    z.nl = a.nl + b.hi;
    z.hi = a.hi + b.nl;
    return z;
}

static inline double fiv_max_nan(double x, double y) {
    if (isnan(x) || isnan(y)) return NAN;
    return (x > y) ? x : y;
}

/* Subnormal-free, overflow-free exact IEEE-754 binary power-of-2 scaling.
   If shifting would enter subnormal range (shift < 0) or overflow (shift > 0),
   sets *ok = 0 so caller immediately triggers R261_NEED_MPFR_FALLBACK. */
static inline double fiv_ldexp_exact(double v, int shift, int *ok) {
    if (!isfinite(v)) { *ok = 0; return NAN; }
    if (v == 0.0 || shift == 0) return v;
    int e = 0;
    frexp(v, &e);
    int new_e = e + shift;
    /* Only reject when shifting DOWN into subnormals (shift < 0) or UP into overflow (shift > 0).
       Shifting UP (shift > 0) moves small values away from subnormals and is 100% bit-exact in IEEE-754. */
    if ((shift < 0 && new_e < -1000) || (shift > 0 && new_e > 980)) {
        *ok = 0;
        return NAN;
    }
    return ldexp(v, shift);
}

static inline Fiv fiv_mul(Fiv a, Fiv b) {
    /* Strict finite check FIRST: never swallow NaN or Inf*0 */
    if (!isfinite(a.nl) || !isfinite(a.hi) || !isfinite(b.nl) || !isfinite(b.hi)) {
        Fiv z = {NAN, NAN};
        return z;
    }
    /* Exact zero fast path for finite intervals */
    if ((a.nl == 0.0 && a.hi == 0.0) || (b.nl == 0.0 && b.hi == 0.0)) {
        return fiv_pt(0.0);
    }
    /* Nonnegative fast path: lo >= 0 <=> nl <= 0 */
    if (a.nl <= 0.0 && b.nl <= 0.0) {
        Fiv z;
        double blo = -b.nl;
        z.nl = a.nl * blo; /* (-alo)*blo rounded UP = -(alo *_dn blo) */
        z.hi = a.hi * b.hi;
        return z;
    }
    double alo = -a.nl, ahi = a.hi, blo = -b.nl, bhi = b.hi;
    /* Upper bound: max(alo*blo, alo*bhi, ahi*blo, ahi*bhi) under FE_UPWARD (NaN-propagating) */
    double p1 = alo * blo;
    double p2 = alo * bhi;
    double p3 = ahi * blo;
    double p4 = ahi * bhi;
    double hi = fiv_max_nan(fiv_max_nan(p1, p2), fiv_max_nan(p3, p4));
    /* Negative lower bound: max((-alo)*blo, (-alo)*bhi, (-ahi)*blo, (-ahi)*bhi) under FE_UPWARD */
    double n1 = a.nl * blo;
    double n2 = a.nl * bhi;
    double n3 = (-ahi) * blo;
    double n4 = (-ahi) * bhi;
    double nl = fiv_max_nan(fiv_max_nan(n1, n2), fiv_max_nan(n3, n4));
    Fiv z; z.nl = nl; z.hi = hi;
    return z;
}

static inline Fiv fiv_mul_d(Fiv a, double c) {
    if (!isfinite(a.nl) || !isfinite(a.hi) || !isfinite(c)) { Fiv z = {NAN, NAN}; return z; }
    if (c == 0.0) return fiv_pt(0.0);
    Fiv z;
    if (c > 0.0) {
        z.nl = a.nl * c;
        z.hi = a.hi * c;
    } else {
        double nc = -c;
        z.nl = a.hi * nc;
        z.hi = a.nl * nc;
    }
    return z;
}

static inline Fiv fiv_sqr(Fiv a) {
    if (!isfinite(a.nl) || !isfinite(a.hi)) { Fiv z = {NAN, NAN}; return z; }
    Fiv z;
    if (a.nl <= 0.0) {
        double alo = -a.nl;
        z.nl = a.nl * alo;
        z.hi = a.hi * a.hi;
    } else if (a.hi <= 0.0) {
        double nahi = -a.hi;
        z.nl = a.hi * nahi;
        z.hi = a.nl * a.nl;
    } else {
        z.nl = 0.0;
        double m1 = a.nl * a.nl;
        double m2 = a.hi * a.hi;
        z.hi = fiv_max_nan(m1, m2);
    }
    return z;
}

static inline int fiv_div(Fiv *out, Fiv a, Fiv b) {
    /* Requires 0 strictly outside b, with safe margin from underflow */
    if (b.nl < 0.0) {
        /* b > 0: blo = -b.nl > 0, bhi = b.hi > 0 */
        double blo = -b.nl, bhi = b.hi;
        if (!(blo > 1e-280 && isfinite(bhi))) return R261_NEED_MPFR_FALLBACK;
        if (a.nl <= 0.0) {
            /* a >= 0, b > 0 */
            out->nl = a.nl / bhi; /* (-alo) / bhi rounded UP = -(alo /_dn bhi) */
            out->hi = a.hi / blo;
            return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
        }
        Fiv inv;
        inv.nl = (-1.0) / bhi;
        inv.hi = 1.0 / blo;
        *out = fiv_mul(a, inv);
        return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
    } else if (b.hi < 0.0) {
        Fiv na = fiv_neg(a), nb = fiv_neg(b);
        return fiv_div(out, na, nb);
    }
    return R261_NEED_MPFR_FALLBACK;
}

static inline int fiv_sqrt(Fiv *out, Fiv a) {
    if (!isfinite(a.nl) || !isfinite(a.hi) || a.nl > 0.0) return R261_NEED_MPFR_FALLBACK;
    double alo = -a.nl;
    double sh = sqrt(a.hi); /* FE_UPWARD => sh >= exact sqrt(a.hi) */
    double sl = 0.0;
    if (alo > 0.0) {
        double su = sqrt(alo); /* FE_UPWARD => su >= exact sqrt(alo) */
        /* Strictly <= exact sqrt(alo) even without rounding-mode switch */
        sl = nextafter(su, 0.0);
        if (sl < 0.0) sl = 0.0;
    }
    out->nl = -sl;
    out->hi = sh;
    return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
}

static inline Fiv fiv_pow3(Fiv a) {
    if (!isfinite(a.nl) || !isfinite(a.hi)) { Fiv z = {NAN, NAN}; return z; }
    /* x^3 is strictly increasing on R */
    double alo = -a.nl, ahi = a.hi;
    double hi, nl;
    if (ahi >= 0.0) {
        hi = (ahi * ahi) * ahi;
    } else {
        /* ahi < 0: need RN_up(ahi^3) = -RN_dn(|ahi|^3). Use (-|ahi|)*(|ahi|^2_dn) */
        double na = -ahi;
        /* na^2 rounded DOWN: -((-na)*na) under FE_UPWARD */
        double na2_dn = -((-na) * na);
        hi = ahi * na2_dn; /* negative * positive_lo => rounded UP (closer to 0)! */
    }
    if (alo >= 0.0) {
        double a2_dn = -((-alo) * alo);
        nl = a.nl * a2_dn; /* (-alo) * (alo^2_dn) rounded UP = -(alo^3_dn) */
    } else {
        /* alo < 0: -alo = a.nl > 0 => -(alo^3_dn) = (a.nl)^3_up */
        nl = (a.nl * a.nl) * a.nl;
    }
    Fiv z; z.nl = nl; z.hi = hi;
    return z;
}

/* ============================================================================
 * MPFR-256-Certified Outward-Rounded Dyadic Knot-Taylor Tables for exp & Q
 * ============================================================================ */
#define R261_EXP_INT_MIN (-700)
#define R261_EXP_INT_MAX (700)
#define R261_EXP_INT_LEN (R261_EXP_INT_MAX - R261_EXP_INT_MIN + 1)
#define R261_EXP_FRAC_STEP 256

typedef struct {
    int initialized;
    int fenv_ok;
    Fiv exp_int[R261_EXP_INT_LEN];
    Fiv exp_frac[R261_EXP_FRAC_STEP + 1];
    Fiv inv2, inv6, inv24;
    double exp_r5_hi;
    double exp_m700_hi;
    Fiv q0[Q_KNOT_MAX + 1];
    Fiv c1[Q_KNOT_MAX + 1];
    Fiv c2[Q_KNOT_MAX + 1];
    Fiv c3[Q_KNOT_MAX + 1];
    Fiv c4[Q_KNOT_MAX + 1];
    double r5[Q_KNOT_MAX + 1];
    Fiv inv_s2p;
    Fiv two_pi;
    Fiv inv_e;
    Fiv two_over_e;
    Fiv sixteen_over_e2;
    Fiv sixth;
    Fiv g3_min;
    double q_gt_28_hi;
    double exp_m90_hi;
    double q_ge_105_hi;
} R261F64Tables;

static R261F64Tables g_ftab = {0};

static Fiv miv_to_fiv_outward(const Miv *m) {
    double lo = mpfr_get_d(m->lo, MPFR_RNDD);
    double hi = mpfr_get_d(m->hi, MPFR_RNDU);
    return fiv_make(lo, hi);
}

__attribute__((unused))
static Fiv mpfr_to_fiv_outward(const mpfr_t x) {
    double lo = mpfr_get_d(x, MPFR_RNDD);
    double hi = mpfr_get_d(x, MPFR_RNDU);
    return fiv_make(lo, hi);
}

__attribute__((noinline))
static int r261_fenv_selftest_inner(void) {
    volatile double a = 1.0, b = 1e-20, c = 3.0;
    double up1 = a + b;
    double dn1 = -((-a) + (-b));
    if (!(up1 > 1.0 && dn1 == 1.0)) return 0;
    double i3_hi = a / c;
    double i3_lo = -((-a) / c);
    if (!(i3_lo < i3_hi && i3_lo * 3.0 <= 1.0 && i3_hi * 3.0 >= 1.0)) return 0;
    double s2_hi = sqrt(2.0);
    double s2_lo = nextafter(s2_hi, 0.0);
    if (!(s2_hi * s2_hi >= 2.0 && s2_lo < s2_hi)) return 0;
    return 1;
}

static void r261_ensure_f64_tables(void) {
    if (g_ftab.initialized) return;
    ensure_q_table(128);

    /* Run hardware FE_UPWARD directed-rounding self-test */
    int saved_rm = fegetround();
    int f_ok = 0;
    if (fesetround(FE_UPWARD) == 0) {
        __asm__ __volatile__("" ::: "memory");
        f_ok = r261_fenv_selftest_inner();
        __asm__ __volatile__("" ::: "memory");
    fesetround(saved_rm);
    }
    g_ftab.fenv_ok = f_ok;

    /* Build MPFR-256 outward-rounded tables */
    const mpfr_prec_t P = 256;
    mpfr_t x, y, t1, t2;
    mpfr_inits2(P, x, y, t1, t2, (mpfr_ptr)0);

    for (int m = R261_EXP_INT_MIN; m <= R261_EXP_INT_MAX; ++m) {
        mpfr_set_si(x, m, MPFR_RNDN);
        mpfr_exp(y, x, MPFR_RNDD);
        double lo = mpfr_get_d(y, MPFR_RNDD);
        mpfr_exp(y, x, MPFR_RNDU);
        double hi = mpfr_get_d(y, MPFR_RNDU);
        g_ftab.exp_int[m - R261_EXP_INT_MIN] = fiv_make(lo, hi);
    }
    mpfr_set_si(x, -700, MPFR_RNDN);
    mpfr_exp(y, x, MPFR_RNDU);
    g_ftab.exp_m700_hi = mpfr_get_d(y, MPFR_RNDU);

    for (int j = 0; j <= R261_EXP_FRAC_STEP; ++j) {
        mpfr_set_d(x, (double)j / (double)R261_EXP_FRAC_STEP, MPFR_RNDN);
        mpfr_exp(y, x, MPFR_RNDD);
        double lo = mpfr_get_d(y, MPFR_RNDD);
        mpfr_exp(y, x, MPFR_RNDU);
        double hi = mpfr_get_d(y, MPFR_RNDU);
        g_ftab.exp_frac[j] = fiv_make(lo, hi);
    }

    g_ftab.inv2 = fiv_pt(0.5);
    mpfr_set_ui(x, 1, MPFR_RNDN);
    mpfr_div_ui(y, x, 6, MPFR_RNDD); double i6l = mpfr_get_d(y, MPFR_RNDD);
    mpfr_div_ui(y, x, 6, MPFR_RNDU); double i6h = mpfr_get_d(y, MPFR_RNDU);
    g_ftab.inv6 = fiv_make(i6l, i6h);
    g_ftab.sixth = g_ftab.inv6;
    mpfr_div_ui(y, x, 24, MPFR_RNDD); double i24l = mpfr_get_d(y, MPFR_RNDD);
    mpfr_div_ui(y, x, 24, MPFR_RNDU); double i24h = mpfr_get_d(y, MPFR_RNDU);
    g_ftab.inv24 = fiv_make(i24l, i24h);

    /* Proven Lagrange remainder for degree-4 exp(h) on |h| <= 1/512 + 1e-9:
       |R5| <= exp(hmax) * hmax^5 / 120 */
    mpfr_set_d(x, 2049.0 / 1048576.0, MPFR_RNDU);
    mpfr_exp(y, x, MPFR_RNDU);
    mpfr_pow_ui(t1, x, 5, MPFR_RNDU);
    mpfr_mul(y, y, t1, MPFR_RNDU);
    mpfr_div_ui(y, y, 120, MPFR_RNDU);
    g_ftab.exp_r5_hi = mpfr_get_d(y, MPFR_RNDU);

    /* Project MPFR-256 Q-knot table outwardly to Fiv */
    for (int k = 0; k <= Q_KNOT_MAX; ++k) {
        g_ftab.q0[k] = miv_to_fiv_outward(&g_qtab.q0[k]);
        g_ftab.c1[k] = miv_to_fiv_outward(&g_qtab.c1[k]);
        g_ftab.c2[k] = miv_to_fiv_outward(&g_qtab.c2[k]);
        g_ftab.c3[k] = miv_to_fiv_outward(&g_qtab.c3[k]);
        g_ftab.c4[k] = miv_to_fiv_outward(&g_qtab.c4[k]);
        g_ftab.r5[k] = mpfr_get_d(g_qtab.r5[k], MPFR_RNDU);
    }

    g_ftab.inv_s2p = miv_to_fiv_outward(&g_qtab.inv_s2p);
    g_ftab.two_pi  = miv_to_fiv_outward(&g_qtab.two_pi);
    g_ftab.q_gt_28_hi = mpfr_get_d(g_qtab.q_gt_28_hi, MPFR_RNDU);
    g_ftab.exp_m90_hi = mpfr_get_d(g_qtab.exp_m90_hi, MPFR_RNDU);

    /* Q(10.5) upper bound */
    mpfr_set_d(t1, 10.5, MPFR_RNDD);
    mpfr_set_d(t2, 2.0, MPFR_RNDU); mpfr_sqrt(t2, t2, MPFR_RNDU);
    mpfr_div(t1, t1, t2, MPFR_RNDD);
    mpfr_erfc(y, t1, MPFR_RNDU);
    mpfr_div_2ui(y, y, 1, MPFR_RNDU);
    g_ftab.q_ge_105_hi = mpfr_get_d(y, MPFR_RNDU);

    /* 1/e, 2/e, 16/e^2 */
    mpfr_set_si(x, -1, MPFR_RNDN);
    mpfr_exp(t1, x, MPFR_RNDD); double ie_lo = mpfr_get_d(t1, MPFR_RNDD);
    mpfr_exp(t2, x, MPFR_RNDU); double ie_hi = mpfr_get_d(t2, MPFR_RNDU);
    g_ftab.inv_e = fiv_make(ie_lo, ie_hi);
    mpfr_mul_ui(t1, t1, 2, MPFR_RNDD); mpfr_mul_ui(t2, t2, 2, MPFR_RNDU);
    g_ftab.two_over_e = fiv_make(mpfr_get_d(t1, MPFR_RNDD), mpfr_get_d(t2, MPFR_RNDU));
    mpfr_set_si(x, -2, MPFR_RNDN);
    mpfr_exp(t1, x, MPFR_RNDD); mpfr_mul_ui(t1, t1, 16, MPFR_RNDD);
    mpfr_exp(t2, x, MPFR_RNDU); mpfr_mul_ui(t2, t2, 16, MPFR_RNDU);
    g_ftab.sixteen_over_e2 = fiv_make(mpfr_get_d(t1, MPFR_RNDD), mpfr_get_d(t2, MPFR_RNDU));

    /* -2/(3*sqrt(3)) */
    mpfr_set_ui(x, 3, MPFR_RNDN); mpfr_sqrt(t1, x, MPFR_RNDD); mpfr_mul_ui(t1, t1, 3, MPFR_RNDD);
    mpfr_set_si(y, -2, MPFR_RNDN); mpfr_div(t2, y, t1, MPFR_RNDD);
    double g3l = mpfr_get_d(t2, MPFR_RNDD);
    mpfr_set_ui(x, 3, MPFR_RNDN); mpfr_sqrt(t1, x, MPFR_RNDU); mpfr_mul_ui(t1, t1, 3, MPFR_RNDU);
    mpfr_div(t2, y, t1, MPFR_RNDU);
    double g3h = mpfr_get_d(t2, MPFR_RNDU);
    g_ftab.g3_min = fiv_make(g3l, g3h);

    mpfr_clears(x, y, t1, t2, (mpfr_ptr)0);
    g_ftab.initialized = 1;
}

/* Proven zero-libm exp(x) at an exact double point x (under FE_UPWARD) */
static inline int fiv_exp_pt(Fiv *out, double x) {
    if (!isfinite(x)) {
        if (x < 0.0) { *out = fiv_pt(0.0); return R252_OK; }
        return R261_NEED_MPFR_FALLBACK;
    }
    if (x < -700.0) {
        out->nl = 0.0;
        out->hi = g_ftab.exp_m700_hi;
        return R252_OK;
    }
    if (x > 650.0) return R261_NEED_MPFR_FALLBACK;
    int m = 0, j = 0;
    Fiv h;
    if (fabs(x) <= 1.0 / 512.0) {
        m = 0; j = 0;
        h = fiv_pt(x);
    } else {
        double mf = floor(x);
        m = (int)mf;
        if (m < R261_EXP_INT_MIN || m > R261_EXP_INT_MAX) return R261_NEED_MPFR_FALLBACK;
        /* Outward interval for f = x - mf (sound even when |x| << 1 and FE_UPWARD rounds x-mf) */
        Fiv f_iv = fiv_sub(fiv_pt(x), fiv_pt(mf));
        double f_mid = 0.5 * ((-f_iv.nl) + f_iv.hi);
        j = (int)(f_mid * (double)R261_EXP_FRAC_STEP + 0.5);
        if (j < 0) j = 0;
        if (j > R261_EXP_FRAC_STEP) j = R261_EXP_FRAC_STEP;
        double xj = (double)j / (double)R261_EXP_FRAC_STEP;
        h = fiv_sub(f_iv, fiv_pt(xj));
    }
    if (h.nl > (2049.0 / 1048576.0) || h.hi > (2049.0 / 1048576.0)) {
        return R261_NEED_MPFR_FALLBACK;
    }
    Fiv h2 = fiv_sqr(h);
    Fiv h3 = fiv_mul(h2, h);
    Fiv h4 = fiv_sqr(h2);
    Fiv poly = fiv_pt(1.0);
    poly = fiv_add(poly, h);
    poly = fiv_add(poly, fiv_mul(g_ftab.inv2, h2));
    poly = fiv_add(poly, fiv_mul(g_ftab.inv6, h3));
    poly = fiv_add(poly, fiv_mul(g_ftab.inv24, h4));
    poly.nl = poly.nl + g_ftab.exp_r5_hi;
    poly.hi = poly.hi + g_ftab.exp_r5_hi;
    if (poly.nl > 0.0) poly.nl = 0.0;
    Fiv base = fiv_mul(g_ftab.exp_int[m - R261_EXP_INT_MIN], g_ftab.exp_frac[j]);
    *out = fiv_mul(base, poly);
    if (out->nl > 0.0) out->nl = 0.0;
    return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
}

static inline int fiv_exp(Fiv *out, Fiv x) {
    Fiv el, eh;
    int rc = fiv_exp_pt(&el, -x.nl);
    if (rc != R252_OK) return rc;
    if (-x.nl == x.hi) {
        *out = el;
        return R252_OK;
    }
    rc = fiv_exp_pt(&eh, x.hi);
    if (rc != R252_OK) return rc;
    out->nl = el.nl;
    out->hi = eh.hi;
    if ((-out->nl) > out->hi) out->hi = -out->nl;
    return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
}

/* Proven zero-libm Q(x) for point x >= 0 (under FE_UPWARD) */
static int fiv_q_pos_pt(Fiv *out, double x) {
    if (isnan(x) || x < 0.0) return R261_NEED_MPFR_FALLBACK;
    if (x == 0.0) { *out = fiv_pt(0.5); return R252_OK; }
    if (!isfinite(x)) { *out = fiv_pt(0.0); return R252_OK; }
    if (x >= 28.0) {
        out->nl = 0.0;
        out->hi = g_ftab.q_gt_28_hi;
        return R252_OK;
    }
    if (x > 7.0) {
        Fiv xiv = fiv_pt(x);
        Fiv x2 = fiv_sqr(xiv);
        Fiv nh = fiv_mul_d(x2, -0.5);
        Fiv ex;
        int rc = fiv_exp(&ex, nh);
        if (rc != R252_OK) return rc;
        Fiv phi = fiv_mul(g_ftab.inv_s2p, ex);
        if (x > 16.0) {
            /* Classical Mills bracket: phi(x)*x/(x^2+1) < Q(x) < phi(x)/x */
            Fiv denom = fiv_add(x2, fiv_pt(1.0));
            Fiv rl, qhi;
            rc = fiv_div(&rl, xiv, denom);
            if (rc != R252_OK) return rc;
            Fiv px = fiv_mul(phi, rl);
            rc = fiv_div(&qhi, phi, xiv);
            if (rc != R252_OK) return rc;
            out->nl = px.nl;
            out->hi = (qhi.hi < 0.5) ? qhi.hi : 0.5;
            if (out->nl > 0.0) out->nl = 0.0;
            if ((-out->nl) > out->hi) out->hi = -out->nl;
            return R252_OK;
        }
        /* Alternating Stieltjes CF on (7, 16] */
        const int M_CF = (x > 10.5) ? 8 : 14;
        Fiv cf;
        cf.nl = 0.0;
        cf.hi = ((double)M_CF) / x; /* FE_UPWARD */
        for (int m = M_CF - 1; m >= 1; --m) {
            Fiv denom = fiv_add(xiv, cf);
            rc = fiv_div(&cf, fiv_pt((double)m), denom);
            if (rc != R252_OK) return rc;
        }
        Fiv denom = fiv_add(xiv, cf);
        Fiv riv;
        rc = fiv_div(&riv, fiv_pt(1.0), denom);
        if (rc != R252_OK) return rc;
        *out = fiv_mul(phi, riv);
        if (out->nl > 0.0) out->nl = 0.0;
        if (out->hi > 0.5) out->hi = 0.5;
        if ((-out->nl) > out->hi) out->hi = -out->nl;
        return R252_OK;
    }

    /* x in (0, 7.0]: MPFR-256-proven dyadic Knot-Taylor table */
    int k = (int)(x * (double)Q_KNOT_INV_STEP + 0.5);
    if (k < 0) k = 0;
    if (k > Q_KNOT_MAX) k = Q_KNOT_MAX;
    double hs = 1.0 / (2.0 * (double)Q_KNOT_INV_STEP);
    while (k < Q_KNOT_MAX && x > (double)k / (double)Q_KNOT_INV_STEP + hs) ++k;
    while (k > 0 && x < (double)k / (double)Q_KNOT_INV_STEP - hs) --k;
    double xk = (double)k / (double)Q_KNOT_INV_STEP;
    Fiv h = fiv_sub(fiv_pt(x), fiv_pt(xk));
    Fiv h2 = fiv_sqr(h);
    Fiv h3 = fiv_mul(h2, h);
    Fiv h4 = fiv_sqr(h2);
    Fiv poly = g_ftab.q0[k];
    poly = fiv_add(poly, fiv_mul(g_ftab.c1[k], h));
    poly = fiv_add(poly, fiv_mul(g_ftab.c2[k], h2));
    poly = fiv_add(poly, fiv_mul(g_ftab.c3[k], h3));
    poly = fiv_add(poly, fiv_mul(g_ftab.c4[k], h4));
    poly.nl = poly.nl + g_ftab.r5[k];
    poly.hi = poly.hi + g_ftab.r5[k];
    if (poly.nl > 0.0) poly.nl = 0.0;
    if (poly.hi > 0.5) poly.hi = 0.5;
    if ((-poly.nl) > poly.hi) poly.hi = -poly.nl;
    *out = poly;
    return R252_OK;
}

static inline int fiv_q_pos_iv(Fiv *out, Fiv x) {
    Fiv qh, ql;
    int rc = fiv_q_pos_pt(&qh, x.hi);
    if (rc != R252_OK) return rc;
    if (-x.nl == x.hi) { *out = qh; return R252_OK; }
    rc = fiv_q_pos_pt(&ql, -x.nl);
    if (rc != R252_OK) return rc;
    out->nl = qh.nl;
    out->hi = ql.hi;
    if ((-out->nl) > out->hi) out->hi = -out->nl;
    return R252_OK;
}

static inline int fiv_norm_cdf_pt(Fiv *out, double z) {
    if (isnan(z)) return R261_NEED_MPFR_FALLBACK;
    if (!isfinite(z)) { *out = fiv_pt((z > 0.0) ? 1.0 : 0.0); return R252_OK; }
    if (z >= 0.0) {
        Fiv qp;
        int rc = fiv_q_pos_pt(&qp, z);
        if (rc != R252_OK) return rc;
        *out = fiv_sub(fiv_pt(1.0), qp);
        if (out->nl > 0.0) out->nl = 0.0;
        if (out->hi > 1.0) out->hi = 1.0;
        if ((-out->nl) > out->hi) out->hi = -out->nl;
        return R252_OK;
    }
    return fiv_q_pos_pt(out, -z);
}

static inline int fiv_norm_cdf_iv(Fiv *out, Fiv z) {
    Fiv cl, ch;
    int rc = fiv_norm_cdf_pt(&cl, -z.nl);
    if (rc != R252_OK) return rc;
    if (-z.nl == z.hi) { *out = cl; return R252_OK; }
    rc = fiv_norm_cdf_pt(&ch, z.hi);
    if (rc != R252_OK) return rc;
    out->nl = cl.nl;
    out->hi = ch.hi;
    if ((-out->nl) > out->hi) out->hi = -out->nl;
    return R252_OK;
}

/* Precomputed variance constants for fast fiv_norm_pdf (zero repeated div/sqrt!) */
typedef struct {
    Fiv inv_twov;   /* 1 / (2*var) */
    Fiv inv_den;    /* 1 / sqrt(2*pi*var) */
    Fiv var;
} FivPdfCtx;

static int fiv_pdf_ctx_init(FivPdfCtx *ctx, Fiv var) {
    ctx->var = var;
    Fiv twov = fiv_mul_d(var, 2.0);
    int rc = fiv_div(&ctx->inv_twov, fiv_pt(1.0), twov);
    if (rc != R252_OK) return rc;
    Fiv pv = fiv_mul(g_ftab.two_pi, var);
    Fiv den;
    rc = fiv_sqrt(&den, pv);
    if (rc != R252_OK) return rc;
    return fiv_div(&ctx->inv_den, fiv_pt(1.0), den);
}

static inline int fiv_norm_pdf_fast(Fiv *out, Fiv x, Fiv mu, const FivPdfCtx *ctx) {
    Fiv diff = fiv_sub(x, mu);
    Fiv d2 = fiv_sqr(diff);
    Fiv ratio = fiv_mul(d2, ctx->inv_twov);
    Fiv ex;
    if ((-ratio.nl) > 90.0) {
        ex.nl = 0.0;
        ex.hi = g_ftab.exp_m90_hi;
    } else {
        int rc = fiv_exp(&ex, fiv_neg(ratio));
        if (rc != R252_OK) return rc;
    }
    *out = fiv_mul(ex, ctx->inv_den);
    if (out->nl > 0.0) out->nl = 0.0;
    return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
}

static int fiv_norm_slab(Fiv *out, double u_d, int u_inf, double v_d, int v_inf, Fiv mu, Fiv inv_sig, double sig_lo) {
    if (u_inf && v_inf) { *out = fiv_pt(1.0); return R252_OK; }
    if (isnan(mu.nl) || isnan(mu.hi) || isnan(inv_sig.nl) || isnan(inv_sig.hi) || !isfinite(sig_lo) || sig_lo <= 0.0) return R261_NEED_MPFR_FALLBACK;
    int lo_fin = isfinite(mu.nl), hi_fin = isfinite(mu.hi);
    if (v_inf) {
        if (!lo_fin && !hi_fin) { *out = fiv_make(0.0, 1.0); return R252_OK; }
        if (!hi_fin) {
            int rc = fiv_norm_slab(out, u_d, 0, v_d, 1, fiv_pt(-mu.nl), inv_sig, sig_lo);
            if (rc == R252_OK) out->hi = 1.0;
            return rc;
        }
        if (!lo_fin) {
            int rc = fiv_norm_slab(out, u_d, 0, v_d, 1, fiv_pt(mu.hi), inv_sig, sig_lo);
            if (rc == R252_OK) out->nl = 0.0;
            return rc;
        }
        Fiv z = fiv_mul(fiv_sub(fiv_pt(u_d), mu), inv_sig);
        if ((-z.nl) >= 0.0) return fiv_q_pos_iv(out, z);
        Fiv c;
        int rc = fiv_norm_cdf_iv(&c, z);
        if (rc != R252_OK) return rc;
        *out = fiv_sub(fiv_pt(1.0), c);
        if (out->nl > 0.0) out->nl = 0.0;
        if (out->hi > 1.0) out->hi = 1.0;
        if ((-out->nl) > out->hi) out->hi = -out->nl;
        return R252_OK;
    }
    if (u_inf) {
        if (!lo_fin && !hi_fin) { *out = fiv_make(0.0, 1.0); return R252_OK; }
        if (!lo_fin) {
            int rc = fiv_norm_slab(out, u_d, 1, v_d, 0, fiv_pt(mu.hi), inv_sig, sig_lo);
            if (rc == R252_OK) out->hi = 1.0;
            return rc;
        }
        if (!hi_fin) {
            int rc = fiv_norm_slab(out, u_d, 1, v_d, 0, fiv_pt(-mu.nl), inv_sig, sig_lo);
            if (rc == R252_OK) out->nl = 0.0;
            return rc;
        }
        Fiv z = fiv_mul(fiv_sub(fiv_pt(v_d), mu), inv_sig);
        return fiv_norm_cdf_iv(out, z);
    }
    Fiv u_iv = fiv_pt(u_d), v_iv = fiv_pt(v_d);
    Fiv mid_iv = fiv_mul_d(fiv_add(u_iv, v_iv), 0.5);
    if (!lo_fin || !hi_fin) {
        int rc = R252_OK;
        if (!lo_fin && !hi_fin) {
            rc = fiv_norm_slab(out, u_d, 0, v_d, 0, mid_iv, inv_sig, sig_lo);
        } else if (!lo_fin) {
            if (mu.hi <= (-mid_iv.nl)) rc = fiv_norm_slab(out, u_d, 0, v_d, 0, fiv_pt(mu.hi), inv_sig, sig_lo);
            else {
                double hw = 0.5 * (v_d + (-u_d)); /* FE_UPWARD */
                double zpk = hw / sig_lo;
                Fiv qpk;
                rc = fiv_q_pos_pt(&qpk, zpk);
                if (rc == R252_OK) {
                    out->hi = 1.0 + 2.0 * qpk.nl; /* 1 - 2*qpk_lo rounded UP */
                    if (out->hi > 1.0) out->hi = 1.0;
                }
            }
        } else {
            if ((-mu.nl) >= mid_iv.hi) rc = fiv_norm_slab(out, u_d, 0, v_d, 0, fiv_pt(-mu.nl), inv_sig, sig_lo);
            else {
                double hw = 0.5 * (v_d + (-u_d));
                double zpk = hw / sig_lo;
                Fiv qpk;
                rc = fiv_q_pos_pt(&qpk, zpk);
                if (rc == R252_OK) {
                    out->hi = 1.0 + 2.0 * qpk.nl;
                    if (out->hi > 1.0) out->hi = 1.0;
                }
            }
        }
        out->nl = 0.0;
        if (out->hi < 0.0) out->hi = 0.0;
        return rc;
    }
    if ((-mu.nl) == mu.hi) {
        double mpt = mu.hi;
        if (u_d >= mpt) {
            Fiv qu, qv;
            int rc = fiv_q_pos_iv(&qu, fiv_mul(fiv_sub(u_iv, mu), inv_sig));
            if (rc == R252_OK) rc = fiv_q_pos_iv(&qv, fiv_mul(fiv_sub(v_iv, mu), inv_sig));
            if (rc == R252_OK) {
                *out = fiv_sub(qu, qv);
                if (out->nl > 0.0) out->nl = 0.0;
                if (out->hi > 1.0) out->hi = 1.0;
                if ((-out->nl) > out->hi) out->hi = -out->nl;
            }
            return rc;
        } else if (v_d <= mpt) {
            Fiv q2, q1;
            int rc = fiv_q_pos_iv(&q2, fiv_mul(fiv_sub(mu, v_iv), inv_sig));
            if (rc == R252_OK) rc = fiv_q_pos_iv(&q1, fiv_mul(fiv_sub(mu, u_iv), inv_sig));
            if (rc == R252_OK) {
                *out = fiv_sub(q2, q1);
                if (out->nl > 0.0) out->nl = 0.0;
                if (out->hi > 1.0) out->hi = 1.0;
                if ((-out->nl) > out->hi) out->hi = -out->nl;
            }
            return rc;
        } else {
            Fiv cu, cv;
            int rc = fiv_norm_cdf_iv(&cu, fiv_mul(fiv_sub(u_iv, mu), inv_sig));
            if (rc == R252_OK) rc = fiv_norm_cdf_iv(&cv, fiv_mul(fiv_sub(v_iv, mu), inv_sig));
            if (rc == R252_OK) {
                *out = fiv_sub(cv, cu);
                if (out->nl > 0.0) out->nl = 0.0;
                if (out->hi > 1.0) out->hi = 1.0;
                if ((-out->nl) > out->hi) out->hi = -out->nl;
            }
            return rc;
        }
    }
    Fiv pl, pr;
    int rc = fiv_norm_slab(&pl, u_d, 0, v_d, 0, fiv_pt(-mu.nl), inv_sig, sig_lo);
    if (rc == R252_OK) rc = fiv_norm_slab(&pr, u_d, 0, v_d, 0, fiv_pt(mu.hi), inv_sig, sig_lo);
    if (rc == R252_OK) {
        out->nl = (pl.nl > pr.nl) ? pl.nl : pr.nl; /* max(-pl_lo, -pr_lo) = -min(pl_lo, pr_lo) */
        if (mu.hi <= (-mid_iv.nl)) out->hi = pr.hi;
        else if ((-mu.nl) >= mid_iv.hi) out->hi = pl.hi;
        else {
            double hw = 0.5 * (v_d + (-u_d));
            double zpk = hw / sig_lo;
            Fiv qpk;
            rc = fiv_q_pos_pt(&qpk, zpk);
            if (rc == R252_OK) {
                out->hi = 1.0 + 2.0 * qpk.nl;
                if (out->hi > 1.0) out->hi = 1.0;
            }
        }
        if ((-out->nl) > out->hi) out->hi = -out->nl;
    }
    return rc;
}

/* Fast batch contiguous-partition Normal slabs in Fiv (uses precomputed inv_sig!) */
static int fiv_norm_partition_slabs(
    Fiv *out, const double *u_cur, const double *v_cur, int n_cur,
    Fiv mu, Fiv inv_sig, double sig_lo
) {
    int lo_fin = isfinite(mu.nl), hi_fin = isfinite(mu.hi);
    int contig = (n_cur >= 3 && (isinf(u_cur[0]) && u_cur[0] < 0.0) && (isinf(v_cur[n_cur - 1]) && v_cur[n_cur - 1] > 0.0));
    if (!contig || !lo_fin || !hi_fin) {
        for (int i = 0; i < n_cur; ++i) {
            int ui = isinf(u_cur[i]) && u_cur[i] < 0.0, vi = isinf(v_cur[i]) && v_cur[i] > 0.0;
            int rc = fiv_norm_slab(&out[i], u_cur[i], ui, v_cur[i], vi, mu, inv_sig, sig_lo);
            if (rc != R252_OK) return rc;
        }
        return R252_OK;
    }
    int is_pt = ((-mu.nl) == mu.hi);
    int n_edges = n_cur - 1;
    Fiv pl[R252_MAX_CELLS_STEP], pr[R252_MAX_CELLS_STEP], qr[R252_MAX_CELLS_STEP];
    int ir[R252_MAX_CELLS_STEP];
    int rc = R252_OK;

    for (int pass = 0; pass < (is_pt ? 1 : 2) && rc == R252_OK; ++pass) {
        double mp = (pass == 0) ? (-mu.nl) : mu.hi;
        Fiv *dst = (pass == 0) ? pl : pr;
        for (int r = 0; r < n_edges && rc == R252_OK; ++r) {
            double er = v_cur[r];
            Fiv diff;
            if (er >= mp) {
                ir[r] = 1;
                diff = fiv_sub(fiv_pt(er), fiv_pt(mp));
            } else {
                ir[r] = 0;
                diff = fiv_sub(fiv_pt(mp), fiv_pt(er));
            }
            if (diff.nl > 0.0) diff.nl = 0.0;
            Fiv z = fiv_mul(diff, inv_sig);
            double zlo = -z.nl;
            if (zlo >= 28.0) {
                qr[r].nl = 0.0; qr[r].hi = g_ftab.q_gt_28_hi;
            } else if (zlo >= 13.5) {
                qr[r].nl = 0.0; qr[r].hi = g_ftab.exp_m90_hi;
            } else if (zlo >= 10.5) {
                qr[r].nl = 0.0; qr[r].hi = g_ftab.q_ge_105_hi;
            } else {
                rc = fiv_q_pos_iv(&qr[r], z);
            }
        }
        if (rc != R252_OK) break;
        if (ir[0]) dst[0] = fiv_sub(fiv_pt(1.0), qr[0]);
        else dst[0] = qr[0];
        if (dst[0].nl > 0.0) dst[0].nl = 0.0;
        if (dst[0].hi > 1.0) dst[0].hi = 1.0;
        if ((-dst[0].nl) > dst[0].hi) dst[0].hi = -dst[0].nl;

        for (int i = 1; i < n_cur - 1; ++i) {
            if (ir[i - 1]) dst[i] = fiv_sub(qr[i - 1], qr[i]);
            else if (!ir[i]) dst[i] = fiv_sub(qr[i], qr[i - 1]);
            else dst[i] = fiv_sub(fiv_sub(fiv_pt(1.0), qr[i - 1]), qr[i]);
            if (dst[i].nl > 0.0) dst[i].nl = 0.0;
            if (dst[i].hi > 1.0) dst[i].hi = 1.0;
            if ((-dst[i].nl) > dst[i].hi) dst[i].hi = -dst[i].nl;
        }
        if (ir[n_edges - 1]) dst[n_cur - 1] = qr[n_edges - 1];
        else dst[n_cur - 1] = fiv_sub(fiv_pt(1.0), qr[n_edges - 1]);
        if (dst[n_cur - 1].nl > 0.0) dst[n_cur - 1].nl = 0.0;
        if (dst[n_cur - 1].hi > 1.0) dst[n_cur - 1].hi = 1.0;
        if ((-dst[n_cur - 1].nl) > dst[n_cur - 1].hi) dst[n_cur - 1].hi = -dst[n_cur - 1].nl;
    }

    if (rc == R252_OK) {
        if (is_pt) {
            for (int i = 0; i < n_cur; ++i) out[i] = pl[i];
        } else {
            out[0].nl = (pl[0].nl > pr[0].nl) ? pl[0].nl : pr[0].nl;
            out[0].hi = (pl[0].hi > pr[0].hi) ? pl[0].hi : pr[0].hi;
            out[n_cur - 1].nl = (pl[n_cur - 1].nl > pr[n_cur - 1].nl) ? pl[n_cur - 1].nl : pr[n_cur - 1].nl;
            out[n_cur - 1].hi = (pl[n_cur - 1].hi > pr[n_cur - 1].hi) ? pl[n_cur - 1].hi : pr[n_cur - 1].hi;
            for (int i = 1; i < n_cur - 1 && rc == R252_OK; ++i) {
                out[i].nl = (pl[i].nl > pr[i].nl) ? pl[i].nl : pr[i].nl;
                Fiv mid_iv = fiv_mul_d(fiv_add(fiv_pt(u_cur[i]), fiv_pt(v_cur[i])), 0.5);
                if (mu.hi <= (-mid_iv.nl)) out[i].hi = pr[i].hi;
                else if ((-mu.nl) >= mid_iv.hi) out[i].hi = pl[i].hi;
                else {
                    double hw = 0.5 * (v_cur[i] + (-u_cur[i]));
                    double zpk = hw / sig_lo;
                    Fiv qpk;
                    rc = fiv_q_pos_pt(&qpk, zpk);
                    if (rc == R252_OK) {
                        out[i].hi = 1.0 + 2.0 * qpk.nl;
                        if (out[i].hi > 1.0) out[i].hi = 1.0;
                    }
                }
                if ((-out[i].nl) > out[i].hi) out[i].hi = -out[i].nl;
            }
        }
    }
    return rc;
}

static int fiv_audit_simplex(const Fiv *p_arr, int n, long long *sc) {
    if (sc) (*sc)++;
    double snl = 0.0, shi = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!fiv_ok(p_arr[i]) || p_arr[i].nl > 0.0) return R261_NEED_MPFR_FALLBACK;
        snl = snl + p_arr[i].nl;
        shi = shi + p_arr[i].hi;
    }
    /* sum_lo = -snl <= 1.0 (i.e. snl >= -1.0) and shi >= 1.0 */
    if ((-snl) > 1.0 || shi < 1.0) return R261_NEED_MPFR_FALLBACK;
    return R252_OK;
}

/* Pre-sorted value vector for O(N) per-row knapsack without redundant re-sorting */
typedef struct {
    int n;
    VKnapItem il[R252_MAX_CELLS_STEP];
    VKnapItem ih[R252_MAX_CELLS_STEP];
    int all_zero;
} FivKnapPrep;

static int fiv_knap_prepare(FivKnapPrep *prep, int n, const Fiv *v_arr) {
    prep->n = n;
    int az = 1;
    for (int i = 0; i < n; ++i) {
        if (!fiv_ok(v_arr[i])) return R261_NEED_MPFR_FALLBACK;
        double vli = -v_arr[i].nl, vhi = v_arr[i].hi;
        if (az && (vli != 0.0 || vhi != 0.0)) az = 0;
        prep->il[i].idx = i; prep->il[i].val = vli;
        prep->ih[i].idx = i; prep->ih[i].val = vhi;
    }
    prep->all_zero = az;
    if (!az) {
        v_sort_items(prep->il, n);
        v_sort_items(prep->ih, n);
    }
    return R252_OK;
}

/* Exact FE_UPWARD weak-duality knapsack bound using pre-sorted v_arr */
static int fiv_knapsack_bound_prep(
    Fiv *out, const FivKnapPrep *prep, const Fiv *v_arr, const Fiv *p_arr,
    int do_simplex_audit, long long *sc
) {
    int n = prep->n;
    if (do_simplex_audit) {
        int rc = fiv_audit_simplex(p_arr, n, sc);
        if (rc != R252_OK) return rc;
    }
    if (prep->all_zero) { *out = fiv_pt(0.0); return R252_OK; }

    double sum_lo = 0.0;
    for (int i = 0; i < n; ++i) sum_lo += (-p_arr[i].nl);
    double rem = 1.0 - sum_lo;
    if (rem < 0.0) rem = 0.0;

    double r1 = rem; int k_min = prep->il[n - 1].idx;
    for (int r = 0; r < n; ++r) {
        int idx = prep->il[r].idx;
        double cap = p_arr[idx].hi + p_arr[idx].nl; /* hi - lo */
        if (r1 <= cap + 1e-16) { k_min = idx; break; }
        r1 -= cap;
    }
    double r2 = rem; int k_max = prep->ih[0].idx;
    for (int r = n - 1; r >= 0; --r) {
        int idx = prep->ih[r].idx;
        double cap = p_arr[idx].hi + p_arr[idx].nl;
        if (r2 <= cap + 1e-16) { k_max = idx; break; }
        r2 -= cap;
    }

    /* Weak duality: for ANY real lam_lo, lam_hi:
       min_{p in P, sum p = 1} sum p_i v_i >= lam_lo + sum (v_i - lam_lo) * p_i (using lower bound)
       max_{p in P, sum p = 1} sum p_i v_i <= lam_hi + sum (v_i - lam_hi) * p_i (using upper bound)
       Evaluated strictly under FE_UPWARD! */
    Fiv lam_l = fiv_pt(-v_arr[k_min].nl);
    double acc_nl = lam_l.nl;
    for (int i = 0; i < n; ++i) {
        if (p_arr[i].nl == 0.0 && p_arr[i].hi == 0.0) continue;
        Fiv diff = fiv_sub(v_arr[i], lam_l);
        Fiv term = fiv_mul(diff, p_arr[i]);
        acc_nl = acc_nl + term.nl;
    }

    Fiv lam_h = fiv_pt(v_arr[k_max].hi);
    double acc_hi = lam_h.hi;
    for (int i = 0; i < n; ++i) {
        if (p_arr[i].nl == 0.0 && p_arr[i].hi == 0.0) continue;
        Fiv diff = fiv_sub(v_arr[i], lam_h);
        Fiv term = fiv_mul(diff, p_arr[i]);
        acc_hi = acc_hi + term.hi;
    }

    out->nl = acc_nl;
    out->hi = acc_hi;
    return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
}

static inline int fiv_knapsack_bound(Fiv *out, int n, const Fiv *v_arr, const Fiv *p_arr, int do_audit, long long *sc) {
    FivKnapPrep prep;
    int rc = fiv_knap_prepare(&prep, n, v_arr);
    if (rc != R252_OK) return rc;
    return fiv_knapsack_bound_prep(out, &prep, v_arr, p_arr, do_audit, sc);
}

static int fiv_softmax_point(Fiv *out, Fiv x, const Fiv *k_iv, const Fiv *b_iv, int K) {
    Fiv lgs[R252_MAX_K], exps[R252_MAX_K];
    double mx = -INFINITY;
    for (int m = 0; m < K; ++m) {
        lgs[m] = fiv_add(fiv_mul(k_iv[m], x), b_iv[m]);
        if (!fiv_ok(lgs[m])) return R261_NEED_MPFR_FALLBACK;
        if (m == 0 || lgs[m].hi > mx) mx = lgs[m].hi;
    }
    Fiv sum = fiv_pt(0.0);
    for (int m = 0; m < K; ++m) {
        Fiv sh = fiv_sub(lgs[m], fiv_pt(mx));
        int rc = fiv_exp(&exps[m], sh);
        if (rc != R252_OK) return rc;
        sum = fiv_add(sum, exps[m]);
    }
    for (int m = 0; m < K; ++m) {
        int rc = fiv_div(&out[m], exps[m], sum);
        if (rc != R252_OK) return rc;
        if (out[m].nl > 0.0) out[m].nl = 0.0;
        if (out[m].hi > 1.0) out[m].hi = 1.0;
        if ((-out[m].nl) > out[m].hi) out[m].hi = -out[m].nl;
    }
    return R252_OK;
}

static int fiv_softmax_cell(Fiv *pi_out, double u_d, int u_inf, double v_d, int v_inf, const Fiv *k_iv, const Fiv *b_iv, int K) {
    if (u_inf && v_inf) {
        for (int m = 0; m < K; ++m) pi_out[m] = fiv_make(0.0, 1.0);
        return R252_OK;
    }
    if (u_inf || v_inf) {
        Fiv pt_x = fiv_pt(u_inf ? v_d : u_d);
        for (int m = 0; m < K; ++m) {
            Fiv sum = fiv_pt(1.0);
            int shi_inf = 0;
            for (int r = 0; r < K; ++r) {
                if (r == m) continue;
                Fiv dk = fiv_sub(k_iv[r], k_iv[m]);
                Fiv db = fiv_sub(b_iv[r], b_iv[m]);
                Fiv val = fiv_add(fiv_mul(dk, pt_x), db);
                Fiv ex;
                if (u_inf) {
                    if ((-dk.nl) < 0.0) shi_inf = 1;
                    else {
                        int rc = fiv_exp(&ex, val);
                        if (rc != R252_OK) return rc;
                        sum.hi = sum.hi + ex.hi;
                    }
                    if (dk.hi <= 0.0) {
                        int rc = fiv_exp(&ex, (dk.nl == 0.0 && dk.hi == 0.0) ? db : val);
                        if (rc != R252_OK) return rc;
                        sum.nl = sum.nl + ex.nl;
                    }
                } else {
                    if (dk.hi > 0.0) shi_inf = 1;
                    else {
                        int rc = fiv_exp(&ex, val);
                        if (rc != R252_OK) return rc;
                        sum.hi = sum.hi + ex.hi;
                    }
                    if ((-dk.nl) >= 0.0) {
                        int rc = fiv_exp(&ex, (dk.nl == 0.0 && dk.hi == 0.0) ? db : val);
                        if (rc != R252_OK) return rc;
                        sum.nl = sum.nl + ex.nl;
                    }
                }
            }
            if (shi_inf) pi_out[m].nl = 0.0;
            else pi_out[m].nl = (-1.0) / sum.hi;
            pi_out[m].hi = 1.0 / (-sum.nl);
            if (pi_out[m].nl > 0.0) pi_out[m].nl = 0.0;
            if (pi_out[m].hi > 1.0) pi_out[m].hi = 1.0;
            if ((-pi_out[m].nl) > pi_out[m].hi) pi_out[m].hi = -pi_out[m].nl;
        }
        return R252_OK;
    }

    Fiv x_iv = fiv_make(u_d, v_d);
    Fiv l_iv[R252_MAX_K], pu[R252_MAX_K], pv[R252_MAX_K];
    for (int m = 0; m < K; ++m) l_iv[m] = fiv_add(fiv_mul(k_iv[m], x_iv), b_iv[m]);
    for (int m = 0; m < K; ++m) {
        Fiv sum_iv = fiv_pt(1.0);
        int ov = 0;
        for (int r = 0; r < K; ++r) {
            if (r == m) continue;
            Fiv diff = fiv_sub(l_iv[r], l_iv[m]);
            if (diff.hi > 600.0) { ov = 1; continue; }
            Fiv ex;
            int rc = fiv_exp(&ex, diff);
            if (rc != R252_OK) return rc;
            sum_iv = fiv_add(sum_iv, ex);
        }
        if (ov) {
            pi_out[m].nl = 0.0;
            pi_out[m].hi = 1.0 / (-sum_iv.nl);
        } else {
            int rc = fiv_div(&pi_out[m], fiv_pt(1.0), sum_iv);
            if (rc != R252_OK) return rc;
        }
        if (pi_out[m].nl > 0.0) pi_out[m].nl = 0.0;
        if (pi_out[m].hi > 1.0) pi_out[m].hi = 1.0;
    }

    int rc = fiv_softmax_point(pu, fiv_pt(u_d), k_iv, b_iv, K);
    if (rc == R252_OK) rc = fiv_softmax_point(pv, fiv_pt(v_d), k_iv, b_iv, K);
    if (rc != R252_OK) return rc;

    for (int m = 0; m < K; ++m) {
        double c_nl = (pu[m].nl > pv[m].nl) ? pu[m].nl : pv[m].nl;
        if (c_nl < pi_out[m].nl) pi_out[m].nl = c_nl; /* tighten lo = max(lo, min(pu_lo, pv_lo)) */
        /* Monotonicity check for upper bound */
        Fiv fu = fiv_pt(0.0), dfu = fiv_pt(0.0), fv = fiv_pt(0.0), dfv = fiv_pt(0.0);
        int ok_e = 1;
        for (int jj = 0; jj < K && ok_e; ++jj) {
            if (jj == m) continue;
            Fiv dk = fiv_sub(k_iv[jj], k_iv[m]), db = fiv_sub(b_iv[jj], b_iv[m]);
            Fiv au = fiv_add(fiv_mul(dk, fiv_pt(u_d)), db), av = fiv_add(fiv_mul(dk, fiv_pt(v_d)), db);
            Fiv eu, ev;
            if (au.hi > 600.0 || av.hi > 600.0) { ok_e = 0; break; }
            if (fiv_exp(&eu, au) != R252_OK || fiv_exp(&ev, av) != R252_OK) { ok_e = 0; break; }
            fu = fiv_add(fu, eu); dfu = fiv_add(dfu, fiv_mul(dk, eu));
            fv = fiv_add(fv, ev); dfv = fiv_add(dfv, fiv_mul(dk, ev));
        }
        if (ok_e) {
            if ((-dfu.nl) >= 0.0 && pu[m].hi < pi_out[m].hi) pi_out[m].hi = pu[m].hi;
            else if (dfv.hi <= 0.0 && pv[m].hi < pi_out[m].hi) pi_out[m].hi = pv[m].hi;
        }
        if ((-pi_out[m].nl) > pi_out[m].hi) pi_out[m].hi = -pi_out[m].nl;
    }
    return R252_OK;
}

static int fiv_softmax_cell_dual(Fiv *pi_mid, Fiv *pi_box, Fiv *dpi_box, double u_d, double v_d, const Fiv *k_iv, const Fiv *b_iv, int K) {
    Fiv x_mid = fiv_pt(0.5 * (u_d + v_d));
    int rc = fiv_softmax_point(pi_mid, x_mid, k_iv, b_iv, K);
    if (rc == R252_OK) rc = fiv_softmax_cell(pi_box, u_d, 0, v_d, 0, k_iv, b_iv, K);
    if (rc != R252_OK) return rc;
    if (K == 2) {
        Fiv one = fiv_pt(1.0);
        Fiv pl = fiv_pt(-pi_box[0].nl), ph = fiv_pt(pi_box[0].hi);
        Fiv prod_u = fiv_mul(pl, fiv_sub(one, pl));
        Fiv prod_v = fiv_mul(ph, fiv_sub(one, ph));
        Fiv g_iv;
        g_iv.nl = (prod_u.nl > prod_v.nl) ? prod_u.nl : prod_v.nl;
        if ((-pi_box[0].nl) <= 0.5 && pi_box[0].hi >= 0.5) g_iv.hi = 0.25;
        else g_iv.hi = (prod_u.hi > prod_v.hi) ? prod_u.hi : prod_v.hi;
        Fiv dk = fiv_sub(k_iv[0], k_iv[1]);
        dpi_box[0] = fiv_mul(g_iv, dk);
        dpi_box[1] = fiv_neg(dpi_box[0]);
    } else {
        Fiv pu[R252_MAX_K], pv[R252_MAX_K];
        rc = fiv_softmax_point(pu, fiv_pt(u_d), k_iv, b_iv, K);
        if (rc == R252_OK) rc = fiv_softmax_point(pv, fiv_pt(v_d), k_iv, b_iv, K);
        if (rc != R252_OK) return rc;
        Fiv kbar = fiv_pt(0.0);
        double kb_nl = 0.0, kb_hi = 0.0;
        for (int r = 0; r < K; ++r) {
            Fiv t1 = fiv_mul(k_iv[r], pu[r]), t2 = fiv_mul(k_iv[r], pv[r]);
            kb_nl = kb_nl + t1.nl;
            kb_hi = kb_hi + t2.hi;
        }
        kbar.nl = kb_nl; kbar.hi = kb_hi;
        if ((-kbar.nl) > kbar.hi) kbar.hi = -kbar.nl;
        for (int m = 0; m < K; ++m) dpi_box[m] = fiv_mul(pi_box[m], fiv_sub(k_iv[m], kbar));
    }
    return R252_OK;
}

static int fiv_quad_range(Fiv *out, Fiv c2, Fiv c1, Fiv c0, double u_d, double v_d) {
    Fiv pts[2] = { fiv_pt(u_d), fiv_pt(v_d) };
    double nl = -INFINITY, hi = -INFINITY;
    for (int k = 0; k < 2; ++k) {
        Fiv r = fiv_add(fiv_add(fiv_mul(c2, fiv_sqr(pts[k])), fiv_mul(c1, pts[k])), c0);
        if (k == 0 || r.nl > nl) nl = r.nl;
        if (k == 0 || r.hi > hi) hi = r.hi;
    }
    if (c2.hi < 0.0 || (-c2.nl) > 0.0) {
        Fiv xst;
        if (fiv_div(&xst, fiv_neg(c1), fiv_mul_d(c2, 2.0)) == R252_OK) {
            double cl = (u_d > (-xst.nl)) ? u_d : (-xst.nl);
            double ch = (v_d < xst.hi) ? v_d : xst.hi;
            if (cl <= ch) {
                Fiv xv = fiv_make(cl, ch);
                Fiv r = fiv_add(fiv_add(fiv_mul(c2, fiv_sqr(xv)), fiv_mul(c1, xv)), c0);
                if (r.nl > nl) nl = r.nl;
                if (r.hi > hi) hi = r.hi;
            }
        } else {
            return R261_NEED_MPFR_FALLBACK;
        }
    } else {
        Fiv xv = fiv_make(u_d, v_d);
        Fiv r = fiv_add(fiv_add(fiv_mul(c2, fiv_sqr(xv)), fiv_mul(c1, xv)), c0);
        if (r.nl > nl) nl = r.nl;
        if (r.hi > hi) hi = r.hi;
    }
    out->nl = nl; out->hi = hi;
    return fiv_ok(*out) ? R252_OK : R261_NEED_MPFR_FALLBACK;
}

static inline Fiv fiv_intersect(Fiv a, Fiv b) {
    if (!fiv_ok(a)) return b;
    if (!fiv_ok(b)) return a;
    double nl = (a.nl < b.nl) ? a.nl : b.nl;
    double hi = (a.hi < b.hi) ? a.hi : b.hi;
    return ((-nl) <= hi) ? (Fiv){ nl, hi } : a;
}

typedef struct {
    int n_prev;
    int n_cur;
    int has_delta_taylor;
    double s_0;
    double s_rad;
    double delta_0;
    double delta_rad;
    Fiv *W_lik;
    Fiv *P_post;
    Fiv *K_prob;
    Fiv *a_cells;
    Fiv *Kr1_tail;
    Fiv *W_mid;
    Fiv *dW_dx;
    Fiv *P_mid;
    Fiv *M1_mid;
    Fiv *pdf_edges;
    Fiv *dE_pos;
    Fiv *dE_neg;
    Fiv *W_mid0;
    Fiv *dW_dd0;
    Fiv *dW_dd_mid;
    Fiv *d2W_dd2_mid;
    Fiv *dW_ds_mid;
    Fiv *sldm_mid;
    Fiv *P_mid0;
    Fiv *M1_mid0;
    Fiv *pdf_mid0_edges;
    Fiv *pdf_mid_edges;
    Fiv *dpdf_mid_edges;
    Fiv *a_base_cells;
    Fiv *a_d_cells;
} FivStepTensor;

static void free_fiv_step_tensor(FivStepTensor *st) {
    if (!st) return;
    free(st->W_lik); free(st->P_post); free(st->K_prob);
    free(st->a_cells); free(st->Kr1_tail);
    free(st->W_mid); free(st->dW_dx); free(st->P_mid);
    free(st->M1_mid); free(st->pdf_edges); free(st->dE_pos); free(st->dE_neg);
    free(st->W_mid0); free(st->dW_dd0); free(st->dW_dd_mid); free(st->d2W_dd2_mid);
    free(st->dW_ds_mid); free(st->sldm_mid); free(st->P_mid0); free(st->M1_mid0);
    free(st->pdf_mid0_edges); free(st->pdf_mid_edges); free(st->dpdf_mid_edges);
    free(st->a_base_cells); free(st->a_d_cells);
    memset(st, 0, sizeof(*st));
}

static inline void fiv_dtay_mul(
    Fiv A_base, Fiv A_d, Fiv B_base, Fiv B_d,
    Fiv sym_dd, Fiv sq_dd,
    Fiv *out_base, Fiv *out_d
) {
    Fiv slope_iv = fiv_add(fiv_mul(A_base, B_d), fiv_mul(A_d, B_base));
    double smid = 0.5 * ((-slope_iv.nl) + slope_iv.hi);
    if (!isfinite(smid)) smid = 0.0;
    Fiv s_pt = fiv_pt(smid);
    Fiv s_rem = fiv_mul(fiv_sub(slope_iv, s_pt), sym_dd);
    Fiv q_rem = fiv_mul(fiv_mul(A_d, B_d), sq_dd);
    *out_base = fiv_add(fiv_mul(A_base, B_base), fiv_add(s_rem, q_rem));
    *out_d = s_pt;
}


/* Independent zero-libm FE_UPWARD Fiv exact unimodal bounds on
   w_t(m; s) = prod_{j=0}^{d_aux-1} N(y_{t,j}; mu_{m,j}, s * r_{m,j}) over s in [s_a, s_b],
   with exact common power-of-2 scaling across all modes m (zero rounding error). */
static inline int fiv_eval_aux_1d_gauss(Fiv *out, Fiv e2, Fiv r_iv, Fiv s_iv) {
    Fiv sr = fiv_mul(s_iv, r_iv);
    Fiv two_sr = fiv_mul_d(sr, 2.0);
    Fiv two_pi_sr = fiv_mul(g_ftab.two_pi, sr);
    Fiv sq, inv_sq, ratio, ex;
    int rc = fiv_sqrt(&sq, two_pi_sr);
    if (rc == R252_OK) rc = fiv_div(&inv_sq, fiv_pt(1.0), sq);
    if (rc == R252_OK) rc = fiv_div(&ratio, e2, two_sr);
    if (rc == R252_OK) rc = fiv_exp(&ex, fiv_neg(ratio));
    if (rc == R252_OK) {
        *out = fiv_mul(inv_sq, ex);
        if (out->nl > 0.0) out->nl = 0.0;
        if (!fiv_ok(*out)) rc = R261_NEED_MPFR_FALLBACK;
    }
    return rc;
}

static int fiv_compute_aux_step_weights(int t, int K, Fiv s_iv, Fiv *w_out) {
    if (g_aux_invalid) return R252_ERR_INVALID_INPUT;
    if (!g_aux_enabled) return R252_OK;
    if (t < 0 || t >= g_aux_T || K != g_aux_K) return R252_ERR_INVALID_INPUT;
    double sa = -s_iv.nl, sb = s_iv.hi;
    Fiv sa_pt = fiv_pt(sa), sb_pt = fiv_pt(sb);
    int rc = R252_OK;
    double vmax = 0.0;
    for (int m = 0; m < K && rc == R252_OK; ++m) {
        Fiv prod = fiv_pt(1.0);
        for (int j = 0; j < g_aux_d && rc == R252_OK; ++j) {
            Fiv diff = fiv_sub(fiv_pt(g_aux_y[t * g_aux_d + j]), fiv_pt(g_aux_mu[m * g_aux_d + j]));
            Fiv e2 = fiv_sqr(diff);
            Fiv rj = fiv_pt(g_aux_r[m * g_aux_d + j]);
            Fiv fa, fb;
            rc = fiv_eval_aux_1d_gauss(&fa, e2, rj, sa_pt);
            if (rc == R252_OK) {
                if (sa == sb) fb = fa;
                else rc = fiv_eval_aux_1d_gauss(&fb, e2, rj, sb_pt);
            }
            if (rc == R252_OK) {
                /* Unimodal in s: min is at endpoint sa or sb; check interior stationary point s* = e^2 / r */
                double lo = ((-fa.nl) < (-fb.nl)) ? (-fa.nl) : (-fb.nl);
                double hi = (fa.hi > fb.hi) ? fa.hi : fb.hi;
                if (sa < sb) {
                    Fiv s_star;
                    rc = fiv_div(&s_star, e2, rj);
                    if (rc == R252_OK && s_star.hi > sa && (-s_star.nl) < sb) {
                        double clo = ((-s_star.nl) > sa) ? (-s_star.nl) : sa;
                        double chi = (s_star.hi < sb) ? s_star.hi : sb;
                        if (clo <= chi) {
                            Fiv fstar;
                            rc = fiv_eval_aux_1d_gauss(&fstar, e2, rj, fiv_make(clo, chi));
                            if (rc == R252_OK && fstar.hi > hi) hi = fstar.hi;
                        }
                    }
                }
                prod = fiv_mul(prod, fiv_make(lo, hi));
                if (!fiv_ok(prod)) rc = R261_NEED_MPFR_FALLBACK;
            }
        }
        w_out[m] = prod;
        if (prod.hi > vmax) vmax = prod.hi;
    }
    /* Exact common power-of-2 rescaling across all modes m if auxiliary product is tiny/huge */
    g_aux_step_shift[t] = 0;
    if (rc == R252_OK && vmax > 0.0 && (vmax < 1e-20 || vmax > 1e20)) {
        int ev = 0;
        frexp(vmax, &ev);
        int sh = -ev;
        int ld_ok = 1;
        for (int m = 0; m < K && ld_ok; ++m) {
            w_out[m].nl = fiv_ldexp_exact(w_out[m].nl, sh, &ld_ok);
            w_out[m].hi = fiv_ldexp_exact(w_out[m].hi, sh, &ld_ok);
        }
        if (!ld_ok) rc = R261_NEED_MPFR_FALLBACK;
        else g_aux_step_shift[t] = sh;
    }
    return rc;
}

static int fiv_compute_step_tensor(
    const R252Model1D *model, double y_t, double delta_a, double delta_b,
    const double *up, const double *vp, int n_prev,
    const double *uc, const double *vc, int n_cur,
    Fiv s_iv, int compute_taylor, int compute_affine, uint32_t eff_mode_mask,
    FivStepTensor *st, long long *sc, long long *tc
) {
    memset(st, 0, sizeof(*st));
    st->n_prev = n_prev; st->n_cur = n_cur;
    int K = model->K;
    size_t skp = (size_t)K * (size_t)n_prev, skc = (size_t)K * (size_t)n_cur;
    size_t skpc = skp * (size_t)n_cur, skpe = skp * (size_t)(n_cur - 1);

    st->W_lik  = (Fiv *)malloc(skp * sizeof(Fiv));
    st->P_post = (Fiv *)malloc(skpc * sizeof(Fiv));
    st->K_prob = (Fiv *)malloc(skpc * sizeof(Fiv));
    if (compute_taylor) {
        st->a_cells  = (Fiv *)malloc(skc * sizeof(Fiv));
        st->Kr1_tail = (Fiv *)malloc(skp * 2 * sizeof(Fiv));
    }
    int want_dtay = (compute_affine && !g_aux_enabled && (delta_a < delta_b));
    st->has_delta_taylor = want_dtay;
    if (want_dtay) {
        double d0 = 0.5 * (delta_a + delta_b);
        if (d0 < delta_a) d0 = delta_a;
        if (d0 > delta_b) d0 = delta_b;
        double dr1 = d0 + (-delta_a);
        double dr2 = delta_b + (-d0);
        st->delta_0 = d0;
        st->delta_rad = (dr1 > dr2) ? dr1 : dr2;
        double sa_d = -s_iv.nl, sb_d = s_iv.hi;
        if (sa_d < sb_d) {
            double s0 = 0.5 * (sa_d + sb_d);
            if (s0 < sa_d) s0 = sa_d;
            if (s0 > sb_d) s0 = sb_d;
            double sr1 = s0 + (-sa_d);
            double sr2 = sb_d + (-s0);
            st->s_0 = s0;
            st->s_rad = (sr1 > sr2) ? sr1 : sr2;
        } else {
            st->s_0 = sa_d;
            st->s_rad = 0.0;
        }
    }
    if (compute_affine) {
        st->W_mid     = (Fiv *)malloc(skp * sizeof(Fiv));
        st->dW_dx     = (Fiv *)malloc(skp * sizeof(Fiv));
        st->P_mid     = (Fiv *)malloc(skpc * sizeof(Fiv));
        st->M1_mid    = (Fiv *)malloc(skpc * sizeof(Fiv));
        st->pdf_edges = (Fiv *)malloc(skpe * sizeof(Fiv));
        st->dE_pos    = (Fiv *)malloc(skpc * sizeof(Fiv));
        st->dE_neg    = (Fiv *)malloc(skpc * sizeof(Fiv));
        if (want_dtay) {
            st->W_mid0         = (Fiv *)malloc(skp * sizeof(Fiv));
            st->dW_dd0         = (Fiv *)malloc(skp * sizeof(Fiv));
            st->dW_dd_mid      = (Fiv *)malloc(skp * sizeof(Fiv));
            st->d2W_dd2_mid    = (Fiv *)malloc(skp * sizeof(Fiv));
            st->dW_ds_mid      = (Fiv *)malloc(skp * sizeof(Fiv));
            st->sldm_mid       = (Fiv *)malloc(skp * sizeof(Fiv));
            st->P_mid0         = (Fiv *)malloc(skpc * sizeof(Fiv));
            st->M1_mid0        = (Fiv *)malloc(skpc * sizeof(Fiv));
            st->pdf_mid0_edges = (Fiv *)malloc(skpe * sizeof(Fiv));
            st->pdf_mid_edges  = (Fiv *)malloc(skpe * sizeof(Fiv));
            st->dpdf_mid_edges = (Fiv *)malloc(skpe * sizeof(Fiv));
            if (compute_taylor) {
                st->a_base_cells = (Fiv *)malloc(skc * sizeof(Fiv));
                st->a_d_cells    = (Fiv *)malloc(skc * sizeof(Fiv));
            }
        }
    }
    if (!st->W_lik || !st->P_post || !st->K_prob ||
        (compute_taylor && (!st->a_cells || !st->Kr1_tail || (want_dtay && (!st->a_base_cells || !st->a_d_cells)))) ||
        (compute_affine && (!st->W_mid || !st->dW_dx || !st->P_mid || !st->M1_mid || !st->pdf_edges || !st->dE_pos || !st->dE_neg)) ||
        (want_dtay && (!st->W_mid0 || !st->dW_dd0 || !st->dW_dd_mid || !st->d2W_dd2_mid || !st->dW_ds_mid || !st->sldm_mid ||
                       !st->P_mid0 || !st->M1_mid0 || !st->pdf_mid0_edges || !st->pdf_mid_edges || !st->dpdf_mid_edges))) {
        free_fiv_step_tensor(st);
        return R252_ERR_MEM;
    }

    int rc = R252_OK;
    Fiv y_iv = (delta_a == 0.0 && delta_b == 0.0) ? fiv_pt(y_t) : fiv_sub(fiv_pt(y_t), fiv_make(delta_a, delta_b));
    Fiv aux_w[R252_MAX_K];
    for (int mk = 0; mk < K; ++mk) aux_w[mk] = fiv_pt(1.0);
    if (g_aux_enabled) {
        int rc_aux = fiv_compute_aux_step_weights(g_aux_cur_t, K, s_iv, aux_w);
        if (rc_aux != R252_OK) { free_fiv_step_tensor(st); return rc_aux; }
    }
    Fiv two_s_iv = fiv_mul_d(s_iv, 2.0);
    Fiv sq_s, sq_2, sq_2s;
    rc = fiv_sqrt(&sq_s, s_iv);
    if (rc == R252_OK) rc = fiv_sqrt(&sq_2, fiv_pt(2.0));
    if (rc == R252_OK) sq_2s = fiv_mul(sq_s, sq_2);

    Fiv pdf_me_buf[R252_MAX_CELLS_STEP];

    for (int m = 0; m < K && rc == R252_OK; ++m) {
        int mode_aff = compute_affine && (((eff_mode_mask >> m) & 1U) != 0U);
        Fiv am = fiv_pt(model->a[m]), cm = fiv_pt(model->c[m]), qm = fiv_pt(model->q[m]);
        Fiv rm = fiv_pt(model->r[m]), Cm = fiv_pt(model->C_obs[m]), dm = fiv_pt(model->d_obs[m]);
        Fiv v_obs = fiv_mul(s_iv, rm), C2 = fiv_sqr(Cm), C2q = fiv_mul(C2, qm);
        Fiv S_inn = fiv_add(C2q, v_obs);
        Fiv v_star, sig_star, inv_sig, kg, one_mkC;
        rc = fiv_div(&v_star, fiv_mul(qm, v_obs), S_inn);
        if (rc == R252_OK) rc = fiv_sqrt(&sig_star, v_star);
        if (rc == R252_OK) rc = fiv_div(&inv_sig, fiv_pt(1.0), sig_star);
        if (rc == R252_OK) rc = fiv_div(&kg, fiv_mul(qm, Cm), S_inn);
        if (rc == R252_OK) rc = fiv_div(&one_mkC, v_obs, S_inn);
        if (rc != R252_OK) break;

        FivPdfCtx pdf_S, pdf_vs, pdf_S2;
        rc = fiv_pdf_ctx_init(&pdf_S, S_inn);
        if (rc == R252_OK) rc = fiv_pdf_ctx_init(&pdf_vs, v_star);
        if (rc != R252_OK) break;

        Fiv ymd = fiv_sub(y_iv, dm);
        Fiv kg_ymd = fiv_mul(kg, ymd);
        Fiv nmax = fiv_pt(0.0);
        if (mode_aff) {
            rc = fiv_norm_pdf_fast(&nmax, fiv_pt(0.0), fiv_pt(0.0), &pdf_vs);
            if (rc != R252_OK) break;
        }

        Fiv v_obs2, S_inn2, v_star2, sig_star2, inv_sig2, kg2, one_mkC2, kg_ymd2;
        if (compute_taylor && model->C_obs[m] != 0.0) {
            v_obs2 = fiv_mul_d(v_obs, 2.0);
            S_inn2 = fiv_add(C2q, v_obs2);
            rc = fiv_div(&v_star2, fiv_mul(qm, v_obs2), S_inn2);
            if (rc == R252_OK) rc = fiv_sqrt(&sig_star2, v_star2);
            if (rc == R252_OK) rc = fiv_div(&inv_sig2, fiv_pt(1.0), sig_star2);
            if (rc == R252_OK) rc = fiv_div(&kg2, fiv_mul(qm, Cm), S_inn2);
            if (rc == R252_OK) rc = fiv_div(&one_mkC2, v_obs2, S_inn2);
            if (rc == R252_OK) rc = fiv_pdf_ctx_init(&pdf_S2, S_inn2);
            if (rc != R252_OK) break;
            kg_ymd2 = fiv_mul(kg2, ymd);
        }

        if (compute_taylor) {
            Fiv qA, qC, qE;
            rc = fiv_div(&qA, C2, rm);
            if (rc == R252_OK) rc = fiv_div(&qC, fiv_mul_d(fiv_mul(Cm, ymd), -2.0), rm);
            if (rc == R252_OK) rc = fiv_div(&qE, fiv_sqr(ymd), rm);
            Fiv ymd0_a = want_dtay ? fiv_sub(fiv_sub(fiv_pt(y_t), fiv_pt(st->delta_0)), dm) : ymd;
            Fiv sdd_a  = want_dtay ? fiv_make(-st->delta_rad, st->delta_rad) : fiv_pt(0.0);
            Fiv sqdd_a = want_dtay ? fiv_make(0.0, st->delta_rad * st->delta_rad) : fiv_pt(0.0);
            for (int i = 0; i < n_cur && rc == R252_OK; ++i) {
                int ui_inf = isinf(uc[i]) && uc[i] < 0.0, vi_inf = isinf(vc[i]) && vc[i] > 0.0;
                Fiv *dst = &st->a_cells[m * n_cur + i];
                if (model->C_obs[m] == 0.0) {
                    *dst = qE;
                    if (dst->nl > 0.0) dst->nl = 0.0;
                    if (want_dtay) {
                        Fiv a0_iv, ad_iv;
                        rc = fiv_div(&a0_iv, fiv_add(fiv_sqr(ymd0_a), sqdd_a), rm);
                        if (rc == R252_OK) rc = fiv_div(&ad_iv, fiv_mul_d(ymd0_a, -2.0), rm);
                        double adm = 0.5 * ((-ad_iv.nl) + ad_iv.hi); if (!isfinite(adm)) adm = 0.0;
                        Fiv ad_pt = fiv_pt(adm);
                        st->a_base_cells[m * n_cur + i] = fiv_add(a0_iv, fiv_mul(fiv_sub(ad_iv, ad_pt), sdd_a));
                        st->a_d_cells[m * n_cur + i] = ad_pt;
                    }
                } else if (!ui_inf && !vi_inf) {
                    Fiv z_c = fiv_sub(ymd, fiv_mul(Cm, fiv_make(uc[i], vc[i])));
                    rc = fiv_div(dst, fiv_sqr(z_c), rm);
                    if (dst->nl > 0.0) dst->nl = 0.0;
                    if ((-dst->nl) > dst->hi) dst->hi = -dst->nl;
                    if (rc == R252_OK && want_dtay) {
                        Fiv z0_c = fiv_sub(ymd0_a, fiv_mul(Cm, fiv_make(uc[i], vc[i])));
                        Fiv a0_iv, ad_iv;
                        rc = fiv_div(&a0_iv, fiv_add(fiv_sqr(z0_c), sqdd_a), rm);
                        if (rc == R252_OK) rc = fiv_div(&ad_iv, fiv_mul_d(z0_c, -2.0), rm);
                        double adm = 0.5 * ((-ad_iv.nl) + ad_iv.hi); if (!isfinite(adm)) adm = 0.0;
                        Fiv ad_pt = fiv_pt(adm);
                        st->a_base_cells[m * n_cur + i] = fiv_add(a0_iv, fiv_mul(fiv_sub(ad_iv, ad_pt), sdd_a));
                        st->a_d_cells[m * n_cur + i] = ad_pt;
                    }
                } else {
                    Fiv x0;
                    rc = fiv_div(&x0, ymd, Cm);
                    double mn_r = 0.0;
                    if (rc == R252_OK && ui_inf && !vi_inf && (-x0.nl) > vc[i]) {
                        Fiv vr; rc = fiv_quad_range(&vr, qA, qC, qE, vc[i], vc[i]);
                        if (rc == R252_OK && (-vr.nl) > 0.0) mn_r = -vr.nl;
                    } else if (rc == R252_OK && vi_inf && !ui_inf && x0.hi < uc[i]) {
                        Fiv vr; rc = fiv_quad_range(&vr, qA, qC, qE, uc[i], uc[i]);
                        if (rc == R252_OK && (-vr.nl) > 0.0) mn_r = -vr.nl;
                    }
                    dst->nl = -mn_r; dst->hi = INFINITY;
                    if (want_dtay) {
                        st->a_base_cells[m * n_cur + i] = *dst;
                        st->a_d_cells[m * n_cur + i] = fiv_pt(0.0);
                    }
                }
            }
        }

        for (int j = 0; j < n_prev && rc == R252_OK; ++j) {
            int uj_inf = isinf(up[j]) && up[j] < 0.0, vj_inf = isinf(vp[j]) && vp[j] > 0.0;
            Fiv mu_pr;
            if (uj_inf || vj_inf) {
                if (model->a[m] == 0.0) mu_pr = cm;
                else if (uj_inf && vj_inf) mu_pr = fiv_make(-INFINITY, INFINITY);
                else if (uj_inf) {
                    Fiv te = fiv_add(fiv_mul(am, fiv_pt(vp[j])), cm);
                    if (model->a[m] > 0.0) mu_pr = fiv_make(-INFINITY, te.hi);
                    else mu_pr = fiv_make(-te.nl, INFINITY);
                } else {
                    Fiv te = fiv_add(fiv_mul(am, fiv_pt(up[j])), cm);
                    if (model->a[m] > 0.0) mu_pr = fiv_make(-te.nl, INFINITY);
                    else mu_pr = fiv_make(-INFINITY, te.hi);
                }
            } else {
                mu_pr = fiv_add(fiv_mul(am, fiv_make(up[j], vp[j])), cm);
            }

            Fiv m_star, m_star_mid, W_lik2, m_star2;

            #define FIV_CALC_W_MS(PDF_CTX, SQ_FAC, ONE_MK, KG_Y, W_OUT, MS_OUT) do { \
                if (isnan(mu_pr.nl) || isnan(mu_pr.hi)) { rc = R261_NEED_MPFR_FALLBACK; } else if (!isfinite(mu_pr.nl) || !isfinite(mu_pr.hi)) { \
                    if (model->C_obs[m] == 0.0) { \
                        Fiv rl; rc = fiv_norm_pdf_fast(&rl, y_iv, dm, &(PDF_CTX)); \
                        if (rc == R252_OK) (W_OUT) = fiv_mul((SQ_FAC), rl); \
                    } else { \
                        Fiv rl; \
                        if (isfinite(mu_pr.nl)) { \
                            Fiv yep = fiv_add(fiv_mul(Cm, fiv_pt(-mu_pr.nl)), dm); \
                            int take_ep = (model->C_obs[m] > 0.0) ? (y_iv.hi < (-yep.nl)) : ((-y_iv.nl) > yep.hi); \
                            rc = fiv_norm_pdf_fast(&rl, y_iv, take_ep ? yep : y_iv, &(PDF_CTX)); \
                        } else if (isfinite(mu_pr.hi)) { \
                            Fiv yep = fiv_add(fiv_mul(Cm, fiv_pt(mu_pr.hi)), dm); \
                            int take_ep = (model->C_obs[m] > 0.0) ? ((-y_iv.nl) > yep.hi) : (y_iv.hi < (-yep.nl)); \
                            rc = fiv_norm_pdf_fast(&rl, y_iv, take_ep ? yep : y_iv, &(PDF_CTX)); \
                        } else { \
                            rc = fiv_norm_pdf_fast(&rl, y_iv, y_iv, &(PDF_CTX)); \
                        } \
                        if (rc == R252_OK) { Fiv tmp = fiv_mul((SQ_FAC), rl); (W_OUT) = fiv_make(0.0, tmp.hi); } \
                    } \
                    (MS_OUT) = fiv_make(-INFINITY, INFINITY); \
                    if (isfinite(mu_pr.nl)) { \
                        Fiv t = fiv_add(fiv_mul((ONE_MK), fiv_pt(-mu_pr.nl)), (KG_Y)); \
                        (MS_OUT).nl = t.nl; \
                    } else if (isfinite(mu_pr.hi)) { \
                        Fiv t = fiv_add(fiv_mul((ONE_MK), fiv_pt(mu_pr.hi)), (KG_Y)); \
                        (MS_OUT).hi = t.hi; \
                    } \
                } else { \
                    Fiv yhp = fiv_add(fiv_mul(Cm, mu_pr), dm); \
                    Fiv l1, l2, pk; \
                    rc = fiv_norm_pdf_fast(&l1, y_iv, fiv_pt(-yhp.nl), &(PDF_CTX)); \
                    if (rc == R252_OK) rc = fiv_norm_pdf_fast(&l2, y_iv, fiv_pt(yhp.hi), &(PDF_CTX)); \
                    if (rc == R252_OK) { \
                        Fiv lr; \
                        lr.nl = (l1.nl > l2.nl) ? l1.nl : l2.nl; \
                        if ((-yhp.nl) <= y_iv.hi && yhp.hi >= (-y_iv.nl)) { \
                            rc = fiv_norm_pdf_fast(&pk, y_iv, y_iv, &(PDF_CTX)); \
                            lr.hi = pk.hi; \
                        } else lr.hi = (l1.hi > l2.hi) ? l1.hi : l2.hi; \
                        if (rc == R252_OK) (W_OUT) = fiv_mul((SQ_FAC), lr); \
                    } \
                    (MS_OUT) = fiv_add(fiv_mul((ONE_MK), mu_pr), (KG_Y)); \
                } \
            } while (0)

            Fiv m_star_mid0 = fiv_pt(0.0), v_star0 = v_star, sig_star0 = sig_star, inv_sig0 = inv_sig;
            Fiv S_inn0 = S_inn, kg0 = kg, one_mkC0 = one_mkC, sq_s0 = sq_s;
            FivPdfCtx pdf_S0 = pdf_S, pdf_vs0 = pdf_vs;
            Fiv y0_iv = want_dtay ? fiv_sub(fiv_pt(y_t), fiv_pt(st->delta_0)) : y_iv;
            if (want_dtay && st->s_rad > 0.0 && rc == R252_OK) {
                Fiv s0_iv = fiv_pt(st->s_0);
                Fiv v_obs0 = fiv_mul(s0_iv, rm);
                S_inn0 = fiv_add(C2q, v_obs0);
                rc = fiv_sqrt(&sq_s0, s0_iv);
                if (rc == R252_OK) rc = fiv_div(&v_star0, fiv_mul(qm, v_obs0), S_inn0);
                if (rc == R252_OK) rc = fiv_sqrt(&sig_star0, v_star0);
                if (rc == R252_OK) rc = fiv_div(&inv_sig0, fiv_pt(1.0), sig_star0);
                if (rc == R252_OK) rc = fiv_div(&kg0, fiv_mul(qm, Cm), S_inn0);
                if (rc == R252_OK) rc = fiv_div(&one_mkC0, v_obs0, S_inn0);
                if (rc == R252_OK) rc = fiv_pdf_ctx_init(&pdf_S0, S_inn0);
                if (rc == R252_OK) rc = fiv_pdf_ctx_init(&pdf_vs0, v_star0);
            }
            Fiv kg0_y0md = want_dtay ? fiv_mul(kg0, fiv_sub(y0_iv, dm)) : kg_ymd;
            Fiv S_inn_sq = want_dtay ? fiv_sqr(S_inn) : fiv_pt(1.0);

            FIV_CALC_W_MS(pdf_S, sq_s, one_mkC, kg_ymd, st->W_lik[m * n_prev + j], m_star);
            if (mode_aff && !uj_inf && !vj_inf && rc == R252_OK) {
                Fiv yhp = fiv_add(fiv_mul(Cm, mu_pr), dm);
                Fiv diff_y = fiv_sub(y_iv, yhp);
                Fiv sl;
                rc = fiv_div(&sl, fiv_mul(fiv_mul(Cm, am), diff_y), S_inn);
                if (rc == R252_OK) st->dW_dx[m * n_prev + j] = fiv_mul(st->W_lik[m * n_prev + j], sl);
                Fiv mid_iv = fiv_pt(0.5 * (up[j] + vp[j]));
                Fiv mu_mid = fiv_add(fiv_mul(am, mid_iv), cm);
                Fiv yh_mid = fiv_add(fiv_mul(Cm, mu_mid), dm);
                Fiv rl;
                if (rc == R252_OK) rc = fiv_norm_pdf_fast(&rl, y_iv, yh_mid, &pdf_S);
                if (rc == R252_OK) st->W_mid[m * n_prev + j] = fiv_mul(sq_s, rl);
                m_star_mid = fiv_add(fiv_mul(one_mkC, mu_mid), kg_ymd);
                if (want_dtay && rc == R252_OK) {
                    m_star_mid0 = fiv_add(fiv_mul(one_mkC0, mu_mid), kg0_y0md);
                    Fiv rl0;
                    rc = fiv_norm_pdf_fast(&rl0, y0_iv, yh_mid, &pdf_S0);
                    if (rc == R252_OK) st->W_mid0[m * n_prev + j] = fiv_mul(sq_s0, rl0);
                    Fiv dy0 = fiv_sub(y0_iv, yh_mid), sld0;
                    if (rc == R252_OK) rc = fiv_div(&sld0, dy0, S_inn0);
                    if (rc == R252_OK) st->dW_dd0[m * n_prev + j] = fiv_mul(st->W_mid0[m * n_prev + j], sld0);
                    Fiv dym = fiv_sub(y_iv, yh_mid), sldm;
                    if (rc == R252_OK) rc = fiv_div(&sldm, dym, S_inn);
                    if (rc == R252_OK) {
                        st->sldm_mid[m * n_prev + j] = sldm;
                        st->dW_dd_mid[m * n_prev + j] = fiv_mul(st->W_mid[m * n_prev + j], sldm);
                    }
                    Fiv dy2_m_S = fiv_sub(fiv_sqr(dym), S_inn), sld2m;
                    if (rc == R252_OK) rc = fiv_div(&sld2m, dy2_m_S, S_inn_sq);
                    if (rc == R252_OK) st->d2W_dd2_mid[m * n_prev + j] = fiv_mul(st->W_mid[m * n_prev + j], sld2m);
                    if (rc == R252_OK && st->s_rad == 0.0) {
                        Fiv sdd = fiv_make(-st->delta_rad, st->delta_rad);
                        Fiv hdd2 = fiv_make(0.0, 0.5 * (st->delta_rad * st->delta_rad));
                        st->dW_dd_mid[m * n_prev + j] = fiv_intersect(
                            st->dW_dd_mid[m * n_prev + j],
                            fiv_add(st->dW_dd0[m * n_prev + j], fiv_mul(st->d2W_dd2_mid[m * n_prev + j], sdd))
                        );
                        Fiv w_t1 = fiv_add(st->W_mid0[m * n_prev + j], fiv_mul(st->dW_dd_mid[m * n_prev + j], sdd));
                        Fiv w_t2 = fiv_add(fiv_add(st->W_mid0[m * n_prev + j], fiv_mul(st->dW_dd0[m * n_prev + j], sdd)),
                                           fiv_mul(st->d2W_dd2_mid[m * n_prev + j], hdd2));
                        st->W_mid[m * n_prev + j] = fiv_intersect(st->W_mid[m * n_prev + j], fiv_intersect(w_t1, w_t2));
                    }
                    if (rc == R252_OK && st->s_rad > 0.0) {
                        Fiv c2q_sS;
                        rc = fiv_div(&c2q_sS, C2q, fiv_mul(s_iv, S_inn));
                        if (rc == R252_OK) {
                            Fiv sl_ds = fiv_mul_d(fiv_add(c2q_sS, fiv_mul(rm, fiv_sqr(sldm))), 0.5);
                            st->dW_ds_mid[m * n_prev + j] = fiv_mul(st->W_mid[m * n_prev + j], sl_ds);
                        }
                    } else if (rc == R252_OK) {
                        st->dW_ds_mid[m * n_prev + j] = fiv_pt(0.0);
                    }
                }
            }

            size_t row_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)n_cur;
            if (rc == R252_OK && g_aux_enabled) {
                st->W_lik[m * n_prev + j] = fiv_mul(st->W_lik[m * n_prev + j], aux_w[m]);
                if (!fiv_ok(st->W_lik[m * n_prev + j])) rc = R261_NEED_MPFR_FALLBACK;
                if (rc == R252_OK && mode_aff && !uj_inf && !vj_inf) {
                    st->W_mid[m * n_prev + j] = fiv_mul(st->W_mid[m * n_prev + j], aux_w[m]);
                    st->dW_dx[m * n_prev + j] = fiv_mul(st->dW_dx[m * n_prev + j], aux_w[m]);
                    if (!fiv_ok(st->W_mid[m * n_prev + j]) || !fiv_ok(st->dW_dx[m * n_prev + j])) rc = R261_NEED_MPFR_FALLBACK;
                }
            }
            if (rc == R252_OK) rc = fiv_norm_partition_slabs(&st->P_post[row_off], uc, vc, n_cur, m_star, inv_sig, -sig_star.nl);
            if (rc == R252_OK) {
                for (int i = 0; i < n_cur; ++i) st->K_prob[row_off + i] = fiv_mul(st->W_lik[m * n_prev + j], st->P_post[row_off + i]);
                rc = fiv_audit_simplex(&st->P_post[row_off], n_cur, sc);
            }
            if (mode_aff && !uj_inf && !vj_inf && rc == R252_OK) {
                if (want_dtay) {
                    if (st->s_rad == 0.0) {
                        rc = fiv_norm_partition_slabs(&st->P_mid0[row_off], uc, vc, n_cur, m_star_mid0, inv_sig0, -sig_star0.nl);
                    } else {
                        rc = fiv_norm_partition_slabs(&st->P_mid[row_off], uc, vc, n_cur, m_star_mid, inv_sig, -sig_star.nl);
                    }
                } else {
                    rc = fiv_norm_partition_slabs(&st->P_mid[row_off], uc, vc, n_cur, m_star_mid, inv_sig, -sig_star.nl);
                }
            }
            if (mode_aff && !uj_inf && !vj_inf && rc == R252_OK) {
                size_t e_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)(n_cur - 1);
                int ms_fin = isfinite(m_star.nl) && isfinite(m_star.hi);
                for (int r = 0; r < n_cur - 1 && rc == R252_OK; ++r) {
                    Fiv xr = fiv_pt(vc[r]);
                    rc = fiv_norm_pdf_fast(&pdf_me_buf[r], xr, m_star_mid, &pdf_vs);
                    if (rc == R252_OK) {
                        if (ms_fin) rc = fiv_norm_pdf_fast(&st->pdf_edges[e_off + r], xr, m_star, &pdf_vs);
                        else st->pdf_edges[e_off + r] = fiv_make(0.0, nmax.hi);
                    }
                    if (want_dtay && rc == R252_OK) {
                        rc = fiv_norm_pdf_fast(&st->pdf_mid0_edges[e_off + r], xr, m_star_mid0, &pdf_vs0);
                        st->pdf_mid_edges[e_off + r] = pdf_me_buf[r];
                        Fiv dxr_m = fiv_sub(xr, m_star_mid), sl_pdf;
                        if (rc == R252_OK) rc = fiv_div(&sl_pdf, dxr_m, v_star);
                        if (rc == R252_OK) st->dpdf_mid_edges[e_off + r] = fiv_mul(pdf_me_buf[r], sl_pdf);
                    }
                }
                if (want_dtay && rc == R252_OK) {
                    Fiv sdd_p = fiv_make(-st->delta_rad, st->delta_rad);
                    for (int i = 0; i < n_cur; ++i) {
                        Fiv dpdf_i;
                        if (i == 0) dpdf_i = pdf_me_buf[0];
                        else if (i == n_cur - 1) dpdf_i = fiv_neg(pdf_me_buf[n_cur - 2]);
                        else dpdf_i = fiv_sub(pdf_me_buf[i], pdf_me_buf[i - 1]);
                        if (st->s_rad == 0.0) {
                            Fiv pmv = fiv_add(st->P_mid0[row_off + i], fiv_mul(fiv_mul(kg, dpdf_i), sdd_p));
                            if (pmv.nl > 0.0) pmv.nl = 0.0;
                            if (pmv.hi > 1.0) pmv.hi = 1.0;
                            st->P_mid[row_off + i] = fiv_intersect(st->P_post[row_off + i], pmv);
                        } else {
                            Fiv p0mv = fiv_sub(st->P_mid[row_off + i], fiv_mul(fiv_mul(kg, dpdf_i), sdd_p));
                            if (p0mv.nl > 0.0) p0mv.nl = 0.0;
                            if (p0mv.hi > 1.0) p0mv.hi = 1.0;
                            st->P_mid0[row_off + i] = fiv_intersect(st->P_post[row_off + i], p0mv);
                        }
                    }
                }
                for (int i = 1; i < n_cur - 1 && rc == R252_OK; ++i) {
                    Fiv xb = fiv_pt(0.5 * (uc[i] + vc[i]));
                    Fiv p1 = fiv_mul(fiv_sub(m_star_mid, xb), st->P_mid[row_off + i]);
                    Fiv p2 = fiv_mul(v_star, fiv_sub(pdf_me_buf[i - 1], pdf_me_buf[i]));
                    st->M1_mid[row_off + i] = fiv_add(p1, p2);
                    if (want_dtay && rc == R252_OK) {
                        Fiv p1_0 = fiv_mul(fiv_sub(m_star_mid0, xb), st->P_mid0[row_off + i]);
                        Fiv p2_0 = fiv_mul(v_star0, fiv_sub(st->pdf_mid0_edges[e_off + i - 1], st->pdf_mid0_edges[e_off + i]));
                        st->M1_mid0[row_off + i] = fiv_add(p1_0, p2_0);
                    }

                    Fiv pbu = st->pdf_edges[e_off + i - 1], pbv = st->pdf_edges[e_off + i];
                    Fiv *ps = &st->dE_pos[row_off + i], *ng = &st->dE_neg[row_off + i];
                    if (isfinite(m_star.nl) && (-m_star.nl) >= vc[i]) {
                        *ps = fiv_pt(0.0); *ng = fiv_sub(pbv, pbu);
                        if (ng->nl > 0.0) ng->nl = 0.0;
                        if ((-ng->nl) > ng->hi) ng->hi = -ng->nl;
                    } else if (isfinite(m_star.hi) && m_star.hi <= uc[i]) {
                        *ng = fiv_pt(0.0); *ps = fiv_sub(pbu, pbv);
                        if (ps->nl > 0.0) ps->nl = 0.0;
                        if ((-ps->nl) > ps->hi) ps->hi = -ps->nl;
                    } else {
                        double ph = nmax.hi + pbv.nl; /* nmax.hi - pbv.lo rounded UP */
                        double nh = nmax.hi + pbu.nl;
                        if (ph < 0.0) ph = 0.0;
                        if (nh < 0.0) nh = 0.0;
                        *ps = fiv_make(0.0, ph);
                        *ng = fiv_make(0.0, nh);
                    }
                }
            }

            if (compute_taylor && rc == R252_OK) {
                if (model->C_obs[m] != 0.0) {
                    FIV_CALC_W_MS(pdf_S2, sq_2s, one_mkC2, kg_ymd2, W_lik2, m_star2);
                }
                for (int ts = 0; ts < 2 && rc == R252_OK; ++ts) {
                    if (tc) (*tc)++;
                    int ti = (ts == 0) ? 0 : (n_cur - 1);
                    size_t tidx = ((size_t)m * (size_t)n_prev + (size_t)j) * 2 + (size_t)ts;
                    Fiv ac = st->a_cells[m * n_cur + ti];
                    if (model->C_obs[m] == 0.0) {
                        st->Kr1_tail[tidx] = fiv_mul(ac, st->K_prob[row_off + ti]);
                    } else {
                        /* ac >= 0 and K_prob >= 0: lo_nl = ac.nl * (-K_prob.nl) */
                        double nl_k = ac.nl * (-st->K_prob[row_off + ti].nl);
                        Fiv um;
                        rc = fiv_div(&um, fiv_pt(-ac.nl), two_s_iv);
                        Fiv ues = g_ftab.two_over_e;
                        if (rc == R252_OK && (-um.nl) >= 2.0) {
                            Fiv ul = fiv_pt(-um.nl), ex;
                            rc = fiv_exp(&ex, fiv_mul_d(ul, -0.5));
                            if (rc == R252_OK) ues = fiv_mul(ul, ex);
                        }
                        Fiv c1t = fiv_mul(two_s_iv, ues);
                        int ui_inf = isinf(uc[ti]) && uc[ti] < 0.0, vi_inf = isinf(vc[ti]) && vc[ti] > 0.0;
                        Fiv sl2;
                        if (rc == R252_OK) rc = fiv_norm_slab(&sl2, uc[ti], ui_inf, vc[ti], vi_inf, m_star2, inv_sig2, -sig_star2.nl);
                        if (rc == R252_OK) {
                            Fiv u1 = fiv_mul(c1t, fiv_mul(W_lik2, sl2));
                            st->Kr1_tail[tidx].nl = nl_k;
                            st->Kr1_tail[tidx].hi = (u1.hi > (-nl_k)) ? u1.hi : (-nl_k);
                        }
                    }
                }
            }
            #undef FIV_CALC_W_MS
        }
    }
    if (rc != R252_OK) free_fiv_step_tensor(st);
    return rc;
}

static int fiv_run_affine_step_update(
    const R252Model1D *model, Fiv s_pt,
    const double *up, const double *vp, int n_prev,
    const double *uc, const double *vc, int n_cur,
    const FivStepTensor *st, const Fiv *pi_t, const Fiv *pim_t, const Fiv *dpi_t,
    int k_rows, int K, uint32_t eff_mode_mask, const Fiv *V0_next_m,
    const Fiv *V0_std, Fiv *V0_out,
    const Fiv *Vc_cur, const Fiv *Vb_cur, const Fiv *Vd_cur, const Fiv *Vs_cur, const Fiv *Ve_cur,
    Fiv *Vc_nxt, Fiv *Vb_nxt, Fiv *Vd_nxt, Fiv *Vs_nxt, Fiv *Ve_nxt,
    long long *sc
) {
    int rc = R252_OK;
    Fiv sm[R252_MAX_K], kg_m[R252_MAX_K], kg2_m[R252_MAX_K], rm_m[R252_MAX_K];
    Fiv dv_arr[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv dv_split[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv dv_d[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv dv_s[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv Vc_split[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv Ve_split[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv dl_arr[R252_MAX_CELLS_STEP], dr_arr[R252_MAX_CELLS_STEP];
    Fiv comb_aff[R252_MAX_K * R252_MAX_CELLS_STEP];
    FivKnapPrep prep_m[R252_MAX_K], prep_cs[R252_MAX_K], prep_ds[R252_MAX_K], prep_ss[R252_MAX_K], prep_es[R252_MAX_K];
    int use_dtay = st->has_delta_taylor;
    int has_vb = (Vb_cur != NULL);
    int has_vd = (use_dtay && Vd_cur != NULL);
    int use_stay = (has_vd && st->s_rad > 0.0 && Vs_cur != NULL);
    Fiv sym_ddelta = use_dtay ? fiv_make(-st->delta_rad, st->delta_rad) : fiv_pt(0.0);
    Fiv half_sq_ddelta = use_dtay ? fiv_make(0.0, 0.5 * (st->delta_rad * st->delta_rad)) : fiv_pt(0.0);
    Fiv sym_ds = (use_dtay && st->s_rad > 0.0) ? fiv_make(-st->s_rad, st->s_rad) : fiv_pt(0.0);

    for (int m = 0; m < K; ++m) {
        Fiv am = fiv_pt(model->a[m]), rm = fiv_pt(model->r[m]), qm = fiv_pt(model->q[m]), Cm = fiv_pt(model->C_obs[m]);
        Fiv sr = fiv_mul(s_pt, rm), S = fiv_add(fiv_mul(fiv_sqr(Cm), qm), sr);
        rc = fiv_div(&sm[m], sr, S);
        if (rc != R252_OK) return rc;
        sm[m] = fiv_mul(am, sm[m]);
        rm_m[m] = rm;
        rc = fiv_div(&kg_m[m], fiv_mul(qm, Cm), S);
        if (rc != R252_OK) return rc;
        kg2_m[m] = fiv_sqr(kg_m[m]);
        for (int r = 0; r < n_cur - 1; ++r) dv_arr[m * (n_cur - 1) + r] = fiv_sub(Vc_cur[m * n_cur + r + 1], Vc_cur[m * n_cur + r]);
        for (int i = 0; i < n_cur; ++i) {
            Fiv vei = has_vd ? fiv_add(Ve_cur[m * n_cur + i], fiv_mul(Vd_cur[m * n_cur + i], sym_ddelta)) : Ve_cur[m * n_cur + i];
            if (use_stay) vei = fiv_add(vei, fiv_mul(Vs_cur[m * n_cur + i], sym_ds));
            comb_aff[m * n_cur + i] = fiv_add(Vc_cur[m * n_cur + i], vei);
            if (use_dtay && (i == 0 || i == n_cur - 1)) {
                double tmid = 0.5 * ((-Ve_cur[m * n_cur + i].nl) + Ve_cur[m * n_cur + i].hi);
                if (!isfinite(tmid)) tmid = 0.0;
                Fiv tcp = fiv_pt(tmid);
                Vc_split[m * n_cur + i] = tcp;
                Ve_split[m * n_cur + i] = fiv_sub(Ve_cur[m * n_cur + i], tcp);
            } else {
                Vc_split[m * n_cur + i] = Vc_cur[m * n_cur + i];
                Ve_split[m * n_cur + i] = Ve_cur[m * n_cur + i];
            }
        }
        if (use_dtay) {
            for (int r = 0; r < n_cur - 1; ++r) {
                dv_split[m * (n_cur - 1) + r] = fiv_sub(Vc_split[m * n_cur + r + 1], Vc_split[m * n_cur + r]);
                dv_d[m * (n_cur - 1) + r] = has_vd ? fiv_sub(Vd_cur[m * n_cur + r + 1], Vd_cur[m * n_cur + r]) : fiv_pt(0.0);
                dv_s[m * (n_cur - 1) + r] = use_stay ? fiv_sub(Vs_cur[m * n_cur + r + 1], Vs_cur[m * n_cur + r]) : fiv_pt(0.0);
            }
        }
        if ((eff_mode_mask >> m) & 1U) {
            if (has_vb || !use_dtay) {
                rc = fiv_knap_prepare(&prep_m[m], n_cur, &comb_aff[m * n_cur]);
                if (rc != R252_OK) return rc;
            }
            if (use_dtay) {
                rc = fiv_knap_prepare(&prep_cs[m], n_cur, &Vc_split[m * n_cur]);
                if (rc == R252_OK && has_vd) rc = fiv_knap_prepare(&prep_ds[m], n_cur, &Vd_cur[m * n_cur]);
                if (rc == R252_OK && use_stay) rc = fiv_knap_prepare(&prep_ss[m], n_cur, &Vs_cur[m * n_cur]);
                if (rc == R252_OK) rc = fiv_knap_prepare(&prep_es[m], n_cur, &Ve_split[m * n_cur]);
                if (rc != R252_OK) return rc;
            }
        }
    }
    for (int i = 1; i < n_cur - 1; ++i) {
        double mid_i = 0.5 * (uc[i] + vc[i]);
        dl_arr[i] = fiv_sub(fiv_pt(mid_i), fiv_pt(uc[i]));
        dr_arr[i] = fiv_sub(fiv_pt(vc[i]), fiv_pt(mid_i));
    }
    for (int kp = 0; kp < k_rows; ++kp) {
        for (int j = 0; j < n_prev; ++j) V0_out[kp * n_prev + j] = V0_std[kp * n_prev + j];
        if (Vc_nxt && Vb_nxt && Ve_nxt) {
            for (int ts = 0; ts < 2; ++ts) {
                int j = (ts == 0) ? 0 : (n_prev - 1);
                Vc_nxt[kp * n_prev + j] = fiv_pt(0.0);
                Vb_nxt[kp * n_prev + j] = fiv_pt(0.0);
                if (Vd_nxt) Vd_nxt[kp * n_prev + j] = fiv_pt(0.0);
                if (Vs_nxt) Vs_nxt[kp * n_prev + j] = fiv_pt(0.0);
                Ve_nxt[kp * n_prev + j] = V0_std[kp * n_prev + j];
            }
        }
    }

    for (int j = 1; j < n_prev - 1 && rc == R252_OK; ++j) {
        double mid_j = 0.5 * (up[j] + vp[j]);
        double rad1 = mid_j + (-up[j]); /* FE_UPWARD: mid_j - up[j] rounded UP */
        double rad2 = vp[j] + (-mid_j); /* FE_UPWARD: vp[j] - mid_j rounded UP */
        double rad = (rad1 > rad2) ? rad1 : rad2;
        Fiv sym_del = fiv_make(-rad, rad);

        Fiv Em_mid[R252_MAX_K], dEm_box[R252_MAX_K], Em_box[R252_MAX_K];
        Fiv E0_aff[R252_MAX_K], dE_dd0[R252_MAX_K], dE_dd_mid[R252_MAX_K], d2E_dd2_mid[R252_MAX_K], dE_ds_mid[R252_MAX_K];
        Fiv E_aff_mid[R252_MAX_K], E_err_mid[R252_MAX_K], E_err_box[R252_MAX_K], dE_aff_dx[R252_MAX_K], dE_err_dx[R252_MAX_K], E_aff_box[R252_MAX_K];
        Fiv Ed0[R252_MAX_K], Ed_mid[R252_MAX_K], dEd_dd_mid[R252_MAX_K], d2Ed_dd2_mid[R252_MAX_K], dEd_ds_mid[R252_MAX_K], dEd_dx_box[R252_MAX_K];
        Fiv Es0[R252_MAX_K], Es_mid[R252_MAX_K], dEs_dd_mid[R252_MAX_K], dEs_ds_mid[R252_MAX_K], dEs_dx_box[R252_MAX_K];
        Fiv Etot_mid[R252_MAX_K], dEtot_dd0[R252_MAX_K], dEtot_dd_mid[R252_MAX_K], d2Etot_dd2_mid[R252_MAX_K], dEtot_ds_mid[R252_MAX_K], dEtot_dx[R252_MAX_K], Etot_box[R252_MAX_K];
        for (int m = 0; m < K && rc == R252_OK; ++m) {
            if (!((eff_mode_mask >> m) & 1U)) continue;
            size_t row_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)n_cur;
            size_t e_off = ((size_t)m * (size_t)n_prev + (size_t)j) * (size_t)(n_cur - 1);
            Fiv lin = fiv_pt(0.0), sjump = fiv_pt(0.0), sbeta = fiv_pt(0.0), srem = fiv_pt(0.0), sjump_split = fiv_pt(0.0), srem_split = fiv_pt(0.0);
            if (has_vb || !use_dtay) {
                Fiv em_c;
                rc = fiv_knapsack_bound_prep(&em_c, &prep_m[m], &comb_aff[m * n_cur], &st->P_mid[row_off], 1, sc);
                if (rc != R252_OK) break;
                if (has_vb) {
                    for (int i = 1; i < n_cur - 1; ++i) lin = fiv_add(lin, fiv_mul(Vb_cur[m * n_cur + i], st->M1_mid[row_off + i]));
                }
                Em_mid[m] = fiv_add(em_c, lin);
                for (int r = 0; r < n_cur - 1; ++r) {
                    sjump = fiv_add(sjump, fiv_mul(st->pdf_edges[e_off + r], dv_arr[m * (n_cur - 1) + r]));
                    if (use_dtay) sjump_split = fiv_add(sjump_split, fiv_mul(st->pdf_edges[e_off + r], dv_split[m * (n_cur - 1) + r]));
                }
                Fiv ve0_tot = has_vd ? fiv_add(Ve_cur[m * n_cur + 0], fiv_mul(Vd_cur[m * n_cur + 0], sym_ddelta)) : Ve_cur[m * n_cur + 0];
                Fiv ven_tot = has_vd ? fiv_add(Ve_cur[m * n_cur + n_cur - 1], fiv_mul(Vd_cur[m * n_cur + n_cur - 1], sym_ddelta)) : Ve_cur[m * n_cur + n_cur - 1];
                if (use_stay) {
                    ve0_tot = fiv_add(ve0_tot, fiv_mul(Vs_cur[m * n_cur + 0], sym_ds));
                    ven_tot = fiv_add(ven_tot, fiv_mul(Vs_cur[m * n_cur + n_cur - 1], sym_ds));
                }
                srem = fiv_sub(srem, fiv_mul(st->pdf_edges[e_off + 0], ve0_tot));
                srem = fiv_add(srem, fiv_mul(st->pdf_edges[e_off + n_cur - 2], ven_tot));
                if (use_dtay) {
                    srem_split = fiv_sub(srem_split, fiv_mul(st->pdf_edges[e_off + 0], Ve_split[m * n_cur + 0]));
                    srem_split = fiv_add(srem_split, fiv_mul(st->pdf_edges[e_off + n_cur - 2], Ve_split[m * n_cur + n_cur - 1]));
                }
                for (int i = 1; i < n_cur - 1; ++i) {
                    if (has_vb) {
                        Fiv edge_w = fiv_add(fiv_mul(dl_arr[i], st->pdf_edges[e_off + i - 1]),
                                             fiv_mul(dr_arr[i], st->pdf_edges[e_off + i]));
                        Fiv bfac = fiv_sub(st->P_post[row_off + i], edge_w);
                        sbeta = fiv_add(sbeta, fiv_mul(Vb_cur[m * n_cur + i], bfac));
                    }
                    Fiv vei_tot = has_vd ? fiv_add(Ve_cur[m * n_cur + i], fiv_mul(Vd_cur[m * n_cur + i], sym_ddelta)) : Ve_cur[m * n_cur + i];
                    if (use_stay) vei_tot = fiv_add(vei_tot, fiv_mul(Vs_cur[m * n_cur + i], sym_ds));
                    srem = fiv_add(srem, fiv_mul(st->dE_pos[row_off + i], vei_tot));
                    srem = fiv_sub(srem, fiv_mul(st->dE_neg[row_off + i], vei_tot));
                    if (use_dtay) {
                        srem_split = fiv_add(srem_split, fiv_mul(st->dE_pos[row_off + i], Ve_split[m * n_cur + i]));
                        srem_split = fiv_sub(srem_split, fiv_mul(st->dE_neg[row_off + i], Ve_split[m * n_cur + i]));
                    }
                }
                dEm_box[m] = fiv_mul(sm[m], fiv_add(fiv_add(sjump, sbeta), srem));
                Em_box[m] = fiv_add(Em_mid[m], fiv_mul(dEm_box[m], sym_del));
            } else {
                for (int r = 0; r < n_cur - 1; ++r) {
                    sjump_split = fiv_add(sjump_split, fiv_mul(st->pdf_edges[e_off + r], dv_split[m * (n_cur - 1) + r]));
                }
                srem_split = fiv_sub(srem_split, fiv_mul(st->pdf_edges[e_off + 0], Ve_split[m * n_cur + 0]));
                srem_split = fiv_add(srem_split, fiv_mul(st->pdf_edges[e_off + n_cur - 2], Ve_split[m * n_cur + n_cur - 1]));
                for (int i = 1; i < n_cur - 1; ++i) {
                    srem_split = fiv_add(srem_split, fiv_mul(st->dE_pos[row_off + i], Ve_split[m * n_cur + i]));
                    srem_split = fiv_sub(srem_split, fiv_mul(st->dE_neg[row_off + i], Ve_split[m * n_cur + i]));
                }
            }

            if (use_dtay) {
                size_t widx = (size_t)m * (size_t)n_prev + (size_t)j;
                Fiv em_c0, em_cmid = fiv_make(-INFINITY, INFINITY), ed_direct = fiv_make(-INFINITY, INFINITY), es_direct = fiv_pt(0.0);
                rc = fiv_knapsack_bound_prep(&em_c0, &prep_cs[m], &Vc_split[m * n_cur], &st->P_mid0[row_off], (st->s_rad == 0.0), sc);
                if (rc == R252_OK && st->s_rad > 0.0) rc = fiv_knapsack_bound_prep(&em_cmid, &prep_cs[m], &Vc_split[m * n_cur], &st->P_mid[row_off], 0, sc);
                if (rc == R252_OK && has_vd) {
                    rc = fiv_knapsack_bound_prep(&Ed0[m], &prep_ds[m], &Vd_cur[m * n_cur], &st->P_mid0[row_off], 0, sc);
                    if (rc == R252_OK && st->s_rad > 0.0) rc = fiv_knapsack_bound_prep(&ed_direct, &prep_ds[m], &Vd_cur[m * n_cur], &st->P_mid[row_off], 0, sc);
                } else {
                    Ed0[m] = fiv_pt(0.0);
                }
                if (rc == R252_OK && use_stay) {
                    rc = fiv_knapsack_bound_prep(&Es0[m], &prep_ss[m], &Vs_cur[m * n_cur], &st->P_mid0[row_off], 0, sc);
                    if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&es_direct, &prep_ss[m], &Vs_cur[m * n_cur], &st->P_mid[row_off], 0, sc);
                } else {
                    Es0[m] = fiv_pt(0.0);
                }
                if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&E_err_mid[m], &prep_es[m], &Ve_split[m * n_cur], &st->P_mid[row_off], 0, sc);
                if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&E_err_box[m], &prep_es[m], &Ve_split[m * n_cur], &st->P_post[row_off], 0, sc);
                if (rc != R252_OK) break;
                dE_err_dx[m] = fiv_mul(sm[m], srem_split);
                E_err_box[m] = fiv_intersect(E_err_box[m], fiv_add(E_err_mid[m], fiv_mul(dE_err_dx[m], sym_del)));

                Fiv lin0 = fiv_pt(0.0);
                if (has_vb) {
                    for (int i = 1; i < n_cur - 1; ++i) lin0 = fiv_add(lin0, fiv_mul(Vb_cur[m * n_cur + i], st->M1_mid0[row_off + i]));
                }
                E0_aff[m] = fiv_add(em_c0, lin0);
                Fiv E_aff_direct = (st->s_rad > 0.0) ? fiv_add(em_cmid, lin) : fiv_make(-INFINITY, INFINITY);

                Fiv sj0 = fiv_pt(0.0), sb0 = fiv_pt(0.0), sjm = fiv_pt(0.0), sbm = fiv_pt(0.0), d2j = fiv_pt(0.0), d2b = fiv_pt(0.0);
                Fiv sjdm = fiv_pt(0.0), d2jd = fiv_pt(0.0), sjdb = fiv_pt(0.0);
                Fiv sjsm = fiv_pt(0.0), d2js = fiv_pt(0.0), sjsb = fiv_pt(0.0);
                for (int r = 0; r < n_cur - 1; ++r) {
                    Fiv dvr = dv_split[m * (n_cur - 1) + r];
                    Fiv dvdr = dv_d[m * (n_cur - 1) + r];
                    sj0 = fiv_add(sj0, fiv_mul(st->pdf_mid0_edges[e_off + r], dvr));
                    sjm = fiv_add(sjm, fiv_mul(st->pdf_mid_edges[e_off + r], dvr));
                    d2j = fiv_add(d2j, fiv_mul(st->dpdf_mid_edges[e_off + r], dvr));
                    sjdm = fiv_add(sjdm, fiv_mul(st->pdf_mid_edges[e_off + r], dvdr));
                    d2jd = fiv_add(d2jd, fiv_mul(st->dpdf_mid_edges[e_off + r], dvdr));
                    sjdb = fiv_add(sjdb, fiv_mul(st->pdf_edges[e_off + r], dvdr));
                    if (use_stay) {
                        Fiv dvsr = dv_s[m * (n_cur - 1) + r];
                        sjsm = fiv_add(sjsm, fiv_mul(st->pdf_mid_edges[e_off + r], dvsr));
                        d2js = fiv_add(d2js, fiv_mul(st->dpdf_mid_edges[e_off + r], dvsr));
                        sjsb = fiv_add(sjsb, fiv_mul(st->pdf_edges[e_off + r], dvsr));
                    }
                }
                if (has_vb) {
                    for (int i = 1; i < n_cur - 1; ++i) {
                        Fiv vbi = Vb_cur[m * n_cur + i];
                        Fiv ew0 = fiv_add(fiv_mul(dl_arr[i], st->pdf_mid0_edges[e_off + i - 1]), fiv_mul(dr_arr[i], st->pdf_mid0_edges[e_off + i]));
                        sb0 = fiv_add(sb0, fiv_mul(vbi, fiv_sub(st->P_mid0[row_off + i], ew0)));
                        Fiv ewm = fiv_add(fiv_mul(dl_arr[i], st->pdf_mid_edges[e_off + i - 1]), fiv_mul(dr_arr[i], st->pdf_mid_edges[e_off + i]));
                        sbm = fiv_add(sbm, fiv_mul(vbi, fiv_sub(st->P_mid[row_off + i], ewm)));
                        Fiv dp_i = fiv_sub(st->pdf_mid_edges[e_off + i - 1], st->pdf_mid_edges[e_off + i]);
                        Fiv dew_i = fiv_add(fiv_mul(dl_arr[i], st->dpdf_mid_edges[e_off + i - 1]), fiv_mul(dr_arr[i], st->dpdf_mid_edges[e_off + i]));
                        d2b = fiv_add(d2b, fiv_mul(vbi, fiv_sub(dp_i, dew_i)));
                    }
                }
                dE_dd0[m] = fiv_neg(fiv_mul(kg_m[m], fiv_add(sj0, sb0)));
                dE_dd_mid[m] = fiv_neg(fiv_mul(kg_m[m], fiv_add(sjm, sbm)));
                d2E_dd2_mid[m] = fiv_mul(kg2_m[m], fiv_add(d2j, d2b));
                if (st->s_rad == 0.0) {
                    dE_dd_mid[m] = fiv_intersect(dE_dd_mid[m], fiv_add(dE_dd0[m], fiv_mul(d2E_dd2_mid[m], sym_ddelta)));
                }
                dEd_dd_mid[m] = fiv_neg(fiv_mul(kg_m[m], sjdm));
                d2Ed_dd2_mid[m] = fiv_mul(kg2_m[m], d2jd);
                dEd_dx_box[m] = fiv_mul(sm[m], sjdb);
                if (st->s_rad > 0.0) {
                    dEd_ds_mid[m] = fiv_mul(rm_m[m], fiv_add(fiv_mul(st->sldm_mid[widx], dEd_dd_mid[m]), fiv_mul_d(d2Ed_dd2_mid[m], 0.5)));
                    Ed_mid[m] = fiv_intersect(ed_direct, fiv_add(Ed0[m], fiv_add(fiv_mul(dEd_dd_mid[m], sym_ddelta), fiv_mul(dEd_ds_mid[m], sym_ds))));
                } else {
                    dEd_ds_mid[m] = fiv_pt(0.0);
                    Ed_mid[m] = fiv_intersect(ed_direct, fiv_add(Ed0[m], fiv_mul(dEd_dd_mid[m], sym_ddelta)));
                }
                if (use_stay) {
                    dEs_dd_mid[m] = fiv_neg(fiv_mul(kg_m[m], sjsm));
                    Fiv d2Es_dd2 = fiv_mul(kg2_m[m], d2js);
                    dEs_ds_mid[m] = fiv_mul(rm_m[m], fiv_add(fiv_mul(st->sldm_mid[widx], dEs_dd_mid[m]), fiv_mul_d(d2Es_dd2, 0.5)));
                    dEs_dx_box[m] = fiv_mul(sm[m], sjsb);
                    Es_mid[m] = fiv_intersect(es_direct, fiv_add(Es0[m], fiv_add(fiv_mul(dEs_dd_mid[m], sym_ddelta), fiv_mul(dEs_ds_mid[m], sym_ds))));
                } else {
                    dEs_dd_mid[m] = fiv_pt(0.0); dEs_ds_mid[m] = fiv_pt(0.0); dEs_dx_box[m] = fiv_pt(0.0); Es_mid[m] = fiv_pt(0.0);
                }

                if (st->s_rad > 0.0) {
                    dE_ds_mid[m] = fiv_mul(rm_m[m], fiv_add(fiv_mul(st->sldm_mid[widx], dE_dd_mid[m]), fiv_mul_d(d2E_dd2_mid[m], 0.5)));
                    Fiv e_aff_mv = fiv_add(E0_aff[m], fiv_add(fiv_mul(dE_dd_mid[m], sym_ddelta), fiv_mul(dE_ds_mid[m], sym_ds)));
                    E_aff_mid[m] = fiv_intersect(E_aff_direct, e_aff_mv);
                } else {
                    dE_ds_mid[m] = fiv_pt(0.0);
                    Fiv e_aff_1 = fiv_add(E0_aff[m], fiv_mul(dE_dd_mid[m], sym_ddelta));
                    Fiv e_aff_2 = fiv_add(fiv_add(E0_aff[m], fiv_mul(dE_dd0[m], sym_ddelta)), fiv_mul(d2E_dd2_mid[m], half_sq_ddelta));
                    E_aff_mid[m] = fiv_intersect(E_aff_direct, fiv_intersect(e_aff_1, e_aff_2));
                }
                dE_aff_dx[m] = fiv_mul(sm[m], fiv_add(sjump_split, sbeta));
                E_aff_box[m] = fiv_add(E_aff_mid[m], fiv_mul(dE_aff_dx[m], sym_del));

                /* Total deterministic expectation E_det = E_aff + (delta - delta_0) * E_d + (s - s_0) * E_s */
                Etot_mid[m] = fiv_add(E_aff_mid[m], fiv_add(fiv_mul(Ed_mid[m], sym_ddelta), fiv_mul(Es_mid[m], sym_ds)));
                dEtot_dd0[m] = fiv_add(dE_dd0[m], Ed0[m]);
                dEtot_dd_mid[m] = fiv_add(dE_dd_mid[m], fiv_add(Ed_mid[m], fiv_add(fiv_mul(dEd_dd_mid[m], sym_ddelta), fiv_mul(dEs_dd_mid[m], sym_ds))));
                d2Etot_dd2_mid[m] = fiv_add(d2E_dd2_mid[m], fiv_add(fiv_mul_d(dEd_dd_mid[m], 2.0), fiv_mul(d2Ed_dd2_mid[m], sym_ddelta)));
                if (st->s_rad == 0.0) {
                    dEtot_dd_mid[m] = fiv_intersect(dEtot_dd_mid[m], fiv_add(dEtot_dd0[m], fiv_mul(d2Etot_dd2_mid[m], sym_ddelta)));
                }
                dEtot_ds_mid[m] = fiv_add(dE_ds_mid[m], fiv_add(Es_mid[m], fiv_add(fiv_mul(dEd_ds_mid[m], sym_ddelta), fiv_mul(dEs_ds_mid[m], sym_ds))));
                dEtot_dx[m] = fiv_add(dE_aff_dx[m], fiv_add(fiv_mul(dEd_dx_box[m], sym_ddelta), fiv_mul(dEs_dx_box[m], sym_ds)));
                Etot_box[m] = fiv_add(Etot_mid[m], fiv_mul(dEtot_dx[m], sym_del));

                if (has_vb) {
                    Em_mid[m] = fiv_intersect(Em_mid[m], fiv_add(Etot_mid[m], E_err_mid[m]));
                    Em_box[m] = fiv_intersect(Em_box[m], fiv_add(Etot_box[m], E_err_box[m]));
                } else {
                    Em_mid[m] = fiv_add(Etot_mid[m], E_err_mid[m]);
                    Em_box[m] = fiv_add(Etot_box[m], E_err_box[m]);
                    dEm_box[m] = fiv_add(dEtot_dx[m], dE_err_dx[m]);
                }
            }
            if (!fiv_ok(Em_box[m])) { rc = R261_NEED_MPFR_FALLBACK; break; }
        }
        for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
            Fiv g_mid = fiv_pt(0.0), dg_box = fiv_pt(0.0);
            int all_modes_aff = use_dtay;
            for (int m = 0; m < K; ++m) {
                size_t pidx = ((size_t)kp * (size_t)n_prev + (size_t)j) * (size_t)K + (size_t)m;
                size_t widx = (size_t)m * (size_t)n_prev + (size_t)j;
                if ((eff_mode_mask >> m) & 1U) {
                    g_mid = fiv_add(g_mid, fiv_mul(fiv_mul(pim_t[pidx], st->W_mid[widx]), Em_mid[m]));
                    Fiv p1 = fiv_mul(fiv_mul(dpi_t[pidx], st->W_lik[widx]), Em_box[m]);
                    Fiv p2 = fiv_mul(fiv_mul(pi_t[pidx], st->dW_dx[widx]), Em_box[m]);
                    Fiv p3 = fiv_mul(fiv_mul(pi_t[pidx], st->W_lik[widx]), dEm_box[m]);
                    dg_box = fiv_add(dg_box, fiv_add(fiv_add(p1, p2), p3));
                } else {
                    all_modes_aff = 0;
                    g_mid = fiv_add(g_mid, fiv_mul(pi_t[pidx], V0_next_m[widx]));
                }
            }
            Fiv v_aff = fiv_add(g_mid, fiv_mul(dg_box, sym_del));
            Fiv v_std = V0_std[kp * n_prev + j];
            Fiv v_aff_split = v_aff;
            Fiv cp_split = fiv_pt(0.0), bp_split = fiv_pt(0.0), dp_split = fiv_pt(0.0), sp_split = fiv_pt(0.0), ve_split_cand = v_std;
            if (all_modes_aff) {
                Fiv G0 = fiv_pt(0.0), dG_dd0 = fiv_pt(0.0), dG_dd_mid = fiv_pt(0.0), d2G_dd2_mid = fiv_pt(0.0), dG_ds_mid = fiv_pt(0.0);
                Fiv G_det_direct = fiv_pt(0.0), R_err_mid = fiv_pt(0.0), dg_det = fiv_pt(0.0), dg_err = fiv_pt(0.0);
                Fiv m_err_box[R252_MAX_K], prow_box[R252_MAX_K];
                for (int m = 0; m < K; ++m) {
                    size_t pidx = ((size_t)kp * (size_t)n_prev + (size_t)j) * (size_t)K + (size_t)m;
                    size_t widx = (size_t)m * (size_t)n_prev + (size_t)j;
                    Fiv pim = pim_t[pidx];
                    G_det_direct = fiv_add(G_det_direct, fiv_mul(pim, fiv_mul(st->W_mid[widx], Etot_mid[m])));
                    G0 = fiv_add(G0, fiv_mul(pim, fiv_mul(st->W_mid0[widx], E0_aff[m])));
                    Fiv fp0 = fiv_add(fiv_mul(st->dW_dd0[widx], E0_aff[m]), fiv_mul(st->W_mid0[widx], dEtot_dd0[m]));
                    dG_dd0 = fiv_add(dG_dd0, fiv_mul(pim, fp0));
                    Fiv fpm = fiv_add(fiv_mul(st->dW_dd_mid[widx], Etot_mid[m]), fiv_mul(st->W_mid[widx], dEtot_dd_mid[m]));
                    dG_dd_mid = fiv_add(dG_dd_mid, fiv_mul(pim, fpm));
                    Fiv f2p = fiv_add(fiv_add(fiv_mul(st->d2W_dd2_mid[widx], Etot_mid[m]),
                                              fiv_mul_d(fiv_mul(st->dW_dd_mid[widx], dEtot_dd_mid[m]), 2.0)),
                                      fiv_mul(st->W_mid[widx], d2Etot_dd2_mid[m]));
                    d2G_dd2_mid = fiv_add(d2G_dd2_mid, fiv_mul(pim, f2p));
                    if (st->s_rad > 0.0) {
                        Fiv fps = fiv_add(fiv_mul(st->dW_ds_mid[widx], Etot_mid[m]), fiv_mul(st->W_mid[widx], dEtot_ds_mid[m]));
                        dG_ds_mid = fiv_add(dG_ds_mid, fiv_mul(pim, fps));
                    }
                    R_err_mid = fiv_add(R_err_mid, fiv_mul(pim, fiv_mul(st->W_mid[widx], E_err_mid[m])));
                    m_err_box[m] = fiv_mul(st->W_lik[widx], E_err_box[m]);
                    prow_box[m] = pi_t[pidx];
                    Fiv q1 = fiv_mul(fiv_mul(dpi_t[pidx], st->W_lik[widx]), Etot_box[m]);
                    Fiv q2 = fiv_mul(fiv_mul(pi_t[pidx], st->dW_dx[widx]), Etot_box[m]);
                    Fiv q3 = fiv_mul(fiv_mul(pi_t[pidx], st->W_lik[widx]), dEtot_dx[m]);
                    dg_det = fiv_add(dg_det, fiv_add(fiv_add(q1, q2), q3));
                    Fiv r1 = fiv_mul(fiv_mul(dpi_t[pidx], st->W_lik[widx]), E_err_box[m]);
                    Fiv r2 = fiv_mul(fiv_mul(pi_t[pidx], st->dW_dx[widx]), E_err_box[m]);
                    Fiv r3 = fiv_mul(fiv_mul(pi_t[pidx], st->W_lik[widx]), dE_err_dx[m]);
                    dg_err = fiv_add(dg_err, fiv_add(fiv_add(r1, r2), r3));
                }
                if (st->s_rad == 0.0) {
                    dG_dd_mid = fiv_intersect(dG_dd_mid, fiv_add(dG_dd0, fiv_mul(d2G_dd2_mid, sym_ddelta)));
                }
                Fiv G_det_mid;
                if (st->s_rad > 0.0) {
                    Fiv g_mv = fiv_add(G0, fiv_add(fiv_mul(dG_dd_mid, sym_ddelta), fiv_mul(dG_ds_mid, sym_ds)));
                    G_det_mid = fiv_intersect(G_det_direct, g_mv);
                } else {
                    Fiv g_t1 = fiv_add(G0, fiv_mul(dG_dd_mid, sym_ddelta));
                    Fiv g_t2 = fiv_add(fiv_add(G0, fiv_mul(dG_dd0, sym_ddelta)), fiv_mul(d2G_dd2_mid, half_sq_ddelta));
                    G_det_mid = fiv_intersect(G_det_direct, fiv_intersect(g_t1, g_t2));
                }
                g_mid = fiv_intersect(g_mid, fiv_add(G_det_mid, R_err_mid));
                v_aff = fiv_add(g_mid, fiv_mul(dg_box, sym_del));
                Fiv R_err_box;
                rc = fiv_knapsack_bound(&R_err_box, K, m_err_box, prow_box, 0, sc);
                if (rc != R252_OK) break;
                R_err_box = fiv_intersect(R_err_box, fiv_add(R_err_mid, fiv_mul(dg_err, sym_del)));
                v_aff_split = fiv_add(fiv_add(G_det_mid, R_err_box), fiv_mul(dg_det, sym_del));

                /* 1st/2nd-order (s, delta)-Taylor polynomial decomposition: Vc + Vb*(x-x_mid) + Vd*(delta-delta_0) + Vs*(s-s_0) + Ve */
                double dmid_1 = 0.5 * ((-dG_dd_mid.nl) + dG_dd_mid.hi);
                Fiv dd_1 = fiv_sub(dG_dd_mid, fiv_pt(dmid_1));
                Fiv rem_d1 = fiv_mul(dd_1, sym_ddelta);
                double dmid_use = dmid_1;
                Fiv rem_d_use = rem_d1;
                if (st->s_rad == 0.0) {
                    double dmid_2 = 0.5 * ((-dG_dd0.nl) + dG_dd0.hi);
                    Fiv dd_2 = fiv_sub(dG_dd0, fiv_pt(dmid_2));
                    Fiv rem_d2 = fiv_add(fiv_mul(dd_2, sym_ddelta), fiv_mul(d2G_dd2_mid, half_sq_ddelta));
                    if ((rem_d2.hi + rem_d2.nl) < (rem_d1.hi + rem_d1.nl)) {
                        dmid_use = dmid_2;
                        rem_d_use = rem_d2;
                    }
                }
                double smid_use = 0.0;
                Fiv rem_s_use = fiv_pt(0.0);
                if (use_stay) {
                    smid_use = 0.5 * ((-dG_ds_mid.nl) + dG_ds_mid.hi);
                    rem_s_use = fiv_mul(fiv_sub(dG_ds_mid, fiv_pt(smid_use)), sym_ds);
                } else if (st->s_rad > 0.0) {
                    rem_s_use = fiv_mul(dG_ds_mid, sym_ds);
                }
                Fiv rem_ds_tot = fiv_add(rem_d_use, rem_s_use);

                /* Method 1: R_err_box in constant base, dg_det in x-slope */
                Fiv g_cbase1 = fiv_add(G0, R_err_box);
                double cmid1 = 0.5 * ((-g_cbase1.nl) + g_cbase1.hi);
                double bmid1 = 0.5 * ((-dg_det.nl) + dg_det.hi);
                Fiv ve1 = fiv_add(fiv_sub(g_cbase1, fiv_pt(cmid1)),
                                  fiv_add(fiv_mul(fiv_sub(dg_det, fiv_pt(bmid1)), sym_del), rem_ds_tot));

                /* Method 2: R_err_mid in constant base, dg_det + dg_err in x-slope */
                Fiv g_cbase2 = fiv_add(G0, R_err_mid);
                Fiv dg_tot2 = fiv_add(dg_det, dg_err);
                double cmid2 = 0.5 * ((-g_cbase2.nl) + g_cbase2.hi);
                double bmid2 = 0.5 * ((-dg_tot2.nl) + dg_tot2.hi);
                Fiv ve2 = fiv_add(fiv_sub(g_cbase2, fiv_pt(cmid2)),
                                  fiv_add(fiv_mul(fiv_sub(dg_tot2, fiv_pt(bmid2)), sym_del), rem_ds_tot));

                if ((ve2.hi + ve2.nl) < (ve1.hi + ve1.nl) && fiv_ok(ve2)) {
                    cp_split = fiv_pt(cmid2);
                    bp_split = fiv_pt(bmid2);
                    dp_split = fiv_pt(dmid_use);
                    sp_split = fiv_pt(smid_use);
                    ve_split_cand = ve2;
                } else {
                    cp_split = fiv_pt(cmid1);
                    bp_split = fiv_pt(bmid1);
                    dp_split = fiv_pt(dmid_use);
                    sp_split = fiv_pt(smid_use);
                    ve_split_cand = ve1;
                }
            }
            Fiv vi = fiv_intersect(v_std, fiv_intersect(v_aff, v_aff_split));
            V0_out[kp * n_prev + j] = vi;

            double w_ve_split = ve_split_cand.hi + ve_split_cand.nl;
            double w_vi = vi.hi + vi.nl;
            double w_aff = v_aff.hi + v_aff.nl;
            double w_std = v_std.hi + v_std.nl;
            if (Vc_nxt && Vb_nxt && Ve_nxt) {
                if (all_modes_aff && w_ve_split <= w_vi && fiv_ok(ve_split_cand)) {
                    Vc_nxt[kp * n_prev + j] = cp_split;
                    Vb_nxt[kp * n_prev + j] = bp_split;
                    if (Vd_nxt) Vd_nxt[kp * n_prev + j] = dp_split;
                    if (Vs_nxt) Vs_nxt[kp * n_prev + j] = sp_split;
                    Ve_nxt[kp * n_prev + j] = ve_split_cand;
                } else if (!all_modes_aff && w_aff <= w_std && fiv_ok(v_aff)) {
                    double cmid = 0.5 * ((-g_mid.nl) + g_mid.hi);
                    double bmid = 0.5 * ((-dg_box.nl) + dg_box.hi);
                    Fiv cp = fiv_pt(cmid), bp = fiv_pt(bmid);
                    Fiv gc = fiv_sub(g_mid, cp), db = fiv_sub(dg_box, bp);
                    Ve_nxt[kp * n_prev + j] = fiv_add(gc, fiv_mul(db, sym_del));
                    Vc_nxt[kp * n_prev + j] = cp;
                    Vb_nxt[kp * n_prev + j] = bp;
                    if (Vd_nxt) Vd_nxt[kp * n_prev + j] = fiv_pt(0.0);
                    if (Vs_nxt) Vs_nxt[kp * n_prev + j] = fiv_pt(0.0);
                } else {
                    double cmid = 0.5 * ((-vi.nl) + vi.hi);
                    Fiv cp = fiv_pt(cmid);
                    Vc_nxt[kp * n_prev + j] = cp;
                    Vb_nxt[kp * n_prev + j] = fiv_pt(0.0);
                    if (Vd_nxt) Vd_nxt[kp * n_prev + j] = fiv_pt(0.0);
                    if (Vs_nxt) Vs_nxt[kp * n_prev + j] = fiv_pt(0.0);
                    Ve_nxt[kp * n_prev + j] = fiv_sub(vi, cp);
                }
            }
        }
    }
    return rc;
}

static void fiv_to_miv_scaled(Miv *dst, Fiv x, int exp_shift) {
    mpfr_set_d(dst->lo, -x.nl, MPFR_RNDD);
    mpfr_set_d(dst->hi, x.hi, MPFR_RNDU);
    if (exp_shift != 0) {
        mpfr_mul_2si(dst->lo, dst->lo, -exp_shift, MPFR_RNDD);
        mpfr_mul_2si(dst->hi, dst->hi, -exp_shift, MPFR_RNDU);
    }
}

/* Complete Directed-f64 Point/Box Verifier with exact ldexp power-of-2 DP scaling */
__attribute__((noinline))
static int fiv_verify_point_or_box_upward_body(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    const int *off, int max_n,
    double s_a, double s_b, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    Fiv H_out[R252_MAX_A][R252_MAX_A], int H_shift_out[R252_MAX_A][R252_MAX_A],
    R252DPResult *out_res, long long *sc_out, long long *tc_out
) {
    int K = model->K, A = risk->num_actions;
    int rc = R252_OK;


    long long sc = 0, tc = 0;
    Fiv s_iv = (s_a == s_b) ? fiv_pt(s_a) : fiv_make(s_a, s_b);
    uint64_t eff_step_mask = use_affine ? ((aff_step_mask == 0ULL) ? (~0ULL) : aff_step_mask) : 0ULL;
    uint32_t eff_mode_mask = use_affine ? ((aff_mode_mask == 0U) ? (~0U) : aff_mode_mask) : 0U;
    use_affine = (eff_step_mask != 0ULL && eff_mode_mask != 0U) ? 1 : 0;

    /* Initial distribution pz0 and p_x0 */
    Fiv pz0[R252_MAX_K];
    Fiv ptot = fiv_pt(0.0);
    for (int k = 0; k < K; ++k) {
        if (!isfinite(model->p_z0[k]) || model->p_z0[k] < 0.0) { rc = R252_ERR_INVALID_INPUT; break; }
        ptot = fiv_add(ptot, fiv_pt(model->p_z0[k]));
    }
    if (rc == R252_OK) {
        for (int k = 0; k < K && rc == R252_OK; ++k) {
            rc = fiv_div(&pz0[k], fiv_pt(model->p_z0[k]), ptot);
            if (pz0[k].nl > 0.0) pz0[k].nl = 0.0;
            if (pz0[k].hi > 1.0) pz0[k].hi = 1.0;
        }
        if (rc == R252_OK) rc = fiv_audit_simplex(pz0, K, &sc);
    }

    int n0 = n_cells_step[0];
    Fiv p_x0[R252_MAX_CELLS_STEP], M1_x0[R252_MAX_CELLS_STEP];
    if (rc == R252_OK) {
        Fiv mu0 = fiv_pt(model->mu0), var0 = fiv_pt(model->var0), sig0, inv_sig0;
        rc = fiv_sqrt(&sig0, var0);
        if (rc == R252_OK) rc = fiv_div(&inv_sig0, fiv_pt(1.0), sig0);
        FivPdfCtx pdf_x0;
        if (rc == R252_OK && use_affine) rc = fiv_pdf_ctx_init(&pdf_x0, var0);
        if (rc == R252_OK) rc = fiv_norm_partition_slabs(p_x0, pu, pv, n0, mu0, inv_sig0, -sig0.nl);
        if (rc == R252_OK) rc = fiv_audit_simplex(p_x0, n0, &sc);
        if (rc == R252_OK && use_affine) {
            for (int i = 0; i < n0 && rc == R252_OK; ++i) {
                int ui = isinf(pu[i]) && pu[i] < 0.0, vi = isinf(pv[i]) && pv[i] > 0.0;
                if (!ui && !vi) {
                    Fiv xb = fiv_pt(0.5 * (pu[i] + pv[i]));
                    Fiv t1 = fiv_mul(fiv_sub(mu0, xb), p_x0[i]);
                    Fiv pu_p, pv_p;
                    rc = fiv_norm_pdf_fast(&pu_p, fiv_pt(pu[i]), mu0, &pdf_x0);
                    if (rc == R252_OK) rc = fiv_norm_pdf_fast(&pv_p, fiv_pt(pv[i]), mu0, &pdf_x0);
                    if (rc == R252_OK) M1_x0[i] = fiv_sub(t1, fiv_mul(var0, fiv_sub(pv_p, pu_p)));
                } else M1_x0[i] = fiv_pt(0.0);
            }
        }
    }

    int k_rows = model->has_markov_memory ? K : 1;
    Fiv k_mat[R252_MAX_K][R252_MAX_K], b_mat[R252_MAX_K][R252_MAX_K];
    for (int k = 0; k < K; ++k) for (int m = 0; m < K; ++m) {
        k_mat[k][m] = fiv_pt(model->kappa[k * R252_MAX_K + m]);
        b_mat[k][m] = fiv_pt(model->b_gate[k * R252_MAX_K + m]);
    }

    Fiv **pi_step = (Fiv **)calloc((size_t)T, sizeof(Fiv *));
    Fiv **pi_mid  = use_affine ? (Fiv **)calloc((size_t)T, sizeof(Fiv *)) : NULL;
    Fiv **dpi_box = use_affine ? (Fiv **)calloc((size_t)T, sizeof(Fiv *)) : NULL;
    FivStepTensor *sts = (FivStepTensor *)calloc((size_t)T, sizeof(FivStepTensor));

    for (int t = 0; t < T && rc == R252_OK; ++t) {
        int po = (t == 0) ? 0 : off[t - 1];
        int np = n_cells_step[(t == 0) ? 0 : (t - 1)], nc = n_cells_step[t];
        const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];
        size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
        pi_step[t] = (Fiv *)malloc(szp * sizeof(Fiv));
        if (use_affine) {
            pi_mid[t] = (Fiv *)malloc(szp * sizeof(Fiv));
            dpi_box[t] = (Fiv *)malloc(szp * sizeof(Fiv));
        }
        int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
        for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
            for (int j = 0; j < np && rc == R252_OK; ++j) {
                Fiv p_tmp[R252_MAX_K], pm_tmp[R252_MAX_K], dp_tmp[R252_MAX_K];
                int j_inf = (isinf(up[j]) && up[j] < 0.0) || (isinf(vp[j]) && vp[j] > 0.0);
                if (aff_t && !j_inf) {
                    rc = fiv_softmax_cell_dual(pm_tmp, p_tmp, dp_tmp, up[j], vp[j], k_mat[kp], b_mat[kp], K);
                } else {
                    rc = fiv_softmax_cell(p_tmp, up[j], isinf(up[j]) && up[j] < 0.0, vp[j], isinf(vp[j]) && vp[j] > 0.0, k_mat[kp], b_mat[kp], K);
                    if (aff_t) for (int m = 0; m < K; ++m) { pm_tmp[m] = p_tmp[m]; dp_tmp[m] = fiv_pt(0.0); }
                }
                if (rc == R252_OK) rc = fiv_audit_simplex(p_tmp, K, &sc);
                for (int m = 0; m < K; ++m) {
                    size_t pidx = ((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m;
                    pi_step[t][pidx] = p_tmp[m];
                    if (aff_t) { pi_mid[t][pidx] = pm_tmp[m]; dpi_box[t][pidx] = dp_tmp[m]; }
                }
            }
        }
        if (rc == R252_OK) {
            g_aux_cur_t = t;
            rc = fiv_compute_step_tensor(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc,
                                         s_iv, 0, aff_t, eff_mode_mask, &sts[t], &sc, &tc);
        }
    }

    size_t sz_buf = (size_t)K * (size_t)max_n;
    Fiv *V_cur  = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *V_nxt  = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *V_std  = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *Vc_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vb_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vd_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vs_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Ve_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vc_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vb_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vd_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vs_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Ve_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv comb_aff0[R252_MAX_CELLS_STEP];

    for (int a = 0; a < A && rc == R252_OK; ++a) {
        for (int b = 0; b < A && rc == R252_OK; ++b) {
            if (a == b) {
                H_out[a][b] = fiv_pt(0.0);
                if (H_shift_out) H_shift_out[a][b] = 0;
                out_res->H_lo[a * R252_MAX_A + b] = 0.0;
                out_res->H_hi[a * R252_MAX_A + b] = 0.0;
                continue;
            }
            if (target_action >= 0 && a != target_action) continue;
            if (target_action < 0 && b < a) continue;

            int n_term = n_cells_step[T - 1];
            for (int m = 0; m < K; ++m) {
                Fiv dl_iv = fiv_sub(fiv_pt(risk->loss[b * R252_MAX_K + m]), fiv_pt(risk->loss[a * R252_MAX_K + m]));
                if (!fiv_ok(dl_iv)) { rc = R261_NEED_MPFR_FALLBACK; break; }
                for (int i = 0; i < n_term; ++i) {
                    V_cur[m * n_term + i] = dl_iv;
                    if (use_affine) {
                        int itl = (i == 0 || i == n_term - 1);
                        Vc_cur[m * n_term + i] = itl ? fiv_pt(0.0) : dl_iv;
                        Vb_cur[m * n_term + i] = fiv_pt(0.0);
                        Vd_cur[m * n_term + i] = fiv_pt(0.0);
                        Vs_cur[m * n_term + i] = fiv_pt(0.0);
                        Ve_cur[m * n_term + i] = itl ? dl_iv : fiv_pt(0.0);
                    }
                }
            }

            int total_exp_shift = 0; /* Exact power-of-2 exponent shift sum (ZERO rounding error!) */
            if (g_aux_enabled) {
                for (int tt = 0; tt < T; ++tt) total_exp_shift += g_aux_step_shift[tt];
            }
            for (int t = T - 1; t >= 0 && rc == R252_OK; --t) {
                int np = sts[t].n_prev, nc = sts[t].n_cur;
                int po = (t == 0) ? 0 : off[t - 1];
                const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];

                for (int m = 0; m < K && rc == R252_OK; ++m) {
                    FivKnapPrep prep;
                    rc = fiv_knap_prepare(&prep, nc, &V_cur[m * nc]);
                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                        Fiv sl;
                        rc = fiv_knapsack_bound_prep(&sl, &prep, &V_cur[m * nc], &sts[t].P_post[row_off], 0, &sc);
                        if (rc == R252_OK) V_nxt[m * np + j] = fiv_mul(sts[t].W_lik[m * np + j], sl);
                    }
                }
                for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        Fiv mvals[R252_MAX_K], prow[R252_MAX_K];
                        for (int m = 0; m < K; ++m) {
                            mvals[m] = V_nxt[m * np + j];
                            prow[m] = pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m];
                        }
                        rc = fiv_knapsack_bound(&V_std[kp * np + j], K, mvals, prow, 0, &sc);
                    }
                }
                int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
                if (rc == R252_OK && aff_t) {
                    rc = fiv_run_affine_step_update(model, s_iv, up, vp, np, uc, vc, nc, &sts[t],
                                                    pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, V_nxt,
                                                    V_std, V_cur, Vc_cur, Vb_cur, Vd_cur, Vs_cur, Ve_cur, Vc_nxt, Vb_nxt, Vd_nxt, Vs_nxt, Ve_nxt, &sc);
                    if (rc == R252_OK) {
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            Vc_cur[kp * np + j] = Vc_nxt[kp * np + j];
                            Vb_cur[kp * np + j] = Vb_nxt[kp * np + j];
                            Vd_cur[kp * np + j] = Vd_nxt[kp * np + j];
                            Vs_cur[kp * np + j] = Vs_nxt[kp * np + j];
                            Ve_cur[kp * np + j] = Ve_nxt[kp * np + j];
                        }
                    }
                } else if (rc == R252_OK) {
                    for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) V_cur[kp * np + j] = V_std[kp * np + j];
                    if (use_affine) {
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            if (j == 0 || j == np - 1) {
                                Vc_cur[kp * np + j] = fiv_pt(0.0);
                                Vb_cur[kp * np + j] = fiv_pt(0.0);
                                Vd_cur[kp * np + j] = fiv_pt(0.0);
                                Vs_cur[kp * np + j] = fiv_pt(0.0);
                                Ve_cur[kp * np + j] = V_cur[kp * np + j];
                            } else {
                                double cmid = 0.5 * ((-V_cur[kp * np + j].nl) + V_cur[kp * np + j].hi);
                                Fiv cp = fiv_pt(cmid);
                                Vc_cur[kp * np + j] = cp;
                                Vb_cur[kp * np + j] = fiv_pt(0.0);
                                Vd_cur[kp * np + j] = fiv_pt(0.0);
                                Vs_cur[kp * np + j] = fiv_pt(0.0);
                                Ve_cur[kp * np + j] = fiv_sub(V_cur[kp * np + j], cp);
                            }
                        }
                    }
                }
                if (!model->has_markov_memory && rc == R252_OK) {
                    for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) {
                        V_cur[m * np + j] = V_cur[j];
                        if (use_affine) {
                            Vc_cur[m * np + j] = Vc_cur[j];
                            Vb_cur[m * np + j] = Vb_cur[j];
                            Vd_cur[m * np + j] = Vd_cur[j];
                            Vs_cur[m * np + j] = Vs_cur[j];
                            Ve_cur[m * np + j] = Ve_cur[j];
                        }
                    }
                }
                /* Exact binary power-of-2 rescaling to prevent underflow on long horizons T=16..64 */
                if (rc == R252_OK) {
                    double vmax = 0.0;
                    for (int m = 0; m < K; ++m) for (int j = 0; j < np; ++j) {
                        double a1 = fabs(V_cur[m * np + j].nl), a2 = fabs(V_cur[m * np + j].hi);
                        if (a1 > vmax) vmax = a1;
                        if (a2 > vmax) vmax = a2;
                    }
                    if (vmax > 0.0 && (vmax < 1e-40 || vmax > 1e40)) {
                        int exp_v = 0;
                        frexp(vmax, &exp_v);
                        int shift = -exp_v;
                        int ld_ok = 1;
                        total_exp_shift += shift;
                        for (int m = 0; m < K && ld_ok; ++m) for (int j = 0; j < np && ld_ok; ++j) {
                            size_t idx = (size_t)m * (size_t)np + (size_t)j;
                            V_cur[idx].nl = fiv_ldexp_exact(V_cur[idx].nl, shift, &ld_ok);
                            V_cur[idx].hi = fiv_ldexp_exact(V_cur[idx].hi, shift, &ld_ok);
                            if (use_affine) {
                                Vc_cur[idx].nl = fiv_ldexp_exact(Vc_cur[idx].nl, shift, &ld_ok); Vc_cur[idx].hi = fiv_ldexp_exact(Vc_cur[idx].hi, shift, &ld_ok);
                                Vb_cur[idx].nl = fiv_ldexp_exact(Vb_cur[idx].nl, shift, &ld_ok); Vb_cur[idx].hi = fiv_ldexp_exact(Vb_cur[idx].hi, shift, &ld_ok);
                                Vd_cur[idx].nl = fiv_ldexp_exact(Vd_cur[idx].nl, shift, &ld_ok); Vd_cur[idx].hi = fiv_ldexp_exact(Vd_cur[idx].hi, shift, &ld_ok);
                                Vs_cur[idx].nl = fiv_ldexp_exact(Vs_cur[idx].nl, shift, &ld_ok); Vs_cur[idx].hi = fiv_ldexp_exact(Vs_cur[idx].hi, shift, &ld_ok);
                                Ve_cur[idx].nl = fiv_ldexp_exact(Ve_cur[idx].nl, shift, &ld_ok); Ve_cur[idx].hi = fiv_ldexp_exact(Ve_cur[idx].hi, shift, &ld_ok);
                            }
                        }
                        if (!ld_ok) rc = R261_NEED_MPFR_FALLBACK;
                    }
                }
            }

            if (rc == R252_OK) {
                Fiv h0 = fiv_pt(0.0);
                Fiv sym_dd0 = (use_affine && sts[0].has_delta_taylor) ? fiv_make(-sts[0].delta_rad, sts[0].delta_rad) : fiv_pt(0.0);
                Fiv sym_ds0 = (use_affine && sts[0].has_delta_taylor && sts[0].s_rad > 0.0) ? fiv_make(-sts[0].s_rad, sts[0].s_rad) : fiv_pt(0.0);
                if (model->has_markov_memory) {
                    Fiv h_base_aff = fiv_pt(0.0), h_slope_d = fiv_pt(0.0), h_slope_s = fiv_pt(0.0);
                    for (int k0 = 0; k0 < K && rc == R252_OK; ++k0) {
                        Fiv pk;
                        rc = fiv_knapsack_bound(&pk, n0, &V_cur[k0 * n0], p_x0, 0, &sc);
                        if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                            for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(Vc_cur[k0 * n0 + i], Ve_cur[k0 * n0 + i]);
                            Fiv aff0, lin0 = fiv_pt(0.0), d0_k = fiv_pt(0.0), s0_k = fiv_pt(0.0);
                            rc = fiv_knapsack_bound(&aff0, n0, comb_aff0, p_x0, 0, &sc);
                            if (rc == R252_OK && sts[0].has_delta_taylor) {
                                rc = fiv_knapsack_bound(&d0_k, n0, &Vd_cur[k0 * n0], p_x0, 0, &sc);
                                if (rc == R252_OK && sts[0].s_rad > 0.0) {
                                    rc = fiv_knapsack_bound(&s0_k, n0, &Vs_cur[k0 * n0], p_x0, 0, &sc);
                                }
                            }
                            for (int i = 1; i < n0 - 1; ++i) lin0 = fiv_add(lin0, fiv_mul(Vb_cur[k0 * n0 + i], M1_x0[i]));
                            Fiv aff_k = fiv_add(aff0, lin0);
                            h_base_aff = fiv_add(h_base_aff, fiv_mul(pz0[k0], aff_k));
                            h_slope_d = fiv_add(h_slope_d, fiv_mul(pz0[k0], d0_k));
                            h_slope_s = fiv_add(h_slope_s, fiv_mul(pz0[k0], s0_k));
                            Fiv aff_full = fiv_add(aff_k, fiv_add(fiv_mul(d0_k, sym_dd0), fiv_mul(s0_k, sym_ds0)));
                            pk = fiv_intersect(pk, aff_full);
                        }
                        h0 = fiv_add(h0, fiv_mul(pz0[k0], pk));
                    }
                    if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                        h0 = fiv_intersect(h0, fiv_add(h_base_aff, fiv_add(fiv_mul(h_slope_d, sym_dd0), fiv_mul(h_slope_s, sym_ds0))));
                    }
                } else {
                    rc = fiv_knapsack_bound(&h0, n0, V_cur, p_x0, 0, &sc);
                    if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                        for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(Vc_cur[i], Ve_cur[i]);
                        Fiv aff0, lin0 = fiv_pt(0.0), d0_k = fiv_pt(0.0), s0_k = fiv_pt(0.0);
                        rc = fiv_knapsack_bound(&aff0, n0, comb_aff0, p_x0, 0, &sc);
                        if (rc == R252_OK && sts[0].has_delta_taylor) {
                            rc = fiv_knapsack_bound(&d0_k, n0, Vd_cur, p_x0, 0, &sc);
                            if (rc == R252_OK && sts[0].s_rad > 0.0) {
                                rc = fiv_knapsack_bound(&s0_k, n0, Vs_cur, p_x0, 0, &sc);
                            }
                        }
                        for (int i = 1; i < n0 - 1; ++i) lin0 = fiv_add(lin0, fiv_mul(Vb_cur[i], M1_x0[i]));
                        aff0 = fiv_add(fiv_add(aff0, lin0), fiv_add(fiv_mul(d0_k, sym_dd0), fiv_mul(s0_k, sym_ds0)));
                        h0 = fiv_intersect(h0, aff0);
                    }
                }
                if (rc == R252_OK && fiv_ok(h0)) {
                    if (H_shift_out) {
                        /* Caller accepts scaled (H_out, H_shift_out) directly for exact MPFR conversion */
                        H_out[a][b] = h0;
                        H_out[b][a] = fiv_neg(h0);
                        H_shift_out[a][b] = total_exp_shift;
                        H_shift_out[b][a] = total_exp_shift;
                        double u_nl = (total_exp_shift != 0) ? ldexp(h0.nl, -total_exp_shift) : h0.nl;
                        double u_hi = (total_exp_shift != 0) ? ldexp(h0.hi, -total_exp_shift) : h0.hi;
                        out_res->H_lo[a * R252_MAX_A + b] = -u_nl;
                        out_res->H_hi[a * R252_MAX_A + b] = u_hi;
                        out_res->H_lo[b * R252_MAX_A + a] = -u_hi;
                        out_res->H_hi[b * R252_MAX_A + a] = u_nl;
                    } else {
                        Fiv h_un = h0;
                        if (total_exp_shift != 0) {
                            double u_nl = ldexp(h0.nl, -total_exp_shift);
                            double u_hi = ldexp(h0.hi, -total_exp_shift);
                            if (isfinite(u_nl) && isfinite(u_hi)) {
                                h_un.nl = u_nl; h_un.hi = u_hi;
                            } else {
                                rc = R261_NEED_MPFR_FALLBACK;
                            }
                        }
                        if (rc == R252_OK) {
                            /* Keep exact un-underflowed sign in H_out for verdict check! */
                            H_out[a][b] = h0;
                            H_out[b][a] = fiv_neg(h0);
                            out_res->H_lo[a * R252_MAX_A + b] = -h_un.nl;
                            out_res->H_hi[a * R252_MAX_A + b] = h_un.hi;
                            out_res->H_lo[b * R252_MAX_A + a] = -h_un.hi;
                            out_res->H_hi[b * R252_MAX_A + a] = h_un.nl;
                        }
                    }
                } else {
                    rc = R261_NEED_MPFR_FALLBACK;
                }
            }
        }
    }


    free(V_cur); free(V_nxt); free(V_std);
    free(Vc_cur); free(Vb_cur); free(Vd_cur); free(Vs_cur); free(Ve_cur); free(Vc_nxt); free(Vb_nxt); free(Vd_nxt); free(Vs_nxt); free(Ve_nxt);
    for (int t = 0; t < T; ++t) {
        free(pi_step[t]);
        if (pi_mid) free(pi_mid[t]);
        if (dpi_box) free(dpi_box[t]);
        free_fiv_step_tensor(&sts[t]);
    }
    free(pi_step); free(pi_mid); free(dpi_box); free(sts);
    *sc_out = sc; *tc_out = tc;
    return rc;
}

__attribute__((noinline))
static int fiv_verify_point_or_box_internal(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    Fiv H_out[R252_MAX_A][R252_MAX_A], int H_shift_out[R252_MAX_A][R252_MAX_A],
    R252DPResult *out_res
) {
    r261_ensure_f64_tables();
    if (!g_ftab.fenv_ok) return R261_NEED_MPFR_FALLBACK;

    double t0 = v_now_ms();
    memset(out_res, 0, sizeof(*out_res));
    out_res->decision = -1; out_res->target_action = target_action;
    out_res->mpfr_prec = 53; out_res->verifier_mode = 2; /* Directed-f64-Proven */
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
        out_res->status = R252_ERR_INVALID_INPUT;
        return out_res->status;
    }
    int off[R252_MAX_T], tot_cells = 0, max_n = 0;
    int rc = audit_partitions(n_cells_step, pu, pv, T, off, &tot_cells, &max_n);
    if (rc != R252_OK) { out_res->status = rc; return rc; }

    long long sc = 0, tc = 0;
    int saved_rm = fegetround();
    if (fesetround(FE_UPWARD) != 0) return R261_NEED_MPFR_FALLBACK;
    __asm__ __volatile__("" ::: "memory");
    rc = fiv_verify_point_or_box_upward_body(
        model, risk, y_seq, T, n_cells_step, pu, pv, off, max_n,
        s_a, s_b, delta_a, delta_b, target_action, use_affine,
        aff_step_mask, aff_mode_mask, H_out, H_shift_out, out_res, &sc, &tc
    );
    __asm__ __volatile__("" ::: "memory");
    fesetround(saved_rm);

    if (rc == R252_OK) {
        if (target_action >= 0) {
            int ok = 1, provably_false = 0;
            for (int b = 0; b < A; ++b) {
                if (b == target_action) continue;
                double lo = -H_out[target_action][b].nl;
                double hi = H_out[target_action][b].hi;
                if (!(lo > 0.0)) ok = 0;
                if (hi < 0.0) provably_false = 1;
            }
            if (ok) {
                out_res->certified = 1; out_res->decision = target_action;
            } else if (provably_false) {
                /* Provably rejected (strictly suboptimal) in Stage 1 without MPFR fallback */
                out_res->certified = 0; out_res->decision = -1;
            } else {
                /* Indeterminate sign (0 in [lo, hi]): must fall back to MPFR-128 */
                rc = R261_NEED_MPFR_FALLBACK;
            }
        } else {
            int dec = -1, cert = 0;
            for (int a = 0; a < A; ++a) {
                int ok = 1;
                for (int b = 0; b < A; ++b) if (b != a && !((-H_out[a][b].nl) > 0.0)) ok = 0;
                if (ok) { if (dec == -1) { dec = a; cert = 1; } else { cert = 0; dec = -1; break; } }
            }
            if (cert) {
                out_res->certified = 1; out_res->decision = dec;
            } else {
                rc = R261_NEED_MPFR_FALLBACK;
            }
        }
    }



    out_res->status = rc;
    out_res->simplex_checks = sc;
    out_res->tail_checks = tc;
    out_res->wall_ms = v_now_ms() - t0;
    return rc;
}

/* ============================================================================
 * Directed-f64 Tail Bounds & Multi-Segment Taylor + L3-R3 Verifier
 * ============================================================================ */

static int fiv_compute_sb_tails(
    const R252Model1D *model, double y_t, double delta_a, double delta_b,
    const double *up, const double *vp, int n_prev,
    const double *uc, const double *vc, int n_cur,
    Fiv s_b_iv, const Fiv *a_cells,
    Fiv *Ksb_out, Fiv *Kr2sb_out, long long *tc
) {
    int K = model->K;
    int rc = R252_OK;
    Fiv y_iv = (delta_a == 0.0 && delta_b == 0.0) ? fiv_pt(y_t) : fiv_sub(fiv_pt(y_t), fiv_make(delta_a, delta_b));
    Fiv two_sb = fiv_mul_d(s_b_iv, 2.0);
    Fiv two_sb2 = fiv_sqr(two_sb);
    Fiv sq_s, sq_2, sq_2s;
    rc = fiv_sqrt(&sq_s, s_b_iv);
    if (rc == R252_OK) rc = fiv_sqrt(&sq_2, fiv_pt(2.0));
    if (rc == R252_OK) sq_2s = fiv_mul(sq_s, sq_2);

    for (int m = 0; m < K && rc == R252_OK; ++m) {
        Fiv am = fiv_pt(model->a[m]), cm = fiv_pt(model->c[m]), qm = fiv_pt(model->q[m]);
        Fiv rm = fiv_pt(model->r[m]), Cm = fiv_pt(model->C_obs[m]), dm = fiv_pt(model->d_obs[m]);
        Fiv v_obs = fiv_mul(s_b_iv, rm), C2 = fiv_sqr(Cm), C2q = fiv_mul(C2, qm);
        Fiv S_inn = fiv_add(C2q, v_obs);
        Fiv vs, sig_star, inv_sig, kg, one_mkC;
        rc = fiv_div(&vs, fiv_mul(qm, v_obs), S_inn);
        if (rc == R252_OK) rc = fiv_sqrt(&sig_star, vs);
        if (rc == R252_OK) rc = fiv_div(&inv_sig, fiv_pt(1.0), sig_star);
        if (rc == R252_OK) rc = fiv_div(&kg, fiv_mul(qm, Cm), S_inn);
        if (rc == R252_OK) rc = fiv_div(&one_mkC, v_obs, S_inn);
        if (rc != R252_OK) break;

        Fiv ymd = fiv_sub(y_iv, dm);
        Fiv kg_ymd = fiv_mul(kg, ymd);

        Fiv v_obs2 = fiv_mul_d(v_obs, 2.0), S_inn2 = fiv_add(C2q, v_obs2);
        Fiv vs2, sig_star2, inv_sig2, kg2, one_mkC2;
        rc = fiv_div(&vs2, fiv_mul(qm, v_obs2), S_inn2);
        if (rc == R252_OK) rc = fiv_sqrt(&sig_star2, vs2);
        if (rc == R252_OK) rc = fiv_div(&inv_sig2, fiv_pt(1.0), sig_star2);
        if (rc == R252_OK) rc = fiv_div(&kg2, fiv_mul(qm, Cm), S_inn2);
        if (rc == R252_OK) rc = fiv_div(&one_mkC2, v_obs2, S_inn2);
        if (rc != R252_OK) break;
        Fiv kg_ymd2 = fiv_mul(kg2, ymd);

        FivPdfCtx pdf_S1, pdf_S2;
        rc = fiv_pdf_ctx_init(&pdf_S1, S_inn);
        if (rc == R252_OK) rc = fiv_pdf_ctx_init(&pdf_S2, S_inn2);
        if (rc != R252_OK) break;

        for (int j = 0; j < n_prev && rc == R252_OK; ++j) {
            int uj_inf = isinf(up[j]) && up[j] < 0.0, vj_inf = isinf(vp[j]) && vp[j] > 0.0;
            Fiv mu_pr;
            if (uj_inf || vj_inf) {
                if (model->a[m] == 0.0) mu_pr = cm;
                else if (uj_inf && vj_inf) mu_pr = fiv_make(-INFINITY, INFINITY);
                else if (uj_inf) {
                    Fiv te = fiv_add(fiv_mul(am, fiv_pt(vp[j])), cm);
                    if (model->a[m] > 0.0) mu_pr = fiv_make(-INFINITY, te.hi);
                    else mu_pr = fiv_make(-te.nl, INFINITY);
                } else {
                    Fiv te = fiv_add(fiv_mul(am, fiv_pt(up[j])), cm);
                    if (model->a[m] > 0.0) mu_pr = fiv_make(-te.nl, INFINITY);
                    else mu_pr = fiv_make(-INFINITY, te.hi);
                }
            } else {
                mu_pr = fiv_add(fiv_mul(am, fiv_make(up[j], vp[j])), cm);
            }

            Fiv W1, ms1, W2, ms2;
            #define FIV_CALC_SB(PDF_CTX, SQ_F, ONEMK, KGY, WO, MSO) do { \
                if (isnan(mu_pr.nl) || isnan(mu_pr.hi)) { rc = R261_NEED_MPFR_FALLBACK; } else if (!isfinite(mu_pr.nl) || !isfinite(mu_pr.hi)) { \
                    Fiv rl; \
                    if (model->C_obs[m] == 0.0) { \
                        rc = fiv_norm_pdf_fast(&rl, y_iv, dm, &(PDF_CTX)); \
                        if (rc == R252_OK) (WO) = fiv_mul((SQ_F), rl); \
                    } else { \
                        if (isfinite(mu_pr.nl)) { \
                            Fiv yep = fiv_add(fiv_mul(Cm, fiv_pt(-mu_pr.nl)), dm); \
                            int tep = (model->C_obs[m] > 0.0) ? (y_iv.hi < (-yep.nl)) : ((-y_iv.nl) > yep.hi); \
                            rc = fiv_norm_pdf_fast(&rl, y_iv, tep ? yep : y_iv, &(PDF_CTX)); \
                        } else if (isfinite(mu_pr.hi)) { \
                            Fiv yep = fiv_add(fiv_mul(Cm, fiv_pt(mu_pr.hi)), dm); \
                            int tep = (model->C_obs[m] > 0.0) ? ((-y_iv.nl) > yep.hi) : (y_iv.hi < (-yep.nl)); \
                            rc = fiv_norm_pdf_fast(&rl, y_iv, tep ? yep : y_iv, &(PDF_CTX)); \
                        } else { \
                            rc = fiv_norm_pdf_fast(&rl, y_iv, y_iv, &(PDF_CTX)); \
                        } \
                        if (rc == R252_OK) { Fiv tmp = fiv_mul((SQ_F), rl); (WO) = fiv_make(0.0, tmp.hi); } \
                    } \
                    (MSO) = fiv_make(-INFINITY, INFINITY); \
                    if (isfinite(mu_pr.nl)) { \
                        Fiv t = fiv_add(fiv_mul((ONEMK), fiv_pt(-mu_pr.nl)), (KGY)); \
                        (MSO).nl = t.nl; \
                    } else if (isfinite(mu_pr.hi)) { \
                        Fiv t = fiv_add(fiv_mul((ONEMK), fiv_pt(mu_pr.hi)), (KGY)); \
                        (MSO).hi = t.hi; \
                    } \
                } else { \
                    Fiv yhp = fiv_add(fiv_mul(Cm, mu_pr), dm); \
                    Fiv l1, l2, pk; \
                    rc = fiv_norm_pdf_fast(&l1, y_iv, fiv_pt(-yhp.nl), &(PDF_CTX)); \
                    if (rc == R252_OK) rc = fiv_norm_pdf_fast(&l2, y_iv, fiv_pt(yhp.hi), &(PDF_CTX)); \
                    if (rc == R252_OK) { \
                        Fiv lr; \
                        lr.nl = (l1.nl > l2.nl) ? l1.nl : l2.nl; \
                        if ((-yhp.nl) <= y_iv.hi && yhp.hi >= (-y_iv.nl)) { \
                            rc = fiv_norm_pdf_fast(&pk, y_iv, y_iv, &(PDF_CTX)); \
                            lr.hi = pk.hi; \
                        } else lr.hi = (l1.hi > l2.hi) ? l1.hi : l2.hi; \
                        if (rc == R252_OK) (WO) = fiv_mul((SQ_F), lr); \
                    } \
                    (MSO) = fiv_add(fiv_mul((ONEMK), mu_pr), (KGY)); \
                } \
            } while (0)

            FIV_CALC_SB(pdf_S1, sq_s, one_mkC, kg_ymd, W1, ms1);
            if (rc == R252_OK) FIV_CALC_SB(pdf_S2, sq_2s, one_mkC2, kg_ymd2, W2, ms2);
            #undef FIV_CALC_SB

            for (int ts = 0; ts < 2 && rc == R252_OK; ++ts) {
                if (tc) (*tc)++;
                int ti = (ts == 0) ? 0 : (n_cur - 1);
                size_t tidx = ((size_t)m * (size_t)n_prev + (size_t)j) * 2 + (size_t)ts;
                int ui_inf = isinf(uc[ti]) && uc[ti] < 0.0, vi_inf = isinf(vc[ti]) && vc[ti] > 0.0;
                Fiv sl1, sl2;
                rc = fiv_norm_slab(&sl1, uc[ti], ui_inf, vc[ti], vi_inf, ms1, inv_sig, -sig_star.nl);
                if (rc == R252_OK) {
                    Ksb_out[tidx] = fiv_mul(W1, sl1);
                    Fiv ac = a_cells[m * n_cur + ti];
                    if (model->C_obs[m] == 0.0) {
                        Kr2sb_out[tidx] = fiv_mul(fiv_sqr(ac), Ksb_out[tidx]);
                    } else {
                        rc = fiv_norm_slab(&sl2, uc[ti], ui_inf, vc[ti], vi_inf, ms2, inv_sig2, -sig_star2.nl);
                        if (rc == R252_OK) {
                            Fiv um;
                            rc = fiv_div(&um, fiv_pt(-ac.nl), two_sb);
                            Fiv ues2 = g_ftab.sixteen_over_e2;
                            if (rc == R252_OK && (-um.nl) >= 4.0) {
                                Fiv ul = fiv_pt(-um.nl), ex;
                                rc = fiv_exp(&ex, fiv_mul_d(ul, -0.5));
                                if (rc == R252_OK) ues2 = fiv_mul(fiv_sqr(ul), ex);
                            }
                            if (rc == R252_OK) {
                                Fiv c2t = fiv_mul(two_sb2, ues2);
                                Fiv kp2 = fiv_mul(W2, sl2);
                                Fiv u2 = fiv_mul(c2t, kp2);
                                /* ac_lo >= 0, Ksb_lo >= 0: ac_lo^2 * Ksb_lo rounded DOWN = -((-ac_lo^2_dn) * Ksb_lo) */
                                Fiv ac_lo_sq = fiv_sqr(fiv_pt(-ac.nl));
                                double nl_k = ac_lo_sq.nl * (-Ksb_out[tidx].nl);
                                Kr2sb_out[tidx].nl = nl_k;
                                Kr2sb_out[tidx].hi = (u2.hi > (-nl_k)) ? u2.hi : (-nl_k);
                            }
                        }
                    }
                }
            }
        }
    }
    return rc;
}

/* Complete Directed-f64 Multi-Segment Taylor + MPFR-128 Root L3-R3 Envelope Verifier */
typedef struct {
    Fiv root_h0[R252_MAX_A][R252_MAX_A];
    Fiv root_hbox[R252_MAX_A][R252_MAX_A];
    Fiv root_c1[R252_MAX_A][R252_MAX_A];
    Fiv root_c2[R252_MAX_A][R252_MAX_A];
    Fiv root_c3[R252_MAX_A][R252_MAX_A];
    Fiv root_rp[R252_MAX_A][R252_MAX_A];
    int root_shift[R252_MAX_A][R252_MAX_A];
    int pair_done[R252_MAX_A][R252_MAX_A];
    double du_hi_d;
    double hs_d_seg;
    long long sc;
    long long tc;
} R267SegUpwardOut;

__attribute__((noinline))
static int fiv_verify_segment_upward_body(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    const int *off, int max_n,
    double s_a, double s_b, double delta_a, double delta_b, double alpha_step,
    int target_action, int use_affine, uint64_t aff_step_mask, uint32_t aff_mode_mask,
    R267SegUpwardOut *uo
) {
    int K = model->K, A = risk->num_actions;
    int rc = R252_OK;
    long long exp_cnt = 0; (void)exp_cnt;


    long long sc = 0, tc = 0;
    Fiv one_iv = fiv_pt(1.0), half_iv = fiv_pt(0.5), sixth_iv = g_ftab.sixth;
    Fiv s_a_iv = fiv_pt(s_a), s_b_iv = fiv_pt(s_b), s_seg_iv = fiv_make(s_a, s_b);
    Fiv alpha_iv = fiv_pt(alpha_step), abs_alpha_iv = fiv_pt(fabs(alpha_step));
    Fiv alpha2_iv = fiv_sqr(alpha_iv);
    double hs_d_seg = 0.5 * (s_a + s_b);
    Fiv u_a_iv, u_b_iv, hat_u_iv, hat_s_iv, du_iv;
    Fiv tau_iv, tau2_iv, tau3_iv, tau4_iv, tau5_iv, tau6_iv;
    Fiv exp_du_alpha_iv, tail_exp_fac;

    rc = fiv_div(&u_a_iv, one_iv, fiv_mul_d(s_b_iv, 2.0));
    if (rc == R252_OK) rc = fiv_div(&u_b_iv, one_iv, fiv_mul_d(s_a_iv, 2.0));
    if (rc == R252_OK) {
        hs_d_seg = 1.0 / ((-u_a_iv.nl) + u_b_iv.hi);
        if (!(hs_d_seg >= s_a && hs_d_seg <= s_b)) hs_d_seg = 0.5 * (s_a + s_b);
        hat_s_iv = fiv_pt(hs_d_seg);
        rc = fiv_div(&hat_u_iv, one_iv, fiv_mul_d(hat_s_iv, 2.0));
    }
    double du_hi_d = 0.0;
    if (rc == R252_OK) {
        Fiv dl = fiv_sub(hat_u_iv, u_a_iv);
        Fiv dr = fiv_sub(u_b_iv, hat_u_iv);
        du_hi_d = (dl.hi > dr.hi) ? dl.hi : dr.hi;
        if (!(du_hi_d >= 0.0 && isfinite(du_hi_d))) rc = R261_NEED_MPFR_FALLBACK;
        du_iv = fiv_make(0.0, du_hi_d);
        tau_iv = fiv_make(-du_hi_d, du_hi_d);
        tau2_iv = fiv_sqr(tau_iv);
        tau3_iv = fiv_mul(tau2_iv, tau_iv);
        tau4_iv = fiv_sqr(tau2_iv);
        tau5_iv = fiv_mul(tau4_iv, tau_iv);
        tau6_iv = fiv_mul(tau4_iv, tau2_iv);
        if (rc == R252_OK) rc = fiv_exp(&exp_du_alpha_iv, fiv_mul(du_iv, abs_alpha_iv));
        if (rc == R252_OK) tail_exp_fac = fiv_mul(fiv_mul(half_iv, tau2_iv), exp_du_alpha_iv);
    }

    uint64_t eff_step_mask = use_affine ? ((aff_step_mask == 0ULL) ? (~0ULL) : aff_step_mask) : 0ULL;
    uint32_t eff_mode_mask = use_affine ? ((aff_mode_mask == 0U) ? (~0U) : aff_mode_mask) : 0U;
    use_affine = (eff_step_mask != 0ULL && eff_mode_mask != 0U) ? 1 : 0;

    Fiv pz0[R252_MAX_K];
    Fiv ptot = fiv_pt(0.0);
    for (int k = 0; k < K && rc == R252_OK; ++k) {
        if (!isfinite(model->p_z0[k]) || model->p_z0[k] < 0.0) { rc = R252_ERR_INVALID_INPUT; break; }
        ptot = fiv_add(ptot, fiv_pt(model->p_z0[k]));
    }
    if (rc == R252_OK) {
        for (int k = 0; k < K && rc == R252_OK; ++k) {
            rc = fiv_div(&pz0[k], fiv_pt(model->p_z0[k]), ptot);
            if (pz0[k].nl > 0.0) pz0[k].nl = 0.0;
            if (pz0[k].hi > 1.0) pz0[k].hi = 1.0;
        }
        if (rc == R252_OK) rc = fiv_audit_simplex(pz0, K, &sc);
    }

    int n0 = n_cells_step[0];
    Fiv p_x0[R252_MAX_CELLS_STEP], M1_x0[R252_MAX_CELLS_STEP];
    if (rc == R252_OK) {
        Fiv mu0 = fiv_pt(model->mu0), var0 = fiv_pt(model->var0), sig0, inv_sig0;
        rc = fiv_sqrt(&sig0, var0);
        if (rc == R252_OK) rc = fiv_div(&inv_sig0, one_iv, sig0);
        FivPdfCtx pdf_x0;
        if (rc == R252_OK && use_affine) rc = fiv_pdf_ctx_init(&pdf_x0, var0);
        if (rc == R252_OK) rc = fiv_norm_partition_slabs(p_x0, pu, pv, n0, mu0, inv_sig0, -sig0.nl);
        if (rc == R252_OK) rc = fiv_audit_simplex(p_x0, n0, &sc);
        if (rc == R252_OK && use_affine) {
            for (int i = 0; i < n0 && rc == R252_OK; ++i) {
                int ui = isinf(pu[i]) && pu[i] < 0.0, vi = isinf(pv[i]) && pv[i] > 0.0;
                if (!ui && !vi) {
                    Fiv xb = fiv_pt(0.5 * (pu[i] + pv[i]));
                    Fiv t1 = fiv_mul(fiv_sub(mu0, xb), p_x0[i]);
                    Fiv pu_p, pv_p;
                    rc = fiv_norm_pdf_fast(&pu_p, fiv_pt(pu[i]), mu0, &pdf_x0);
                    if (rc == R252_OK) rc = fiv_norm_pdf_fast(&pv_p, fiv_pt(pv[i]), mu0, &pdf_x0);
                    if (rc == R252_OK) M1_x0[i] = fiv_sub(t1, fiv_mul(var0, fiv_sub(pv_p, pu_p)));
                } else M1_x0[i] = fiv_pt(0.0);
            }
        }
    }

    int k_rows = model->has_markov_memory ? K : 1;
    Fiv k_mat[R252_MAX_K][R252_MAX_K], b_mat[R252_MAX_K][R252_MAX_K];
    for (int k = 0; k < K; ++k) for (int m = 0; m < K; ++m) {
        k_mat[k][m] = fiv_pt(model->kappa[k * R252_MAX_K + m]);
        b_mat[k][m] = fiv_pt(model->b_gate[k * R252_MAX_K + m]);
    }

    Fiv **pi_step = (Fiv **)calloc((size_t)T, sizeof(Fiv *));
    Fiv **pi_mid  = use_affine ? (Fiv **)calloc((size_t)T, sizeof(Fiv *)) : NULL;
    Fiv **dpi_box = use_affine ? (Fiv **)calloc((size_t)T, sizeof(Fiv *)) : NULL;
    FivStepTensor *st_hat = (FivStepTensor *)calloc((size_t)T, sizeof(FivStepTensor));
    FivStepTensor *st_box = (FivStepTensor *)calloc((size_t)T, sizeof(FivStepTensor));
    Fiv **Ksb_step   = (Fiv **)calloc((size_t)T, sizeof(Fiv *));
    Fiv **Kr2sb_step = (Fiv **)calloc((size_t)T, sizeof(Fiv *));

    for (int t = 0; t < T && rc == R252_OK; ++t) {
        int po = (t == 0) ? 0 : off[t - 1];
        int np = n_cells_step[(t == 0) ? 0 : (t - 1)], nc = n_cells_step[t];
        const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];
        size_t szp = (size_t)k_rows * (size_t)np * (size_t)K;
        pi_step[t] = (Fiv *)malloc(szp * sizeof(Fiv));
        if (use_affine) {
            pi_mid[t] = (Fiv *)malloc(szp * sizeof(Fiv));
            dpi_box[t] = (Fiv *)malloc(szp * sizeof(Fiv));
        }
        int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
        for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
            for (int j = 0; j < np && rc == R252_OK; ++j) {
                Fiv p_tmp[R252_MAX_K], pm_tmp[R252_MAX_K], dp_tmp[R252_MAX_K];
                int j_inf = (isinf(up[j]) && up[j] < 0.0) || (isinf(vp[j]) && vp[j] > 0.0);
                if (aff_t && !j_inf) {
                    rc = fiv_softmax_cell_dual(pm_tmp, p_tmp, dp_tmp, up[j], vp[j], k_mat[kp], b_mat[kp], K);
                } else {
                    rc = fiv_softmax_cell(p_tmp, up[j], isinf(up[j]) && up[j] < 0.0, vp[j], isinf(vp[j]) && vp[j] > 0.0, k_mat[kp], b_mat[kp], K);
                    if (aff_t) for (int m = 0; m < K; ++m) { pm_tmp[m] = p_tmp[m]; dp_tmp[m] = fiv_pt(0.0); }
                }
                if (rc == R252_OK) rc = fiv_audit_simplex(p_tmp, K, &sc);
                for (int m = 0; m < K; ++m) {
                    size_t pidx = ((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m;
                    pi_step[t][pidx] = p_tmp[m];
                    if (aff_t) { pi_mid[t][pidx] = pm_tmp[m]; dpi_box[t][pidx] = dp_tmp[m]; }
                }
            }
        }
        if (rc == R252_OK) { g_aux_cur_t = t; rc = fiv_compute_step_tensor(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc,
                                                        hat_s_iv, 1, aff_t, eff_mode_mask, &st_hat[t], &sc, &tc); }
        if (rc == R252_OK) { g_aux_cur_t = t; rc = fiv_compute_step_tensor(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc,
                                                        s_seg_iv, 0, 0, 0U, &st_box[t], &sc, &tc); }
        if (rc == R252_OK) {
            size_t skt = (size_t)K * (size_t)np * 2;
            Ksb_step[t] = (Fiv *)malloc(skt * sizeof(Fiv));
            Kr2sb_step[t] = (Fiv *)malloc(skt * sizeof(Fiv));
            rc = fiv_compute_sb_tails(model, y_seq[t], delta_a, delta_b, up, vp, np, uc, vc, nc,
                                      s_b_iv, st_hat[t].a_cells, Ksb_step[t], Kr2sb_step[t], &tc);
        }
    }

    size_t sz_buf = (size_t)K * (size_t)max_n;
    Fiv *V0_cur   = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *V0_nxt   = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *V0_std   = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *Vbox_cur = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *Vbox_nxt = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *Vbox_std = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *c1_cur   = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *c1_nxt   = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *c2_cur   = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *c2_nxt   = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *c3_cur   = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *c3_nxt   = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *R_cur    = (Fiv *)malloc(sz_buf * sizeof(Fiv)), *R_nxt    = (Fiv *)malloc(sz_buf * sizeof(Fiv));
    Fiv *Vc_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vb_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vd_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vs_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Ve_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vc_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vb_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vd_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Vs_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *Ve_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;

    Fiv *c1c_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c1d_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c1e_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c2c_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c2d_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c2e_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c3c_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c3d_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *c3e_cur = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *ckc_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *ckb_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *ckd_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv *cke_nxt = use_affine ? (Fiv *)malloc(sz_buf * sizeof(Fiv)) : NULL;
    Fiv comb_c1[R252_MAX_CELLS_STEP], comb_c2[R252_MAX_CELLS_STEP];
    Fiv comb_c3[R252_MAX_CELLS_STEP], comb_R[R252_MAX_CELLS_STEP];
    Fiv comb_c1_m[R252_MAX_K * R252_MAX_CELLS_STEP], comb_c2_m[R252_MAX_K * R252_MAX_CELLS_STEP], comb_c3_m[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv comb_c1_base_m[R252_MAX_K * R252_MAX_CELLS_STEP], comb_c1_d_m[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv comb_c2_base_m[R252_MAX_K * R252_MAX_CELLS_STEP], comb_c2_d_m[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv comb_c3_base_m[R252_MAX_K * R252_MAX_CELLS_STEP], comb_c3_d_m[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv c1_main_nxt[R252_MAX_K * R252_MAX_CELLS_STEP], c1_tail_nxt[R252_MAX_K * R252_MAX_CELLS_STEP], c1_main_std[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv ck_vc[R252_MAX_K * R252_MAX_CELLS_STEP], ck_vb0[R252_MAX_K * R252_MAX_CELLS_STEP], ck_vd[R252_MAX_K * R252_MAX_CELLS_STEP], ck_ve[R252_MAX_K * R252_MAX_CELLS_STEP];
    Fiv comb_aff0[R252_MAX_CELLS_STEP], maxB_i[R252_MAX_CELLS_STEP], w_ab_i[R252_MAX_CELLS_STEP];
    int cap_needed[R252_MAX_CELLS_STEP];

    /* Root scalar results stored for MPFR-128 L3-R3 envelope after restoring FPU rounding mode */
    int pair_done[R252_MAX_A][R252_MAX_A];
    memset(pair_done, 0, sizeof(pair_done));
    Fiv root_h0[R252_MAX_A][R252_MAX_A], root_hbox[R252_MAX_A][R252_MAX_A];
    Fiv root_c1[R252_MAX_A][R252_MAX_A], root_c2[R252_MAX_A][R252_MAX_A];
    Fiv root_c3[R252_MAX_A][R252_MAX_A], root_rp[R252_MAX_A][R252_MAX_A];
    int root_shift[R252_MAX_A][R252_MAX_A];
    memset(root_shift, 0, sizeof(root_shift));

    for (int a = 0; a < A && rc == R252_OK; ++a) {
        for (int b = 0; b < A && rc == R252_OK; ++b) {
            if (a == b) continue;
            if (target_action >= 0 && a != target_action) continue;
            if (target_action < 0 && b < a) continue;

            int n_term = n_cells_step[T - 1];
            for (int m = 0; m < K; ++m) {
                Fiv dl_iv = fiv_sub(fiv_pt(risk->loss[b * R252_MAX_K + m]), fiv_pt(risk->loss[a * R252_MAX_K + m]));
                if (!fiv_ok(dl_iv)) { rc = R261_NEED_MPFR_FALLBACK; break; }
                for (int i = 0; i < n_term; ++i) {
                    V0_cur[m * n_term + i] = dl_iv;
                    Vbox_cur[m * n_term + i] = dl_iv;
                    c1_cur[m * n_term + i] = fiv_pt(0.0);
                    c2_cur[m * n_term + i] = fiv_pt(0.0);
                    c3_cur[m * n_term + i] = fiv_pt(0.0);
                    R_cur[m * n_term + i]  = fiv_pt(0.0);
                    if (use_affine) {
                        c1c_cur[m * n_term + i] = fiv_pt(0.0); c1d_cur[m * n_term + i] = fiv_pt(0.0); c1e_cur[m * n_term + i] = fiv_pt(0.0);
                        c2c_cur[m * n_term + i] = fiv_pt(0.0); c2d_cur[m * n_term + i] = fiv_pt(0.0); c2e_cur[m * n_term + i] = fiv_pt(0.0);
                        c3c_cur[m * n_term + i] = fiv_pt(0.0); c3d_cur[m * n_term + i] = fiv_pt(0.0); c3e_cur[m * n_term + i] = fiv_pt(0.0);
                    }
                    if (use_affine) {
                        int itl = (i == 0 || i == n_term - 1);
                        Vc_cur[m * n_term + i] = itl ? fiv_pt(0.0) : dl_iv;
                        Vb_cur[m * n_term + i] = fiv_pt(0.0);
                        Vd_cur[m * n_term + i] = fiv_pt(0.0);
                        Vs_cur[m * n_term + i] = fiv_pt(0.0);
                        Ve_cur[m * n_term + i] = itl ? dl_iv : fiv_pt(0.0);
                    }
                }
            }

            int total_exp_shift = 0;
            for (int t = T - 1; t >= 0 && rc == R252_OK; --t) {
                int np = st_hat[t].n_prev, nc = st_hat[t].n_cur;
                int po = (t == 0) ? 0 : off[t - 1];
                const double *up = pu + po, *vp = pv + po, *uc = pu + off[t], *vc = pv + off[t];

                Fiv scale_B = one_iv, scale_C = one_iv;
                if (alpha_step != 0.0) {
                    Fiv arg, ex, inv;
                    arg = fiv_mul(fiv_mul_d(du_iv, (double)(T - 1 - t)), abs_alpha_iv);
                    rc = fiv_exp(&ex, arg);
                    if (rc == R252_OK) rc = fiv_div(&inv, one_iv, ex);
                    if (rc == R252_OK) { scale_B.nl = inv.nl; scale_B.hi = ex.hi; }
                    arg = fiv_mul(fiv_mul_d(du_iv, (double)(T - t)), abs_alpha_iv);
                    if (rc == R252_OK) rc = fiv_exp(&ex, arg);
                    if (rc == R252_OK) rc = fiv_div(&inv, one_iv, ex);
                    if (rc == R252_OK) { scale_C.nl = inv.nl; scale_C.hi = ex.hi; }
                }

                for (int m = 0; m < K && rc == R252_OK; ++m) {
                    for (int i = 0; i < nc && rc == R252_OK; ++i) {
                        Fiv V0i = V0_cur[m * nc + i], c1i = c1_cur[m * nc + i];
                        Fiv c2i = c2_cur[m * nc + i], c3i = c3_cur[m * nc + i];
                        Fiv Ri  = R_cur[m * nc + i];
                        Fiv boxB = fiv_mul(scale_B, Vbox_cur[m * nc + i]);
                        Fiv c1t = fiv_mul(c1i, tau_iv), c2t2 = fiv_mul(c2i, tau2_iv), c3t3 = fiv_mul(c3i, tau3_iv);
                        Fiv poly = fiv_add(fiv_add(V0i, c1t), fiv_add(c2t2, c3t3));
                        Fiv rcnd = fiv_sub(boxB, poly);
                        double rl = ((-Ri.nl) > (-rcnd.nl)) ? (-Ri.nl) : (-rcnd.nl);
                        double rh = (Ri.hi < rcnd.hi) ? Ri.hi : rcnd.hi;
                        if (rl <= rh) { Ri = fiv_make(rl, rh); R_cur[m * nc + i] = Ri; }

                        Fiv btay = fiv_add(poly, Ri);
                        double bl = ((-btay.nl) > (-boxB.nl)) ? (-btay.nl) : (-boxB.nl);
                        double bh = (btay.hi < boxB.hi) ? btay.hi : boxB.hi;
                        Fiv Bi_c = (bl <= bh) ? fiv_make(bl, bh) : boxB;
                        double a1 = fabs(Bi_c.nl), a2 = fabs(Bi_c.hi);
                        double amx = (a1 > a2) ? a1 : a2;
                        maxB_i[i] = fiv_pt(amx);

                        if (i == 0 || i == nc - 1) {
                            cap_needed[i] = 0;
                            comb_c1[i] = fiv_add(c1i, fiv_mul(alpha_iv, V0i));
                            comb_c2[i] = fiv_pt(0.0);
                            comb_c3[i] = fiv_pt(0.0);
                            Fiv reff = fiv_add(fiv_add(c2t2, c3t3), Ri);
                            Fiv fac = fiv_mul(fiv_add(one_iv, fiv_mul(tau_iv, alpha_iv)), reff);
                            Fiv tc1 = fiv_mul(fiv_mul(tau2_iv, alpha_iv), c1i);
                            comb_R[i] = fiv_add(fac, tc1);
                        } else {
                            Fiv ta = fiv_sub(st_hat[t].a_cells[m * nc + i], alpha_iv);
                            Fiv ta2 = fiv_sqr(ta), ta3 = fiv_mul(ta2, ta);
                            Fiv ht2 = fiv_mul(half_iv, ta2), st3 = fiv_mul(sixth_iv, ta3);

                            comb_c1[i] = fiv_sub(c1i, fiv_mul(ta, V0i));
                            comb_c2[i] = fiv_add(fiv_sub(c2i, fiv_mul(ta, c1i)), fiv_mul(ht2, V0i));
                            comb_c3[i] = fiv_sub(fiv_add(fiv_sub(c3i, fiv_mul(ta, c2i)), fiv_mul(ht2, c1i)), fiv_mul(st3, V0i));

                            Fiv z1 = fiv_mul(tau_iv, ta), z2 = fiv_mul(tau2_iv, ht2), z3 = fiv_mul(tau3_iv, st3);
                            Fiv fac = fiv_sub(fiv_add(fiv_sub(one_iv, z1), z2), z3);
                            Fiv rp = fiv_mul(fac, Ri);
                            Fiv i4 = fiv_add(fiv_sub(fiv_mul(ta, c3i), fiv_mul(ht2, c2i)), fiv_mul(st3, c1i));
                            Fiv t4 = fiv_mul(tau4_iv, i4);
                            Fiv i5 = fiv_sub(fiv_mul(ht2, c3i), fiv_mul(st3, c2i));
                            Fiv t5 = fiv_mul(tau5_iv, i5);
                            Fiv t6 = fiv_mul(tau6_iv, fiv_mul(st3, c3i));
                            comb_R[i] = fiv_sub(fiv_add(fiv_sub(rp, t4), t5), t6);

                            double mxa = (fabs(ta.nl) > fabs(ta.hi)) ? fabs(ta.nl) : fabs(ta.hi);
                            double wab = du_iv.hi * mxa; /* FE_UPWARD */
                            if (wab <= 1.5) {
                                cap_needed[i] = 0;
                                Fiv wiv = fiv_pt(wab), exw;
                                rc = fiv_exp(&exw, wiv);
                                if (rc == R252_OK) {
                                    Fiv hw2 = fiv_mul(half_iv, fiv_sqr(wiv));
                                    Fiv sw3 = fiv_mul(sixth_iv, fiv_mul(fiv_sqr(wiv), wiv));
                                    Fiv rho = fiv_sub(fiv_sub(fiv_sub(fiv_sub(exw, one_iv), wiv), hw2), sw3);
                                    double rh_hi = (rho.hi > 0.0) ? rho.hi : 0.0;
                                    Fiv rbx = fiv_make(-rh_hi, rh_hi);
                                    comb_R[i] = fiv_add(comb_R[i], fiv_mul(rbx, maxB_i[i]));
                                }
                            } else {
                                cap_needed[i] = 1;
                                w_ab_i[i] = fiv_pt(wab);
                            }
                        }
                    }

                    if (use_affine && st_hat[t].has_delta_taylor) {
                        Fiv sym_dd_t = fiv_make(-st_hat[t].delta_rad, st_hat[t].delta_rad);
                        Fiv sq_dd_t  = fiv_make(0.0, st_hat[t].delta_rad * st_hat[t].delta_rad);
                        for (int i = 0; i < nc; ++i) {
                            if (i == 0 || i == nc - 1) {
                                comb_c1_base_m[m * nc + i] = comb_c1[i]; comb_c1_d_m[m * nc + i] = fiv_pt(0.0);
                                comb_c2_base_m[m * nc + i] = fiv_pt(0.0); comb_c2_d_m[m * nc + i] = fiv_pt(0.0);
                                comb_c3_base_m[m * nc + i] = fiv_pt(0.0); comb_c3_d_m[m * nc + i] = fiv_pt(0.0);
                            } else {
                                double mid_i = 0.5 * (uc[i] + vc[i]);
                                double r1_i = mid_i + (-uc[i]), r2_i = vc[i] + (-mid_i), rad_i = (r1_i > r2_i) ? r1_i : r2_i;
                                Fiv sym_dx_i = fiv_make(-rad_i, rad_i);
                                Fiv v0_b = fiv_add(Vc_cur[m * nc + i], fiv_add(fiv_mul(Vb_cur[m * nc + i], sym_dx_i), Ve_cur[m * nc + i]));
                                Fiv v0_d = Vd_cur[m * nc + i];
                                Fiv c1_b = fiv_add(c1c_cur[m * nc + i], c1e_cur[m * nc + i]), c1_d = c1d_cur[m * nc + i];
                                Fiv c2_b = fiv_add(c2c_cur[m * nc + i], c2e_cur[m * nc + i]), c2_d = c2d_cur[m * nc + i];
                                Fiv c3_b = fiv_add(c3c_cur[m * nc + i], c3e_cur[m * nc + i]), c3_d = c3d_cur[m * nc + i];
                                Fiv ta_b = fiv_sub(st_hat[t].a_base_cells[m * nc + i], alpha_iv), ta_d = st_hat[t].a_d_cells[m * nc + i];
                                Fiv ta2_b, ta2_d, ta3_b, ta3_d, ht2_b, ht2_d, st3_b, st3_d;
                                fiv_dtay_mul(ta_b, ta_d, ta_b, ta_d, sym_dd_t, sq_dd_t, &ta2_b, &ta2_d);
                                ht2_b = fiv_mul(half_iv, ta2_b); ht2_d = fiv_mul(half_iv, ta2_d);
                                fiv_dtay_mul(ta2_b, ta2_d, ta_b, ta_d, sym_dd_t, sq_dd_t, &ta3_b, &ta3_d);
                                st3_b = fiv_mul(sixth_iv, ta3_b); st3_d = fiv_mul(sixth_iv, ta3_d);
                                Fiv p1_b, p1_d, p2_b, p2_d, p3_b, p3_d;
                                fiv_dtay_mul(ta_b, ta_d, v0_b, v0_d, sym_dd_t, sq_dd_t, &p1_b, &p1_d);
                                comb_c1_base_m[m * nc + i] = fiv_sub(c1_b, p1_b);
                                comb_c1_d_m[m * nc + i]    = fiv_sub(c1_d, p1_d);
                                fiv_dtay_mul(ta_b, ta_d, c1_b, c1_d, sym_dd_t, sq_dd_t, &p1_b, &p1_d);
                                fiv_dtay_mul(ht2_b, ht2_d, v0_b, v0_d, sym_dd_t, sq_dd_t, &p2_b, &p2_d);
                                comb_c2_base_m[m * nc + i] = fiv_add(fiv_sub(c2_b, p1_b), p2_b);
                                comb_c2_d_m[m * nc + i]    = fiv_add(fiv_sub(c2_d, p1_d), p2_d);
                                fiv_dtay_mul(ta_b, ta_d, c2_b, c2_d, sym_dd_t, sq_dd_t, &p1_b, &p1_d);
                                fiv_dtay_mul(ht2_b, ht2_d, c1_b, c1_d, sym_dd_t, sq_dd_t, &p2_b, &p2_d);
                                fiv_dtay_mul(st3_b, st3_d, v0_b, v0_d, sym_dd_t, sq_dd_t, &p3_b, &p3_d);
                                comb_c3_base_m[m * nc + i] = fiv_sub(fiv_add(fiv_sub(c3_b, p1_b), p2_b), p3_b);
                                comb_c3_d_m[m * nc + i]    = fiv_sub(fiv_add(fiv_sub(c3_d, p1_d), p2_d), p3_d);
                                comb_c1[i] = fiv_intersect(comb_c1[i], fiv_add(comb_c1_base_m[m * nc + i], fiv_mul(comb_c1_d_m[m * nc + i], sym_dd_t)));
                                comb_c2[i] = fiv_intersect(comb_c2[i], fiv_add(comb_c2_base_m[m * nc + i], fiv_mul(comb_c2_d_m[m * nc + i], sym_dd_t)));
                                comb_c3[i] = fiv_intersect(comb_c3[i], fiv_add(comb_c3_base_m[m * nc + i], fiv_mul(comb_c3_d_m[m * nc + i], sym_dd_t)));
                            }
                        }
                    }
                    for (int i = 0; i < nc; ++i) {
                        comb_c1_m[m * nc + i] = comb_c1[i];
                        comb_c2_m[m * nc + i] = comb_c2[i];
                        comb_c3_m[m * nc + i] = comb_c3[i];
                    }
                    /* Pre-sort all 6 vectors ONCE per (m, t) instead of O(np) times! */
                    FivKnapPrep p_v0, p_c1, p_c2, p_c3, p_R, p_vb;
                    if (rc == R252_OK) rc = fiv_knap_prepare(&p_v0, nc, &V0_cur[m * nc]);
                    if (rc == R252_OK) rc = fiv_knap_prepare(&p_c1, nc, comb_c1);
                    if (rc == R252_OK) rc = fiv_knap_prepare(&p_c2, nc, comb_c2);
                    if (rc == R252_OK) rc = fiv_knap_prepare(&p_c3, nc, comb_c3);
                    if (rc == R252_OK) rc = fiv_knap_prepare(&p_R,  nc, comb_R);
                    if (rc == R252_OK) rc = fiv_knap_prepare(&p_vb, nc, &Vbox_cur[m * nc]);

                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        size_t row_off = ((size_t)m * (size_t)np + (size_t)j) * (size_t)nc;
                        const Fiv *pv_hat = &st_hat[t].P_post[row_off];
                        Fiv wm_hat = st_hat[t].W_lik[m * np + j];
                        const Fiv *pv_box = &st_box[t].P_post[row_off];
                        Fiv wm_box = st_box[t].W_lik[m * np + j];
                        Fiv e0, e1, e2, e3, eR, eb;
                        rc = fiv_knapsack_bound_prep(&e0, &p_v0, &V0_cur[m * nc], pv_hat, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&e1, &p_c1, comb_c1, pv_hat, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&e2, &p_c2, comb_c2, pv_hat, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&e3, &p_c3, comb_c3, pv_hat, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&eR, &p_R,  comb_R,  pv_hat, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound_prep(&eb, &p_vb, &Vbox_cur[m * nc], pv_box, 0, &sc);
                        if (rc == R252_OK) {
                            V0_nxt[m * np + j]   = fiv_mul(wm_hat, e0);
                            c1_nxt[m * np + j]      = fiv_mul(wm_hat, e1);
                            c1_main_nxt[m * np + j] = c1_nxt[m * np + j];
                            c1_tail_nxt[m * np + j] = fiv_pt(0.0);
                            c2_nxt[m * np + j]   = fiv_mul(wm_hat, e2);
                            c3_nxt[m * np + j]   = fiv_mul(wm_hat, e3);
                            R_nxt[m * np + j]    = fiv_mul(wm_hat, eR);
                            Vbox_nxt[m * np + j] = fiv_mul(wm_box, eb);

                            for (int i = 1; i < nc - 1 && rc == R252_OK; ++i) {
                                if (!cap_needed[i]) continue;
                                Fiv kiv = st_box[t].K_prob[row_off + i], khat = st_hat[t].K_prob[row_off + i];
                                if (kiv.hi == 0.0 && khat.hi == 0.0) continue;
                                double wh = w_ab_i[i].hi;
                                double w2c = 0.5 * (wh * wh);
                                double w3c = ((wh * wh) * wh) * sixth_iv.hi;
                                double pc = ((1.0 + wh) + w2c) + w3c;
                                double c2v = (exp_du_alpha_iv.hi * kiv.hi) + (pc * khat.hi);
                                double cu = c2v;
                                if (wh <= 25.0) {
                                    Fiv exw2;
                                    rc = fiv_exp(&exw2, w_ab_i[i]);
                                    if (rc == R252_OK) {
                                        Fiv hw2 = fiv_mul(half_iv, fiv_sqr(w_ab_i[i]));
                                        Fiv sw3 = fiv_mul(sixth_iv, fiv_mul(fiv_sqr(w_ab_i[i]), w_ab_i[i]));
                                        Fiv c1iv = fiv_sub(fiv_sub(fiv_sub(fiv_sub(exw2, one_iv), w_ab_i[i]), hw2), sw3);
                                        double c1v = (c1iv.hi > 0.0 ? c1iv.hi : 0.0) * khat.hi;
                                        if (c1v < cu) cu = c1v;
                                    }
                                }
                                double emg = cu * maxB_i[i].hi;
                                R_nxt[m * np + j].nl = R_nxt[m * np + j].nl + emg;
                                R_nxt[m * np + j].hi = R_nxt[m * np + j].hi + emg;
                            }

                            for (int ts = 0; ts < 2 && rc == R252_OK; ++ts) {
                                int ti = (ts == 0) ? 0 : (nc - 1);
                                size_t tidx = ((size_t)m * (size_t)np + (size_t)j) * 2 + (size_t)ts;
                                Fiv kr1 = st_hat[t].Kr1_tail[tidx];
                                Fiv ksb = Ksb_step[t][tidx], kr2sb = Kr2sb_step[t][tidx];
                                { Fiv tsub = fiv_mul(kr1, V0_cur[m * nc + ti]);
                                  c1_tail_nxt[m * np + j] = fiv_add(c1_tail_nxt[m * np + j], tsub);
                                  c1_nxt[m * np + j] = fiv_sub(c1_nxt[m * np + j], tsub); }
                                Fiv reff = fiv_add(fiv_add(fiv_mul(c2_cur[m * nc + ti], tau2_iv),
                                                           fiv_mul(c3_cur[m * nc + ti], tau3_iv)),
                                                   R_cur[m * nc + ti]);
                                R_nxt[m * np + j] = fiv_sub(R_nxt[m * np + j], fiv_mul(fiv_mul(tau_iv, kr1), reff));
                                R_nxt[m * np + j] = fiv_sub(R_nxt[m * np + j], fiv_mul(fiv_mul(tau2_iv, kr1), c1_cur[m * nc + ti]));
                                Fiv tc_iv = fiv_add(kr2sb, fiv_mul(alpha2_iv, ksb));
                                Fiv sye = fiv_mul(fiv_mul(tail_exp_fac, maxB_i[ti]), tc_iv);
                                sye.nl = sye.hi; /* symmetric [-sye.hi, sye.hi] */
                                R_nxt[m * np + j] = fiv_add(R_nxt[m * np + j], sye);
                            }
                        }
                    }
                }

                for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
                    for (int j = 0; j < np && rc == R252_OK; ++j) {
                        Fiv mv0[R252_MAX_K], mc1[R252_MAX_K], mc2[R252_MAX_K], mc3[R252_MAX_K];
                        Fiv mR[R252_MAX_K], mbox[R252_MAX_K], prow[R252_MAX_K];
                        for (int m = 0; m < K; ++m) {
                            mv0[m]  = V0_nxt[m * np + j];
                            mc1[m]  = c1_nxt[m * np + j];
                            mc2[m]  = c2_nxt[m * np + j];
                            mc3[m]  = c3_nxt[m * np + j];
                            mR[m]   = R_nxt[m * np + j];
                            mbox[m] = Vbox_nxt[m * np + j];
                            prow[m] = pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m];
                        }
                        rc = fiv_knapsack_bound(&V0_std[kp * np + j], K, mv0, prow, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&Vbox_std[kp * np + j], K, mbox, prow, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&c1_cur[kp * np + j], K, mc1, prow, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&c2_cur[kp * np + j], K, mc2, prow, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&c3_cur[kp * np + j], K, mc3, prow, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&R_cur[kp * np + j],  K, mR,  prow, 0, &sc);
                        if (rc == R252_OK) Vbox_cur[kp * np + j] = Vbox_std[kp * np + j];
                    }
                }

                int aff_t = use_affine && (((eff_step_mask >> t) & 1ULL) != 0ULL);
                if (rc == R252_OK && aff_t) {
                    rc = fiv_run_affine_step_update(model, hat_s_iv, up, vp, np, uc, vc, nc, &st_hat[t],
                                                    pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, V0_nxt,
                                                    V0_std, V0_cur, Vc_cur, Vb_cur, Vd_cur, Vs_cur, Ve_cur, Vc_nxt, Vb_nxt, Vd_nxt, Vs_nxt, Ve_nxt, &sc);
                    if (rc == R252_OK) {
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            Vc_cur[kp * np + j] = Vc_nxt[kp * np + j];
                            Vb_cur[kp * np + j] = Vb_nxt[kp * np + j];
                            Vd_cur[kp * np + j] = Vd_nxt[kp * np + j];
                            Vs_cur[kp * np + j] = Vs_nxt[kp * np + j];
                            Ve_cur[kp * np + j] = Ve_nxt[kp * np + j];
                        }
                    }
                    if (rc == R252_OK && st_hat[t].has_delta_taylor) {
                        for (int m = 0; m < K; ++m) for (int i = 0; i < nc; ++i) ck_vb0[m * nc + i] = fiv_pt(0.0);
                        /* Tighten c1_cur via affine + delta-Taylor */
                        for (int kp = 0; kp < k_rows && rc == R252_OK; ++kp) {
                            for (int j = 0; j < np && rc == R252_OK; ++j) {
                                Fiv mc1m[R252_MAX_K], prow[R252_MAX_K];
                                for (int m = 0; m < K; ++m) {
                                    mc1m[m] = c1_main_nxt[m * np + j];
                                    prow[m] = pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m];
                                }
                                rc = fiv_knapsack_bound(&c1_main_std[kp * np + j], K, mc1m, prow, 0, &sc);
                            }
                        }
                        for (int m = 0; m < K; ++m) for (int i = 0; i < nc; ++i) {
                            Fiv cv = comb_c1_base_m[m * nc + i];
                            double cm = 0.5 * ((-cv.nl) + cv.hi);
                            if (!isfinite(cm) || i == 0 || i == nc - 1) cm = 0.0;
                            ck_vc[m * nc + i] = fiv_pt(cm);
                            ck_ve[m * nc + i] = fiv_sub(cv, ck_vc[m * nc + i]);
                            ck_vd[m * nc + i] = (i == 0 || i == nc - 1) ? fiv_pt(0.0) : comb_c1_d_m[m * nc + i];
                        }
                        if (rc == R252_OK) {
                            rc = fiv_run_affine_step_update(model, hat_s_iv, up, vp, np, uc, vc, nc, &st_hat[t],
                                                            pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, c1_main_nxt,
                                                            c1_main_std, c1_main_std, ck_vc, NULL, ck_vd, NULL, ck_ve, ckc_nxt, ckb_nxt, ckd_nxt, NULL, cke_nxt, &sc);
                        }
                        if (rc == R252_OK) {
                            for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                                if (j == 0 || j == np - 1) {
                                    c1c_cur[kp * np + j] = fiv_pt(0.0);
                                    c1d_cur[kp * np + j] = fiv_pt(0.0);
                                    c1e_cur[kp * np + j] = c1_cur[kp * np + j];
                                } else {
                                    Fiv t_acc = fiv_pt(0.0);
                                    for (int m = 0; m < K; ++m) {
                                        Fiv pim = pi_step[t][((size_t)kp * (size_t)np + (size_t)j) * (size_t)K + (size_t)m];
                                        t_acc = fiv_add(t_acc, fiv_mul(pim, c1_tail_nxt[m * np + j]));
                                    }
                                    c1_cur[kp * np + j] = fiv_intersect(c1_cur[kp * np + j], fiv_sub(c1_main_std[kp * np + j], t_acc));
                                    double mid_j = 0.5 * (up[j] + vp[j]);
                                    double r1_j = mid_j + (-up[j]), r2_j = vp[j] + (-mid_j), rad_j = (r1_j > r2_j) ? r1_j : r2_j;
                                    Fiv sym_dx_j = fiv_make(-rad_j, rad_j);
                                    c1c_cur[kp * np + j] = ckc_nxt[kp * np + j];
                                    c1d_cur[kp * np + j] = ckd_nxt[kp * np + j];
                                    c1e_cur[kp * np + j] = fiv_sub(fiv_add(cke_nxt[kp * np + j], fiv_mul(ckb_nxt[kp * np + j], sym_dx_j)), t_acc);
                                }
                            }
                        }
                        /* Tighten c2_cur via affine + delta-Taylor */
                        for (int m = 0; m < K; ++m) for (int i = 0; i < nc; ++i) {
                            Fiv cv = comb_c2_base_m[m * nc + i];
                            double cm = 0.5 * ((-cv.nl) + cv.hi);
                            if (!isfinite(cm) || i == 0 || i == nc - 1) cm = 0.0;
                            ck_vc[m * nc + i] = fiv_pt(cm);
                            ck_ve[m * nc + i] = fiv_sub(cv, ck_vc[m * nc + i]);
                            ck_vd[m * nc + i] = (i == 0 || i == nc - 1) ? fiv_pt(0.0) : comb_c2_d_m[m * nc + i];
                        }
                        if (rc == R252_OK) {
                            rc = fiv_run_affine_step_update(model, hat_s_iv, up, vp, np, uc, vc, nc, &st_hat[t],
                                                            pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, c2_nxt,
                                                            c2_cur, c2_cur, ck_vc, NULL, ck_vd, NULL, ck_ve, ckc_nxt, ckb_nxt, ckd_nxt, NULL, cke_nxt, &sc);
                        }
                        if (rc == R252_OK) {
                            for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                                if (j == 0 || j == np - 1) {
                                    c2c_cur[kp * np + j] = fiv_pt(0.0);
                                    c2d_cur[kp * np + j] = fiv_pt(0.0);
                                    c2e_cur[kp * np + j] = c2_cur[kp * np + j];
                                } else {
                                    double mid_j = 0.5 * (up[j] + vp[j]);
                                    double r1_j = mid_j + (-up[j]), r2_j = vp[j] + (-mid_j), rad_j = (r1_j > r2_j) ? r1_j : r2_j;
                                    Fiv sym_dx_j = fiv_make(-rad_j, rad_j);
                                    c2c_cur[kp * np + j] = ckc_nxt[kp * np + j];
                                    c2d_cur[kp * np + j] = ckd_nxt[kp * np + j];
                                    c2e_cur[kp * np + j] = fiv_add(cke_nxt[kp * np + j], fiv_mul(ckb_nxt[kp * np + j], sym_dx_j));
                                }
                            }
                        }
                        /* Tighten c3_cur via affine + delta-Taylor */
                        for (int m = 0; m < K; ++m) for (int i = 0; i < nc; ++i) {
                            Fiv cv = comb_c3_base_m[m * nc + i];
                            double cm = 0.5 * ((-cv.nl) + cv.hi);
                            if (!isfinite(cm) || i == 0 || i == nc - 1) cm = 0.0;
                            ck_vc[m * nc + i] = fiv_pt(cm);
                            ck_ve[m * nc + i] = fiv_sub(cv, ck_vc[m * nc + i]);
                            ck_vd[m * nc + i] = (i == 0 || i == nc - 1) ? fiv_pt(0.0) : comb_c3_d_m[m * nc + i];
                        }
                        if (rc == R252_OK) {
                            rc = fiv_run_affine_step_update(model, hat_s_iv, up, vp, np, uc, vc, nc, &st_hat[t],
                                                            pi_step[t], pi_mid[t], dpi_box[t], k_rows, K, eff_mode_mask, c3_nxt,
                                                            c3_cur, c3_cur, ck_vc, NULL, ck_vd, NULL, ck_ve, ckc_nxt, ckb_nxt, ckd_nxt, NULL, cke_nxt, &sc);
                        }
                        if (rc == R252_OK) {
                            for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                                if (j == 0 || j == np - 1) {
                                    c3c_cur[kp * np + j] = fiv_pt(0.0);
                                    c3d_cur[kp * np + j] = fiv_pt(0.0);
                                    c3e_cur[kp * np + j] = c3_cur[kp * np + j];
                                } else {
                                    double mid_j = 0.5 * (up[j] + vp[j]);
                                    double r1_j = mid_j + (-up[j]), r2_j = vp[j] + (-mid_j), rad_j = (r1_j > r2_j) ? r1_j : r2_j;
                                    Fiv sym_dx_j = fiv_make(-rad_j, rad_j);
                                    c3c_cur[kp * np + j] = ckc_nxt[kp * np + j];
                                    c3d_cur[kp * np + j] = ckd_nxt[kp * np + j];
                                    c3e_cur[kp * np + j] = fiv_add(cke_nxt[kp * np + j], fiv_mul(ckb_nxt[kp * np + j], sym_dx_j));
                                }
                            }
                        }
                    } else if (rc == R252_OK) {
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            c1c_cur[kp * np + j] = fiv_pt(0.0); c1d_cur[kp * np + j] = fiv_pt(0.0); c1e_cur[kp * np + j] = c1_cur[kp * np + j];
                            c2c_cur[kp * np + j] = fiv_pt(0.0); c2d_cur[kp * np + j] = fiv_pt(0.0); c2e_cur[kp * np + j] = c2_cur[kp * np + j];
                            c3c_cur[kp * np + j] = fiv_pt(0.0); c3d_cur[kp * np + j] = fiv_pt(0.0); c3e_cur[kp * np + j] = c3_cur[kp * np + j];
                        }
                    }
                } else if (rc == R252_OK) {
                    for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) V0_cur[kp * np + j] = V0_std[kp * np + j];
                    if (use_affine) {
                        for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                            c1c_cur[kp * np + j] = fiv_pt(0.0); c1d_cur[kp * np + j] = fiv_pt(0.0); c1e_cur[kp * np + j] = c1_cur[kp * np + j];
                            c2c_cur[kp * np + j] = fiv_pt(0.0); c2d_cur[kp * np + j] = fiv_pt(0.0); c2e_cur[kp * np + j] = c2_cur[kp * np + j];
                            c3c_cur[kp * np + j] = fiv_pt(0.0); c3d_cur[kp * np + j] = fiv_pt(0.0); c3e_cur[kp * np + j] = c3_cur[kp * np + j];
                            if (j == 0 || j == np - 1) {
                                Vc_cur[kp * np + j] = fiv_pt(0.0);
                                Vb_cur[kp * np + j] = fiv_pt(0.0);
                                Vd_cur[kp * np + j] = fiv_pt(0.0);
                                Vs_cur[kp * np + j] = fiv_pt(0.0);
                                Ve_cur[kp * np + j] = V0_cur[kp * np + j];
                            } else {
                                double cmid = 0.5 * ((-V0_cur[kp * np + j].nl) + V0_cur[kp * np + j].hi);
                                Fiv cp = fiv_pt(cmid);
                                Vc_cur[kp * np + j] = cp;
                                Vb_cur[kp * np + j] = fiv_pt(0.0);
                                Vd_cur[kp * np + j] = fiv_pt(0.0);
                                Vs_cur[kp * np + j] = fiv_pt(0.0);
                                Ve_cur[kp * np + j] = fiv_sub(V0_cur[kp * np + j], cp);
                            }
                        }
                    }
                }

                if (!model->has_markov_memory && rc == R252_OK) {
                    for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) {
                        V0_cur[m * np + j] = V0_cur[j]; Vbox_cur[m * np + j] = Vbox_cur[j];
                        c1_cur[m * np + j] = c1_cur[j]; c2_cur[m * np + j] = c2_cur[j];
                        c3_cur[m * np + j] = c3_cur[j]; R_cur[m * np + j]  = R_cur[j];
                        if (use_affine) {
                            Vc_cur[m * np + j] = Vc_cur[j];
                            Vb_cur[m * np + j] = Vb_cur[j];
                            Vd_cur[m * np + j] = Vd_cur[j];
                            Vs_cur[m * np + j] = Vs_cur[j];
                            Ve_cur[m * np + j] = Ve_cur[j];
                            c1c_cur[m * np + j] = c1c_cur[j]; c1d_cur[m * np + j] = c1d_cur[j]; c1e_cur[m * np + j] = c1e_cur[j];
                            c2c_cur[m * np + j] = c2c_cur[j]; c2d_cur[m * np + j] = c2d_cur[j]; c2e_cur[m * np + j] = c2e_cur[j];
                            c3c_cur[m * np + j] = c3c_cur[j]; c3d_cur[m * np + j] = c3d_cur[j]; c3e_cur[m * np + j] = c3e_cur[j];
                        }
                    }
                }

                if (rc == R252_OK) {
                    for (int kp = 0; kp < k_rows; ++kp) for (int j = 0; j < np; ++j) {
                        size_t idx = (size_t)kp * (size_t)np + (size_t)j;
                        Fiv boxB = fiv_mul(scale_C, Vbox_cur[idx]);
                        Fiv poly = fiv_add(fiv_add(V0_cur[idx], fiv_mul(c1_cur[idx], tau_iv)),
                                           fiv_add(fiv_mul(c2_cur[idx], tau2_iv), fiv_mul(c3_cur[idx], tau3_iv)));
                        Fiv rcnd = fiv_sub(boxB, poly);
                        double rl = ((-R_cur[idx].nl) > (-rcnd.nl)) ? (-R_cur[idx].nl) : (-rcnd.nl);
                        double rh = (R_cur[idx].hi < rcnd.hi) ? R_cur[idx].hi : rcnd.hi;
                        if (rl <= rh) R_cur[idx] = fiv_make(rl, rh);
                    }
                    if (!model->has_markov_memory) {
                        for (int m = 1; m < K; ++m) for (int j = 0; j < np; ++j) R_cur[m * np + j] = R_cur[j];
                    }
                    /* Exact joint power-of-2 rescaling across all 6 DP streams + affine */
                    double vmax = 0.0;
                    for (int m = 0; m < K; ++m) for (int j = 0; j < np; ++j) {
                        size_t idx = (size_t)m * (size_t)np + (size_t)j;
                        double vals[12] = {
                            fabs(V0_cur[idx].nl), fabs(V0_cur[idx].hi),
                            fabs(Vbox_cur[idx].nl), fabs(Vbox_cur[idx].hi),
                            fabs(c1_cur[idx].nl), fabs(c1_cur[idx].hi),
                            fabs(c2_cur[idx].nl), fabs(c2_cur[idx].hi),
                            fabs(c3_cur[idx].nl), fabs(c3_cur[idx].hi),
                            fabs(R_cur[idx].nl), fabs(R_cur[idx].hi)
                        };
                        for (int q = 0; q < 12; ++q) {
                            if (!isfinite(vals[q])) { rc = R261_NEED_MPFR_FALLBACK; break; }
                            if (vals[q] > vmax) vmax = vals[q];
                        }
                    }
                    if (rc == R252_OK && vmax > 0.0 && (vmax < 1e-40 || vmax > 1e40)) {
                        int exp_v = 0;
                        frexp(vmax, &exp_v);
                        int shift = -exp_v;
                        int ld_ok = 1;
                        total_exp_shift += shift;
                        for (int m = 0; m < K && ld_ok; ++m) for (int j = 0; j < np && ld_ok; ++j) {
                            size_t idx = (size_t)m * (size_t)np + (size_t)j;
                            V0_cur[idx].nl = fiv_ldexp_exact(V0_cur[idx].nl, shift, &ld_ok); V0_cur[idx].hi = fiv_ldexp_exact(V0_cur[idx].hi, shift, &ld_ok);
                            Vbox_cur[idx].nl = fiv_ldexp_exact(Vbox_cur[idx].nl, shift, &ld_ok); Vbox_cur[idx].hi = fiv_ldexp_exact(Vbox_cur[idx].hi, shift, &ld_ok);
                            c1_cur[idx].nl = fiv_ldexp_exact(c1_cur[idx].nl, shift, &ld_ok); c1_cur[idx].hi = fiv_ldexp_exact(c1_cur[idx].hi, shift, &ld_ok);
                            c2_cur[idx].nl = fiv_ldexp_exact(c2_cur[idx].nl, shift, &ld_ok); c2_cur[idx].hi = fiv_ldexp_exact(c2_cur[idx].hi, shift, &ld_ok);
                            c3_cur[idx].nl = fiv_ldexp_exact(c3_cur[idx].nl, shift, &ld_ok); c3_cur[idx].hi = fiv_ldexp_exact(c3_cur[idx].hi, shift, &ld_ok);
                            R_cur[idx].nl  = fiv_ldexp_exact(R_cur[idx].nl, shift, &ld_ok);  R_cur[idx].hi  = fiv_ldexp_exact(R_cur[idx].hi, shift, &ld_ok);
                            if (use_affine) {
                                c1c_cur[idx].nl = fiv_ldexp_exact(c1c_cur[idx].nl, shift, &ld_ok); c1c_cur[idx].hi = fiv_ldexp_exact(c1c_cur[idx].hi, shift, &ld_ok);
                                c1d_cur[idx].nl = fiv_ldexp_exact(c1d_cur[idx].nl, shift, &ld_ok); c1d_cur[idx].hi = fiv_ldexp_exact(c1d_cur[idx].hi, shift, &ld_ok);
                                c1e_cur[idx].nl = fiv_ldexp_exact(c1e_cur[idx].nl, shift, &ld_ok); c1e_cur[idx].hi = fiv_ldexp_exact(c1e_cur[idx].hi, shift, &ld_ok);
                                c2c_cur[idx].nl = fiv_ldexp_exact(c2c_cur[idx].nl, shift, &ld_ok); c2c_cur[idx].hi = fiv_ldexp_exact(c2c_cur[idx].hi, shift, &ld_ok);
                                c2d_cur[idx].nl = fiv_ldexp_exact(c2d_cur[idx].nl, shift, &ld_ok); c2d_cur[idx].hi = fiv_ldexp_exact(c2d_cur[idx].hi, shift, &ld_ok);
                                c2e_cur[idx].nl = fiv_ldexp_exact(c2e_cur[idx].nl, shift, &ld_ok); c2e_cur[idx].hi = fiv_ldexp_exact(c2e_cur[idx].hi, shift, &ld_ok);
                                c3c_cur[idx].nl = fiv_ldexp_exact(c3c_cur[idx].nl, shift, &ld_ok); c3c_cur[idx].hi = fiv_ldexp_exact(c3c_cur[idx].hi, shift, &ld_ok);
                                c3d_cur[idx].nl = fiv_ldexp_exact(c3d_cur[idx].nl, shift, &ld_ok); c3d_cur[idx].hi = fiv_ldexp_exact(c3d_cur[idx].hi, shift, &ld_ok);
                                c3e_cur[idx].nl = fiv_ldexp_exact(c3e_cur[idx].nl, shift, &ld_ok); c3e_cur[idx].hi = fiv_ldexp_exact(c3e_cur[idx].hi, shift, &ld_ok);
                            }
                            if (use_affine) {
                                Vc_cur[idx].nl = fiv_ldexp_exact(Vc_cur[idx].nl, shift, &ld_ok); Vc_cur[idx].hi = fiv_ldexp_exact(Vc_cur[idx].hi, shift, &ld_ok);
                                Vb_cur[idx].nl = fiv_ldexp_exact(Vb_cur[idx].nl, shift, &ld_ok); Vb_cur[idx].hi = fiv_ldexp_exact(Vb_cur[idx].hi, shift, &ld_ok);
                                Vd_cur[idx].nl = fiv_ldexp_exact(Vd_cur[idx].nl, shift, &ld_ok); Vd_cur[idx].hi = fiv_ldexp_exact(Vd_cur[idx].hi, shift, &ld_ok);
                                Vs_cur[idx].nl = fiv_ldexp_exact(Vs_cur[idx].nl, shift, &ld_ok); Vs_cur[idx].hi = fiv_ldexp_exact(Vs_cur[idx].hi, shift, &ld_ok);
                                Ve_cur[idx].nl = fiv_ldexp_exact(Ve_cur[idx].nl, shift, &ld_ok); Ve_cur[idx].hi = fiv_ldexp_exact(Ve_cur[idx].hi, shift, &ld_ok);
                            }
                        }
                        if (!ld_ok) rc = R261_NEED_MPFR_FALLBACK;
                    }
                }
            }

            if (rc == R252_OK) {
                Fiv h0 = fiv_pt(0.0), hbox = fiv_pt(0.0), c1p = fiv_pt(0.0);
                Fiv c2p = fiv_pt(0.0), c3p = fiv_pt(0.0), rp = fiv_pt(0.0);
                if (model->has_markov_memory) {
                    for (int k0 = 0; k0 < K && rc == R252_OK; ++k0) {
                        Fiv p0, pb, p1, p2, p3, pr;
                        rc = fiv_knapsack_bound(&p0, n0, &V0_cur[k0 * n0], p_x0, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&pb, n0, &Vbox_cur[k0 * n0], p_x0, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&p1, n0, &c1_cur[k0 * n0], p_x0, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&p2, n0, &c2_cur[k0 * n0], p_x0, 0, &sc);
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&p3, n0, &c3_cur[k0 * n0], p_x0, 0, &sc);
                        if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                            Fiv sym_dd0 = st_hat[0].has_delta_taylor ? fiv_make(-st_hat[0].delta_rad, st_hat[0].delta_rad) : fiv_pt(0.0);
                            for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(Vc_cur[k0 * n0 + i], Ve_cur[k0 * n0 + i]);
                            Fiv aff0, lin0 = fiv_pt(0.0), d0_k = fiv_pt(0.0);
                            rc = fiv_knapsack_bound(&aff0, n0, comb_aff0, p_x0, 0, &sc);
                            if (rc == R252_OK && st_hat[0].has_delta_taylor) {
                                rc = fiv_knapsack_bound(&d0_k, n0, &Vd_cur[k0 * n0], p_x0, 0, &sc);
                            }
                            for (int i = 1; i < n0 - 1; ++i) lin0 = fiv_add(lin0, fiv_mul(Vb_cur[k0 * n0 + i], M1_x0[i]));
                            aff0 = fiv_add(fiv_add(aff0, lin0), fiv_mul(d0_k, sym_dd0));
                            p0 = fiv_intersect(p0, aff0);
                            if (rc == R252_OK && st_hat[0].has_delta_taylor) {
                                Fiv ac1, dc1, ac2, dc2, ac3, dc3;
                                for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(c1c_cur[k0 * n0 + i], c1e_cur[k0 * n0 + i]);
                                rc = fiv_knapsack_bound(&ac1, n0, comb_aff0, p_x0, 0, &sc);
                                if (rc == R252_OK) rc = fiv_knapsack_bound(&dc1, n0, &c1d_cur[k0 * n0], p_x0, 0, &sc);
                                if (rc == R252_OK) p1 = fiv_intersect(p1, fiv_add(ac1, fiv_mul(dc1, sym_dd0)));
                                for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(c2c_cur[k0 * n0 + i], c2e_cur[k0 * n0 + i]);
                                if (rc == R252_OK) rc = fiv_knapsack_bound(&ac2, n0, comb_aff0, p_x0, 0, &sc);
                                if (rc == R252_OK) rc = fiv_knapsack_bound(&dc2, n0, &c2d_cur[k0 * n0], p_x0, 0, &sc);
                                if (rc == R252_OK) p2 = fiv_intersect(p2, fiv_add(ac2, fiv_mul(dc2, sym_dd0)));
                                for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(c3c_cur[k0 * n0 + i], c3e_cur[k0 * n0 + i]);
                                if (rc == R252_OK) rc = fiv_knapsack_bound(&ac3, n0, comb_aff0, p_x0, 0, &sc);
                                if (rc == R252_OK) rc = fiv_knapsack_bound(&dc3, n0, &c3d_cur[k0 * n0], p_x0, 0, &sc);
                                if (rc == R252_OK) p3 = fiv_intersect(p3, fiv_add(ac3, fiv_mul(dc3, sym_dd0)));
                            }
                        }
                        if (rc == R252_OK) rc = fiv_knapsack_bound(&pr, n0, &R_cur[k0 * n0],  p_x0, 0, &sc);
                        if (rc == R252_OK) {
                            h0   = fiv_add(h0,   fiv_mul(pz0[k0], p0));
                            hbox = fiv_add(hbox, fiv_mul(pz0[k0], pb));
                            c1p  = fiv_add(c1p,  fiv_mul(pz0[k0], p1));
                            c2p  = fiv_add(c2p,  fiv_mul(pz0[k0], p2));
                            c3p  = fiv_add(c3p,  fiv_mul(pz0[k0], p3));
                            rp   = fiv_add(rp,   fiv_mul(pz0[k0], pr));
                        }
                    }
                } else {
                    rc = fiv_knapsack_bound(&h0, n0, V0_cur, p_x0, 0, &sc);
                    if (rc == R252_OK) rc = fiv_knapsack_bound(&hbox, n0, Vbox_cur, p_x0, 0, &sc);
                    if (rc == R252_OK && use_affine && (eff_step_mask & 1ULL)) {
                        for (int i = 0; i < n0; ++i) comb_aff0[i] = fiv_add(Vc_cur[i], Ve_cur[i]);
                        Fiv aff0, lin0 = fiv_pt(0.0);
                        rc = fiv_knapsack_bound(&aff0, n0, comb_aff0, p_x0, 0, &sc);
                        for (int i = 1; i < n0 - 1; ++i) lin0 = fiv_add(lin0, fiv_mul(Vb_cur[i], M1_x0[i]));
                        aff0 = fiv_add(aff0, lin0);
                        double ilo = ((-h0.nl) > (-aff0.nl)) ? (-h0.nl) : (-aff0.nl);
                        double ihi = (h0.hi < aff0.hi) ? h0.hi : aff0.hi;
                        if (ilo <= ihi) h0 = fiv_make(ilo, ihi);
                    }
                    if (rc == R252_OK) rc = fiv_knapsack_bound(&c1p, n0, c1_cur, p_x0, 0, &sc);
                    if (rc == R252_OK) rc = fiv_knapsack_bound(&c2p, n0, c2_cur, p_x0, 0, &sc);
                    if (rc == R252_OK) rc = fiv_knapsack_bound(&c3p, n0, c3_cur, p_x0, 0, &sc);
                    if (rc == R252_OK) rc = fiv_knapsack_bound(&rp,  n0, R_cur,  p_x0, 0, &sc);
                }
                if (rc == R252_OK && fiv_ok(h0) && fiv_ok(hbox) && fiv_ok(c1p) && fiv_ok(c2p) && fiv_ok(c3p) && fiv_ok(rp)) {
                    root_h0[a][b] = h0; root_hbox[a][b] = hbox;
                    root_c1[a][b] = c1p; root_c2[a][b] = c2p; root_c3[a][b] = c3p; root_rp[a][b] = rp;
                    root_shift[a][b] = total_exp_shift;
                    pair_done[a][b] = 1;
                } else {
                    rc = R261_NEED_MPFR_FALLBACK;
                }
            }
        }
    }

    /* Restore FPU rounding mode BEFORE calling MPFR-128 root envelope! */

    free(c1c_cur); free(c1d_cur); free(c1e_cur);
    free(c2c_cur); free(c2d_cur); free(c2e_cur);
    free(c3c_cur); free(c3d_cur); free(c3e_cur);
    free(ckc_nxt); free(ckb_nxt); free(ckd_nxt); free(cke_nxt);
    free(V0_cur); free(V0_nxt); free(V0_std);
    free(Vbox_cur); free(Vbox_nxt); free(Vbox_std);
    free(c1_cur); free(c1_nxt); free(c2_cur); free(c2_nxt);
    free(c3_cur); free(c3_nxt); free(R_cur); free(R_nxt);
    free(Vc_cur); free(Vb_cur); free(Vd_cur); free(Vs_cur); free(Ve_cur); free(Vc_nxt); free(Vb_nxt); free(Vd_nxt); free(Vs_nxt); free(Ve_nxt);
    for (int t = 0; t < T; ++t) {
        free(pi_step[t]);
        if (pi_mid) free(pi_mid[t]);
        if (dpi_box) free(dpi_box[t]);
        free_fiv_step_tensor(&st_hat[t]);
        free_fiv_step_tensor(&st_box[t]);
        free(Ksb_step[t]); free(Kr2sb_step[t]);
    }
    free(pi_step); free(pi_mid); free(dpi_box); free(st_hat); free(st_box);
    free(Ksb_step); free(Kr2sb_step);
    memcpy(uo->root_h0, root_h0, sizeof(root_h0));
    memcpy(uo->root_hbox, root_hbox, sizeof(root_hbox));
    memcpy(uo->root_c1, root_c1, sizeof(root_c1));
    memcpy(uo->root_c2, root_c2, sizeof(root_c2));
    memcpy(uo->root_c3, root_c3, sizeof(root_c3));
    memcpy(uo->root_rp, root_rp, sizeof(root_rp));
    memcpy(uo->root_shift, root_shift, sizeof(root_shift));
    memcpy(uo->pair_done, pair_done, sizeof(pair_done));
    uo->du_hi_d = du_hi_d;
    uo->hs_d_seg = hs_d_seg;
    uo->sc = sc;
    uo->tc = tc;
    return rc;
}

__attribute__((noinline))
static int fiv_verify_segment_internal(
    const R252Model1D *model, const R252RiskSpec *risk, const double *y_seq, int T,
    const int *n_cells_step, const double *pu, const double *pv,
    double s_a, double s_b, double delta_a, double delta_b, double alpha_step, int target_action, int use_affine,
    uint64_t aff_step_mask, uint32_t aff_mode_mask,
    const Miv H_a_in[R252_MAX_A][R252_MAX_A], const Miv H_b_in[R252_MAX_A][R252_MAX_A],
    mpfr_prec_t prec_root, R252DPResult *out_res
) {
    r261_ensure_f64_tables();
    if (!g_ftab.fenv_ok) return R261_NEED_MPFR_FALLBACK;

    double t0 = v_now_ms();
    memset(out_res, 0, sizeof(*out_res));
    out_res->decision = -1; out_res->target_action = target_action;
    out_res->mpfr_prec = 53; out_res->verifier_mode = 2;
    for (int i = 0; i < R252_MAX_A * R252_MAX_A; ++i) {
        out_res->H_lo[i] = -INFINITY; out_res->H_hi[i] = INFINITY;
    }

    int K = model->K, A = risk->num_actions;
    (void)K;
    if (g_aux_invalid || g_aux_enabled) {
        out_res->status = R252_ERR_INVALID_INPUT;
        return out_res->status;
    }
    if (r267_validate_1d_inputs(model, risk, y_seq, T, target_action) != R252_OK ||
        !isfinite(s_a) || !isfinite(s_b) || s_a <= 0.0 || s_a >= s_b ||
        !isfinite(delta_a) || !isfinite(delta_b) || delta_a > delta_b || !isfinite(alpha_step)) {
        out_res->status = R252_ERR_INVALID_INPUT;
        return out_res->status;
    }
    int off[R252_MAX_T], tot_cells = 0, max_n = 0;
    int rc = audit_partitions(n_cells_step, pu, pv, T, off, &tot_cells, &max_n);
    if (rc != R252_OK) { out_res->status = rc; return rc; }

    R267SegUpwardOut uo;
    memset(&uo, 0, sizeof(uo));
    int saved_rm = fegetround();
    if (fesetround(FE_UPWARD) != 0) return R261_NEED_MPFR_FALLBACK;
    __asm__ __volatile__("" ::: "memory");
    rc = fiv_verify_segment_upward_body(
        model, risk, y_seq, T, n_cells_step, pu, pv, off, max_n,
        s_a, s_b, delta_a, delta_b, alpha_step, target_action, use_affine,
        aff_step_mask, aff_mode_mask, &uo
    );
    __asm__ __volatile__("" ::: "memory");
    fesetround(saved_rm);
    long long sc = uo.sc, tc = uo.tc, exp_cnt = 0;
    double du_hi_d = uo.du_hi_d, hs_d_seg = uo.hs_d_seg;
    Fiv (*root_h0)[R252_MAX_A] = uo.root_h0;
    Fiv (*root_hbox)[R252_MAX_A] = uo.root_hbox;
    Fiv (*root_c1)[R252_MAX_A] = uo.root_c1;
    Fiv (*root_c2)[R252_MAX_A] = uo.root_c2;
    Fiv (*root_c3)[R252_MAX_A] = uo.root_c3;
    Fiv (*root_rp)[R252_MAX_A] = uo.root_rp;
    int (*root_shift)[R252_MAX_A] = uo.root_shift;
    int (*pair_done)[R252_MAX_A] = uo.pair_done;

    if (rc == R252_OK) {
        mpfr_clear_flags();
        mpfr_prec_t prec = (prec_root < 128) ? 128 : prec_root;
        Miv H_fin[R252_MAX_A][R252_MAX_A];
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) {
            miv_init(&H_fin[a][b], prec);
            if (a == b) {
                miv_set_pt_d(&H_fin[a][b], 0.0);
                out_res->H_lo[a * R252_MAX_A + b] = 0.0;
                out_res->H_hi[a * R252_MAX_A + b] = 0.0;
            }
        }
        mpfr_t du_mp; mpfr_init2(du_mp, prec); mpfr_set_d(du_mp, du_hi_d, MPFR_RNDU);

        for (int a = 0; a < A; ++a) {
            for (int b = 0; b < A; ++b) {
                if (!pair_done[a][b]) continue;
                Miv mh0, mhbox, mc1, mc2, mc3, mrp, H_raw;
                miv_init(&mh0, prec); miv_init(&mhbox, prec); miv_init(&mc1, prec);
                miv_init(&mc2, prec); miv_init(&mc3, prec); miv_init(&mrp, prec); miv_init(&H_raw, prec);
                fiv_to_miv_scaled(&mh0,   root_h0[a][b],   root_shift[a][b]);
                fiv_to_miv_scaled(&mhbox, root_hbox[a][b], root_shift[a][b]);
                fiv_to_miv_scaled(&mc1,   root_c1[a][b],   root_shift[a][b]);
                fiv_to_miv_scaled(&mc2,   root_c2[a][b],   root_shift[a][b]);
                fiv_to_miv_scaled(&mc3,   root_c3[a][b],   root_shift[a][b]);
                fiv_to_miv_scaled(&mrp,   root_rp[a][b],   root_shift[a][b]);

                const int M_SUB = 32, HALF_SUB = 16;
                mpfr_set_inf(H_raw.lo, 1); mpfr_set_inf(H_raw.hi, -1);
                for (int sk = 0; sk < M_SUB; ++sk) {
                    int kl = sk - HALF_SUB, kh = kl + 1;
                    Miv tk, t2k, t3k, c1t, c2t, c3t, Fk, ba, exu, Hk;
                    miv_init(&tk, prec); miv_init(&t2k, prec); miv_init(&t3k, prec);
                    miv_init(&c1t, prec); miv_init(&c2t, prec); miv_init(&c3t, prec);
                    miv_init(&Fk, prec); miv_init(&ba, prec); miv_init(&exu, prec); miv_init(&Hk, prec);
                    mpfr_mul_si(tk.lo, du_mp, kl, MPFR_RNDD); mpfr_div_si(tk.lo, tk.lo, HALF_SUB, MPFR_RNDD);
                    mpfr_mul_si(tk.hi, du_mp, kh, MPFR_RNDU); mpfr_div_si(tk.hi, tk.hi, HALF_SUB, MPFR_RNDU);
                    if (kl == 0) mpfr_set_zero(tk.lo, 1);
                    if (kh == 0) mpfr_set_zero(tk.hi, 1);
                    miv_sqr(&t2k, &tk); miv_pow3(&t3k, &tk, prec);
                    miv_mul(&c1t, &mc1, &tk); miv_mul(&c2t, &mc2, &t2k); miv_mul(&c3t, &mc3, &t3k);
                    miv_add(&Fk, &mh0, &c1t); miv_add(&Fk, &Fk, &c2t); miv_add(&Fk, &Fk, &c3t); miv_add(&Fk, &Fk, &mrp);
                    { Miv t_iv, al_iv, ntal; miv_init(&t_iv, prec); miv_init(&al_iv, prec); miv_init(&ntal, prec);
                      miv_set_pt_d(&t_iv, (double)T); miv_set_pt_d(&al_iv, -alpha_step); miv_mul(&ntal, &t_iv, &al_iv);
                      miv_mul(&ba, &tk, &ntal); miv_clear(&t_iv); miv_clear(&al_iv); miv_clear(&ntal); }
                    miv_exp(&exu, &ba, &exp_cnt); miv_mul(&Hk, &exu, &Fk);
                    mpfr_min(H_raw.lo, H_raw.lo, Hk.lo, MPFR_RNDD); mpfr_max(H_raw.hi, H_raw.hi, Hk.hi, MPFR_RNDU);
                    miv_clear(&tk); miv_clear(&t2k); miv_clear(&t3k); miv_clear(&c1t); miv_clear(&c2t);
                    miv_clear(&c3t); miv_clear(&Fk); miv_clear(&ba); miv_clear(&exu); miv_clear(&Hk);
                }
                mpfr_t rl, rh; mpfr_inits2(prec, rl, rh, (mpfr_ptr)0);
                mpfr_max(rl, H_raw.lo, mhbox.lo, MPFR_RNDD); mpfr_min(rh, H_raw.hi, mhbox.hi, MPFR_RNDU);
                if (mpfr_cmp(rl, rh) <= 0) { mpfr_set(H_raw.lo, rl, MPFR_RNDD); mpfr_set(H_raw.hi, rh, MPFR_RNDU); }
                mpfr_clears(rl, rh, (mpfr_ptr)0);

                mpfr_l3_r3_envelope(&H_fin[a][b], &H_raw, &H_a_in[a][b], &H_b_in[a][b], &mh0, &mc2, &mc3, &mrp,
                                    s_a, s_b, hs_d_seg, T, alpha_step, prec, &exp_cnt);
                miv_neg(&H_fin[b][a], &H_fin[a][b]);
                out_res->H_lo[a * R252_MAX_A + b] = mpfr_get_d(H_fin[a][b].lo, MPFR_RNDD);
                out_res->H_hi[a * R252_MAX_A + b] = mpfr_get_d(H_fin[a][b].hi, MPFR_RNDU);
                out_res->H_lo[b * R252_MAX_A + a] = mpfr_get_d(H_fin[b][a].lo, MPFR_RNDD);
                out_res->H_hi[b * R252_MAX_A + a] = mpfr_get_d(H_fin[b][a].hi, MPFR_RNDU);
                out_res->H_raw_lo[a * R252_MAX_A + b] = mpfr_get_d(H_raw.lo, MPFR_RNDD);
                out_res->H_raw_hi[a * R252_MAX_A + b] = mpfr_get_d(H_raw.hi, MPFR_RNDU);
                out_res->DH_lo[a * R252_MAX_A + b] = mpfr_get_d(mh0.lo, MPFR_RNDD);
                out_res->DH_hi[a * R252_MAX_A + b] = mpfr_get_d(mh0.hi, MPFR_RNDU);
                out_res->c1_lo[a * R252_MAX_A + b] = mpfr_get_d(mc1.lo, MPFR_RNDD);
                out_res->c1_hi[a * R252_MAX_A + b] = mpfr_get_d(mc1.hi, MPFR_RNDU);
                out_res->c2_lo[a * R252_MAX_A + b] = mpfr_get_d(mc2.lo, MPFR_RNDD);
                out_res->c2_hi[a * R252_MAX_A + b] = mpfr_get_d(mc2.hi, MPFR_RNDU);
                out_res->c3_lo[a * R252_MAX_A + b] = mpfr_get_d(mc3.lo, MPFR_RNDD);
                out_res->c3_hi[a * R252_MAX_A + b] = mpfr_get_d(mc3.hi, MPFR_RNDU);
                out_res->R_lo[a * R252_MAX_A + b] = mpfr_get_d(mrp.lo, MPFR_RNDD);
                out_res->R_hi[a * R252_MAX_A + b] = mpfr_get_d(mrp.hi, MPFR_RNDU);
                miv_clear(&mh0); miv_clear(&mhbox); miv_clear(&mc1);
                miv_clear(&mc2); miv_clear(&mc3); miv_clear(&mrp); miv_clear(&H_raw);
            }
        }
        mpfr_clear(du_mp);

        if (mpfr_nanflag_p()) { rc = R261_NEED_MPFR_FALLBACK; }
        else if (target_action >= 0) {
            int ok = 1, provably_false = 0;
            for (int b = 0; b < A; ++b) {
                if (b == target_action) continue;
                if (!(mpfr_sgn(H_fin[target_action][b].lo) > 0)) ok = 0;
                if (mpfr_sgn(H_fin[target_action][b].hi) < 0) provably_false = 1;
            }
            if (ok) { out_res->certified = 1; out_res->decision = target_action; }
            else if (provably_false) { out_res->certified = 0; out_res->decision = -1; }
            else { rc = R261_NEED_MPFR_FALLBACK; }
        } else {
            int dec = -1, cert = 0;
            for (int a = 0; a < A; ++a) {
                int ok = 1;
                for (int b = 0; b < A; ++b) if (b != a && !(mpfr_sgn(H_fin[a][b].lo) > 0)) ok = 0;
                if (ok) { if (dec == -1) { dec = a; cert = 1; } else { cert = 0; dec = -1; break; } }
            }
            if (cert) { out_res->certified = 1; out_res->decision = dec; }
            else { rc = R261_NEED_MPFR_FALLBACK; }
        }
        for (int a = 0; a < A; ++a) for (int b = 0; b < A; ++b) miv_clear(&H_fin[a][b]);
    }



    out_res->status = rc;
    out_res->simplex_checks = sc;
    out_res->tail_checks = tc;
    out_res->exp_calls = exp_cnt;
    out_res->wall_ms = v_now_ms() - t0;
    return rc;
}

#endif /* R261_F64_DIRECTED_H */
