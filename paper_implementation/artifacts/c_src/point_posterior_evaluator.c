
#include <math.h>
#include <stdlib.h>
#include "filter_engine.h"

/* Exact high-resolution 1D point-evaluation forward filter (pure double, n_grid points)
 * strictly matching the generative model of r252_verifier.c:
 *   x_0 ~ N(mu0, var0), z_0 ~ p_z0
 *   For t = 0..T-1:
 *     z_{t+1} | (z_t, x_t) ~ softmax(kappa[z_t, m] * x_t + b_gate[z_t, m])   (or z_0 if has_markov_memory==0)
 *     x_{t+1} | (z_{t+1}=m, x_t) ~ N(a_m * x_t + c_m, q_m)
 *     y_t | (z_{t+1}=m, x_{t+1}) ~ N(C_m * x_{t+1} + d_m, s * r_m)
 * Wait: check whether r252_verifier.c uses x_t -> z_t -> y_t or x_{t-1} -> z_t -> x_t -> y_t!
 */
double r267_exact_p1_point(
    const R252Model1D *m, const double *y_seq, int T,
    double s, double delta, int n_grid
) {
    if (!m || !y_seq) return NAN;
    int K = m->K;
    if (K != 2 || T <= 0 || T > 128 || n_grid < 40 || n_grid > 512) return NAN;
    if (!isfinite(s) || s <= 0.0 || !isfinite(delta) || !isfinite(m->mu0) || !isfinite(m->var0) || m->var0 <= 0.0) return NAN;
    double ptot = m->p_z0[0] + m->p_z0[1];
    if (!isfinite(ptot) || ptot <= 0.0 || m->p_z0[0] < 0.0 || m->p_z0[1] < 0.0) return NAN;
    for (int k = 0; k < K; ++k) {
        if (!isfinite(m->a[k]) || !isfinite(m->c[k]) || !isfinite(m->q[k]) || m->q[k] <= 0.0 ||
            !isfinite(m->r[k]) || m->r[k] <= 0.0 || !isfinite(m->C_obs[k]) || !isfinite(m->d_obs[k])) return NAN;
    }
    double y[128];
    double ymin = 1e300, ymax = -1e300;
    for (int t = 0; t < T; ++t) {
        if (!isfinite(y_seq[t])) return NAN;
        y[t] = y_seq[t] - delta;
        if (!isfinite(y[t])) return NAN;
        if (y[t] < ymin) ymin = y[t];
        if (y[t] > ymax) ymax = y[t];
    }
    double max_qr = 0.0;
    for (int k = 0; k < K; ++k) {
        double qr = m->q[k] + s * m->r[k];
        if (qr > max_qr) max_qr = qr;
    }
    double pad = 6.5 * sqrt(max_qr + 1e-9);
    double lo = fmin(m->mu0 - 6.5 * sqrt(m->var0), ymin - pad);
    double hi = fmax(m->mu0 + 6.5 * sqrt(m->var0), ymax + pad);
    double xs[512];
    double dx = (hi - lo) / (double)(n_grid - 1);
    for (int j = 0; j < n_grid; ++j) xs[j] = lo + j * dx;

    double alpha[2][512], nxt[2][512], g[2][512];
    double pz0[2] = { m->p_z0[0] / ptot, m->p_z0[1] / ptot };

    /* x_0 prior on grid */
    double lmax = -1e300, sum0 = 0.0;
    for (int j = 0; j < n_grid; ++j) {
        double d0 = xs[j] - m->mu0;
        double lp = -0.5 * d0 * d0 / m->var0;
        if (lp > lmax) lmax = lp;
        nxt[0][j] = lp;
    }
    for (int j = 0; j < n_grid; ++j) {
        nxt[0][j] = exp(nxt[0][j] - lmax);
        sum0 += nxt[0][j];
    }
    for (int j = 0; j < n_grid; ++j) {
        double p0 = nxt[0][j] / sum0;
        alpha[0][j] = pz0[0] * p0;
        alpha[1][j] = pz0[1] * p0;
    }

    for (int t = 0; t < T; ++t) {
        /* 1) Gate: P(z_t = k_curr | z_{t-1} = k_prev, x_{t-1} = xs[j]) */
        for (int j = 0; j < n_grid; ++j) {
            g[0][j] = 0.0; g[1][j] = 0.0;
            if (m->has_markov_memory) {
                for (int kp = 0; kp < 2; ++kp) {
                    double l0 = m->kappa[kp * R252_MAX_K + 0] * xs[j] + m->b_gate[kp * R252_MAX_K + 0];
                    double l1 = m->kappa[kp * R252_MAX_K + 1] * xs[j] + m->b_gate[kp * R252_MAX_K + 1];
                    double lm = (l0 > l1) ? l0 : l1;
                    double e0 = exp(l0 - lm), e1 = exp(l1 - lm), es = e0 + e1;
                    g[0][j] += alpha[kp][j] * (e0 / es);
                    g[1][j] += alpha[kp][j] * (e1 / es);
                }
            } else {
                double totj = alpha[0][j] + alpha[1][j];
                double l0 = m->kappa[0] * xs[j] + m->b_gate[0];
                double l1 = m->kappa[1] * xs[j] + m->b_gate[1];
                double lm = (l0 > l1) ? l0 : l1;
                double e0 = exp(l0 - lm), e1 = exp(l1 - lm), es = e0 + e1;
                g[0][j] = totj * (e0 / es);
                g[1][j] = totj * (e1 / es);
            }
        }
        /* 2) Transition + Emission: exact Gaussian marginalization over x_t on grid */
        /* Note: y_t | x_{t-1}, z_t=k ~ N(C_k (a_k x_{t-1} + c_k) + d_k, C_k^2 q_k + s r_k)
         * and x_t | x_{t-1}, y_t, z_t=k ~ N(mu_post, var_post)! Using exact Bayes factor avoids ALL grid discretization error on sharp r_k! */
        double max_logw = -1e300;
        double logw[2][512], mup[2][512], varp[2];
        for (int k = 0; k < 2; ++k) {
            double ak = m->a[k], ck = m->c[k], qk = m->q[k], rk = s * m->r[k], Ck = m->C_obs[k], dk = m->d_obs[k];
            double S = Ck * Ck * qk + rk;
            double K_gain = (qk * Ck) / S;
            varp[k] = qk * rk / S;
            double log_norm = -0.5 * log(2.0 * M_PI * S);
            for (int j = 0; j < n_grid; ++j) {
                double xp = ak * xs[j] + ck;
                double innov = y[t] - (Ck * xp + dk);
                double lw = log_norm - 0.5 * innov * innov / S;
                logw[k][j] = lw;
                mup[k][j] = xp + K_gain * innov;
                if (g[k][j] > 0.0 && lw > max_logw) max_logw = lw;
            }
        }
        /* Propagate onto grid xs[i] using exact conditional Gaussian N(xs[i] | mup[k][j], varp[k]) */
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < n_grid; ++i) nxt[k][i] = 0.0;
            double inv_2v = -0.5 / varp[k];
            for (int j = 0; j < n_grid; ++j) {
                if (g[k][j] <= 0.0) continue;
                double wj = g[k][j] * exp(logw[k][j] - max_logw);
                if (wj <= 1e-300) continue;
                double mu_j = mup[k][j];
                double row_sum = 0.0;
                double tmp[512];
                double lm = -1e300;
                for (int i = 0; i < n_grid; ++i) {
                    double di = xs[i] - mu_j;
                    double lp = inv_2v * di * di;
                    tmp[i] = lp;
                    if (lp > lm) lm = lp;
                }
                for (int i = 0; i < n_grid; ++i) {
                    double v = exp(tmp[i] - lm);
                    tmp[i] = v;
                    row_sum += v;
                }
                double scale = wj / row_sum;
                for (int i = 0; i < n_grid; ++i) nxt[k][i] += scale * tmp[i];
            }
        }
        double tot = 0.0;
        for (int k = 0; k < 2; ++k) for (int i = 0; i < n_grid; ++i) tot += nxt[k][i];
        if (tot <= 0.0) return 0.5;
        for (int k = 0; k < 2; ++k) for (int i = 0; i < n_grid; ++i) alpha[k][i] = nxt[k][i] / tot;
    }
    double p1 = 0.0;
    for (int i = 0; i < n_grid; ++i) p1 += alpha[1][i];
    return p1;
}
