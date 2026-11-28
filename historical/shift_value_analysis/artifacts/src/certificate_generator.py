#!/usr/bin/env python3
"""
AdaCert-R252: Selective-Precision & Cross-Segment Reuse Certifier + Baselines
=============================================================================
Built directly as a strict superset of `AdaCert-R251` (`r251_adaptive_certifier.py`), adding:
1) Fixed multiplicative Lagrange basis L3-R3 in `bound_l3_r3_f64_with_alpha` (`Lm = bm * Fa`).
2) Route 1 (Backward Dual Error-Budget Allocation):
   - Extracts per-step (`step_wrap_excess[t]`) and per-mode (`step_mode_wrap_excess[t][m]`)
     backward-propagated wrapping excess from `r252_f64_dp_solve`.
   - Allocates `aff_step_mask` and `aff_mode_mask` so segments requiring affine tracking first execute
     1st-order affine updates only on bottleneck steps/modes (`SelectiveAff`), escalating to `FullAff`
     only if needed.
3) Route 2 (Cross-Segment Sigma-Invariant & Shared Boundary Endpoint Reuse):
   - Reuses t=0 slabs, 28-step MPFR softmax bisections, and shared internal boundary point DP solves
     across all segments in `libr252_verifier.so` (`enable_cross_seg_reuse=True`), with calibrated
     verification budget estimation `_est_closed_verify_ms()`.
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import legacy_verifier_api as api
from legacy_verifier_api import (
    Model1D,
    R252_DP_AFFINE_CELL,
    R252_DP_ALL,
    R252_DP_CONVEX_SOFTMAX,
    R252_DP_SIGNED_SENS,
    R252_VER_PROVEN_KNOT_Q,
    R252_VER_PURE_MPFR,
    RiskSpec,
    SegmentSpec,
    WitnessSpec,
    build_uniform_partitions,
    f64_dp_box,
    f64_dp_solve,
    f64_dp_taylor_param,
    gaussian_moment_ranges,
    verify_constant_certificate,
    verify_point_dp,
    verify_witness_certificate,
)


def _check_mat_decision_f64(H_lo: Sequence[Sequence[float]], A: int, target: Optional[int] = None) -> int:
    if target is not None and target >= 0:
        for b in range(A):
            if b != target and not (H_lo[target][b] > 0.0):
                return -1
        return target
    dec = -1
    for a in range(A):
        ok = True
        for b in range(A):
            if b != a and not (H_lo[a][b] > 0.0):
                ok = False
                break
        if ok:
            if dec == -1:
                dec = a
            else:
                return -1
    return dec


def _midpoint_leader_f64(H_lo: Sequence[Sequence[float]], H_hi: Sequence[Sequence[float]], A: int) -> Tuple[int, float]:
    best_a = -1
    best_margin = -1e300
    for a in range(A):
        mn = min((0.5 * (H_lo[a][b] + H_hi[a][b]) for b in range(A) if b != a), default=0.0)
        if mn > best_margin:
            best_margin = mn
            best_a = a
    return best_a, best_margin


def _estimate_alpha_from_endpoints(
    T: int, A: int,
    Ha: Optional[Dict[str, Any]], Hb: Optional[Dict[str, Any]],
    sa: float, sb: float, confirmed_dec: Optional[int] = None,
) -> float:
    if Ha is not None and Hb is not None and sa < sb:
        ua = 1.0 / (2.0 * sb)
        ub = 1.0 / (2.0 * sa)
        if ub > ua:
            ma_lo, ma_hi = Ha["H_lo"], Ha["H_hi"]
            mb_lo, mb_hi = Hb["H_lo"], Hb["H_hi"]
            if confirmed_dec is not None and confirmed_dec >= 0:
                a_ref = confirmed_dec
            else:
                a_ref = max(
                    range(A),
                    key=lambda a: min((0.5 * (ma_lo[a][b] + ma_hi[a][b]) for b in range(A) if b != a), default=0.0),
                )
            b_opp = min(
                (b for b in range(A) if b != a_ref),
                key=lambda b: abs(0.5 * (ma_lo[a_ref][b] + ma_hi[a_ref][b])),
            )
            ha = 0.5 * (ma_lo[a_ref][b_opp] + ma_hi[a_ref][b_opp])
            hb = 0.5 * (mb_lo[a_ref][b_opp] + mb_hi[a_ref][b_opp])
            if abs(ha) > 1e-300 and abs(hb) > 1e-300 and (ha * hb > 0.0):
                ratio = abs(hb) / abs(ha)
                if ratio > 0.0:
                    est = math.log(ratio) / (T * (ub - ua))
                    if math.isfinite(est):
                        return max(0.0, min(4.0, est))
    return 0.5


def bound_l3_r3_f64_with_alpha(
    sa: float, sb: float, T: int, alpha_step: float,
    ha_lo: float, ha_hi: float, hb_lo: float, hb_hi: float,
    tp: Dict[str, Any], a: int, b: int, n_subpieces: int = 32,
) -> Tuple[float, float, int]:
    """
    Conservative f64 mirror of L3-R3 ∩ ConvexSecant2 in `r252_verifier.c`,
    with the fixed multiplicative Lagrange basis evaluation (`Lm = bm * Fa`, `L0 = b0 * h0`, `Lp = bp * Fb`).
    """
    ua = 1.0 / (2.0 * sb)
    ub = 1.0 / (2.0 * sa)
    hs = 1.0 / (ua + ub)
    if not (sa <= hs <= sb):
        hs = 0.5 * (sa + sb)
    uh = 1.0 / (2.0 * hs)
    ta = ua - uh
    tb = ub - uh
    H_raw_lo = float(tp["H_raw_lo"][a][b])
    H_raw_hi = float(tp["H_raw_hi"][a][b])
    h0_l = float(tp["DH_lo"][a][b]); h0_h = float(tp["DH_hi"][a][b])
    c2_l = float(tp["c2_lo"][a][b]); c2_h = float(tp["c2_hi"][a][b])
    c3_l = float(tp["c3_lo"][a][b]); c3_h = float(tp["c3_hi"][a][b])
    R_l = float(tp["R_lo"][a][b]); R_h = float(tp["R_hi"][a][b])

    if not (ta < 0.0 < tb):
        sg = 1 if H_raw_lo > 0.0 else (-1 if H_raw_hi < 0.0 else 0)
        return H_raw_lo, H_raw_hi, sg

    def iv_mul(xl, xh, yl, yh):
        ps = (xl * yl, xl * yh, xh * yl, xh * yh)
        return min(ps), max(ps)

    tal = float(T) * alpha_step
    pa = tal * ta; pb = tal * tb
    ea = math.exp(max(-700.0, min(700.0, pa)))
    eb = math.exp(max(-700.0, min(700.0, pb)))
    Fa0_l, Fa0_h = iv_mul(ea * (1.0 - 1e-13), ea * (1.0 + 1e-13), hb_lo, hb_hi)
    Fb0_l, Fb0_h = iv_mul(eb * (1.0 - 1e-13), eb * (1.0 + 1e-13), ha_lo, ha_hi)

    c3_mid = 0.5 * (c3_l + c3_h)
    dc3 = max(c3_h - c3_mid, c3_mid - c3_l)
    r_max = max(abs(R_l), abs(R_h))
    ta3 = ta * ta * ta; tb3 = tb * tb * tb
    tau_ep = max(abs(ta), abs(tb))
    if c3_mid != 0.0 or dc3 > 0.0:
        Fa_l = Fa0_l - max(c3_mid * ta3, c3_mid * ta3) - abs(c3_mid * ta3) * 1e-13
        Fa_h = Fa0_h - min(c3_mid * ta3, c3_mid * ta3) + abs(c3_mid * ta3) * 1e-13
        Fb_l = Fb0_l - max(c3_mid * tb3, c3_mid * tb3) - abs(c3_mid * tb3) * 1e-13
        Fb_h = Fb0_h - min(c3_mid * tb3, c3_mid * tb3) + abs(c3_mid * tb3) * 1e-13
        r_ep = dc3 * (tau_ep ** 3) + r_max
    else:
        Fa_l, Fa_h = Fa0_l, Fa0_h
        Fb_l, Fb_h = Fb0_l, Fb0_h
        r_ep = r_max

    dm0 = ta * tb
    dma = ta * (ta - tb)
    dmb = tb * (tb - ta)
    if not (dma > 0.0 and dm0 < 0.0 and dmb > 0.0):
        sg = 1 if H_raw_lo > 0.0 else (-1 if H_raw_hi < 0.0 else 0)
        return H_raw_lo, H_raw_hi, sg

    sum_t = ta + tb
    pm_c2 = 1.0 / dma; pm_c1 = -tb / dma
    p0_c2 = 1.0 / dm0; p0_c1 = -sum_t / dm0
    pp_c2 = 1.0 / dmb; pp_c1 = -ta / dmb

    def eval_p2(c2v, c1v, c0l, c0h, t0, t1):
        t2_vals = [t0 * t0, t1 * t1]
        t2l = 0.0 if (t0 <= 0.0 <= t1) else min(t2_vals)
        t2h = max(t2_vals)
        p2l, p2h = iv_mul(c2v, c2v, t2l, t2h)
        p1l, p1h = iv_mul(c1v, c1v, t0, t1)
        return p2l + p1l + c0l, p2h + p1h + c0h

    g3_crit = 1.0 / math.sqrt(3.0)
    g3_min = -2.0 / (3.0 * math.sqrt(3.0))

    def sec_piece(tk0, tk1, te, Fe_l, Fe_h):
        r0 = tk0 / te; r1 = tk1 / te
        th_l = max(0.0, min(1.0, min(r0, r1)))
        th_h = max(0.0, min(1.0, max(r0, r1)))
        la_l = (1.0 - th_l) * h0_l + th_l * Fe_l
        la_h = (1.0 - th_l) * h0_h + th_l * Fe_h
        lb_l = (1.0 - th_h) * h0_l + th_h * Fe_l
        lb_h = (1.0 - th_h) * h0_h + th_h * Fe_h
        lin_l = min(la_l, lb_l); lin_h = max(la_h, lb_h)

        g2a = max(-0.25, min(0.0, th_l * (th_l - 1.0)))
        g2b = max(-0.25, min(0.0, th_h * (th_h - 1.0)))
        g2l = -0.25 if (th_l <= 0.5 <= th_h) else min(g2a, g2b)
        g2h = min(0.0, max(g2a, g2b))
        te2 = te * te
        s2l, s2h = iv_mul(c2_l, c2_h, te2 * g2l, te2 * g2h)

        g3a = max(g3_min, min(0.0, th_l * (th_l * th_l - 1.0)))
        g3b = max(g3_min, min(0.0, th_h * (th_h * th_h - 1.0)))
        g3l = g3_min if (th_l <= g3_crit <= th_h) else min(g3a, g3b)
        g3h = min(0.0, max(g3a, g3b))
        te3 = te * te * te
        s3l, s3h = iv_mul(c3_l, c3_h, te3 * g3l, te3 * g3h)

        thRl, thRh = iv_mul(th_l, th_h, R_l, R_h)
        return (lin_l + s2l + s3l + R_l - thRh, lin_h + s2h + s3h + R_h - thRl)

    M_left = max(4, n_subpieces // 2)
    M_right = max(4, n_subpieces - M_left)
    g_lo = 1e300; g_hi = -1e300
    for side in range(2):
        te = ta if side == 0 else tb
        M_side = M_left if side == 0 else M_right
        Fe0_l, Fe0_h = (Fa0_l, Fa0_h) if side == 0 else (Fb0_l, Fb0_h)
        for j in range(M_side):
            r0 = float(j) / M_side; r1 = float(j + 1) / M_side
            x0 = te * r0; x1 = te * r1
            t0 = min(x0, x1); t1 = max(x0, x1)
            bm_l, bm_h = eval_p2(pm_c2, pm_c1, 0.0, 0.0, t0, t1)
            b0_l, b0_h = eval_p2(p0_c2, p0_c1, 1.0, 1.0, t0, t1)
            bp_l, bp_h = eval_p2(pp_c2, pp_c1, 0.0, 0.0, t0, t1)
            Lm_l, Lm_h = iv_mul(bm_l, bm_h, Fa_l, Fa_h)
            L0_l, L0_h = iv_mul(b0_l, b0_h, h0_l, h0_h)
            Lp_l, Lp_h = iv_mul(bp_l, bp_h, Fb_l, Fb_h)
            t3_vals = (t0 ** 3, t1 ** 3)
            t3_l = min(t3_vals); t3_h = max(t3_vals)
            c3t_l, c3t_h = iv_mul(c3_mid, c3_mid, t3_l, t3_h)
            err_mag = (max(abs(bm_l), abs(bm_h)) + max(abs(b0_l), abs(b0_h)) + max(abs(bp_l), abs(bp_h))) * r_ep + dc3 * max(abs(t3_l), abs(t3_h)) + r_max
            Fl_l = Lm_l + L0_l + Lp_l + c3t_l - err_mag
            Fl_h = Lm_h + L0_h + Lp_h + c3t_h + err_mag

            Sc_l, Sc_h = sec_piece(x0, x1, te, Fe0_l, Fe0_h)
            Fl_l = max(Fl_l, Sc_l); Fl_h = min(Fl_h, Sc_h)
            if Fl_l > Fl_h:
                Fl_l, Fl_h = Sc_l, Sc_h
            u_a, u_b = iv_mul(-tal, -tal, t0, t1)
            e0 = math.exp(max(-700.0, min(700.0, u_a)))
            e1 = math.exp(max(-700.0, min(700.0, u_b)))
            hl, hh = iv_mul(e0 * (1.0 - 1e-13), e1 * (1.0 + 1e-13), Fl_l, Fl_h)
            g_lo = min(g_lo, hl); g_hi = max(g_hi, hh)

    fin_lo = max(H_raw_lo, g_lo)
    fin_hi = min(H_raw_hi, g_hi)
    if fin_lo > fin_hi:
        fin_lo, fin_hi = H_raw_lo, H_raw_hi
    sg = 1 if fin_lo > 0.0 else (-1 if fin_hi < 0.0 else 0)
    return fin_lo, fin_hi, sg


def refine_uniform_partitions(pu: List[List[float]], pv: List[List[float]], splits: int = 8) -> Tuple[List[List[float]], List[List[float]]]:
    new_pu, new_pv = [], []
    for t in range(len(pu)):
        n_c = len(pu[t])
        n_int = n_c - 2
        step = max(1, n_int // max(1, splits))
        targets = set(range(1, n_c - 1, step)[:splits])
        ru, rv = [], []
        for j in range(n_c):
            if j in targets and math.isfinite(pu[t][j]) and math.isfinite(pv[t][j]):
                mid = 0.5 * (pu[t][j] + pv[t][j])
                if pu[t][j] < mid < pv[t][j]:
                    ru.extend([pu[t][j], mid])
                    rv.extend([mid, pv[t][j]])
                    continue
            ru.append(pu[t][j]); rv.append(pv[t][j])
        new_pu.append(ru); new_pv.append(rv)
    return new_pu, new_pv


def refine_step_selective_partitions(
    pu: List[List[float]],
    pv: List[List[float]],
    cell_contrib_list: List[List[List[float]]],
    step_contrib_list: Optional[List[List[float]]] = None,
    top_k_steps: int = 4,
    splits_per_selected_step: int = 8,
    max_n_step: int = 160,
    min_rel_step_share: float = 0.25,
) -> Tuple[List[List[float]], List[List[float]], bool]:
    T = len(pu)
    comb_step = [0.0] * T
    comb_cell = [[0.0] * len(pu[t]) for t in range(T)]
    for cc in cell_contrib_list:
        for t in range(T):
            for j in range(len(pu[t])):
                if j < len(cc[t]) and cc[t][j] > comb_cell[t][j]:
                    comb_cell[t][j] = cc[t][j]
    if step_contrib_list:
        for sc in step_contrib_list:
            for t in range(T):
                if sc[t] > comb_step[t]:
                    comb_step[t] = sc[t]
    else:
        for t in range(T):
            comb_step[t] = sum(comb_cell[t][1:-1])

    max_sc = max(comb_step) if comb_step else 0.0
    ranked_steps = sorted(
        [t for t in range(T) if (len(pu[t]) - 2) < max_n_step and comb_step[t] > 0.0],
        key=lambda t: comb_step[t],
        reverse=True,
    )
    if not ranked_steps:
        return [list(r) for r in pu], [list(r) for r in pv], False

    chosen: List[int] = []
    for t in ranked_steps:
        if not chosen:
            chosen.append(t)
        elif len(chosen) < top_k_steps and (max_sc <= 0.0 or comb_step[t] >= min_rel_step_share * max_sc):
            chosen.append(t)
    chosen_set = set(chosen)
    changed = False
    new_pu, new_pv = [], []
    for t in range(T):
        if t not in chosen_set:
            new_pu.append(list(pu[t])); new_pv.append(list(pv[t]))
            continue
        cur_int = len(pu[t]) - 2
        room = max(0, max_n_step - cur_int)
        rel_k = splits_per_selected_step if max_sc <= 0.0 else max(3, int(round(splits_per_selected_step * (comb_step[t] / max_sc))))
        k_add = min(rel_k, room)
        if k_add <= 0:
            new_pu.append(list(pu[t])); new_pv.append(list(pv[t]))
            continue
        cand = [
            j for j in range(1, len(pu[t]) - 1)
            if math.isfinite(pu[t][j]) and math.isfinite(pv[t][j]) and (pv[t][j] - pu[t][j]) > 1e-12
        ]
        cand.sort(key=lambda j: comb_cell[t][j], reverse=True)
        sel = set(cand[:k_add])
        ru, rv = [], []
        for j in range(len(pu[t])):
            if j in sel:
                mid = 0.5 * (pu[t][j] + pv[t][j])
                if pu[t][j] < mid < pv[t][j]:
                    ru.extend([pu[t][j], mid])
                    rv.extend([mid, pv[t][j]])
                    changed = True
                    continue
            ru.append(pu[t][j]); rv.append(pv[t][j])
        new_pu.append(ru); new_pv.append(rv)
    return new_pu, new_pv, changed


def allocate_r253_sufficient_masks(
    T: int,
    K: int,
    H_min_lo: float,
    step_wrap_excess: Sequence[float],
    step_mode_wrap_excess: Optional[Sequence[Sequence[float]]],
    gamma_safe: float = 0.25,
    min_active_steps: int = 2,
) -> Tuple[bool, int, int, Dict[str, Any]]:
    """
    R253 Theorem 1 (Forward-Mass Perturbation Sufficient Condition for Selective Precision):
    Given M_hist-weighted backward wrapping excess E_step(t) and full-affine margin H_min_lo > 0,
    any dropped step subset S_drop with sum_{t in S_drop} E_step(t) <= gamma_safe * H_min_lo
    cannot reverse the sign of the root risk difference under linear positive-operator contraction.
    """
    all_s = (1 << T) - 1
    all_m = (1 << K) - 1
    tot_excess = sum(max(0.0, float(x)) for x in step_wrap_excess)
    k_floor = min(T, max(min_active_steps, (T + 1) // 2))
    pinned = set(range(min(3, T)))

    if tot_excess <= 1e-24:
        sm = 0
        for t in range(min(T, k_floor)):
            sm |= (1 << t)
        return True, int(sm), int(all_m), {
            "sufficient_satisfied": (H_min_lo > 0.0),
            "E_dropped": 0.0,
            "budget_E": max(0.0, float(gamma_safe) * max(0.0, float(H_min_lo))),
            "H_min_lo_est": float(H_min_lo),
        }

    # Exact Theorem 1 safe perturbation budget when H_min_lo > 0; conservative fallback when margin <= 0
    budget_E = max(0.0, float(gamma_safe) * float(H_min_lo)) if H_min_lo > 0.0 else 0.05 * tot_excess
    order = sorted((t for t in range(T) if t not in pinned), key=lambda t: max(0.0, float(step_wrap_excess[t])))
    active_steps = set(range(T))
    acc_off = 0.0
    for t in order:
        if len(active_steps) <= k_floor:
            break
        ex_t = max(0.0, float(step_wrap_excess[t]))
        if acc_off + ex_t <= budget_E:
            active_steps.remove(t)
            acc_off += ex_t
        else:
            break

    # Mode-level sufficient drop on active steps using residual slack (budget_E - acc_off)
    step_mask = 0
    for t in active_steps:
        step_mask |= (1 << t)

    mode_mask = all_m
    acc_m_off = 0.0
    if K >= 3 and step_mode_wrap_excess is not None:
        act_list = sorted(active_steps)
        mode_ex = [sum(max(0.0, float(step_mode_wrap_excess[t][m])) for t in act_list) for m in range(K)]
        tot_m_ex = sum(mode_ex)
        rem_slack = max(0.0, budget_E - acc_off)
        m_order = sorted(range(K), key=lambda m: mode_ex[m])
        active_modes = set(range(K))
        for m in m_order:
            if len(active_modes) <= max(2, K - 1):
                break
            if mode_ex[m] <= max(rem_slack - acc_m_off, 0.04 * tot_m_ex):
                active_modes.remove(m)
                acc_m_off += mode_ex[m]
            else:
                break
        mode_mask = 0
        for m in active_modes:
            mode_mask |= (1 << m)

    suff_ok = (H_min_lo > 0.0) and ((acc_off + acc_m_off) <= gamma_safe * float(H_min_lo) + 1e-18)
    meta = {
        "sufficient_satisfied": bool(suff_ok),
        "E_dropped": float(acc_off + acc_m_off),
        "budget_E": float(budget_E),
        "H_min_lo_est": float(H_min_lo),
        "active_steps": len(active_steps),
        "T": T,
    }
    return True, int(step_mask), int(mode_mask), meta


def allocate_route1_selective_masks(
    T: int,
    K: int,
    H_min_lo: float,
    step_wrap_excess: Sequence[float],
    step_mode_wrap_excess: Optional[Sequence[Sequence[float]]],
    eta_budget: float = 0.25,
    min_active_steps: int = 2,
) -> Tuple[bool, int, int]:
    ok, sm, mm, _ = allocate_r253_sufficient_masks(
        T, K, H_min_lo, step_wrap_excess, step_mode_wrap_excess,
        gamma_safe=eta_budget, min_active_steps=min_active_steps,
    )
    return ok, sm, mm


def certify_R252(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    budget_ms: float = 5000.0,
    N_interior: int = 32,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
    enable_route1_selective_mask: bool = True,
    enable_route2_cross_seg_reuse: bool = True,
    enable_witness: bool = True,
    enable_selective_spatial: bool = True,
    enable_adaptive_noaff: bool = True,
    force_noaff: bool = False,
    max_spatial_splits_seg: int = 3,
    max_n_step: int = 180,
    top_k_steps: int = 3,
    splits_per_step: int = 8,
    init_N: Optional[int] = None,
    method_label: str = "AdaCert_R252_Full",
) -> Dict[str, Any]:
    """
    AdaCert-R252 certifier with controllable Route 1 (backward dual selective step/mode affine mask),
    Route 2 (cross-segment sigma-invariant & boundary endpoint reuse), and Witness Hunter flags.
    Strictly enforces `T_search + T_verify <= budget_ms` with fail-closed MPFR-128 verification.
    """
    t0 = time.perf_counter()
    T = len(y_seq)
    m_dict = model.to_dict()
    loss = risk.loss
    A = len(loss)
    K = int(m_dict["K"])
    n0 = int(init_N) if init_N is not None else min(int(N_interior), 24 if (K == 2 and T >= 14) else (32 if K == 2 else 28))
    n0 = max(16, n0)

    all_steps_mask = (1 << T) - 1
    all_modes_mask = (1 << K) - 1

    def elapsed_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    def budget_left_ms() -> float:
        return budget_ms - elapsed_ms()

    pu0, pv0 = api.make_localized_partitions_f64(y_seq, m_dict, s_min, s_max, n0)
    pt_flags_noaff = api.R252_DP_CONVEX_SOFTMAX | api.R252_DP_SIGNED_SENS
    pt_flags_aff = pt_flags_noaff | api.R252_DP_AFFINE_CELL
    tp_flags_noaff = api.R252_DP_CONVEX_SOFTMAX
    tp_flags_aff = tp_flags_noaff | api.R252_DP_AFFINE_CELL

    f64_pt_evals = 0
    f64_iv_evals = 0
    ver_calls = 0
    total_simplex = 0
    total_tail = 0
    total_verify_ms = 0.0
    spatial_bumps = 0
    escalations_aff = 0
    hunt_triggered = False

    # Route 1 state: lazy initialization of Theorem 1 forward-mass perturbation mask
    sel_mask_computed = False
    sel_step_mask = all_steps_mask
    sel_mode_mask = all_modes_mask
    route1_meta: Dict[str, Any] = {}

    def _get_route1_masks(pu_m, pv_m, s_ref: float) -> Tuple[int, int]:
        nonlocal sel_mask_computed, sel_step_mask, sel_mode_mask, f64_pt_evals, route1_meta
        if not enable_route1_selective_mask:
            return all_steps_mask, all_modes_mask
        if not sel_mask_computed:
            sel_mask_computed = True
            r_diag = api.search_point_f64(
                y_seq, m_dict, loss, pu_m, pv_m, s_ref,
                dp_flags=pt_flags_aff, aff_step_mask=all_steps_mask, aff_mode_mask=all_modes_mask,
                want_contrib=True,
            )
            f64_pt_evals += 1
            if r_diag["status"] == api.R252_OK:
                h_min = 0.0
                if r_diag["certified"]:
                    d_r = r_diag["decision"]
                    h_min = min((r_diag["H_lo"][d_r][b] for b in range(A) if b != d_r), default=0.0)
                _, sel_step_mask, sel_mode_mask, route1_meta = allocate_r253_sufficient_masks(
                    T, K, h_min,
                    r_diag.get("step_wrap_excess", [0.0] * T),
                    r_diag.get("step_mode_wrap_excess", None),
                    gamma_safe=0.25,
                    min_active_steps=2,
                )
        return sel_step_mask, sel_mode_mask

    def _mesh_key(pu_m, pv_m) -> Tuple[Tuple[float, ...], ...]:
        return tuple(tuple(row) for row in pv_m)

    # Cache keyed by (s_pt, aff_level, mesh_key) where aff_level in {0: NoAff, 1: SelectiveAff, 2: FullAff}
    pt_cache: Dict[Tuple[float, int, Any], Dict[str, Any]] = {}
    confirmed_witnesses: Dict[int, Dict[str, Any]] = {}
    scan_records: List[Dict[str, Any]] = []

    def _masks_for_level(aff_level: int, pu_m, pv_m, s_ref: float) -> Tuple[bool, int, int]:
        if aff_level <= 0:
            return False, 0, 0
        if aff_level == 1 and enable_route1_selective_mask:
            sm, mm = _get_route1_masks(pu_m, pv_m, s_ref)
            return True, sm, mm
        return True, all_steps_mask, all_modes_mask

    def _solve_pt(s_pt: float, pu_m, pv_m, aff_level: int, want_contrib: bool = False) -> Optional[Dict[str, Any]]:
        nonlocal f64_pt_evals
        if budget_left_ms() <= 40.0:
            return None
        eff_level = 0 if aff_level <= 0 else (1 if (aff_level == 1 and enable_route1_selective_mask) else 2)
        mk = _mesh_key(pu_m, pv_m)
        ck = (float(s_pt), eff_level, mk)
        if enable_route2_cross_seg_reuse and ck in pt_cache and (not want_contrib or "cell_contrib" in pt_cache[ck]):
            return pt_cache[ck]
        u_aff, smask, mmask = _masks_for_level(eff_level, pu_m, pv_m, s_pt)
        fl = pt_flags_aff if u_aff else pt_flags_noaff
        r = api.search_point_f64(
            y_seq, m_dict, loss, pu_m, pv_m, s_pt,
            dp_flags=fl, aff_step_mask=smask, aff_mode_mask=mmask, want_contrib=want_contrib,
        )
        f64_pt_evals += 1
        if r["status"] != api.R252_OK:
            return None
        # If Route 1 backward dual step_wrap_excess is present, combine with step_contrib for dual spatial refinement
        if want_contrib and "step_wrap_excess" in r and "step_contrib" in r:
            r["step_contrib"] = [
                float(r["step_contrib"][t]) + float(r["step_wrap_excess"][t]) for t in range(T)
            ]
        if enable_route2_cross_seg_reuse:
            pt_cache[ck] = r
        lead, marg = _midpoint_leader_f64(r["H_lo"], r["H_hi"], A)
        opp_b, opp_pull = -1, 0.0
        if lead >= 0:
            for b_i in range(A):
                if b_i != lead:
                    hl_v, hh_v = r["H_lo"][lead][b_i], r["H_hi"][lead][b_i]
                    if hl_v < 0.0:
                        span_v = max(1e-300, hh_v - hl_v)
                        ratio_v = (-hl_v) / span_v
                        if ratio_v > opp_pull:
                            opp_pull = ratio_v
                            opp_b = b_i
        scan_records.append({
            "s": float(s_pt), "lead": lead, "margin": marg,
            "opp_b": opp_b, "opp_pull": opp_pull,
            "certified": r["certified"], "dec": r["decision"], "aff_level": eff_level,
        })
        if r["certified"]:
            confirmed_witnesses.setdefault(r["decision"], {
                "s": float(s_pt),
                "decision": int(r["decision"]),
                "expected_decision": int(r["decision"]),
                "use_affine": bool(u_aff),
                "aff_step_mask": int(smask),
                "aff_mode_mask": int(mmask),
                "pu": [list(x) for x in pu_m],
                "pv": [list(x) for x in pv_m],
            })
        return r

    def _refine_witness_pair(s1: float, s2: float) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        if not enable_witness:
            return None
        out_w: List[Optional[Dict[str, Any]]] = [None, None]
        for wi, sw in enumerate((s1, s2)):
            cur_pu, cur_pv = [list(x) for x in pu0], [list(x) for x in pv0]
            best_w = None
            w_max_n = max(max_n_step, 240)
            for sp in range(11):
                if budget_left_ms() <= 160.0:
                    break
                try_levels = (0, 1, 2) if (enable_adaptive_noaff and sp == 0) else ((1, 2) if enable_route1_selective_mask else (2,))
                last_r = None
                for lv in try_levels:
                    r = _solve_pt(sw, cur_pu, cur_pv, aff_level=lv, want_contrib=True)
                    if r is None:
                        break
                    last_r = r
                    if r["certified"]:
                        u_aff, smask, mmask = _masks_for_level(lv, cur_pu, cur_pv, sw)
                        best_w = {
                            "s": float(sw),
                            "decision": int(r["decision"]),
                            "expected_decision": int(r["decision"]),
                            "use_affine": bool(u_aff),
                            "aff_step_mask": int(smask),
                            "aff_mode_mask": int(mmask),
                            "pu": [list(x) for x in cur_pu],
                            "pv": [list(x) for x in cur_pv],
                        }
                        break
                if best_w is not None or last_r is None or budget_left_ms() <= 180.0:
                    break
                if enable_selective_spatial:
                    npu, npv, chg = refine_step_selective_partitions(
                        cur_pu, cur_pv, [last_r["cell_contrib"]], [last_r["step_contrib"]],
                        top_k_steps=T, splits_per_selected_step=18, max_n_step=w_max_n, min_rel_step_share=0.20,
                    )
                else:
                    npu, npv = refine_uniform_partitions(cur_pu, cur_pv, splits=8)
                    chg = (len(npu[0]) > len(cur_pu[0]))
                if not chg:
                    break
                cur_pu, cur_pv = npu, npv
            out_w[wi] = best_w
            if best_w is None:
                return None
        if out_w[0] is not None and out_w[1] is not None and out_w[0]["decision"] != out_w[1]["decision"]:
            return (out_w[0], out_w[1])
        return None

    def _try_verify_witness_pair(w1: Dict[str, Any], w2: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal ver_calls, total_simplex, total_tail, total_verify_ms
        if not enable_witness or budget_left_ms() <= 60.0:
            return None
        cert = {"type": "INCONSISTENT", "status": "INCONSISTENT", "witnesses": [w1, w2]}
        rep = api.verify_certificate_mpfr(
            y_seq, m_dict, loss, s_min, s_max, cert,
            verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
            enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
        )
        ver_calls += 1
        total_simplex += rep["simplex_checks"]; total_tail += rep["tail_checks"]
        total_verify_ms += rep["verify_ms"]
        tot_ms = elapsed_ms()
        if rep["verified"] and tot_ms <= budget_ms:
            return {
                "method": method_label,
                "status": "INCONSISTENT",
                "certified": True,
                "verified": True,
                "decision": -1,
                "decisions": rep["decisions"],
                "witness_decisions": rep["decisions"],
                "witnesses": [w1, w2],
                "worst_H_lo": rep["worst_H_lo"],
                "worst_H_hi": rep["worst_H_hi"],
                "search_ms": max(0.0, tot_ms - total_verify_ms),
                "verify_ms": total_verify_ms,
                "total_ms": tot_ms,
                "wall_ms": tot_ms,
                "f64_pt_evals": f64_pt_evals,
                "f64_iv_evals": f64_iv_evals,
                "ver_calls": ver_calls,
                "simplex_checks": total_simplex,
                "tail_checks": total_tail,
                "spatial_bumps": spatial_bumps,
                "aff_escalations": escalations_aff,
                "hunt_triggered": hunt_triggered,
                "n_segments": 2,
                "verifier_report": rep,
                "certificate": cert,
                "reason": "OK",
            }
        if (not rep["verified"]) and budget_left_ms() > 300.0:
            pair = _refine_witness_pair(w1["s"], w2["s"])
            if pair is not None and budget_left_ms() > 200.0:
                cert2 = {"type": "INCONSISTENT", "status": "INCONSISTENT", "witnesses": [pair[0], pair[1]]}
                rep2 = api.verify_certificate_mpfr(
                    y_seq, m_dict, loss, s_min, s_max, cert2,
                    verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
                    enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
                )
                ver_calls += 1; total_simplex += rep2["simplex_checks"]; total_tail += rep2["tail_checks"]
                total_verify_ms += rep2["verify_ms"]; tot_ms = elapsed_ms()
                if rep2["verified"] and tot_ms <= budget_ms:
                    return {
                        "method": method_label,
                        "status": "INCONSISTENT",
                        "certified": True,
                        "verified": True,
                        "decision": -1,
                        "decisions": rep2["decisions"],
                        "witness_decisions": rep2["decisions"],
                        "witnesses": [pair[0], pair[1]],
                        "worst_H_lo": rep2["worst_H_lo"],
                        "worst_H_hi": rep2["worst_H_hi"],
                        "search_ms": max(0.0, tot_ms - total_verify_ms),
                        "verify_ms": total_verify_ms,
                        "total_ms": tot_ms,
                        "wall_ms": tot_ms,
                        "f64_pt_evals": f64_pt_evals,
                        "f64_iv_evals": f64_iv_evals,
                        "ver_calls": ver_calls,
                        "simplex_checks": total_simplex,
                        "tail_checks": total_tail,
                        "spatial_bumps": spatial_bumps + 1,
                        "aff_escalations": escalations_aff,
                        "hunt_triggered": hunt_triggered,
                        "n_segments": 2,
                        "verifier_report": rep2,
                        "certificate": cert2,
                        "reason": "OK",
                    }
        return None

    # --- Stage 1: Fast endpoints + Multi-Point Witness Hunter ---
    scan_pts = [s_min, s_max]
    if enable_witness and s_max > s_min:
        ua0 = 1.0 / (2.0 * s_max); ub0 = 1.0 / (2.0 * s_min)
        for q in (0.5, 0.25, 0.75, 0.125, 0.875):
            us = ua0 + q * (ub0 - ua0)
            scan_pts.append(1.0 / (2.0 * us))

    init_level = 0 if (force_noaff or enable_adaptive_noaff) else (1 if enable_route1_selective_mask else 2)
    for sp_val in scan_pts:
        _solve_pt(sp_val, pu0, pv0, aff_level=init_level, want_contrib=False)
        if enable_witness and len(confirmed_witnesses) >= 2:
            keys = sorted(confirmed_witnesses.keys())
            res_w = _try_verify_witness_pair(confirmed_witnesses[keys[0]], confirmed_witnesses[keys[1]])
            if res_w is not None:
                return res_w
        if elapsed_ms() > 0.32 * budget_ms:
            break

    if enable_witness and len(scan_records) >= 2 and budget_left_ms() > 300.0:
        best_by_lead: Dict[int, Tuple[float, float]] = {}
        for rec in scan_records:
            ld = rec["lead"]
            if ld >= 0 and rec["margin"] > 0.0:
                if ld not in best_by_lead or rec["margin"] > best_by_lead[ld][0]:
                    best_by_lead[ld] = (rec["margin"], rec["s"])
        if len(best_by_lead) >= 2:
            hunt_triggered = True
            top2 = sorted(best_by_lead.items(), key=lambda kv: kv[1][0], reverse=True)[:2]
            pair = _refine_witness_pair(top2[0][1][1], top2[1][1][1])
            if pair is not None:
                res_w = _try_verify_witness_pair(pair[0], pair[1])
                if res_w is not None:
                    return res_w
        elif len(best_by_lead) == 1:
            dom_dec, (_, dom_s) = next(iter(best_by_lead.items()))
            straddle = max(scan_records, key=lambda rec: rec["opp_pull"])
            if straddle["opp_pull"] >= 0.45 and not straddle["certified"]:
                hunt_triggered = True
                pair = _refine_witness_pair(dom_s, straddle["s"])
                if pair is not None:
                    res_w = _try_verify_witness_pair(pair[0], pair[1])
                    if res_w is not None:
                        return res_w

    # --- Stage 2: Adaptive Cover Search in f64 with Route 1 Selective Affine & Route 2 Reuse ---
    verified_segs: List[Dict[str, Any]] = []
    # Heap items: (-prio, serial, sa, sb, pu, pv, aff_level, seg_splits_done)
    pq: List[Tuple[float, int, float, float, List[List[float]], List[List[float]], int, int]] = []
    serial = 0
    u_span_total = (1.0 / (2.0 * s_min) - 1.0 / (2.0 * s_max)) if s_max > s_min else 1.0

    # Route 2 canonical spatial mesh cache by refinement level (enables 100% cross-segment GateMeshCache & EndpointResultCache reuse)
    canonical_meshes: Dict[int, Tuple[List[List[float]], List[List[float]]]] = {
        0: ([list(x) for x in pu0], [list(x) for x in pv0])
    }
    s_mid_global = (2.0 * s_min * s_max / (s_min + s_max)) if (s_max > s_min and (s_min + s_max) > 0.0) else (0.5 * (s_min + s_max))

    def _get_or_build_canonical_mesh(
        next_sp: int,
        cur_pu: List[List[float]],
        cur_pv: List[List[float]],
        c_list: List[List[List[float]]],
        s_list: List[List[float]],
        sel_top_k: int,
        aff_level: int,
    ) -> Tuple[List[List[float]], List[List[float]], bool]:
        if enable_route2_cross_seg_reuse and next_sp in canonical_meshes:
            npu, npv = canonical_meshes[next_sp]
            chg = (_mesh_key(npu, npv) != _mesh_key(cur_pu, cur_pv))
            return [list(x) for x in npu], [list(x) for x in npv], chg
        if enable_route2_cross_seg_reuse and budget_left_ms() > 240.0:
            # Anchor canonical mesh refinement across (s_min, s_mid_global, s_max) so both lower and upper halves of [s_min, s_max] close at 1/16 width
            for s_anc in (s_min, s_mid_global, s_max):
                r_anc = _solve_pt(s_anc, cur_pu, cur_pv, aff_level=max(1, aff_level), want_contrib=True)
                if r_anc is not None and "cell_contrib" in r_anc:
                    c_list = list(c_list) + [r_anc["cell_contrib"]]
                    s_list = list(s_list) + [r_anc["step_contrib"]]
        if enable_selective_spatial:
            npu, npv, chg = refine_step_selective_partitions(
                cur_pu, cur_pv, c_list, s_list,
                top_k_steps=sel_top_k, splits_per_selected_step=splits_per_step,
                max_n_step=max_n_step, min_rel_step_share=0.25,
            )
        else:
            npu, npv = refine_uniform_partitions(cur_pu, cur_pv, splits=8)
            chg = (len(npu[0]) > len(cur_pu[0]))
        if chg and enable_route2_cross_seg_reuse:
            canonical_meshes[next_sp] = ([list(x) for x in npu], [list(x) for x in npv])
        return npu, npv, chg

    def _get_ep_f64(s_pt: float, pu_m, pv_m, aff_level: int) -> Optional[Dict[str, Any]]:
        r = _solve_pt(s_pt, pu_m, pv_m, aff_level=aff_level, want_contrib=False)
        if r is not None or aff_level <= 0:
            return r
        return _solve_pt(s_pt, pu_m, pv_m, aff_level=0, want_contrib=False)

    def _eval_and_place(sa: float, sb: float, cur_pu, cur_pv, cur_level: int, seg_splits: int) -> Optional[Dict[str, Any]]:
        nonlocal serial, f64_iv_evals, spatial_bumps, escalations_aff, hunt_triggered
        if budget_left_ms() <= 120.0:
            serial += 1
            heapq.heappush(pq, (-1e18, serial, sa, sb, cur_pu, cur_pv, cur_level, seg_splits))
            return None

        u_span_cur = (1.0 / (2.0 * sa) - 1.0 / (2.0 * sb)) if sb > sa else 0.0
        if enable_adaptive_noaff and cur_level == 0 and sb > sa and u_span_cur <= 0.50 * u_span_total and budget_left_ms() > 200.0:
            rb = api.search_box_f64(y_seq, m_dict, loss, cur_pu, cur_pv, sa, sb, dp_flags=tp_flags_noaff)
            f64_iv_evals += 1
            if rb["status"] == api.R252_OK:
                dec_box = -1
                for a_i in range(A):
                    ok_b = True
                    for b_i in range(A):
                        if a_i != b_i:
                            hl_b, hh_b = float(rb["H_lo"][a_i][b_i]), float(rb["H_hi"][a_i][b_i])
                            if not (hl_b > 1e-8 * max(abs(hh_b), 1e-300)):
                                ok_b = False
                                break
                    if ok_b:
                        dec_box = a_i
                        break
                if dec_box >= 0:
                    verified_segs.append({
                        "sa": float(sa), "sb": float(sb), "s_a": float(sa), "s_b": float(sb),
                        "alpha_step": -1.0,
                        "use_affine": False, "aff_step_mask": 0, "aff_mode_mask": 0,
                        "decision": int(dec_box), "target_action": int(dec_box),
                        "pu": [list(x) for x in cur_pu], "pv": [list(x) for x in cur_pv],
                    })
                    return None

        ea = _get_ep_f64(sa, cur_pu, cur_pv, cur_level)
        eb = _get_ep_f64(sb, cur_pu, cur_pv, cur_level) if sb > sa else ea
        if enable_witness and len(confirmed_witnesses) >= 2:
            keys = sorted(confirmed_witnesses.keys())
            res_w = _try_verify_witness_pair(confirmed_witnesses[keys[0]], confirmed_witnesses[keys[1]])
            if res_w is not None:
                return res_w

        # Escalate NoAff (0) -> SelectiveAff (1) -> FullAff (2) if endpoint fails
        if ea is None or not ea["certified"] or eb is None or not eb["certified"]:
            if not force_noaff:
                if cur_level == 0:
                    escalations_aff += 1
                    next_lv = 1 if enable_route1_selective_mask else 2
                    return _eval_and_place(sa, sb, cur_pu, cur_pv, next_lv, seg_splits)
                if cur_level == 1 and enable_route1_selective_mask and (sel_step_mask != all_steps_mask or sel_mode_mask != all_modes_mask):
                    escalations_aff += 1
                    return _eval_and_place(sa, sb, cur_pu, cur_pv, 2, seg_splits)

            eff_max_splits = max_spatial_splits_seg + (1 if u_span_cur <= 0.20 * u_span_total else 0)
            if seg_splits < eff_max_splits and u_span_cur <= 0.75 * u_span_total:
                contribs_c, contribs_s = [], []
                for sp_ep, er in ((sa, ea), (sb, eb)):
                    if er is None or not er["certified"]:
                        er_c = _solve_pt(sp_ep, cur_pu, cur_pv, aff_level=cur_level, want_contrib=True)
                        if er_c is not None and "cell_contrib" in er_c:
                            contribs_c.append(er_c["cell_contrib"]); contribs_s.append(er_c["step_contrib"])
                if contribs_c and budget_left_ms() > 240.0:
                    sel_top_k = min(T, max(top_k_steps, (T + 1) // 2))
                    npu, npv, chg = _get_or_build_canonical_mesh(
                        seg_splits + 1, cur_pu, cur_pv, contribs_c, contribs_s, sel_top_k, cur_level
                    )
                    if chg:
                        spatial_bumps += 1
                        return _eval_and_place(sa, sb, npu, npv, cur_level, seg_splits + 1)

        c_dec = next(iter(confirmed_witnesses)) if len(confirmed_witnesses) == 1 else None
        alpha_est = _estimate_alpha_from_endpoints(T, A, ea, eb, sa, sb, confirmed_dec=c_dec)
        ua = 1.0 / (2.0 * sb); ub = 1.0 / (2.0 * sa)
        hat_s = 1.0 / (ua + ub)
        if not (sa <= hat_s <= sb):
            hat_s = 0.5 * (sa + sb)

        u_aff, smask, mmask = _masks_for_level(cur_level, cur_pu, cur_pv, hat_s)
        fl = tp_flags_aff if u_aff else tp_flags_noaff
        tp = api.search_taylor_f64(
            y_seq, m_dict, loss, cur_pu, cur_pv, sa, sb, alpha_est,
            dp_flags=fl, aff_step_mask=smask, aff_mode_mask=mmask, want_contrib=True,
        )
        f64_iv_evals += 1
        if tp["status"] != api.R252_OK:
            serial += 1
            heapq.heappush(pq, (-1e99, serial, sa, sb, cur_pu, cur_pv, cur_level, seg_splits))
            return None

        mid_dec = _check_mat_decision_f64(tp["DH_lo"], A)
        if mid_dec >= 0:
            confirmed_witnesses.setdefault(mid_dec, {
                "s": float(hat_s),
                "decision": int(mid_dec),
                "expected_decision": int(mid_dec),
                "use_affine": bool(u_aff),
                "aff_step_mask": int(smask),
                "aff_mode_mask": int(mmask),
                "pu": [list(x) for x in cur_pu],
                "pv": [list(x) for x in cur_pv],
            })
            if enable_witness and len(confirmed_witnesses) >= 2:
                keys = sorted(confirmed_witnesses.keys())
                res_w = _try_verify_witness_pair(confirmed_witnesses[keys[0]], confirmed_witnesses[keys[1]])
                if res_w is not None:
                    return res_w

        mid_lead, mid_marg = _midpoint_leader_f64(tp["DH_lo"], tp["DH_hi"], A)
        if enable_witness and mid_lead >= 0 and c_dec is not None:
            if mid_lead != c_dec and mid_marg > 0.0:
                hunt_triggered = True
                pair = _refine_witness_pair(confirmed_witnesses[c_dec]["s"], hat_s)
                if pair is not None:
                    res_w = _try_verify_witness_pair(pair[0], pair[1])
                    if res_w is not None:
                        return res_w
            elif mid_dec < 0:
                opp_pull_m = max(((-tp["DH_lo"][mid_lead][b_i]) / max(1e-300, tp["DH_hi"][mid_lead][b_i] - tp["DH_lo"][mid_lead][b_i])
                                  for b_i in range(A) if b_i != mid_lead and tp["DH_lo"][mid_lead][b_i] < 0.0), default=0.0)
                if opp_pull_m >= 0.45:
                    hunt_triggered = True
                    pair = _refine_witness_pair(confirmed_witnesses[c_dec]["s"], hat_s)
                    if pair is not None:
                        res_w = _try_verify_witness_pair(pair[0], pair[1])
                        if res_w is not None:
                            return res_w

        dec_seg = -1
        best_gap = 0.0
        for a_i in range(A):
            beats_all = True
            pair_los = []
            pair_his = []
            for b_i in range(A):
                if a_i == b_i:
                    continue
                if ea is not None and eb is not None:
                    hl, hh, sg = bound_l3_r3_f64_with_alpha(
                        sa, sb, T, alpha_est,
                        ea["H_lo"][a_i][b_i], ea["H_hi"][a_i][b_i],
                        eb["H_lo"][a_i][b_i], eb["H_hi"][a_i][b_i],
                        tp, a_i, b_i, n_subpieces=32,
                    )
                else:
                    hl = tp["H_raw_lo"][a_i][b_i]; hh = tp["H_raw_hi"][a_i][b_i]
                    sg = 1 if hl > 0.0 else (-1 if hh < 0.0 else 0)
                pair_los.append(hl)
                pair_his.append(hh)
                thresh = 1e-9 * max(abs(hh), 1e-300)
                if sg != 1 or hl <= thresh:
                    beats_all = False
            if beats_all:
                dec_seg = a_i
                break
            if mid_dec == a_i or mid_dec == -1:
                for hl, hh in zip(pair_los, pair_his):
                    thresh = 1e-9 * max(abs(hh), 1e-300)
                    if hl <= thresh:
                        best_gap = max(best_gap, (-hl + thresh) if math.isfinite(hl) else 1e30)

        if dec_seg >= 0:
            verified_segs.append({
                "sa": float(sa), "sb": float(sb), "s_a": float(sa), "s_b": float(sb),
                "alpha_step": float(alpha_est),
                "use_affine": bool(u_aff),
                "aff_step_mask": int(smask),
                "aff_mode_mask": int(mmask),
                "decision": int(dec_seg),
                "target_action": int(dec_seg),
                "pu": [list(x) for x in cur_pu],
                "pv": [list(x) for x in cur_pv],
            })
            return None

        # Step A: Escalate NoAff (0) -> SelectiveAff (1) if midpoint fails or segment reaches 1/8 width;
        # escalate SelectiveAff (1) -> FullAff (2) if midpoint fails spatially or if 1st canonical spatial bump at 1/16 width was already applied
        if not force_noaff:
            if cur_level == 0 and (mid_dec < 0 or ea is None or not ea["certified"] or eb is None or not eb["certified"] or u_span_cur <= 0.12 * u_span_total):
                escalations_aff += 1
                next_lv = 1 if enable_route1_selective_mask else 2
                return _eval_and_place(sa, sb, cur_pu, cur_pv, next_lv, seg_splits)
            if cur_level == 1 and enable_route1_selective_mask and (mid_dec < 0 or (u_span_cur <= 0.08 * u_span_total and seg_splits >= 1)) and (sel_step_mask != all_steps_mask or sel_mode_mask != all_modes_mask):
                escalations_aff += 1
                return _eval_and_place(sa, sb, cur_pu, cur_pv, 2, seg_splits)

        # Step B: At 1/16 width (u_span_cur <= 0.08 * u_span_total), apply canonical bottleneck spatial refinement (up to 2 levels)
        eff_max_splits2 = (max_spatial_splits_seg + (1 if u_span_cur <= 0.20 * u_span_total else 0)) if mid_dec < 0 else (2 if u_span_cur <= 0.08 * u_span_total else 0)
        if u_span_cur <= 0.75 * u_span_total and seg_splits < eff_max_splits2 and budget_left_ms() > 280.0:
            pt_mid = _solve_pt(hat_s, cur_pu, cur_pv, aff_level=cur_level, want_contrib=True)
            c_list = [pt_mid["cell_contrib"]] if (pt_mid is not None and "cell_contrib" in pt_mid) else ([tp["cell_contrib"]] if "cell_contrib" in tp else [])
            s_list = [pt_mid["step_contrib"]] if (pt_mid is not None and "step_contrib" in pt_mid) else ([tp["step_contrib"]] if "step_contrib" in tp else [])
            if c_list:
                if seg_splits == 0:
                    sel_top_k = min(T, max(top_k_steps, (T + 2) // 3))
                else:
                    sel_top_k = min(T, max(top_k_steps, (3 * T + 3) // 4))
                npu, npv, chg = _get_or_build_canonical_mesh(
                    seg_splits + 1, cur_pu, cur_pv, c_list, s_list, sel_top_k, cur_level
                )
                if chg:
                    spatial_bumps += 1
                    return _eval_and_place(sa, sb, npu, npv, cur_level, seg_splits + 1)

        # Step C: If canonical mesh couldn't refine further at 1/16 width, escalate SelectiveAff (1) -> FullAff (2)
        if not force_noaff and cur_level == 1 and enable_route1_selective_mask and u_span_cur <= 0.08 * u_span_total and (sel_step_mask != all_steps_mask or sel_mode_mask != all_modes_mask):
            escalations_aff += 1
            return _eval_and_place(sa, sb, cur_pu, cur_pv, 2, seg_splits)

        serial += 1
        u_span = ub - ua
        scale_h = max(1e-300, abs(tp["H_raw_hi"][0][1]) if A >= 2 else 1.0, abs(tp["H_raw_lo"][0][1]) if A >= 2 else 1.0)
        rel_gap = min(10.0, best_gap / scale_h) if (math.isfinite(best_gap) and best_gap > 0.0) else 1.0
        prio = u_span * (1.0 + 0.1 * rel_gap)
        heapq.heappush(pq, (-prio, serial, sa, sb, cur_pu, cur_pv, cur_level, seg_splits))
        return None

    w_hit = _eval_and_place(s_min, s_max, pu0, pv0, init_level, 0)
    if w_hit is not None:
        return w_hit

    def _est_closed_verify_ms() -> float:
        reuse_fac = 0.52 if enable_route2_cross_seg_reuse else 1.0
        tot_v = 45.0 * (T / 8.0) * ((K / 2.0) ** 1.3) * reuse_fac
        for s_item in verified_segs:
            n_avg = sum(len(x) - 2 for x in s_item["pu"]) / float(T)
            if s_item["alpha_step"] < 0.0:
                base_ms = 55.0
            elif not s_item["use_affine"]:
                base_ms = 125.0
            else:
                sm_i = int(s_item.get("aff_step_mask", 0))
                act_steps = T if sm_i == 0 else bin(sm_i & all_steps_mask).count("1")
                aff_frac = act_steps / float(T)
                base_ms = 125.0 + 135.0 * aff_frac
            tot_v += base_ms * (T / 8.0) * ((K / 2.0) ** 1.3) * ((n_avg / 32.0) ** 2.0) * reuse_fac
        return tot_v

    while pq:
        est_closed = _est_closed_verify_ms()
        if budget_left_ms() <= max(110.0, 0.80 * est_closed + 45.0 * (T / 8.0)):
            break
        if len(verified_segs) + len(pq) > 64:
            break
        _, _, sa, sb, cur_pu, cur_pv, cur_lv, s_sp = heapq.heappop(pq)
        ua = 1.0 / (2.0 * sb); ub = 1.0 / (2.0 * sa)
        sm = 1.0 / (ua + ub)
        if sm <= sa or sm >= sb:
            sm = 0.5 * (sa + sb)
        if (sb - sa) < 1e-9:
            heapq.heappush(pq, (-1e-30, serial, sa, sb, cur_pu, cur_pv, cur_lv, s_sp))
            break
        child_lv = 0 if (force_noaff or enable_adaptive_noaff) else (1 if enable_route1_selective_mask else 2)
        w1_r = _eval_and_place(sa, sm, cur_pu, cur_pv, child_lv, s_sp)
        if w1_r is not None:
            return w1_r
        w2_r = _eval_and_place(sm, sb, cur_pu, cur_pv, child_lv, s_sp)
        if w2_r is not None:
            return w2_r

    if not pq and verified_segs:
        decs = {sg["decision"] for sg in verified_segs}
        if len(decs) == 1:
            d_star = next(iter(decs))
            verified_segs.sort(key=lambda sg: (sg["sa"], sg["sb"]))
            for repair_try in range(3):
                if budget_left_ms() <= 80.0:
                    break
                cert = {"type": "CERTIFIED_CONSTANT", "status": "CERTIFIED_CONSTANT", "decision": d_star, "segments": verified_segs}
                rep = api.verify_certificate_mpfr(
                    y_seq, m_dict, loss, s_min, s_max, cert,
                    verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
                    enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
                )
                ver_calls += 1
                total_simplex += rep["simplex_checks"]; total_tail += rep["tail_checks"]
                total_verify_ms += rep["verify_ms"]
                tot_ms = elapsed_ms()
                if rep["verified"] and tot_ms <= budget_ms:
                    return {
                        "method": method_label,
                        "status": "CERTIFIED_CONSTANT",
                        "certified": True,
                        "verified": True,
                        "decision": d_star,
                        "decisions": [],
                        "segments_count": len(verified_segs),
                        "n_segments": len(verified_segs),
                        "worst_H_lo": rep["worst_H_lo"],
                        "worst_H_hi": rep["worst_H_hi"],
                        "search_ms": max(0.0, tot_ms - total_verify_ms),
                        "verify_ms": total_verify_ms,
                        "total_ms": tot_ms,
                        "wall_ms": tot_ms,
                        "f64_pt_evals": f64_pt_evals,
                        "f64_iv_evals": f64_iv_evals,
                        "ver_calls": ver_calls,
                        "simplex_checks": total_simplex,
                        "tail_checks": total_tail,
                        "spatial_bumps": spatial_bumps,
                        "aff_escalations": escalations_aff,
                        "hunt_triggered": hunt_triggered,
                        "verifier_report": rep,
                        "certificate": cert,
                        "reason": "OK",
                    }
                if tot_ms > budget_ms or repair_try == 2:
                    break
                f_i = int(rep.get("failed_index", -1)) if "failed_index" in rep else -1
                if f_i < 0 or f_i >= len(verified_segs):
                    break
                fseg = verified_segs.pop(f_i)
                rep_lv = 0 if force_noaff else 2
                if (not fseg["use_affine"] or fseg.get("aff_step_mask", 0) != all_steps_mask) and rep_lv > 0:
                    _eval_and_place(fseg["sa"], fseg["sb"], fseg["pu"], fseg["pv"], rep_lv, max_spatial_splits_seg)
                else:
                    ua = 1.0 / (2.0 * fseg["sb"]); ub = 1.0 / (2.0 * fseg["sa"])
                    sm = 1.0 / (ua + ub)
                    if not (fseg["sa"] < sm < fseg["sb"]):
                        sm = 0.5 * (fseg["sa"] + fseg["sb"])
                    _eval_and_place(fseg["sa"], sm, fseg["pu"], fseg["pv"], rep_lv, 0)
                    _eval_and_place(sm, fseg["sb"], fseg["pu"], fseg["pv"], rep_lv, 0)
                while pq and budget_left_ms() > 240.0:
                    _, _, sa, sb, cpu, cpv, clv, ssp = heapq.heappop(pq)
                    ua = 1.0 / (2.0 * sb); ub = 1.0 / (2.0 * sa)
                    sm = 1.0 / (ua + ub)
                    _eval_and_place(sa, sm, cpu, cpv, rep_lv, ssp)
                    _eval_and_place(sm, sb, cpu, cpv, rep_lv, ssp)
                if pq:
                    break
                verified_segs.sort(key=lambda sg: (sg["sa"], sg["sb"]))

    tot_ms = elapsed_ms()
    return {
        "method": method_label,
        "status": "ABSTAIN",
        "certified": False,
        "verified": False,
        "decision": -1,
        "decisions": [],
        "worst_H_lo": float("nan"),
        "worst_H_hi": float("nan"),
        "search_ms": max(0.0, tot_ms - total_verify_ms),
        "verify_ms": total_verify_ms,
        "total_ms": tot_ms,
        "wall_ms": tot_ms,
        "f64_pt_evals": f64_pt_evals,
        "f64_iv_evals": f64_iv_evals,
        "ver_calls": ver_calls,
        "simplex_checks": total_simplex,
        "tail_checks": total_tail,
        "spatial_bumps": spatial_bumps,
        "aff_escalations": escalations_aff,
        "hunt_triggered": hunt_triggered,
        "n_segments": len(verified_segs),
        "reason": "budget_or_open_segments",
    }


def compute_optimal_alpha_step(
    model: Model1D, y_seq: Sequence[float], lo_arr: Sequence[float], hi_arr: Sequence[float]
) -> float:
    T = len(y_seq)
    K = model.K
    s_p = sum(float(x) for x in model.p_z0)
    p_z = [float(x) / s_p for x in model.p_z0] if s_p > 0 else [1.0 / K] * K
    k_rows = K if model.has_markov_memory else 1
    alphas = []
    for t in range(T):
        xm = 0.5 * (float(lo_arr[t]) + float(hi_arr[t]))
        p_next = [0.0] * K
        for kp in range(k_rows):
            logits = [float(model.kappa[kp][m]) * xm + float(model.b_gate[kp][m]) for m in range(K)]
            mx = max(logits)
            ex = [math.exp(l - mx) for l in logits]
            s_ex = sum(ex)
            w_kp = p_z[kp] if model.has_markov_memory else 1.0
            for m in range(K):
                p_next[m] += w_kp * (ex[m] / s_ex)
        p_z = p_next
        yt = float(y_seq[t])
        a_step = 0.0
        for m in range(K):
            cm = float(model.C_obs[m])
            dm = float(model.d_obs[m])
            rm = max(1e-9, float(model.r[m]))
            qm = float(model.q[m])
            res_m = (yt - (cm * xm + dm)) ** 2 + (cm ** 2) * qm
            a_m = min(res_m / rm, 25.0)
            a_step += p_z[m] * a_m
        alphas.append(a_step)
    mean_a = sum(alphas) / max(1, len(alphas))
    return float(max(0.0, min(12.0, mean_a)))


def split_largest_contrib_cells(
    T: int,
    n_cells_step: Sequence[int],
    pu: Sequence[float],
    pv: Sequence[float],
    cell_contrib: Sequence[float],
    max_splits_total: int = 16,
    max_splits_per_step: int = 4,
    step_weights: Optional[Sequence[float]] = None,
) -> Tuple[List[int], List[float], List[float]]:
    candidates = []
    offset = 0
    for t in range(T):
        nc = int(n_cells_step[t])
        for i in range(1, nc - 1):
            idx = offset + i
            w_i = float(pv[idx] - pu[idx])
            if math.isfinite(w_i) and w_i > 1e-5:
                candidates.append((float(cell_contrib[idx]), t, i))
        offset += nc
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected_by_step: Dict[int, set] = {t: set() for t in range(T)}
    total_sel = 0
    for score, t, i in candidates:
        if total_sel >= max_splits_total:
            break
        if len(selected_by_step[t]) < max_splits_per_step:
            selected_by_step[t].add(i)
            total_sel += 1
    new_nc, new_u_list, new_v_list = [], [], []
    offset = 0
    for t in range(T):
        nc = int(n_cells_step[t])
        sel = selected_by_step[t]
        u_step, v_step = [], []
        for i in range(nc):
            u_val = float(pu[offset + i]); v_val = float(pv[offset + i])
            if i in sel and math.isfinite(u_val) and math.isfinite(v_val):
                mid = 0.5 * (u_val + v_val)
                if u_val < mid < v_val:
                    u_step.extend([u_val, mid]); v_step.extend([mid, v_val])
                    continue
            u_step.append(u_val); v_step.append(v_val)
        new_nc.append(len(u_step))
        new_u_list.extend(u_step); new_v_list.extend(v_step)
        offset += nc
    return new_nc, new_u_list, new_v_list


def certify_base_taylor_r252(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    budget_ms: float = 5000.0,
    n_int: int = 32,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
) -> Dict[str, Any]:
    """Base Taylor Dual baseline: fixed localized partition, NoAff, no witness hunter, no spatial splitting."""
    return certify_R252(
        model, risk, y_seq, s_min, s_max, budget_ms=budget_ms, N_interior=n_int,
        verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
        enable_route1_selective_mask=False, enable_route2_cross_seg_reuse=False,
        enable_witness=False, enable_selective_spatial=False,
        enable_adaptive_noaff=False, force_noaff=True,
        max_spatial_splits_seg=0, init_N=n_int,
        method_label="Base_Taylor_Dual",
    )


def certify_complete_r250_r252(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    budget_ms: float = 5000.0,
    n_int: int = 32,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
) -> Dict[str, Any]:
    """Complete R250 baseline: uniform spatial refinement, full affine (no Route 1/2), no multi-point witness hunter."""
    return certify_R252(
        model, risk, y_seq, s_min, s_max, budget_ms=budget_ms, N_interior=n_int,
        verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
        enable_route1_selective_mask=False, enable_route2_cross_seg_reuse=False,
        enable_witness=False, enable_selective_spatial=False,
        enable_adaptive_noaff=False, force_noaff=False,
        max_spatial_splits_seg=2, init_N=n_int,
        method_label="Complete_R250_DualSearch",
    )


def point_nominal_predict(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_nom: float = 1.0,
    N_interior: int = 28,
) -> Dict[str, Any]:
    """Fast IEEE-754 nominal DP decision at s=s_nom without interval certification."""
    t0 = time.perf_counter()
    m_dict = model.to_dict()
    loss = risk.loss
    A = len(loss)
    pu, pv = api.make_localized_partitions_f64(y_seq, m_dict, s_nom, s_nom, N_interior)
    r = api.search_point_f64(
        y_seq, m_dict, loss, pu, pv, s_nom,
        dp_flags=R252_DP_ALL, aff_step_mask=0, aff_mode_mask=0, want_contrib=False,
    )
    dec, marg = _midpoint_leader_f64(r["H_lo"], r["H_hi"], A) if r["status"] == api.R252_OK else (0, 0.0)
    tot_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "Point_Nominal_s1_PlugIn",
        "status": "POINT_ONLY",
        "certified": False,
        "verified": False,
        "decision": int(dec),
        "nominal_margin": float(marg),
        "n_segments": 0,
        "search_ms": tot_ms,
        "verify_ms": 0.0,
        "total_ms": tot_ms,
        "wall_ms": tot_ms,
    }


def certify_R253(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    budget_ms: float = 5000.0,
    N_interior: int = 32,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
    enable_route1_selective_mask: bool = True,
    enable_route2_cross_seg_reuse: bool = True,
    enable_witness: bool = True,
    adaptive_init_n: bool = True,
    method_label: str = "AdaCert_R253_Full",
) -> Dict[str, Any]:
    """
    AdaCert-R253 Full MPFR-128 Certifier:
    - Theorem 1 M_hist-weighted perturbation-margin selective mask allocation
    - Route 2 bit-exact cross-segment invariant & boundary endpoint reuse
    - Calibrated verification estimator (prevents premature ABSTAIN before budget exhaustion)
    - Adaptive initial spatial mesh sizing on wide-margin vs tight-margin instances
    """
    T = len(y_seq)
    K = model.K
    chosen_n0 = None
    if adaptive_init_n and T <= 8:
        m_dict = model.to_dict()
        pu_q, pv_q = api.make_localized_partitions_f64(y_seq, m_dict, s_min, s_max, 28)
        s_mid = 0.5 * (s_min + s_max)
        r_q = api.search_point_f64(
            y_seq, m_dict, risk.loss, pu_q, pv_q, s_mid,
            dp_flags=R252_DP_CONVEX_SOFTMAX | R252_DP_SIGNED_SENS,
            aff_step_mask=0, aff_mode_mask=0, want_contrib=False,
        )
        if r_q["status"] == api.R252_OK and r_q["certified"]:
            d_q = r_q["decision"]
            A = len(risk.loss)
            min_hl = min((r_q["H_lo"][d_q][b] for b in range(A) if b != d_q), default=0.0)
            max_hh = max((abs(r_q["H_hi"][d_q][b]) for b in range(A) if b != d_q), default=1.0)
            if min_hl > 0.12 * max(1e-12, max_hh):
                chosen_n0 = 24
    res = certify_R252(
        model, risk, y_seq, s_min, s_max, budget_ms=budget_ms, N_interior=N_interior,
        verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
        enable_route1_selective_mask=enable_route1_selective_mask,
        enable_route2_cross_seg_reuse=enable_route2_cross_seg_reuse,
        enable_witness=enable_witness,
        enable_selective_spatial=True,
        enable_adaptive_noaff=True,
        force_noaff=False,
        init_N=chosen_n0,
        method_label=method_label,
    )
    return res


def certify_R253_triggered(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    budget_ms: float = 5000.0,
    N_interior: int = 32,
    trig_rel_margin: float = 0.005,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
    method_label: str = "AdaCert_R253_Triggered",
) -> Dict[str, Any]:
    """
    R253 Deployable Conditional Certification Policy:
    Stage 0 (< 2ms f64 pre-screen): Evaluates outward-rounded f64 point DP at (s_min, s_nom=1.0, s_max)
    on coarse N=24 localized partitions.
    - If all three points certify identically (decision >= 0) with minimum normalized margin
      H_lo / |H_hi| >= trig_rel_margin, fast-skip MPFR-128 (`FAST_SKIP_CONFIDENT`).
    - Otherwise (tight/ambiguous/conflicting), trigger full MPFR-128 `certify_R253` so scarce
      certification + witness search budget concentrates on decision-critical windows.
    """
    t0 = time.perf_counter()
    m_dict = model.to_dict()
    loss = risk.loss
    A = len(loss)
    s_nom = 1.0 if (s_min <= 1.0 <= s_max) else 0.5 * (s_min + s_max)
    pts = [s_min, s_nom, s_max] if s_max > s_min else [s_min]
    pu_q, pv_q = api.make_localized_partitions_f64(y_seq, m_dict, s_min, s_max, 28)
    pt_decs = []
    min_rel = 1e300
    for sp in pts:
        rp = api.search_point_f64(
            y_seq, m_dict, loss, pu_q, pv_q, sp,
            dp_flags=R252_DP_ALL, aff_step_mask=0, aff_mode_mask=0, want_contrib=False,
        )
        if rp["status"] != api.R252_OK or not rp["certified"]:
            pt_decs.append(-1)
            min_rel = 0.0
            break
        d_s = int(rp["decision"])
        pt_decs.append(d_s)
        rel_s = min(
            (float(rp["H_lo"][d_s][b]) / max(1e-300, abs(float(rp["H_hi"][d_s][b]))) for b in range(A) if b != d_s),
            default=1.0,
        )
        if rel_s < min_rel:
            min_rel = rel_s

    pre_ms = (time.perf_counter() - t0) * 1000.0
    if len(set(pt_decs)) == 1 and pt_decs[0] >= 0 and min_rel >= trig_rel_margin:
        return {
            "method": method_label,
            "status": "FAST_SKIP_CONFIDENT",
            "certified": False,
            "verified": False,
            "triggered_mpfr": False,
            "decision": int(pt_decs[0]),
            "decisions": [],
            "n_segments": 0,
            "search_ms": pre_ms,
            "verify_ms": 0.0,
            "total_ms": pre_ms,
            "wall_ms": pre_ms,
            "reason": "f64_3pt_cleared_trigger_margin",
        }
    rem_budget = max(80.0, budget_ms - pre_ms)
    res = certify_R253(
        model, risk, y_seq, s_min, s_max, budget_ms=rem_budget, N_interior=N_interior,
        verifier_mode=verifier_mode, mpfr_prec=mpfr_prec, method_label=method_label,
    )
    res["triggered_mpfr"] = True
    res["total_ms"] = float(res["total_ms"]) + pre_ms
    res["wall_ms"] = res["total_ms"]
    res["search_ms"] = float(res["search_ms"]) + pre_ms
    return res


def evaluate_decisions_with_review(
    records: Sequence[Dict[str, Any]],
    y_true_list: Sequence[int],
    L_FN: float = 5.0,
    L_FP: float = 1.0,
    c_rev: float = 0.25,
    eps_rev: float = 0.0,
    light_override_preds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Unified non-double-counting Operational Decision Loss Formula (R253):
    avg_loss = (L_FP * FP + L_FN * FN + c_rev * N_rev + residual_error_cost) / N_total
    - Executed automatically (`CERTIFIED_CONSTANT`, `FAST_SKIP_CONFIDENT`, `POINT_ONLY`): incurs L(dec, y_true).
    - Routed to Human Review / Extra Measurement (`INCONSISTENT`, `ABSTAIN`, `REVIEW_BAND`):
      incurs c_rev + residual error cost (eps_rev * L_err, OR actual light_override_preds error if supplied).
    """
    n_tot = len(records)
    tp = fp = tn = fn = n_rev = 0
    resid_cost = 0.0
    resid_errors = 0
    for idx, (rec, y) in enumerate(zip(records, y_true_list)):
        st = rec["status"]
        dec = int(rec["decision"])
        if st in ("INCONSISTENT", "ABSTAIN", "REVIEW_BAND") or dec not in (0, 1):
            n_rev += 1
            if light_override_preds is not None:
                pred_r = int(light_override_preds[idx])
                if pred_r != y:
                    resid_errors += 1
                    resid_cost += (L_FN if y == 1 else L_FP)
            else:
                resid_cost += float(eps_rev) * (L_FN if y == 1 else L_FP)
        else:
            if dec == 1 and y == 1:
                tp += 1
            elif dec == 1 and y == 0:
                fp += 1
            elif dec == 0 and y == 0:
                tn += 1
            else:
                fn += 1
    tot_cost = L_FP * fp + L_FN * fn + c_rev * n_rev + resid_cost
    return {
        "n_windows": n_tot,
        "TP_auto": tp,
        "FP_auto": fp,
        "TN_auto": tn,
        "FN_auto": fn,
        "n_reviewed": n_rev,
        "review_rate": n_rev / max(1, n_tot),
        "auto_error_cost": float(L_FP * fp + L_FN * fn),
        "review_fee_cost": float(c_rev * n_rev),
        "residual_error_cost": float(resid_cost),
        "residual_errors_if_measured": resid_errors,
        "total_loss": float(tot_cost),
        "avg_loss_per_window": float(tot_cost / max(1, n_tot)),
    }
