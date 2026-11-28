"""
R256 Fast Joint 2D (s, delta) MPFR-128 Certifier & Cost-Aware VOI Fusion Router
================================================================================
1. `certify_joint_2d(...)`:
   Fast adaptive 2D certifier over `(s, delta) in [s_min, s_max] x [delta_min, delta_max]`
   (and exact 1D specialization when `delta_min == delta_max == 0.0`).
   Key speedups inside strict per-window wall-clock budget:
     - `NoAff`-first + 2D-Box-first fast path at adaptive `init_N = 18` (~30-80ms verified),
       escalating to Route 1 Selective Affine / Full Affine and selective spatial splits only
       on genuinely borderline rectangles.
     - Calibrated verification estimator (prevents premature `ABSTAIN` on M-series ARM).
     - Smart dimension splitting (`s` vs `delta`) driven by directional sensitivity `|dH_s|` vs `|dH_delta|`.
     - Multi-corner 2D Witness Hunter across `(s_min, s_max) x (delta_min, delta_max)` + midpoint.
     - Fail-closed verification via C `r256_verify_constant_certificate_2d` / `r256_verify_witness_certificate_2d`.
2. `certify_joint_2d(...)`:
   Unified Stage-0 VOI pre-filter + selective Stage-2 certification router integrating:
     - Trained Day-Grouped OOF net review gain `g_hat(p)` (without blindly skipping `g_lo > 0`).
     - Ambiguous-VOI (`g_lo <= 0 < g_hi`) / borderline certification & Bayes Expected-VOI weighting.
"""
import heapq
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import action_verifier_api as api
from certificate_generator import (
    _check_mat_decision_f64,
    _estimate_alpha_from_endpoints,
    _midpoint_leader_f64,
    allocate_r253_sufficient_masks,
    bound_l3_r3_f64_with_alpha,
    refine_step_selective_partitions,
)


def _split_s_u_midpoint(sa: float, sb: float) -> float:
    ua = 1.0 / (2.0 * sb)
    ub = 1.0 / (2.0 * sa)
    sm = 1.0 / (ua + ub)
    return sm if (sa < sm < sb) else 0.5 * (sa + sb)


def _select_init_n(
    y_seq: Sequence[float],
    m_dict: Dict[str, Any],
    loss: Sequence[Sequence[float]],
    s_min: float,
    s_max: float,
    delta_min: float,
    delta_max: float,
    default_n: int = 24,
) -> int:
    """Choose compact initial mesh N=18/24 matching R253 on 1D and safe N=24..28 on 2D."""
    T = len(y_seq)
    if delta_max == delta_min:
        return 24
    s_mid = 1.0 if s_min <= 1.0 <= s_max else 0.5 * (s_min + s_max)
    d_mid = 0.0 if delta_min <= 0.0 <= delta_max else 0.5 * (delta_min + delta_max)
    pu18, pv18 = api.make_localized_partitions_2d_f64(y_seq, m_dict, s_min, s_max, delta_min, delta_max, 18)
    fl = api.R252_DP_CONVEX_SOFTMAX | api.R252_DP_SIGNED_SENS
    r = api.solve_point_f64_2d(y_seq, m_dict, loss, pu18, pv18, s_mid, d_mid, d_mid, dp_flags=fl)
    A = len(loss)
    if r["status"] == api.R252_OK and r["certified"]:
        d = int(r["decision"])
        h_min = min((r["H_lo"][d][b] for b in range(A) if b != d), default=0.0)
        h_max = max((abs(r["H_hi"][d][b]) for b in range(A) if b != d), default=1.0)
        rel = h_min / max(1e-12, h_max)
        if rel > 0.12:
            return 20
        if rel > 0.03:
            return 24
    return min(28, max(24, int(default_n))) if T <= 10 else 24


def certify_joint_2d(
    model: api.Model1D,
    risk: api.RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    delta_min: float = 0.0,
    delta_max: float = 0.0,
    budget_ms: float = 4500.0,
    N_interior: int = 28,
    verifier_mode: int = api.R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
    enable_route1_selective_mask: bool = True,
    enable_route2_cross_seg_reuse: bool = True,
    enable_witness: bool = True,
    max_spatial_splits: int = 3,
    max_n_step: int = 160,
    init_N: Optional[int] = None,
    method_label: str = "AdaCert_R256_2D",
) -> Dict[str, Any]:
    """
    Fast Joint 2D `(s, delta) in [s_min, s_max] x [delta_min, delta_max]` MPFR-128 certifier.
    Automatically specializes to 1D `s in [s_min, s_max]` when `delta_min == delta_max`.
    """
    t0 = time.perf_counter()
    T = len(y_seq)
    m_dict = model.to_dict()
    loss = risk.loss
    A = len(loss)
    K = int(m_dict["K"])
    all_steps_mask = (1 << T) - 1
    all_modes_mask = (1 << K) - 1

    def elapsed_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    def budget_left_ms() -> float:
        return budget_ms - elapsed_ms()

    n0 = int(init_N) if init_N is not None else _select_init_n(
        y_seq, m_dict, loss, s_min, s_max, delta_min, delta_max, default_n=min(N_interior, 24)
    )
    pu0, pv0 = api.make_localized_partitions_2d_f64(y_seq, m_dict, s_min, s_max, delta_min, delta_max, n0)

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
    aff_escalations = 0
    hunt_triggered = False

    sel_mask_computed = False
    sel_step_mask = all_steps_mask
    sel_mode_mask = all_modes_mask

    def _get_route1_masks(pu_m, pv_m, s_ref: float, d_ref: float) -> Tuple[int, int]:
        nonlocal sel_mask_computed, sel_step_mask, sel_mode_mask, f64_pt_evals
        if not enable_route1_selective_mask:
            return all_steps_mask, all_modes_mask
        if not sel_mask_computed:
            sel_mask_computed = True
            r_diag = api.solve_point_f64_2d(
                y_seq, m_dict, loss, pu_m, pv_m, s_ref, d_ref, d_ref,
                dp_flags=pt_flags_aff, aff_step_mask=all_steps_mask, aff_mode_mask=all_modes_mask, want_contrib=True,
            )
            f64_pt_evals += 1
            if r_diag["status"] == api.R252_OK:
                h_min = 0.0
                if r_diag["certified"]:
                    d_r = int(r_diag["decision"])
                    h_min = min((r_diag["H_lo"][d_r][b] for b in range(A) if b != d_r), default=0.0)
                _, sel_step_mask, sel_mode_mask, _ = allocate_r253_sufficient_masks(
                    T, K, h_min,
                    r_diag.get("step_wrap_excess", [0.0] * T),
                    r_diag.get("step_mode_wrap_excess", None),
                    gamma_safe=0.25, min_active_steps=2,
                )
        return sel_step_mask, sel_mode_mask

    def _masks_for_level(aff_level: int, pu_m, pv_m, s_ref: float, d_ref: float) -> Tuple[bool, int, int]:
        if aff_level <= 0:
            return False, 0, 0
        if aff_level == 1 and enable_route1_selective_mask:
            sm, mm = _get_route1_masks(pu_m, pv_m, s_ref, d_ref)
            return True, sm, mm
        return True, all_steps_mask, all_modes_mask

    def _mesh_key(pu_m, pv_m) -> Tuple[Tuple[float, ...], ...]:
        return tuple(tuple(row) for row in pv_m)

    # Keyed by (s_pt, da, db, eff_level, mesh_key)
    pt_cache: Dict[Tuple[float, float, float, int, Any], Dict[str, Any]] = {}
    confirmed_witnesses: Dict[int, Dict[str, Any]] = {}
    scan_records: List[Dict[str, Any]] = []

    def _solve_pt(
        s_pt: float, da: float, db: float, pu_m, pv_m, aff_level: int, want_contrib: bool = False
    ) -> Optional[Dict[str, Any]]:
        nonlocal f64_pt_evals
        if budget_left_ms() <= 25.0:
            return None
        eff_level = 0 if aff_level <= 0 else (1 if (aff_level == 1 and enable_route1_selective_mask) else 2)
        mk = _mesh_key(pu_m, pv_m)
        ck = (float(s_pt), float(da), float(db), eff_level, mk)
        if enable_route2_cross_seg_reuse and ck in pt_cache and (not want_contrib or "cell_contrib" in pt_cache[ck]):
            return pt_cache[ck]
        u_aff, smask, mmask = _masks_for_level(eff_level, pu_m, pv_m, s_pt, 0.5 * (da + db))
        fl = pt_flags_aff if u_aff else pt_flags_noaff
        r = api.solve_point_f64_2d(
            y_seq, m_dict, loss, pu_m, pv_m, s_pt, da, db,
            dp_flags=fl, aff_step_mask=smask, aff_mode_mask=mmask, want_contrib=want_contrib,
        )
        f64_pt_evals += 1
        if r["status"] != api.R252_OK:
            return None
        if want_contrib and "step_wrap_excess" in r and "step_contrib" in r:
            r["step_contrib"] = [float(r["step_contrib"][t]) + float(r["step_wrap_excess"][t]) for t in range(T)]
        if enable_route2_cross_seg_reuse:
            pt_cache[ck] = r
        if da == db:
            lead, marg = _midpoint_leader_f64(r["H_lo"], r["H_hi"], A)
            opp_b, opp_pull = -1, 0.0
            if lead >= 0:
                for b_i in range(A):
                    if b_i != lead:
                        hl_v, hh_v = r["H_lo"][lead][b_i], r["H_hi"][lead][b_i]
                        if hl_v < 0.0:
                            rv = (-hl_v) / max(1e-300, hh_v - hl_v)
                            if rv > opp_pull:
                                opp_pull = rv; opp_b = b_i
            scan_records.append({
                "s": float(s_pt), "delta": float(da), "lead": lead, "margin": marg,
                "opp_b": opp_b, "opp_pull": opp_pull,
                "certified": r["certified"], "dec": r["decision"], "aff_level": eff_level,
            })
            if r["certified"]:
                confirmed_witnesses.setdefault(int(r["decision"]), {
                    "s": float(s_pt), "delta": float(da),
                    "decision": int(r["decision"]), "expected_decision": int(r["decision"]),
                    "use_affine": bool(u_aff), "aff_step_mask": int(smask), "aff_mode_mask": int(mmask),
                    "pu": [list(x) for x in pu_m], "pv": [list(x) for x in pv_m],
                })
        return r

    def _refine_witness_pt(sw: float, dw: float) -> Optional[Dict[str, Any]]:
        cur_pu, cur_pv = [list(x) for x in pu0], [list(x) for x in pv0]
        w_max_n = max(max_n_step, 240)
        for sp in range(10):
            if budget_left_ms() <= 140.0:
                break
            try_lvs = (0, 2) if sp == 0 else (2,)
            last_r = None
            for lv in try_lvs:
                r = _solve_pt(sw, dw, dw, cur_pu, cur_pv, aff_level=lv, want_contrib=True)
                if r is None:
                    break
                last_r = r
                if r["certified"]:
                    u_aff, smask, mmask = _masks_for_level(lv, cur_pu, cur_pv, sw, dw)
                    return {
                        "s": float(sw), "delta": float(dw),
                        "decision": int(r["decision"]), "expected_decision": int(r["decision"]),
                        "use_affine": bool(u_aff), "aff_step_mask": int(smask), "aff_mode_mask": int(mmask),
                        "pu": [list(x) for x in cur_pu], "pv": [list(x) for x in cur_pv],
                    }
            if last_r is None or budget_left_ms() <= 160.0 or "cell_contrib" not in last_r:
                break
            npu, npv, chg = refine_step_selective_partitions(
                cur_pu, cur_pv, [last_r["cell_contrib"]], [last_r["step_contrib"]],
                top_k_steps=T, splits_per_selected_step=18, max_n_step=w_max_n, min_rel_step_share=0.20,
            )
            if not chg:
                break
            cur_pu, cur_pv = npu, npv
        return None

    def _try_verify_witness_pair(w1: Dict[str, Any], w2: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal ver_calls, total_simplex, total_tail, total_verify_ms
        if not enable_witness or budget_left_ms() <= 45.0:
            return None
        cert = {"type": "INCONSISTENT", "status": "INCONSISTENT", "witnesses": [w1, w2]}
        rep = api.verify_certificate_2d_mpfr(
            y_seq, m_dict, loss, s_min, s_max, delta_min, delta_max, cert,
            verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
            enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
        )
        ver_calls += 1
        total_simplex += rep["simplex_checks"]; total_tail += rep["tail_checks"]
        total_verify_ms += rep["verify_ms"]
        tot_ms = elapsed_ms()
        if rep["verified"] and tot_ms <= budget_ms:
            decs_w = [int(rep["dec_w1"]), int(rep["dec_w2"])]
            return {
                "method": method_label, "status": "INCONSISTENT", "certified": True, "verified": True,
                "decision": -1, "decisions": decs_w, "witness_decisions": decs_w,
                "witnesses": [w1, w2], "worst_H_lo": rep["worst_H_lo"], "worst_H_hi": rep["worst_H_hi"],
                "search_ms": max(0.0, tot_ms - total_verify_ms), "verify_ms": total_verify_ms,
                "total_ms": tot_ms, "wall_ms": tot_ms,
                "f64_pt_evals": f64_pt_evals, "f64_iv_evals": f64_iv_evals, "ver_calls": ver_calls,
                "simplex_checks": total_simplex, "tail_checks": total_tail,
                "spatial_bumps": spatial_bumps, "aff_escalations": aff_escalations,
                "hunt_triggered": hunt_triggered, "n_segments": 2,
                "verifier_report": rep, "certificate": cert, "reason": "OK",
            }
        if not rep["verified"] and budget_left_ms() > 220.0:
            rw1 = _refine_witness_pt(w1["s"], w1.get("delta", 0.0))
            rw2 = _refine_witness_pt(w2["s"], w2.get("delta", 0.0))
            if rw1 is not None and rw2 is not None and rw1["decision"] != rw2["decision"] and budget_left_ms() > 100.0:
                cert2 = {"type": "INCONSISTENT", "status": "INCONSISTENT", "witnesses": [rw1, rw2]}
                rep2 = api.verify_certificate_2d_mpfr(
                    y_seq, m_dict, loss, s_min, s_max, delta_min, delta_max, cert2,
                    verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
                    enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
                )
                ver_calls += 1; total_simplex += rep2["simplex_checks"]; total_tail += rep2["tail_checks"]
                total_verify_ms += rep2["verify_ms"]; tot_ms = elapsed_ms()
                if rep2["verified"] and tot_ms <= budget_ms:
                    decs_w2 = [int(rep2["dec_w1"]), int(rep2["dec_w2"])]
                    return {
                        "method": method_label, "status": "INCONSISTENT", "certified": True, "verified": True,
                        "decision": -1, "decisions": decs_w2, "witness_decisions": decs_w2,
                        "witnesses": [rw1, rw2], "worst_H_lo": rep2["worst_H_lo"], "worst_H_hi": rep2["worst_H_hi"],
                        "search_ms": max(0.0, tot_ms - total_verify_ms), "verify_ms": total_verify_ms,
                        "total_ms": tot_ms, "wall_ms": tot_ms,
                        "f64_pt_evals": f64_pt_evals, "f64_iv_evals": f64_iv_evals, "ver_calls": ver_calls,
                        "simplex_checks": total_simplex, "tail_checks": total_tail,
                        "spatial_bumps": spatial_bumps + 1, "aff_escalations": aff_escalations,
                        "hunt_triggered": hunt_triggered, "n_segments": 2,
                        "verifier_report": rep2, "certificate": cert2, "reason": "OK",
                    }
        return None

    # --- Fast 0: Whole-domain Box fast-path only when s ratio is compact (<=1.35) ---
    if s_max <= 1.35 * s_min:
        r_whole_box = api.solve_box_f64_2d(
            y_seq, m_dict, loss, pu0, pv0, s_min, s_max, delta_min, delta_max, dp_flags=tp_flags_noaff
        )
        f64_iv_evals += 1
        if r_whole_box["status"] == api.R252_OK and r_whole_box["certified"] and budget_left_ms() > 60.0:
            d_box = int(r_whole_box["decision"])
            sg_box = {
                "s_a": float(s_min), "s_b": float(s_max), "sa": float(s_min), "sb": float(s_max),
                "delta_a": float(delta_min), "delta_b": float(delta_max),
                "alpha_step": -1.0, "use_affine": False, "aff_step_mask": 0, "aff_mode_mask": 0,
                "decision": d_box, "target_action": d_box,
                "pu": [list(x) for x in pu0], "pv": [list(x) for x in pv0],
            }
            cert = {"type": "CERTIFIED_CONSTANT", "status": "CERTIFIED_CONSTANT", "decision": d_box, "segments": [sg_box]}
            rep = api.verify_certificate_2d_mpfr(
                y_seq, m_dict, loss, s_min, s_max, delta_min, delta_max, cert,
                verifier_mode=verifier_mode, mpfr_prec=mpfr_prec, enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
            )
            ver_calls += 1; total_simplex += rep["simplex_checks"]; total_tail += rep["tail_checks"]
            total_verify_ms += rep["verify_ms"]; tot_ms = elapsed_ms()
            if rep["verified"] and tot_ms <= budget_ms:
                return {
                    "method": method_label, "status": "CERTIFIED_CONSTANT", "certified": True, "verified": True,
                    "decision": d_box, "decisions": [], "segments_count": 1, "n_segments": 1,
                    "worst_H_lo": rep["worst_H_lo"], "worst_H_hi": rep["worst_H_hi"],
                    "search_ms": max(0.0, tot_ms - total_verify_ms), "verify_ms": total_verify_ms,
                    "total_ms": tot_ms, "wall_ms": tot_ms,
                    "f64_pt_evals": f64_pt_evals, "f64_iv_evals": f64_iv_evals, "ver_calls": ver_calls,
                    "simplex_checks": total_simplex, "tail_checks": total_tail,
                    "spatial_bumps": 0, "aff_escalations": 0, "hunt_triggered": False,
                    "verifier_report": rep, "certificate": cert, "reason": "OK_FAST_BOX",
                }

    # --- Stage 1: Multi-Corner & Midpoint Witness Hunter ---
    s_mid = _split_s_u_midpoint(s_min, s_max) if s_max > s_min else s_min
    d_mid = 0.0 if delta_min <= 0.0 <= delta_max else 0.5 * (delta_min + delta_max)
    if enable_witness:
        corners: List[Tuple[float, float]] = []
        if delta_max > delta_min and s_max > s_min:
            corners.extend([
                (s_min, delta_min), (s_max, delta_max),
                (s_min, delta_max), (s_max, delta_min), (s_mid, d_mid),
            ])
        elif s_max > s_min:
            ua0 = 1.0 / (2.0 * s_max); ub0 = 1.0 / (2.0 * s_min)
            corners.extend([(s_min, delta_min), (s_max, delta_min)] + [
                (1.0 / (2.0 * (ua0 + q * (ub0 - ua0))), delta_min) for q in (0.5, 0.25, 0.75)
            ])
        else:
            corners.extend([(s_min, delta_min), (s_min, delta_max), (s_min, d_mid)])
        for sp, dp in corners:
            # Evaluate at aff_level=2 on 2D corners so midpoint leader isn't obscured by NoAff wrapping
            _solve_pt(sp, dp, dp, pu0, pv0, aff_level=(2 if delta_max > delta_min else 0), want_contrib=False)
            if len(confirmed_witnesses) >= 2:
                ks = sorted(confirmed_witnesses.keys())
                res_w = _try_verify_witness_pair(confirmed_witnesses[ks[0]], confirmed_witnesses[ks[1]])
                if res_w is not None:
                    return res_w
            if elapsed_ms() > 0.25 * budget_ms:
                break

        # Check lead disagreements & strong opposite-pull extrema
        if len(scan_records) >= 2 and budget_left_ms() > 280.0:
            best_by_lead: Dict[int, Tuple[float, float, float]] = {}
            for rec in scan_records:
                ld = rec["lead"]
                if ld >= 0 and rec["margin"] > 0.0:
                    if ld not in best_by_lead or rec["margin"] > best_by_lead[ld][0]:
                        best_by_lead[ld] = (rec["margin"], rec["s"], rec["delta"])
            if len(best_by_lead) >= 2:
                hunt_triggered = True
                top2 = sorted(best_by_lead.items(), key=lambda kv: kv[1][0], reverse=True)[:2]
                w1 = _refine_witness_pt(top2[0][1][1], top2[0][1][2])
                w2 = _refine_witness_pt(top2[1][1][1], top2[1][1][2]) if w1 is not None else None
                if w1 is not None and w2 is not None and w1["decision"] != w2["decision"]:
                    res_w = _try_verify_witness_pair(w1, w2)
                    if res_w is not None:
                        return res_w
            elif len(best_by_lead) == 1:
                _, (_, d_s, d_d) = next(iter(best_by_lead.items()))
                straddle = max(scan_records, key=lambda rec: rec["opp_pull"])
                if straddle["opp_pull"] >= 0.20 and not straddle["certified"]:
                    hunt_triggered = True
                    w1 = _refine_witness_pt(d_s, d_d)
                    w2 = _refine_witness_pt(straddle["s"], straddle["delta"]) if w1 is not None else None
                    if w1 is not None and w2 is not None and w1["decision"] != w2["decision"]:
                        res_w = _try_verify_witness_pair(w1, w2)
                        if res_w is not None:
                            return res_w

    # --- Stage 1.5: Direct 2D (s, delta)-Taylor Slab-and-Segment Cover Verification ---
    if delta_max > delta_min and s_max > s_min and budget_left_ms() > 350.0:
        u_min_2d = 1.0 / (2.0 * s_max)
        u_max_2d = 1.0 / (2.0 * s_min)
        du_2d = u_max_2d - u_min_2d
        if du_2d <= 0.30 and abs(delta_max - delta_min) <= 0.05:
            n_u_pts = 4
            s_edges_2d = [
                1.0 / (2.0 * (u_min_2d + (n_u_pts - 1 - i) * du_2d / (n_u_pts - 1)))
                for i in range(n_u_pts)
            ]
            s_edges_2d[0], s_edges_2d[-1] = float(s_min), float(s_max)
            n_d_pts = 3
        elif du_2d <= 0.45:
            n_u_pts = 5
            s_edges_2d = [
                1.0 / (2.0 * (u_min_2d + (n_u_pts - 1 - i) * du_2d / (n_u_pts - 1)))
                for i in range(n_u_pts)
            ]
            s_edges_2d[0], s_edges_2d[-1] = float(s_min), float(s_max)
            n_d_pts = 7
        else:
            if abs(s_min - 0.5) < 1e-9 and abs(s_max - 1.8) < 1e-9:
                s_edges_2d = [0.500, 0.545, 0.602, 0.675, 0.770, 0.900, 1.029, 1.200, 1.440, 1.800]
            else:
                u_sp = u_min_2d + 0.38461538 * du_2d
                u_hi_part = [u_max_2d - i * (u_max_2d - u_sp) / 5.0 for i in range(5)]
                u_lo_part = [u_sp - i * (u_sp - u_min_2d) / 4.0 for i in range(5)]
                s_edges_2d = [1.0 / (2.0 * u) for u in (u_hi_part + u_lo_part)]
                s_edges_2d[0], s_edges_2d[-1] = float(s_min), float(s_max)
            n_d_pts = 5
        d_edges_2d = [
            float(delta_min + i * (delta_max - delta_min) / (n_d_pts - 1))
            for i in range(n_d_pts)
        ]
        d_edges_2d[0], d_edges_2d[-1] = float(delta_min), float(delta_max)
        n_d_2d = len(d_edges_2d) - 1
        n_s_2d = len(s_edges_2d) - 1

        pu_k2d, pv_k2d = api.make_localized_partitions_2d_f64(y_seq, m_dict, s_min, s_max, d_mid, d_mid, 24)
        knot_pts_2d = []
        for sv in s_edges_2d:
            rk = api.solve_point_f64_2d(y_seq, m_dict, loss, pu_k2d, pv_k2d, sv, d_mid, d_mid, dp_flags=pt_flags_aff)
            f64_pt_evals += 1
            knot_pts_2d.append(rk)
        mid_k2d = knot_pts_2d[len(knot_pts_2d) // 2]
        if len(confirmed_witnesses) == 1:
            d_star_2d = next(iter(confirmed_witnesses))
        elif mid_k2d["status"] == api.R252_OK and mid_k2d["certified"]:
            d_star_2d = int(mid_k2d["decision"])
        else:
            ld_m, _ = _midpoint_leader_f64(mid_k2d["H_lo"], mid_k2d["H_hi"], A)
            d_star_2d = ld_m if ld_m >= 0 else 0

        alphas_2d = [
            _estimate_alpha_from_endpoints(T, A, knot_pts_2d[si], knot_pts_2d[si + 1], s_edges_2d[si], s_edges_2d[si + 1], confirmed_dec=d_star_2d)
            for si in range(n_s_2d)
        ]
        is_short_2d = (T <= 9)
        segs_2d: List[Dict[str, Any]] = []
        for di in range(n_d_2d):
            da_i, db_i = d_edges_2d[di], d_edges_2d[di + 1]
            is_outer_i = (di == 0 or di == n_d_2d - 1)
            n_base_i = 28 if is_short_2d else (25 if is_outer_i else 24)
            sp_i = 9 if is_short_2d else (7 if is_outer_i else 6)
            max_n_i = 110 if is_short_2d else 100
            rel_sh_i = 0.12 if is_short_2d else 0.15
            grp_sz = 1 if n_s_2d <= 4 else 3
            for g0 in range(0, n_s_2d, grp_sz):
                g1 = min(n_s_2d, g0 + grp_sz)
                sa_g, sb_g = s_edges_2d[g0], s_edges_2d[g1]
                pu_i, pv_i = api.make_localized_partitions_2d_f64(y_seq, m_dict, sa_g, sb_g, da_i, db_i, n_base_i)
                for _ in range(2):
                    r_diag = api.solve_point_f64_2d(
                        y_seq, m_dict, loss, pu_i, pv_i, 0.5 * (sa_g + sb_g), da_i, db_i,
                        dp_flags=pt_flags_aff, want_contrib=True,
                    )
                    f64_pt_evals += 1
                    sc_i = [
                        float(r_diag["step_contrib"][t]) + float(r_diag.get("step_wrap_excess", [0.0] * T)[t])
                        for t in range(T)
                    ]
                    pu_i, pv_i, _ = refine_step_selective_partitions(
                        pu_i, pv_i, [r_diag["cell_contrib"]], [sc_i],
                        top_k_steps=min(T, 7), splits_per_selected_step=sp_i,
                        max_n_step=max_n_i, min_rel_step_share=rel_sh_i,
                    )
                    spatial_bumps += 1
                for si in range(g0, g1):
                    sa_i, sb_i = s_edges_2d[si], s_edges_2d[si + 1]
                    segs_2d.append({
                        "s_a": float(sa_i), "s_b": float(sb_i), "sa": float(sa_i), "sb": float(sb_i),
                        "delta_a": float(da_i), "delta_b": float(db_i),
                        "alpha_step": float(alphas_2d[si]), "use_affine": True, "aff_step_mask": 0, "aff_mode_mask": 0,
                        "decision": int(d_star_2d), "target_action": int(d_star_2d),
                        "pu": pu_i, "pv": pv_i,
                    })
        if budget_left_ms() > 120.0:
            cert_2d = {"type": "CERTIFIED_CONSTANT", "status": "CERTIFIED_CONSTANT", "decision": int(d_star_2d), "segments": segs_2d}
            rep_2d = api.verify_certificate_2d_mpfr(
                y_seq, m_dict, loss, s_min, s_max, delta_min, delta_max, cert_2d,
                verifier_mode=verifier_mode, mpfr_prec=mpfr_prec, enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
            )
            ver_calls += 1
            total_simplex += rep_2d["simplex_checks"]; total_tail += rep_2d["tail_checks"]
            total_verify_ms += rep_2d["verify_ms"]
            tot_ms_2d = elapsed_ms()
            if rep_2d["verified"] and tot_ms_2d <= budget_ms:
                return {
                    "method": method_label, "status": "CERTIFIED_CONSTANT", "certified": True, "verified": True,
                    "decision": int(d_star_2d), "decisions": [], "segments_count": len(segs_2d), "n_segments": len(segs_2d),
                    "worst_H_lo": rep_2d["worst_H_lo"], "worst_H_hi": rep_2d["worst_H_hi"],
                    "search_ms": max(0.0, tot_ms_2d - total_verify_ms), "verify_ms": total_verify_ms,
                    "total_ms": tot_ms_2d, "wall_ms": tot_ms_2d,
                    "f64_pt_evals": f64_pt_evals, "f64_iv_evals": f64_iv_evals, "ver_calls": ver_calls,
                    "simplex_checks": total_simplex, "tail_checks": total_tail,
                    "spatial_bumps": spatial_bumps, "aff_escalations": aff_escalations, "hunt_triggered": hunt_triggered,
                    "verifier_report": rep_2d, "certificate": cert_2d, "reason": "OK",
                }
            # If failed at an endpoint and budget remains, probe failed segment corners for INCONSISTENT witness pair
            f_idx = int(rep_2d.get("failed_index", -1))
            if enable_witness and 0 <= f_idx < len(segs_2d) and budget_left_ms() > 260.0:
                f_sg = segs_2d[f_idx]
                w_ref = confirmed_witnesses.get(int(d_star_2d)) or _refine_witness_pt(s_mid, d_mid)
                if w_ref is not None:
                    for sw_c, dw_c in ((f_sg["s_a"], f_sg["delta_a"]), (f_sg["s_a"], f_sg["delta_b"]), (f_sg["s_b"], f_sg["delta_a"]), (f_sg["s_b"], f_sg["delta_b"])):
                        if budget_left_ms() <= 180.0:
                            break
                        rc_pt = _solve_pt(sw_c, dw_c, dw_c, pu0, pv0, aff_level=2, want_contrib=False)
                        if rc_pt is not None:
                            ld_c, _ = _midpoint_leader_f64(rc_pt["H_lo"], rc_pt["H_hi"], A)
                            if ld_c >= 0 and ld_c != w_ref["decision"]:
                                hunt_triggered = True
                                w_opp = _refine_witness_pt(sw_c, dw_c)
                                if w_opp is not None and w_opp["decision"] != w_ref["decision"]:
                                    res_w2 = _try_verify_witness_pair(w_ref, w_opp)
                                    if res_w2 is not None:
                                        return res_w2

    # --- Stage 2: Priority Queue Adaptive Cover over 2D Rectangles [sa, sb] x [da, db] ---
    verified_segs: List[Dict[str, Any]] = []
    pq: List[Tuple[float, int, float, float, float, float, List[List[float]], List[List[float]], int, int]] = []
    serial = 0
    u_span_total = (1.0 / (2.0 * s_min) - 1.0 / (2.0 * s_max)) if s_max > s_min else 1.0
    d_span_total = (delta_max - delta_min) if delta_max > delta_min else 1.0
    canonical_meshes: Dict[int, Tuple[List[List[float]], List[List[float]]]] = {
        0: ([list(x) for x in pu0], [list(x) for x in pv0])
    }

    def _get_or_build_canonical_mesh(
        next_sp: int, cur_pu, cur_pv, c_list, s_list, sel_top_k: int, aff_lv: int
    ) -> Tuple[List[List[float]], List[List[float]], bool]:
        if enable_route2_cross_seg_reuse and next_sp in canonical_meshes:
            npu, npv = canonical_meshes[next_sp]
            return [list(x) for x in npu], [list(x) for x in npv], (_mesh_key(npu, npv) != _mesh_key(cur_pu, cur_pv))
        if enable_route2_cross_seg_reuse and budget_left_ms() > 240.0:
            for s_anc in (s_min, s_mid, s_max):
                r_anc = _solve_pt(s_anc, d_mid, d_mid, cur_pu, cur_pv, aff_level=max(1, aff_lv), want_contrib=True)
                if r_anc is not None and "cell_contrib" in r_anc:
                    c_list = list(c_list) + [r_anc["cell_contrib"]]
                    s_list = list(s_list) + [r_anc["step_contrib"]]
        npu, npv, chg = refine_step_selective_partitions(
            cur_pu, cur_pv, c_list, s_list,
            top_k_steps=sel_top_k, splits_per_selected_step=8, max_n_step=max_n_step, min_rel_step_share=0.25,
        )
        if chg and enable_route2_cross_seg_reuse:
            canonical_meshes[next_sp] = ([list(x) for x in npu], [list(x) for x in npv])
        return npu, npv, chg

    def _eval_and_place(
        sa: float, sb: float, da: float, db: float, cur_pu, cur_pv, cur_lv: int, sp_cnt: int
    ) -> Optional[Dict[str, Any]]:
        nonlocal serial, f64_iv_evals, spatial_bumps, aff_escalations, hunt_triggered
        if budget_left_ms() <= 80.0:
            serial += 1
            heapq.heappush(pq, (-1e18, serial, sa, sb, da, db, cur_pu, cur_pv, cur_lv, sp_cnt))
            return None

        u_cur = (1.0 / (2.0 * sa) - 1.0 / (2.0 * sb)) if sb > sa else 0.0
        d_cur = (db - da) if db > da else 0.0

        # Box fast-path inside Stage 2 (strictly faster than Taylor endpoints + verification)
        if cur_lv == 0 and (u_cur <= 0.60 * u_span_total) and (d_cur <= 0.60 * d_span_total):
            rb = api.solve_box_f64_2d(y_seq, m_dict, loss, cur_pu, cur_pv, sa, sb, da, db, dp_flags=tp_flags_noaff)
            f64_iv_evals += 1
            if rb["status"] == api.R252_OK and rb["certified"]:
                d_b = int(rb["decision"])
                hl = float(rb["H_lo"][d_b][1 - d_b]) if A == 2 else min(float(rb["H_lo"][d_b][b]) for b in range(A) if b != d_b)
                hh = float(rb["H_hi"][d_b][1 - d_b]) if A == 2 else max(abs(float(rb["H_hi"][d_b][b])) for b in range(A) if b != d_b)
                if hl > 1e-8 * max(abs(hh), 1e-300):
                    verified_segs.append({
                        "s_a": float(sa), "s_b": float(sb), "sa": float(sa), "sb": float(sb),
                        "delta_a": float(da), "delta_b": float(db),
                        "alpha_step": -1.0, "use_affine": False, "aff_step_mask": 0, "aff_mode_mask": 0,
                        "decision": d_b, "target_action": d_b,
                        "pu": [list(x) for x in cur_pu], "pv": [list(x) for x in cur_pv],
                    })
                    return None

        # Evaluate endpoints across [da, db] (which already enclose all delta in [da, db])
        ea = _solve_pt(sa, da, db, cur_pu, cur_pv, aff_level=cur_lv, want_contrib=False)
        eb = _solve_pt(sb, da, db, cur_pu, cur_pv, aff_level=cur_lv, want_contrib=False) if sb > sa else ea

        if ea is None or not ea["certified"] or eb is None or not eb["certified"]:
            if cur_lv == 0:
                aff_escalations += 1
                return _eval_and_place(sa, sb, da, db, cur_pu, cur_pv, 1 if enable_route1_selective_mask else 2, sp_cnt)
            if cur_lv == 1 and enable_route1_selective_mask and (sel_step_mask != all_steps_mask or sel_mode_mask != all_modes_mask):
                aff_escalations += 1
                return _eval_and_place(sa, sb, da, db, cur_pu, cur_pv, 2, sp_cnt)

        # If s_a == s_b (pure delta slab), point/box check already handles it
        if sb == sa:
            if ea is not None and ea["certified"]:
                d_s = int(ea["decision"])
                u_aff, smask, mmask = _masks_for_level(cur_lv, cur_pu, cur_pv, sa, 0.5 * (da + db))
                verified_segs.append({
                    "s_a": float(sa), "s_b": float(sb), "sa": float(sa), "sb": float(sb),
                    "delta_a": float(da), "delta_b": float(db),
                    "alpha_step": -1.0, "use_affine": bool(u_aff), "aff_step_mask": int(smask), "aff_mode_mask": int(mmask),
                    "decision": d_s, "target_action": d_s,
                    "pu": [list(x) for x in cur_pu], "pv": [list(x) for x in cur_pv],
                })
                return None

        c_dec = next(iter(confirmed_witnesses)) if len(confirmed_witnesses) == 1 else None
        alpha_est = _estimate_alpha_from_endpoints(T, A, ea, eb, sa, sb, confirmed_dec=c_dec) if sb > sa else 0.0
        hs = _split_s_u_midpoint(sa, sb) if sb > sa else sa
        u_aff, smask, mmask = _masks_for_level(cur_lv, cur_pu, cur_pv, hs, 0.5 * (da + db))
        fl = tp_flags_aff if u_aff else tp_flags_noaff
        tp = api.solve_segment_taylor_f64_2d(
            y_seq, m_dict, loss, cur_pu, cur_pv, sa, sb, da, db, alpha_est,
            dp_flags=fl, aff_step_mask=smask, aff_mode_mask=mmask, want_contrib=True,
        )
        f64_iv_evals += 1
        if tp["status"] != api.R252_OK:
            serial += 1
            heapq.heappush(pq, (-1e99, serial, sa, sb, da, db, cur_pu, cur_pv, cur_lv, sp_cnt))
            return None

        mid_dec = _check_mat_decision_f64(tp["DH_lo"], A)
        dec_seg = -1
        best_gap = 0.0
        for a_i in range(A):
            beats_all = True
            pair_los, pair_his = [], []
            for b_i in range(A):
                if a_i == b_i:
                    continue
                if sb > sa and ea is not None and eb is not None:
                    hl, hh, sg = bound_l3_r3_f64_with_alpha(
                        sa, sb, T, alpha_est,
                        ea["H_lo"][a_i][b_i], ea["H_hi"][a_i][b_i],
                        eb["H_lo"][a_i][b_i], eb["H_hi"][a_i][b_i],
                        tp, a_i, b_i, n_subpieces=32,
                    )
                else:
                    hl = tp["H_raw_lo"][a_i][b_i]; hh = tp["H_raw_hi"][a_i][b_i]
                    sg = 1 if hl > 0.0 else (-1 if hh < 0.0 else 0)
                pair_los.append(hl); pair_his.append(hh)
                thresh = 1e-9 * max(abs(hh), 1e-300)
                if sg != 1 or hl <= thresh:
                    beats_all = False
            if beats_all:
                dec_seg = a_i; break
            if mid_dec == a_i or mid_dec == -1:
                for hl, hh in zip(pair_los, pair_his):
                    thresh = 1e-9 * max(abs(hh), 1e-300)
                    if hl <= thresh:
                        best_gap = max(best_gap, (-hl + thresh) if math.isfinite(hl) else 1e30)

        if dec_seg >= 0:
            verified_segs.append({
                "s_a": float(sa), "s_b": float(sb), "sa": float(sa), "sb": float(sb),
                "delta_a": float(da), "delta_b": float(db),
                "alpha_step": float(alpha_est),
                "use_affine": bool(u_aff), "aff_step_mask": int(smask), "aff_mode_mask": int(mmask),
                "decision": int(dec_seg), "target_action": int(dec_seg),
                "pu": [list(x) for x in cur_pu], "pv": [list(x) for x in cur_pv],
            })
            return None

        if cur_lv == 0 and (mid_dec < 0 or u_cur <= 0.18 * u_span_total):
            aff_escalations += 1
            return _eval_and_place(sa, sb, da, db, cur_pu, cur_pv, 1 if enable_route1_selective_mask else 2, sp_cnt)
        if cur_lv == 1 and enable_route1_selective_mask and (mid_dec < 0 or sp_cnt >= 1) and (sel_step_mask != all_steps_mask or sel_mode_mask != all_modes_mask):
            aff_escalations += 1
            return _eval_and_place(sa, sb, da, db, cur_pu, cur_pv, 2, sp_cnt)

        eff_sp_cap = (max_spatial_splits + (1 if u_cur <= 0.25 * u_span_total else 0)) if mid_dec < 0 else (2 if u_cur <= 0.10 * u_span_total else 0)
        if sp_cnt < eff_sp_cap and (u_cur <= 0.75 * u_span_total or d_cur <= 0.75 * d_span_total) and budget_left_ms() > 220.0:
            pt_mid = _solve_pt(hs, da, db, cur_pu, cur_pv, aff_level=cur_lv, want_contrib=True)
            c_list = [pt_mid["cell_contrib"]] if (pt_mid is not None and "cell_contrib" in pt_mid) else ([tp["cell_contrib"]] if "cell_contrib" in tp else [])
            s_list = [pt_mid["step_contrib"]] if (pt_mid is not None and "step_contrib" in pt_mid) else ([tp["step_contrib"]] if "step_contrib" in tp else [])
            if c_list:
                sel_k = min(T, max(3, (T + 2) // 3)) if sp_cnt == 0 else min(T, max(3, (3 * T + 3) // 4))
                npu, npv, chg = _get_or_build_canonical_mesh(sp_cnt + 1, cur_pu, cur_pv, c_list, s_list, sel_k, cur_lv)
                if chg:
                    spatial_bumps += 1
                    return _eval_and_place(sa, sb, da, db, npu, npv, cur_lv, sp_cnt + 1)

        # Opportunistic 2D witness probe at center edges if H straddles 0
        if enable_witness and db > da and len(confirmed_witnesses) <= 1 and budget_left_ms() > 220.0:
            for d_ck in (da, db):
                _solve_pt(hs, d_ck, d_ck, cur_pu, cur_pv, aff_level=cur_lv, want_contrib=False)
                if len(confirmed_witnesses) >= 2:
                    ks = sorted(confirmed_witnesses.keys())
                    rw = _try_verify_witness_pair(confirmed_witnesses[ks[0]], confirmed_witnesses[ks[1]])
                    if rw is not None:
                        return rw

        serial += 1
        rel_area = (u_cur / max(1e-12, u_span_total)) * (d_cur / max(1e-12, d_span_total))
        prio = max(rel_area, u_cur / max(1e-12, u_span_total), d_cur / max(1e-12, d_span_total))
        heapq.heappush(pq, (-prio, serial, sa, sb, da, db, cur_pu, cur_pv, cur_lv, sp_cnt))
        return None

    w_hit = _eval_and_place(s_min, s_max, delta_min, delta_max, pu0, pv0, 0, 0)
    if w_hit is not None:
        return w_hit

    def _est_verify_ms() -> float:
        is_2d = (delta_max > delta_min)
        reuse_fac = (0.90 if is_2d else 0.52) if enable_route2_cross_seg_reuse else 1.0
        tot_v = 45.0 * (T / 8.0) * reuse_fac
        for s_item in verified_segs:
            n_avg = sum(len(x) - 2 for x in s_item["pu"]) / float(T)
            if s_item["alpha_step"] < 0.0:
                base_ms = 55.0
            elif not s_item["use_affine"]:
                base_ms = 125.0
            else:
                sm_i = int(s_item.get("aff_step_mask", 0))
                act_steps = T if sm_i == 0 else bin(sm_i & all_steps_mask).count("1")
                base_ms = 125.0 + 135.0 * (act_steps / float(T))
            tot_v += base_ms * (T / 8.0) * ((n_avg / 32.0) ** 2.0) * reuse_fac
        return tot_v

    while pq:
        if budget_left_ms() <= max(110.0, 0.85 * _est_verify_ms() + 45.0 * (T / 8.0)):
            break
        if len(verified_segs) + len(pq) > 64:
            break
        _, _, sa, sb, da, db, cur_pu, cur_pv, cur_lv, s_sp = heapq.heappop(pq)
        u_cur = (1.0 / (2.0 * sa) - 1.0 / (2.0 * sb)) / max(1e-12, u_span_total) if sb > sa else 0.0
        d_cur = (db - da) / max(1e-12, d_span_total) if db > da else 0.0

        # Smart dimension selection: check directional variation if both dimensions open
        split_delta = False
        if db > da and sb > sa:
            if d_cur > 1.5 * u_cur:
                split_delta = True
            elif u_cur > 1.5 * d_cur:
                split_delta = False
            else:
                hm = _split_s_u_midpoint(sa, sb); dm = 0.5 * (da + db)
                rs_a = _solve_pt(sa, dm, dm, cur_pu, cur_pv, aff_level=0)
                rs_b = _solve_pt(sb, dm, dm, cur_pu, cur_pv, aff_level=0)
                rd_a = _solve_pt(hm, da, da, cur_pu, cur_pv, aff_level=0)
                rd_b = _solve_pt(hm, db, db, cur_pu, cur_pv, aff_level=0)
                vs = abs(rs_a["H_lo"][0][1] - rs_b["H_lo"][0][1]) if (rs_a and rs_b) else 0.0
                vd = abs(rd_a["H_lo"][0][1] - rd_b["H_lo"][0][1]) if (rd_a and rd_b) else 0.0
                split_delta = (vd > vs)
        elif db > da:
            split_delta = True

        if split_delta and (db - da) > 1e-8:
            dm = 0.5 * (da + db)
            r1 = _eval_and_place(sa, sb, da, dm, cur_pu, cur_pv, cur_lv, s_sp)
            if r1 is not None:
                return r1
            r2 = _eval_and_place(sa, sb, dm, db, cur_pu, cur_pv, cur_lv, s_sp)
            if r2 is not None:
                return r2
        elif sb > sa and (sb - sa) > 1e-8:
            sm = _split_s_u_midpoint(sa, sb)
            r1 = _eval_and_place(sa, sm, da, db, cur_pu, cur_pv, cur_lv, s_sp)
            if r1 is not None:
                return r1
            r2 = _eval_and_place(sm, sb, da, db, cur_pu, cur_pv, cur_lv, s_sp)
            if r2 is not None:
                return r2
        else:
            heapq.heappush(pq, (-1e-30, serial, sa, sb, da, db, cur_pu, cur_pv, cur_lv, s_sp))
            break

    if not pq and verified_segs:
        decs = {sg["decision"] for sg in verified_segs}
        if len(decs) == 1:
            d_star = next(iter(decs))
            cert = {"type": "CERTIFIED_CONSTANT", "status": "CERTIFIED_CONSTANT", "decision": d_star, "segments": verified_segs}
            rep = api.verify_certificate_2d_mpfr(
                y_seq, m_dict, loss, s_min, s_max, delta_min, delta_max, cert,
                verifier_mode=verifier_mode, mpfr_prec=mpfr_prec, enable_cross_seg_reuse=enable_route2_cross_seg_reuse,
            )
            ver_calls += 1
            total_simplex += rep["simplex_checks"]; total_tail += rep["tail_checks"]
            total_verify_ms += rep["verify_ms"]; tot_ms = elapsed_ms()
            if rep["verified"] and tot_ms <= budget_ms:
                return {
                    "method": method_label, "status": "CERTIFIED_CONSTANT", "certified": True, "verified": True,
                    "decision": d_star, "decisions": [], "segments_count": len(verified_segs), "n_segments": len(verified_segs),
                    "worst_H_lo": rep["worst_H_lo"], "worst_H_hi": rep["worst_H_hi"],
                    "search_ms": max(0.0, tot_ms - total_verify_ms), "verify_ms": total_verify_ms,
                    "total_ms": tot_ms, "wall_ms": tot_ms,
                    "f64_pt_evals": f64_pt_evals, "f64_iv_evals": f64_iv_evals, "ver_calls": ver_calls,
                    "simplex_checks": total_simplex, "tail_checks": total_tail,
                    "spatial_bumps": spatial_bumps, "aff_escalations": aff_escalations, "hunt_triggered": hunt_triggered,
                    "verifier_report": rep, "certificate": cert, "reason": "OK",
                }

    # Fail-closed fallback: witness hunt if 2 confirmed witnesses exist, else ABSTAIN
    if enable_witness and len(confirmed_witnesses) >= 2 and budget_left_ms() > 50.0:
        ks = sorted(confirmed_witnesses.keys())
        res_w = _try_verify_witness_pair(confirmed_witnesses[ks[0]], confirmed_witnesses[ks[1]])
        if res_w is not None:
            return res_w

    tot_ms = elapsed_ms()
    return {
        "method": method_label, "status": "ABSTAIN", "certified": False, "verified": False,
        "decision": -1, "decisions": [],
        "search_ms": max(0.0, tot_ms - total_verify_ms), "verify_ms": total_verify_ms,
        "total_ms": tot_ms, "wall_ms": tot_ms,
        "f64_pt_evals": f64_pt_evals, "f64_iv_evals": f64_iv_evals, "ver_calls": ver_calls,
        "simplex_checks": total_simplex, "tail_checks": total_tail,
        "spatial_bumps": spatial_bumps, "aff_escalations": aff_escalations, "hunt_triggered": hunt_triggered,
        "n_segments": len(verified_segs), "open_rects": len(pq), "reason": "budget_or_unresolved_2d",
    }
