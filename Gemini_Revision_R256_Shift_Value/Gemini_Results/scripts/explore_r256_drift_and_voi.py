#!/usr/bin/env python3
"""
R256 Dev Exploration (Austria A train/dev, Austria B dev, Danish Apts 1-3):
1) Test strict causal zero-label CO2 baseline estimation (initial prefix vs causal trailing lower quantile)
   on Austria A, Austria B, and Danish 1-3 (zero future peeking, zero labels!).
2) Measure exact residual baseline offset delta_res across rooms & apartments.
3) Test Joint (s, delta) risk envelope & Value-of-Information (VOI) fusion vs TrainGain_NomOnly & CO2_LogReg.
"""
import csv
import io
import json
import math
import pathlib
import statistics
import zipfile
from collections import defaultdict
from datetime import datetime
import sys

R256 = pathlib.Path(__file__).resolve().parents[1]
R255 = R256.parents[1] / "Gemini_Revision_R255_CertUtility_Recovery" / "Gemini_Results"
R254_PUB = R256.parents[1] / "Gemini_Revision_R254_RealTransfer" / "Gemini_Results" / "new_public_data"
sys.path[:0] = [str(R256 / "src")]

import r252_verifier_api as api
import r253_certifier as c253


def load_austria_windows(room: str):
    if room == "A":
        with open(R254_PUB / "austria_A_df_features.csv") as f1, open(R254_PUB / "austria_A_df_occ.csv") as f2:
            feat = {r["Date"]: r for r in csv.DictReader(f1)}
            occ = {r["Date"]: r for r in csv.DictReader(f2)}
    else:
        with zipfile.ZipFile(R254_PUB / "austria_11573783.zip") as zf:
            feat = {r["Date"]: r for r in csv.DictReader(io.StringIO(zf.read("data/intermi/Room_B/df_features.csv").decode("utf-8")))}
            occ = {r["Date"]: r for r in csv.DictReader(io.StringIO(zf.read("data/intermi/Room_B/df_occ.csv").decode("utf-8")))}
    rows = []
    for dt in sorted(feat):
        if dt in occ:
            r = dict(feat[dt])
            r["occ"] = int(float(occ[dt]["Image-based-occupancy"]) > 0)
            r["ts"] = datetime.fromisoformat(dt.replace("Z", "+00:00")).timestamp()
            rows.append(r)
    wins = [rows[i:i + 10] for i in range(0, len(rows) - 9, 10) if rows[i + 9]["ts"] - rows[i]["ts"] == 2700]
    if room == "A":
        n = len(wins)
        return wins[:int(0.6 * n)], wins[int(0.6 * n):int(0.8 * n)]
    return wins


def fit_logreg(X, y, l2=1.0, steps=45):
    d = len(X[0]); N = len(X)
    mu = [sum(row[j] for row in X) / N for j in range(d)]
    sd = [max(1e-9, math.sqrt(sum((row[j] - mu[j]) ** 2 for row in X) / N)) for j in range(d)]
    Xs = [[1.0] + [(row[j] - mu[j]) / sd[j] for j in range(d)] for row in X]
    w = [0.0] * (d + 1)
    for _ in range(steps):
        g = [l2 * wi if idx > 0 else 0.0 for idx, wi in enumerate(w)]
        H = [[l2 if (i == j and i > 0) else 0.0 for j in range(d + 1)] for i in range(d + 1)]
        for xi, yi in zip(Xs, y):
            z = max(-30.0, min(30.0, sum(a * b for a, b in zip(w, xi))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - yi; wt = p * (1.0 - p) + 1e-9
            for i in range(d + 1):
                g[i] += err * xi[i]
                for j in range(d + 1):
                    H[i][j] += wt * xi[i] * xi[j]
        M = [H[i][:] + [-g[i]] for i in range(d + 1)]
        for i in range(d + 1):
            piv = max(range(i, d + 1), key=lambda r: abs(M[r][i]))
            M[i], M[piv] = M[piv], M[i]
            for r in range(d + 1):
                if r != i:
                    f = M[r][i] / M[i][i]
                    for col in range(i, d + 2):
                        M[r][col] -= f * M[i][col]
        dw = [M[i][d + 1] / M[i][i] for i in range(d + 1)]
        w = [a + b for a, b in zip(w, dw)]
        if max(abs(x) for x in dw) < 1e-8:
            break
    def pred(rows_in):
        out = []
        for row in rows_in:
            xi = [1.0] + [(row[j] - mu[j]) / sd[j] for j in range(d)]
            z = max(-30.0, min(30.0, sum(a * b for a, b in zip(w, xi))))
            out.append(1.0 / (1.0 + math.exp(-z)))
        return out
    return pred, {"mu": mu, "sd": sd, "w": w}


def slds_p1_point(y_seq, m_dict, s, n_grid=28):
    l_num = [[0.0, 1.0], [0.0, 0.0]]; l_den = [[0.0, 0.0], [1.0, 1.0]]
    pu, pv = api.make_localized_partitions_f64(y_seq, m_dict, s, s, n_grid)
    rn = api.search_point_f64(y_seq, m_dict, l_num, pu, pv, s, dp_flags=api.R252_DP_ALL)
    rd = api.search_point_f64(y_seq, m_dict, l_den, pu, pv, s, dp_flags=api.R252_DP_ALL)
    den = 0.5 * (rd["H_lo"][0][1] + rd["H_hi"][0][1])
    if den <= 1e-300:
        return 0.5
    return max(1e-7, min(1.0 - 1e-7, 0.5 * (rn["H_lo"][1][0] + rn["H_hi"][1][0]) / den))


def causal_ambient_offsets(wins, q_pct=0.15, lookback_wins=48, fallback_base=None):
    """
    Strictly causal zero-label room baseline estimator using ONLY past/current window CO2 values.
    Wait: for first few windows (t < lookback_wins), uses causal prefix of all seen windows so far
    (or if >= 12 windows seen, q15 of trailing up to lookback_wins windows; before 12 wins, blends with fallback_base).
    Wait: even cleaner, prefix-warmed causal estimator using min/q15 of past windows!
    """
    bases = []
    hist_co2 = []
    for i, w in enumerate(wins):
        # Update only with causal past windows (or current window's first point? No, strictly past windows + current window unlabeled CO2!)
        for r in w:
            hist_co2.append(float(r["co2"]))
        buf = hist_co2[-lookback_wins * 10:]
        sbuf = sorted(buf)
        q_val = sbuf[max(0, min(len(sbuf) - 1, int(q_pct * (len(sbuf) - 1))))]
        if fallback_base is not None and len(hist_co2) < 120:
            # Smooth shrinkage over first 10h (120 samples) when room history is short
            wt = len(hist_co2) / 120.0
            q_val = wt * q_val + (1.0 - wt) * fallback_base
        bases.append(q_val)
    return bases


def main():
    trA, dvA = load_austria_windows("A")
    winsB = load_austria_windows("B")
    cfg = json.loads((R255 / "configs" / "r255_austria_A_phys_v3.json").read_text())
    m_phys, mu_c, sd_c = cfg["model"], cfg["mu_c"], cfg["sd_c"]

    # Reference Room A train ambient baseline (strictly train Q15 of CO2 without using train labels!)
    co2_trA_sorted = sorted(float(r["co2"]) for w in trA for r in w)
    base_A_q15 = co2_trA_sorted[int(0.15 * (len(co2_trA_sorted) - 1))]
    print(f"Room A Train unlabeled Q15 CO2 = {base_A_q15:.1f} ppm (mean={mu_c:.1f}, sd={sd_c:.1f})")

    # Check causal Q15 on Room A dev463 & Room B 635w
    for q_pct in (0.10, 0.15, 0.20):
        base_trA_q = co2_trA_sorted[int(q_pct * (len(co2_trA_sorted) - 1))]
        b_dvA = causal_ambient_offsets(dvA, q_pct=q_pct, lookback_wins=48, fallback_base=base_trA_q)
        b_B = causal_ambient_offsets(winsB, q_pct=q_pct, lookback_wins=48, fallback_base=base_trA_q)
        print(f"q={q_pct:.2f}: base_trA={base_trA_q:.1f} | dvA mean_q={statistics.mean(b_dvA):.1f} | Room B mean_q={statistics.mean(b_B):.1f} (diff vs A={statistics.mean(b_B)-base_trA_q:+.1f} ppm)")

    # Evaluate causal ambient shift correction on Room A dev463 and Room B 635w!
    b_dvA = causal_ambient_offsets(dvA, q_pct=0.15, lookback_wins=48, fallback_base=base_A_q15)
    b_B = causal_ambient_offsets(winsB, q_pct=0.15, lookback_wins=48, fallback_base=base_A_q15)
    # Also test fixed 24h unlabeled prefix (first 288 rows = 28 windows of Room B, kept separate or applied causally to remaining 607!)
    b_B_24h = sorted(float(r["co2"]) for w in winsB[:28] for r in w)[int(0.15 * 279)]
    print(f"Room B initial 24h (28 wins) unlabeled Q15 = {b_B_24h:.1f} ppm (shift vs Room A = {b_B_24h - base_A_q15:+.1f} ppm)")

    # Fit day-grouped 5-fold OOF CO2_LogReg & PIR+Light on Room A train=1390
    z_trA = [w[-1]["occ"] for w in trA]
    z_dvA = [w[-1]["occ"] for w in dvA]
    z_B = [w[-1]["occ"] for w in winsB]

    Xpir = lambda ds: [[float(w[-1]["co2"]), float(w[-1]["co2"]) - float(w[0]["co2"]), float(w[-1]["motion"]), float(w[-1]["light"])] for w in ds]
    Xpir_shift = lambda ds, bs: [[float(w[-1]["co2"]) - (b - base_A_q15), float(w[-1]["co2"]) - float(w[0]["co2"]), float(w[-1]["motion"]), float(w[-1]["light"])] for w, b in zip(ds, bs)]
    Xco2_shift = lambda ds, bs: [[float(w[-1]["co2"]) - (b - base_A_q15), float(w[-1]["co2"]) - float(w[0]["co2"])] for w, b in zip(ds, bs)]

    # Train base offsets cleanly using causal Q15 on trA as well!
    b_trA = causal_ambient_offsets(trA, q_pct=0.15, lookback_wins=48, fallback_base=base_A_q15)

    clf_lr_raw, _ = fit_logreg(Xco2_shift(trA, [base_A_q15]*len(trA)), z_trA, l2=1.0)
    clf_lr_adp, _ = fit_logreg(Xco2_shift(trA, b_trA), z_trA, l2=1.0)
    clf_sec_raw, _ = fit_logreg(Xpir(trA), z_trA, l2=1.0)
    clf_sec_adp, _ = fit_logreg(Xpir_shift(trA, b_trA), z_trA, l2=1.0)

    def eval_no_rev(ps, zs):
        fp = sum(p >= 1/6 and z == 0 for p, z in zip(ps, zs))
        fn = sum(p < 1/6 and z == 1 for p, z in zip(ps, zs))
        return 5 * fn + fp, fp, fn

    print("\n--- Causal Baseline Adaptation Effect (Zero Labels, No Future Windows) ---")
    for lbl, wlist, blist, zs in [("RoomA_dev463", dvA, b_dvA, z_dvA), ("RoomB_all635", winsB, b_B, z_B)]:
        p_lr_r = clf_lr_raw(Xco2_shift(wlist, [base_A_q15]*len(wlist)))
        p_lr_a = clf_lr_adp(Xco2_shift(wlist, blist))
        p_sl_r = [slds_p1_point([(float(r["co2"]) - mu_c) / sd_c for r in w], m_phys, 1.0, 28) for w in wlist]
        p_sl_a = [slds_p1_point([(float(r["co2"]) - (b - base_A_q15) - mu_c) / sd_c for r in w], m_phys, 1.0, 28) for w, b in zip(wlist, blist)]
        print(f"[{lbl}] CO2_LogReg_Raw  : loss={eval_no_rev(p_lr_r, zs)}")
        print(f"[{lbl}] CO2_LogReg_Adapt: loss={eval_no_rev(p_lr_a, zs)}")
        print(f"[{lbl}] PhysSLDS_Raw    : loss={eval_no_rev(p_sl_r, zs)}")
        print(f"[{lbl}] PhysSLDS_Adapt  : loss={eval_no_rev(p_sl_a, zs)}")

    # Check 24h-prefix fixed adaptation on Room B windows 28..634 (n=607) vs causal rolling!
    p_sl_24h = [slds_p1_point([(float(r["co2"]) - (b_B_24h - base_A_q15) - mu_c) / sd_c for r in w], m_phys, 1.0, 28) for w in winsB[28:]]
    p_lr_24h = clf_lr_raw(Xco2_shift(winsB[28:], [b_B_24h]*len(winsB[28:])))
    p_sl_roll = [slds_p1_point([(float(r["co2"]) - (b - base_A_q15) - mu_c) / sd_c for r in w], m_phys, 1.0, 28) for w, b in zip(winsB[28:], b_B[28:])]
    print(f"[RoomB_post24h_607w] CO2_LogReg_24hPref={eval_no_rev(p_lr_24h, z_B[28:])} | PhysSLDS_24hPref={eval_no_rev(p_sl_24h, z_B[28:])} | PhysSLDS_Roll48={eval_no_rev(p_sl_roll, z_B[28:])}")


if __name__ == "__main__":
    main()
