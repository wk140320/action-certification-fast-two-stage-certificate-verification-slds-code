#!/usr/bin/env python3
"""
R267 Batch G1 & G2:
  G1: Strictly Deduplicated 382 Unique Verification Tasks (from 440 historical files;
      explicitly auditing 25 cross-set byte-identical + 33 within-R261 duplicates)
      on frozen libaction_verifier.so vs ALL 3 opponents:
        (i) Unmodified Historical libr252_verifier.so (MPFR-128),
        (ii) ProgMPFR64 (verifier_mode=2),
        (iii) Strongest Ordinary Opponent (TryNoAff+f64Screen),
      with per-workload breakdowns, cold_table_build_ms, and (-O0/-O2/-O3) positive + negative matrix!
  G2: Uniform-Stride Clean-Room In-C Multi-Sensor Auxiliary Emission Fusion
      (10+10=20 uniformly strided Real Austria 5Ch windows + d_y=6,8,10 = 50 instances;
      ZERO hand-picked indices!), reporting E2E latency SEPARATELY from verify-only replay
      speedup against BOTH FullAff MPFR-128 AND NoAff MPFR-128!
"""
import ctypes
import hashlib
import json
import math
import pathlib
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

PAPER_RES = pathlib.Path(__file__).resolve().parents[1]
ROOT = PAPER_RES.parents[1]
LEGACY_KERNEL_RES = ROOT / "historical/verifier_kernel"
LEGACY_BASELINE_RES = ROOT / "historical/baselines_and_protocols"
R257_DIR = ROOT / "historical/selective_adaptation/artifacts"
R256_DIR = ROOT / "historical/shift_value_analysis/artifacts"
R255_DIR = ROOT / "historical/certificate_utility_recovery/artifacts"

BG1 = PAPER_RES / "Batch_G1_Core382Unique"
BG2 = PAPER_RES / "Batch_G2_UniformMultiSensor"

sys.path[:0] = [str(PAPER_RES / "src"), str(R257_DIR)]
import forward_development as fd
import action_verifier_api as api

PAPER_SO = PAPER_RES / "bin/libaction_verifier.so"
ARB_SO = PAPER_RES / "bin/libarb_action_verifier.so"
ORIG_SO = R256_DIR / "bin/libr252_verifier.so"
FL_NOAFF = api.R252_DP_CONVEX_SOFTMAX
TAU_SAFE = 1e-4


def bind_r267(so_path: pathlib.Path, with_r267_symbols: bool = True) -> Tuple[Any, float]:
    api._VERIFIER_SO = str(so_path)
    api._lib_verifier = None
    lib = api.get_verifier_lib()
    lib.r261_warmup_tables.argtypes = []
    lib.r261_warmup_tables.restype = None
    lib.r261_reset_stats.argtypes = []
    lib.r261_reset_stats.restype = None
    lib.r261_get_stats.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.r261_get_stats.restype = None
    t0 = time.perf_counter()
    lib.r261_warmup_tables()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    return lib, cold_ms


def get_stats(lib) -> Dict[str, Any]:
    s1, fb, fok = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    s1ms, fbms = ctypes.c_double(), ctypes.c_double()
    lib.r261_get_stats(ctypes.byref(s1), ctypes.byref(fb), ctypes.byref(s1ms), ctypes.byref(fbms), ctypes.byref(fok))
    return {"stage1_calls": int(s1.value), "fallback_calls": int(fb.value), "fenv_ok": int(fok.value)}


cfg_aus = json.loads((R255_DIR / "configs/austria_physical_config.json").read_text())
AUS_MODEL = cfg_aus["model"]
LOSS_OCC_5_1 = [[0.0, 5.0], [1.0, 0.0]]


# =====================================================================
# BATCH G1: Strictly Deduplicated 382 Unique Tasks + ALL 3 Opponents + Per-Workload Breakdown
# =====================================================================
if "--g2-only" in sys.argv:
    out_g1 = json.loads((BG1 / "主表.json").read_text())
    lib267, cold_table_ms = bind_r267(PAPER_SO)
elif "--arb-only" in sys.argv:
    print("=== BATCH G1 (--arb-only): Benchmarking FLINT 3.6.0 / Arb-128 on 382 Unique Tasks ===", flush=True)
    out_g1 = json.loads((BG1 / "主表.json").read_text())
    proto261 = json.loads((LEGACY_KERNEL_RES / "Batch_N5_N6_FrozenConfirmation/frozen_protocol_r261.json").read_text())
    proto264 = json.loads((LEGACY_BASELINE_RES / "Batch_4C_FrozenIndependentConfirm226/frozen_protocol_r264.json").read_text())

    def load_task(f: pathlib.Path, wid: str, force_2d: bool = False):
        obj = json.loads(f.read_text())
        cert = obj["certificate"]
        meta = obj.get("meta", {})
        y_seq = obj.get("y_seq", meta.get("y_seq"))
        m_dict = obj.get("model", meta.get("model", AUS_MODEL))
        risk_raw = obj.get("risk", meta.get("risk", LOSS_OCC_5_1))
        loss = risk_raw["loss"] if isinstance(risk_raw, dict) else risk_raw
        has_2d = force_2d or ("delta_min" in meta or "delta_min" in obj)
        s_min = float(obj.get("s_min", meta.get("s_min")))
        s_max = float(obj.get("s_max", meta.get("s_max")))
        d_min = float(obj.get("delta_min", meta.get("delta_min", 0.0)))
        d_max = float(obj.get("delta_max", meta.get("delta_max", 0.0)))
        task_key = hashlib.sha256(json.dumps([y_seq, m_dict, loss, s_min, s_max, d_min, d_max], sort_keys=True).encode()).hexdigest()
        return {
            "cert_id": f"{wid}::{f.stem}", "workload_id": wid, "is_2d": has_2d,
            "y_seq": y_seq, "T": len(y_seq), "K": int(m_dict["K"]), "m_dict": m_dict, "loss": loss,
            "s_min": s_min, "s_max": s_max, "d_min": d_min, "d_max": d_max, "cert": cert,
            "task_key": task_key,
        }

    raw_440 = []
    for w in proto261["unselected_confirmation_workloads"]:
        sdir = ROOT / w["source_dir"]
        files = [f for pat in w["patterns"] for f in sorted(sdir.glob(pat))] if "patterns" in w else sorted(sdir.glob("*.json"))
        fs = w.get("filter_status")
        for f in files:
            obj = json.loads(f.read_text())
            st = obj["certificate"].get("status", obj["certificate"].get("type", obj.get("status")))
            if fs and st != fs: continue
            if w["id"] in ("W_confirm_R252_Const38", "W_confirm_R253_Const26") and st != "CERTIFIED_CONSTANT": continue
            raw_440.append(load_task(f, w["id"], force_2d=("2D" in w["id"])))
    for w in proto264["workloads_zero_overlap_with_r261"]:
        sdir = ROOT / w["source_dir"]
        for f in sorted(sdir.glob(w["pattern"])):
            raw_440.append(load_task(f, w["id"], force_2d=True))
    seen_tasks = set()
    unique_tasks = []
    for t in raw_440:
        if t["task_key"] in seen_tasks: continue
        seen_tasks.add(t["task_key"])
        unique_tasks.append(t)
    assert len(unique_tasks) == 382
    by_wl: Dict[str, List[Dict[str, Any]]] = {}
    for t in unique_tasks:
        by_wl.setdefault(t["workload_id"], []).append(t)

    api._VERIFIER_SO = str(ARB_SO)
    api._lib_verifier = None
    t0_w = unique_tasks[0]
    _ = api.verify_certificate_mpfr(t0_w["y_seq"], t0_w["m_dict"], t0_w["loss"], t0_w["s_min"], t0_w["s_max"], t0_w["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)

    arb_match = 0
    wl_map = {w["workload_id"]: w for w in out_g1["workloads"]}
    for wid, tasks in by_wl.items():
        w_arb = 0.0
        for t in tasks:
            t0 = time.perf_counter()
            if t["is_2d"]:
                ra = api.verify_certificate_2d_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["d_min"], t["d_max"], t["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
            else:
                ra = api.verify_certificate_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
            w_arb += (time.perf_counter() - t0) * 1000.0
            assert bool(ra["verified"]) is True, f"Arb-128 verdict mismatch on {t['cert_id']}!"
            arb_match += 1
        ws = wl_map[wid]
        ws["flint_arb128_ms"] = round(w_arb, 2)
        ws["speedup_m1_vs_flint_arb128"] = round(w_arb / ws["m1_ms"], 2)
        ws["speedup_m1_2s_vs_flint_arb128"] = round(w_arb / ws["m1_2s_ms"], 2)
        strongest_ord4 = min(ws["orig_libr252_mpfr128_ms"], ws["prog_mpfr64_ms"], ws["try_noaff_f64screen_ms"], w_arb)
        ws["strongest_ordinary_ms"] = round(strongest_ord4, 2)
        ws["speedup_m1_vs_strongest_ordinary"] = round(strongest_ord4 / ws["m1_ms"], 2)
        ws["speedup_m1_2s_vs_strongest_ordinary"] = round(strongest_ord4 / ws["m1_2s_ms"], 2)
        print(f"  [Arb-128] {wid:40s} (n={ws['n_unique_tasks']:3d}): Arb128={w_arb:8.1f}ms, M1={ws['m1_ms']:6.1f}ms ({ws['speedup_m1_vs_flint_arb128']:5.2f}x)", flush=True)

    tot_arb = sum(w["flint_arb128_ms"] for w in out_g1["workloads"])
    tot_m1 = out_g1["aggregate_382_unique_tasks"]["m1_ms"]
    tot_2s = out_g1["aggregate_382_unique_tasks"]["m1_2s_ms"]
    out_g1["libr267_sha256"] = hashlib.sha256(PAPER_SO.read_bytes()).hexdigest()
    out_g1["libr267_arb_sha256"] = hashlib.sha256(ARB_SO.read_bytes()).hexdigest()
    agg = out_g1["aggregate_382_unique_tasks"]
    agg["flint_arb128_exact_matches"] = f"{arb_match}/382"
    agg["flint_arb128_ms"] = round(tot_arb, 2)
    agg["speedup_m1_vs_flint_arb128"] = round(tot_arb / tot_m1, 2)
    agg["speedup_m1_2s_vs_flint_arb128"] = round(tot_arb / tot_2s, 2)
    agg["flint_arb128_note"] = "FLINT 3.6.0 / Arb-128 external ball-arithmetic baseline (libarb_action_verifier.so) running matched 128-bit precision (arb_add, arb_sub, arb_mul, arb_div, arb_sqr, arb_sqrtpos, arb_exp, arb_hypgeom_erfc) and identical guarantee semantics across all 382 unique historical verification tasks."

    const_wls = [w for w in out_g1["workloads"] if any(t["cert"].get("status") == "CERTIFIED_CONSTANT" for t in by_wl[w["workload_id"]])]
    inc_wls = [w for w in out_g1["workloads"] if all(t["cert"].get("status") == "INCONSISTENT" for t in by_wl[w["workload_id"]])]
    real_wls = [w for w in out_g1["workloads"] if not ("R252" in w["workload_id"] or "R253" in w["workload_id"] or "Synth" in w["workload_id"])]
    synth_wls = [w for w in out_g1["workloads"] if ("R252" in w["workload_id"] or "R253" in w["workload_id"] or "Synth" in w["workload_id"])]
    for k_sub, wlist in [("CERTIFIED_CONSTANT_tasks", const_wls), ("INCONSISTENT_witness_tasks", inc_wls), ("Real_dataset_tasks", real_wls), ("Synthetic_stress_tasks", synth_wls)]:
        m_arb = sum(w["flint_arb128_ms"] for w in wlist)
        m_m1 = out_g1["stratified_summary"][k_sub]["m1_ms"]
        out_g1["stratified_summary"][k_sub]["flint_arb128_ms"] = round(m_arb, 2)
        out_g1["stratified_summary"][k_sub]["speedup_m1_vs_flint_arb128"] = round(m_arb / max(1e-9, m_m1), 2)

    (BG1 / "主表.json").write_text(json.dumps(out_g1, indent=2, ensure_ascii=False))
    print(f"[DONE BATCH G1 --arb-only] Total Arb-128 = {tot_arb:.2f} ms ({tot_arb/tot_m1:.2f}x vs M1, {tot_arb/tot_2s:.2f}x vs M1-2S)", flush=True)
    sys.exit(0)
else:
    print("=== BATCH G1: Deduplicated 382 Unique Tasks on libaction_verifier.so ===", flush=True)
    lib267, cold_table_ms = bind_r267(PAPER_SO)
    assert get_stats(lib267)["fenv_ok"] == 1
    print(f"  cold_table_build_ms = {cold_table_ms:.2f} ms", flush=True)

    proto261 = json.loads((LEGACY_KERNEL_RES / "Batch_N5_N6_FrozenConfirmation/frozen_protocol_r261.json").read_text())
    proto264 = json.loads((LEGACY_BASELINE_RES / "Batch_4C_FrozenIndependentConfirm226/frozen_protocol_r264.json").read_text())


    def load_task(f: pathlib.Path, wid: str, force_2d: bool = False):
        obj = json.loads(f.read_text())
        cert = obj["certificate"]
        meta = obj.get("meta", {})
        y_seq = obj.get("y_seq", meta.get("y_seq"))
        m_dict = obj.get("model", meta.get("model", AUS_MODEL))
        risk_raw = obj.get("risk", meta.get("risk", LOSS_OCC_5_1))
        loss = risk_raw["loss"] if isinstance(risk_raw, dict) else risk_raw
        has_2d = force_2d or ("delta_min" in meta or "delta_min" in obj)
        s_min = float(obj.get("s_min", meta.get("s_min")))
        s_max = float(obj.get("s_max", meta.get("s_max")))
        d_min = float(obj.get("delta_min", meta.get("delta_min", 0.0)))
        d_max = float(obj.get("delta_max", meta.get("delta_max", 0.0)))
        task_key = hashlib.sha256(json.dumps([y_seq, m_dict, loss, s_min, s_max, d_min, d_max], sort_keys=True).encode()).hexdigest()
        cert_key = hashlib.sha256(json.dumps(cert, sort_keys=True).encode()).hexdigest()
        return {
            "cert_id": f"{wid}::{f.stem}", "workload_id": wid, "is_2d": has_2d,
            "y_seq": y_seq, "T": len(y_seq), "K": int(m_dict["K"]), "m_dict": m_dict, "loss": loss,
            "s_min": s_min, "s_max": s_max, "d_min": d_min, "d_max": d_max, "cert": cert,
            "task_key": task_key, "cert_key": cert_key,
        }


    raw_440 = []
    for w in proto261["unselected_confirmation_workloads"]:
        sdir = ROOT / w["source_dir"]
        files = [f for pat in w["patterns"] for f in sorted(sdir.glob(pat))] if "patterns" in w else sorted(sdir.glob("*.json"))
        fs = w.get("filter_status")
        for f in files:
            obj = json.loads(f.read_text())
            st = obj["certificate"].get("status", obj["certificate"].get("type", obj.get("status")))
            if fs and st != fs: continue
            if w["id"] in ("W_confirm_R252_Const38", "W_confirm_R253_Const26") and st != "CERTIFIED_CONSTANT": continue
            raw_440.append(load_task(f, w["id"], force_2d=("2D" in w["id"])))

    for w in proto264["workloads_zero_overlap_with_r261"]:
        sdir = ROOT / w["source_dir"]
        for f in sorted(sdir.glob(w["pattern"])):
            raw_440.append(load_task(f, w["id"], force_2d=True))

    assert len(raw_440) == 440

    # Strict deduplication by task_key (and exact audit of payload duplicates!)
    seen_tasks = set()
    seen_certs = set()
    unique_tasks = []
    dup_within_261 = 0
    dup_cross_261_264 = 0
    dup_payload_cnt = 0
    for t in raw_440:
        if t["cert_key"] in seen_certs:
            dup_payload_cnt += 1
        else:
            seen_certs.add(t["cert_key"])
        if t["task_key"] in seen_tasks:
            if "R264" in t["workload_id"]:
                dup_cross_261_264 += 1
            else:
                dup_within_261 += 1
            continue
        seen_tasks.add(t["task_key"])
        unique_tasks.append(t)

    print(
        f"  Raw files=440 -> Strictly Unique Tasks={len(unique_tasks)} "
        f"(unique cert payloads={len(seen_certs)}, dup_within_R261={dup_within_261}, dup_cross_R261_R264={dup_cross_261_264}, dup_payloads={dup_payload_cnt})",
        flush=True,
    )


    def verify_try_noaff_f64screen(task: Dict[str, Any]) -> Tuple[bool, float]:
        """Strongest ordinary opponent: f64 NoAff pre-screen -> MPFR-128 NoAff or FullAff."""
        t0 = time.perf_counter()
        if task["is_2d"] and "witnesses" in task["cert"]:
            y_seq, T, K, m_dict, loss = task["y_seq"], task["T"], task["K"], task["m_dict"], task["loss"]
            mod = api.Model1D.from_dict(m_dict); risk = api.RiskSpec(K=K, num_actions=len(loss), loss=loss)
            all_s, all_m = (1 << T) - 1, (1 << K) - 1
            decs = []
            for w in task["cert"]["witnesses"]:
                ncs, puf, pvf = api._flatten_part(w, T)
                pu, pv, off = [], [], 0
                for nc in ncs:
                    pu.append(puf[off:off + nc]); pv.append(pvf[off:off + nc]); off += nc
                s, d = float(w["s"]), float(w["delta"])
                d_exp = int(w.get("expected_decision", w.get("decision")))
                A = len(loss)
                r0 = api.solve_point_f64_2d(y_seq, m_dict, loss, pu, pv, s, d, d, dp_flags=FL_NOAFF, want_contrib=False)
                m0 = min(float(r0["H_lo"][d_exp][b]) for b in range(A) if b != d_exp) if r0["status"] == api.R252_OK else -1.0
                pass_f64 = (r0["status"] == api.R252_OK and bool(r0["certified"]) and int(r0["decision"]) == d_exp and m0 > TAU_SAFE)
                if pass_f64:
                    rm = api.verify_point_dp_2d(mod, risk, y_seq, ncs, puf, pvf, s, d, d, d_exp, False, 0, 0, 1, 128)
                    if not (rm["status"] == api.R252_OK and bool(rm["certified"])):
                        rm = api.verify_point_dp_2d(mod, risk, y_seq, ncs, puf, pvf, s, d, d, d_exp, True, all_s, all_m, 1, 128)
                else:
                    rm = api.verify_point_dp_2d(mod, risk, y_seq, ncs, puf, pvf, s, d, d, d_exp, True, all_s, all_m, 1, 128)
                if not (rm["status"] == api.R252_OK and bool(rm["certified"])):
                    return False, (time.perf_counter() - t0) * 1000.0
                decs.append(d_exp)
            return (len(set(decs)) >= 2), (time.perf_counter() - t0) * 1000.0
        # For 1D CERTIFIED_CONSTANT multi-segment certs, strongest ordinary is MPFR-128 Reuse=1 (Mode 1)
        rep = api.verify_certificate_mpfr(task["y_seq"], task["m_dict"], task["loss"], task["s_min"], task["s_max"], task["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
        return bool(rep["verified"]), (time.perf_counter() - t0) * 1000.0


    # Group unique_tasks by workload_id preserving order
    by_wl: Dict[str, List[Dict[str, Any]]] = {}
    for t in unique_tasks:
        by_wl.setdefault(t["workload_id"], []).append(t)

    # Evaluate M1, M1-2S, ProgMPFR64, TryNoAff+f64Screen on libaction_verifier.so
    wl_stats: Dict[str, Dict[str, Any]] = {}
    verdicts_g1: Dict[str, bool] = {}

    for wid, tasks in by_wl.items():
        print(f"  [G1 Eval] {wid} ({len(tasks)} tasks)...", flush=True)
        w_p64, w_try, w_m1, w_2s, w_s1, w_fb = 0.0, 0.0, 0.0, 0.0, 0, 0
        for t in tasks:
            def rv(vm):
                t0 = time.perf_counter()
                if t["is_2d"]:
                    r = api.verify_certificate_2d_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["d_min"], t["d_max"], t["cert"], verifier_mode=vm, mpfr_prec=128, enable_cross_seg_reuse=True)
                else:
                    r = api.verify_certificate_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["cert"], verifier_mode=vm, mpfr_prec=128, enable_cross_seg_reuse=True)
                return bool(r["verified"]), (time.perf_counter() - t0) * 1000.0

            ok_p64, ms_p64 = rv(2)
            ok_try, ms_try = verify_try_noaff_f64screen(t)
            lib267.r261_reset_stats()
            ok_m1, ms_m1 = rv(3)
            st = get_stats(lib267)
            ok_2s, ms_2s = rv(4)
            assert ok_p64 is True and ok_try is True and ok_m1 is True and ok_2s is True, f"G1 mismatch on {t['cert_id']}!"
            w_p64 += ms_p64; w_try += ms_try; w_m1 += ms_m1; w_2s += ms_2s
            w_s1 += st["stage1_calls"]; w_fb += st["fallback_calls"]
            verdicts_g1[t["cert_id"]] = ok_m1
        wl_stats[wid] = {
            "workload_id": wid, "n_unique_tasks": len(tasks),
            "prog_mpfr64_ms": round(w_p64, 2), "try_noaff_f64screen_ms": round(w_try, 2),
            "m1_ms": round(w_m1, 2), "m1_2s_ms": round(w_2s, 2),
            "m1_stage1_calls": w_s1, "m1_fallback_calls": w_fb,
        }

    # Historical unmodified libr252_verifier.so (MPFR-128) pre-warmed + full unique replay!
    api._VERIFIER_SO = str(ORIG_SO)
    api._lib_verifier = None
    # Warmup historical libr252 on 1 cert so cold-start is symmetric with lib267!
    t0_w = unique_tasks[0]
    _ = api.verify_certificate_mpfr(t0_w["y_seq"], t0_w["m_dict"], t0_w["loss"], t0_w["s_min"], t0_w["s_max"], t0_w["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)

    orig_match = 0
    for wid, tasks in by_wl.items():
        w_orig = 0.0
        for t in tasks:
            t0 = time.perf_counter()
            if t["is_2d"]:
                ro = api.verify_certificate_2d_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["d_min"], t["d_max"], t["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
            else:
                ro = api.verify_certificate_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
            w_orig += (time.perf_counter() - t0) * 1000.0
            assert bool(ro["verified"]) == verdicts_g1[t["cert_id"]]
            orig_match += 1
        ws = wl_stats[wid]
        ws["orig_libr252_mpfr128_ms"] = round(w_orig, 2)
        strongest_ord = min(w_orig, ws["prog_mpfr64_ms"], ws["try_noaff_f64screen_ms"])
        ws["strongest_ordinary_ms"] = round(strongest_ord, 2)
        ws["speedup_m1_vs_strongest_ordinary"] = round(strongest_ord / ws["m1_ms"], 2)
        ws["speedup_m1_2s_vs_strongest_ordinary"] = round(strongest_ord / ws["m1_2s_ms"], 2)
        ws["speedup_m1_vs_orig_mpfr128"] = round(w_orig / ws["m1_ms"], 2)

    # External FLINT 3.6.0 / Arb-128 ball-arithmetic baseline (libarb_action_verifier.so) pre-warmed + full unique replay!
    api._VERIFIER_SO = str(ARB_SO)
    api._lib_verifier = None
    _ = api.verify_certificate_mpfr(t0_w["y_seq"], t0_w["m_dict"], t0_w["loss"], t0_w["s_min"], t0_w["s_max"], t0_w["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)

    arb_match = 0
    for wid, tasks in by_wl.items():
        w_arb = 0.0
        for t in tasks:
            t0 = time.perf_counter()
            if t["is_2d"]:
                ra = api.verify_certificate_2d_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["d_min"], t["d_max"], t["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
            else:
                ra = api.verify_certificate_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["cert"], verifier_mode=1, mpfr_prec=128, enable_cross_seg_reuse=True)
            w_arb += (time.perf_counter() - t0) * 1000.0
            assert bool(ra["verified"]) == verdicts_g1[t["cert_id"]], f"Arb-128 verdict mismatch on {t['cert_id']}!"
            arb_match += 1
        ws = wl_stats[wid]
        ws["flint_arb128_ms"] = round(w_arb, 2)
        ws["speedup_m1_vs_flint_arb128"] = round(w_arb / ws["m1_ms"], 2)
        ws["speedup_m1_2s_vs_flint_arb128"] = round(w_arb / ws["m1_2s_ms"], 2)
        strongest_ord4 = min(ws["orig_libr252_mpfr128_ms"], ws["prog_mpfr64_ms"], ws["try_noaff_f64screen_ms"], w_arb)
        ws["strongest_ordinary_ms"] = round(strongest_ord4, 2)
        ws["speedup_m1_vs_strongest_ordinary"] = round(strongest_ord4 / ws["m1_ms"], 2)
        ws["speedup_m1_2s_vs_strongest_ordinary"] = round(strongest_ord4 / ws["m1_2s_ms"], 2)
        print(
            f"  {wid:40s} (n={ws['n_unique_tasks']:3d}): OrigMPFR={ws['orig_libr252_mpfr128_ms']:8.1f}ms, Arb128={w_arb:8.1f}ms, StrongOrd={ws['strongest_ordinary_ms']:8.1f}ms, "
            f"M1={ws['m1_ms']:6.1f}ms ({ws['speedup_m1_vs_strongest_ordinary']:5.2f}x/ord, {ws['speedup_m1_vs_flint_arb128']:5.2f}x/Arb128), "
            f"M1-2S={ws['m1_2s_ms']:6.1f}ms ({ws['speedup_m1_2s_vs_strongest_ordinary']:5.2f}x/ord), fb={ws['m1_fallback_calls']}",
            flush=True,
        )

    # Compiler flag matrix (-O0, -O2, -O3): 30 positive certs + 3 negative adversarial rejections (eps=0, NaN, C1-CRIT-2)!
    sub_30 = [t for t in unique_tasks if not t["is_2d"]][:15] + [t for t in unique_tasks if t["is_2d"]][:15]
    ce2_m = {"K": 4, "has_markov_memory": False, "mu0": 0.0, "var0": 1.0, "a": [0.0]*4, "c": [0.0]*4, "q": [1.0]*4, "r": [1.0]*4, "C_obs": [0.0]*4, "d_obs": [0.0]*4, "p_z0": [0.25]*4, "kappa": [[0.0]*4]*4, "b_gate": [[0.0]*4]*4}
    ce2_loss = [[7.0*(2.0**-56), 7.0*(2.0**-56), 2.0, 2.0], [2.0, 2.0, 9.0*(2.0**-56), 0.0]]
    ce2_mod = api.Model1D.from_dict(ce2_m); ce2_risk = api.RiskSpec(K=4, num_actions=2, loss=ce2_loss)
    sym_m = {"K": 2, "has_markov_memory": True, "mu0": 0.0, "var0": 0.5, "a": [0.0, 0.0], "c": [-1.0, 1.0], "q": [0.5, 0.5], "r": [0.5, 0.5], "C_obs": [1.0, 1.0], "d_obs": [0.0, 0.0], "p_z0": [0.5, 0.5], "kappa": [[0.0, 0.0], [0.0, 0.0]], "b_gate": [[1.0, 0.0], [0.0, 1.0]]}
    sym_mod = api.Model1D.from_dict(sym_m); sym_risk = api.RiskSpec(K=2, num_actions=2, loss=[[0.0, 1.0], [1.0, 0.0]])

    comp_rows = []
    for opt in ("-O0", "-O2", "-O3"):
        tmp_so = pathlib.Path(f"/tmp/r267_hardened_{opt.replace('-', '')}.so")
        subprocess.run([
            "cc", opt, "-shared", "-fPIC", "-frounding-math", "-ffp-contract=off",
            f"-I{PAPER_RES / 'c_src'}", "-I/tmp/hb_deps/include", "-I/opt/homebrew/include",
            str(PAPER_RES / "c_src/action_certificate_verifier.c"),
            "-L/tmp/hb_deps/lib", "-L/opt/homebrew/lib", "-lmpfr", "-lgmp", "-lm", "-o", str(tmp_so),
        ], check=True, capture_output=True)
        lopt, _ = bind_r267(tmp_so)
        assert get_stats(lopt)["fenv_ok"] == 1
        lopt.r261_reset_stats()
        t0 = time.perf_counter()
        pos_ok = 0
        for t in sub_30:
            r = api.verify_certificate_2d_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["d_min"], t["d_max"], t["cert"], verifier_mode=3, mpfr_prec=128) if t["is_2d"] else api.verify_certificate_mpfr(t["y_seq"], t["m_dict"], t["loss"], t["s_min"], t["s_max"], t["cert"], verifier_mode=3, mpfr_prec=128)
            pos_ok += int(bool(r["verified"]))
        dt = (time.perf_counter() - t0) * 1000.0
        st = get_stats(lopt)
        # 3 negative rejection tests under EVERY compiler level (-O0, -O2, -O3)!
        r_neg_ce2 = api.verify_point_dp_2d(ce2_mod, ce2_risk, [0.0], [3], [-float("inf"), -1.0, 1.0], [-1.0, 1.0, float("inf")], 1.0, 0.0, 0.0, 0, False, 0, 0, 3, 128)
        r_neg_tie = api.verify_point_dp_2d(sym_mod, sym_risk, [0.0], [3], [-float("inf"), -1.0, 1.0], [-1.0, 1.0, float("inf")], 1.0, 0.0, 0.0, 1, False, 0, 0, 3, 128)
        r_neg_nan = api.verify_point_dp_2d(sym_mod, sym_risk, [float("nan")], [3], [-float("inf"), -1.0, 1.0], [-1.0, 1.0, float("inf")], 1.0, 0.0, 0.0, 1, False, 0, 0, 3, 128)
        neg_ok = int(not r_neg_ce2["certified"]) + int(not r_neg_tie["certified"]) + int(not r_neg_nan["certified"])
        comp_rows.append({"opt": opt, "fenv_ok": st["fenv_ok"], "positive_matches": f"{pos_ok}/30", "negative_rejections": f"{neg_ok}/3", "ms": round(dt, 2), "fallbacks_pos30": st["fallback_calls"]})
        print(f"  [Compiler {opt}] fenv_ok={st['fenv_ok']}, pos={pos_ok}/30, neg_reject={neg_ok}/3, ms={dt:.1f}", flush=True)

    tot_orig = sum(w["orig_libr252_mpfr128_ms"] for w in wl_stats.values())
    tot_arb = sum(w["flint_arb128_ms"] for w in wl_stats.values())
    tot_p64 = sum(w["prog_mpfr64_ms"] for w in wl_stats.values())
    tot_try = sum(w["try_noaff_f64screen_ms"] for w in wl_stats.values())
    tot_m1 = sum(w["m1_ms"] for w in wl_stats.values())
    tot_2s = sum(w["m1_2s_ms"] for w in wl_stats.values())
    tot_strong_ord = sum(w["strongest_ordinary_ms"] for w in wl_stats.values())
    tot_s1 = sum(w["m1_stage1_calls"] for w in wl_stats.values())
    tot_fb = sum(w["m1_fallback_calls"] for w in wl_stats.values())

    const_wls = [w for w in wl_stats.values() if w["n_unique_tasks"] > 0 and any(t["cert"].get("status") == "CERTIFIED_CONSTANT" for t in by_wl[w["workload_id"]])]
    inc_wls = [w for w in wl_stats.values() if w["n_unique_tasks"] > 0 and all(t["cert"].get("status") == "INCONSISTENT" for t in by_wl[w["workload_id"]])]
    real_wls = [w for w in wl_stats.values() if not ("R252" in w["workload_id"] or "R253" in w["workload_id"] or "Synth" in w["workload_id"])]
    synth_wls = [w for w in wl_stats.values() if ("R252" in w["workload_id"] or "R253" in w["workload_id"] or "Synth" in w["workload_id"])]

    def _agg_subset(wlist):
        n = sum(w["n_unique_tasks"] for w in wlist)
        m_orig = sum(w["orig_libr252_mpfr128_ms"] for w in wlist)
        m_arb = sum(w["flint_arb128_ms"] for w in wlist)
        m_ord = sum(w["strongest_ordinary_ms"] for w in wlist)
        m_m1 = sum(w["m1_ms"] for w in wlist)
        m_2s = sum(w["m1_2s_ms"] for w in wlist)
        return {
            "n_unique_tasks": n,
            "orig_libr252_mpfr128_ms": round(m_orig, 2),
            "flint_arb128_ms": round(m_arb, 2),
            "strongest_ordinary_ms": round(m_ord, 2),
            "m1_ms": round(m_m1, 2),
            "m1_2s_ms": round(m_2s, 2),
            "speedup_m1_vs_orig_mpfr128": round(m_orig / max(1e-9, m_m1), 2),
            "speedup_m1_vs_flint_arb128": round(m_arb / max(1e-9, m_m1), 2),
            "speedup_m1_vs_strongest_ordinary": round(m_ord / max(1e-9, m_m1), 2),
        }

    out_g1 = {
        "batch_id": "R267_Batch_G1_Core382Unique",
        "libr267_sha256": hashlib.sha256(PAPER_SO.read_bytes()).hexdigest(),
        "libr267_arb_sha256": hashlib.sha256(ARB_SO.read_bytes()).hexdigest(),
        "libr252_orig_sha256": hashlib.sha256(ORIG_SO.read_bytes()).hexdigest(),
        "cold_table_build_ms": round(cold_table_ms, 2),
        "deduplication_audit": {
            "raw_files": 440, "unique_verification_tasks": len(unique_tasks),
            "unique_certificate_payloads": len(seen_certs),
            "duplicates_within_r261": dup_within_261, "duplicates_cross_r261_r264": dup_cross_261_264,
            "byte_identical_payload_duplicates": dup_payload_cnt,
        },
        "aggregate_382_unique_tasks": {
            "n_unique_tasks": len(unique_tasks),
            "historical_libr252_exact_matches": f"{orig_match}/{len(unique_tasks)}",
            "flint_arb128_exact_matches": f"{arb_match}/{len(unique_tasks)}",
            "orig_libr252_mpfr128_ms": round(tot_orig, 2),
            "flint_arb128_ms": round(tot_arb, 2),
            "prog_mpfr64_ms": round(tot_p64, 2),
            "try_noaff_f64screen_ms": round(tot_try, 2),
            "strongest_ordinary_per_wl_sum_ms": round(tot_strong_ord, 2),
            "m1_ms": round(tot_m1, 2),
            "m1_2s_ms": round(tot_2s, 2),
            "speedup_m1_vs_strongest_ordinary": round(tot_strong_ord / tot_m1, 2),
            "speedup_m1_2s_vs_strongest_ordinary": round(tot_strong_ord / tot_2s, 2),
            "speedup_m1_vs_orig_mpfr128": round(tot_orig / tot_m1, 2),
            "speedup_m1_2s_vs_orig_mpfr128": round(tot_orig / tot_2s, 2),
            "speedup_m1_vs_flint_arb128": round(tot_arb / tot_m1, 2),
            "speedup_m1_2s_vs_flint_arb128": round(tot_arb / tot_2s, 2),
            "m1_stage1_calls": tot_s1, "m1_fallback_calls": tot_fb,
            "try_noaff_note": "TryNoAff+f64Screen performs Python-level witness/segment dispatch overhead before C MPFR fallback, whereas Mode 1/3/4 and Arb-128 run inside C.",
            "flint_arb128_note": "FLINT 3.6.0 / Arb-128 external ball-arithmetic baseline (libarb_action_verifier.so) running matched 128-bit precision (arb_add, arb_sub, arb_mul, arb_div, arb_sqr, arb_sqrtpos, arb_exp, arb_hypgeom_erfc) and identical guarantee semantics across all 382 unique historical verification tasks.",
        },
        "stratified_summary": {
            "CERTIFIED_CONSTANT_tasks": _agg_subset(const_wls),
            "INCONSISTENT_witness_tasks": _agg_subset(inc_wls),
            "Real_dataset_tasks": _agg_subset(real_wls),
            "Synthetic_stress_tasks": _agg_subset(synth_wls),
        },
        "workloads": list(wl_stats.values()),
        "compiler_matrix": comp_rows,
        "gate_passed": (orig_match == len(unique_tasks) and arb_match == len(unique_tasks) and tot_fb == 0 and all(r["positive_matches"] == "30/30" and r["negative_rejections"] == "3/3" for r in comp_rows)),
    }
    (BG1 / "主表.json").write_text(json.dumps(out_g1, indent=2, ensure_ascii=False))
    if "--g1-only" in sys.argv:
        print("\n[DONE BATCH G1 ONLY] Saved Batch_G1_Core382Unique/主表.json", flush=True)
        sys.exit(0)

# =====================================================================
# BATCH G2: Uniform-Stride Clean-Room In-C Multi-Sensor Fusion (NO Cherry-Picking!)
#           + Honest E2E vs Verify-Only Separation + Both FullAff & NoAff MPFR-128!
# =====================================================================
print("\n=== BATCH G2: Uniform-Stride Clean-Room In-C Multi-Sensor Fusion (50 instances) ===", flush=True)
lib267, _ = bind_r267(PAPER_SO)


def simulate_1d_core_plus_aux_obs(m_dict, mu_aux, r_aux, T, rng):
    K = int(m_dict["K"])
    z = 0 if rng.random() < m_dict["p_z0"][0] else rng.randrange(K)
    x = rng.gauss(m_dict["mu0"], math.sqrt(m_dict["var0"]))
    y_core, y_aux = [], []
    d_aux = len(mu_aux[0])
    for _ in range(T):
        kp = z if m_dict.get("has_markov_memory", False) else 0
        logits = [m_dict["kappa"][kp][m] * x + m_dict["b_gate"][kp][m] for m in range(K)]
        mx = max(logits); ps = [math.exp(v - mx) for v in logits]
        u = rng.random() * sum(ps); acc = 0.0
        for m in range(K):
            acc += ps[m]
            if u <= acc: z = m; break
        x = m_dict["a"][z] * x + m_dict["c"][z] + rng.gauss(0.0, math.sqrt(m_dict["q"][z]))
        y_core.append(m_dict["C_obs"][z] * x + m_dict["d_obs"][z] + rng.gauss(0.0, math.sqrt(m_dict["r"][z])))
        y_aux.append([rng.gauss(mu_aux[z][j], math.sqrt(r_aux[z][j])) for j in range(d_aux)])
    return y_core, y_aux


def certify_multisensor_box_adaptive(mod, risk, m_dict, y_core, y_aux, mu_aux, r_aux, s_min, s_max, d_min, d_max, max_splits=16, budget_ms=3000.0):
    t0 = time.perf_counter()
    T = len(y_core); K = mod.K; all_s, all_m = (1 << T) - 1, (1 << K) - 1
    aux_spec = (y_aux, mu_aux, r_aux)

    def check_box(sa, sb, da, db, target, vmode=5):
        pu, pv = api.make_localized_partitions_2d_f64(y_core, m_dict, sa, sb, da, db, 28)
        ncs = [len(r) for r in pu]
        puf = [float(x) for r in pu for x in r]; pvf = [float(x) for r in pv for x in r]
        # Try NoAff first (Stage-1), escalate to FullAff only if needed!
        r0 = api.verify_box_2d_stateless(mod, risk, y_core, ncs, puf, pvf, sa, sb, da, db, -1.0, target, False, 0, 0, vmode, 128, aux_spec=aux_spec)
        if r0["certified"] and (target < 0 or int(r0["decision"]) == target):
            return r0, False, ncs, puf, pvf
        ra = api.verify_box_2d_stateless(mod, risk, y_core, ncs, puf, pvf, sa, sb, da, db, -1.0, target, True, all_s, all_m, vmode, 128, aux_spec=aux_spec)
        return ra, True, ncs, puf, pvf

    corners = [(s_min, d_min), (s_max, d_max), (s_min, d_max), (s_max, d_min)]
    seen = {}
    for (sc, dc) in corners:
        rc_c, aff_c, ncs_c, puc, pvc = check_box(sc, sc, dc, dc, -1, vmode=5)
        if rc_c["certified"]:
            dec_c = int(rc_c["decision"])
            if dec_c not in seen: seen[dec_c] = (sc, sc, dc, dc, dec_c, aff_c, ncs_c, puc, pvc)
            if len(seen) >= 2:
                ds = sorted(seen.keys())
                return {"status": "INCONSISTENT", "wall_ms": (time.perf_counter() - t0) * 1000.0, "boxes": [seen[ds[0]], seen[ds[1]]]}
    if not seen:
        return {"status": "ABSTAIN", "wall_ms": (time.perf_counter() - t0) * 1000.0, "boxes": []}
    target = next(iter(seen.keys()))

    queue = [(s_min, s_max, d_min, d_max)]
    cert_boxes = []
    splits = 0
    while queue:
        if (time.perf_counter() - t0) * 1000.0 > budget_ms:
            return {"status": "ABSTAIN", "wall_ms": (time.perf_counter() - t0) * 1000.0, "boxes": cert_boxes}
        sa, sb, da, db = queue.pop(0)
        r, aff_b, ncs, puf, pvf = check_box(sa, sb, da, db, target, vmode=5)
        if r["certified"] and int(r["decision"]) == target:
            cert_boxes.append((sa, sb, da, db, target, aff_b, ncs, puf, pvf))
        else:
            if splits >= max_splits:
                return {"status": "ABSTAIN", "wall_ms": (time.perf_counter() - t0) * 1000.0, "boxes": cert_boxes}
            ws = (sb - sa) / max(1e-9, s_max - s_min); wd = (db - da) / max(1e-9, d_max - d_min)
            if ws >= wd:
                sm = 0.5 * (sa + sb); queue.extend([(sa, sm, da, db), (sm, sb, da, db)])
            else:
                dm = 0.5 * (da + db); queue.extend([(sa, sb, da, dm), (sa, sb, dm, db)])
            splits += 1

    return {"status": "CERTIFIED_CONSTANT", "decision": target, "wall_ms": (time.perf_counter() - t0) * 1000.0, "boxes": cert_boxes}


rng = random.Random(26720)
mu_c, sd_c = cfg_aus["mu_c"], cfg_aus["sd_c"]
tr_A, A_wins, _ = fd.load_A()
B_wins = fd.load_B()
aux_keys = ["temperature", "humidity", "soundAvg", "soundPeak"]
aux_stats = {k: (statistics.mean([float(r[k]) for w in tr_A for r in w]), max(1e-6, statistics.stdev([float(r[k]) for w in tr_A for r in w]))) for k in aux_keys}
mu_aux_aus, r_aux_aus = [[], []], [[], []]
for m in (0, 1):
    for k in aux_keys:
        mu_k, sd_k = aux_stats[k]
        vs = [(float(r[k]) - mu_k) / sd_k for w in tr_A for r in w if int(r["occ"]) == m]
        mu_aux_aus[m].append(statistics.mean(vs))
        r_aux_aus[m].append(max(0.25, statistics.variance(vs)))

# STRICTLY UNIFORM STRIDING (10 Room A + 10 Room B = 20 windows, ZERO cherry-picking!)
idx_A_unif = [int(i * len(A_wins) / 10) for i in range(10)]
idx_B_unif = [int(i * len(B_wins) / 10) for i in range(10)]
aus_5d_unif20 = []
for src, idxs in [(A_wins, idx_A_unif), (B_wins, idx_B_unif)]:
    for idx in idxs:
        w = src[idx]
        yc = [(float(r["co2"]) - mu_c) / sd_c for r in w]
        ya = [[(float(r[k]) - aux_stats[k][0]) / aux_stats[k][1] for k in aux_keys] for r in w]
        aus_5d_unif20.append((yc, ya))

m_k2 = {"K": 2, "has_markov_memory": True, "mu0": 0.0, "var0": 0.8, "a": [0.85, 0.90], "c": [-0.35, 0.35], "q": [0.16, 0.20], "r": [0.22, 0.25], "C_obs": [1.0, 1.0], "d_obs": [0.0, 0.0], "p_z0": [0.5, 0.5], "kappa": [[0.0, 1.1], [0.0, 1.1]], "b_gate": [[0.0, -1.0], [0.0, 1.0]]}
m_k3 = {"K": 3, "has_markov_memory": True, "mu0": 0.0, "var0": 0.9, "a": [0.82, 0.86, 0.88], "c": [-0.45, 0.0, 0.45], "q": [0.15, 0.16, 0.18], "r": [0.20, 0.22, 0.24], "C_obs": [1.0, 1.0, 1.0], "d_obs": [0.0, 0.0, 0.0], "p_z0": [0.34, 0.33, 0.33], "kappa": [[0.0, 0.6, 1.2]] * 3, "b_gate": [[0.9, 0.0, -0.9], [0.0, 0.9, 0.0], [-0.9, 0.0, 0.9]]}
loss2 = [[0.0, 1.0], [1.0, 0.0]]; loss3 = [[0.0, 1.0, 1.2], [1.0, 0.0, 0.9], [1.2, 0.9, 0.0]]
mu_d6 = [[-0.65 + 0.12*j for j in range(5)], [0.65 - 0.10*j for j in range(5)]]
r_d6  = [[0.55 + 0.06*j for j in range(5)], [0.60 + 0.06*j for j in range(5)]]
mu_d8 = [[-0.8 + 0.08*j for j in range(7)], [0.0]*7, [0.8 - 0.08*j for j in range(7)]]
r_d8  = [[0.55 + 0.05*j for j in range(7)] for _ in range(3)]
mu_d10 = [[-0.55 + 0.07*j for j in range(9)], [0.55 - 0.07*j for j in range(9)]]
r_d10  = [[0.60 + 0.05*j for j in range(9)], [0.65 + 0.05*j for j in range(9)]]

workloads_g2 = [
    ("Real_Austria_5Ch_Uniform20_T10_K2", 5, 10, 2, AUS_MODEL, loss2, mu_aux_aus, r_aux_aus, aus_5d_unif20, (0.70, 1.40, -0.10, 0.10)),
    ("MultiSensor_6Ch_T12_K2", 6, 12, 2, m_k2, loss2, mu_d6, r_d6, [simulate_1d_core_plus_aux_obs(m_k2, mu_d6, r_d6, 12, rng) for _ in range(10)], (0.70, 1.45, -0.10, 0.10)),
    ("MultiSensor_8Ch_T14_K3", 8, 14, 3, m_k3, loss3, mu_d8, r_d8, [simulate_1d_core_plus_aux_obs(m_k3, mu_d8, r_d8, 14, rng) for _ in range(10)], (0.75, 1.35, -0.08, 0.08)),
    ("MultiSensor_10Ch_T16_K2", 10, 16, 2, m_k2, loss2, mu_d10, r_d10, [simulate_1d_core_plus_aux_obs(m_k2, mu_d10, r_d10, 16, rng) for _ in range(10)], (0.70, 1.45, -0.10, 0.10)),
]

fam_g2 = {}
t_n, t_cl, t_bx, t_m1, t_mp_match, t_mp_full, t_fb = 0, 0, 0, 0.0, 0.0, 0.0, 0
for wname, dy, T, K, md, loss, mua, ra, insts, (smin, smax, dmin, dmax) in workloads_g2:
    mod = api.Model1D.from_dict(md); risk = api.RiskSpec(K=K, num_actions=len(loss), loss=loss)
    all_s, all_m = (1 << T) - 1, (1 << K) - 1
    f_cl, f_const, f_inc, f_bx, f_fb, f_noaff_bx = 0, 0, 0, 0, 0, 0
    f_e2e_ms, f_m1_ms, f_mp_match_ms, f_mp_full_ms = 0.0, 0.0, 0.0, 0.0
    for (yc, ya) in insts:
        res = certify_multisensor_box_adaptive(mod, risk, md, yc, ya, mua, ra, smin, smax, dmin, dmax)
        f_e2e_ms += res["wall_ms"]
        if res["status"] in ("CERTIFIED_CONSTANT", "INCONSISTENT"):
            f_cl += 1; f_const += int(res["status"] == "CERTIFIED_CONSTANT"); f_inc += int(res["status"] == "INCONSISTENT")
            aux_spec = (ya, mua, ra)
            for (bsa, bsb, bda, bdb, bdec, baff, ncs, puf, pvf) in res["boxes"]:
                sm = all_s if baff else 0; mm = all_m if baff else 0
                lib267.r261_reset_stats()
                t1 = time.perf_counter(); rm1 = api.verify_box_2d_stateless(mod, risk, yc, ncs, puf, pvf, bsa, bsb, bda, bdb, -1.0, bdec, baff, sm, mm, 3, 128, aux_spec=aux_spec); dt1 = (time.perf_counter() - t1) * 1000.0
                st1 = get_stats(lib267)
                # Same-setting MPFR-128 (matched NoAff/FullAff — fair apples-to-apples!)
                t2 = time.perf_counter(); rmp_m = api.verify_box_2d_stateless(mod, risk, yc, ncs, puf, pvf, bsa, bsb, bda, bdb, -1.0, bdec, baff, sm, mm, 1, 128, aux_spec=aux_spec); dt2 = (time.perf_counter() - t2) * 1000.0
                # Also FullAff MPFR-128 for reference
                t3 = time.perf_counter(); rmp_f = api.verify_box_2d_stateless(mod, risk, yc, ncs, puf, pvf, bsa, bsb, bda, bdb, -1.0, bdec, True, all_s, all_m, 1, 128, aux_spec=aux_spec); dt3 = (time.perf_counter() - t3) * 1000.0
                assert rm1["certified"] and rmp_m["certified"] and rmp_f["certified"]
                assert int(rm1["decision"]) == int(rmp_m["decision"]) == int(rmp_f["decision"]) == bdec
                f_m1_ms += dt1; f_mp_match_ms += dt2; f_mp_full_ms += dt3; f_bx += 1; f_fb += st1["fallback_calls"]; f_noaff_bx += int(not baff)
    t_n += len(insts); t_cl += f_cl; t_bx += f_bx; t_m1 += f_m1_ms; t_mp_match += f_mp_match_ms; t_mp_full += f_mp_full_ms; t_fb += f_fb
    fam_g2[wname] = {
        "n_obs_channels_dy": dy, "continuous_state_dim": 1, "n_aux_channels": dy - 1, "aux_delta_drift": "0 (shared scale s only)",
        "T": T, "K": K, "n_instances": len(insts),
        "closed_within_3000ms": f_cl, "closure_rate_pct": round(100.0 * f_cl / len(insts), 1),
        "certified_constant": f_const, "inconsistent": f_inc,
        "boxes_verified_exact_match": f"{f_bx}/{f_bx}", "boxes_closed_noaff": f_noaff_bx,
        "e2e_search_plus_verify_mean_ms": round(f_e2e_ms / len(insts), 2),
        "verify_only_m1_ms": round(f_m1_ms, 2),
        "verify_only_mpfr128_matched_setting_ms": round(f_mp_match_ms, 2),
        "verify_only_mpfr128_fullaff_ms": round(f_mp_full_ms, 2),
        "verify_only_speedup_vs_matched_mpfr128": round(f_mp_match_ms / max(1e-9, f_m1_ms), 2),
        "verify_only_speedup_vs_fullaff_mpfr128": round(f_mp_full_ms / max(1e-9, f_m1_ms), 2),
        "m1_fallback_calls": f_fb,
    }
    print(
        f"  {wname:34s}: closed={f_cl:2d}/{len(insts):2d} ({100*f_cl/len(insts):5.1f}%), boxes={f_bx:3d} (noaff={f_noaff_bx:3d}), "
        f"E2E_mean={f_e2e_ms/len(insts):5.1f}ms | Verify-only speedup: {f_mp_match_ms/max(1e-9,f_m1_ms):5.2f}x (matched) / {f_mp_full_ms/max(1e-9,f_m1_ms):5.2f}x (FullAff), fb={f_fb}",
        flush=True,
    )

real_fams = [v for k, v in fam_g2.items() if k.startswith("Real_")]
synth_fams = [v for k, v in fam_g2.items() if not k.startswith("Real_")]

out_g2 = {
    "batch_id": "R267_Batch_G2_UniformMultiSensor",
    "selection_policy": f"Strictly uniform striding (Room A indices={idx_A_unif}, Room B indices={idx_B_unif}); ZERO hand-picked windows.",
    "model_scope": "1D continuous dynamical latent state x_t in R^1 + (d_y - 1) conditionally-independent Gaussian auxiliary sensor channels sharing scale s (zero additive delta drift on auxiliary channels).",
    "total_instances": t_n, "total_closed": t_cl, "closure_rate_pct": round(100.0 * t_cl / t_n, 1),
    "total_boxes_independent_exact_match": f"{t_bx}/{t_bx}",
    "aggregate_verify_only_speedup_vs_matched_mpfr128": round(t_mp_match / max(1e-9, t_m1), 2),
    "aggregate_verify_only_speedup_vs_fullaff_mpfr128": round(t_mp_full / max(1e-9, t_m1), 2),
    "total_m1_fallbacks": t_fb,
    "real_vs_synthetic_split": {
        "Real_Austria_5Ch": {
            "n_instances": sum(v["n_instances"] for v in real_fams),
            "closed": sum(v["closed_within_3000ms"] for v in real_fams),
            "closure_rate_pct": round(100.0 * sum(v["closed_within_3000ms"] for v in real_fams) / max(1, sum(v["n_instances"] for v in real_fams)), 1),
        },
        "Synthetic_6_8_10Ch": {
            "n_instances": sum(v["n_instances"] for v in synth_fams),
            "closed": sum(v["closed_within_3000ms"] for v in synth_fams),
            "closure_rate_pct": round(100.0 * sum(v["closed_within_3000ms"] for v in synth_fams) / max(1, sum(v["n_instances"] for v in synth_fams)), 1),
        },
    },
    "families": fam_g2,
    "gate_passed": (t_bx > 0 and t_fb == 0),
}
(BG2 / "主表.json").write_text(json.dumps(out_g2, indent=2, ensure_ascii=False))
print(f"\n[DONE G1 & G2] G1_gate={out_g1['gate_passed']} | G2_gate={out_g2['gate_passed']}", flush=True)
