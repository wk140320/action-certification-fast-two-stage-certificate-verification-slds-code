"""
R252 Clean-Room C99/MPFR Engine & Independent Certificate Verifier Python API
==============================================================================
100% Pure Python Standard Library + ctypes bridge to:
1) `bin/libr252_search.so`  (fast IEEE-754 f64 interval search engine with step/mode selective affine & backward dual wrapping-excess diagnostics)
2) `bin/libr252_verifier.so` (clean-room independent MPFR-128 trusted verifier supporting Route 1 aff_step_mask/aff_mode_mask and Route 2 cross-segment reuse)
"""

import contextlib
import ctypes
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

R252_MAX_K = 8
R252_MAX_A = 8
R252_MAX_T = 64
R252_MAX_CELLS_STEP = 512

R252_OK = 0
R252_ERR_INVALID_INPUT = -1
R252_ERR_DOMAIN = -2
R252_ERR_MEM = -3
R252_ERR_MPFR_FLAG = -4
R252_ERR_INVERTED_INTERVAL = -5
R252_ERR_SIMPLEX = -6
R252_ERR_NOT_CERTIFIED = -7

R252_DP_CONVEX_SOFTMAX = 1 << 0
R252_DP_SIGNED_SENS = 1 << 1
R252_DP_AFFINE_CELL = 1 << 2
R252_DP_CONTRIB_MAP = 1 << 3
R252_DP_ALL = R252_DP_CONVEX_SOFTMAX | R252_DP_SIGNED_SENS | R252_DP_AFFINE_CELL

R252_VER_PURE_MPFR = 0
R252_VER_PROVEN_KNOT_Q = 1


class CR252Model1D(ctypes.Structure):
    _fields_ = [
        ("K", ctypes.c_int),
        ("has_markov_memory", ctypes.c_int),
        ("mu0", ctypes.c_double),
        ("var0", ctypes.c_double),
        ("a", ctypes.c_double * R252_MAX_K),
        ("c", ctypes.c_double * R252_MAX_K),
        ("q", ctypes.c_double * R252_MAX_K),
        ("r", ctypes.c_double * R252_MAX_K),
        ("C_obs", ctypes.c_double * R252_MAX_K),
        ("d_obs", ctypes.c_double * R252_MAX_K),
        ("p_z0", ctypes.c_double * R252_MAX_K),
        ("kappa", ctypes.c_double * (R252_MAX_K * R252_MAX_K)),
        ("b_gate", ctypes.c_double * (R252_MAX_K * R252_MAX_K)),
    ]


class CR252RiskSpec(ctypes.Structure):
    _fields_ = [
        ("K", ctypes.c_int),
        ("num_actions", ctypes.c_int),
        ("loss", ctypes.c_double * (R252_MAX_A * R252_MAX_K)),
    ]


class CR252DPResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("decision", ctypes.c_int),
        ("certified", ctypes.c_int),
        ("target_action", ctypes.c_int),
        ("mpfr_prec", ctypes.c_int),
        ("verifier_mode", ctypes.c_int),
        ("H_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("H_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("DH_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("DH_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("c1_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("c1_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("c2_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("c2_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("c3_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("c3_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("R_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("R_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("H_raw_lo", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("H_raw_hi", ctypes.c_double * (R252_MAX_A * R252_MAX_A)),
        ("step_wrap_excess", ctypes.c_double * R252_MAX_T),
        ("step_mode_wrap_excess", ctypes.c_double * (R252_MAX_T * R252_MAX_K)),
        ("step_osc_contrib", ctypes.c_double * R252_MAX_T),
        ("simplex_checks", ctypes.c_longlong),
        ("tail_checks", ctypes.c_longlong),
        ("erfc_calls", ctypes.c_longlong),
        ("exp_calls", ctypes.c_longlong),
        ("wall_ms", ctypes.c_double),
    ]


class CR252SegmentSpec(ctypes.Structure):
    _fields_ = [
        ("s_a", ctypes.c_double),
        ("s_b", ctypes.c_double),
        ("alpha_step", ctypes.c_double),
        ("use_affine", ctypes.c_int),
        ("aff_step_mask", ctypes.c_uint64),
        ("aff_mode_mask", ctypes.c_uint32),
        ("target_action", ctypes.c_int),
        ("n_cells_step", ctypes.POINTER(ctypes.c_int)),
        ("partitions_u", ctypes.POINTER(ctypes.c_double)),
        ("partitions_v", ctypes.POINTER(ctypes.c_double)),
    ]


class CR252WitnessSpec(ctypes.Structure):
    _fields_ = [
        ("s", ctypes.c_double),
        ("expected_decision", ctypes.c_int),
        ("use_affine", ctypes.c_int),
        ("aff_step_mask", ctypes.c_uint64),
        ("aff_mode_mask", ctypes.c_uint32),
        ("n_cells_step", ctypes.POINTER(ctypes.c_int)),
        ("partitions_u", ctypes.POINTER(ctypes.c_double)),
        ("partitions_v", ctypes.POINTER(ctypes.c_double)),
    ]


class CR256SegmentSpec2D(ctypes.Structure):
    _fields_ = [
        ("s_a", ctypes.c_double),
        ("s_b", ctypes.c_double),
        ("delta_a", ctypes.c_double),
        ("delta_b", ctypes.c_double),
        ("alpha_step", ctypes.c_double),
        ("use_affine", ctypes.c_int),
        ("aff_step_mask", ctypes.c_uint64),
        ("aff_mode_mask", ctypes.c_uint32),
        ("target_action", ctypes.c_int),
        ("n_cells_step", ctypes.POINTER(ctypes.c_int)),
        ("partitions_u", ctypes.POINTER(ctypes.c_double)),
        ("partitions_v", ctypes.POINTER(ctypes.c_double)),
    ]


class CR256WitnessSpec2D(ctypes.Structure):
    _fields_ = [
        ("s", ctypes.c_double),
        ("delta", ctypes.c_double),
        ("expected_decision", ctypes.c_int),
        ("use_affine", ctypes.c_int),
        ("aff_step_mask", ctypes.c_uint64),
        ("aff_mode_mask", ctypes.c_uint32),
        ("n_cells_step", ctypes.POINTER(ctypes.c_int)),
        ("partitions_u", ctypes.POINTER(ctypes.c_double)),
        ("partitions_v", ctypes.POINTER(ctypes.c_double)),
    ]


class CR252VerifyReport(ctypes.Structure):
    _fields_ = [
        ("verified", ctypes.c_int),
        ("status", ctypes.c_int),
        ("cert_type", ctypes.c_int),
        ("decision", ctypes.c_int),
        ("dec_w1", ctypes.c_int),
        ("dec_w2", ctypes.c_int),
        ("verifier_mode", ctypes.c_int),
        ("mpfr_prec", ctypes.c_int),
        ("enable_cross_seg_reuse", ctypes.c_int),
        ("n_segments_checked", ctypes.c_int),
        ("failed_index", ctypes.c_int),
        ("reason", ctypes.c_char * 256),
        ("worst_H_lo", ctypes.c_double),
        ("worst_H_hi", ctypes.c_double),
        ("simplex_checks", ctypes.c_longlong),
        ("tail_checks", ctypes.c_longlong),
        ("erfc_calls", ctypes.c_longlong),
        ("exp_calls", ctypes.c_longlong),
        ("cache_step_hits", ctypes.c_longlong),
        ("cache_ep_hits", ctypes.c_longlong),
        ("aff_steps_evaluated", ctypes.c_longlong),
        ("noaff_steps_evaluated", ctypes.c_longlong),
        ("verify_ms", ctypes.c_double),
    ]


@dataclass
class Model1D:
    K: int
    has_markov_memory: bool
    mu0: float
    var0: float
    a: List[float]
    c: List[float]
    q: List[float]
    r: List[float]
    C_obs: List[float]
    d_obs: List[float]
    p_z0: List[float]
    kappa: List[List[float]]
    b_gate: List[List[float]]

    def to_c(self) -> CR252Model1D:
        cm = CR252Model1D()
        cm.K = self.K
        cm.has_markov_memory = 1 if self.has_markov_memory else 0
        cm.mu0 = float(self.mu0)
        cm.var0 = float(self.var0)
        for k in range(self.K):
            cm.a[k] = float(self.a[k])
            cm.c[k] = float(self.c[k])
            cm.q[k] = float(self.q[k])
            cm.r[k] = float(self.r[k])
            cm.C_obs[k] = float(self.C_obs[k])
            cm.d_obs[k] = float(self.d_obs[k])
            cm.p_z0[k] = float(self.p_z0[k])
        k_rows = self.K if self.has_markov_memory else 1
        for kp in range(k_rows):
            for m in range(self.K):
                cm.kappa[kp * R252_MAX_K + m] = float(self.kappa[kp][m])
                cm.b_gate[kp * R252_MAX_K + m] = float(self.b_gate[kp][m])
        return cm

    def to_dict(self) -> Dict:
        return {
            "K": self.K,
            "has_markov_memory": self.has_markov_memory,
            "mu0": self.mu0,
            "var0": self.var0,
            "a": list(self.a),
            "c": list(self.c),
            "q": list(self.q),
            "r": list(self.r),
            "C_obs": list(self.C_obs),
            "d_obs": list(self.d_obs),
            "p_z0": list(self.p_z0),
            "kappa": [list(row) for row in self.kappa],
            "b_gate": [list(row) for row in self.b_gate],
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Model1D":
        return cls(
            K=int(d["K"]),
            has_markov_memory=bool(d["has_markov_memory"]),
            mu0=float(d["mu0"]),
            var0=float(d["var0"]),
            a=[float(x) for x in d["a"]],
            c=[float(x) for x in d["c"]],
            q=[float(x) for x in d["q"]],
            r=[float(x) for x in d["r"]],
            C_obs=[float(x) for x in d["C_obs"]],
            d_obs=[float(x) for x in d["d_obs"]],
            p_z0=[float(x) for x in d["p_z0"]],
            kappa=[[float(x) for x in row] for row in d["kappa"]],
            b_gate=[[float(x) for x in row] for row in d["b_gate"]],
        )


@dataclass
class RiskSpec:
    K: int
    num_actions: int
    loss: List[List[float]]

    def to_c(self) -> CR252RiskSpec:
        cr = CR252RiskSpec()
        cr.K = self.K
        cr.num_actions = self.num_actions
        for a in range(self.num_actions):
            for m in range(self.K):
                cr.loss[a * R252_MAX_K + m] = float(self.loss[a][m])
        return cr

    def to_dict(self) -> Dict:
        return {
            "K": self.K,
            "num_actions": self.num_actions,
            "loss": [list(row) for row in self.loss],
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "RiskSpec":
        return cls(
            K=int(d["K"]),
            num_actions=int(d["num_actions"]),
            loss=[[float(x) for x in row] for row in d["loss"]],
        )


@dataclass
class SegmentSpec:
    s_a: float
    s_b: float
    alpha_step: float
    use_affine: bool
    n_cells_step: List[int]
    partitions_u: List[float]
    partitions_v: List[float]
    target_action: int = -1
    aff_step_mask: int = 0
    aff_mode_mask: int = 0

    def to_dict(self) -> Dict:
        return {
            "s_a": float(self.s_a),
            "s_b": float(self.s_b),
            "alpha_step": float(self.alpha_step),
            "use_affine": bool(self.use_affine),
            "aff_step_mask": int(self.aff_step_mask),
            "aff_mode_mask": int(self.aff_mode_mask),
            "target_action": int(self.target_action),
            "n_cells_step": [int(x) for x in self.n_cells_step],
            "partitions_u": [float(x) for x in self.partitions_u],
            "partitions_v": [float(x) for x in self.partitions_v],
        }


@dataclass
class WitnessSpec:
    s: float
    expected_decision: int
    use_affine: bool
    n_cells_step: List[int]
    partitions_u: List[float]
    partitions_v: List[float]
    aff_step_mask: int = 0
    aff_mode_mask: int = 0

    def to_dict(self) -> Dict:
        return {
            "s": float(self.s),
            "expected_decision": int(self.expected_decision),
            "use_affine": bool(self.use_affine),
            "aff_step_mask": int(self.aff_step_mask),
            "aff_mode_mask": int(self.aff_mode_mask),
            "n_cells_step": [int(x) for x in self.n_cells_step],
            "partitions_u": [float(x) for x in self.partitions_u],
            "partitions_v": [float(x) for x in self.partitions_v],
        }


@dataclass
class SegmentSpec2D:
    s_a: float
    s_b: float
    delta_a: float
    delta_b: float
    alpha_step: float
    use_affine: bool
    n_cells_step: List[int]
    partitions_u: List[float]
    partitions_v: List[float]
    target_action: int = -1
    aff_step_mask: int = 0
    aff_mode_mask: int = 0

    def to_dict(self) -> Dict:
        return {
            "s_a": float(self.s_a),
            "s_b": float(self.s_b),
            "delta_a": float(self.delta_a),
            "delta_b": float(self.delta_b),
            "alpha_step": float(self.alpha_step),
            "use_affine": bool(self.use_affine),
            "aff_step_mask": int(self.aff_step_mask),
            "aff_mode_mask": int(self.aff_mode_mask),
            "target_action": int(self.target_action),
            "n_cells_step": [int(x) for x in self.n_cells_step],
            "partitions_u": [float(x) for x in self.partitions_u],
            "partitions_v": [float(x) for x in self.partitions_v],
        }


@dataclass
class WitnessSpec2D:
    s: float
    delta: float
    expected_decision: int
    use_affine: bool
    n_cells_step: List[int]
    partitions_u: List[float]
    partitions_v: List[float]
    aff_step_mask: int = 0
    aff_mode_mask: int = 0

    def to_dict(self) -> Dict:
        return {
            "s": float(self.s),
            "delta": float(self.delta),
            "expected_decision": int(self.expected_decision),
            "use_affine": bool(self.use_affine),
            "aff_step_mask": int(self.aff_step_mask),
            "aff_mode_mask": int(self.aff_mode_mask),
            "n_cells_step": [int(x) for x in self.n_cells_step],
            "partitions_u": [float(x) for x in self.partitions_u],
            "partitions_v": [float(x) for x in self.partitions_v],
        }


_R267_RES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_R256_RES = os.path.join(os.path.dirname(os.path.dirname(_R267_RES)), "Gemini_Revision_R256_Shift_Value", "Gemini_Results")
_SEARCH_SO = os.path.join(_R256_RES, "bin", "libr252_search.so")
_VERIFIER_SO = os.path.join(_R267_RES, "bin", "libr267_verifier.so")

_lib_search = None
_lib_verifier = None


def get_search_lib():
    global _lib_search
    if _lib_search is None:
        _lib_search = ctypes.CDLL(_SEARCH_SO)
        _lib_search.r252_f64_dp_solve.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(CR252DPResult),
        ]
        _lib_search.r252_f64_dp_solve.restype = ctypes.c_int

        _lib_search.r252_f64_dp_taylor_param.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(CR252DPResult),
        ]
        _lib_search.r252_f64_dp_taylor_param.restype = ctypes.c_int

        _lib_search.r252_f64_dp_box.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(CR252DPResult),
        ]
        _lib_search.r252_f64_dp_box.restype = ctypes.c_int

        _lib_search.r252_gaussian_moment_ranges.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _lib_search.r252_gaussian_moment_ranges.restype = ctypes.c_int

        _lib_search.r256_f64_dp_solve_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(CR252DPResult),
        ]
        _lib_search.r256_f64_dp_solve_2d.restype = ctypes.c_int

        _lib_search.r256_f64_dp_taylor_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(CR252DPResult),
        ]
        _lib_search.r256_f64_dp_taylor_2d.restype = ctypes.c_int

        _lib_search.r256_f64_dp_box_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(CR252DPResult),
        ]
        _lib_search.r256_f64_dp_box_2d.restype = ctypes.c_int
    return _lib_search


class CR267AuxSpec(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_int),
        ("K", ctypes.c_int),
        ("d_aux", ctypes.c_int),
        ("y_aux", ctypes.POINTER(ctypes.c_double)),
        ("mu_aux", ctypes.POINTER(ctypes.c_double)),
        ("r_aux", ctypes.POINTER(ctypes.c_double)),
    ]


def get_verifier_lib():
    global _lib_verifier
    if _lib_verifier is None:
        _lib_verifier = ctypes.CDLL(_VERIFIER_SO)
        _lib_verifier.r252_verify_point_dp.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(CR252DPResult),
        ]
        _lib_verifier.r252_verify_point_dp.restype = ctypes.c_int

        _lib_verifier.r252_verify_segment_taylor.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(CR252DPResult),
        ]
        _lib_verifier.r252_verify_segment_taylor.restype = ctypes.c_int

        _lib_verifier.r252_verify_constant_certificate.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(CR252SegmentSpec),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(CR252VerifyReport),
        ]
        _lib_verifier.r252_verify_constant_certificate.restype = ctypes.c_int

        _lib_verifier.r252_verify_witness_certificate.argtypes = [
            ctypes.POINTER(CR252Model1D),
            ctypes.POINTER(CR252RiskSpec),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(CR252WitnessSpec),
            ctypes.POINTER(CR252WitnessSpec),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(CR252VerifyReport),
        ]
        _lib_verifier.r252_verify_witness_certificate.restype = ctypes.c_int

        _lib_verifier.r256_verify_point_dp_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CR252DPResult),
        ]
        _lib_verifier.r256_verify_point_dp_2d.restype = ctypes.c_int

        _lib_verifier.r256_verify_segment_taylor_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CR252DPResult),
        ]
        _lib_verifier.r256_verify_segment_taylor_2d.restype = ctypes.c_int

        _lib_verifier.r256_verify_constant_certificate_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(CR256SegmentSpec2D), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(CR252VerifyReport),
        ]
        _lib_verifier.r256_verify_constant_certificate_2d.restype = ctypes.c_int

        _lib_verifier.r256_verify_witness_certificate_2d.argtypes = [
            ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(CR256WitnessSpec2D), ctypes.POINTER(CR256WitnessSpec2D),
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(CR252VerifyReport),
        ]
        _lib_verifier.r256_verify_witness_certificate_2d.restype = ctypes.c_int
        if hasattr(_lib_verifier, "r261_warmup_tables"):
            _lib_verifier.r261_warmup_tables.argtypes = []
            _lib_verifier.r261_warmup_tables.restype = None
            _lib_verifier.r261_reset_stats.argtypes = []
            _lib_verifier.r261_reset_stats.restype = None
            _lib_verifier.r261_get_stats.argtypes = [
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int),
            ]
            _lib_verifier.r261_get_stats.restype = None
            _lib_verifier.r261_warmup_tables()
        if hasattr(_lib_verifier, "r267_clear_aux"):
            _lib_verifier.r267_clear_aux.argtypes = []
            _lib_verifier.r267_clear_aux.restype = None
            _lib_verifier.r267_set_aux_raw.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ]
            _lib_verifier.r267_set_aux_raw.restype = ctypes.c_int
            _lib_verifier.r267_set_aux_bound.argtypes = [
                ctypes.c_int, ctypes.POINTER(CR252Model1D), ctypes.POINTER(ctypes.c_double),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ]
            _lib_verifier.r267_set_aux_bound.restype = ctypes.c_int
            _lib_verifier.r267_verify_point_dp_2d_aux.argtypes = [
                ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(CR267AuxSpec), ctypes.POINTER(CR252DPResult),
            ]
            _lib_verifier.r267_verify_point_dp_2d_aux.restype = ctypes.c_int
            _lib_verifier.r267_verify_segment_taylor_2d_aux.argtypes = [
                ctypes.POINTER(CR252Model1D), ctypes.POINTER(CR252RiskSpec), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(CR267AuxSpec), ctypes.POINTER(CR252DPResult),
            ]
            _lib_verifier.r267_verify_segment_taylor_2d_aux.restype = ctypes.c_int
    return _lib_verifier


def clear_aux() -> None:
    get_verifier_lib().r267_clear_aux()


@contextlib.contextmanager
def aux_context(model: Model1D, y_seq: Sequence[float], y_aux: Sequence[Sequence[float]], mu_aux: Sequence[Sequence[float]], r_aux: Sequence[Sequence[float]]):
    lib = get_verifier_lib()
    T = len(y_seq); K = model.K; d = len(mu_aux[0])
    cm = model.to_c()
    cy = (ctypes.c_double * T)(*[float(v) for v in y_seq])
    fy = [float(v) for row in y_aux for v in row]
    fm = [float(v) for row in mu_aux for v in row]
    fr = [float(v) for row in r_aux for v in row]
    rc = lib.r267_set_aux_bound(1, ctypes.byref(cm), cy, T, K, d, (ctypes.c_double * len(fy))(*fy), (ctypes.c_double * len(fm))(*fm), (ctypes.c_double * len(fr))(*fr))
    if rc != 0:
        lib.r267_clear_aux()
        raise ValueError(f"r267_set_aux_bound rejected aux inputs: rc={rc}")
    try:
        yield
    finally:
        lib.r267_clear_aux()


def _c_double_arr(seq: Sequence[float]):
    n = len(seq)
    arr = (ctypes.c_double * n)(*seq)
    return arr, ctypes.cast(arr, ctypes.POINTER(ctypes.c_double))


def _c_int_arr(seq: Sequence[int]):
    n = len(seq)
    arr = (ctypes.c_int * n)(*seq)
    return arr, ctypes.cast(arr, ctypes.POINTER(ctypes.c_int))


def build_uniform_partitions(
    T: int, n_int: int, lo_arr: Sequence[float], hi_arr: Sequence[float]
) -> Tuple[List[int], List[float], List[float]]:
    n_cells = [n_int + 2] * T
    u_flat: List[float] = []
    v_flat: List[float] = []
    for t in range(T):
        lo = float(lo_arr[t])
        hi = float(hi_arr[t])
        step = (hi - lo) / float(n_int)
        edges = [lo + i * step for i in range(n_int + 1)]
        edges[-1] = hi
        u_flat.append(float("-inf"))
        u_flat.extend(edges)
        v_flat.extend(edges)
        v_flat.append(float("inf"))
    return n_cells, u_flat, v_flat


def unpack_dp_result(res: CR252DPResult, A: int, T: int = 0, K: int = 0) -> Dict:
    def _mat(buf) -> List[List[float]]:
        return [[float(buf[a * R252_MAX_A + b]) for b in range(A)] for a in range(A)]

    out = {
        "status": int(res.status),
        "decision": int(res.decision),
        "certified": bool(res.certified),
        "target_action": int(res.target_action),
        "mpfr_prec": int(res.mpfr_prec),
        "verifier_mode": int(res.verifier_mode),
        "H_lo": _mat(res.H_lo),
        "H_hi": _mat(res.H_hi),
        "DH_lo": _mat(res.DH_lo),
        "DH_hi": _mat(res.DH_hi),
        "c1_lo": _mat(res.c1_lo),
        "c1_hi": _mat(res.c1_hi),
        "c2_lo": _mat(res.c2_lo),
        "c2_hi": _mat(res.c2_hi),
        "c3_lo": _mat(res.c3_lo),
        "c3_hi": _mat(res.c3_hi),
        "R_lo": _mat(res.R_lo),
        "R_hi": _mat(res.R_hi),
        "H_raw_lo": _mat(res.H_raw_lo),
        "H_raw_hi": _mat(res.H_raw_hi),
        "simplex_checks": int(res.simplex_checks),
        "tail_checks": int(res.tail_checks),
        "erfc_calls": int(res.erfc_calls),
        "exp_calls": int(res.exp_calls),
        "wall_ms": float(res.wall_ms),
    }
    if T > 0:
        out["step_wrap_excess"] = [float(res.step_wrap_excess[t]) for t in range(T)]
        out["step_osc_contrib"] = [float(res.step_osc_contrib[t]) for t in range(T)]
        if K > 0:
            out["step_mode_wrap_excess"] = [
                [float(res.step_mode_wrap_excess[t * R252_MAX_K + m]) for m in range(K)]
                for t in range(T)
            ]
    return out


def unpack_verify_report(rep: CR252VerifyReport) -> Dict:
    return {
        "verified": bool(rep.verified),
        "status": int(rep.status),
        "cert_type": int(rep.cert_type),
        "decision": int(rep.decision),
        "dec_w1": int(rep.dec_w1),
        "dec_w2": int(rep.dec_w2),
        "verifier_mode": int(rep.verifier_mode),
        "mpfr_prec": int(rep.mpfr_prec),
        "enable_cross_seg_reuse": bool(rep.enable_cross_seg_reuse),
        "n_segments_checked": int(rep.n_segments_checked),
        "failed_index": int(rep.failed_index),
        "reason": rep.reason.decode("utf-8", errors="replace"),
        "worst_H_lo": float(rep.worst_H_lo),
        "worst_H_hi": float(rep.worst_H_hi),
        "simplex_checks": int(rep.simplex_checks),
        "tail_checks": int(rep.tail_checks),
        "erfc_calls": int(rep.erfc_calls),
        "exp_calls": int(rep.exp_calls),
        "cache_step_hits": int(rep.cache_step_hits),
        "cache_ep_hits": int(rep.cache_ep_hits),
        "aff_steps_evaluated": int(rep.aff_steps_evaluated),
        "noaff_steps_evaluated": int(rep.noaff_steps_evaluated),
        "verify_ms": float(rep.verify_ms),
    }


def gaussian_moment_ranges(
    model: Model1D, y_seq: Sequence[float], s_min: float, s_max: float, n_sigma: float = 4.5
) -> Tuple[List[float], List[float]]:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    lo_buf = (ctypes.c_double * T)()
    hi_buf = (ctypes.c_double * T)()
    rc = lib.r252_gaussian_moment_ranges(
        ctypes.byref(cm),
        y_ptr,
        T,
        float(s_min),
        float(s_max),
        float(n_sigma),
        ctypes.cast(lo_buf, ctypes.POINTER(ctypes.c_double)),
        ctypes.cast(hi_buf, ctypes.POINTER(ctypes.c_double)),
    )
    if rc != R252_OK:
        raise RuntimeError(f"r252_gaussian_moment_ranges failed with code {rc}")
    return [float(lo_buf[t]) for t in range(T)], [float(hi_buf[t]) for t in range(T)]


def f64_dp_solve(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    n_cells_step: Sequence[int],
    partitions_u: Sequence[float],
    partitions_v: Sequence[float],
    s_val: float,
    target_action: int = -1,
    dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0,
    aff_mode_mask: int = 0,
    want_contrib: bool = False,
) -> Dict:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    tot_cells = sum(int(x) for x in n_cells_step)
    res = CR252DPResult()
    if want_contrib:
        dp_flags |= R252_DP_CONTRIB_MAP
        cell_buf = (ctypes.c_double * tot_cells)()
        step_buf = (ctypes.c_double * T)()
        p_cell = ctypes.cast(cell_buf, ctypes.POINTER(ctypes.c_double))
        p_step = ctypes.cast(step_buf, ctypes.POINTER(ctypes.c_double))
    else:
        cell_buf = None
        step_buf = None
        p_cell = None
        p_step = None
    lib.r252_f64_dp_solve(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        nc_ptr,
        pu_ptr,
        pv_ptr,
        float(s_val),
        int(target_action),
        int(dp_flags),
        ctypes.c_uint64(aff_step_mask),
        ctypes.c_uint32(aff_mode_mask),
        p_cell,
        p_step,
        ctypes.byref(res),
    )
    out = unpack_dp_result(res, risk.num_actions, T=T if want_contrib else 0, K=model.K if want_contrib else 0)
    if want_contrib:
        out["cell_contrib"] = [float(cell_buf[i]) for i in range(tot_cells)]
        out["step_contrib"] = [float(step_buf[t]) for t in range(T)]
    return out


def f64_dp_taylor_param(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    n_cells_step: Sequence[int],
    partitions_u: Sequence[float],
    partitions_v: Sequence[float],
    s_a: float,
    s_b: float,
    alpha_step: float,
    target_action: int = -1,
    dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0,
    aff_mode_mask: int = 0,
    want_contrib: bool = False,
) -> Dict:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    tot_cells = sum(int(x) for x in n_cells_step)
    res = CR252DPResult()
    if want_contrib:
        dp_flags |= R252_DP_CONTRIB_MAP
        cell_buf = (ctypes.c_double * tot_cells)()
        step_buf = (ctypes.c_double * T)()
        p_cell = ctypes.cast(cell_buf, ctypes.POINTER(ctypes.c_double))
        p_step = ctypes.cast(step_buf, ctypes.POINTER(ctypes.c_double))
    else:
        cell_buf = None
        step_buf = None
        p_cell = None
        p_step = None
    lib.r252_f64_dp_taylor_param(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        nc_ptr,
        pu_ptr,
        pv_ptr,
        float(s_a),
        float(s_b),
        float(alpha_step),
        int(target_action),
        int(dp_flags),
        ctypes.c_uint64(aff_step_mask),
        ctypes.c_uint32(aff_mode_mask),
        p_cell,
        p_step,
        ctypes.byref(res),
    )
    out = unpack_dp_result(res, risk.num_actions, T=T if want_contrib else 0, K=model.K if want_contrib else 0)
    if want_contrib:
        out["cell_contrib"] = [float(cell_buf[i]) for i in range(tot_cells)]
        out["step_contrib"] = [float(step_buf[t]) for t in range(T)]
    return out


def f64_dp_box(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    n_cells_step: Sequence[int],
    partitions_u: Sequence[float],
    partitions_v: Sequence[float],
    s_a: float,
    s_b: float,
    target_action: int = -1,
    dp_flags: int = R252_DP_CONVEX_SOFTMAX | R252_DP_SIGNED_SENS,
    want_contrib: bool = False,
) -> Dict:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    tot_cells = sum(int(x) for x in n_cells_step)
    res = CR252DPResult()
    if want_contrib:
        dp_flags |= R252_DP_CONTRIB_MAP
        cell_buf = (ctypes.c_double * tot_cells)()
        step_buf = (ctypes.c_double * T)()
        p_cell = ctypes.cast(cell_buf, ctypes.POINTER(ctypes.c_double))
        p_step = ctypes.cast(step_buf, ctypes.POINTER(ctypes.c_double))
    else:
        cell_buf = None
        step_buf = None
        p_cell = None
        p_step = None
    lib.r252_f64_dp_box(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        nc_ptr,
        pu_ptr,
        pv_ptr,
        float(s_a),
        float(s_b),
        int(target_action),
        int(dp_flags),
        p_cell,
        p_step,
        ctypes.byref(res),
    )
    out = unpack_dp_result(res, risk.num_actions)
    if want_contrib:
        out["cell_contrib"] = [float(cell_buf[i]) for i in range(tot_cells)]
        out["step_contrib"] = [float(step_buf[t]) for t in range(T)]
    return out


def verify_point_dp(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    n_cells_step: Sequence[int],
    partitions_u: Sequence[float],
    partitions_v: Sequence[float],
    s_val: float,
    target_action: int = -1,
    use_affine: bool = True,
    aff_step_mask: int = 0,
    aff_mode_mask: int = 0,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    res = CR252DPResult()
    lib.r252_verify_point_dp(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        nc_ptr,
        pu_ptr,
        pv_ptr,
        float(s_val),
        int(target_action),
        1 if use_affine else 0,
        ctypes.c_uint64(aff_step_mask),
        ctypes.c_uint32(aff_mode_mask),
        int(verifier_mode),
        int(mpfr_prec),
        ctypes.byref(res),
    )
    return unpack_dp_result(res, risk.num_actions)


def verify_segment_taylor(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    n_cells_step: Sequence[int],
    partitions_u: Sequence[float],
    partitions_v: Sequence[float],
    s_a: float,
    s_b: float,
    alpha_step: float,
    target_action: int = -1,
    use_affine: bool = True,
    aff_step_mask: int = 0,
    aff_mode_mask: int = 0,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    res = CR252DPResult()
    lib.r252_verify_segment_taylor(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        nc_ptr,
        pu_ptr,
        pv_ptr,
        float(s_a),
        float(s_b),
        float(alpha_step),
        int(target_action),
        1 if use_affine else 0,
        ctypes.c_uint64(aff_step_mask),
        ctypes.c_uint32(aff_mode_mask),
        int(verifier_mode),
        int(mpfr_prec),
        ctypes.byref(res),
    )
    return unpack_dp_result(res, risk.num_actions)


def verify_constant_certificate(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    target_decision: int,
    segments: Sequence[SegmentSpec],
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
    enable_cross_seg_reuse: bool = True,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    n_seg = len(segments)
    c_segs = (CR252SegmentSpec * n_seg)()
    keep_alive = []
    for i, seg in enumerate(segments):
        nc_buf, nc_ptr = _c_int_arr(seg.n_cells_step)
        pu_buf, pu_ptr = _c_double_arr(seg.partitions_u)
        pv_buf, pv_ptr = _c_double_arr(seg.partitions_v)
        keep_alive.append((nc_buf, pu_buf, pv_buf))
        c_segs[i].s_a = float(seg.s_a)
        c_segs[i].s_b = float(seg.s_b)
        c_segs[i].alpha_step = float(seg.alpha_step)
        c_segs[i].use_affine = 1 if seg.use_affine else 0
        c_segs[i].aff_step_mask = ctypes.c_uint64(seg.aff_step_mask)
        c_segs[i].aff_mode_mask = ctypes.c_uint32(seg.aff_mode_mask)
        c_segs[i].target_action = int(seg.target_action)
        c_segs[i].n_cells_step = nc_ptr
        c_segs[i].partitions_u = pu_ptr
        c_segs[i].partitions_v = pv_ptr

    rep = CR252VerifyReport()
    lib.r252_verify_constant_certificate(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        float(s_min),
        float(s_max),
        int(target_decision),
        c_segs,
        n_seg,
        int(verifier_mode),
        int(mpfr_prec),
        1 if enable_cross_seg_reuse else 0,
        ctypes.byref(rep),
    )
    return unpack_verify_report(rep)


def verify_witness_certificate(
    model: Model1D,
    risk: RiskSpec,
    y_seq: Sequence[float],
    s_min: float,
    s_max: float,
    w1: WitnessSpec,
    w2: WitnessSpec,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq)
    cm = model.to_c()
    cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)

    nc1_buf, nc1_ptr = _c_int_arr(w1.n_cells_step)
    pu1_buf, pu1_ptr = _c_double_arr(w1.partitions_u)
    pv1_buf, pv1_ptr = _c_double_arr(w1.partitions_v)
    cw1 = CR252WitnessSpec(
        s=float(w1.s),
        expected_decision=int(w1.expected_decision),
        use_affine=1 if w1.use_affine else 0,
        aff_step_mask=ctypes.c_uint64(w1.aff_step_mask),
        aff_mode_mask=ctypes.c_uint32(w1.aff_mode_mask),
        n_cells_step=nc1_ptr,
        partitions_u=pu1_ptr,
        partitions_v=pv1_ptr,
    )

    nc2_buf, nc2_ptr = _c_int_arr(w2.n_cells_step)
    pu2_buf, pu2_ptr = _c_double_arr(w2.partitions_u)
    pv2_buf, pv2_ptr = _c_double_arr(w2.partitions_v)
    cw2 = CR252WitnessSpec(
        s=float(w2.s),
        expected_decision=int(w2.expected_decision),
        use_affine=1 if w2.use_affine else 0,
        aff_step_mask=ctypes.c_uint64(w2.aff_step_mask),
        aff_mode_mask=ctypes.c_uint32(w2.aff_mode_mask),
        n_cells_step=nc2_ptr,
        partitions_u=pu2_ptr,
        partitions_v=pv2_ptr,
    )

    rep = CR252VerifyReport()
    lib.r252_verify_witness_certificate(
        ctypes.byref(cm),
        ctypes.byref(cr),
        y_ptr,
        T,
        float(s_min),
        float(s_max),
        ctypes.byref(cw1),
        ctypes.byref(cw2),
        int(verifier_mode),
        int(mpfr_prec),
        ctypes.byref(rep),
    )
    return unpack_verify_report(rep)


def _flatten_part(item: Dict, T: int) -> Tuple[List[int], List[float], List[float]]:
    if "n_cells_step" in item and "partitions_u" in item and "partitions_v" in item:
        ncs = [int(x) for x in item["n_cells_step"]]
        pu_f = [float(x) for x in item["partitions_u"]]
        pv_f = [float(x) for x in item["partitions_v"]]
        if len(ncs) != T:
            raise ValueError(f"n_cells_step length {len(ncs)} != T={T}")
        if any(nc < 3 or nc > R252_MAX_CELLS_STEP for nc in ncs):
            raise ValueError(f"cell count out of [3, {R252_MAX_CELLS_STEP}]: {ncs}")
        tot = sum(ncs)
        if len(pu_f) != tot or len(pv_f) != tot:
            raise ValueError(f"partition length mismatch: got ({len(pu_f)}, {len(pv_f)}), expected {tot}")
        return ncs, pu_f, pv_f
    pu = item["pu"]
    pv = item["pv"]
    if len(pu) != T or len(pv) != T:
        raise ValueError(f"pu/pv length ({len(pu)}, {len(pv)}) != T={T}")
    ncs = [len(pu[t]) for t in range(T)]
    for t in range(T):
        if len(pv[t]) != ncs[t] or ncs[t] < 3 or ncs[t] > R252_MAX_CELLS_STEP:
            raise ValueError(f"step {t} partition length invalid: u={len(pu[t])}, v={len(pv[t])}")
    pu_f = [float(x) for row in pu for x in row]
    pv_f = [float(x) for row in pv for x in row]
    return ncs, pu_f, pv_f


def verify_certificate_mpfr(
    y_seq: Sequence[float],
    m_dict: Dict,
    loss: Sequence[Sequence[float]],
    s_min: float,
    s_max: float,
    certificate: Dict,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q,
    mpfr_prec: int = 128,
    enable_cross_seg_reuse: bool = True,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    status = certificate.get("status")
    if status == "CERTIFIED_CONSTANT":
        d_star = int(certificate["decision"])
        segs = []
        try:
            for sg in certificate["segments"]:
                ncs, pu_f, pv_f = _flatten_part(sg, T)
                segs.append(
                    SegmentSpec(
                        s_a=float(sg.get("s_a", sg.get("sa"))),
                        s_b=float(sg.get("s_b", sg.get("sb"))),
                        alpha_step=float(sg["alpha_step"]),
                        use_affine=bool(sg.get("use_affine", True)),
                        aff_step_mask=int(sg.get("aff_step_mask", 0)),
                        aff_mode_mask=int(sg.get("aff_mode_mask", 0)),
                        target_action=int(sg.get("target_action", d_star)),
                        n_cells_step=ncs,
                        partitions_u=pu_f,
                        partitions_v=pv_f,
                    )
                )
        except (ValueError, KeyError, TypeError) as exc:
            return {"verified": False, "status": "FAILED", "reason": str(exc)}
        rep = verify_constant_certificate(
            model, risk, y_seq, s_min, s_max, d_star, segs,
            verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
            enable_cross_seg_reuse=enable_cross_seg_reuse,
        )
        rep["status"] = "CERTIFIED_CONSTANT" if rep["verified"] else "FAILED"
        return rep
    elif status == "INCONSISTENT":
        w_list = certificate["witnesses"]
        if len(w_list) != 2:
            return {"verified": False, "status": "FAILED", "reason": "expected 2 witnesses"}
        w_specs = []
        try:
            for w in w_list:
                ncs, pu_f, pv_f = _flatten_part(w, T)
                t_dec = int(w.get("expected_decision", w.get("decision", -1)))
                w_specs.append(
                    WitnessSpec(
                        s=float(w["s"]),
                        expected_decision=t_dec,
                        use_affine=bool(w.get("use_affine", True)),
                        aff_step_mask=int(w.get("aff_step_mask", 0)),
                        aff_mode_mask=int(w.get("aff_mode_mask", 0)),
                        n_cells_step=ncs,
                        partitions_u=pu_f,
                        partitions_v=pv_f,
                    )
                )
        except (ValueError, KeyError, TypeError) as exc:
            return {"verified": False, "status": "FAILED", "reason": str(exc)}
        rep = verify_witness_certificate(
            model, risk, y_seq, s_min, s_max, w_specs[0], w_specs[1],
            verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
        )
        rep["status"] = "INCONSISTENT" if rep["verified"] else "FAILED"
        rep["decisions"] = [rep["dec_w1"], rep["dec_w2"]]
        return rep
    else:
        return {"verified": False, "status": "FAILED", "reason": f"unknown status {status}"}


def _pack_nested_mesh(pu: Sequence[Sequence[float]], pv: Sequence[Sequence[float]]) -> Tuple[List[int], List[float], List[float]]:
    ncs = [len(row) for row in pu]
    pu_f = [float(x) for row in pu for x in row]
    pv_f = [float(x) for row in pv for x in row]
    return ncs, pu_f, pv_f


def search_point_f64(
    y_seq: Sequence[float],
    m_dict: Dict,
    loss: Sequence[Sequence[float]],
    pu: Sequence[Sequence[float]],
    pv: Sequence[Sequence[float]],
    s_val: float,
    target_action: int = -1,
    dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0,
    aff_mode_mask: int = 0,
    want_contrib: bool = False,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    ncs, pu_f, pv_f = _pack_nested_mesh(pu, pv)
    out = f64_dp_solve(
        model, risk, y_seq, ncs, pu_f, pv_f, s_val,
        target_action=target_action, dp_flags=dp_flags,
        aff_step_mask=aff_step_mask, aff_mode_mask=aff_mode_mask,
        want_contrib=want_contrib,
    )
    if want_contrib and out["status"] == R252_OK and "cell_contrib" in out:
        flat_c = out["cell_contrib"]
        nested = []
        off = 0
        for t in range(T):
            nc = ncs[t]
            nested.append(flat_c[off : off + nc])
            off += nc
        out["cell_contrib"] = nested
    return out


def search_taylor_f64(
    y_seq: Sequence[float],
    m_dict: Dict,
    loss: Sequence[Sequence[float]],
    pu: Sequence[Sequence[float]],
    pv: Sequence[Sequence[float]],
    s_a: float,
    s_b: float,
    alpha_step: float,
    target_action: int = -1,
    dp_flags: int = R252_DP_CONVEX_SOFTMAX | R252_DP_AFFINE_CELL,
    aff_step_mask: int = 0,
    aff_mode_mask: int = 0,
    want_contrib: bool = False,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    ncs, pu_f, pv_f = _pack_nested_mesh(pu, pv)
    out = f64_dp_taylor_param(
        model, risk, y_seq, ncs, pu_f, pv_f, s_a, s_b, alpha_step,
        target_action=target_action, dp_flags=dp_flags,
        aff_step_mask=aff_step_mask, aff_mode_mask=aff_mode_mask,
        want_contrib=want_contrib,
    )
    if want_contrib and out["status"] == R252_OK and "cell_contrib" in out:
        flat_c = out["cell_contrib"]
        nested = []
        off = 0
        for t in range(T):
            nc = ncs[t]
            nested.append(flat_c[off : off + nc])
            off += nc
        out["cell_contrib"] = nested
    return out


def search_box_f64(
    y_seq: Sequence[float],
    m_dict: Dict,
    loss: Sequence[Sequence[float]],
    pu: Sequence[Sequence[float]],
    pv: Sequence[Sequence[float]],
    s_a: float,
    s_b: float,
    target_action: int = -1,
    dp_flags: int = R252_DP_CONVEX_SOFTMAX,
    want_contrib: bool = False,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    ncs, pu_f, pv_f = _pack_nested_mesh(pu, pv)
    out = f64_dp_box(
        model, risk, y_seq, ncs, pu_f, pv_f, s_a, s_b,
        target_action=target_action, dp_flags=dp_flags,
        want_contrib=want_contrib,
    )
    if want_contrib and out["status"] == R252_OK and "cell_contrib" in out:
        flat_c = out["cell_contrib"]
        nested = []
        off = 0
        for t in range(T):
            nc = ncs[t]
            nested.append(flat_c[off : off + nc])
            off += nc
        out["cell_contrib"] = nested
    return out


def make_localized_partitions_f64(
    y_seq: Sequence[float],
    m_dict: Dict,
    s_min: float,
    s_max: float,
    N_interior: int,
    n_sigma: float = 3.8,
    tail_bound: float = 8.0,
) -> Tuple[List[List[float]], List[List[float]]]:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    lo_arr, hi_arr = gaussian_moment_ranges(model, y_seq, s_min, s_max, n_sigma=n_sigma)
    mu0_lo = float(m_dict["mu0"]) - 2.8 * math.sqrt(float(m_dict["var0"]))
    mu0_hi = float(m_dict["mu0"]) + 2.8 * math.sqrt(float(m_dict["var0"]))
    pu, pv = [], []
    N = int(N_interior)
    for t in range(T):
        c_lo = float(lo_arr[t])
        c_hi = float(hi_arr[t])
        if c_hi <= c_lo + 0.08:
            mid = 0.5 * (c_lo + c_hi)
            c_lo, c_hi = mid - 0.04, mid + 0.04
        loc_span = max(0.25, c_hi - c_lo)
        tb_lo = max(-tail_bound, c_lo - max(0.8, 1.5 * loc_span))
        tb_hi = min(tail_bound, c_hi + max(0.8, 1.5 * loc_span))
        if t == 0:
            tb_lo = max(-tail_bound, min(tb_lo, mu0_lo))
            tb_hi = min(tail_bound, max(tb_hi, mu0_hi))
        c_lo = max(tb_lo + 0.05, c_lo)
        c_hi = min(tb_hi - 0.05, c_hi)
        n_core = max(12, int(round(0.80 * N)))
        n_rem = max(2, N - n_core)
        n_l = max(1, n_rem // 2)
        n_r = max(1, n_rem - n_l)
        edges = [tb_lo]
        for i in range(1, n_l):
            edges.append(c_lo - (c_lo - tb_lo) * (((n_l - i) / n_l) ** 2.0))
        edges.append(c_lo)
        for i in range(1, n_core):
            edges.append(c_lo + (c_hi - c_lo) * (i / n_core))
        edges.append(c_hi)
        for i in range(1, n_r):
            edges.append(c_hi + (tb_hi - c_hi) * ((i / n_r) ** 2.0))
        edges.append(tb_hi)
        clean = [edges[0]]
        for x in edges[1:]:
            if x > clean[-1] + 1e-7:
                clean.append(x)
        while len(clean) - 1 < N:
            best_i = max(range(len(clean) - 1), key=lambda k: clean[k + 1] - clean[k])
            clean.insert(best_i + 1, 0.5 * (clean[best_i] + clean[best_i + 1]))
        pu.append([-float("inf")] + clean[:-1] + [clean[-1]])
        pv.append([clean[0]] + clean[1:] + [float("inf")])
    return pu, pv


# ---------------- R256 Joint 2D (s, delta) Python Wrappers ----------------

def f64_dp_solve_2d(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    n_cells_step: Sequence[int], partitions_u: Sequence[float], partitions_v: Sequence[float],
    s_val: float, delta_a: float, delta_b: float,
    target_action: int = -1, dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0, aff_mode_mask: int = 0, want_contrib: bool = False,
) -> Dict:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c(); cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    tot_cells = sum(n_cells_step)
    cc_buf = (ctypes.c_double * tot_cells)() if want_contrib else None
    sc_buf = (ctypes.c_double * T)() if want_contrib else None
    res = CR252DPResult()
    flags = dp_flags | (R252_DP_CONTRIB_MAP if want_contrib else 0)
    lib.r256_f64_dp_solve_2d(
        ctypes.byref(cm), ctypes.byref(cr), y_ptr, T, nc_ptr, pu_ptr, pv_ptr,
        float(s_val), float(delta_a), float(delta_b), int(target_action), int(flags),
        ctypes.c_uint64(aff_step_mask), ctypes.c_uint32(aff_mode_mask),
        ctypes.cast(cc_buf, ctypes.POINTER(ctypes.c_double)) if cc_buf else None,
        ctypes.cast(sc_buf, ctypes.POINTER(ctypes.c_double)) if sc_buf else None,
        ctypes.byref(res),
    )
    out = unpack_dp_result(res, risk.num_actions, T, model.K)
    if want_contrib:
        out["cell_contrib"] = [cc_buf[i] for i in range(tot_cells)]
        out["step_contrib"] = [sc_buf[t] for t in range(T)]
    return out


def f64_dp_taylor_2d(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    n_cells_step: Sequence[int], partitions_u: Sequence[float], partitions_v: Sequence[float],
    s_a: float, s_b: float, delta_a: float, delta_b: float, alpha_step: float,
    target_action: int = -1, dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0, aff_mode_mask: int = 0, want_contrib: bool = False,
) -> Dict:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c(); cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    tot_cells = sum(n_cells_step)
    cc_buf = (ctypes.c_double * tot_cells)() if want_contrib else None
    sc_buf = (ctypes.c_double * T)() if want_contrib else None
    res = CR252DPResult()
    flags = dp_flags | (R252_DP_CONTRIB_MAP if want_contrib else 0)
    lib.r256_f64_dp_taylor_2d(
        ctypes.byref(cm), ctypes.byref(cr), y_ptr, T, nc_ptr, pu_ptr, pv_ptr,
        float(s_a), float(s_b), float(delta_a), float(delta_b), float(alpha_step),
        int(target_action), int(flags),
        ctypes.c_uint64(aff_step_mask), ctypes.c_uint32(aff_mode_mask),
        ctypes.cast(cc_buf, ctypes.POINTER(ctypes.c_double)) if cc_buf else None,
        ctypes.cast(sc_buf, ctypes.POINTER(ctypes.c_double)) if sc_buf else None,
        ctypes.byref(res),
    )
    out = unpack_dp_result(res, risk.num_actions, T, model.K)
    if want_contrib:
        out["cell_contrib"] = [cc_buf[i] for i in range(tot_cells)]
        out["step_contrib"] = [sc_buf[t] for t in range(T)]
    return out


def f64_dp_box_2d(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    n_cells_step: Sequence[int], partitions_u: Sequence[float], partitions_v: Sequence[float],
    s_a: float, s_b: float, delta_a: float, delta_b: float,
    target_action: int = -1, dp_flags: int = R252_DP_CONVEX_SOFTMAX, want_contrib: bool = False,
) -> Dict:
    lib = get_search_lib()
    T = len(y_seq)
    cm = model.to_c(); cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    tot_cells = sum(n_cells_step)
    cc_buf = (ctypes.c_double * tot_cells)() if want_contrib else None
    sc_buf = (ctypes.c_double * T)() if want_contrib else None
    res = CR252DPResult()
    flags = dp_flags | (R252_DP_CONTRIB_MAP if want_contrib else 0)
    lib.r256_f64_dp_box_2d(
        ctypes.byref(cm), ctypes.byref(cr), y_ptr, T, nc_ptr, pu_ptr, pv_ptr,
        float(s_a), float(s_b), float(delta_a), float(delta_b), int(target_action), int(flags),
        ctypes.cast(cc_buf, ctypes.POINTER(ctypes.c_double)) if cc_buf else None,
        ctypes.cast(sc_buf, ctypes.POINTER(ctypes.c_double)) if sc_buf else None,
        ctypes.byref(res),
    )
    out = unpack_dp_result(res, risk.num_actions, T, model.K)
    if want_contrib:
        out["cell_contrib"] = [cc_buf[i] for i in range(tot_cells)]
        out["step_contrib"] = [sc_buf[t] for t in range(T)]
    return out


def solve_point_f64_2d(
    y_seq: Sequence[float], m_dict: Dict, loss: Sequence[Sequence[float]],
    pu: Sequence[Sequence[float]], pv: Sequence[Sequence[float]],
    s_val: float, delta_a: float, delta_b: float,
    target_action: int = -1, dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0, aff_mode_mask: int = 0, want_contrib: bool = False,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    ncs, pu_f, pv_f = _pack_nested_mesh(pu, pv)
    out = f64_dp_solve_2d(
        model, risk, y_seq, ncs, pu_f, pv_f, s_val, delta_a, delta_b,
        target_action=target_action, dp_flags=dp_flags,
        aff_step_mask=aff_step_mask, aff_mode_mask=aff_mode_mask, want_contrib=want_contrib,
    )
    if want_contrib and out["status"] == R252_OK and "cell_contrib" in out:
        flat_c = out["cell_contrib"]; nested = []; off = 0
        for t in range(T):
            nc = ncs[t]; nested.append(flat_c[off : off + nc]); off += nc
        out["cell_contrib"] = nested
    return out


def solve_segment_taylor_f64_2d(
    y_seq: Sequence[float], m_dict: Dict, loss: Sequence[Sequence[float]],
    pu: Sequence[Sequence[float]], pv: Sequence[Sequence[float]],
    s_a: float, s_b: float, delta_a: float, delta_b: float, alpha_step: float,
    target_action: int = -1, dp_flags: int = R252_DP_ALL,
    aff_step_mask: int = 0, aff_mode_mask: int = 0, want_contrib: bool = False,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    ncs, pu_f, pv_f = _pack_nested_mesh(pu, pv)
    out = f64_dp_taylor_2d(
        model, risk, y_seq, ncs, pu_f, pv_f, s_a, s_b, delta_a, delta_b, alpha_step,
        target_action=target_action, dp_flags=dp_flags,
        aff_step_mask=aff_step_mask, aff_mode_mask=aff_mode_mask, want_contrib=want_contrib,
    )
    if want_contrib and out["status"] == R252_OK and "cell_contrib" in out:
        flat_c = out["cell_contrib"]; nested = []; off = 0
        for t in range(T):
            nc = ncs[t]; nested.append(flat_c[off : off + nc]); off += nc
        out["cell_contrib"] = nested
    return out


def solve_box_f64_2d(
    y_seq: Sequence[float], m_dict: Dict, loss: Sequence[Sequence[float]],
    pu: Sequence[Sequence[float]], pv: Sequence[Sequence[float]],
    s_a: float, s_b: float, delta_a: float, delta_b: float,
    target_action: int = -1, dp_flags: int = R252_DP_CONVEX_SOFTMAX, want_contrib: bool = False,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    ncs, pu_f, pv_f = _pack_nested_mesh(pu, pv)
    out = f64_dp_box_2d(
        model, risk, y_seq, ncs, pu_f, pv_f, s_a, s_b, delta_a, delta_b,
        target_action=target_action, dp_flags=dp_flags, want_contrib=want_contrib,
    )
    if want_contrib and out["status"] == R252_OK and "cell_contrib" in out:
        flat_c = out["cell_contrib"]; nested = []; off = 0
        for t in range(T):
            nc = ncs[t]; nested.append(flat_c[off : off + nc]); off += nc
        out["cell_contrib"] = nested
    return out


def verify_point_dp_2d(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    n_cells_step: Sequence[int], partitions_u: Sequence[float], partitions_v: Sequence[float],
    s_val: float, delta_a: float, delta_b: float,
    target_action: int = -1, use_affine: bool = True,
    aff_step_mask: int = 0, aff_mode_mask: int = 0,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q, mpfr_prec: int = 128,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq); cm = model.to_c(); cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc_buf, nc_ptr = _c_int_arr(n_cells_step)
    pu_buf, pu_ptr = _c_double_arr(partitions_u)
    pv_buf, pv_ptr = _c_double_arr(partitions_v)
    res = CR252DPResult()
    lib.r256_verify_point_dp_2d(
        ctypes.byref(cm), ctypes.byref(cr), y_ptr, T, nc_ptr, pu_ptr, pv_ptr,
        float(s_val), float(delta_a), float(delta_b), int(target_action), 1 if use_affine else 0,
        ctypes.c_uint64(aff_step_mask), ctypes.c_uint32(aff_mode_mask),
        int(verifier_mode), int(mpfr_prec), ctypes.byref(res),
    )
    return unpack_dp_result(res, risk.num_actions, T, model.K)


def verify_constant_certificate_2d(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    s_min: float, s_max: float, delta_min: float, delta_max: float,
    target_decision: int, segments: Sequence[SegmentSpec2D],
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q, mpfr_prec: int = 128,
    enable_cross_seg_reuse: bool = True,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq); cm = model.to_c(); cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    n_seg = len(segments)
    c_segs = (CR256SegmentSpec2D * n_seg)()
    keep_alive = []
    for i, seg in enumerate(segments):
        nc_buf, nc_ptr = _c_int_arr(seg.n_cells_step)
        pu_buf, pu_ptr = _c_double_arr(seg.partitions_u)
        pv_buf, pv_ptr = _c_double_arr(seg.partitions_v)
        keep_alive.append((nc_buf, pu_buf, pv_buf))
        c_segs[i].s_a = float(seg.s_a); c_segs[i].s_b = float(seg.s_b)
        c_segs[i].delta_a = float(seg.delta_a); c_segs[i].delta_b = float(seg.delta_b)
        c_segs[i].alpha_step = float(seg.alpha_step)
        c_segs[i].use_affine = 1 if seg.use_affine else 0
        c_segs[i].aff_step_mask = ctypes.c_uint64(seg.aff_step_mask)
        c_segs[i].aff_mode_mask = ctypes.c_uint32(seg.aff_mode_mask)
        c_segs[i].target_action = int(seg.target_action)
        c_segs[i].n_cells_step = nc_ptr; c_segs[i].partitions_u = pu_ptr; c_segs[i].partitions_v = pv_ptr
    rep = CR252VerifyReport()
    lib.r256_verify_constant_certificate_2d(
        ctypes.byref(cm), ctypes.byref(cr), y_ptr, T,
        float(s_min), float(s_max), float(delta_min), float(delta_max),
        int(target_decision), c_segs, n_seg,
        int(verifier_mode), int(mpfr_prec), 1 if enable_cross_seg_reuse else 0,
        ctypes.byref(rep),
    )
    return unpack_verify_report(rep)


def verify_witness_certificate_2d(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    s_min: float, s_max: float, delta_min: float, delta_max: float,
    w1: WitnessSpec2D, w2: WitnessSpec2D,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q, mpfr_prec: int = 128,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq); cm = model.to_c(); cr = risk.to_c()
    y_buf, y_ptr = _c_double_arr(y_seq)
    nc1_buf, nc1_ptr = _c_int_arr(w1.n_cells_step)
    pu1_buf, pu1_ptr = _c_double_arr(w1.partitions_u)
    pv1_buf, pv1_ptr = _c_double_arr(w1.partitions_v)
    cw1 = CR256WitnessSpec2D(
        s=float(w1.s), delta=float(w1.delta), expected_decision=int(w1.expected_decision),
        use_affine=1 if w1.use_affine else 0, aff_step_mask=ctypes.c_uint64(w1.aff_step_mask),
        aff_mode_mask=ctypes.c_uint32(w1.aff_mode_mask),
        n_cells_step=nc1_ptr, partitions_u=pu1_ptr, partitions_v=pv1_ptr,
    )
    nc2_buf, nc2_ptr = _c_int_arr(w2.n_cells_step)
    pu2_buf, pu2_ptr = _c_double_arr(w2.partitions_u)
    pv2_buf, pv2_ptr = _c_double_arr(w2.partitions_v)
    cw2 = CR256WitnessSpec2D(
        s=float(w2.s), delta=float(w2.delta), expected_decision=int(w2.expected_decision),
        use_affine=1 if w2.use_affine else 0, aff_step_mask=ctypes.c_uint64(w2.aff_step_mask),
        aff_mode_mask=ctypes.c_uint32(w2.aff_mode_mask),
        n_cells_step=nc2_ptr, partitions_u=pu2_ptr, partitions_v=pv2_ptr,
    )
    rep = CR252VerifyReport()
    lib.r256_verify_witness_certificate_2d(
        ctypes.byref(cm), ctypes.byref(cr), y_ptr, T,
        float(s_min), float(s_max), float(delta_min), float(delta_max),
        ctypes.byref(cw1), ctypes.byref(cw2),
        int(verifier_mode), int(mpfr_prec), ctypes.byref(rep),
    )
    return unpack_verify_report(rep)


def verify_certificate_2d_mpfr(
    y_seq: Sequence[float], m_dict: Dict, loss: Sequence[Sequence[float]],
    s_min: float, s_max: float, delta_min: float, delta_max: float,
    certificate: Dict,
    verifier_mode: int = R252_VER_PROVEN_KNOT_Q, mpfr_prec: int = 128,
    enable_cross_seg_reuse: bool = True,
) -> Dict:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    risk = RiskSpec(K=model.K, num_actions=len(loss), loss=[[float(x) for x in row] for row in loss])
    status = certificate.get("status")
    if status == "CERTIFIED_CONSTANT":
        d_star = int(certificate["decision"])
        segs = []
        try:
            for sg in certificate["segments"]:
                ncs, pu_f, pv_f = _flatten_part(sg, T)
                segs.append(
                    SegmentSpec2D(
                        s_a=float(sg.get("s_a", sg.get("sa"))),
                        s_b=float(sg.get("s_b", sg.get("sb"))),
                        delta_a=float(sg.get("delta_a", sg.get("da", 0.0))),
                        delta_b=float(sg.get("delta_b", sg.get("db", 0.0))),
                        alpha_step=float(sg["alpha_step"]),
                        use_affine=bool(sg.get("use_affine", True)),
                        aff_step_mask=int(sg.get("aff_step_mask", 0)),
                        aff_mode_mask=int(sg.get("aff_mode_mask", 0)),
                        target_action=int(sg.get("target_action", d_star)),
                        n_cells_step=ncs, partitions_u=pu_f, partitions_v=pv_f,
                    )
                )
        except (ValueError, KeyError, TypeError) as exc:
            return {"verified": False, "status": "FAILED", "reason": str(exc)}
        rep = verify_constant_certificate_2d(
            model, risk, y_seq, s_min, s_max, delta_min, delta_max, d_star, segs,
            verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
            enable_cross_seg_reuse=enable_cross_seg_reuse,
        )
        rep["status"] = "CERTIFIED_CONSTANT" if rep["verified"] else "FAILED"
        return rep
    elif status == "INCONSISTENT":
        w_list = certificate["witnesses"]
        if len(w_list) != 2:
            return {"verified": False, "status": "FAILED", "reason": "expected 2 witnesses"}
        w_specs = []
        try:
            for w in w_list:
                ncs, pu_f, pv_f = _flatten_part(w, T)
                t_dec = int(w.get("expected_decision", w.get("decision", -1)))
                w_specs.append(
                    WitnessSpec2D(
                        s=float(w["s"]), delta=float(w.get("delta", 0.0)), expected_decision=t_dec,
                        use_affine=bool(w.get("use_affine", True)),
                        aff_step_mask=int(w.get("aff_step_mask", 0)),
                        aff_mode_mask=int(w.get("aff_mode_mask", 0)),
                        n_cells_step=ncs, partitions_u=pu_f, partitions_v=pv_f,
                    )
                )
        except (ValueError, KeyError, TypeError) as exc:
            return {"verified": False, "status": "FAILED", "reason": str(exc)}
        rep = verify_witness_certificate_2d(
            model, risk, y_seq, s_min, s_max, delta_min, delta_max,
            w_specs[0], w_specs[1], verifier_mode=verifier_mode, mpfr_prec=mpfr_prec,
        )
        rep["status"] = "INCONSISTENT" if rep["verified"] else "FAILED"
        return rep
    return {"verified": False, "status": "FAILED", "reason": f"unknown cert status: {status}"}


def make_localized_partitions_2d_f64(
    y_seq: Sequence[float], m_dict: Dict, s_min: float, s_max: float,
    delta_min: float, delta_max: float, N_interior: int,
    n_sigma: float = 3.8, tail_bound: float = 8.0,
) -> Tuple[List[List[float]], List[List[float]]]:
    T = len(y_seq)
    model = Model1D.from_dict(m_dict)
    y_lo_seq = [float(y) - float(delta_max) for y in y_seq]
    y_hi_seq = [float(y) - float(delta_min) for y in y_seq]
    lo1, hi1 = gaussian_moment_ranges(model, y_lo_seq, s_min, s_max, n_sigma=n_sigma)
    lo2, hi2 = gaussian_moment_ranges(model, y_hi_seq, s_min, s_max, n_sigma=n_sigma)
    lo_arr = [min(a, b) for a, b in zip(lo1, lo2)]
    hi_arr = [max(a, b) for a, b in zip(hi1, hi2)]
    mu0_lo = float(m_dict["mu0"]) - 2.8 * math.sqrt(float(m_dict["var0"]))
    mu0_hi = float(m_dict["mu0"]) + 2.8 * math.sqrt(float(m_dict["var0"]))
    pu, pv = [], []
    N = int(N_interior)
    for t in range(T):
        c_lo = float(lo_arr[t]); c_hi = float(hi_arr[t])
        if c_hi <= c_lo + 0.08:
            mid = 0.5 * (c_lo + c_hi); c_lo, c_hi = mid - 0.04, mid + 0.04
        loc_span = max(0.25, c_hi - c_lo)
        tb_lo = max(-tail_bound, c_lo - max(0.8, 1.5 * loc_span))
        tb_hi = min(tail_bound, c_hi + max(0.8, 1.5 * loc_span))
        if t == 0:
            tb_lo = max(-tail_bound, min(tb_lo, mu0_lo))
            tb_hi = min(tail_bound, max(tb_hi, mu0_hi))
        c_lo = max(tb_lo + 0.05, c_lo); c_hi = min(tb_hi - 0.05, c_hi)
        n_core = max(12, int(round(0.80 * N)))
        n_rem = max(2, N - n_core)
        n_l = max(1, n_rem // 2); n_r = max(1, n_rem - n_l)
        edges = [tb_lo]
        for i in range(1, n_l):
            edges.append(c_lo - (c_lo - tb_lo) * (((n_l - i) / n_l) ** 2.0))
        edges.append(c_lo)
        for i in range(1, n_core):
            edges.append(c_lo + (c_hi - c_lo) * (i / n_core))
        edges.append(c_hi)
        for i in range(1, n_r):
            edges.append(c_hi + (tb_hi - c_hi) * ((i / n_r) ** 2.0))
        edges.append(tb_hi)
        clean = [edges[0]]
        for x in edges[1:]:
            if x > clean[-1] + 1e-7:
                clean.append(x)
        while len(clean) - 1 < N:
            best_i = max(range(len(clean) - 1), key=lambda k: clean[k + 1] - clean[k])
            clean.insert(best_i + 1, 0.5 * (clean[best_i] + clean[best_i + 1]))
        pu.append([-float("inf")] + clean[:-1] + [clean[-1]])
        pv.append([clean[0]] + clean[1:] + [float("inf")])
    return pu, pv




def verify_box_2d_stateless(
    model: Model1D, risk: RiskSpec, y_seq: Sequence[float],
    n_cells_step: Sequence[int], pu_f: Sequence[float], pv_f: Sequence[float],
    s_a: float, s_b: float, delta_a: float, delta_b: float, alpha_step: float,
    target_action: int, use_affine: bool, aff_step_mask: int, aff_mode_mask: int,
    verifier_mode: int, mpfr_prec: int = 128,
    aux_spec: Optional[Tuple[Sequence[Sequence[float]], Sequence[Sequence[float]], Sequence[Sequence[float]]]] = None,
) -> Dict:
    lib = get_verifier_lib()
    T = len(y_seq)
    if len(n_cells_step) != T or sum(n_cells_step) != len(pu_f) or len(pu_f) != len(pv_f):
        return {"status": -1, "certified": False, "decision": -1, "H_lo": None, "H_hi": None}
    cm = model.to_c(); cr = risk.to_c()
    cy = (ctypes.c_double * T)(*[float(x) for x in y_seq])
    cnc = (ctypes.c_int * T)(*[int(x) for x in n_cells_step])
    cpu = (ctypes.c_double * len(pu_f))(*[float(x) for x in pu_f])
    cpv = (ctypes.c_double * len(pv_f))(*[float(x) for x in pv_f])
    out = CR252DPResult()
    if aux_spec is None:
        rc = lib.r267_verify_segment_taylor_2d_aux(
            ctypes.byref(cm), ctypes.byref(cr), cy, T, cnc, cpu, cpv,
            float(s_a), float(s_b), float(delta_a), float(delta_b), float(alpha_step),
            int(target_action), int(bool(use_affine)), ctypes.c_uint64(int(aff_step_mask)), ctypes.c_uint32(int(aff_mode_mask)),
            int(verifier_mode), int(mpfr_prec), None, ctypes.byref(out)
        )
    else:
        y_aux, mu_aux, r_aux = aux_spec
        d_aux = len(mu_aux[0])
        fy = [float(v) for row in y_aux for v in row]
        fm = [float(v) for row in mu_aux for v in row]
        fr = [float(v) for row in r_aux for v in row]
        c_fy = (ctypes.c_double * len(fy))(*fy)
        c_fm = (ctypes.c_double * len(fm))(*fm)
        c_fr = (ctypes.c_double * len(fr))(*fr)
        caux = CR267AuxSpec(T=T, K=model.K, d_aux=d_aux, y_aux=c_fy, mu_aux=c_fm, r_aux=c_fr)
        rc = lib.r267_verify_segment_taylor_2d_aux(
            ctypes.byref(cm), ctypes.byref(cr), cy, T, cnc, cpu, cpv,
            float(s_a), float(s_b), float(delta_a), float(delta_b), float(alpha_step),
            int(target_action), int(bool(use_affine)), ctypes.c_uint64(int(aff_step_mask)), ctypes.c_uint32(int(aff_mode_mask)),
            int(verifier_mode), int(mpfr_prec), ctypes.byref(caux), ctypes.byref(out)
        )
    return {
        "rc": int(rc), "status": int(out.status), "certified": bool(out.certified), "decision": int(out.decision),
        "H_lo": [[float(out.H_lo[a * R252_MAX_A + b]) for b in range(risk.num_actions)] for a in range(risk.num_actions)],
        "H_hi": [[float(out.H_hi[a * R252_MAX_A + b]) for b in range(risk.num_actions)] for a in range(risk.num_actions)],
    }
