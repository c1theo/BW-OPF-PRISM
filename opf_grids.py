"""
Official IEEE MATPOWER Transmission Grid Parser, Exact Sparse Admittance Builder,
Exact Newton-Raphson AC Power-Flow Recourse Evaluator, and SHA-256 Pinned
Stochastic Renewable/Load Shock Benchmark (BW-OPF-PRISM).

Official MATPOWER IEEE Grids (6):
  - case14  (14 buses,  20 branches,  5 generators)
  - case30  (30 buses,  41 branches,  6 generators)
  - case39  (39 buses,  46 branches, 10 generators, New England)
  - case57  (57 buses,  80 branches,  7 generators)
  - case118 (118 buses, 186 branches, 54 generators)
  - case300 (300 buses, 411 branches, 69 generators)

Benchmark Split:
  - Test split        : 6 grids x 2 shock tiers x 20 unseen realizations = 240 SC-ACOPF tasks
  - Calibration split : 6 grids x 2 shock tiers x 25 strictly disjoint realizations = 300 cal tasks

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
IEEE_DIR = os.path.join(DATA_DIR, "ieee_cases")
RES_DIR = os.path.join(ROOT, "results")

CASE_NAMES: Tuple[str, ...] = (
    "case14",
    "case30",
    "case39",
    "case57",
    "case118",
    "case300",
)

SHOCK_TIERS: Tuple[str, ...] = (
    "moderate_shock",
    "severe_shock",
)

SHOCK_SIGMA: Dict[str, float] = {
    "moderate_shock": 0.035,
    "severe_shock": 0.070,
}

N_TEST_PER_CELL = 20  # 6 * 2 * 20 = 240 unseen test realizations
N_CAL_PER_CELL = 25   # 6 * 2 * 25 = 300 strictly disjoint calibration realizations


@dataclass
class IEEEGrid:
    name: str
    baseMVA: float
    nb: int
    nl: int
    ng: int
    bus_ids: np.ndarray
    bus_type: np.ndarray        # 1=PQ, 2=PV, 3=Ref
    ref_bus: int
    Pd: np.ndarray              # p.u. active load (nb,)
    Qd: np.ndarray              # p.u. reactive load (nb,)
    Gs: np.ndarray              # p.u. shunt conductance
    Bs: np.ndarray              # p.u. shunt susceptance
    Vmin: np.ndarray            # p.u.
    Vmax: np.ndarray            # p.u.
    Vm0: np.ndarray             # nominal voltage mag
    Va0: np.ndarray             # nominal voltage angle (rad)
    gen_bus: np.ndarray         # 0-based bus idx (ng,)
    Pg0: np.ndarray             # p.u.
    Qg0: np.ndarray             # p.u.
    Pmin: np.ndarray            # p.u.
    Pmax: np.ndarray            # p.u.
    Qmin: np.ndarray            # p.u.
    Qmax: np.ndarray            # p.u.
    Vg0: np.ndarray             # p.u.
    c2: np.ndarray              # $/hr per (p.u.)^2
    c1: np.ndarray              # $/hr per p.u.
    c0: np.ndarray              # $/hr constant
    fbus: np.ndarray            # 0-based (nl,)
    tbus: np.ndarray            # 0-based (nl,)
    r_br: np.ndarray
    x_br: np.ndarray
    b_br: np.ndarray
    tap: np.ndarray
    shift: np.ndarray           # rad
    Smax: np.ndarray            # p.u. thermal limit (nl,)
    Ybus: sp.csc_matrix
    Yf: sp.csc_matrix
    Yt: sp.csc_matrix
    Cf: sp.csc_matrix
    Ct: sp.csc_matrix
    Cg: sp.csc_matrix           # (nb, ng) generator-to-bus incidence


def _extract_matlab_matrix(text: str, field: str) -> np.ndarray:
    pat = rf"mpc\.{field}\s*=\s*\[(.*?)\];"
    m = re.search(pat, text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not find mpc.{field} in MATPOWER file")
    body = m.group(1)
    rows: List[List[float]] = []
    for raw_line in body.splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue
        # Handle multiple semicolon-separated rows on one line if present
        for seg in line.split(";"):
            seg = seg.strip()
            if not seg:
                continue
            vals = [float(tok) for tok in seg.replace(",", " ").split()]
            if vals:
                rows.append(vals)
    # Pad variable-length gencost rows if needed
    max_c = max(len(r) for r in rows)
    arr = np.zeros((len(rows), max_c), dtype=np.float64)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
    return arr


def _build_admittance(
    nb: int,
    fbus: np.ndarray,
    tbus: np.ndarray,
    r: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
    tap_raw: np.ndarray,
    shift_deg: np.ndarray,
    Gs: np.ndarray,
    Bs: np.ndarray,
) -> Tuple[sp.csc_matrix, sp.csc_matrix, sp.csc_matrix, sp.csc_matrix, sp.csc_matrix]:
    nl = fbus.size
    ys = 1.0 / (r + 1j * x)
    bc = b
    tap = np.where(tap_raw == 0.0, 1.0, tap_raw).astype(np.complex128)
    tap = tap * np.exp(1j * np.deg2rad(shift_deg))

    Ytt = ys + 1j * 0.5 * bc
    Yff = Ytt / (tap * np.conj(tap))
    Yft = -ys / np.conj(tap)
    Ytf = -ys / tap

    idx_l = np.arange(nl)
    Cf = sp.csc_matrix((np.ones(nl), (idx_l, fbus)), shape=(nl, nb))
    Ct = sp.csc_matrix((np.ones(nl), (idx_l, tbus)), shape=(nl, nb))

    Yf = sp.csc_matrix(
        (np.concatenate([Yff, Yft]), (np.concatenate([idx_l, idx_l]), np.concatenate([fbus, tbus]))),
        shape=(nl, nb),
    )
    Yt = sp.csc_matrix(
        (np.concatenate([Ytf, Ytt]), (np.concatenate([idx_l, idx_l]), np.concatenate([fbus, tbus]))),
        shape=(nl, nb),
    )
    Ysh = sp.diags(Gs + 1j * Bs, format="csc")
    Ybus = (Cf.T @ Yf + Ct.T @ Yt + Ysh).tocsc()
    return Ybus, Yf, Yt, Cf, Ct


def solve_ac_pf(
    grid: IEEEGrid,
    Pd: np.ndarray,
    Qd: np.ndarray,
    Pg_set: np.ndarray,
    Vg_set: np.ndarray,
    Pd_ref: np.ndarray | None = None,
    Vm_init: np.ndarray | None = None,
    Va_init: np.ndarray | None = None,
    enforce_q_lims: bool = False,
    tol: float = 1e-10,
    max_iter: int = 30,
) -> Dict[str, object]:
    """
    Exact Newton-Raphson AC Power Flow solver (sparse LU).
    Holds PV bus voltages at Vg_set (from generator setpoints) and distributes
    real-time active-power shock (sum(Pd) - sum(Pd_ref)) proportionally via online
    generator droop participation so no single slack unit saturates unrealistically.
    """
    nb = grid.nb
    ref = grid.ref_bus

    # Map generators to buses
    is_pv = np.zeros(nb, dtype=bool)
    Vm = grid.Vm0.copy() if Vm_init is None else Vm_init.copy()
    Va = grid.Va0.copy() if Va_init is None else Va_init.copy()
    Va[ref] = grid.Va0[ref]

    # Distribute net real-time load shock proportionally to generator headroom (governor droop)
    p_base_ref = float(np.sum(grid.Pd)) if Pd_ref is None else float(np.sum(Pd_ref))
    net_dP = float(np.sum(Pd)) - p_base_ref
    headroom = np.maximum(grid.Pmax - Pg_set, 0.0) if net_dP >= 0 else np.maximum(Pg_set - grid.Pmin, 0.0)
    h_sum = float(np.sum(headroom))
    Pg_adj = Pg_set.copy()
    if abs(net_dP) > 1e-12 and h_sum > 1e-9:
        Pg_adj = np.clip(Pg_set + net_dP * (headroom / h_sum), grid.Pmin, grid.Pmax)

    # Set PV bus voltages from dispatch Vg_set
    bus_vg_sum = np.zeros(nb)
    bus_vg_cnt = np.zeros(nb)
    for k in range(grid.ng):
        b = int(grid.gen_bus[k])
        is_pv[b] = True
        bus_vg_sum[b] += Vg_set[k]
        bus_vg_cnt[b] += 1.0
    for b in range(nb):
        if bus_vg_cnt[b] > 0:
            Vm[b] = bus_vg_sum[b] / bus_vg_cnt[b]
    is_pv[ref] = False
    pv_idx = np.where(is_pv)[0]
    pq_idx = np.where((~is_pv) & (np.arange(nb) != ref))[0]
    pvpq = np.concatenate([pv_idx, pq_idx])

    Pg_bus = np.asarray(grid.Cg @ Pg_adj).ravel()
    P_spec = Pg_bus - Pd
    Q_spec = -Qd

    V = Vm * np.exp(1j * Va)
    converged = False
    max_mis = 1e9

    for _it in range(max_iter):
        Ibus = grid.Ybus @ V
        Sbus = V * np.conj(Ibus)
        mis_P = (Sbus.real - P_spec)[pvpq]
        mis_Q = (Sbus.imag - Q_spec)[pq_idx]
        F = np.concatenate([mis_P, mis_Q])
        max_mis = float(np.max(np.abs(F))) if F.size > 0 else 0.0
        if max_mis < tol:
            converged = True
            break

        # Exact sparse power-flow Jacobian
        diagV = sp.diags(V, format="csc")
        diagI = sp.diags(Ibus, format="csc")
        diagVnorm = sp.diags(V / np.maximum(np.abs(V), 1e-12), format="csc")
        dS_dVa = 1j * diagV @ (diagI.conj() - grid.Ybus.conj() @ diagV.conj())
        dS_dVm = diagV @ (grid.Ybus.conj() @ diagVnorm.conj()) + diagI.conj() @ diagVnorm

        J11 = dS_dVa[pvpq, :][:, pvpq].real
        J12 = dS_dVm[pvpq, :][:, pq_idx].real
        J21 = dS_dVa[pq_idx, :][:, pvpq].imag
        J22 = dS_dVm[pq_idx, :][:, pq_idx].imag
        J = sp.bmat([[J11, J12], [J21, J22]], format="csc")
        try:
            dx = -spla.spsolve(J, F)
        except Exception:
            break
        if not np.all(np.isfinite(dx)):
            break

        n_pvpq = pvpq.size
        dVa = dx[:n_pvpq]
        dVm = dx[n_pvpq:]
        # Damped step if huge
        step_norm = float(max(np.max(np.abs(dVa)) if dVa.size else 0.0, np.max(np.abs(dVm)) if dVm.size else 0.0))
        alpha = min(1.0, 0.5 / step_norm) if step_norm > 0.5 else 1.0
        Va[pvpq] += alpha * dVa
        Vm[pq_idx] = np.clip(Vm[pq_idx] + alpha * dVm, 0.5, 1.5)
        V = Vm * np.exp(1j * Va)

    Sf = (grid.Cf @ V) * np.conj(grid.Yf @ V)
    St = (grid.Ct @ V) * np.conj(grid.Yt @ V)
    S_line = np.maximum(np.abs(Sf), np.abs(St))

    # True physical active power supplied by slack bus generators (includes exact AC losses)
    Sbus_final = V * np.conj(grid.Ybus @ V)
    Pg_actual = Pg_adj.copy()
    ref_gens = np.where(grid.gen_bus == ref)[0]
    if ref_gens.size > 0:
        p_ref_need = float(Sbus_final[ref].real + Pd[ref])
        if ref_gens.size == 1:
            Pg_actual[ref_gens[0]] = p_ref_need
        else:
            p_cur = float(np.sum(Pg_actual[ref_gens]))
            Pg_actual[ref_gens] += (p_ref_need - p_cur) / ref_gens.size

    v_lo_viol = np.maximum(grid.Vmin - Vm, 0.0)
    v_hi_viol = np.maximum(Vm - grid.Vmax, 0.0)
    v_viol_max = float(max(np.max(v_lo_viol), np.max(v_hi_viol)))
    s_viol = np.maximum(S_line - grid.Smax, 0.0)
    s_viol_max = float(np.max(s_viol))

    return {
        "converged": converged,
        "max_mis": max_mis,
        "Vm": Vm,
        "Va": Va,
        "V": V,
        "Pg_actual": Pg_actual,
        "Sf": Sf,
        "St": St,
        "S_line": S_line,
        "v_viol_max": v_viol_max,
        "s_viol_max": s_viol_max,
        "safe": bool(converged and v_viol_max <= 1e-4 and s_viol_max <= 1e-4),
    }


def load_ieee_grid(case_name: str) -> IEEEGrid:
    mpath = os.path.join(IEEE_DIR, f"{case_name}.m")
    text = open(mpath, "r", encoding="utf-8").read()

    bm = re.search(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)", text)
    baseMVA = float(bm.group(1)) if bm else 100.0

    bus_raw = _extract_matlab_matrix(text, "bus")
    gen_raw = _extract_matlab_matrix(text, "gen")
    br_raw = _extract_matlab_matrix(text, "branch")
    gc_raw = _extract_matlab_matrix(text, "gencost")

    bus_ids = bus_raw[:, 0].astype(np.int64)
    id_to_idx = {int(bid): i for i, bid in enumerate(bus_ids)}
    nb = bus_ids.size

    bus_type = bus_raw[:, 1].astype(np.int32)
    ref_candidates = np.where(bus_type == 3)[0]
    ref_bus = int(ref_candidates[0]) if ref_candidates.size > 0 else 0

    Pd = bus_raw[:, 2] / baseMVA
    Qd = bus_raw[:, 3] / baseMVA
    Gs = bus_raw[:, 4] / baseMVA
    Bs = bus_raw[:, 5] / baseMVA
    Vm0 = bus_raw[:, 7].copy()
    Va0 = np.deg2rad(bus_raw[:, 8])
    Vmax = bus_raw[:, 11].copy()
    Vmin = bus_raw[:, 12].copy()
    # Guard any malformed voltage bounds
    Vmin = np.where((Vmin <= 0.5) | (Vmin >= Vmax), 0.94, Vmin)
    Vmax = np.where(Vmax <= Vmin + 0.02, 1.06, Vmax)

    # Filter online generators (status > 0)
    gen_on = gen_raw[:, 7] > 0
    gen_raw = gen_raw[gen_on]
    gc_raw = gc_raw[:gen_on.size][gen_on]
    ng = gen_raw.shape[0]
    gen_bus = np.array([id_to_idx[int(b)] for b in gen_raw[:, 0]], dtype=np.int32)
    Pg0 = gen_raw[:, 1] / baseMVA
    Qg0 = gen_raw[:, 2] / baseMVA
    Qmax = gen_raw[:, 3] / baseMVA
    Qmin = gen_raw[:, 4] / baseMVA
    Vg0 = np.clip(gen_raw[:, 5], Vmin[gen_bus], Vmax[gen_bus])
    Pmax = gen_raw[:, 8] / baseMVA
    Pmin = gen_raw[:, 9] / baseMVA
    # Ensure Pmax >= Pmin and Qmax >= Qmin cleanly
    Pmax = np.maximum(Pmax, Pmin + 0.05)
    Qmax = np.maximum(Qmax, Qmin + 0.05)

    # Polynomial generation costs in $/hr as a function of Pg in p.u.
    c2 = np.zeros(ng, dtype=np.float64)
    c1 = np.zeros(ng, dtype=np.float64)
    c0 = np.zeros(ng, dtype=np.float64)
    for k in range(ng):
        row = gc_raw[k]
        ncoef = int(row[3])
        if ncoef >= 3:
            c2[k] = row[4] * (baseMVA ** 2)
            c1[k] = row[5] * baseMVA
            c0[k] = row[6]
        elif ncoef == 2:
            c1[k] = row[4] * baseMVA
            c0[k] = row[5]
        # Ensure strictly positive convex regularization on cost for unique dispatch
        if c2[k] <= 0.0 and c1[k] <= 0.0:
            c1[k] = 20.0 * baseMVA
            c2[k] = 0.01 * (baseMVA ** 2)

    # Filter online branches
    br_on = br_raw[:, 10] > 0 if br_raw.shape[1] > 10 else np.ones(br_raw.shape[0], dtype=bool)
    br_raw = br_raw[br_on]
    nl = br_raw.shape[0]
    fbus = np.array([id_to_idx[int(b)] for b in br_raw[:, 0]], dtype=np.int32)
    tbus = np.array([id_to_idx[int(b)] for b in br_raw[:, 1]], dtype=np.int32)
    r_br = br_raw[:, 2]
    x_br = br_raw[:, 3]
    # Guard zero-reactance lines
    x_br = np.where((np.abs(r_br) < 1e-7) & (np.abs(x_br) < 1e-7), 1e-4, x_br)
    b_br = br_raw[:, 4]
    rateA = br_raw[:, 5] / baseMVA
    tap_raw = br_raw[:, 8]
    shift_deg = br_raw[:, 9]

    Ybus, Yf, Yt, Cf, Ct = _build_admittance(nb, fbus, tbus, r_br, x_br, b_br, tap_raw, shift_deg, Gs, Bs)
    Cg = sp.csc_matrix((np.ones(ng), (gen_bus, np.arange(ng))), shape=(nb, ng))

    # For branches with rateA == 0 in raw MATPOWER files, set realistic deterministic thermal rating
    # from nominal base-case AC power flow so thermal security constraints are active & feasible.
    Smax_tmp = np.where(rateA > 1e-3, rateA, 1e4)
    grid_tmp = IEEEGrid(
        name=case_name, baseMVA=baseMVA, nb=nb, nl=nl, ng=ng,
        bus_ids=bus_ids, bus_type=bus_type, ref_bus=ref_bus,
        Pd=Pd, Qd=Qd, Gs=Gs, Bs=Bs, Vmin=Vmin, Vmax=Vmax, Vm0=Vm0, Va0=Va0,
        gen_bus=gen_bus, Pg0=Pg0, Qg0=Qg0, Pmin=Pmin, Pmax=Pmax, Qmin=Qmin, Qmax=Qmax, Vg0=Vg0,
        c2=c2, c1=c1, c0=c0, fbus=fbus, tbus=tbus, r_br=r_br, x_br=x_br, b_br=b_br,
        tap=np.where(tap_raw == 0.0, 1.0, tap_raw), shift=np.deg2rad(shift_deg),
        Smax=Smax_tmp, Ybus=Ybus, Yf=Yf, Yt=Yt, Cf=Cf, Ct=Ct, Cg=Cg,
    )
    pf0 = solve_ac_pf(grid_tmp, Pd, Qd, Pg0, Vg0)
    S_base = pf0["S_line"]
    # Realistic transmission thermal headroom (~1.22x base-case flow where raw rateA == 0)
    Smax_filled = np.maximum(1.22 * S_base, 0.35)
    Smax = np.where(rateA > 1e-3, np.maximum(rateA, 1.08 * S_base), Smax_filled)
    grid_tmp.Smax = Smax
    return grid_tmp


def generate_and_pin_opf_datasets(force: bool = False) -> Dict[str, object]:
    os.makedirs(DATA_DIR, exist_ok=True)
    test_path = os.path.join(DATA_DIR, "opf_240_tasks.npz")
    cal_path = os.path.join(DATA_DIR, "opf_cal_300_tasks.npz")
    man_path = os.path.join(DATA_DIR, "manifest_opf_sha256.json")

    if (not force) and os.path.exists(test_path) and os.path.exists(cal_path) and os.path.exists(man_path):
        return json.load(open(man_path, "r", encoding="utf-8"))

    grids = {c: load_ieee_grid(c) for c in CASE_NAMES}

    def _build_split(n_per_cell: int, base_seed: int) -> Dict[str, np.ndarray]:
        arrays: Dict[str, np.ndarray] = {}
        for ci, cname in enumerate(CASE_NAMES):
            g = grids[cname]
            # Regional correlated wind/solar factor loadings (3 zones across buses)
            zones = np.arange(g.nb) % 3
            for ti, tier in enumerate(SHOCK_TIERS):
                sigma = SHOCK_SIGMA[tier]
                rng = np.random.default_rng(base_seed + ci * 1000 + ti * 100 + 7)
                # Generate forecast demand scaling + unseen real-time renewable/load shock
                Pd_fcst = np.zeros((n_per_cell, g.nb), dtype=np.float64)
                Qd_fcst = np.zeros((n_per_cell, g.nb), dtype=np.float64)
                dP_shock = np.zeros((n_per_cell, g.nb), dtype=np.float64)
                dQ_shock = np.zeros((n_per_cell, g.nb), dtype=np.float64)
                for k in range(n_per_cell):
                    # Mild operating-point variation around nominal load (0.94..1.05)
                    op_scale = rng.uniform(0.95, 1.04)
                    bus_jit = 1.0 + rng.normal(0.0, 0.025, size=g.nb)
                    Pd_fcst[k] = g.Pd * op_scale * bus_jit
                    Qd_fcst[k] = g.Qd * op_scale * bus_jit
                    # Correlated regional wind/solar + idiosyncratic net-load shock
                    z_glob = rng.normal(0.0, 0.65 * sigma)
                    z_reg = rng.normal(0.0, 0.55 * sigma, size=3)
                    z_bus = rng.normal(0.0, 0.45 * sigma, size=g.nb)
                    rel_p = np.clip(z_glob + z_reg[zones] + z_bus, -2.6 * sigma, 2.6 * sigma)
                    rel_q = np.clip(0.75 * rel_p + rng.normal(0.0, 0.35 * sigma, size=g.nb), -2.6 * sigma, 2.6 * sigma)
                    # Apply proportional shock on loaded buses + small renewable inverter injection on zero-load buses
                    p_mag = np.where(np.abs(g.Pd) > 1e-4, np.abs(g.Pd), 0.015 * np.mean(np.abs(g.Pd)))
                    q_mag = np.where(np.abs(g.Qd) > 1e-4, np.abs(g.Qd), 0.015 * np.mean(np.abs(g.Qd) + 1e-3))
                    dP_shock[k] = rel_p * p_mag
                    dQ_shock[k] = rel_q * q_mag

                pfx = f"{cname}__{tier}"
                arrays[f"{pfx}__Pd_fcst"] = Pd_fcst
                arrays[f"{pfx}__Qd_fcst"] = Qd_fcst
                arrays[f"{pfx}__dP_shock"] = dP_shock
                arrays[f"{pfx}__dQ_shock"] = dQ_shock
        return arrays

    test_arr = _build_split(N_TEST_PER_CELL, base_seed=2026100)
    cal_arr = _build_split(N_CAL_PER_CELL, base_seed=9026100)
    np.savez_compressed(test_path, **test_arr)
    np.savez_compressed(cal_path, **cal_arr)

    manifest: Dict[str, object] = {"ieee_cases": {}, "splits": {}}
    for cname in CASE_NAMES:
        fp = os.path.join(IEEE_DIR, f"{cname}.m")
        raw = open(fp, "rb").read()
        g = grids[cname]
        manifest["ieee_cases"][f"data/ieee_cases/{cname}.m"] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "nb": g.nb,
            "nl": g.nl,
            "ng": g.ng,
        }
    for rel, fp in [("data/opf_240_tasks.npz", test_path), ("data/opf_cal_300_tasks.npz", cal_path)]:
        raw = open(fp, "rb").read()
        manifest["splits"][rel] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    manifest["n_test_tasks"] = len(CASE_NAMES) * len(SHOCK_TIERS) * N_TEST_PER_CELL
    manifest["n_cal_tasks"] = len(CASE_NAMES) * len(SHOCK_TIERS) * N_CAL_PER_CELL
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    man = generate_and_pin_opf_datasets(force=True)
    print(json.dumps(man, indent=2))
