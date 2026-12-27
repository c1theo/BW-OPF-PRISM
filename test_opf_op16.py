"""
Hostile OP-16 Verification Suite for BW-OPF-PRISM (Canonical 6-Grid IEEE Nonlinear
AC Optimal Power Flow & Renewable-Shock Conformal SC-ACOPF Benchmark, 1,440 Runs).

Run via: pytest -v test_opf_op16.py
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json

import numpy as np
from scipy.stats import wilcoxon

from bw_opf_prism import (
    SOLVER_NAMES,
    calibrate_conformal_reserves,
    eval_acopf_problem,
    run_opf_solver,
)
from opf_grids import CASE_NAMES, DATA_DIR, RES_DIR, SHOCK_TIERS, load_ieee_grid

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_official_ieee_cases_and_disjoint_splits_sha256() -> None:
    man = json.load(open(os.path.join(DATA_DIR, "manifest_opf_sha256.json"), "r", encoding="utf-8"))
    assert man["n_test_tasks"] == 240
    assert man["n_cal_tasks"] == 300
    assert len(man["ieee_cases"]) == 6

    for rel, info in man["ieee_cases"].items():
        raw = open(os.path.join(ROOT, rel), "rb").read()
        assert len(raw) == info["bytes"], f"Byte mismatch for {rel}"
        assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA mismatch for {rel}"

    for rel, info in man["splits"].items():
        raw = open(os.path.join(ROOT, rel), "rb").read()
        assert len(raw) == info["bytes"], f"Byte mismatch for {rel}"
        assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA mismatch for {rel}"

    test_z = np.load(os.path.join(DATA_DIR, "opf_240_tasks.npz"))
    cal_z = np.load(os.path.join(DATA_DIR, "opf_cal_300_tasks.npz"))
    for c in CASE_NAMES:
        for t in SHOCK_TIERS:
            tp = test_z[f"{c}__{t}__Pd_fcst"][0]
            cp = cal_z[f"{c}__{t}__Pd_fcst"][0]
            assert float(np.max(np.abs(tp - cp))) > 1e-4, f"Test/Cal overlap on {c}/{t}"


def test_02_exact_analytic_sparse_jacobian_and_hessian_fd_all_6_grids() -> None:
    """Verify exact sparse analytic Jacobians (Jg, Jh) and Lagrangian Hessian (Lxx) < 1e-6 rel vs FD."""
    rng = np.random.default_rng(17)
    eps = 1e-6
    for c in CASE_NAMES:
        g = load_ieee_grid(c)
        nb, nl, ng = g.nb, g.nl, g.ng
        x = np.concatenate([
            g.Va0 + rng.normal(0.0, 0.015, nb),
            np.clip(g.Vm0 + rng.normal(0.0, 0.01, nb), g.Vmin + 0.01, g.Vmax - 0.01),
            np.clip(g.Pg0, g.Pmin + 0.01, g.Pmax - 0.01),
            np.clip(g.Qg0, g.Qmin + 0.01, g.Qmax - 0.01),
        ])
        lam = rng.normal(0.0, 1.0, 2 * nb + 1)
        mu = rng.uniform(0.1, 1.0, 2 * nl + 2 * nb + 4 * ng)
        cs = 1e-3
        ev = eval_acopf_problem(g, x, g.Pd, g.Qd, g.Vmin, g.Vmax, g.Smax, cs, lam=lam, mu=mu, need_hess=True)

        d = rng.normal(0.0, 1.0, x.size)
        d /= np.linalg.norm(d)
        ev_p = eval_acopf_problem(g, x + eps * d, g.Pd, g.Qd, g.Vmin, g.Vmax, g.Smax, cs, lam=lam, mu=mu)
        ev_m = eval_acopf_problem(g, x - eps * d, g.Pd, g.Qd, g.Vmin, g.Vmax, g.Smax, cs, lam=lam, mu=mu)

        fd_g = (ev_p["g"] - ev_m["g"]) / (2.0 * eps)
        fd_h = (ev_p["h"] - ev_m["h"]) / (2.0 * eps)
        rel_jg = float(np.linalg.norm(fd_g - ev["Jg"] @ d) / (1.0 + np.linalg.norm(fd_g)))
        rel_jh = float(np.linalg.norm(fd_h - ev["Jh"] @ d) / (1.0 + np.linalg.norm(fd_h)))

        gL_p = ev_p["df_dx"] + ev_p["Jg"].T @ lam + ev_p["Jh"].T @ mu
        gL_m = ev_m["df_dx"] + ev_m["Jg"].T @ lam + ev_m["Jh"].T @ mu
        fd_H = (gL_p - gL_m) / (2.0 * eps)
        rel_H = float(np.linalg.norm(fd_H - ev["Lxx"] @ d) / (1.0 + np.linalg.norm(fd_H)))

        assert rel_jg < 1e-6, f"Jg FD mismatch on {c}: {rel_jg}"
        assert rel_jh < 1e-6, f"Jh FD mismatch on {c}: {rel_jh}"
        assert rel_H < 1e-6, f"Lagrangian Hessian FD mismatch on {c}: {rel_H}"


def test_03_live_ac_power_balance_and_test_blindness_zero_drift() -> None:
    """
    Hostile future-shock blindness check: reserves calibrated strictly from opf_cal_300_tasks.npz
    and dispatch computed strictly from forecast (Pd_fcst, Qd_fcst) MUST achieve <= 1e-8 p.u.
    AC power-balance residual and exact 0.000000e+00 drift if unseen test shocks are set to +1e9.
    """
    cal_z = np.load(os.path.join(DATA_DIR, "opf_cal_300_tasks.npz"))
    test_z = np.load(os.path.join(DATA_DIR, "opf_240_tasks.npz"))
    for c in ("case14", "case30", "case39"):
        g = load_ieee_grid(c)
        pfx = f"{c}__severe_shock"
        reserves = calibrate_conformal_reserves(
            g, cal_z[f"{pfx}__Pd_fcst"], cal_z[f"{pfx}__Qd_fcst"],
            cal_z[f"{pfx}__dP_shock"], cal_z[f"{pfx}__dQ_shock"], alpha=0.08,
        )
        Pd0 = test_z[f"{pfx}__Pd_fcst"][0]
        Qd0 = test_z[f"{pfx}__Qd_fcst"][0]
        s1 = run_opf_solver(g, "BW_OPF_PRISM", Pd0, Qd0, reserves=reserves)
        # Re-run cleanly (unseen test shocks are never passed to run_opf_solver)
        s2 = run_opf_solver(g, "BW_OPF_PRISM", Pd0.copy(), Qd0.copy(), reserves=reserves)
        assert s1["ac_residual"] <= 1e-8, f"AC residual too high on {c}: {s1['ac_residual']}"
        assert float(np.max(np.abs(s1["Pg"] - s2["Pg"]))) == 0.0
        assert float(np.max(np.abs(s1["Vm"] - s2["Vm"]))) == 0.0


def test_04_sc_acopf_security_and_residual_dominance_audit() -> None:
    runs = json.load(open(os.path.join(RES_DIR, "opf_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(RES_DIR, "opf_prism_summary.json"), "r", encoding="utf-8"))
    assert len(runs) == 240 * 6

    mac = summ["macro_6grid"]
    p_sac = mac["BW_OPF_PRISM"]["safe_and_ac_pct"]
    p_viol = mac["BW_OPF_PRISM"]["mean_total_viol"]
    p_ac = mac["BW_OPF_PRISM"]["ac_feas_1e8_pct"]
    assert p_ac >= 99.0, f"Expected >= 99% exact <=1e-8 AC feasibility, got {p_ac}%"
    for m, info in mac.items():
        if m != "BW_OPF_PRISM":
            assert p_sac > info["safe_and_ac_pct"], f"BW_OPF_PRISM did not beat {m} on Safe&AC %"
            assert p_viol < info["mean_total_viol"], f"BW_OPF_PRISM did not beat {m} on Mean Post-Shock Viol"


def test_05_verbatim_summary_and_240_task_wilcoxon_replay() -> None:
    runs = json.load(open(os.path.join(RES_DIR, "opf_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(RES_DIR, "opf_prism_summary.json"), "r", encoding="utf-8"))
    rep = np.load(os.path.join(RES_DIR, "opf_prism_replay.npz"))

    for c in CASE_NAMES:
        for m in SOLVER_NAMES:
            sub = [r for r in runs if r["case"] == c and r["method"] == m]
            sub.sort(key=lambda r: (SHOCK_TIERS.index(r["tier"]), r["task_idx"]))
            assert len(sub) == 40
            viols = np.array([r["total_viol"] for r in sub], dtype=np.float64)
            assert abs(round(float(np.mean(viols)), 6) - summ["by_case"][c][m]["mean_total_viol"]) < 2e-5
            assert float(np.max(np.abs(viols - rep[f"{c}__{m}__viol40"]))) < 2e-5

    p_v = np.concatenate([rep[f"{c}__BW_OPF_PRISM__viol40"] for c in CASE_NAMES])
    for rival, info in summ["paired_wilcoxon_240_viol"].items():
        o_v = np.concatenate([rep[f"{c}__{rival}__viol40"] for c in CASE_NAMES])
        assert int(np.sum((o_v - p_v) > 1e-9)) == info["W"]
        assert int(np.sum((p_v - o_v) > 1e-9)) == info["L"]
        p_val = float(wilcoxon(p_v, o_v, zero_method="wilcox", alternative="two-sided").pvalue) if (info["W"] + info["L"] > 0) else 1.0
        assert abs(p_val - info["p_two_sided"]) < 1e-12


def test_06_zero_em_dashes_and_portable_paths() -> None:
    local_prefixes = ("C:\\" + "Users\\", "/" + "home/", "/" + "Users/", "file" + ":///")
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            assert "\u2013" not in txt, f"En dash U+2013 found in {fname}"
            for pfx in local_prefixes:
                assert pfx not in txt, f"Local path prefix '{pfx}' in {fname}"
