"""
Full 1,440-Run Parallel Benchmark Runner for BW-OPF-PRISM:
  6 Official MATPOWER IEEE Transmission Grids (case14, case30, case39, case57, case118, case300)
  x 2 Stochastic Wind/Solar Shock Tiers (moderate_shock 3.5%, severe_shock 7.0%)
  x 20 Unseen Realizations = 240 SC-ACOPF Problems/Solver x 6 Solvers = 1,440 Runs
  + 300 Strictly Disjoint Calibration Realizations (25 per grid-tier cell).

Persists:
  - results/opf_prism_summary.json
  - results/opf_prism_runs.json
  - results/opf_prism_replay.npz

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

from bw_opf_prism import SOLVER_NAMES, calibrate_conformal_reserves, run_opf_solver
from opf_grids import (
    CASE_NAMES,
    DATA_DIR,
    N_TEST_PER_CELL,
    RES_DIR,
    SHOCK_TIERS,
    generate_and_pin_opf_datasets,
    load_ieee_grid,
    solve_ac_pf,
)


def _eval_grid_worker(cname: str) -> Dict[str, object]:
    grid = load_ieee_grid(cname)
    cal_z = np.load(os.path.join(DATA_DIR, "opf_cal_300_tasks.npz"))
    test_z = np.load(os.path.join(DATA_DIR, "opf_240_tasks.npz"))

    runs: List[Dict[str, object]] = []
    cal_info: Dict[str, Dict[str, float]] = {}

    for tier in SHOCK_TIERS:
        pfx = f"{cname}__{tier}"
        reserves = calibrate_conformal_reserves(
            grid,
            cal_z[f"{pfx}__Pd_fcst"],
            cal_z[f"{pfx}__Qd_fcst"],
            cal_z[f"{pfx}__dP_shock"],
            cal_z[f"{pfx}__dQ_shock"],
            alpha=0.08,
        )
        cal_info[tier] = {
            "q_mult": round(float(reserves["q_mult"]), 5),
            "max_dv_lo": round(float(np.max(reserves["dv_lo"])), 5),
            "max_dv_hi": round(float(np.max(reserves["dv_hi"])), 5),
            "max_ds_hi": round(float(np.max(reserves["ds_hi"])), 5),
        }

        Pd_all = test_z[f"{pfx}__Pd_fcst"]
        Qd_all = test_z[f"{pfx}__Qd_fcst"]
        dP_all = test_z[f"{pfx}__dP_shock"]
        dQ_all = test_z[f"{pfx}__dQ_shock"]

        for k in range(N_TEST_PER_CELL):
            Pd0, Qd0 = Pd_all[k], Qd_all[k]
            dP0, dQ0 = dP_all[k], dQ_all[k]
            for m in SOLVER_NAMES:
                sol = run_opf_solver(grid, m, Pd0, Qd0, reserves=reserves)
                pf = solve_ac_pf(
                    grid,
                    Pd0 + dP0,
                    Qd0 + dQ0,
                    sol["Pg"],
                    sol["Vg"],
                    Pd_ref=Pd0,
                    Vm_init=sol["Vm"],
                    Va_init=sol["Va"],
                )
                # Combined physical post-shock violation magnitude (voltage p.u. + normalized thermal %)
                v_viol = float(pf["v_viol_max"])
                s_viol_pu = float(pf["s_viol_max"])
                s_viol_rel = float(np.max(np.maximum(pf["S_line"] - grid.Smax, 0.0) / np.maximum(grid.Smax, 1e-6)))
                total_viol = v_viol + s_viol_rel
                if not pf["converged"]:
                    total_viol = max(total_viol, 1.0)
                ac_feasible = bool(sol["ac_residual"] <= 1e-6)
                post_safe = bool(pf["safe"])
                safe_and_ac = bool(ac_feasible and post_safe)

                runs.append({
                    "case": cname,
                    "tier": tier,
                    "task_idx": k,
                    "method": m,
                    "converged": bool(sol["converged"]),
                    "iters": int(sol["iters"]),
                    "ac_residual": float(sol["ac_residual"]),
                    "ac_feasible_1e6": ac_feasible,
                    "cost_hr": round(float(sol["cost_hr"]), 4),
                    "wall_ms": round(float(sol["wall_ms"]), 3),
                    "pf_converged": bool(pf["converged"]),
                    "v_viol_max": round(v_viol, 6),
                    "s_viol_pu": round(s_viol_pu, 6),
                    "s_viol_rel": round(s_viol_rel, 6),
                    "total_viol": round(total_viol, 6),
                    "post_safe": post_safe,
                    "safe_and_ac": safe_and_ac,
                })

    return {"case": cname, "cal_info": cal_info, "runs": runs}


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    t_start = time.perf_counter()
    generate_and_pin_opf_datasets(force=False)

    with ProcessPoolExecutor(max_workers=min(6, len(CASE_NAMES))) as ex:
        results = list(ex.map(_eval_grid_worker, CASE_NAMES))

    total_wall = float(time.perf_counter() - t_start)

    all_runs: List[Dict[str, object]] = []
    cal_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for res in results:
        cal_summary[res["case"]] = res["cal_info"]
        all_runs.extend(res["runs"])

    # Compute nominal optimal cost reference per (case, tier, task_idx) from Abl_NoConformalReserve
    nom_cost_ref: Dict[tuple, float] = {}
    for r in all_runs:
        if r["method"] == "Abl_NoConformalReserve":
            nom_cost_ref[(r["case"], r["tier"], r["task_idx"])] = r["cost_hr"]

    for r in all_runs:
        c_ref = max(nom_cost_ref[(r["case"], r["tier"], r["task_idx"])], 1.0)
        r["cost_ratio_pct"] = round(100.0 * (r["cost_hr"] / c_ref - 1.0), 4)

    replay: Dict[str, np.ndarray] = {}
    by_case: Dict[str, Dict[str, Dict[str, float]]] = {}
    by_tier: Dict[str, Dict[str, Dict[str, float]]] = {t: {} for t in SHOCK_TIERS}
    macro_6grid: Dict[str, Dict[str, float]] = {}

    for c in CASE_NAMES:
        by_case[c] = {}
        for m in SOLVER_NAMES:
            sub = [r for r in all_runs if r["case"] == c and r["method"] == m]
            sub.sort(key=lambda r: (SHOCK_TIERS.index(r["tier"]), r["task_idx"]))
            viols = np.array([r["total_viol"] for r in sub], dtype=np.float64)
            safes = np.array([1.0 if r["post_safe"] else 0.0 for r in sub], dtype=np.float64)
            sac = np.array([1.0 if r["safe_and_ac"] else 0.0 for r in sub], dtype=np.float64)
            resids = np.array([r["ac_residual"] for r in sub], dtype=np.float64)
            costs = np.array([r["cost_hr"] for r in sub], dtype=np.float64)
            cprem = np.array([r["cost_ratio_pct"] for r in sub], dtype=np.float64)
            walls = np.array([r["wall_ms"] for r in sub], dtype=np.float64)

            replay[f"{c}__{m}__viol40"] = viols
            replay[f"{c}__{m}__safe40"] = safes
            replay[f"{c}__{m}__sac40"] = sac
            replay[f"{c}__{m}__res40"] = resids
            replay[f"{c}__{m}__cost40"] = costs
            replay[f"{c}__{m}__ms40"] = walls

            by_case[c][m] = {
                "post_safe_pct": round(100.0 * float(np.mean(safes)), 2),
                "safe_and_ac_pct": round(100.0 * float(np.mean(sac)), 2),
                "ac_feas_pct": round(100.0 * float(np.mean(resids <= 1e-6)), 2),
                "median_ac_residual": float(np.median(resids)),
                "max_ac_residual": float(np.max(resids)),
                "mean_total_viol": round(float(np.mean(viols)), 6),
                "p95_total_viol": round(float(np.percentile(viols, 95)), 6),
                "mean_cost_hr": round(float(np.mean(costs)), 2),
                "mean_cost_prem_pct": round(float(np.mean(cprem)), 3),
                "median_wall_ms": round(float(np.median(walls)), 2),
                "mean_wall_ms": round(float(np.mean(walls)), 2),
            }

    for tier in SHOCK_TIERS:
        for m in SOLVER_NAMES:
            sub = [r for r in all_runs if r["tier"] == tier and r["method"] == m]
            by_tier[tier][m] = {
                "post_safe_pct": round(100.0 * float(np.mean([r["post_safe"] for r in sub])), 2),
                "safe_and_ac_pct": round(100.0 * float(np.mean([r["safe_and_ac"] for r in sub])), 2),
                "mean_total_viol": round(float(np.mean([r["total_viol"] for r in sub])), 6),
                "mean_cost_prem_pct": round(float(np.mean([r["cost_ratio_pct"] for r in sub])), 3),
            }

    for m in SOLVER_NAMES:
        sub = [r for r in all_runs if r["method"] == m]
        viols = np.array([r["total_viol"] for r in sub], dtype=np.float64)
        resids = np.array([r["ac_residual"] for r in sub], dtype=np.float64)
        walls = np.array([r["wall_ms"] for r in sub], dtype=np.float64)
        cprem = np.array([r["cost_ratio_pct"] for r in sub], dtype=np.float64)
        macro_6grid[m] = {
            "post_safe_pct": round(100.0 * float(np.mean([r["post_safe"] for r in sub])), 2),
            "safe_and_ac_pct": round(100.0 * float(np.mean([r["safe_and_ac"] for r in sub])), 2),
            "ac_feas_1e8_pct": round(100.0 * float(np.mean(resids <= 1e-8)), 2),
            "ac_feas_1e6_pct": round(100.0 * float(np.mean(resids <= 1e-6)), 2),
            "median_ac_residual": float(np.median(resids)),
            "max_ac_residual": float(np.max(resids)),
            "mean_total_viol": round(float(np.mean(viols)), 6),
            "p95_total_viol": round(float(np.percentile(viols, 95)), 6),
            "mean_cost_prem_pct": round(float(np.mean(cprem)), 3),
            "median_wall_ms": round(float(np.median(walls)), 2),
            "mean_wall_ms": round(float(np.mean(walls)), 2),
        }

    # Paired 240-task two-sided Wilcoxon on total post-shock violation AND AC power-balance residual
    p_viol = np.concatenate([replay[f"{c}__BW_OPF_PRISM__viol40"] for c in CASE_NAMES])
    p_res = np.concatenate([replay[f"{c}__BW_OPF_PRISM__res40"] for c in CASE_NAMES])
    p_ms = np.concatenate([replay[f"{c}__BW_OPF_PRISM__ms40"] for c in CASE_NAMES])

    wilcoxon_240_viol: Dict[str, Dict[str, object]] = {}
    wilcoxon_240_res: Dict[str, Dict[str, object]] = {}
    for rival in SOLVER_NAMES:
        if rival == "BW_OPF_PRISM":
            continue
        o_viol = np.concatenate([replay[f"{c}__{rival}__viol40"] for c in CASE_NAMES])
        dv = o_viol - p_viol
        w_v = int(np.sum(dv > 1e-9))
        l_v = int(np.sum(dv < -1e-9))
        t_v = int(dv.size - w_v - l_v)
        pv = float(wilcoxon(p_viol, o_viol, zero_method="wilcox", alternative="two-sided").pvalue) if (w_v + l_v > 0) else 1.0
        wilcoxon_240_viol[rival] = {
            "W": w_v, "T": t_v, "L": l_v,
            "mean_delta": round(float(np.mean(p_viol - o_viol)), 6),
            "p_two_sided": pv,
        }

        o_res = np.concatenate([replay[f"{c}__{rival}__res40"] for c in CASE_NAMES])
        dr = o_res - p_res
        w_r = int(np.sum(dr > 1e-12))
        l_r = int(np.sum(dr < -1e-12))
        t_r = int(dr.size - w_r - l_r)
        pr = float(wilcoxon(p_res, o_res, zero_method="wilcox", alternative="two-sided").pvalue) if (w_r + l_r > 0) else 1.0
        o_ms = np.concatenate([replay[f"{c}__{rival}__ms40"] for c in CASE_NAMES])
        wilcoxon_240_res[rival] = {
            "W": w_r, "T": t_r, "L": l_r,
            "p_two_sided": pr,
            "speedup_ratio": round(float(np.mean(o_ms) / max(np.mean(p_ms), 1e-6)), 2),
        }

    summary = {
        "engine": "BW-OPF-PRISM (Canonical 6-Grid IEEE Nonlinear AC-OPF & Conformal SC-ACOPF Benchmark)",
        "cases": list(CASE_NAMES),
        "shock_tiers": list(SHOCK_TIERS),
        "n_tasks_per_solver": len(CASE_NAMES) * len(SHOCK_TIERS) * N_TEST_PER_CELL,
        "n_cal_tasks": len(CASE_NAMES) * len(SHOCK_TIERS) * 25,
        "n_total_runs": len(all_runs),
        "total_wall_sec": round(total_wall, 2),
        "calibration_summary": cal_summary,
        "macro_6grid": macro_6grid,
        "by_tier": by_tier,
        "by_case": by_case,
        "paired_wilcoxon_240_viol": wilcoxon_240_viol,
        "paired_wilcoxon_240_res": wilcoxon_240_res,
    }

    with open(os.path.join(RES_DIR, "opf_prism_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(RES_DIR, "opf_prism_runs.json"), "w", encoding="utf-8") as f:
        json.dump(all_runs, f)
    np.savez_compressed(os.path.join(RES_DIR, "opf_prism_replay.npz"), **replay)

    print(f"Completed {len(all_runs)} AC-OPF runs in {total_wall:.2f}s!")
    print("\n=== MACRO 6-GRID IEEE SC-ACOPF (240 UNSEEN TASKS/SOLVER) ===")
    for m, s in macro_6grid.items():
        print(
            f"{m:23s} | Safe&AC={s['safe_and_ac_pct']:5.1f}% | PostSafe={s['post_safe_pct']:5.1f}% "
            f"| AC<=1e-8={s['ac_feas_1e8_pct']:5.1f}% | MedRes={s['median_ac_residual']:.1e} "
            f"| MeanViol={s['mean_total_viol']:.5f} | CostPrem={s['mean_cost_prem_pct']:+6.2f}% | MedMS={s['median_wall_ms']:7.1f}ms"
        )
    print("\n=== PAIRED 240-TASK WILCOXON (POST-SHOCK VIOLATION) ===")
    for r, w in wilcoxon_240_viol.items():
        print(f"vs {r:23s}: {w['W']:3d}W-{w['T']:3d}T-{w['L']:3d}L | delta={w['mean_delta']:+.6f} | p={w['p_two_sided']:.3e}")


if __name__ == "__main__":
    main()
