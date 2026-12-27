"""
300-DPI 6-Panel Publication Dashboard for BW-OPF-PRISM (Canonical 6-Grid IEEE
Nonlinear AC Optimal Power Flow & Renewable-Shock Conformal SC-ACOPF Benchmark,
1,440 Verified Runs + 300 Disjoint Calibration Scenarios).

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")


def main() -> None:
    s = json.load(open(os.path.join(RES_DIR, "opf_prism_summary.json"), "r", encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.33, left=0.095, right=0.975, top=0.895, bottom=0.08)

    fig.suptitle(
        "BW-OPF-PRISM: Exact Sparse Analytic-Hessian MIPS-PDIPM & Split-Conformal SC-ACOPF Across 6 Official IEEE Grids",
        fontsize=11.7, fontweight="bold", color="#0F172A", y=0.962,
    )
    fig.text(
        0.5, 0.928,
        "6 Official MATPOWER IEEE Grids (IEEE-14 to IEEE-300) x 2 Shock Tiers x 20 Unseen Realizations = 240 Tasks/Solver (1,440 Runs + 300 Cal)",
        ha="center", fontsize=8.8, color="#475569",
    )

    cases = s["cases"]
    case_lbls = ["IEEE-14", "IEEE-30", "IEEE-39", "IEEE-57", "IEEE-118", "IEEE-300"]
    methods = list(s["macro_6grid"].keys())
    short = {
        "BW_OPF_PRISM": "BW-OPF-PRISM",
        "Abl_NoConformalReserve": "Abl: No ConfRes",
        "Abl_NoAnalyticHessian": "Abl: No AnalHess",
        "DC_OPF_ACProj": "DC-OPF + ACProj",
        "SLSQP_ACOPF": "SLSQP (Dense)",
        "Penalty_LBFGSB": "Penalty L-BFGS-B",
    }
    col_map = {
        "BW_OPF_PRISM": "#059669",
        "Abl_NoConformalReserve": "#0284C7",
        "Abl_NoAnalyticHessian": "#14B8A6",
        "DC_OPF_ACProj": "#7C3AED",
        "SLSQP_ACOPF": "#D97706",
        "Penalty_LBFGSB": "#DC2626",
    }

    # Panel A: Simultaneous AC-Feasible & Post-Shock Security Rate Across All 6 IEEE Grids
    ax1 = fig.add_subplot(gs[0, 0])
    m_sub = ["BW_OPF_PRISM", "Abl_NoConformalReserve", "Abl_NoAnalyticHessian", "DC_OPF_ACProj", "SLSQP_ACOPF"]
    xc = np.arange(len(cases))
    w = 0.155
    for idx, m in enumerate(m_sub):
        vals = [s["by_case"][c][m]["safe_and_ac_pct"] for c in cases]
        ax1.bar(xc + (idx - 2) * w, vals, width=w, label=short[m], color=col_map[m], alpha=0.92, edgecolor="white", linewidth=0.35)
    ax1.axhline(92.0, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(case_lbls, fontsize=7.8, rotation=16, ha="right")
    ax1.set_ylim(0.0, 130.0)
    ax1.set_ylabel("Simultaneous AC-Feas. & Post-Shock Safe (%)", fontsize=7.8, fontweight="bold")
    ax1.set_title("(A) Post-Shock Grid Security Across 6 IEEE Grids", fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
    ax1.legend(fontsize=5.9, ncol=3, loc="upper center", frameon=True, framealpha=0.95)

    # Panel B: Mean Post-Shock Physical Violation Magnitude (Voltage p.u. + Thermal %)
    ax2 = fig.add_subplot(gs[0, 1])
    max_b = 0.0
    for idx, m in enumerate(m_sub):
        vals = [s["by_case"][c][m]["mean_total_viol"] for c in cases]
        max_b = max(max_b, max(vals))
        ax2.bar(xc + (idx - 2) * w, vals, width=w, label=short[m], color=col_map[m], alpha=0.92, edgecolor="white", linewidth=0.35)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(case_lbls, fontsize=7.8, rotation=16, ha="right")
    ax2.set_ylim(0.0, max(max_b * 1.34, 0.05))
    ax2.set_ylabel("Mean Post-Shock Violation (V + S_rel, lower better)", fontsize=7.7, fontweight="bold")
    ax2.set_title("(B) Post-Shock Violation Severity by IEEE Grid", fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
    ax2.legend(fontsize=5.9, ncol=3, loc="upper center", frameon=True, framealpha=0.95)

    # Panel C: 6-Grid Macro Simultaneous Security Ranking (All 6 Solvers)
    ax3 = fig.add_subplot(gs[0, 2])
    m_ord = sorted(methods, key=lambda m: -s["macro_6grid"][m]["safe_and_ac_pct"])
    yp = np.arange(len(m_ord))
    vals_c = [s["macro_6grid"][m]["safe_and_ac_pct"] for m in m_ord]
    bars = ax3.barh(yp, vals_c, color=[col_map[m] for m in m_ord], alpha=0.92, edgecolor="white")
    for b, val, m in zip(bars, vals_c, m_ord):
        vmean = s["macro_6grid"][m]["mean_total_viol"]
        ax3.text(val + 1.8, b.get_y() + b.get_height() / 2.0,
                 f"{val:.1f}% (viol {vmean:.4f})", va="center", ha="left",
                 fontsize=6.9, fontweight="bold" if m == "BW_OPF_PRISM" else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.5), zorder=5)
    ax3.axvline(92.0, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.55, zorder=1)
    ax3.set_yticks(yp)
    ax3.set_yticklabels([short[m] for m in m_ord], fontsize=7.8)
    ax3.invert_yaxis()
    ax3.set_xlim(0.0, 145.0)
    ax3.set_xlabel("Simultaneous AC-Feasible & Post-Shock Safe (%)", fontsize=7.8, fontweight="bold")
    ax3.set_title("(C) 6-Grid Macro Security Ranking (240 Tasks)", fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)

    # Panel D: Exact AC Power-Balance Residual (log10 p.u., lower better)
    ax4 = fig.add_subplot(gs[1, 0])
    med_res = [max(s["macro_6grid"][m]["median_ac_residual"], 1e-14) for m in m_ord]
    log_res = [np.log10(v) for v in med_res]
    bars4 = ax4.barh(yp, [v + 15.0 for v in log_res], color=[col_map[m] for m in m_ord], alpha=0.90, edgecolor="white")
    for b, lr, rv, m in zip(bars4, log_res, med_res, m_ord):
        ax4.text(lr + 15.3, b.get_y() + b.get_height() / 2.0, f"{rv:.1e}",
                 va="center", ha="left", fontsize=7.0, fontweight="bold" if m == "BW_OPF_PRISM" else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.5), zorder=5)
    ax4.axvline(7.0, color="#DC2626", linestyle="--", linewidth=1.1, label="1e-8 p.u. Exact Target", zorder=1)
    ax4.set_yticks(yp)
    ax4.set_yticklabels([short[m] for m in m_ord], fontsize=7.6)
    ax4.set_ylim(6.7, -0.6)
    ax4.set_xticks([1, 4, 7, 10, 13, 16])
    ax4.set_xticklabels(["1e-14", "1e-11", "1e-8", "1e-5", "1e-2", "1e+1"], fontsize=7.5)
    ax4.set_xlim(0.0, 19.5)
    ax4.set_xlabel("Median AC Power-Balance Residual (p.u., log scale)", fontsize=7.8, fontweight="bold")
    ax4.set_title("(D) Exact AC Power-Balance Residual (240 Tasks)", fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
    ax4.legend(fontsize=6.2, loc="lower right", frameon=True, framealpha=0.95)

    # Panel E: Shock-Tier Security Comparison (Moderate 3.5% vs Severe 7.0%)
    ax5 = fig.add_subplot(gs[1, 1])
    tiers = s["shock_tiers"]
    t_lbls = ["Moderate Shock\n(3.5% ISO Wind/Solar)", "Severe Shock\n(7.0% ISO Wind/Solar)"]
    xt = np.arange(len(tiers))
    for idx, m in enumerate(m_sub):
        vals = [s["by_tier"][t][m]["safe_and_ac_pct"] for t in tiers]
        ax5.bar(xt + (idx - 2) * 0.15, vals, width=0.145, label=short[m], color=col_map[m], alpha=0.92, edgecolor="white")
    ax5.axhline(92.0, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.7)
    ax5.set_xticks(xt)
    ax5.set_xticklabels(t_lbls, fontsize=8.0)
    ax5.set_ylim(0.0, 130.0)
    ax5.set_ylabel("Simultaneous AC-Feas. & Post-Shock Safe (%)", fontsize=7.8, fontweight="bold")
    ax5.set_title("(E) Security Across Renewable Shock Tiers", fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
    ax5.legend(fontsize=5.9, ncol=3, loc="upper center", frameon=True, framealpha=0.95)

    # Panel F: Scaling Latency (Median Solve Time ms, log scale) Across IEEE-14 .. IEEE-300
    ax6 = fig.add_subplot(gs[1, 2])
    for m, ls, mk in [
        ("BW_OPF_PRISM", "-", "o"),
        ("Abl_NoConformalReserve", "--", "s"),
        ("Abl_NoAnalyticHessian", "-.", "^"),
        ("SLSQP_ACOPF", ":", "D"),
        ("Penalty_LBFGSB", "-.", "v"),
        ("DC_OPF_ACProj", "--", "x"),
    ]:
        ms_vals = [max(s["by_case"][c][m]["median_wall_ms"], 1.0) for c in cases]
        ax6.plot(xc, ms_vals, color=col_map[m], linestyle=ls, marker=mk, markersize=4.5,
                 linewidth=2.3 if m == "BW_OPF_PRISM" else 1.4, label=short[m])
    ax6.set_yscale("log")
    ax6.set_ylim(40.0, 9.0e4)
    ax6.set_xticks(xc)
    ax6.set_xticklabels(case_lbls, fontsize=7.8, rotation=16, ha="right")
    ax6.set_ylabel("Median Solve Latency (ms, log scale)", fontsize=7.8, fontweight="bold")
    ax6.set_title("(F) Sparse MIPS-PDIPM Scaling (14 to 300 Buses)", fontsize=9.2, fontweight="bold", color="#0F172A", pad=7)
    ax6.legend(fontsize=6.0, ncol=2, loc="upper left", frameon=True, framealpha=0.95)

    out_path = os.path.join(RES_DIR, "bw_opf_prism_dashboard.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({os.path.getsize(out_path):,} B)")


if __name__ == "__main__":
    main()
