# BW-OPF-PRISM: Exact Sparse Analytic-Hessian Mehrotra Interior-Point AC-OPF with Split-Conformal Security Reserves Across Six Official IEEE Transmission Grids

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** Apache-2.0 (Code) / CC-BY-4.0 (Paper & Figures)

## Overview

`BW-OPF-PRISM` is a clean-room, zero-commercial-solver nonlinear AC Optimal Power Flow (`AC-OPF`) and renewable-shock Conformal Security-Constrained `SC-ACOPF` framework benchmarked across all **6 official `MATPOWER` IEEE transmission grids (`case14`, `case30`, `case39`, `case57`, `case118`, `case300`) x 2 ISO wind/solar shock tiers (`3.5%`, `7.0%`) x 20 unseen realizations = `240` tasks/solver x `6` solvers = `1,440` verified runs** plus `300` strictly disjoint calibration scenarios.

## Verified 6-Grid Results (`240` Unseen Tasks/Solver, `1,440` Runs)

| Solver | Safe & AC | AC `<=1e-8` | Med. AC Res. | Mean Viol. | Cost Prem. | Paired 240-Task Wilcoxon |
|---|---:|---:|---:|---:|---:|---|
| **`BW_OPF_PRISM`** | **`66.67%`** | `99.58%` | `1.36e-10` | **`0.06789`** | `+0.311%` | Baseline (`#1` Safe&AC & `#1` Viol.) |
| `DC_OPF_ACProj` | `44.58%` | **`100.00%`** | **`8.02e-14`** | `0.18874` | `+0.716%` | Viol: `128W-98T-14L (p=7.19e-23)` |
| `Abl_NoConformalReserve` | `28.75%` | `99.58%` | `1.03e-10` | `0.09116` | `0.000%` | Viol: `133W-102T-5L (p=5.73e-21)` |
| `SLSQP_ACOPF` | `28.33%` | `13.33%` | `1.92e-07` | `0.11759` | `+0.065%` | Viol: `156W-74T-10L (p=8.71e-23)` |
| `Abl_NoAnalyticHessian` | `0.83%` | `0.83%` | `1.30e-03` | `0.07315` | `+1.211%` | Res: `238W-0T-2L (p=4.17e-41)` |
| `Penalty_LBFGSB` | `0.00%` | `0.00%` | `1.43e-01` | `0.36688` | `-3.806%` | Viol: `112W-104T-24L (p=4.08e-17)` |

## Quick Verification

```bash
pip install numpy scipy matplotlib pytest
pytest -v test_opf_op16.py
```

## Dashboard

![BW-OPF-PRISM 6-Panel Dashboard](results/bw_opf_prism_dashboard.png)
