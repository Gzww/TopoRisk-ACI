# TopoRisk-ACI: Topological-Risk-Driven Modal Conformal Prediction and Asymmetric Reserve-Aligned Interval Forecasting for Mountainous Wind Power Dispatch

[![Status](https://img.shields.io/badge/Status-Under%20Peer%20Review%20(IEEE%20TPWRS)-00468B)](#peer-review-release-scope)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB)](#quickstart-reviewer-verification-in--30-s)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)](#quickstart-reviewer-verification-in--30-s)
[![LP Solver](https://img.shields.io/badge/SCED%20LP-SciPy%20HiGHS-007367)](#code-to-manuscript-mapping)

Companion reproducibility repository for the manuscript:

> **"Topological-Risk-Driven Modal Conformal Prediction and Asymmetric Reserve-Aligned Interval Forecasting for Mountainous Wind Power Dispatch"**  
> *Currently under peer review at IEEE Transactions on Power Systems.*

---

## Peer-Review Release Scope

To enable transparent, rapid technical verification during peer review while safeguarding full multi-site processed archives and unpublished baseline suites prior to formal acceptance, this repository follows a two-stage release roadmap:

| Component | Peer-Review Edition (`v0.9.0-review`, Active) | Camera-Ready Release (`v1.0.0`, Upon Publication) |
| :--- | :---: | :---: |
| Core proposed modules (`TRM`, `NC-DRNet`, `MK-ACI`, `IEEE 39-Bus Rolling DC-SCED`, `Proper AIS & DM Metrics`) | **Included (`toporisk_aci/`)** | Included |
| Proposition 1 Newsvendor fractile & Remark 1 zero-loss truncation numerical verifiers | **Included (`scripts/run_quickstart_demo.py`)** | Included |
| Representative mountainous cross-ridge anchor sub-sample for live closed-loop execution (`< 15 s` on CPU) | **Included (`data/sample_nrel_rocky_slice.npz`)** | Included |
| Locked out-of-sample benchmark tables (`Tables II–IV`) & 10-figure Matplotlib reproduction suite | **Included (`results/` & `scripts/`)** | Included |
| Complete 90-day (`8,640`-step) preprocessed anchor archives for both wind clusters (`21 MB`) | Available to reviewers via Editorial Office | **Publicly unlocked** |
| Seven competitor baseline retraining & 49-grid / 25-grid sweep drivers | Staged for post-acceptance release | **Publicly unlocked (`MIT License`)** |

---

## Framework Overview

Cross-ridge wind shear, thermal stratification shifts, and intra-farm wake interactions at mountainous wind farms generate skewed, regime-dependent multi-step forecast errors. **TopoRisk-ACI** decouples physical-economic interval calibration from grid topology retraining through three sequential modules coupled with rolling intra-day DC security-constrained economic dispatch (`DC-SCED`):

<p align="center">
  <img src="assets/fig05_toporisk_framework.png" width="92%" alt="TopoRisk-ACI Closed-Loop Framework"/>
</p>

1. **Module A — Topological Modal Perceptor and Hazard Index (`TRM`)**: Extracts a four-dimensional physical-topological evolution vector from directed wake coupling jump rates $\Delta_F\mathcal{A}_t$, normalized wind ramps $\Delta\tilde{v}_{\mathrm{eq},t}$, bulk Richardson stability $\mathrm{Ri}_{b,t}$, and wake covariance amplification $\bar{\gamma}_t^{\mathrm{cov}}$. Density peak clustering (`DPC`) identifies quasi-steady ($\mathcal{M}_1$), along-ridge wake-resonance ($\mathcal{M}_2$), and cross-ridge shift ($\mathcal{M}_3$) modes, while a right-skewed complementary log-log (`Cloglog`) link calibrates a continuous extreme-error hazard index $R_t \in [0,1)$ without manual fault annotations.
2. **Module B — Reserve-Aligned Non-Crossing Dual-Branch Network (`NC-DRNet`)**: Anchors strictly positive `Softplus` bilateral offsets around coherent point forecasts (`0.00%` quantile crossing for all parameters) under a $C^\infty$ strictly jointly convex four-scenario reserve, curtailment, and load-shedding surrogate loss whose stationary bounds converge to exact Newsvendor critical fractiles $\alpha_-^\star = c_{R+}/c_{\mathrm{shed}}$ and $\alpha_+^\star = c_{R-}/c_{\mathrm{curt}}$ (**Proposition 1**).
3. **Module C — Multi-Step Causal Modal-Kernel Adaptive Conformal Inference (`MK-ACI`)**: Enforces strict $h$-step delayed revelation causality ($\tau \le t - h$), retrieves same-mode historical nonconformity scores via autocorrelation-capped modal-kernel weights, accelerates offset updates under elevated $R_t$ (**Proposition 2**), and clips raw bounds onto the dynamic aerodynamic envelope $[0, \bar{P}_{\mathrm{phys},t+h}^{\mathrm{farm}}]$ with zero coverage loss (**Remark 1**).

<p align="center">
  <img src="assets/fig01_problem_mechanism.png" width="60%" alt="Physical-Economic Coupling"/>
  <img src="assets/fig06_ieee39_corridor.png" width="36%" alt="Modified IEEE 39-Bus Corridor"/>
</p>

---

## Code-to-Manuscript Mapping

| Source File | Implemented Formulations & Theoretical Guarantees |
| :--- | :--- |
| `toporisk_aci/trm_dpc.py` | Table I four-scenario cost-fractile schedule; Eq. (2) 4D topological state $\mathbf{f}_t^{\mathrm{topo}}$; Eqs. (3)–(4) DPC mode identification; Eq. (5) Cloglog hazard calibration $R_t \in [0,1)$ |
| `toporisk_aci/nc_drnet.py` | Eq. (6) anchor-centered positive `Softplus` non-crossing architecture; Eq. (7) four-scenario reserve-aligned objective $\mathcal{L}_{\mathrm{res}}(\theta)$; Eq. (8) & **Proposition 1** numerical duality verifier |
| `toporisk_aci/mk_aci.py` | Eq. (9) risk-normalized bilateral nonconformity scores; Eq. (10) capped modal-kernel weights; Eq. (11) delayed offset update (`Algorithm 1` & **Proposition 2**); Eq. (12) & **Remark 1** bilateral aerodynamic truncation |
| `toporisk_aci/ieee39_sced.py` | Eqs. (15)–(20) modified IEEE 39-bus 10-machine 46-branch PTDF rolling `DC-SCED` linear program (HiGHS solver) and out-of-sample reserve/curtailment/load-shedding settlement |
| `toporisk_aci/metrics.py` | `PICP`, `ACE`, Scenario `S4` `High-Risk C-PICP`, `PINAW`, `QCR`, `PBVR`, Eq. (21) proper Asymmetric Interval Score (`AIS`), block-bootstrap CIs, and lag-16 Newey–West Diebold–Mariano tests |

---

## Repository Structure

```text
TopoRisk-ACI/
├── assets/                          # Architecture, physical-economic coupling, and IEEE 39-bus diagrams
├── data/
│   ├── DATA_README.md               # Upstream 5-anchor schema & primary public dataset references
│   ├── sample_nrel_rocky_slice.npz  # Compact chronological slice for <15 s live closed-loop verification
│   └── tracking_episodes_24h.npz    # 24-h cross-ridge tracking windows & scenario tail-breach statistics
├── results/
│   ├── benchmark_summary.json       # Locked full out-of-sample statistical & IEEE 39-bus SCED metrics
│   ├── robustness_summary.json      # 49-point hyperparameter basin, 5-seed stability & 25-grid portability
│   ├── surface_grids_3d.npz         # Pre-evaluated 3D response meshes for figure reproduction
│   ├── tables/                      # CSV files corresponding 1-to-1 to Tables II, III, and IV
│   └── figures/                     # Output folder for regenerated vector PDF & 300 DPI PNG plots
├── scripts/
│   ├── run_quickstart_demo.py       # Live end-to-end TRM -> NC-DRNet -> MK-ACI -> IEEE 39-bus SCED demo
│   ├── verify_reported_tables.py    # Audits and prints Tables II, III, IV, and robustness summaries
│   └── reproduce_review_figures.py  # Pure-Python Matplotlib generator for Figs. 4 and 7-15
├── toporisk_aci/                    # Core standalone Python package
│   ├── __init__.py
│   ├── trm_dpc.py
│   ├── nc_drnet.py
│   ├── mk_aci.py
│   ├── ieee39_sced.py
│   └── metrics.py
├── LICENSE                          # Peer-Review Academic Evaluation Notice (MIT upon publication)
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quickstart (Reviewer Verification in `< 30 s`)

### 1. Environment Setup

Requires Python `3.9+` (tested on Python `3.10`–`3.13`, Windows / Linux / macOS, CPU-only):

```bash
pip install -r requirements.txt
```

### 2. Run Live Closed-Loop Demonstration (`TRM + NC-DRNet + MK-ACI + IEEE 39-Bus DC-SCED`)

```bash
python scripts/run_quickstart_demo.py
```

This script executes on a single CPU thread in ~8–12 seconds:
- Verifies **Proposition 1** Newsvendor quantile convergence across $\beta \in \{25, 100, 400\}$ (`max error -> 0.018%`);
- Fits `TRM` (`DPC` + `Cloglog` hazard $R_t$) and `NC-DRNet` on `data/sample_nrel_rocky_slice.npz`;
- Runs causal $h$-step delayed `MK-ACI` online calibration and confirms **Remark 1** (`0.00% QCR`, `0.00% PBVR`, coverage invariance, and `AIS` reduction under aerodynamic truncation);
- Solves rolling 15-min `DC-SCED` LPs on the modified IEEE 39-bus New England test system via HiGHS (`< 4.2 ms/step` combined runtime).

### 3. Audit Locked Out-of-Sample Benchmark Tables (`Tables II–IV`)

```bash
python scripts/verify_reported_tables.py
```

### 4. Reproduce Quantitative Benchmark Figures (`Figs. 4, 7–15`)

```bash
python scripts/reproduce_review_figures.py
```

Exports 300 DPI `.png` and Type-42 vector `.pdf` figures directly into `results/figures/`.

---

## Summary of Main Out-of-Sample Benchmark Results

| Wind Cluster Corridor | Method | PICP (%) | High-Risk S4 C-PICP (%) | PINAW (%) | **AIS (%) $\downarrow$** | QCR / PBVR (%) | **39-Bus Total SCED Cost (USD) $\downarrow$** | Unc. Risk Cost (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SDWPF-Plateau-1420m** (`900 MW` Wind + `450 MW` PV) | P5: Split-CQR | 90.20 | 92.63 | 43.79 | 60.77 | 0.00 / 51.35 | 46,070,270 | 3,377,457 |
| | P6: Standard-ACI | 90.78 | 93.84 | 46.62 | 60.07 | 0.00 / 52.66 | 46,033,726 | 3,337,170 |
| | P7: Box-RO SCED | 98.74 | 94.71 | 78.84 | 83.53 | 0.00 / 15.39 | 46,755,506 | 4,069,984 |
| | **TopoRisk-ACI** | **92.47** | **96.61** | **44.36** | **56.06** | **0.00 / 0.00** | **45,892,721** | **3,197,485** |
| **NREL-Rocky-2800m** (`900 MW` Wind + `450 MW` PV) | P5: Split-CQR | 88.38 | 94.49 | 34.20 | 51.17 | 0.00 / 34.20 | 41,104,003 | 2,503,788 |
| | P6: Standard-ACI | 90.63 | 96.28 | 37.38 | 51.29 | 0.00 / 38.43 | 41,075,082 | 2,466,258 |
| | P7: Box-RO SCED | 99.04 | 98.59 | 52.92 | 53.70 | 0.00 / 59.12 | 41,185,434 | 2,548,565 |
| | **TopoRisk-ACI** | **91.73** | **97.31** | **35.59** | **45.68** | **0.00 / 0.00** | **40,854,999** | **2,231,579** |

---

## Citation & Pre-Publication Notice

This repository accompanies a manuscript currently under peer review at *IEEE Transactions on Power Systems*. Please refrain from redistributing derivative benchmark packages until formal publication, at which time the full `v1.0.0` archival release under the MIT License and final DOI BibTeX record will be posted here.
