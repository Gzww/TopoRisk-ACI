# Upstream Physical-Topological Anchor Data Interface

`TopoRisk-ACI` decouples probabilistic interval calibration and reserve dispatch from upstream turbine-level point forecasting via a standardized five-signal causal anchor interface at each 15-min dispatch origin $t$ across $H = 16$ look-ahead steps ($15\text{ min}$ to $4\text{ h}$ ahead):

| Tensor Key (`_tr / _va / _te`) | Shape | Units | Physical & Operational Definition |
| :--- | :---: | :---: | :--- |
| `Y_*` | `(T, 16)` | `kW` | Realized point-of-common-coupling (PCC) farm active power $P_{w,t+h}^{\mathrm{act}}$ |
| `P_tilde_*` | `(T, 16)` | `kW` | Upstream coherent point forecast $\tilde{P}_{w,t+h} \in [0, \bar{P}_{\mathrm{phys},t+h}^{\mathrm{farm}}]$ |
| `Sigma_*` | `(T, 16)` | `kW` | Reconciled multi-step point forecast error scale $\sigma_{\mathrm{farm},t,h} > 0$ |
| `UB_*` | `(T, 16)` | `kW` | Dynamic NWP-derived aerodynamic upper power envelope $\bar{P}_{\mathrm{phys},t+h}^{\mathrm{farm}}$ |
| `F_topo_*` | `(T, 4)` | dimensionless | Four-dimensional topological state vector $\mathbf{f}_t^{\mathrm{topo}} = [\Delta_F\mathcal{A}_t, \Delta\tilde{v}_{\mathrm{eq},t}, \mathrm{Ri}_{b,t}, \max(0,\bar{\gamma}_t^{\mathrm{cov}}-1)]^\top$ |
| `X_ctx_*` | `(T, 16, D)` | normalized | Causal farm-level meteorological, diurnal, and horizon context features $\mathbf{x}_{t,h}^{\mathrm{ctx}}$ |
| `hour_*` | `(T, 16)` | `[0, 24)` h | Local target hour of day mapping intra-day Scenarios $\mathrm{S1}$–$\mathrm{S3}$ |

## Peer-Review Stage Bundled Data Slices

To keep the repository lightweight and fast to verify during peer review while protecting full 90-day processed multi-site training archives prior to formal publication, this release bundles two compact data artifacts:

1. **`sample_nrel_rocky_slice.npz`** (`~1.3 MB`): A chronological multi-day sub-sample (`1,200` training, `240` validation, and `320` test 15-min origins spanning cross-ridge regime transitions on `NREL-Rocky-2800m`) for executing the live closed-loop pipeline (`scripts/run_quickstart_demo.py`) end-to-end in under 15 seconds on a standard CPU.
2. **`tracking_episodes_24h.npz`** (`~25 KB`): Compact 24-hour (`96`-step, 2-h-ahead) cross-ridge tracking windows on `NREL-Rocky-2800m` and `SDWPF-Plateau-1420m` plus aggregated scenario tail-breach statistics used by `scripts/reproduce_review_figures.py`.

Upon formal publication of the companion paper, the complete 90-day (`8,640`-step, chronological `70% / 10% / 20%` split with 4-hour `H = 16` embargoes) preprocessed anchor bundles for both benchmarks will be unlocked in the `v1.0.0` archival release. Journal editors and reviewers requiring full raw archives during review may request immediate access through the Editorial Office.

## Primary Public Data Sources

- **SDWPF-Plateau-1420m**: Derived from the public Spatial Dynamic Wind Power Forecasting (`SDWPF`) multi-turbine SCADA + ERA5 dataset (J. Zhou *et al.*, *Scientific Data*, vol. 11, p. 649, 2024).
- **NREL-Rocky-2800m**: Derived from the public NREL Wind Integration National Dataset (`WIND`) Toolkit steep-ridge Colorado cluster with 30-m DEM terrain attributes (C. Draxl *et al.*, *Applied Energy*, vol. 151, pp. 355–366, 2015).
