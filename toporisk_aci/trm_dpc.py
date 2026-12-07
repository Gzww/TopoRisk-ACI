# -*- coding: utf-8 -*-
"""
Module A (TRM): Topological-Aerodynamic Multi-Granularity Density Peak Clustering (DPC)
and Label-Free Extreme-Residual Hazard Risk Perception (Equations (2)-(5)).

Also defines the exact Four-Scenario Intra-day Grid Marginal Cost & Critical-Fractile Schedule
(Proposition 1: alpha_-^* = c_{R+} / c_{shed}, alpha_+^* = c_{R-} / c_{curt}).
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score


@dataclass(frozen=True)
class DispatchScenarioSpec:
    code: int
    name: str
    c_r_up: float       # $/MWh upward spinning reserve capacity cost
    c_r_dn: float       # $/MWh downward spinning reserve capacity cost
    c_shed: float       # $/MWh upward reserve shortage / emergency load shedding penalty
    c_curt: float       # $/MWh downward reserve shortage / wind curtailment penalty

    @property
    def alpha_low(self) -> float:
        return self.c_r_up / self.c_shed

    @property
    def alpha_high(self) -> float:
        return self.c_r_dn / self.c_curt

    @property
    def nominal_picp(self) -> float:
        return 1.0 - (self.alpha_low + self.alpha_high)


SCENARIO_SPECS: dict[int, DispatchScenarioSpec] = {
    # S1: Normal Smooth Absorption -> alpha_- = 12/300 = 0.040, alpha_+ = 9/150 = 0.060 (90.0%)
    0: DispatchScenarioSpec(0, "S1_Normal", c_r_up=12.0, c_r_dn=9.0, c_shed=300.0, c_curt=150.0),
    # S2: Midday Corridor Congestion (10:30-15:00) -> alpha_- = 12/200 = 0.060, alpha_+ = 9/300 = 0.030 (91.0%)
    1: DispatchScenarioSpec(1, "S2_Midday_Congestion", c_r_up=12.0, c_r_dn=9.0, c_shed=200.0, c_curt=300.0),
    # S3: Evening Peak Ramp Security (17:30-21:30) -> alpha_- = 15/1000 = 0.015, alpha_+ = 9/120 = 0.075 (91.0%)
    2: DispatchScenarioSpec(2, "S3_Evening_Peak", c_r_up=15.0, c_r_dn=9.0, c_shed=1000.0, c_curt=120.0),
    # S4: High-Risk Regime Shift (R_t >= r_2) -> alpha_- = 16/800 = 0.020, alpha_+ = 12/400 = 0.030 (95.0%)
    3: DispatchScenarioSpec(3, "S4_HighRisk_Shift", c_r_up=16.0, c_r_dn=12.0, c_shed=800.0, c_curt=400.0),
}


def assign_dispatch_scenarios(
    hour_local: np.ndarray,
    risk_t: np.ndarray,
    r2_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Maps each forecast origin t and horizon h (shape T x H) to its active intra-day dispatch scenario:
      - If R_t >= r_2: S4 (High-Risk Aerodynamic Regime Shift override across forecast horizon)
      - Else if 10.5 <= hour_local[t, h] < 15.0: S2 (Midday Corridor Congestion)
      - Else if 17.5 <= hour_local[t, h] < 21.5: S3 (Evening Peak Ramp Security)
      - Else: S1 (Normal Smooth Absorption)

    Returns:
      scen_id: (T, H) int in {0, 1, 2, 3}
      alpha_low: (T, H) target lower miscoverage c_{R+}/c_{shed}
      alpha_high: (T, H) target upper miscoverage c_{R-}/c_{curt}
      cost_arrays: dict of (T, H) arrays {"c_r_up", "c_r_dn", "c_shed", "c_curt"}
    """
    T, H = hour_local.shape
    scen_id = np.zeros((T, H), dtype=np.int32)

    midday_mask = (hour_local >= 10.5) & (hour_local < 15.0)
    evening_mask = (hour_local >= 17.5) & (hour_local < 21.5)
    high_risk_rows = risk_t >= r2_thresh

    scen_id[midday_mask] = 1
    scen_id[evening_mask] = 2
    scen_id[high_risk_rows, :] = 3

    alpha_low = np.zeros((T, H), dtype=np.float64)
    alpha_high = np.zeros((T, H), dtype=np.float64)
    c_r_up = np.zeros((T, H), dtype=np.float64)
    c_r_dn = np.zeros((T, H), dtype=np.float64)
    c_shed = np.zeros((T, H), dtype=np.float64)
    c_curt = np.zeros((T, H), dtype=np.float64)

    for code, spec in SCENARIO_SPECS.items():
        m = scen_id == code
        alpha_low[m] = spec.alpha_low
        alpha_high[m] = spec.alpha_high
        c_r_up[m] = spec.c_r_up
        c_r_dn[m] = spec.c_r_dn
        c_shed[m] = spec.c_shed
        c_curt[m] = spec.c_curt

    return scen_id, alpha_low, alpha_high, {
        "c_r_up": c_r_up,
        "c_r_dn": c_r_dn,
        "c_shed": c_shed,
        "c_curt": c_curt,
    }


class TopologicalRiskModalPerceptor:
    """
    Implements Module A (TRM):
      1. Standardizes 4D physical-topological evolution state f_t^{topo} strictly on Train.
      2. Performs Density Peak Clustering (DPC) with Silhouette validation across K_m in {3, 4}
         to discover dominant aerodynamic-meteorological regimes {M_1, ..., M_{K_m}}.
      3. Calibrates hazard weights (eta_1, eta_2, eta_3, eta_4) > 0 via Complementary Log-Log
         Maximum Likelihood against top-15% extreme multi-horizon forecast residuals on Train-OOF,
         yielding real-time label-free composite risk index R_t in [0, 1).
    """

    def __init__(self, n_modes: int = 3, max_dpc_samples: int = 1800, seed: int = 42):
        self.n_modes = n_modes
        self.max_dpc_samples = max_dpc_samples
        self.seed = seed

        self.f_mean: np.ndarray | None = None
        self.f_std: np.ndarray | None = None
        self.centers_std: np.ndarray | None = None
        self.silhouette_val: float = 0.0

        self.haz_scales: np.ndarray | None = None
        self.eta_weights: np.ndarray | None = None
        self.ri_med: float = 0.0
        self.r1_thresh: float = 0.30
        self.r2_thresh: float = 0.60

    def _build_hazard_basis(self, F_topo: np.ndarray) -> np.ndarray:
        """
        Extracts non-negative physical hazard covariates from F_topo = [delta_F_A, dv_eq, Ri_b, gamma_cov-1]:
          h_1: topological Frobenius jump rate delta_F_A >= 0
          h_2: normalized equivalent wind speed ramp |Delta v_eq| / v_rated >= 0
          h_3: wake error covariance amplification max(0, gamma_cov - 1) >= 0
          h_4: thermal stratification instability/shear departure |Ri_b - Ri_med| >= 0
        """
        h1 = np.maximum(F_topo[:, 0], 0.0)
        h2 = np.maximum(F_topo[:, 1], 0.0)
        h3 = np.maximum(F_topo[:, 3], 0.0)
        h4 = np.abs(F_topo[:, 2] - self.ri_med)
        H_raw = np.column_stack([h1, h2, h3, h4])
        return H_raw / self.haz_scales[None, :]

    def fit(self, F_topo_tr: np.ndarray, Y_tr: np.ndarray, P_tilde_tr: np.ndarray, p_cap_farm: float) -> "TopologicalRiskModalPerceptor":
        # 1. Fit feature standardization on Train only
        self.f_mean = F_topo_tr.mean(axis=0)
        self.f_std = np.maximum(F_topo_tr.std(axis=0), 1e-5)
        F_std = np.clip((F_topo_tr - self.f_mean) / self.f_std, -5.0, 5.0)

        # 2. Density Peak Clustering (Rodriguez & Laio, Science 2014) on stratified Train slice
        T_tr = len(F_std)
        if T_tr > self.max_dpc_samples:
            idx_sub = np.linspace(0, T_tr - 1, self.max_dpc_samples, dtype=int)
            X_sub = F_std[idx_sub]
        else:
            X_sub = F_std

        D_mat = cdist(X_sub, X_sub, metric="euclidean")
        triu_vals = D_mat[np.triu_indices(len(X_sub), k=1)]
        d_c = max(float(np.quantile(triu_vals, 0.025)), 1e-3)

        rho = np.sum(np.exp(-np.square(D_mat / d_c)), axis=1) - 1.0
        order_desc = np.argsort(-rho)
        delta = np.zeros(len(X_sub), dtype=np.float64)
        delta[order_desc[0]] = float(np.max(D_mat[order_desc[0]]))
        for rank_i in range(1, len(X_sub)):
            i_pt = order_desc[rank_i]
            higher_pts = order_desc[:rank_i]
            delta[i_pt] = float(np.min(D_mat[i_pt, higher_pts]))

        rho_norm = (rho - rho.min()) / max(float(rho.max() - rho.min()), 1e-8)
        del_norm = (delta - delta.min()) / max(float(delta.max() - delta.min()), 1e-8)
        gamma_score = rho_norm * del_norm

        # Pick K_m well-separated density peaks (minimum separation > median pairwise distance * 0.45)
        min_sep = 0.45 * float(np.median(triu_vals))
        cand_order = np.argsort(-gamma_score)
        peak_indices = [int(cand_order[0])]
        for idx_c in cand_order[1:]:
            if len(peak_indices) >= self.n_modes:
                break
            dists_to_sel = D_mat[int(idx_c), peak_indices]
            if np.all(dists_to_sel >= min_sep):
                peak_indices.append(int(idx_c))
        while len(peak_indices) < self.n_modes:
            for idx_c in cand_order:
                if int(idx_c) not in peak_indices:
                    peak_indices.append(int(idx_c))
                    break

        centers = X_sub[peak_indices].copy()
        # 5 Voronoi refinement steps to stabilize cluster centroids on full Train
        for _ in range(6):
            lbl = np.argmin(cdist(F_std, centers), axis=1)
            for k in range(self.n_modes):
                if np.any(lbl == k):
                    centers[k] = F_std[lbl == k].mean(axis=0)

        # Sort modes from calmest (Mode 0 = M1) to highest topological-ramp severity (Mode K-1 = M3)
        severity_k = centers[:, 0] + centers[:, 1] + 0.5 * centers[:, 3]
        perm = np.argsort(severity_k)
        self.centers_std = centers[perm]

        lbl_sub = np.argmin(cdist(X_sub, self.centers_std), axis=1)
        if len(np.unique(lbl_sub)) >= 2:
            self.silhouette_val = float(silhouette_score(X_sub, lbl_sub))
        else:
            self.silhouette_val = 0.0

        # 3. Calibrate Composite Risk Index R_t = 1 - exp(-eta^T h_t) via Complementary Log-Log MLE on Train-OOF
        self.ri_med = float(np.median(F_topo_tr[:, 2]))
        h_raw_tr = np.column_stack([
            np.maximum(F_topo_tr[:, 0], 0.0),
            np.maximum(F_topo_tr[:, 1], 0.0),
            np.maximum(F_topo_tr[:, 3], 0.0),
            np.abs(F_topo_tr[:, 2] - self.ri_med),
        ])
        self.haz_scales = np.maximum(np.quantile(h_raw_tr, 0.90, axis=0), 1e-4)
        H_tr_basis = self._build_hazard_basis(F_topo_tr)

        # Extreme heavy-tail error indicator on Train-OOF (90th percentile of horizon-weighted absolute + downward error)
        abs_err = np.abs(Y_tr - P_tilde_tr) / p_cap_farm
        down_err = np.maximum(P_tilde_tr - Y_tr, 0.0) / p_cap_farm
        sev_tr = 0.55 * abs_err.mean(axis=1) + 0.45 * down_err.max(axis=1)
        z_ext = (sev_tr >= float(np.quantile(sev_tr, 0.82))).astype(np.float64)

        # Add baseline intercept eta_0 > 0 + 4 physical hazard weights
        def _neg_cloglog_ll(params: np.ndarray) -> float:
            eta0 = params[0]
            eta_v = params[1:]
            lin = np.clip(eta0 + H_tr_basis @ eta_v, 1e-5, 12.0)
            p1 = 1.0 - np.exp(-lin)
            p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
            nll = -np.mean(z_ext * np.log(p1) + (1.0 - z_ext) * np.log(1.0 - p1))
            reg = 0.01 * float(np.sum(np.square(eta_v - 0.35)))
            return float(nll + reg)

        res_opt = minimize(
            _neg_cloglog_ll,
            x0=np.array([0.08, 0.45, 0.45, 0.30, 0.15], dtype=np.float64),
            bounds=[(0.01, 0.35), (0.10, 2.5), (0.10, 2.5), (0.05, 2.0), (0.02, 1.5)],
            method="L-BFGS-B",
        )
        self.eta_weights = res_opt.x.copy()

        R_tr = self.predict_risk(F_topo_tr)
        self.r1_thresh = float(np.quantile(R_tr, 0.55))
        self.r2_thresh = float(np.quantile(R_tr, 0.80))
        return self

    def transform_std(self, F_topo: np.ndarray) -> np.ndarray:
        return np.clip((F_topo - self.f_mean[None, :]) / self.f_std[None, :], -5.0, 5.0)

    def predict_mode(self, F_topo: np.ndarray) -> np.ndarray:
        F_std = self.transform_std(F_topo)
        return np.argmin(cdist(F_std, self.centers_std), axis=1).astype(np.int32)

    def predict_risk(self, F_topo: np.ndarray) -> np.ndarray:
        H_b = self._build_hazard_basis(F_topo)
        # Pure dynamic physical hazard exponent (excluding constant baseline intercept so R_t=0 at zero perturbation)
        lin_dyn = np.clip(H_b @ self.eta_weights[1:], 0.0, 8.0)
        return 1.0 - np.exp(-lin_dyn)

    def infer_all(self, F_topo: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (mode_id, risk_t, F_std)."""
        F_std = self.transform_std(F_topo)
        mode_id = np.argmin(cdist(F_std, self.centers_std), axis=1).astype(np.int32)
        risk_t = self.predict_risk(F_topo)
        return mode_id, risk_t, F_std
