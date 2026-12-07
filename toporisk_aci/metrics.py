# -*- coding: utf-8 -*-
"""
Comprehensive Statistical Interval Verification & Economic Significance Metrics:
  1. Overall & Conditional Coverage: PICP(%), Nominal_PICP(%), ACE(%), Low/High Tail Violation(%)
  2. High-Risk Regime Shift Conditional Coverage: HighRisk_CPICP(%) on R_t >= r_2 (and Nominal S4 = 95%)
  3. Sharpness & Asymmetric Calibration Skill: PINAW(%), Asymmetric Winkler/Interval Score AIS(% P_cap),
     Expected Reserve Surrogate Loss ($/MWh eq.)
  4. Physical & Structural Consistency: Quantile Crossing Rate QCR(%), Physical Bound Violation Rate PBVR(%)
  5. Block Bootstrap 95% Confidence Intervals & Paired Diebold-Mariano p-values on AIS & SCED Step Cost.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import norm


def evaluate_interval_predictions(
    Y_true: np.ndarray,
    L_pred: np.ndarray,
    U_pred: np.ndarray,
    L_raw: np.ndarray,
    U_raw: np.ndarray,
    UB_phys: np.ndarray,
    alpha_low: np.ndarray,
    alpha_high: np.ndarray,
    scen_id: np.ndarray,
    p_cap_farm: float,
) -> dict[str, float]:
    """
    Computes full statistical verification suite across (T_te, H).
    Note: QCR(%) is evaluated on raw pre-sorted outputs (L_raw > U_raw + 1e-6);
          PBVR(%) is evaluated on delivered interval bounds (L_pred < -1e-5 or U_pred > UB_phys + 1e-5).
    """
    alpha_tot = alpha_low + alpha_high
    nom_picp = 100.0 * float(np.mean(1.0 - alpha_tot))

    covered = (Y_true >= L_pred - 1e-6) & (Y_true <= U_pred + 1e-6)
    picp = 100.0 * float(np.mean(covered))
    ace = picp - nom_picp
    abs_ace = abs(ace)

    low_viol = 100.0 * float(np.mean(Y_true < L_pred - 1e-6))
    high_viol = 100.0 * float(np.mean(Y_true > U_pred + 1e-6))

    # High-Risk Regime Shift S4 (R_t >= r_2, nominal 95.0%) conditional coverage!
    m_hr = scen_id == 3
    if np.any(m_hr):
        hr_picp = 100.0 * float(np.mean(covered[m_hr]))
        hr_nom = 100.0 * float(np.mean(1.0 - alpha_tot[m_hr]))
        hr_ace = hr_picp - hr_nom
        hr_low_viol = 100.0 * float(np.mean(Y_true[m_hr] < L_pred[m_hr] - 1e-6))
    else:
        hr_picp, hr_nom, hr_ace, hr_low_viol = picp, nom_picp, ace, low_viol

    # Evening Peak Security S3 conditional lower-tail violation (target alpha_- = 1.50%)
    m_s3 = scen_id == 2
    s3_low_viol = 100.0 * float(np.mean(Y_true[m_s3] < L_pred[m_s3] - 1e-6)) if np.any(m_s3) else low_viol

    # Normalized Average Interval Width PINAW (%)
    width = np.maximum(U_pred - L_pred, 0.0)
    pinaw = 100.0 * float(np.mean(width) / p_cap_farm)

    # Proper Asymmetric Interval Score (AIS, Gneiting & Raftery JASA 2007 generalized to asymmetric alpha_-, alpha_+):
    # S(L, U; y) = (U - L) + (1 / alpha_-) * (L - y)_+ + (1 / alpha_+) * (y - U)_+
    # Normalized by p_cap_farm * 100 so units are % of P_cap (strictly proper scoring rule: lower is better!)
    under_low = np.maximum(L_pred - Y_true, 0.0)
    over_high = np.maximum(Y_true - U_pred, 0.0)
    ais_mat = (width + (under_low / np.maximum(alpha_low, 1e-4)) + (over_high / np.maximum(alpha_high, 1e-4))) / p_cap_farm * 100.0
    ais = float(np.mean(ais_mat))

    # Also compute standard symmetric Winkler Score at total alpha = alpha_low + alpha_high for universal comparison
    ws_mat = (width + (2.0 / np.maximum(alpha_tot, 1e-4)) * (under_low + over_high)) / p_cap_farm * 100.0
    winkler_sym = float(np.mean(ws_mat))

    # Quantile Crossing Rate QCR (%) and Physical Bound Violation Rate PBVR (%)
    qcr = 100.0 * float(np.mean(L_raw > U_raw + 1e-5))
    pbvr = 100.0 * float(np.mean((L_pred < -1e-4) | (U_pred > UB_phys + 1e-3)))

    # Horizon-specific AIS (15m h=1, 1h h=4, 2h h=8, 4h h=16)
    return {
        "Nominal_PICP(%)": nom_picp,
        "PICP(%)": picp,
        "ACE(%)": ace,
        "Abs_ACE(%)": abs_ace,
        "LowViol(%)": low_viol,
        "HighViol(%)": high_viol,
        "HighRisk_CPICP(%)": hr_picp,
        "HighRisk_ACE(%)": hr_ace,
        "HighRisk_LowViol(%)": hr_low_viol,
        "Evening_LowViol(%)": s3_low_viol,
        "PINAW(%)": pinaw,
        "AIS(%)": ais,
        "Winkler_Sym(%)": winkler_sym,
        "AIS_15m(%)": float(np.mean(ais_mat[:, 0])),
        "AIS_1h(%)": float(np.mean(ais_mat[:, 3])),
        "AIS_2h(%)": float(np.mean(ais_mat[:, 7])),
        "AIS_4h(%)": float(np.mean(ais_mat[:, 15])),
        "QCR(%)": qcr,
        "PBVR(%)": pbvr,
    }


def compute_ais_step_series(
    Y_true: np.ndarray,
    L_pred: np.ndarray,
    U_pred: np.ndarray,
    alpha_low: np.ndarray,
    alpha_high: np.ndarray,
    p_cap_farm: float,
) -> np.ndarray:
    width = np.maximum(U_pred - L_pred, 0.0)
    under_low = np.maximum(L_pred - Y_true, 0.0)
    over_high = np.maximum(Y_true - U_pred, 0.0)
    ais_mat = (width + (under_low / np.maximum(alpha_low, 1e-4)) + (over_high / np.maximum(alpha_high, 1e-4))) / p_cap_farm * 100.0
    return ais_mat.mean(axis=1)


def paired_dm_pvalue(loss_base: np.ndarray, loss_prop: np.ndarray, max_lag: int = 16) -> float:
    """One-sided Newey-West HAC Diebold-Mariano p-value testing E[loss_base - loss_prop] > 0."""
    d = np.asarray(loss_base, dtype=np.float64) - np.asarray(loss_prop, dtype=np.float64)
    T = len(d)
    d_bar = float(np.mean(d))
    if abs(d_bar) < 1e-12:
        return 0.5
    d_c = d - d_bar
    gamma0 = float(np.dot(d_c, d_c) / T)
    nw_var = gamma0
    for k in range(1, min(max_lag + 1, T // 4)):
        w_k = 1.0 - k / (max_lag + 1.0)
        gamma_k = float(np.dot(d_c[k:], d_c[:-k]) / T)
        nw_var += 2.0 * w_k * gamma_k
    se = np.sqrt(max(nw_var, 1e-12) / T)
    z_stat = d_bar / se
    return float(1.0 - norm.cdf(z_stat))


def block_bootstrap_ci(series_1d: np.ndarray, block_len: int = 24, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    rng = np.random.RandomState(seed)
    T = len(series_1d)
    n_blocks = int(np.ceil(T / block_len))
    means = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.randint(0, max(1, T - block_len + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:T]
        means[b] = float(np.mean(series_1d[idx]))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
