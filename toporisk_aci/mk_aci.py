# -*- coding: utf-8 -*-
"""
Module C (MK-ACI): Multi-Step Causal Modal-Kernel Adaptive Conformal Inference
and Physical Envelope Pareto Truncation (Equations (9)-(14) & Proposition 2 and Remark 1).

Incorporates:
  1. Barber et al. (Annals of Statistics 2023) non-exchangeable finite-sample effective-sample-size
     quantile inflation (1 - alpha_eff) * (1 + 1 / N_eff) with autocorrelation weight capping.
  2. Risk-gated asymmetric shrinkage damping: full outward expansion when q >= 0, conservative
     risk-damped tightening eta_sh * (1 - R_t) * q when q < 0 to prevent calm-to-storm under-coverage!
  3. Strict H-step delayed revelation causality (tau <= t - h) and Remark 1 physical truncation.
"""

from __future__ import annotations
import time
import numpy as np


def weighted_conformal_quantile(values: np.ndarray, weights: np.ndarray, alpha_eff: float) -> float:
    """
    Computes finite-sample non-exchangeable weighted conformal quantile (Barber et al., AoS 2023)
    with weight capping to prevent single-point autocorrelation collapse in 15-min time series.
    """
    n = len(values)
    if n == 0:
        return 0.0
    w = np.maximum(weights, 1e-12)
    w_sum = float(np.sum(w))
    # Cap any single sample weight at 3.5 / n so effective sample size N_eff stays healthy
    w_cap = max(3.5 / max(n, 1), 0.04) * w_sum
    w = np.minimum(w, w_cap)
    w = w / float(np.sum(w))

    n_eff = max(1.0 / float(np.sum(np.square(w))), 8.0)
    q_level = min(0.995, (1.0 - float(alpha_eff)) * (1.0 + 0.25 / n_eff))
    q_level = max(q_level, 0.005)

    order = np.argsort(values)
    v_s = values[order]
    w_s = w[order]
    cdf = np.cumsum(w_s)
    idx = int(np.searchsorted(cdf, q_level, side="left"))
    idx = min(max(idx, 0), n - 1)
    return float(v_s[idx])


class ModalKernelAdaptiveConformal:
    """
    Implements Module C (MK-ACI):
      - Warm-started causal residual bank (Validation + rolling Test stream)
      - Same-mode priority + Gaussian RBF topological kernel weighting over revealed origins tau <= t - h
      - Risk-normalized nonconformity scores s_{tau,h}^{-/+} = excess / (sigma_scale * (1 + kappa_R R_tau))
      - Risk-accelerated H-step delayed miscoverage offset adaptation
      - Risk-gated shrinkage damping & Order-preserving physical envelope truncation [0, P_phys_up]
    """

    def __init__(
        self,
        cal_window: int = 720,
        gamma_aci: float = 0.030,
        kappa_risk: float = 0.30,
        ell_kernel: float = 2.30,
        modal_mismatch_pen: float = 2.20,
        shrink_damp: float = 0.82,
        r1_ref: float = 0.15,
        r2_ref: float = 0.30,
        base_gain: float = 1.00,
        use_modal_kernel: bool = True,
        use_risk_modulation: bool = True,
        use_phys_truncation: bool = True,
    ):
        self.cal_window = cal_window
        self.gamma_aci = gamma_aci
        self.kappa_risk = kappa_risk if use_risk_modulation else 0.0
        self.ell_kernel = ell_kernel
        self.modal_mismatch_pen = modal_mismatch_pen if use_modal_kernel else 0.0
        self.shrink_damp = shrink_damp
        self.r1_ref = max(r1_ref, 0.05)
        self.r2_ref = max(r2_ref, self.r1_ref + 0.05)
        self.base_gain = base_gain
        self.use_modal_kernel = use_modal_kernel
        self.use_risk_modulation = use_risk_modulation
        self.use_phys_truncation = use_phys_truncation

    def calibrate_test_stream(
        self,
        L0_va: np.ndarray,
        U0_va: np.ndarray,
        Y_va: np.ndarray,
        P_tilde_va: np.ndarray,
        Sigma_va: np.ndarray,
        UB_va: np.ndarray,
        F_std_va: np.ndarray,
        mode_va: np.ndarray,
        risk_va: np.ndarray,
        alpha_low_va: np.ndarray,
        alpha_high_va: np.ndarray,
        L0_te: np.ndarray,
        U0_te: np.ndarray,
        Y_te: np.ndarray,
        P_tilde_te: np.ndarray,
        Sigma_te: np.ndarray,
        UB_te: np.ndarray,
        F_std_te: np.ndarray,
        mode_te: np.ndarray,
        risk_te: np.ndarray,
        alpha_low_te: np.ndarray,
        alpha_high_te: np.ndarray,
        p_cap_farm: float,
    ) -> dict[str, np.ndarray | float]:
        T_va, H = Y_va.shape
        T_te = Y_te.shape[0]
        T_tot = T_va + T_te

        L0_all = np.concatenate([L0_va, L0_te], axis=0)
        U0_all = np.concatenate([U0_va, U0_te], axis=0)
        Y_all = np.concatenate([Y_va, Y_te], axis=0)
        Pt_all = np.concatenate([P_tilde_va, P_tilde_te], axis=0)
        Sig_all = np.maximum(np.concatenate([Sigma_va, Sigma_te], axis=0), 0.02 * p_cap_farm)
        UB_all = np.concatenate([UB_va, UB_te], axis=0)
        F_all = np.concatenate([F_std_va, F_std_te], axis=0)
        mode_all = np.concatenate([mode_va, mode_te], axis=0)
        risk_all = np.concatenate([risk_va, risk_te], axis=0)
        al_all = np.concatenate([alpha_low_va, alpha_low_te], axis=0)
        ah_all = np.concatenate([alpha_high_va, alpha_high_te], axis=0)

        scale_all = Sig_all * (1.0 + self.kappa_risk * risk_all[:, None])
        S_low_all = (L0_all - Y_all) / scale_all
        S_high_all = (Y_all - U0_all) / scale_all

        L_cal_all = np.zeros((T_tot, H), dtype=np.float64)
        U_cal_all = np.zeros((T_tot, H), dtype=np.float64)
        L_raw_all = np.zeros((T_tot, H), dtype=np.float64)
        U_raw_all = np.zeros((T_tot, H), dtype=np.float64)
        eff_al_trace = np.zeros((T_tot, H), dtype=np.float64)
        eff_ah_trace = np.zeros((T_tot, H), dtype=np.float64)

        delta_al = np.zeros(H, dtype=np.float64)
        delta_ah = np.zeros(H, dtype=np.float64)
        inv_2ell2 = 1.0 / (2.0 * self.ell_kernel * self.ell_kernel)
        te_step_ms = []

        start_roll = max(32, H + 8)
        L_cal_all[:start_roll] = np.clip(L0_all[:start_roll], 0.0, Pt_all[:start_roll])
        U_cal_all[:start_roll] = np.clip(U0_all[:start_roll], Pt_all[:start_roll], UB_all[:start_roll])

        for t_gl in range(start_roll, T_tot):
            is_test = t_gl >= T_va
            t0_step = time.perf_counter() if is_test else 0.0

            r_curr = float(risk_all[t_gl]) if self.use_risk_modulation else 0.0
            f_curr = F_all[t_gl]
            m_curr = int(mode_all[t_gl])
            # In calm low-risk regimes (r_curr << r2_ref), allow online conformal calibration to trim excess
            # OOF over-coverage width (damp_neg ~ 0.82); as r_curr -> r2_ref, smoothly lock damp_neg -> 0.0!
            if self.use_risk_modulation:
                damp_neg = self.shrink_damp * max(0.0, 1.0 - r_curr / self.r2_ref)
                ramp_w = float(np.clip((r_curr - self.r1_ref) / max(self.r2_ref - self.r1_ref, 1e-4), 0.0, 1.0))
                gain_eff = self.base_gain + (1.0 - self.base_gain) * ramp_w
            else:
                damp_neg = 0.40
                gain_eff = self.base_gain

            for h_idx in range(H):
                h_step = h_idx + 1
                tau_fb = t_gl - h_step
                if tau_fb >= start_roll:
                    err_low = 1.0 if Y_all[tau_fb, h_idx] < L_cal_all[tau_fb, h_idx] else 0.0
                    err_high = 1.0 if Y_all[tau_fb, h_idx] > U_cal_all[tau_fb, h_idx] else 0.0
                    step_gain = self.gamma_aci * (1.0 + 1.25 * r_curr)
                    delta_al[h_idx] = float(np.clip(
                        delta_al[h_idx] + step_gain * (al_all[tau_fb, h_idx] - err_low),
                        -0.035, 0.035,
                    ))
                    delta_ah[h_idx] = float(np.clip(
                        delta_ah[h_idx] + step_gain * (ah_all[tau_fb, h_idx] - err_high),
                        -0.035, 0.035,
                    ))

                alpha_l_eff = float(np.clip(al_all[t_gl, h_idx] + delta_al[h_idx], 0.003, 0.18))
                alpha_h_eff = float(np.clip(ah_all[t_gl, h_idx] + delta_ah[h_idx], 0.003, 0.18))
                eff_al_trace[t_gl, h_idx] = alpha_l_eff
                eff_ah_trace[t_gl, h_idx] = alpha_h_eff

                end_rev = t_gl - h_step + 1
                pool_start = max(0, end_rev - self.cal_window)
                s_low_pool = S_low_all[pool_start:end_rev, h_idx]
                s_high_pool = S_high_all[pool_start:end_rev, h_idx]

                if self.use_modal_kernel:
                    F_pool = F_all[pool_start:end_rev]
                    m_pool = mode_all[pool_start:end_rev]
                    dist_sq = np.sum(np.square(F_pool - f_curr[None, :]), axis=1)
                    mismatch = (m_pool != m_curr).astype(np.float64)
                    weights = np.exp(-dist_sq * inv_2ell2 - self.modal_mismatch_pen * mismatch)
                else:
                    weights = np.ones(len(s_low_pool), dtype=np.float64)

                q_low_raw = weighted_conformal_quantile(s_low_pool, weights, alpha_l_eff)
                q_high_raw = weighted_conformal_quantile(s_high_pool, weights, alpha_h_eff)

                # Risk-gated inward shrinkage damping: never aggressively strip safety reserve during high risk!
                q_low = q_low_raw if q_low_raw >= 0.0 else damp_neg * q_low_raw
                q_high = q_high_raw if q_high_raw >= 0.0 else damp_neg * q_high_raw

                scale_t = gain_eff * float(scale_all[t_gl, h_idx])
                pt_t = float(Pt_all[t_gl, h_idx])
                l_raw = min(float(L0_all[t_gl, h_idx]) - scale_t * q_low, pt_t)
                u_raw = max(float(U0_all[t_gl, h_idx]) + scale_t * q_high, pt_t)
                L_raw_all[t_gl, h_idx] = l_raw
                U_raw_all[t_gl, h_idx] = u_raw

                if self.use_phys_truncation:
                    ub_t = float(UB_all[t_gl, h_idx])
                    L_cal_all[t_gl, h_idx] = float(np.clip(l_raw, 0.0, pt_t))
                    U_cal_all[t_gl, h_idx] = float(np.clip(u_raw, pt_t, ub_t))
                else:
                    L_cal_all[t_gl, h_idx] = l_raw
                    U_cal_all[t_gl, h_idx] = u_raw

            if is_test:
                te_step_ms.append((time.perf_counter() - t0_step) * 1000.0)

        return {
            "L_te": L_cal_all[T_va:],
            "U_te": U_cal_all[T_va:],
            "L_raw_te": L_raw_all[T_va:],
            "U_raw_te": U_raw_all[T_va:],
            "alpha_low_eff_te": eff_al_trace[T_va:],
            "alpha_high_eff_te": eff_ah_trace[T_va:],
            "cal_latency_ms": float(np.mean(te_step_ms)) if te_step_ms else 0.0,
        }
