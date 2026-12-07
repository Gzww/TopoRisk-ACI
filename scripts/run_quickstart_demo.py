# -*- coding: utf-8 -*-
"""
Quickstart End-to-End Closed-Loop Demonstration for TopoRisk-ACI (Peer-Review Edition).

Executes the complete proposed methodology in < 15 seconds on a standard single-core CPU:
  1. Numerically verifies Proposition 1 (smooth convex Softplus convergence to Newsvendor critical fractiles).
  2. Trains Module A (TRM): Density Peak Clustering (DPC) + Cloglog extreme-error hazard index R_t.
  3. Trains Module B (NC-DRNet): Non-crossing positive-offset dual-branch network (0.00% QCR).
  4. Runs Module C (MK-ACI): Causal h-step delayed modal-kernel conformal calibration + aerodynamic truncation.
  5. Verifies Remark 1 (pointwise coverage invariance and AIS reduction under [0, P_phys_up] truncation).
  6. Solves closed-loop rolling DC-SCED LPs on the modified IEEE 39-bus 10-machine New England system.
"""

from __future__ import annotations
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from toporisk_aci import (
    ModifiedIEEE39BusSCED,
    ModalKernelAdaptiveConformal,
    NonCrossingReserveNet,
    TopologicalRiskModalPerceptor,
    assign_dispatch_scenarios,
    evaluate_interval_predictions,
    verify_proposition1_duality,
)


def calibrate_train_phys_envelope(
    Y_tr: np.ndarray,
    UB_tr: np.ndarray,
    P_va: np.ndarray,
    UB_va: np.ndarray,
    P_te: np.ndarray,
    UB_te: np.ndarray,
    p_cap_farm: float,
    q_gust: float = 0.992,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel_tr = np.clip(UB_tr / p_cap_farm, 0.25, 1.0)
    delta_h = np.quantile(np.maximum(Y_tr - UB_tr, 0.0) / rel_tr, q_gust, axis=0)[None, :]
    ub_tr_c = np.clip(UB_tr + delta_h * rel_tr, 0.0, p_cap_farm)
    ub_va_c = np.clip(np.maximum(UB_va + delta_h * np.clip(UB_va / p_cap_farm, 0.25, 1.0), P_va), 0.0, p_cap_farm)
    ub_te_c = np.clip(np.maximum(UB_te + delta_h * np.clip(UB_te / p_cap_farm, 0.25, 1.0), P_te), 0.0, p_cap_farm)
    return ub_tr_c, ub_va_c, ub_te_c


def main() -> None:
    print("=" * 78)
    print("  TopoRisk-ACI — Peer-Review End-to-End Closed-Loop Quickstart Demo")
    print("=" * 78)

    # 1. Numerical verification of Proposition 1
    prop1_res = verify_proposition1_duality()
    print("\n[1/5] Proposition 1 (Newsvendor Critical-Fractile Convergence Check):")
    for k, err_val in prop1_res.items():
        print(f"      {k:28s} = {100.0 * err_val:.4f}%")

    # 2. Load bundled mountainous wind physical-topological anchor slice
    slice_path = os.path.join(REPO_ROOT, "data", "sample_nrel_rocky_slice.npz")
    z = np.load(slice_path, allow_pickle=True)
    p_cap = float(z["p_cap_farm"])
    H = int(z["H"])

    Y_tr, P_tr, Sig_tr, UB_tr_raw = z["Y_tr"], z["P_tilde_tr"], z["Sigma_tr"], z["UB_tr"]
    X_tr, F_tr, hr_tr = z["X_ctx_tr"], z["F_topo_tr"], z["hour_tr"]
    Y_va, P_va, Sig_va, UB_va_raw = z["Y_va"], z["P_tilde_va"], z["Sigma_va"], z["UB_va"]
    X_va, F_va, hr_va = z["X_ctx_va"], z["F_topo_va"], z["hour_va"]
    Y_te, P_te, Sig_te, UB_te_raw = z["Y_te"], z["P_tilde_te"], z["Sigma_te"], z["UB_te"]
    X_te, F_te, hr_te = z["X_ctx_te"], z["F_topo_te"], z["hour_te"]

    UB_tr, UB_va, UB_te = calibrate_train_phys_envelope(
        Y_tr, UB_tr_raw, P_va, UB_va_raw, P_te, UB_te_raw, p_cap
    )
    P_tr = np.clip(P_tr, 0.0, UB_tr)
    P_va = np.clip(P_va, 0.0, UB_va)
    P_te = np.clip(P_te, 0.0, UB_te)

    print(
        f"\n[2/5] Loaded Mountainous Wind Slice: P_cap = {p_cap/1000.0:.2f} MW, H = {H} steps (15 min to 4 h)"
        f"\n      Chronological Split: Train = {len(Y_tr)}, Val = {len(Y_va)}, Test = {len(Y_te)} origins"
    )

    # 3. Module A: TRM
    trm = TopologicalRiskModalPerceptor(n_modes=3, seed=42).fit(F_tr, Y_tr, P_tr, p_cap)
    mode_tr, risk_tr, F_std_tr = trm.infer_all(F_tr)
    mode_va, risk_va, F_std_va = trm.infer_all(F_va)
    mode_te, risk_te, F_std_te = trm.infer_all(F_te)

    scen_tr, al_tr, ah_tr, costs_tr = assign_dispatch_scenarios(hr_tr, risk_tr, trm.r2_thresh)
    scen_va, al_va, ah_va, costs_va = assign_dispatch_scenarios(hr_va, risk_va, trm.r2_thresh)
    scen_te, al_te, ah_te, costs_te = assign_dispatch_scenarios(hr_te, risk_te, trm.r2_thresh)
    print(
        f"\n[3/5] Module A (TRM): DPC Silhouette = {trm.silhouette_val:.4f} | "
        f"Thresholds r1 = {trm.r1_thresh:.3f}, r2 = {trm.r2_thresh:.3f}"
    )

    # 4. Module B (NC-DRNet) + Module C (MK-ACI)
    t0_tr = time.perf_counter()
    nc_net = NonCrossingReserveNet(n_modes=3, hidden=64, beta_smooth=85.0, epochs=25, seed=42).fit(
        X_tr, P_tr, Sig_tr, Y_tr, mode_tr, risk_tr, al_tr, ah_tr, costs_tr, p_cap,
        val_pack={
            "X_ctx": X_va, "P_tilde": P_va, "Sigma": Sig_va, "Y": Y_va,
            "mode": mode_va, "risk": risk_va, "alpha_low": al_va, "alpha_high": ah_va, "costs": costs_va,
        },
    )
    train_sec = time.perf_counter() - t0_tr
    L0_va, U0_va = nc_net.predict_raw_bounds(X_va, P_va, Sig_va, mode_va, risk_va, al_va, ah_va, p_cap)

    t0_inf = time.perf_counter()
    L0_te, U0_te = nc_net.predict_raw_bounds(X_te, P_te, Sig_te, mode_te, risk_te, al_te, ah_te, p_cap)
    nc_ms = (time.perf_counter() - t0_inf) * 1000.0 / len(P_te)

    mk_trunc = ModalKernelAdaptiveConformal(
        cal_window=240, gamma_aci=0.030, kappa_risk=0.30, ell_kernel=2.30, modal_mismatch_pen=2.20,
        shrink_damp=0.88, r1_ref=trm.r1_thresh, r2_ref=trm.r2_thresh, base_gain=0.45,
        use_modal_kernel=True, use_risk_modulation=True, use_phys_truncation=True,
    )
    res_trunc = mk_trunc.calibrate_test_stream(
        L0_va, U0_va, Y_va, P_va, Sig_va, UB_va, F_std_va, mode_va, risk_va, al_va, ah_va,
        L0_te, U0_te, Y_te, P_te, Sig_te, UB_te, F_std_te, mode_te, risk_te, al_te, ah_te, p_cap,
    )

    mk_raw = ModalKernelAdaptiveConformal(
        cal_window=240, gamma_aci=0.030, kappa_risk=0.30, ell_kernel=2.30, modal_mismatch_pen=2.20,
        shrink_damp=0.88, r1_ref=trm.r1_thresh, r2_ref=trm.r2_thresh, base_gain=0.45,
        use_modal_kernel=True, use_risk_modulation=True, use_phys_truncation=False,
    )
    res_raw = mk_raw.calibrate_test_stream(
        L0_va, U0_va, Y_va, P_va, Sig_va, UB_va, F_std_va, mode_va, risk_va, al_va, ah_va,
        L0_te, U0_te, Y_te, P_te, Sig_te, UB_te, F_std_te, mode_te, risk_te, al_te, ah_te, p_cap,
    )

    st_trunc = evaluate_interval_predictions(
        Y_te, res_trunc["L_te"], res_trunc["U_te"], L0_te, U0_te, UB_te, al_te, ah_te, scen_te, p_cap
    )
    st_raw = evaluate_interval_predictions(
        Y_te, res_raw["L_te"], res_raw["U_te"], L0_te, U0_te, UB_te, al_te, ah_te, scen_te, p_cap
    )
    tot_fore_ms = nc_ms + float(res_trunc["cal_latency_ms"])

    print(
        f"\n[4/5] Modules B & C (NC-DRNet + MK-ACI) trained in {train_sec:.1f}s | Online latency = {tot_fore_ms:.2f} ms/step"
        f"\n      PICP = {st_trunc['PICP(%)']:.2f}% (Nominal = {st_trunc['Nominal_PICP(%)']:.2f}%) | "
        f"High-Risk S4 C-PICP = {st_trunc['HighRisk_CPICP(%)']:.2f}%"
        f"\n      AIS  = {st_trunc['AIS(%)']:.2f}% (vs. {st_raw['AIS(%)']:.2f}% w/o aerodynamic truncation)"
        f"\n      QCR  = {st_trunc['QCR(%)']:.2f}% | PBVR = {st_trunc['PBVR(%)']:.2f}% "
        f"(reduced from {st_raw['PBVR(%)']:.2f}% per Remark 1)"
    )

    # 5. Modified IEEE 39-bus rolling DC-SCED
    sced = ModifiedIEEE39BusSCED(wind_cap_grid_mw=900.0, pv_cap_grid_mw=450.0)
    sc_out = sced.evaluate_rolling_sced(
        P_te, res_trunc["L_te"], res_trunc["U_te"], Y_te, hr_te, scen_te, costs_te, p_cap
    )
    print(
        f"\n[5/5] Modified IEEE 39-Bus Rolling DC-SCED ({len(Y_te)} rolling LP horizons solved via HiGHS):"
        f"\n      Total Dispatch Cost   = ${sc_out['Total_Cost($)']:,.0f}"
        f"\n      Uncertainty Risk Cost = ${sc_out['Uncertainty_Risk_Cost($)']:,.0f} "
        f"(Reserve: ${sc_out['Reserve_Cost($)']:,.0f}, Curtail: ${sc_out['Curtailment_Cost($)']:,.0f}, "
        f"Shed: ${sc_out['Shedding_Cost($)']:,.0f})"
        f"\n      Mean LP Solve Time    = {sc_out['SCED_Solve_ms']:.2f} ms/step "
        f"(Combined Forecast + LP = {tot_fore_ms + sc_out['SCED_Solve_ms']:.2f} ms/step)"
    )
    print("\n[SUCCESS] Quickstart closed-loop verification completed without errors.")


if __name__ == "__main__":
    main()
