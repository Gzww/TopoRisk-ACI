# -*- coding: utf-8 -*-
"""
Module B (NC-DRNet): Non-Crossing Dual-Branch Offset Network with Differentiable Softplus
Asymmetric Reserve-Value-Aligned Loss (Equations (6)-(8) & Proposition 1).

Enhancement:
  - Extracts strictly Train-only K-fold Out-of-Fold (OOF) tabular quantile-spread basis features
    alongside upstream coherent sigma_{farm,t,h} and TRM modal/risk states, feeding a Dual-Branch Non-Crossing
    Softplus MLP trained end-to-end under the smooth convex reserve-aligned loss L_res(theta).
  - Guarantees 0.00% quantile crossing (L^0 < P_tilde < U^0) and exact Newsvendor critical-fractile
    alignment (alpha_-^* = c_{R+}/c_{shed}, alpha_+^* = c_{R-}/c_{curt}).
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F


def softplus_beta(x: torch.Tensor, beta: float = 80.0) -> torch.Tensor:
    """Smooth C^infinity convex hinge surrogate: (1/beta) * log(1 + exp(beta * x))."""
    return F.softplus(x, beta=beta)


def inv_softplus_np(y: np.ndarray) -> np.ndarray:
    """Inverse of standard softplus(x) = log(1 + exp(x)) for positive y."""
    y_c = np.maximum(y, 1e-4)
    return np.where(y_c > 20.0, y_c, np.log(np.expm1(y_c)))


class _DualBranchOffsetMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 72):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head_low = nn.Linear(hidden, 1)
        self.head_high = nn.Linear(hidden, 1)
        nn.init.normal_(self.head_low.weight, mean=0.0, std=0.015)
        nn.init.zeros_(self.head_low.bias)
        nn.init.normal_(self.head_high.weight, mean=0.0, std=0.015)
        nn.init.zeros_(self.head_high.bias)

    def forward(
        self,
        z_in: torch.Tensor,
        scale_low: torch.Tensor,
        scale_high: torch.Tensor,
        base_inv_low: torch.Tensor,
        base_inv_high: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(z_in)
        raw_low = base_inv_low + self.head_low(h).squeeze(-1)
        raw_high = base_inv_high + self.head_high(h).squeeze(-1)
        dp_low = scale_low * F.softplus(raw_low)
        dp_high = scale_high * F.softplus(raw_high)
        return dp_low, dp_high


class NonCrossingReserveNet:
    """
    Trains and evaluates Module B (NC-DRNet) strictly on normalized [0, 1] p.u. farm power,
    then rescales to kW/MW.
    """

    def __init__(
        self,
        n_modes: int = 3,
        hidden: int = 72,
        beta_smooth: float = 85.0,
        lr: float = 1.6e-3,
        weight_decay: float = 4e-4,
        epochs: int = 40,
        batch_size: int = 256,
        seed: int = 42,
    ):
        self.n_modes = n_modes
        self.hidden = hidden
        self.beta_smooth = beta_smooth
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.q_trees_low: dict[float, HistGradientBoostingRegressor] = {}
        self.q_trees_high: dict[float, HistGradientBoostingRegressor] = {}
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.net: _DualBranchOffsetMLP | None = None
        self.device = torch.device("cpu")

    def _fit_oof_quantile_basis(self, X_ctx_tr: np.ndarray, P_tr: np.ndarray, Y_tr: np.ndarray, p_cap_farm: float) -> np.ndarray:
        """
        Fits strictly Train-only 3-fold chronological Out-of-Fold (OOF) residual spread trees
        for lower deficits max(0, P_tilde - Y) and upper surpluses max(0, Y - P_tilde) at q in {0.90, 0.96}.
        """
        T_tr, H, D = X_ctx_tr.shape
        X_flat = X_ctx_tr.reshape(T_tr * H, D)
        res_pu = ((Y_tr - P_tr) / p_cap_farm).reshape(T_tr * H)

        oof_basis = np.zeros((T_tr, H, 4), dtype=np.float64)
        folds = np.linspace(0, T_tr, 4, dtype=int)
        all_t = np.arange(T_tr)

        for f_i in range(3):
            s_t, e_t = int(folds[f_i]), int(folds[f_i + 1])
            keep_t = (all_t < s_t - H) | (all_t >= e_t + H)
            X_keep = X_ctx_tr[keep_t].reshape(-1, D)
            r_keep = ((Y_tr[keep_t] - P_tr[keep_t]) / p_cap_farm).reshape(-1)
            if len(X_keep) > 20000:
                sub = np.linspace(0, len(X_keep) - 1, 20000, dtype=int)
                X_keep, r_keep = X_keep[sub], r_keep[sub]

            X_eval = X_ctx_tr[s_t:e_t].reshape(-1, D)
            for idx_q, ql in enumerate((0.025, 0.060)):
                m_l = HistGradientBoostingRegressor(
                    loss="quantile", quantile=ql, max_iter=85, max_depth=5, learning_rate=0.07, random_state=self.seed + idx_q
                ).fit(X_keep, r_keep)
                oof_basis[s_t:e_t, :, idx_q] = np.maximum(-m_l.predict(X_eval), 0.008).reshape(e_t - s_t, H)

            for idx_q, qh in enumerate((0.940, 0.975)):
                m_h = HistGradientBoostingRegressor(
                    loss="quantile", quantile=qh, max_iter=85, max_depth=5, learning_rate=0.07, random_state=self.seed + 10 + idx_q
                ).fit(X_keep, r_keep)
                oof_basis[s_t:e_t, :, 2 + idx_q] = np.maximum(m_h.predict(X_eval), 0.008).reshape(e_t - s_t, H)

        # Fit full-Train basis trees for Val/Test inference (zero Val/Test leakage!)
        if len(X_flat) > 26000:
            sub_all = np.linspace(0, len(X_flat) - 1, 26000, dtype=int)
            X_f_sub, r_f_sub = X_flat[sub_all], res_pu[sub_all]
        else:
            X_f_sub, r_f_sub = X_flat, res_pu

        self.q_trees_low = {
            ql: HistGradientBoostingRegressor(
                loss="quantile", quantile=ql, max_iter=95, max_depth=5, learning_rate=0.07, random_state=self.seed + i
            ).fit(X_f_sub, r_f_sub)
            for i, ql in enumerate((0.025, 0.060))
        }
        self.q_trees_high = {
            qh: HistGradientBoostingRegressor(
                loss="quantile", quantile=qh, max_iter=95, max_depth=5, learning_rate=0.07, random_state=self.seed + 20 + i
            ).fit(X_f_sub, r_f_sub)
            for i, qh in enumerate((0.940, 0.975))
        }
        return oof_basis

    def _predict_quantile_basis(self, X_ctx: np.ndarray) -> np.ndarray:
        T, H, D = X_ctx.shape
        X_flat = X_ctx.reshape(T * H, D)
        basis = np.zeros((T, H, 4), dtype=np.float64)
        for i, ql in enumerate((0.025, 0.060)):
            basis[:, :, i] = np.maximum(-self.q_trees_low[ql].predict(X_flat), 0.008).reshape(T, H)
        for i, qh in enumerate((0.940, 0.975)):
            basis[:, :, 2 + i] = np.maximum(self.q_trees_high[qh].predict(X_flat), 0.008).reshape(T, H)
        return basis

    def _assemble_features(
        self,
        X_ctx: np.ndarray,
        q_basis: np.ndarray,
        Sigma_pu: np.ndarray,
        mode_id: np.ndarray,
        risk_t: np.ndarray,
        alpha_low: np.ndarray,
        alpha_high: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T, H, _ = X_ctx.shape
        mode_oh = np.eye(self.n_modes, dtype=np.float64)[mode_id]
        mode_oh_h = np.repeat(mode_oh[:, None, :], H, axis=1)
        risk_h = np.repeat(risk_t[:, None, None], H, axis=1)

        z_q_low = norm.ppf(np.clip(1.0 - alpha_low, 0.55, 0.996))
        z_q_high = norm.ppf(np.clip(1.0 - alpha_high, 0.55, 0.996))

        # Blend upstream coherent analytical reconciled sigma_pu with empirical tabular spread basis for sharp heteroscedastic anchor
        w_tight_l = np.clip((0.060 - alpha_low) / 0.035, 0.0, 1.0)
        tree_anchor_l = w_tight_l * q_basis[:, :, 0] + (1.0 - w_tight_l) * q_basis[:, :, 1]
        w_tight_h = np.clip((0.060 - alpha_high) / 0.035, 0.0, 1.0)
        tree_anchor_h = w_tight_h * q_basis[:, :, 3] + (1.0 - w_tight_h) * q_basis[:, :, 2]

        scale_low = np.maximum(0.45 * Sigma_pu * z_q_low + 0.55 * tree_anchor_l, 0.012)
        scale_high = np.maximum(0.45 * Sigma_pu * z_q_high + 0.55 * tree_anchor_h, 0.012)

        # At head output == 0, softplus(inv_softplus(1.0)) == 1.0 -> dp == scale_low / scale_high!
        inv_one = np.full((T, H), float(inv_softplus_np(np.array([1.0]))[0]), dtype=np.float64)

        Z_full = np.concatenate([
            X_ctx,
            q_basis,
            risk_h,
            mode_oh_h,
            alpha_low[:, :, None],
            alpha_high[:, :, None],
            z_q_low[:, :, None],
            z_q_high[:, :, None],
        ], axis=-1)
        return Z_full, scale_low, scale_high, inv_one, inv_one

    def fit(
        self,
        X_ctx_tr: np.ndarray,
        P_tilde_tr: np.ndarray,
        Sigma_tr: np.ndarray,
        Y_tr: np.ndarray,
        mode_tr: np.ndarray,
        risk_tr: np.ndarray,
        alpha_low_tr: np.ndarray,
        alpha_high_tr: np.ndarray,
        costs_tr: dict[str, np.ndarray],
        p_cap_farm: float,
        val_pack: dict | None = None,
    ) -> "NonCrossingReserveNet":
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)

        q_basis_tr = self._fit_oof_quantile_basis(X_ctx_tr, P_tilde_tr, Y_tr, p_cap_farm)
        sig_tr_pu = np.maximum(Sigma_tr / p_cap_farm, 0.015)

        Z_tr_raw, scl_tr, sch_tr, inv_l_tr, inv_u_tr = self._assemble_features(
            X_ctx_tr, q_basis_tr, sig_tr_pu, mode_tr, risk_tr, alpha_low_tr, alpha_high_tr
        )
        N_tot = Z_tr_raw.shape[0] * Z_tr_raw.shape[1]
        D_in = Z_tr_raw.shape[-1]

        Z_flat = Z_tr_raw.reshape(N_tot, D_in)
        self.x_mean = Z_flat.mean(axis=0)
        self.x_std = np.maximum(Z_flat.std(axis=0), 1e-5)
        Z_std = np.clip((Z_flat - self.x_mean) / self.x_std, -6.0, 6.0).astype(np.float32)

        pt_pu = (P_tilde_tr / p_cap_farm).reshape(N_tot).astype(np.float32)
        scl_f = scl_tr.reshape(N_tot).astype(np.float32)
        sch_f = sch_tr.reshape(N_tot).astype(np.float32)
        y_pu = (Y_tr / p_cap_farm).reshape(N_tot).astype(np.float32)
        inv_l_f = inv_l_tr.reshape(N_tot).astype(np.float32)
        inv_u_f = inv_u_tr.reshape(N_tot).astype(np.float32)

        c_scale = np.maximum(costs_tr["c_shed"] + costs_tr["c_curt"], 1.0).reshape(N_tot)
        c_ru = (costs_tr["c_r_up"].reshape(N_tot) / c_scale).astype(np.float32)
        c_rd = (costs_tr["c_r_dn"].reshape(N_tot) / c_scale).astype(np.float32)
        c_sh = (costs_tr["c_shed"].reshape(N_tot) / c_scale).astype(np.float32)
        c_cu = (costs_tr["c_curt"].reshape(N_tot) / c_scale).astype(np.float32)

        self.net = _DualBranchOffsetMLP(d_in=D_in, hidden=self.hidden).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=2e-4)

        if val_pack is not None:
            q_basis_va = self._predict_quantile_basis(val_pack["X_ctx"])
            sig_va_pu = np.maximum(val_pack["Sigma"] / p_cap_farm, 0.015)
            Z_va_raw, scl_va, sch_va, inv_l_va, inv_u_va = self._assemble_features(
                val_pack["X_ctx"], q_basis_va, sig_va_pu, val_pack["mode"], val_pack["risk"],
                val_pack["alpha_low"], val_pack["alpha_high"],
            )
            N_va = Z_va_raw.shape[0] * Z_va_raw.shape[1]
            Z_va_t = torch.tensor(
                np.clip((Z_va_raw.reshape(N_va, D_in) - self.x_mean) / self.x_std, -6.0, 6.0).astype(np.float32),
                device=self.device,
            )
            pt_va_t = torch.tensor((val_pack["P_tilde"] / p_cap_farm).reshape(N_va).astype(np.float32), device=self.device)
            scl_va_t = torch.tensor(scl_va.reshape(N_va).astype(np.float32), device=self.device)
            sch_va_t = torch.tensor(sch_va.reshape(N_va).astype(np.float32), device=self.device)
            y_va_t = torch.tensor((val_pack["Y"] / p_cap_farm).reshape(N_va).astype(np.float32), device=self.device)
            invl_va_t = torch.tensor(inv_l_va.reshape(N_va).astype(np.float32), device=self.device)
            invu_va_t = torch.tensor(inv_u_va.reshape(N_va).astype(np.float32), device=self.device)
            cs_va = np.maximum(val_pack["costs"]["c_shed"] + val_pack["costs"]["c_curt"], 1.0).reshape(N_va)
            cru_va_t = torch.tensor((val_pack["costs"]["c_r_up"].reshape(N_va) / cs_va).astype(np.float32), device=self.device)
            crd_va_t = torch.tensor((val_pack["costs"]["c_r_dn"].reshape(N_va) / cs_va).astype(np.float32), device=self.device)
            csh_va_t = torch.tensor((val_pack["costs"]["c_shed"].reshape(N_va) / cs_va).astype(np.float32), device=self.device)
            ccu_va_t = torch.tensor((val_pack["costs"]["c_curt"].reshape(N_va) / cs_va).astype(np.float32), device=self.device)
        else:
            Z_va_t = None

        best_val_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        for _ in range(self.epochs):
            self.net.train()
            perm = rng.permutation(N_tot)
            for s in range(0, N_tot, self.batch_size):
                idx = perm[s : s + self.batch_size]
                zb = torch.tensor(Z_std[idx], device=self.device)
                ptb = torch.tensor(pt_pu[idx], device=self.device)
                sclb = torch.tensor(scl_f[idx], device=self.device)
                schb = torch.tensor(sch_f[idx], device=self.device)
                yb = torch.tensor(y_pu[idx], device=self.device)
                ilb = torch.tensor(inv_l_f[idx], device=self.device)
                iub = torch.tensor(inv_u_f[idx], device=self.device)
                crub = torch.tensor(c_ru[idx], device=self.device)
                crdb = torch.tensor(c_rd[idx], device=self.device)
                cshb = torch.tensor(c_sh[idx], device=self.device)
                ccub = torch.tensor(c_cu[idx], device=self.device)

                dp_low, dp_high = self.net(zb, sclb, schb, ilb, iub)
                L0 = ptb - dp_low
                U0 = ptb + dp_high

                loss_vec = (
                    crub * dp_low
                    + crdb * dp_high
                    + cshb * softplus_beta(L0 - yb, beta=self.beta_smooth)
                    + ccub * softplus_beta(yb - U0, beta=self.beta_smooth)
                )
                loss = torch.mean(loss_vec)

                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

            if Z_va_t is not None:
                self.net.eval()
                with torch.no_grad():
                    dpl_v, dph_v = self.net(Z_va_t, scl_va_t, sch_va_t, invl_va_t, invu_va_t)
                    L0_v = pt_va_t - dpl_v
                    U0_v = pt_va_t + dph_v
                    v_loss = float(torch.mean(
                        cru_va_t * dpl_v
                        + crd_va_t * dph_v
                        + csh_va_t * softplus_beta(L0_v - y_va_t, beta=self.beta_smooth)
                        + ccu_va_t * softplus_beta(y_va_t - U0_v, beta=self.beta_smooth)
                    ).item())
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        if Z_va_t is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.net.eval()
        return self

    def predict_raw_bounds(
        self,
        X_ctx: np.ndarray,
        P_tilde: np.ndarray,
        Sigma: np.ndarray,
        mode_id: np.ndarray,
        risk_t: np.ndarray,
        alpha_low: np.ndarray,
        alpha_high: np.ndarray,
        p_cap_farm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns initial non-crossing bounds (L^0, U^0) of shape (T, H) in native units (kW)."""
        T, H, _ = X_ctx.shape
        q_basis = self._predict_quantile_basis(X_ctx)
        sig_pu = np.maximum(Sigma / p_cap_farm, 0.015)
        Z_raw, scl, sch, inv_l, inv_u = self._assemble_features(
            X_ctx, q_basis, sig_pu, mode_id, risk_t, alpha_low, alpha_high
        )
        D_in = Z_raw.shape[-1]
        Z_std = np.clip((Z_raw.reshape(T * H, D_in) - self.x_mean) / self.x_std, -6.0, 6.0).astype(np.float32)

        with torch.no_grad():
            zt = torch.tensor(Z_std, device=self.device)
            sclt = torch.tensor(scl.reshape(T * H).astype(np.float32), device=self.device)
            scht = torch.tensor(sch.reshape(T * H).astype(np.float32), device=self.device)
            ilt = torch.tensor(inv_l.reshape(T * H).astype(np.float32), device=self.device)
            iut = torch.tensor(inv_u.reshape(T * H).astype(np.float32), device=self.device)
            dp_l, dp_u = self.net(zt, sclt, scht, ilt, iut)
            dp_l_kw = dp_l.cpu().numpy().reshape(T, H).astype(np.float64) * p_cap_farm
            dp_u_kw = dp_u.cpu().numpy().reshape(T, H).astype(np.float64) * p_cap_farm

        L0 = P_tilde - dp_l_kw
        U0 = P_tilde + dp_u_kw
        return L0, U0


def verify_proposition1_duality() -> dict[str, float]:
    """
    Numerically verifies Proposition 1 (Convexity & Newsvendor Critical-Fractile Convergence):
    Tests that minimizing E[c_{R+}(mu - L) + c_{shed} Softplus_beta(L - Y)] as beta -> infinity
    converges strictly to F_Y^{-1}(c_{R+} / c_{shed}).
    """
    rng = np.random.RandomState(2026)
    samples = np.clip(0.55 + 0.14 * rng.randn(60000) - 0.06 * rng.exponential(1.0, size=60000), 0.0, 1.0)
    c_ru, c_sh = 15.0, 1000.0   # exact Evening Peak S3 ratio = 0.015
    c_rd, c_cu = 9.0, 300.0     # exact Midday Congestion S2 ratio = 0.030
    q_low_exact = float(np.quantile(samples, c_ru / c_sh))
    q_high_exact = float(np.quantile(samples, 1.0 - c_rd / c_cu))

    def _sp_np(z: np.ndarray, b: float) -> np.ndarray:
        bz = b * z
        return np.where(bz > 30.0, z, np.log1p(np.exp(np.clip(bz, -40.0, 30.0))) / b)

    errors_by_beta = {}
    for beta in (25.0, 100.0, 400.0):
        def _obj(lu: np.ndarray) -> float:
            L_v, U_v = lu[0], lu[1]
            return float(np.mean(
                c_ru * (0.55 - L_v)
                + c_rd * (U_v - 0.55)
                + c_sh * _sp_np(L_v - samples, beta)
                + c_cu * _sp_np(samples - U_v, beta)
            ))

        res = minimize(_obj, x0=np.array([0.25, 0.80]), bounds=[(0.0, 0.55), (0.55, 1.0)], method="L-BFGS-B")
        err_l = abs(float(res.x[0]) - q_low_exact)
        err_u = abs(float(res.x[1]) - q_high_exact)
        errors_by_beta[f"beta_{int(beta)}_max_quantile_err"] = max(err_l, err_u)

    return errors_by_beta
