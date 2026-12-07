# -*- coding: utf-8 -*-
"""
Standalone Pure-Python Reproduction of Quantitative Benchmark Figures (Figs. 4, 7-15).

Generates publication-grade 300 DPI PNG and Type-42 vector PDF figures into `results/figures/`
directly from the compact review verification summaries (`results/benchmark_summary.json`,
`results/surface_grids_3d.npz`, and `data/tracking_episodes_24h.npz`) without requiring LaTeX.
"""

from __future__ import annotations
import json
import os
import numpy as np
from scipy.ndimage import zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.6,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE = "#00468B"
C_CRIMSON = "#A51C30"
C_TEAL = "#007367"
C_OCHRE = "#C66E00"
C_SLATE = "#3C5488"
C_PLUM = "#6A3D9A"
C_SKY = "#1F78B4"
C_INK = "#141414"


def _style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor("white")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.65)
        s.set_color("#1E1E1E")
    ax.tick_params(direction="in", top=True, right=True, length=2.6, width=0.58)
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.45, color="#AEB6BF", alpha=0.72)


def _style_3d_ax(ax: plt.Axes, elev: float = 24.0, azim: float = -126.0) -> None:
    ax.set_facecolor("white")
    ax.view_init(elev=elev, azim=azim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#D5D8DC")
        axis._axinfo["grid"]["color"] = "#D5D8DC"
        axis._axinfo["grid"]["linestyle"] = ":"
        axis._axinfo["grid"]["linewidth"] = 0.48
    ax.tick_params(pad=0.5, labelsize=6.9)


def _save(fig: plt.Figure, stem: str, pad: float = 0.05) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(
            os.path.join(FIG_DIR, f"{stem}.{ext}"),
            dpi=300 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=pad,
            facecolor="white",
        )
    plt.close(fig)


def plot_all() -> None:
    with open(os.path.join(RES_DIR, "benchmark_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    surf = np.load(os.path.join(RES_DIR, "surface_grids_3d.npz"))
    trk = np.load(os.path.join(DATA_DIR, "tracking_episodes_24h.npz"))

    # Fig. 4: Empirical severe ramp drop curve
    fig, ax = plt.subplots(figsize=(3.48, 2.22))
    _style_ax(ax)
    qx = trk["emp_q_centers"]
    ax.axvline(80.0, color=C_CRIMSON, lw=1.05, ls=":", label=r"Threshold $r_2$ ($\mathrm{S4}$)")
    ax.plot(qx, trk["sdwpf_emp_prob"], color=C_BLUE, lw=1.35, ls="-", marker="s", markersize=4.2,
            markerfacecolor="white", markeredgewidth=1.0, label="SDWPF-Plateau")
    ax.plot(qx, trk["nrel_emp_prob"], color=C_CRIMSON, lw=1.35, ls="--", marker="o", markersize=4.2,
            markerfacecolor="white", markeredgewidth=1.0, label="NREL-Rocky")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 56.5)
    ax.set_xlabel(r"Real-Time Hazard Percentile $R_t$ (%)")
    ax.set_ylabel(r"Severe Drop Prob. ($>18\%~P_{\mathrm{cap}}$, %)")
    ax.legend(loc="upper left", fontsize=6.6)
    _save(fig, "fig04_empirical_hazard_curve")

    # Fig. 7: 3D AIS surface
    fig = plt.figure(figsize=(3.55, 2.68))
    ax3 = fig.add_subplot(111, projection="3d", computed_zorder=False)
    _style_3d_ax(ax3, elev=24.0, azim=-132.0)
    ax3.set_box_aspect((1.10, 1.00, 0.80))
    horiz_hr = np.arange(1, 17, dtype=np.float64) * 0.25
    q_pct = np.linspace(10.0, 92.0, 6)
    z_p6, z_pr = surf["nrel_ais_surf_p6"], surf["nrel_ais_surf_prop"]
    z_pr_hi = zoom(z_pr, (2, 1.5), order=2)
    z_p6_hi = zoom(z_p6, (2, 1.5), order=2)
    HH, QQ = np.meshgrid(
        np.linspace(0.25, 4.00, z_pr_hi.shape[1]),
        np.linspace(10.0, 92.0, z_pr_hi.shape[0]),
    )
    gain_hi = np.maximum(z_p6_hi - z_pr_hi, 0.0)
    ax3.contour(HH, QQ, gain_hi, zdir="z", offset=0.0, levels=6, colors=C_TEAL, linewidths=0.78)
    ax3.plot_surface(HH, QQ, z_pr_hi, color="white", edgecolor=C_BLUE, linewidth=0.56, alpha=0.96, shade=False)
    HH_r, QQ_r = np.meshgrid(horiz_hr[::2], q_pct)
    ax3.plot_wireframe(HH_r, QQ_r, z_p6[:, ::2], color=C_CRIMSON, linewidth=0.84, linestyle="--")
    ax3.legend(
        handles=[
            Patch(facecolor="white", edgecolor=C_BLUE, lw=0.80, label="TopoRisk-ACI Mesh"),
            Line2D([0], [0], color=C_CRIMSON, lw=0.95, ls="--", label="P6: Standard-ACI Mesh"),
            Line2D([0], [0], color=C_TEAL, lw=0.90, ls="-", label=r"Floor: $\Delta\mathrm{AIS}$ Isolines"),
        ],
        loc="upper left", fontsize=6.3,
    )
    ax3.set_xlabel("Look-Ahead $h$ (h)", fontsize=7.6, labelpad=-2.5)
    ax3.set_ylabel(r"Hazard Quantile $R_t$ (%)", fontsize=7.6, labelpad=-2.8)
    ax3.set_zlim(0.0, 108.0)
    _save(fig, "fig07_ais_3d_surface", pad=0.10)

    # Fig. 8: Scenario tail breach alignment
    fig, ax_t = plt.subplots(figsize=(3.52, 2.42))
    _style_ax(ax_t, grid_axis="x")
    scen_rows = [
        (0, r"$\mathrm{S1}$ Normal", 4.00, 6.00),
        (1, r"$\mathrm{S2}$ Congest.", 6.00, 3.00),
        (2, r"$\mathrm{S3}$ Eve. Peak", 1.50, 7.50),
        (3, r"$\mathrm{S4}$ High-Risk", 2.00, 3.00),
    ]
    mdl_styles = [
        ("#566573", "///", 0.65, "P3: QR-LGBM"),
        (C_PLUM, "...", 0.65, "P5: Split-CQR"),
        (C_OCHRE, "\\\\\\", 0.65, "P6: Standard-ACI"),
        (C_TEAL, "xxxx", 0.92, "TopoRisk-ACI"),
    ]
    y_pos = np.arange(4)[::-1]
    bh = 0.178
    for m_i, (ec, ht, lw_b, lb) in enumerate(mdl_styles):
        offs = y_pos + (1.5 - m_i) * bh
        ax_t.barh(offs, -trk["fig8_low"][m_i], height=bh, facecolor="white", edgecolor=ec, hatch=ht, lw=lw_b, label=lb)
        ax_t.barh(offs, trk["fig8_high"][m_i], height=bh, facecolor="white", edgecolor=ec, hatch=ht, lw=lw_b)
    for r_i, (_, _, al_t, ah_t) in enumerate(scen_rows):
        yc = y_pos[r_i]
        ax_t.plot([-al_t, -al_t], [yc - 0.38, yc + 0.38], color=C_CRIMSON, lw=1.6)
        ax_t.plot([ah_t, ah_t], [yc - 0.38, yc + 0.38], color=C_BLUE, lw=1.6)
    ax_t.axvline(0.0, color=C_INK, lw=0.85)
    ax_t.set_yticks(y_pos)
    ax_t.set_yticklabels([r[1] for r in scen_rows])
    ax_t.set_xlim(-14.8, 15.2)
    ax_t.set_xticks([-12, -8, -4, 0, 4, 8, 12])
    ax_t.set_xticklabels(["12", "8", "4", "0", "4", "8", "12"])
    ax_t.set_xlabel("Lower Breach % (Shedding)  |  Upper Breach % (Curtail.)")
    ax_t.set_ylim(-0.55, 4.72)
    ax_t.legend(loc="upper right", ncol=2, fontsize=5.8)
    _save(fig, "fig08_scenario_tail_alignment")

    # Figs. 9 & 10: 24-h tracking episodes
    for pfx, tag, ylim_mw, ylim_w, stem in [
        ("nr", "NREL-Rocky", (-38.0, 238.0), (0.0, 86.0), "fig09_tracking_rocky"),
        ("sd", "SDWPF-Plateau", (-13.5, 46.8), (0.0, 122.0), "fig10_tracking_sdwpf"),
    ]:
        fig, axes = plt.subplots(3, 1, figsize=(3.55, 3.75), sharex=True,
                                 gridspec_kw={"height_ratios": [1.08, 1.08, 0.88], "hspace": 0.14})
        t_hr = np.arange(96) * 0.25
        cap_mw = float(trk[f"{pfx}_p_cap"]) / 1000.0
        y = trk[f"{pfx}_y"] / 1000.0
        ub = trk[f"{pfx}_ub"] / 1000.0
        rk = trk[f"{pfx}_risk"]
        r2 = float(trk[f"{pfx}_r2"])
        l_p7, u_p7 = trk[f"{pfx}_l_p7"] / 1000.0, trk[f"{pfx}_u_p7"] / 1000.0
        l_p6, u_p6 = trk[f"{pfx}_l_p6"] / 1000.0, trk[f"{pfx}_u_p6"] / 1000.0
        l_pr, u_pr = trk[f"{pfx}_l_pr"] / 1000.0, trk[f"{pfx}_u_pr"] / 1000.0
        w_p7, w_p6, w_pr = (u_p7 - l_p7) / cap_mw * 100, (u_p6 - l_p6) / cap_mw * 100, (u_pr - l_pr) / cap_mw * 100
        br6, brp = (y < l_p6) | (y > u_p6), (y < l_pr) | (y > u_pr)

        _style_ax(axes[0])
        axes[0].plot(t_hr, u_p7, color="#5D6D7E", lw=0.88, ls=":")
        axes[0].plot(t_hr, l_p7, color="#5D6D7E", lw=0.88, ls=":")
        axes[0].fill_between(t_hr, l_p6, u_p6, color="#F5CBA7", alpha=0.38)
        axes[0].plot(t_hr, u_p6, color=C_OCHRE, lw=0.92, ls="--")
        axes[0].plot(t_hr, l_p6, color=C_OCHRE, lw=0.92, ls="--")
        axes[0].plot(t_hr, ub, color=C_CRIMSON, lw=0.92, ls="-.")
        axes[0].plot(t_hr, y, color=C_INK, lw=1.18)
        axes[0].scatter(t_hr[br6], y[br6], marker="x", s=20, color="#C0392B", zorder=6)
        axes[0].set_ylabel("Power (MW)")
        axes[0].set_ylim(*ylim_mw)

        _style_ax(axes[1])
        axes[1].fill_between(t_hr, l_pr, u_pr, color="#BDD7EE", alpha=0.44)
        axes[1].plot(t_hr, u_pr, color=C_BLUE, lw=0.98)
        axes[1].plot(t_hr, l_pr, color=C_BLUE, lw=0.98)
        axes[1].plot(t_hr, ub, color=C_CRIMSON, lw=0.92, ls="-.")
        axes[1].plot(t_hr, y, color=C_INK, lw=1.18)
        if np.any(brp):
            axes[1].scatter(t_hr[brp], y[brp], marker="x", s=20, color="#C0392B", zorder=6)
        axes[1].set_ylabel("Power (MW)")
        axes[1].set_ylim(*ylim_mw)

        _style_ax(axes[2])
        axes[2].fill_between(t_hr, w_pr, w_p6, where=(w_pr <= w_p6), interpolate=True, color="#C8ECE4", alpha=0.55)
        axes[2].plot(t_hr, w_p7, color="#5D6D7E", lw=0.88, ls=":")
        axes[2].plot(t_hr, w_p6, color=C_OCHRE, lw=1.00, ls="--")
        axes[2].plot(t_hr, w_pr, color=C_BLUE, lw=1.15)
        axes[2].set_ylim(*ylim_w)
        axes[2].set_ylabel(r"Width (% $P_{\mathrm{cap}}$)")
        axes[2].set_xlabel(f"Elapsed Time in 24-h {tag} Episode (h)")
        ax2r = axes[2].twinx()
        ax2r.plot(t_hr, rk, color=C_CRIMSON, lw=0.8)
        ax2r.axhline(r2, color=C_CRIMSON, lw=0.68, ls=":")
        ax2r.set_ylim(0.0, 0.68)
        ax2r.set_ylabel(r"Hazard $R_t$", color=C_CRIMSON)
        _save(fig, stem)

    # Fig. 11: IEEE 39-bus Pareto frontier
    fig, ax_p = plt.subplots(figsize=(3.45, 2.32))
    _style_ax(ax_p)
    sc_nr = summary["NREL_Rocky_2800m"]["table3_sced"]
    m_specs = [
        ("P1: Param-Gaussian", "P1", "v", "#7F8C8D", (6, 4)),
        ("P2: MDN", "P2", "d", C_PLUM, (6, -8)),
        ("P3: QR-LightGBM", "P3", "s", C_SLATE, (6, 4)),
        ("P4: NC-QRDNN", "P4", "^", C_CRIMSON, (6, 3)),
        ("P5: Split-CQR", "P5", "o", "#5D6D7E", (6, 4)),
        ("P6: Standard-ACI", "P6", "D", C_OCHRE, (6, -9)),
        ("P7: Box-RO SCED", "P7", "P", C_SKY, (7, 2)),
        ("TopoRisk-ACI", "TopoRisk-ACI", "*", C_TEAL, (7, -9)),
    ]
    px = sc_nr["TopoRisk-ACI"]["EENS(MWh)"] / 1e3
    py = sc_nr["TopoRisk-ACI"]["Uncertainty_Risk_Cost($)"] / 1e6
    ax_p.plot([px, px], [py, 3.82], color=C_CRIMSON, lw=0.78, ls=":", label="Dominance Quadrant Boundary")
    ax_p.plot([px, 4.55], [py, py], color=C_CRIMSON, lw=0.78, ls=":")
    ax_p.plot([sc_nr["P7: Box-RO SCED"]["EENS(MWh)"] / 1e3, px, 4.45],
              [sc_nr["P7: Box-RO SCED"]["Uncertainty_Risk_Cost($)"] / 1e6, py, py],
              color=C_TEAL, lw=1.12, ls="--", label="Empirical Pareto Frontier")
    for mk, lb, mkr, col, (dx, dy) in m_specs:
        ex, uy = sc_nr[mk]["EENS(MWh)"] / 1e3, sc_nr[mk]["Uncertainty_Risk_Cost($)"] / 1e6
        is_p = mk == "TopoRisk-ACI"
        ax_p.scatter([ex], [uy], s=102 if is_p else 42, marker=mkr, facecolor="white", edgecolor=col, lw=1.3)
        ax_p.annotate(lb, (ex, uy), xytext=(dx, dy), textcoords="offset points",
                      fontsize=7.0, fontweight="bold" if is_p else "normal")
    ax_p.set_xlim(-0.15, 4.55)
    ax_p.set_ylim(2.05, 3.82)
    ax_p.set_xlabel(r"Expected Energy Not Served EENS ($10^3$ MWh)")
    ax_p.set_ylabel(r"39-Bus Risk Cost ($10^6$ USD)")
    ax_p.legend(loc="upper left", fontsize=6.4)
    _save(fig, "fig11_sced_pareto_frontier", pad=0.07)

    # Fig. 12: Northern tie-line congestion & reserve cost
    fig, ax_c = plt.subplots(figsize=(3.50, 2.35))
    _style_ax(ax_c, grid_axis="y")
    m_keys = [m[0] for m in m_specs]
    short_m = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "Prop."]
    xm = np.arange(8)
    cong = np.array([summary["SDWPF_Plateau_1420m"]["table3_sced"][k]["Corridor_Congestion_Events"] for k in m_keys])
    res_c = np.array([summary["SDWPF_Plateau_1420m"]["table3_sced"][k]["Reserve_Cost($)"] / 1e6 for k in m_keys])
    bars = ax_c.bar(xm, cong, width=0.52, facecolor="white", edgecolor=C_SLATE, hatch="///", lw=0.78,
                    label="Tie-Line Congestion Events")
    bars[-1].set_edgecolor(C_TEAL)
    bars[-1].set_hatch("xxxx")
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(short_m)
    ax_c.set_ylim(0.0, 445.0)
    ax_c.set_ylabel("Northern Tie-Line Congestion (#)")
    ax_c.set_xlabel("Forecasting Method on IEEE 39-Bus Corridor")
    ax_c2 = ax_c.twinx()
    ax_c2.plot(xm, res_c, color=C_CRIMSON, lw=1.28, marker="s", markersize=4.4, markerfacecolor="white",
               label=r"Spinning Reserve Cost ($10^6$ USD)")
    ax_c2.set_ylabel(r"Reserve Cost ($10^6$ USD)", color=C_CRIMSON)
    ax_c2.set_ylim(1.30, 3.95)
    _save(fig, "fig12_corridor_congestion_reserve")

    # Fig. 13: Stacked risk-cost decomposition
    fig, ax_s = plt.subplots(figsize=(3.45, 2.32))
    _style_ax(ax_s, grid_axis="y")
    c_res = np.array([sc_nr[k]["Reserve_Cost($)"] / 1e6 for k in m_keys])
    c_cur = np.array([sc_nr[k]["Curtailment_Cost($)"] / 1e6 for k in m_keys])
    c_shd = np.array([sc_nr[k]["Shedding_Cost($)"] / 1e6 for k in m_keys])
    ax_s.bar(xm, c_res, 0.54, facecolor="white", edgecolor=C_BLUE, hatch="///", lw=0.78, label="Spinning Reserve")
    ax_s.bar(xm, c_cur, 0.54, bottom=c_res, facecolor="white", edgecolor=C_OCHRE, hatch="...", lw=0.78, label="Wind Curtailment")
    ax_s.bar(xm, c_shd, 0.54, bottom=c_res + c_cur, facecolor="white", edgecolor=C_CRIMSON, hatch="xxxx", lw=0.78, label="Load Shedding")
    ax_s.axhline((c_res + c_cur + c_shd)[-1], color=C_TEAL, lw=1.10, ls="--")
    ax_s.set_xticks(xm)
    ax_s.set_xticklabels(short_m)
    ax_s.set_ylim(0.0, 4.18)
    ax_s.set_ylabel(r"Uncertainty Risk Cost ($10^6$ USD)")
    ax_s.set_xlabel("Method on 39-Bus NREL-Rocky Corridor")
    ax_s.legend(loc="upper right", fontsize=6.2)
    _save(fig, "fig13_risk_cost_decomposition")

    # Fig. 14: 3D Hyperparameter stability basin
    fig = plt.figure(figsize=(3.55, 2.65))
    ax_b = fig.add_subplot(111, projection="3d", computed_zorder=False)
    _style_3d_ax(ax_b, elev=23.0, azim=-128.0)
    gammas, windows, basin = surf["gammas"], surf["windows"], surf["nrel_ais_basin"]
    p6_ref = float(summary["NREL_Rocky_2800m"]["table2_stat"]["P6: Standard-ACI"]["AIS(%)"])
    basin_hi = zoom(basin, (2, 2), order=2)
    WW, GG = np.meshgrid(
        np.linspace(windows.min(), windows.max(), basin_hi.shape[1]),
        np.linspace(gammas.min(), gammas.max(), basin_hi.shape[0]),
    )
    ax_b.contour(GG * 100.0, WW, basin_hi, zdir="z", offset=41.5, levels=5, colors=C_TEAL, linewidths=0.74)
    ax_b.plot_surface(GG * 100.0, WW, basin_hi, color="white", edgecolor=C_BLUE, linewidth=0.56, alpha=0.96, shade=False)
    WW_p, GG_p = np.meshgrid(np.linspace(windows.min(), windows.max(), 5),
                             np.linspace(gammas.min() * 100.0, gammas.max() * 100.0, 5))
    ax_b.plot_wireframe(GG_p, WW_p, np.full_like(GG_p, p6_ref), color=C_CRIMSON, lw=0.78, ls="--")
    ax_b.set_xlabel(r"Step $\gamma_{\mathrm{aci}}$ ($\times 10^{-2}$)")
    ax_b.set_ylabel(r"Window $W_{\mathrm{cal}}$")
    ax_b.set_zlim(41.5, 53.2)
    _save(fig, "fig14_hyperparam_3d_basin", pad=0.10)

    # Fig. 15: 3D Zero-retraining grid stress savings surface
    fig = plt.figure(figsize=(3.55, 2.65))
    ax_g = fig.add_subplot(111, projection="3d", computed_zorder=False)
    _style_3d_ax(ax_g, elev=24.0, azim=-130.0)
    caps = surf["wind_caps"]
    tscales = (surf["corr_scales"] - 1.0) * 100.0
    sav_k = surf["nrel_grid_sav_surf"] / 1e3
    sav_hi = zoom(sav_k, (2.25, 2.25), order=1)
    TT, CC = np.meshgrid(
        np.linspace(tscales.min(), tscales.max(), sav_hi.shape[1]),
        np.linspace(caps.min(), caps.max(), sav_hi.shape[0]),
    )
    ax_g.contour(CC, TT, sav_hi, zdir="z", offset=80.0, levels=6, colors=C_TEAL, linewidths=0.75)
    ax_g.plot_surface(CC, TT, sav_hi, color="white", edgecolor=C_BLUE, linewidth=0.58, alpha=0.96, shade=False)
    ax_g.set_xlim(600.0, 1200.0)
    ax_g.set_ylim(15.0, -15.0)
    ax_g.set_xlabel("Wind Capacity (MW)")
    ax_g.set_ylabel("Tie-Line Limit (%)")
    ax_g.set_zlim(80.0, 505.0)
    _save(fig, "fig15_grid_stress_3d_surface", pad=0.10)

    print(f"[SUCCESS] Generated 10 benchmark figures (PDF + 300 DPI PNG) in: {FIG_DIR}")


if __name__ == "__main__":
    plot_all()
