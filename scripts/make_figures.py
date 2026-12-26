#!/usr/bin/env python3
"""
Round 3 JCP Publication Figure Generator:
  fig1_schematic.pdf             : Restrained PD-TDWP mapping schematic + multi-mode basis scaling
  fig2_m1_accuracy_energy.pdf    : Model I (M=1, T=6.53 ps, N_st=22 vs 512x128 2D FFT Ref; 300 K n0=0..8, N_st=34)
  fig3_polaron_midpoint.pdf      : Strong polaron (dz_eq=0.14 A, eta=0.18): convergence + exact displaced/squeezed overlaps
  fig4_m2_multimode.pdf          : Model II (M=2 + Duschinsky, T=3.66 ps): curves + fair anisotropic direct/hierarchical comparison
  fig5_m3_multimode_perf.pdf     : Model III (M=3, 2x2): (a) Delta P_diss + inset, (b) fair basis & weight comparison,
                                   (c) operator storage (MB), (d) single-threaded wall-clock time (s) with error bars
  figS1_convergence_diagnostics.pdf : SI diagnostics (unitarity residuals across Models I-III & 300 K thermal/basis separation)
"""

import json
import math
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO_ROOT = Path(__file__).resolve().parent.parent
R2_DIR = REPO_ROOT / "results" / "round2"
R3_DIR = REPO_ROOT / "results" / "round3"
FIG_DIR = REPO_ROOT / "paper_v1" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_DEEP   = "#0E3F8C"
C_MAIN   = "#1E4FA8"
C_ACCENT = "#3D7BD9"
C_ORANGE = "#D55E00"
C_TEAL   = "#008B74"
C_RED    = "#B91C1C"
C_PURPLE = "#6D28D9"
C_TEXT   = "#1A2230"
C_MUTED  = "#4A5568"
C_TINT   = "#F0F5FC"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 9.0,
    "axes.labelsize": 9.6,
    "axes.titlesize": 9.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.5,
    "savefig.dpi": 320,
})


def clean_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.28, color="#94A3B8")
        ax.set_axisbelow(True)


def save_pub_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf & {stem}.png")


# ---------------------------------------------------------------------------
# Figure 1: Restrained PD-TDWP Mapping Schematic + Multi-Mode Basis Scaling
# ---------------------------------------------------------------------------
def make_fig1():
    print("Rendering fig1_schematic...")
    fig = plt.figure(figsize=(7.2, 3.05), dpi=320)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30)

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title("(a)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)

    box1 = FancyBboxPatch((0.15, 4.55), 9.65, 3.45, boxstyle="round,pad=0.10,rounding_size=0.28",
                          facecolor=C_TINT, edgecolor=C_ACCENT, lw=1.0)
    ax.add_patch(box1)

    for x_ag in [1.25, 2.70, 7.30, 8.75]:
        ax.add_patch(Circle((x_ag, 5.10), 0.42, facecolor="#CBD5E1", edgecolor="#64748B", lw=0.9, zorder=3))
        ax.text(x_ag, 5.10, "Ag", fontsize=7.6, color=C_MUTED, ha="center", va="center", fontweight="bold", zorder=4)

    ax.add_patch(Circle((5.0, 5.56), 0.48, facecolor=C_ORANGE, edgecolor=C_ORANGE, lw=0.9, ls="--", alpha=0.22, zorder=3))
    ax.add_patch(Circle((5.0, 5.22), 0.48, facecolor=C_MAIN, edgecolor="#FFFFFF", lw=1.2, zorder=4))
    ax.text(5.0, 5.22, r"Pt$_1$", fontsize=8.5, color="#FFFFFF", ha="center", va="center", fontweight="bold", zorder=5)

    ax.annotate("", xy=(5.72, 5.96), xytext=(5.72, 4.78),
                arrowprops=dict(arrowstyle="<->,head_width=0.15", color=C_ORANGE, lw=1.4), zorder=6)
    ax.text(7.35, 6.62, r"Modes $\mathbf{Q}=(Q_1,\dots,Q_M)$", fontsize=7.3, color=C_ORANGE, fontweight="bold", ha="center")
    ax.text(7.35, 6.08, r"$\hbar\omega_k \sim 10\mathrm{-}30$ meV", fontsize=7.3, color=C_MUTED, ha="center")

    ax.plot([4.45, 5.55], [7.12, 7.24], color=C_DEEP, lw=2.2, zorder=6)
    ax.add_patch(Circle((4.45, 7.12), 0.22, facecolor=C_ACCENT, edgecolor="#FFFFFF", lw=0.9, zorder=7))
    ax.add_patch(Circle((5.55, 7.24), 0.22, facecolor=C_ACCENT, edgecolor="#FFFFFF", lw=0.9, zorder=7))
    ax.text(5.0, 7.68, r"Molecular coords $q=(Z,R,\theta,\phi)$", fontsize=8.2, color=C_DEEP, ha="center", fontweight="bold")
    ax.annotate("", xy=(5.0, 6.08), xytext=(5.0, 6.90),
                arrowprops=dict(arrowstyle="<->,head_width=0.14", color=C_TEAL, lw=1.35, ls="--"), zorder=6)
    ax.text(2.15, 6.50, "Molecule–lattice\ncoupling $\\Delta V_{\\mathrm{coup}}$", fontsize=7.5, color=C_TEAL, ha="center", va="center")

    ax.annotate("", xy=(5.0, 3.60), xytext=(5.0, 4.48),
                arrowprops=dict(arrowstyle="-|>,head_width=0.23,head_length=0.26", color=C_DEEP, lw=1.6))
    ax.text(5.22, 4.02, r"Fixed vibrational basis $|\mathbf{n}(\mathbf{Q})\rangle$", fontsize=7.8, color=C_DEEP, fontweight="bold", va="center")

    box2 = FancyBboxPatch((0.15, 0.20), 9.65, 3.30, boxstyle="round,pad=0.10,rounding_size=0.28",
                          facecolor="#FFFFFF", edgecolor=C_MAIN, lw=1.1)
    ax.add_patch(box2)

    mx0, my0, msz = 0.50, 0.58, 0.56
    for r in range(4):
        for c in range(4):
            x0, y0 = mx0 + c * msz, my0 + (3 - r) * msz
            if r == c:
                fc, tc, lbl = C_MAIN, "#FFFFFF", rf"$W_{{{r}{r}}}$"
            elif abs(r - c) == 1:
                fc, tc, lbl = "#FED7AA", C_ORANGE, r"$\kappa$"
            elif abs(r - c) == 2:
                fc, tc, lbl = "#CCFBF1", C_TEAL, r"$\gamma$"
            else:
                fc, tc, lbl = "#F1F5F9", "#94A3B8", "0"
            ax.add_patch(patches.Rectangle((x0, y0), msz - 0.04, msz - 0.04, facecolor=fc, edgecolor="#CBD5E1", lw=0.6))
            ax.text(x0 + (msz - 0.04) / 2, y0 + (msz - 0.04) / 2, lbl, fontsize=7.4, color=tc, ha="center", va="center", fontweight="bold")
    ax.text(mx0 + 2 * msz, 3.06, r"$W_{\mathbf{m}\mathbf{n}}(q)$", fontsize=8.6, color=C_DEEP, ha="center", fontweight="bold")

    props = [
        (C_MAIN,   r"$\bullet$ Channel-diagonal $\hat{T}_d(q)$", "No kinetic derivative coupling"),
        (C_ORANGE, r"$\bullet$ Matrix-free LVC/QVC", r"$\mathcal{O}(M^2)$ scalar fields per $q$ point"),
        (C_TEAL,   r"$\bullet$ Double-difference $\Delta V_{\mathrm{coup}}$", r"$C_{\mathbf{m}\mathbf{n}}(q)\to 0$ as $Z\to\infty$"),
    ]
    for i, (col, head, sub) in enumerate(props):
        yy = 2.86 - i * 0.96
        ax.text(3.16, yy, head, fontsize=7.8, color=col, fontweight="bold", va="center")
        ax.text(3.40, yy - 0.36, sub, fontsize=7.2, color=C_MUTED, va="center")

    ax2 = fig.add_subplot(gs[1])
    modes = ["$M=1$\n($N=8$)", "$M=2$\n($N=6$)", "$M=3$\n(Hier.)", "$M=6$\n($N=3$)"]
    direct = [9, 49, 175, 4096]
    fock = [9, 28, 30, 84]
    x = np.arange(len(modes))
    w = 0.35
    ax2.bar(x - w / 2, direct, width=w, color="#94A3B8", edgecolor="#475569", lw=0.7, label=r"Direct product $(N+1)^M$")
    ax2.bar(x + w / 2, fock, width=w, color=C_MAIN, edgecolor=C_DEEP, lw=0.7, label=r"Fock / hierarchical $N_{\mathrm{st}}$")
    ax2.set_yscale("log")
    ax2.set_ylim(2, 24000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=8.0)
    ax2.set_ylabel("Phonon basis size (log scale)", fontsize=9.0)
    ax2.set_title("(b)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    for xi, dv, fv in zip(x, direct, fock):
        ax2.text(xi - w / 2, dv * 1.18, f"{dv:,}", ha="center", va="bottom", fontsize=7.3, color=C_MUTED, fontweight="bold")
        ax2.text(xi + w / 2, fv * 1.18, f"{fv:,}", ha="center", va="bottom", fontsize=7.4, color=C_DEEP, fontweight="bold")
        if dv > fv:
            ax2.text(xi + w / 2, fv * 0.42, f"{dv/fv:.1f}×", ha="center", va="center", fontsize=7.0, color="#FFFFFF", fontweight="bold")
        else:
            ax2.text(xi + w / 2, 4.3, "1×", ha="center", va="center", fontsize=7.0, color="#FFFFFF", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=7.3)
    clean_ax(ax2)

    save_pub_fig(fig, "fig1_schematic")


# ---------------------------------------------------------------------------
# Figure 2: Model I (M=1, T=6.53 ps, N_st=22 vs 512x128 2D FFT Ref; 300 K n0=0..8, N_st=34)
# ---------------------------------------------------------------------------
def make_fig2():
    print("Rendering fig2_m1_accuracy_energy...")
    d_conv = np.load(R2_DIR / "convergence_audit_curves.npz")
    d_n22 = np.load(R2_DIR / "model1_converged_n22_curves.npz")
    d_p0 = np.load(R3_DIR / "round3_p0_audit_curves.npz")
    with open(R2_DIR / "local_adb_and_n22_check.json", "r", encoding="utf-8") as f:
        m_n22 = json.load(f)
    E = d_n22["energies_ev"] * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.40), dpi=320)
    plt.subplots_adjust(wspace=0.27, hspace=0.34)

    ax = axes[0, 0]
    ax.plot(E, d_conv["p_rigid_18k"], "--", color="#94A3B8", lw=1.2, label="Rigid 1D (frozen lattice)")
    ax.plot(E, d_n22["p2d_ref"], "-", color=C_TEXT, lw=1.95, label="2D FFT Grid Ref")
    ax.plot(E, d_n22["pgh22"], ":", color=C_RED, lw=1.85,
            label=f"GH Pre-diag (RMS {m_n22['GH_N22']['tot_rms']:.1e})")
    ax.plot(E, d_n22["pqvc22"], "-.", color=C_MAIN, lw=1.35,
            label=f"QVC Sparse (RMS {m_n22['QVC_N22']['tot_rms']:.1e})")
    ax.plot(E, d_n22["plvc22"], "--", color=C_ORANGE, lw=1.2,
            label=f"LVC Sparse (RMS {m_n22['LVC_N22']['tot_rms']:.1e})")
    ax.axvline(20.0, color=C_PURPLE, ls=":", lw=0.95, alpha=0.8)
    ax.set_xlim(10, 180)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel(r"Dissociation prob. $P_{\mathrm{diss}}$")
    ax.set_title("(a)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=6.6)
    clean_ax(ax)

    ax = axes[0, 1]
    cols = [C_MAIN, C_RED, C_TEAL, C_PURPLE]
    for k in range(4):
        ax.plot(E, d_n22["p_diss_adb_gh22"][k], "-", color=cols[k], lw=1.35, label=rf"$P^{{\mathrm{{diss,adb}}}}_{{0\to {k}}}$")
    ax.plot(E, d_n22["p_scat_gh22"][1], "--", color=C_RED, lw=1.25, label=r"$P^{\mathrm{scat}}_{0\to 1}$ (inelastic)")
    ax.axvline(20.0, color=C_PURPLE, ls=":", lw=0.95, alpha=0.8)
    ax.set_xlim(10, 180)
    ax.set_ylim(-0.02, 0.90)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel("Channel-resolved prob.")
    ax.set_title("(b)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(ncol=2, loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=6.8)
    clean_ax(ax)

    ax = axes[1, 0]
    mask_d = d_n22["pgh22"] > 0.015
    p_scat_tot = np.sum(d_n22["p_scat_gh22"], axis=0)
    mask_s = p_scat_tot > 0.025
    ax.plot(E[mask_d], d_n22["dE_diss_bare_2d"][mask_d], "-", color=C_TEXT, lw=1.85, label=r"Bare $\langle\Delta E_{\mathrm{ph}}^{\mathrm{diss}}\rangle$ (2D Ref)")
    ax.plot(E[mask_d], d_n22["dE_diss_bare_gh22"][mask_d], ":", color=C_RED, lw=1.75, label=r"Bare $\langle\Delta E_{\mathrm{ph}}^{\mathrm{diss}}\rangle$ (GH)")
    ax.plot(E[mask_d], d_n22["dE_diss_adb_gh22"][mask_d], "-.", color=C_TEAL, lw=1.45, label=r"Local-adiabatic $\langle\Delta E_{\mathrm{vib}}^{\mathrm{diss}}\rangle$")
    ax.plot(E[mask_s], d_n22["dE_scat_gh22"][mask_s], "--", color=C_MAIN, lw=1.30, label=r"Asymptotic $\langle\Delta E_{\mathrm{ph}}^{\mathrm{scat}}\rangle$")
    ax.axvline(20.0, color=C_PURPLE, ls=":", lw=0.95, alpha=0.8)
    ax.set_xlim(10, 180)
    ax.set_ylim(-4, 112)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel("Mean phonon transfer (meV)")
    ax.set_title("(c)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=6.7)
    clean_ax(ax)

    ax = axes[1, 1]
    ax.plot(E, d_conv["p_diss_n0_0"], "-", color=C_MAIN, lw=1.50, label=r"$T_s=0$ K ($n_0=0$)")
    ax.plot(E, d_p0["p300_ref_n34_n0_8"], "-", color=C_RED, lw=1.70, label=r"$T_s=300$ K ($n_0=0\mathrm{-}8$, 99.9%)")
    ax.plot(E, d_conv["p_rigid_18k"], "--", color="#94A3B8", lw=1.15, label="Rigid 1D baseline")
    ax.fill_between(E, np.minimum(d_conv["p_diss_n0_0"], d_p0["p300_ref_n34_n0_8"]),
                    np.maximum(d_conv["p_diss_n0_0"], d_p0["p300_ref_n34_n0_8"]),
                    color=C_ORANGE, alpha=0.13)
    ax.set_xlim(10, 130)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel(r"Dissociation prob. $P_{\mathrm{diss}}$")
    ax.set_title("(d)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=7.0)
    clean_ax(ax)

    save_pub_fig(fig, "fig2_m1_accuracy_energy")


# ---------------------------------------------------------------------------
# Figure 3: Strong Polaron Displacement (Convergence + Exact Displaced/Squeezed Overlaps)
# ---------------------------------------------------------------------------
def make_fig3():
    print("Rendering fig3_polaron_midpoint...")
    d = np.load(R2_DIR / "convergence_audit_curves.npz")
    with open(R3_DIR / "round3_p1_benchmarks_summary.json", "r", encoding="utf-8") as f:
        ov = json.load(f)["midpoint_local_overlaps"]["curves_for_fig3"]
    n_sw = d["pol_n_st"]
    eb = d["pol_err_bare"]
    em = d["pol_err_mid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.98), dpi=320)
    plt.subplots_adjust(wspace=0.28)

    ax1.semilogy(n_sw, eb, "o-", color=C_ORANGE, lw=1.65, ms=4.5, label=r"Bare $Q=0$ basis ($S=9.15$)")
    ax1.semilogy(n_sw, em, "s-", color=C_MAIN, lw=1.75, ms=4.5, label=r"Static midpoint ($S_{\mathrm{eff}}=2.29$)")
    ax1.axhline(1e-4, color="#64748B", ls="--", lw=0.85)
    ax1.annotate(f"{em[-1]:.1e} at $N_{{\\mathrm{{st}}}}=24$",
                 xy=(24, em[-1]), xytext=(14.5, 9e-4),
                 fontsize=7.3, color=C_DEEP,
                 bbox=dict(boxstyle="round,pad=0.18", fc=C_TINT, ec=C_MAIN, lw=0.75),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.16", color=C_MAIN, lw=1.0))
    ax1.set_xticks([6, 10, 14, 18, 20, 24])
    ax1.set_ylim(4e-5, 1.0)
    ax1.set_xlabel(r"Phonon basis size $N_{\mathrm{st}}$")
    ax1.set_ylabel(r"$\max_E |\Delta P_{\mathrm{diss}}(E)|$ vs 2D Ref")
    ax1.set_title("(a)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", fontsize=7.0)
    clean_ax(ax1)

    n_idx = np.array(ov["n_idx"])
    ax2.bar(n_idx - 0.18, ov["exact_ts_gs_bare"], width=0.36, color=C_ORANGE, alpha=0.75,
            label=r"Barrier $\chi_0(s=0.45)$ in bare basis")
    ax2.bar(n_idx + 0.18, ov["exact_ts_gs_mid"], width=0.36, color=C_MAIN, alpha=0.85,
            label=r"Barrier $\chi_0(s=0.45)$ in midpoint basis")
    ax2.plot(n_idx, ov["poiss_bare"], "--", color="#9A3412", lw=1.1, label=r"Ideal Poisson ($S=9.15$)")
    ax2.plot(n_idx, ov["poiss_mid"], ":", color=C_TEAL, lw=1.35, label=r"Ideal Poisson ($S_{\mathrm{eff}}=2.29$)")
    ax2.set_xlim(-0.8, 24.5)
    ax2.set_ylim(0, 0.295)
    ax2.set_xlabel(r"Basis quantum number $n$")
    ax2.set_ylabel(r"Local ground-state weight $|\langle n|\chi_0\rangle|^2$")
    ax2.set_title("(b)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=6.6)
    clean_ax(ax2)

    save_pub_fig(fig, "fig3_polaron_midpoint")


# ---------------------------------------------------------------------------
# Figure 4: Model II (M=2 + Duschinsky, T=3.66 ps): Curves + Fair Basis Comparison
# ---------------------------------------------------------------------------
def make_fig4():
    print("Rendering fig4_m2_multimode...")
    d = np.load(R2_DIR / "convergence_audit_curves.npz")
    with open(R2_DIR / "convergence_audit_summary.json", "r", encoding="utf-8") as f:
        m2 = json.load(f)["model2_convergence"]
    with open(R3_DIR / "round3_p1_benchmarks_summary.json", "r", encoding="utf-8") as f:
        m2_fair = json.load(f)["model2_fair_basis"]
    E = d["e2_ev"] * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.98), dpi=320)
    plt.subplots_adjust(wspace=0.28)

    ax1.plot(E, d["p3d_m2_fine"], "-", color=C_TEXT, lw=2.0, label="3D FFT Grid Ref ($36\\times 28$)")
    ax1.plot(E, d["p_hier_m2_n51"], ":", color=C_RED, lw=1.9,
             label=r"Hier. Fock QVC ($N_{\mathrm{st}}=51$)")
    ax1.plot(E, d["pm1_m2"], "--", color=C_ORANGE, lw=1.3,
             label=f"$M=1$ only (RMS {m2['m1_only']['rms']:.1e})")
    ax1.set_xlim(15, 180)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Incident energy $E_i$ (meV)")
    ax1.set_ylabel(r"Dissociation prob. $P_{\mathrm{diss}}$")
    ax1.set_title("(a)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=6.9)
    clean_ax(ax1)

    nd = [r["n_st"] for r in m2["direct"]]
    ed = [r["rms"] for r in m2["direct"]]
    nad = [r["n_st"] for r in m2_fair["aniso_direct"]]
    ead = [r["rms"] for r in m2_fair["aniso_direct"]]
    ns = [r["n_st"] for r in m2["simplex"]]
    es = [r["rms"] for r in m2["simplex"]]
    nh = [r["n_st"] for r in m2["hierarchical"]]
    eh = [r["rms"] for r in m2["hierarchical"]]
    w26 = [r for r in m2_fair["weight_sensitivity"] if r["label"] == "w2=2.6"][0]

    ax2.semilogy(nd, ed, "o--", color="#94A3B8", lw=1.3, ms=4.2, label="Direct (regular)")
    ax2.semilogy(nad, ead, "D--", color=C_PURPLE, lw=1.35, ms=4.2, label="Direct (anisotropic)")
    ax2.semilogy(ns, es, "^-", color=C_TEAL, lw=1.5, ms=4.5, label="Simplex Fock")
    ax2.semilogy(nh, eh, "s-", color=C_MAIN, lw=1.7, ms=4.5, label="Hier. Fock ($w_2=1.8$)")
    ax2.semilogy([w26["n_st"]], [w26["rms"]], "*", color=C_RED, ms=8.5, zorder=6, label="Hier. ($w_2=2.6$, $N_{\\mathrm{st}}=49$)")
    ax2.axhline(m2["m1_only"]["rms"], color=C_ORANGE, ls=":", lw=1.1, label="$M=1$ floor")
    ax2.set_ylim(1.3e-3, 1.4e-1)
    ax2.set_xlabel(r"Total phonon channels $N_{\mathrm{st}}$")
    ax2.set_ylabel(r"$\mathrm{RMS}|\Delta P_{\mathrm{diss}}|$ vs 3D Grid Ref")
    ax2.set_title("(b)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", fontsize=6.0, columnspacing=0.8)
    clean_ax(ax2)

    save_pub_fig(fig, "fig4_m2_multimode")


# ---------------------------------------------------------------------------
# Figure 5: Model III (M=3, 2x2): Diff curves, Fair Basis, Operator Memory, Wall-Clock Time
# ---------------------------------------------------------------------------
def make_fig5():
    print("Rendering fig5_m3_multimode_perf...")
    d_p0 = np.load(R3_DIR / "round3_p0_audit_curves.npz")
    d_r2 = np.load(R2_DIR / "model3_benchmark_curves.npz")
    with open(R3_DIR / "round3_p0_audit_summary.json", "r", encoding="utf-8") as f:
        p0 = json.load(f)
    with open(R3_DIR / "round3_p1_benchmarks_summary.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)

    E = d_p0["e3_ev"] * 1e3
    p_ref = d_p0["p3_ref_433"]
    p_m1 = d_r2["p_m1"]
    p_m2_conv = d_p0["p3_m2_conv"]
    p_h117 = d_p0["p3_hier_117"]
    p_h172 = d_p0["p3_hier_173"]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.45), dpi=320)
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    # (a) Reaction-probability difference Delta P_diss + inset of total P_diss
    ax = axes[0, 0]
    ax.axhline(0.0, color="#64748B", lw=0.8, ls="-")
    ax.plot(E, p_m1 - p_ref, "--", color=C_ORANGE, lw=1.2, label=r"$M=1$ only ($N_{\mathrm{st}}=15$)")
    ax.plot(E, p_m2_conv - p_ref, "-.", color=C_TEAL, lw=1.35, label=r"$M=2$ conv. ($N_{\mathrm{st}}=129$)")
    ax.plot(E, p_h117 - p_ref, ":", color=C_PURPLE, lw=1.45, label=r"$M=3$ Hier. ($N_{\mathrm{st}}=117$)")
    ax.plot(E, p_h172 - p_ref, "-", color=C_MAIN, lw=1.45, label=r"$M=3$ Hier. ($N_{\mathrm{st}}=172$)")
    ax.set_xlim(15, 180)
    ax.set_ylim(-0.056, 0.068)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel(r"$\Delta P_{\mathrm{diss}} = P - P_{\mathrm{Ref}}$")
    ax.set_title("(a)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=6.4)
    clean_ax(ax)

    ax_in = inset_axes(ax, width="40%", height="34%", loc="upper right", borderpad=0.35)
    ax_in.plot(E, p_ref, "-", color=C_TEXT, lw=1.25)
    ax_in.plot(E, p_h172, ":", color=C_RED, lw=1.2)
    ax_in.set_xlim(15, 180)
    ax_in.set_ylim(-0.03, 1.05)
    ax_in.set_xticks([30, 100, 170])
    ax_in.set_yticks([0, 0.5, 1.0])
    ax_in.tick_params(labelsize=6.3, pad=1.5)
    ax_in.set_ylabel(r"$P_{\mathrm{diss}}$", fontsize=6.8, labelpad=1)
    ax_in.set_xlabel("$E_i$ (meV)", fontsize=6.5, labelpad=1)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    # (b) Fair basis truncation & weight sensitivity vs N_st
    ax = axes[0, 1]
    fb = p1["model3_fair_basis"]
    d_reg = [r for r in fb["direct"] if not r["aniso"]]
    d_ani = [r for r in fb["direct"] if r["aniso"]]
    simp = fb["simplex"]
    hier = fb["hierarchical_default"]
    w_str = [r for r in fb["weight_sensitivity"] if "strong_2.0_3.0" in r["label"]]
    w_eng = [r for r in fb["weight_sensitivity"] if "pure_energy" in r["label"]][0]

    ax.semilogy([r["n_st"] for r in d_reg], [r["rms"] for r in d_reg], "o--", color="#94A3B8", lw=1.3, ms=4.2, label="Direct (regular)")
    ax.semilogy([r["n_st"] for r in d_ani], [r["rms"] for r in d_ani], "D--", color=C_PURPLE, lw=1.35, ms=4.2, label="Direct (anisotropic)")
    ax.semilogy([r["n_st"] for r in simp], [r["rms"] for r in simp], "^-", color=C_TEAL, lw=1.45, ms=4.4, label="Simplex Fock")
    ax.semilogy([r["n_st"] for r in hier], [r["rms"] for r in hier], "s-", color=C_MAIN, lw=1.7, ms=4.5, label="Hier. (1, 1.8, 2.5)")
    ax.semilogy([r["n_st"] for r in w_str], [r["rms"] for r in w_str], "*-", color=C_RED, lw=1.3, ms=7.2, label="Hier. (1, 2.0, 3.0)")
    ax.semilogy([w_eng["n_st"]], [w_eng["rms"]], "X", color=C_ORANGE, ms=6.5, label="Pure energy (1, 0.7, 0.55)")
    m2_floor = p0["model3_basis_and_mode3"]["m2_only_convergence"]["Neff=20"]["rms"]
    ax.axhline(m2_floor, color=C_ORANGE, ls=":", lw=1.1, label=r"$M=2$ floor ($2.5\times 10^{-3}$)")
    ax.set_ylim(2.4e-4, 2.2e-1)
    ax.set_xlabel(r"Total phonon channels $N_{\mathrm{st}}$")
    ax.set_ylabel(r"$\mathrm{RMS}|\Delta P_{\mathrm{diss}}|$ vs QVC Ref")
    ax.set_title("(b)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", fontsize=5.4, columnspacing=0.6, handlelength=1.6)
    clean_ax(ax)

    # (c) Operator Memory (separate panel, clean single log axis)
    ax = axes[1, 0]
    perf = p1["model3_performance_single_thread"]
    n_p = [r["n_st"] for r in perf]
    mem_u = [r["pd_U_ri"]["op_stored_kb"] / 1024.0 for r in perf]
    mem_pf = [r["pd_P_fused"]["op_stored_kb"] / 1024.0 for r in perf]
    mem_mf = [r["mf_stack"]["op_total_kb"] / 1024.0 for r in perf]
    mem_sc = [r["mf_stack"]["grid_scalar_kb"] / 1024.0 for r in perf]

    ax.semilogy(n_p, mem_pf, "^-", color=C_ORANGE, lw=1.55, ms=4.5, label=r"Dense pre-diag $\mathbf{P}_{1/2}$ ($16 N_s N_{\mathrm{st}}^2$)")
    ax.semilogy(n_p, mem_u, "o-", color=C_RED, lw=1.6, ms=4.5, label=r"Dense pre-diag $\mathbf{U}$ ($8 N_s N_{\mathrm{st}}^2$)")
    ax.semilogy(n_p, mem_mf, "s-", color=C_MAIN, lw=1.7, ms=4.5, label="Matrix-free (scalars + CSR stencils)")
    ax.semilogy(n_p, mem_sc, "--", color=C_TEAL, lw=1.15, label=r"Grid-dependent QVC scalars ($20$ KB)")
    ax.annotate(r"$2\,045\times$ / $4\,066\times$ lower",
                xy=(328, mem_mf[-1]), xytext=(145, 1.8),
                fontsize=7.1, color=C_DEEP,
                bbox=dict(boxstyle="round,pad=0.18", fc=C_TINT, ec=C_MAIN, lw=0.75),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16", color=C_MAIN, lw=1.0))
    ax.set_ylim(1.0e-2, 4.5e4)
    ax.set_xlabel(r"Total phonon channels $N_{\mathrm{st}}$")
    ax.set_ylabel("Operator storage (MB, log scale)")
    ax.set_title("(c)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=6.4)
    clean_ax(ax)

    # (d) Single-Threaded Wall-Clock Time (separate panel, clean linear axis with error bars)
    ax = axes[1, 1]
    t_u = [r["pd_U_ri"]["total_6k_est_s"] for r in perf]
    t_u_sd = [6.0 * r["pd_U_ri"]["prop_1k_std"] for r in perf]
    t_pf = [r["pd_P_fused"]["total_6k_est_s"] for r in perf]
    t_pf_sd = [6.0 * r["pd_P_fused"]["prop_1k_std"] for r in perf]
    t_mf = [r["mf_stack"]["total_6k_est_s"] for r in perf]
    t_mf_sd = [6.0 * r["mf_stack"]["prop_1k_std"] for r in perf]

    ax.errorbar(n_p, t_u, yerr=t_u_sd, fmt="o-", color=C_RED, lw=1.6, ms=4.5, capsize=2.5, label=r"Dense pre-diag ($\mathbf{U}_{\mathrm{ri}}$, real/imag)")
    ax.errorbar(n_p, t_pf, yerr=t_pf_sd, fmt="^-", color=C_ORANGE, lw=1.5, ms=4.5, capsize=2.5, label=r"Dense pre-diag ($\mathbf{P}_{1/2}$, $2\times$ mem)")
    ax.errorbar(n_p, t_mf, yerr=t_mf_sd, fmt="s-", color=C_MAIN, lw=1.7, ms=4.5, capsize=2.5, label="Matrix-free Taylor ($K=5$)")
    ax.annotate(r"$3.65\times$ vs $\mathbf{U}_{\mathrm{ri}}$" + "\n" + r"$1.58\times$ vs $\mathbf{P}_{1/2}$",
                xy=(328, t_mf[-1]), xytext=(105, 225),
                fontsize=7.0, color=C_DEEP,
                bbox=dict(boxstyle="round,pad=0.18", fc=C_TINT, ec=C_MAIN, lw=0.75),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16", color=C_MAIN, lw=1.0))
    ax.set_ylim(0, 440)
    ax.set_xlabel(r"Total phonon channels $N_{\mathrm{st}}$")
    ax.set_ylabel("Wall-clock time for 6,000 steps (s)")
    ax.set_title("(d)", fontsize=10.2, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=6.5)
    clean_ax(ax)

    save_pub_fig(fig, "fig5_m3_multimode_perf")


# ---------------------------------------------------------------------------
# Figure S1 (Supporting Information): Unitarity, Time Convergence & Thermal Truncation
# ---------------------------------------------------------------------------
def make_figS1():
    print("Rendering figS1_convergence_diagnostics...")
    d_p0 = np.load(R3_DIR / "round3_p0_audit_curves.npz")
    with open(R3_DIR / "round3_p0_audit_summary.json", "r", encoding="utf-8") as f:
        p0 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75), dpi=320)
    plt.subplots_adjust(wspace=0.34)

    # (a) Model I unitarity residual vs E_i
    ax = axes[0]
    E1 = d_p0["e1_ev"] * 1e3
    ax.semilogy(E1, np.maximum(d_p0["u1_9k"], 1e-7), color=C_ORANGE, lw=1.05, alpha=0.85, label="$T=3.27$ ps")
    ax.semilogy(E1, np.maximum(d_p0["u1_18k"], 1e-7), color=C_MAIN, lw=1.25, label="$T=6.53$ ps")
    ax.semilogy(E1, np.maximum(d_p0["u1_27k"], 1e-7), color=C_TEAL, lw=1.15, label="$T=9.80$ ps")
    ax.semilogy(E1, np.maximum(d_p0["u_rig_18k"], 1e-7), "--", color="#64748B", lw=0.95, label="Rigid 1D ($6.53$ ps)")
    for n in [1, 2, 3, 4, 5]:
        ax.axvline(20.0 * n, color=C_PURPLE, ls=":", lw=0.7, alpha=0.55)
    ax.set_xlim(10, 220)
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel("Incident energy $E_i$ (meV)", fontsize=8.6)
    ax.set_ylabel(r"$|P_{\mathrm{diss}}+P_{\mathrm{scat}}-1|$", fontsize=8.6)
    ax.set_title("(a)", fontsize=9.8, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=6.0)
    clean_ax(ax)

    # (b) Model II & III unitarity residuals
    ax = axes[1]
    E2 = d_p0["e2_ev"] * 1e3
    ax.semilogy(E2, np.maximum(d_p0["u2_8400"], 1e-7), color=C_MAIN, lw=1.15, label="M2 ($3.66$ ps)")
    ax.semilogy(E2, np.maximum(d_p0["u2_12600"], 1e-7), "--", color=C_TEAL, lw=1.1, label="M2 ($5.49$ ps)")
    ax.semilogy(E2, np.maximum(d_p0["u3_2p61"], 1e-7), color=C_ORANGE, lw=1.1, alpha=0.85, label="M3 ($2.61$ ps)")
    ax.semilogy(E2, np.maximum(d_p0["u3_5p22"], 1e-7), ":", color=C_RED, lw=1.25, label="M3 ($5.22$ ps)")
    ax.set_xlim(15, 210)
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel("Incident energy $E_i$ (meV)", fontsize=8.6)
    ax.set_ylabel(r"$|P_{\mathrm{diss}}+P_{\mathrm{scat}}-1|$", fontsize=8.6)
    ax.set_title("(b)", fontsize=9.8, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=6.0)
    clean_ax(ax)

    # (c) Finite-temperature 300 K thermal-state truncation vs basis truncation
    ax = axes[2]
    tt = p0["model1_finite_temp_complete"]["thermal_truncation_at_N34"]
    n0m = [3, 4, 5, 6, 7]
    r_ren = [tt[f"n0_0_to_{k}"]["renorm_vs_n0_8_rms"] for k in n0m]
    r_raw = [tt[f"n0_0_to_{k}"]["unrenorm_vs_n0_8_rms"] for k in n0m]
    ax.semilogy(n0m, r_raw, "o--", color=C_ORANGE, lw=1.4, ms=4.5, label="Unrenorm. thermal sum")
    ax.semilogy(n0m, r_ren, "s-", color=C_MAIN, lw=1.6, ms=4.5, label="Renorm. thermal sum")
    bt = p0["model1_finite_temp_complete"]["basis_truncation_vs_N34"]
    ax.axhline(bt["N_st=22"]["boltzmann_n0_0_to_8"]["rms"], color=C_TEAL, ls=":", lw=1.1, label=r"Basis $N_{\mathrm{st}}=22$ vs $34$")
    ax.axhline(bt["N_st=26"]["boltzmann_n0_0_to_8"]["rms"], color=C_PURPLE, ls="-.", lw=1.1, label=r"Basis $N_{\mathrm{st}}=26$ vs $34$")
    ax.set_xticks(n0m)
    ax.set_ylim(2e-5, 1e-1)
    ax.set_xlabel(r"Thermal cutoff $n_{0,\max}$", fontsize=8.6)
    ax.set_ylabel(r"$\mathrm{RMS}|\Delta P_{\mathrm{diss}}(300\,\mathrm{K})|$", fontsize=8.6)
    ax.set_title("(c)", fontsize=9.8, fontweight="bold", color=C_TEXT, loc="left", pad=4)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", fontsize=5.8)
    clean_ax(ax)

    save_pub_fig(fig, "figS1_convergence_diagnostics")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_figS1()
    print("[DONE] All 6 Round 3 figures generated.")
