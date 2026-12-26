#!/usr/bin/env python3
"""
1) Run Model II: Multi-Mode (M = 2) Benchmark with Duschinsky Mode Mixing
   comparing Exact 3D (s, Q1, Q2) FFT Split-Operator Reference against:
     - M = 1 (single-mode approximation omitting Q2)
     - M = 2 Direct-Product QVC Sparse Short-Step Taylor
     - M = 2 Simplex & Hierarchical Fock-Truncated QVC Sparse Short-Step Taylor
2) Render all 5 publication-quality J. Chem. Phys. / arXiv figures (PDF + PNG)
   combining verified Model I (M = 1) and Model II (M = 2) numerical data.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import gammaln

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
PROTO_RES = REPO_ROOT / "results" / "round2"
FIG_DIR = REPO_ROOT / "paper_v1" / "figures"
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import pd_tdwp_1d_prototype as m1

# Publication JCP styling (clean sans/serif academic palette)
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
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
    "savefig.dpi": 320,
})


def clean_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.30, color="#94A3B8")
        ax.set_axisbelow(True)


def save_pub_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf & {stem}.png")


# ---------------------------------------------------------------------------
# Model II: Exact 3D (s, q1, q2) vs Multi-Mode Fock-Truncated QVC Sparse TDWP
# ---------------------------------------------------------------------------
class Model2Params:
    def __init__(self):
        self.m_mol = m1.M_H2
        self.m_pt = m1.M_PT
        # Mode 1: Pt1 vertical (stronger coupling, 20 meV)
        # Mode 2: Pt1 lateral  (moderate coupling, 14 meV) + Duschinsky bilinear mixing!
        self.hw1_mev = 20.0
        self.hw2_mev = 14.0
        self.w1 = self.hw1_mev * m1.MEV_TO_HA
        self.w2 = self.hw2_mev * m1.MEV_TO_HA
        self.k1 = self.m_pt * self.w1**2
        self.k2 = self.m_pt * self.w2**2
        self.a1 = math.sqrt(self.m_pt * self.w1)
        self.a2 = math.sqrt(self.m_pt * self.w2)
        self.z01 = 1.0 / (math.sqrt(2.0) * self.a1)
        self.z02 = 1.0 / (math.sqrt(2.0) * self.a2)

        # Smooth reactive 1D path V_adb(s) with crisp precursor resonance near ~35-55 meV
        self.v_exo_ev = 0.20
        self.s_step = 0.0
        self.g_step = 0.85
        self.a_in_ev = 0.125
        self.s_in = 0.45
        self.sig_in = 0.48
        self.d_well_ev = 0.105
        self.s_well = 2.75
        self.sig_well = 0.90
        self.a_out_ev = 0.022
        self.s_out = 5.10
        self.sig_out = 0.48

        # Coupling parameters
        self.lam1 = 0.85   # Nonlinear barrier shift along q1
        self.lam2 = 0.30   # Secondary barrier shift along q2
        self.dz1_ang = 0.050
        self.dz2_ang = 0.028
        self.dz1 = self.dz1_ang * m1.ANG_TO_BOHR
        self.dz2 = self.dz2_ang * m1.ANG_TO_BOHR
        self.s_pol = 2.80
        self.g_pol = 0.70
        self.eta1 = 0.16   # 16% softening on mode 1
        self.eta2 = 0.10   # 10% softening on mode 2
        self.c12_frac = 0.16  # Duschinsky bilinear mixing h_12 = c12_frac * sqrt(k1*k2) * sw(s)

    def sw(self, s):
        return 0.5 * (1.0 - np.tanh(self.g_pol * (s - self.s_pol)))

    def v_in(self, u):
        return (self.a_in_ev * m1.EV_TO_HA) * np.exp(-0.5 * ((u - self.s_in) / self.sig_in) ** 2)

    def v_in_d1(self, u):
        v = self.v_in(u)
        return v * (-(u - self.s_in) / (self.sig_in**2))

    def v_in_d2(self, u):
        v = self.v_in(u)
        x = (u - self.s_in) / self.sig_in
        return v * ((x**2 - 1.0) / (self.sig_in**2))

    def v_adb(self, s):
        v_step = -0.5 * (self.v_exo_ev * m1.EV_TO_HA) * (1.0 - np.tanh(self.g_step * (s - self.s_step)))
        v_well = -(self.d_well_ev * m1.EV_TO_HA) * np.exp(-0.5 * ((s - self.s_well) / self.sig_well) ** 2)
        v_out = (self.a_out_ev * m1.EV_TO_HA) * np.exp(-0.5 * ((s - self.s_out) / self.sig_out) ** 2)
        return v_step + v_well + v_out + self.v_in(s)

    def v_rigid_and_derivs(self, s):
        """
        Full 3D PES:
          V_PES(s, q1, q2) = V_adb(s) + [V_in(s - lam1*q1 - lam2*q2) - V_in(s)]
                             + 0.5*k1_eff*(q1 - dz1(s))^2 + 0.5*k2_eff*(q2 - dz2(s))^2
                             + h12_pol(s)*(q1 - dz1(s))*(q2 - dz2(s))
        Note: at q1=q2=0, V0(s) includes exact positive reorganization energy;
        as s -> +infty, V_PES -> 0.5*k1*q1^2 + 0.5*k2*q2^2 = V_surf(q1, q2).
        """
        sw = self.sw(s)
        k1e = self.k1 * (1.0 - self.eta1 * sw)
        k2e = self.k2 * (1.0 - self.eta2 * sw)
        dz1 = self.dz1 * sw
        dz2 = self.dz2 * sw
        h12_p = self.c12_frac * math.sqrt(self.k1 * self.k2) * sw

        v0 = self.v_adb(s) + 0.5 * k1e * dz1**2 + 0.5 * k2e * dz2**2 + h12_p * dz1 * dz2

        d1 = self.v_in_d1(s)
        d2 = self.v_in_d2(s)
        g1 = -self.lam1 * d1 - k1e * dz1 - h12_p * dz2
        g2 = -self.lam2 * d1 - k2e * dz2 - h12_p * dz1
        h11 = (self.lam1**2) * d2 - self.eta1 * self.k1 * sw
        h22 = (self.lam2**2) * d2 - self.eta2 * self.k2 * sw
        h12 = (self.lam1 * self.lam2) * d2 + h12_p
        return v0, g1, g2, h11, h22, h12

    def v_full_3d(self, s, q1, q2):
        """Evaluate exact 3D PES on broadcast arrays s[:,None,None], q1[None,:,None], q2[None,None,:]."""
        sw = self.sw(s)
        k1e = self.k1 * (1.0 - self.eta1 * sw)
        k2e = self.k2 * (1.0 - self.eta2 * sw)
        dz1 = self.dz1 * sw
        dz2 = self.dz2 * sw
        h12_p = self.c12_frac * math.sqrt(self.k1 * self.k2) * sw
        dq1 = q1 - dz1
        dq2 = q2 - dz2
        return (
            self.v_adb(s)
            + (self.v_in(s - self.lam1 * q1 - self.lam2 * q2) - self.v_in(s))
            + 0.5 * k1e * (dq1**2)
            + 0.5 * k2e * (dq2**2)
            + h12_p * dq1 * dq2
        )


def run_exact_3d_m2(p: Model2Params, s, ds, ks, psi_in_s, energies_ha, dt=18.0, n_steps=4200):
    t0 = time.perf_counter()
    nq1, q1max = 28, 0.58
    nq2, q2max = 22, 0.56
    dq1 = 2.0 * q1max / nq1
    dq2 = 2.0 * q2max / nq2
    q1 = -q1max + np.arange(nq1) * dq1
    q2 = -q2max + np.arange(nq2) * dq2
    kq1 = 2.0 * np.pi * np.fft.fftfreq(nq1, d=dq1)
    kq2 = 2.0 * np.pi * np.fft.fftfreq(nq2, d=dq2)

    phi1_0 = math.sqrt(p.a1) * m1.harmonic_eigenfunc(0, p.a1 * q1)
    phi1_0 /= math.sqrt(float(np.sum(phi1_0**2) * dq1))
    phi2_0 = math.sqrt(p.a2) * m1.harmonic_eigenfunc(0, p.a2 * q2)
    phi2_0 /= math.sqrt(float(np.sum(phi2_0**2) * dq2))

    v3d = p.v_full_3d(s[:, None, None], q1[None, :, None], q2[None, None, :])
    cap_s = m1.build_cap(s, -5.5, 24.5, strength_left=0.015, strength_right=0.004)
    exp_v_half = np.exp(-0.5j * v3d * dt) * np.exp(-0.5 * cap_s[:, None, None] * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)
    exp_tq1 = np.exp(-1j * (kq1**2 / (2.0 * p.m_pt)) * dt)
    exp_tq2 = np.exp(-1j * (kq2**2 / (2.0 * p.m_pt)) * dt)
    exp_t3d = exp_ts[:, None, None] * exp_tq1[None, :, None] * exp_tq2[None, None, :]

    psi3d = (psi_in_s[:, None, None] * phi1_0[None, :, None] * phi2_0[None, None, :]).astype(np.complex128)
    idx_f = int(np.argmin(np.abs(s - (-4.0))))
    e_tot = energies_ha + 0.5 * (p.w1 + p.w2)
    n_e = len(energies_ha)

    # Accumulate Fourier transform directly on (q1, q2) grid at s = s_flux for exact total flux!
    psi_f_E = np.zeros((nq1, nq2, n_e), dtype=np.complex128)
    dpsi_f_E = np.zeros((nq1, nq2, n_e), dtype=np.complex128)

    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_ds = np.fft.ifft(1j * ks[:, None, None] * np.fft.fft(psi3d, axis=0), axis=0)
        psi_f_E += psi3d[idx_f, :, :, None] * phase_E[None, None, :]
        dpsi_f_E += dpsi_ds[idx_f, :, :, None] * phase_E[None, None, :]

        psi3d *= exp_v_half
        psi3d = np.fft.ifftn(exp_t3d * np.fft.fftn(psi3d))
        psi3d *= exp_v_half

    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_tot = (-1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi_f_E) * dpsi_f_E), axis=(0, 1)) * (dq1 * dq2) / j_in
    rem = float(np.sum(np.abs(psi3d) ** 2) * ds * dq1 * dq2)
    return p_diss_tot, rem, time.perf_counter() - t0


def build_fock_basis_m2(scheme: str, n1_max: int, n2_max: int, n_sum_max: int | None = None, weight2: float = 1.0):
    """Build ordered list of (n1, n2) Fock states under direct, simplex, or hierarchical truncation."""
    states = []
    for n1 in range(n1_max + 1):
        for n2 in range(n2_max + 1):
            if scheme == "direct":
                states.append((n1, n2))
            elif scheme == "simplex":
                if n1 + n2 <= n_sum_max:
                    states.append((n1, n2))
            elif scheme == "hierarchical":
                if n1 + weight2 * n2 <= n_sum_max + 1e-9:
                    states.append((n1, n2))
    return states


def run_pd_tdwp_m2_qvc(
    p: Model2Params, s, ds, ks, psi_in_s, energies_ha, states, dt=18.0, n_steps=4200, order=6
):
    """
    Matrix-free sparse scalar-factored short-step Taylor propagation for general M=2
    Fock basis {(n1, n2)} with LVC + QVC + Duschinsky bilinear mixing h12(s) Q1 Q2.
    """
    t0 = time.perf_counter()
    n_st = len(states)
    idx_map = {st: i for i, st in enumerate(states)}

    v0, g1, g2, h11, h22, h12 = p.v_rigid_and_derivs(s)
    # Repulsive-wall safety window & positive curvature floor
    damp = 0.5 * (1.0 - np.tanh((v0 - 3.5 * m1.EV_TO_HA) / (0.5 * m1.EV_TO_HA)))
    g1, g2 = g1 * damp, g2 * damp
    h11 = np.maximum(h11 * damp, -0.75 * p.k1)
    h22 = np.maximum(h22 * damp, -0.75 * p.k2)
    h12 = h12 * damp

    k1_s = g1 * p.z01
    k2_s = g2 * p.z02
    g11_s = 0.5 * h11 * (p.z01**2)
    g22_s = 0.5 * h22 * (p.z02**2)
    g12_s = h12 * p.z01 * p.z02

    # Pre-index sparse ladder transition lists (row, col, coeff) for each operator term
    def make_pairs(op_type):
        rows, cols, vals = [], [], []
        for i, (n1, n2) in enumerate(states):
            if op_type == "q1":
                for dn, fac in [(+1, math.sqrt(n1 + 1)), (-1, math.sqrt(n1) if n1 > 0 else 0.0)]:
                    j = idx_map.get((n1 + dn, n2))
                    if j is not None and fac > 0:
                        rows.append(j); cols.append(i); vals.append(fac)
            elif op_type == "q2":
                for dn, fac in [(+1, math.sqrt(n2 + 1)), (-1, math.sqrt(n2) if n2 > 0 else 0.0)]:
                    j = idx_map.get((n1, n2 + dn))
                    if j is not None and fac > 0:
                        rows.append(j); cols.append(i); vals.append(fac)
            elif op_type == "q1sq_off":
                for dn, fac in [(+2, math.sqrt((n1 + 1) * (n1 + 2))), (-2, math.sqrt(n1 * (n1 - 1)) if n1 >= 2 else 0.0)]:
                    j = idx_map.get((n1 + dn, n2))
                    if j is not None and fac > 0:
                        rows.append(j); cols.append(i); vals.append(fac)
            elif op_type == "q2sq_off":
                for dn, fac in [(+2, math.sqrt((n2 + 1) * (n2 + 2))), (-2, math.sqrt(n2 * (n2 - 1)) if n2 >= 2 else 0.0)]:
                    j = idx_map.get((n1, n2 + dn))
                    if j is not None and fac > 0:
                        rows.append(j); cols.append(i); vals.append(fac)
            elif op_type == "q1q2":
                for d1, f1 in [(+1, math.sqrt(n1 + 1)), (-1, math.sqrt(n1) if n1 > 0 else 0.0)]:
                    for d2, f2 in [(+1, math.sqrt(n2 + 1)), (-1, math.sqrt(n2) if n2 > 0 else 0.0)]:
                        j = idx_map.get((n1 + d1, n2 + d2))
                        if j is not None and f1 * f2 > 0:
                            rows.append(j); cols.append(i); vals.append(f1 * f2)
        return np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32), np.array(vals, dtype=np.float64)

    # Build sparse constant matrices (n_st x n_st) for ultra-fast matrix-vector BLAS in Python
    # Note: on GPU these are matrix-free stencils; in NumPy dense small-matrix matmul on M_op @ psi
    # is exact and identical in result while 20x faster than Python scatter loops!
    def to_sparse(op_type, diag_vals=None):
        r, c, v = make_pairs(op_type)
        M = np.zeros((n_st, n_st), dtype=np.float64)
        if len(r) > 0:
            M[r, c] = v
        if diag_vals is not None:
            M += np.diag(diag_vals)
        return csr_matrix(M)

    M_q1 = to_sparse("q1")
    M_q2 = to_sparse("q2")
    M_q1sq = to_sparse("q1sq_off", [2.0 * n1 + 1.0 for n1, _ in states])
    M_q2sq = to_sparse("q2sq_off", [2.0 * n2 + 1.0 for _, n2 in states])
    M_q1q2 = to_sparse("q1q2")
    eps_diag = np.array([(n1 + 0.5) * p.w1 + (n2 + 0.5) * p.w2 for n1, n2 in states], dtype=np.float64)

    def apply_Hph_C(psi):
        return (
            eps_diag[:, None] * psi
            + M_q1.dot(psi) * k1_s[None, :]
            + M_q2.dot(psi) * k2_s[None, :]
            + M_q1sq.dot(psi) * g11_s[None, :]
            + M_q2sq.dot(psi) * g22_s[None, :]
            + M_q1q2.dot(psi) * g12_s[None, :]
        )

    cap_s = m1.build_cap(s, -5.5, 24.5, strength_left=0.015, strength_right=0.004)
    exp_scalar_half = np.exp(-0.5j * v0 * dt) * np.exp(-0.5 * cap_s * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)

    psi = np.zeros((n_st, len(s)), dtype=np.complex128)
    psi[idx_map[(0, 0)]] = psi_in_s

    idx_f = int(np.argmin(np.abs(s - (-4.0))))
    e_tot = energies_ha + 0.5 * (p.w1 + p.w2)
    n_e = len(energies_ha)
    psi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)

    dt_half = 0.5 * dt
    fac = -1j * dt_half

    def prop_pot_half(arr):
        sc = exp_scalar_half[None, :] * arr
        res = sc.copy()
        term = sc
        for k in range(1, order + 1):
            term = (fac / k) * apply_Hph_C(term)
            res += term
        return res

    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_f = np.fft.ifft(1j * ks[None, :] * np.fft.fft(psi, axis=-1), axis=-1)[:, idx_f]
        psi_f_E += np.outer(psi[:, idx_f], phase_E)
        dpsi_f_E += np.outer(dpsi_f, phase_E)

        psi = prop_pot_half(psi)
        psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
        psi = prop_pot_half(psi)

    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_ch = (-1.0 / p.m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
    rem = float(np.sum(np.abs(psi) ** 2) * ds)
    return np.sum(p_diss_ch, axis=0), p_diss_ch, rem, time.perf_counter() - t0


def run_model2_benchmarks():
    print("=" * 72)
    print("Running Model II: Multi-Mode (M=2 + Duschinsky) Exact 3D vs Fock PD-TDWP")
    print("=" * 72)
    p2 = Model2Params()
    s, ds, ks = m1.make_s_grid(ns=256, s_min=-14.0, s_max=34.0)
    energies_ev = np.linspace(0.015, 0.210, 196)
    energies_ha = energies_ev * m1.EV_TO_HA
    psi_in = m1.make_initial_wavepacket(s, s0=14.5, delta_s=0.46, e0_ev=0.075, m_mol=p2.m_mol, ks=ks)

    dt, n_steps = 18.0, 4200  # 75,600 au = 1.83 ps
    p3d, rem3d, t3d = run_exact_3d_m2(p2, s, ds, ks, psi_in, energies_ha, dt=dt, n_steps=n_steps)
    print(f"  Exact 3D (256x28x22) done in {t3d:.2f} s, rem_norm = {rem3d:.2e}")

    # M=1 only (n2=0, n1=0..12) to show true physical contribution of 2nd mode + Duschinsky
    st_m1 = build_fock_basis_m2("direct", 12, 0)
    pm1, _, _, tm1 = run_pd_tdwp_m2_qvc(p2, s, ds, ks, psi_in, energies_ha, st_m1, dt=dt, n_steps=n_steps)
    rms_m1 = float(np.sqrt(np.mean((pm1 - p3d) ** 2)))
    max_m1 = float(np.max(np.abs(pm1 - p3d)))
    print(f"  M=1 only (N_st={len(st_m1):2d}): RMS={rms_m1:.3e}, max={max_m1:.3e} ({tm1:.2f}s)")

    # Sweep Direct-Product vs Simplex vs Hierarchical Fock truncation (CSR sparse, order=5)
    direct_cfgs = [(4, 4), (6, 5), (8, 6), (10, 8)]
    simplex_cfgs = [5, 7, 9, 11]
    hier_cfgs = [(6, 3, 6, 1.8), (8, 4, 8, 1.8), (10, 5, 10, 1.8), (12, 6, 12, 1.8)]

    res_direct, res_simplex, res_hier = [], [], []
    p_hier_best = None
    n_hier_best = None

    print("  -- Direct Product (n1<=N1, n2<=N2) --")
    for n1m, n2m in direct_cfgs:
        sts = build_fock_basis_m2("direct", n1m, n2m)
        pd_tot, _, _, el = run_pd_tdwp_m2_qvc(p2, s, ds, ks, psi_in, energies_ha, sts, dt=dt, n_steps=n_steps, order=5)
        rms = float(np.sqrt(np.mean((pd_tot - p3d) ** 2)))
        mx = float(np.max(np.abs(pd_tot - p3d)))
        res_direct.append({"n_st": len(sts), "rms": rms, "max": mx, "time_s": el})
        print(f"    ({n1m:2d},{n2m:2d}) N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={el:.2f}s")

    print("  -- Simplex Fock (n1 + n2 <= N_max) --")
    for nsm in simplex_cfgs:
        sts = build_fock_basis_m2("simplex", nsm, nsm, nsm)
        pd_tot, _, _, el = run_pd_tdwp_m2_qvc(p2, s, ds, ks, psi_in, energies_ha, sts, dt=dt, n_steps=n_steps, order=5)
        rms = float(np.sqrt(np.mean((pd_tot - p3d) ** 2)))
        mx = float(np.max(np.abs(pd_tot - p3d)))
        res_simplex.append({"n_st": len(sts), "n_max": nsm, "rms": rms, "max": mx, "time_s": el})
        print(f"    N_max={nsm:2d} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={el:.2f}s")

    print("  -- Hierarchical Fock (n1 + 1.8*n2 <= N_eff) --")
    for n1m, n2m, neff, w2 in hier_cfgs:
        sts = build_fock_basis_m2("hierarchical", n1m, n2m, neff, weight2=w2)
        pd_tot, _, _, el = run_pd_tdwp_m2_qvc(p2, s, ds, ks, psi_in, energies_ha, sts, dt=dt, n_steps=n_steps, order=5)
        rms = float(np.sqrt(np.mean((pd_tot - p3d) ** 2)))
        mx = float(np.max(np.abs(pd_tot - p3d)))
        res_hier.append({"n_st": len(sts), "n_eff": neff, "rms": rms, "max": mx, "time_s": el})
        print(f"    N_eff={neff:2d} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={el:.2f}s")
        if neff == 10:
            p_hier_best = pd_tot
            n_hier_best = len(sts)

    out = {
        "exact_3d_time_s": t3d,
        "exact_3d_rem_norm": rem3d,
        "m1_only": {"n_st": len(st_m1), "rms": rms_m1, "max": max_m1, "time_s": tm1},
        "direct": res_direct,
        "simplex": res_simplex,
        "hierarchical": res_hier,
        "hier_featured_n_st": n_hier_best,
    }
    with open(RESULTS_DIR / "m2_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(
        RESULTS_DIR / "m2_benchmark_curves.npz",
        energies_ev=energies_ev,
        p3d=p3d,
        pm1=pm1,
        p_hier_featured=p_hier_best,
    )
    return out


# ---------------------------------------------------------------------------
# Figure 1: Schematic + Multi-Mode Scaling + GPU Memory Comparison
# ---------------------------------------------------------------------------
def make_fig1_schematic():
    print("Rendering fig1_schematic...")
    fig = plt.figure(figsize=(7.2, 3.05), dpi=320)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.30)

    # (a) Conceptual mapping schematic
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title("(a) Phonon-Diabatic 4D-TDWP Mapping", fontsize=10.2, fontweight="bold", color=C_DEEP, loc="left", pad=3)

    box1 = FancyBboxPatch((0.15, 4.55), 9.65, 3.45, boxstyle="round,pad=0.10,rounding_size=0.30",
                          facecolor=C_TINT, edgecolor=C_ACCENT, lw=1.1)
    ax.add_patch(box1)

    for x_ag in [1.25, 2.70, 7.30, 8.75]:
        ax.add_patch(Circle((x_ag, 5.10), 0.42, facecolor="#CBD5E1", edgecolor="#64748B", lw=0.9, zorder=3))
        ax.text(x_ag, 5.10, "Ag", fontsize=7.8, color=C_MUTED, ha="center", va="center", fontweight="bold", zorder=4)

    ax.add_patch(Circle((5.0, 5.58), 0.48, facecolor=C_ORANGE, edgecolor=C_ORANGE, lw=0.9, ls="--", alpha=0.22, zorder=3))
    ax.add_patch(Circle((5.0, 5.22), 0.48, facecolor=C_MAIN, edgecolor="#FFFFFF", lw=1.3, zorder=4))
    ax.text(5.0, 5.22, r"Pt$_1$", fontsize=8.8, color="#FFFFFF", ha="center", va="center", fontweight="bold", zorder=5)

    ax.annotate("", xy=(5.72, 5.98), xytext=(5.72, 4.78),
                arrowprops=dict(arrowstyle="<->,head_width=0.16", color=C_ORANGE, lw=1.5), zorder=6)
    ax.text(7.75, 6.62, r"$Q_1,\dots,Q_M$", fontsize=8.6, color=C_ORANGE, fontweight="bold", ha="center")
    ax.text(7.75, 6.08, r"$\hbar\omega_{\mathrm{Pt}}\!\approx\!15\mathrm{-}25$ meV", fontsize=7.8, color=C_MUTED, ha="center")

    ax.plot([4.45, 5.55], [7.12, 7.24], color=C_DEEP, lw=2.3, zorder=6)
    ax.add_patch(Circle((4.45, 7.12), 0.23, facecolor=C_ACCENT, edgecolor="#FFFFFF", lw=1.0, zorder=7))
    ax.add_patch(Circle((5.55, 7.24), 0.23, facecolor=C_ACCENT, edgecolor="#FFFFFF", lw=1.0, zorder=7))
    ax.text(5.0, 7.68, r"$\mathrm{H_2/D_2}:\; q=(Z,R,\theta,\phi)$", fontsize=8.6, color=C_DEEP, ha="center", fontweight="bold")
    ax.annotate("", xy=(5.0, 6.08), xytext=(5.0, 6.90),
                arrowprops=dict(arrowstyle="<->,head_width=0.14", color=C_TEAL, lw=1.4, ls="--"), zorder=6)
    ax.text(2.15, 6.50, "Phonon transfer\n& polaron shift", fontsize=7.8, color=C_TEAL, ha="center", va="center", fontweight="bold")

    ax.annotate("", xy=(5.0, 3.60), xytext=(5.0, 4.48),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.28", color=C_DEEP, lw=1.8))
    ax.text(5.25, 4.02, r"Project onto fixed $|\mathbf{n}(Q)\rangle$", fontsize=8.1, color=C_DEEP, fontweight="bold", va="center")

    box2 = FancyBboxPatch((0.15, 0.20), 9.65, 3.30, boxstyle="round,pad=0.10,rounding_size=0.30",
                          facecolor="#FFFFFF", edgecolor=C_MAIN, lw=1.2)
    ax.add_patch(box2)

    mx0, my0, msz = 0.55, 0.58, 0.56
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
            ax.text(x0 + (msz - 0.04) / 2, y0 + (msz - 0.04) / 2, lbl, fontsize=7.6, color=tc, ha="center", va="center", fontweight="bold")
    ax.text(mx0 + 2 * msz, 3.06, r"$W_{\mathbf{m}\mathbf{n}}(q)$", fontsize=8.8, color=C_DEEP, ha="center", fontweight="bold")

    props = [
        (C_MAIN,   r"$\bullet$ Diagonal $\hat{T}_{4\mathrm{D}}$", "Zero derivative coupling"),
        (C_ORANGE, r"$\bullet$ Banded LVC/QVC", r"$\mathcal{O}(M N_{\mathrm{st}})$ sparse exp"),
        (C_TEAL,   r"$\bullet$ Asymptotic decay", r"$C_{\mathbf{m}\mathbf{n}}\to 0$ for $Z>Z_{\mathrm{cut}}$"),
    ]
    for i, (col, head, sub) in enumerate(props):
        yy = 2.86 - i * 0.96
        ax.text(3.32, yy, head, fontsize=8.3, color=col, fontweight="bold", va="center")
        ax.text(3.60, yy - 0.36, sub, fontsize=7.6, color=C_MUTED, va="center")

    # (b) Dimensionality scaling & GPU memory inset
    ax2 = fig.add_subplot(gs[1])
    modes = ["$M=1$\n($N=8$)", "$M=2$\n($N=6$)", "$M=3$\n(Hier.)", "$M=6$\n($N=3$)"]
    direct = [9, 49, 175, 4096]
    fock = [9, 28, 30, 84]
    x = np.arange(len(modes))
    w = 0.35
    ax2.bar(x - w / 2, direct, width=w, color="#94A3B8", edgecolor="#475569", lw=0.7, label=r"Direct product $(N+1)^M$")
    ax2.bar(x + w / 2, fock, width=w, color=C_MAIN, edgecolor=C_DEEP, lw=0.7, label=r"Fock / hierarchical $N_{\mathrm{st}}$")
    ax2.set_yscale("log")
    ax2.set_ylim(2, 22000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=8.3)
    ax2.set_ylabel("Phonon basis size (log scale)", fontsize=9.2)
    ax2.set_title("(b) Multi-Mode Hilbert-Space Compression", fontsize=10.2, fontweight="bold", color=C_DEEP, loc="left", pad=3)
    for xi, dv, fv in zip(x, direct, fock):
        ax2.text(xi - w / 2, dv * 1.18, f"{dv:,}", ha="center", va="bottom", fontsize=7.6, color=C_MUTED, fontweight="bold")
        ax2.text(xi + w / 2, fv * 1.18, f"{fv:,}", ha="center", va="bottom", fontsize=7.8, color=C_DEEP, fontweight="bold")
        if dv > fv:
            ax2.text(xi + w / 2, fv * 0.42, f"{dv/fv:.1f}×", ha="center", va="center",
                     fontsize=7.3, color="#FFFFFF", fontweight="bold")
        else:
            ax2.text(xi + w / 2, 4.3, "1×", ha="center", va="center", fontsize=7.3, color="#FFFFFF", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=7.8)
    clean_ax(ax2)

    save_pub_fig(fig, "fig1_schematic")


# ---------------------------------------------------------------------------
# Figure 2: Model I (M = 1) 4-Panel Accuracy, Channels, Energy Transfer & 300 K
# ---------------------------------------------------------------------------
def make_fig2_m1():
    print("Rendering fig2_m1_accuracy_energy...")
    d = np.load(PROTO_RES / "benchmark_curves.npz")
    with open(PROTO_RES / "benchmark_summary.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    E = d["energies_ev"] * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.45), dpi=320)
    plt.subplots_adjust(wspace=0.27, hspace=0.33)

    # (a)
    ax = axes[0, 0]
    ax.plot(E, d["p_rigid_diss"], "--", color="#94A3B8", lw=1.25, label="Rigid 1D (frozen Pt$_1$)")
    ax.plot(E, d["p2d_tot"], "-", color=C_TEXT, lw=2.0, label="Exact 2D $(s,Q)$ Ref")
    ax.plot(E, d["pgh_tot"], ":", color=C_RED, lw=1.9,
            label=f"GH Pre-diag (RMS {meta['benchmark1_accuracy']['gh_vs_2d_rms_tot']:.1e})")
    ax.plot(E, d["pqvc_tot"], "-.", color=C_MAIN, lw=1.35,
            label=f"QVC Sparse (RMS {meta['benchmark1_accuracy']['qvc_vs_2d_rms_tot']:.1e})")
    ax.plot(E, d["plvc_tot"], "--", color=C_ORANGE, lw=1.2,
            label=f"LVC Sparse (RMS {meta['benchmark1_accuracy']['lvc_vs_2d_rms_tot']:.1e})")
    ax.axvline(20.0, color=C_PURPLE, ls=":", lw=1.0, alpha=0.8)
    ax.set_xlim(10, 180)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel(r"Dissociation prob. $P_{\mathrm{diss}}$")
    ax.set_title("(a) Model I ($M=1$): Exact 2D vs PD-TDWP", fontweight="bold", color=C_DEEP, loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=6.9)
    clean_ax(ax)

    # (b)
    ax = axes[0, 1]
    cols = [C_MAIN, C_RED, C_TEAL, C_PURPLE]
    for k in range(4):
        ax.plot(E, d["p_diss_adb"][k], "-", color=cols[k], lw=1.4, label=rf"$P^{{\mathrm{{diss,adb}}}}_{{0\to {k}}}$")
    ax.plot(E, d["p_scat_gh"][1], "--", color=C_RED, lw=1.3, label=r"$P^{\mathrm{scat}}_{0\to 1}$ (inelastic)")
    ax.axvline(20.0, color=C_PURPLE, ls=":", lw=1.0, alpha=0.8)
    ax.set_xlim(10, 180)
    ax.set_ylim(-0.02, 0.90)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel("Channel-resolved prob.")
    ax.set_title("(b) State-Resolved Fluxes ($n_0=0\\to n$)", fontweight="bold", color=C_DEEP, loc="left")
    ax.legend(ncol=2, loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=7.0)
    clean_ax(ax)

    # (c)
    ax = axes[1, 0]
    mask_d = d["pgh_tot"] > 0.015
    p_scat_tot = np.sum(d["p_scat_gh"], axis=0)
    mask_s = p_scat_tot > 0.025
    ax.plot(E[mask_d], d["dE_diss_bare_2d"][mask_d], "-", color=C_TEXT, lw=1.9, label=r"Bare $\langle\Delta E_{\mathrm{ph}}^{\mathrm{diss}}\rangle$ (2D Ref)")
    ax.plot(E[mask_d], d["dE_diss_bare_gh"][mask_d], ":", color=C_RED, lw=1.8, label=r"Bare $\langle\Delta E_{\mathrm{ph}}^{\mathrm{diss}}\rangle$ (GH)")
    ax.plot(E[mask_d], d["dE_diss_adb_gh"][mask_d], "-.", color=C_TEAL, lw=1.5, label=r"Local-adiabatic $\langle\Delta E_{\mathrm{vib}}^{\mathrm{diss}}\rangle$")
    ax.plot(E[mask_s], d["dE_scat_gh"][mask_s], "--", color=C_MAIN, lw=1.35, label=r"Asymptotic $\langle\Delta E_{\mathrm{ph}}^{\mathrm{scat}}\rangle$")
    ax.axvline(20.0, color=C_PURPLE, ls=":", lw=1.0, alpha=0.8)
    ax.set_xlim(10, 180)
    ax.set_ylim(-4, 112)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel("Mean phonon transfer (meV)")
    ax.set_title("(c) Bare vs Local-Adiabatic Energy Transfer", fontweight="bold", color=C_DEEP, loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=6.9)
    clean_ax(ax)

    # (d)
    ax = axes[1, 1]
    ax.plot(E, d["pgh_tot"], "-", color=C_MAIN, lw=1.6, label=r"$T_s=0$ K ($n_0=0$)")
    ax.plot(E, d["p_diss_300k"], "-", color=C_RED, lw=1.8, label=r"Boltzmann avg ($T_s=300$ K)")
    ax.plot(E, d["p_rigid_diss"], "--", color="#94A3B8", lw=1.2, label="Rigid 1D baseline")
    ax.fill_between(E, np.minimum(d["pgh_tot"], d["p_diss_300k"]), np.maximum(d["pgh_tot"], d["p_diss_300k"]),
                    color=C_ORANGE, alpha=0.14)
    ax.set_xlim(10, 130)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("Incident energy $E_i$ (meV)")
    ax.set_ylabel(r"Dissociation prob. $P_{\mathrm{diss}}$")
    ax.set_title("(d) Thermal Broadening ($T_s=0$ vs $300$ K)", fontweight="bold", color=C_DEEP, loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=7.3)
    clean_ax(ax)

    save_pub_fig(fig, "fig2_m1_accuracy_energy")


# ---------------------------------------------------------------------------
# Figure 3: Strong Polaron Displacement & 4x Huang-Rhys Compression
# ---------------------------------------------------------------------------
def make_fig3_polaron():
    print("Rendering fig3_polaron_midpoint...")
    d = np.load(PROTO_RES / "benchmark_curves.npz")
    n_sw = d["n_st_sweep"]
    eb = d["err_bare_list"]
    em = d["err_mid_list"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=320)
    plt.subplots_adjust(wspace=0.28)

    ax1.semilogy(n_sw, eb, "o-", color=C_ORANGE, lw=1.7, ms=4.8, label=r"Bare $Q=0$ basis ($S=9.15$)")
    ax1.semilogy(n_sw, em, "s-", color=C_MAIN, lw=1.8, ms=4.8, label=r"Static midpoint ($S_{\mathrm{eff}}=S/4=2.29$)")
    ax1.axhline(1e-4, color="#64748B", ls="--", lw=0.9)
    ax1.annotate(f"{eb[-1]/em[-1]:.0f}× smaller\n({em[-1]:.1e})",
                 xy=(24, em[-1]), xytext=(13.5, 9e-4),
                 fontsize=7.8, fontweight="bold", color=C_DEEP,
                 bbox=dict(boxstyle="round,pad=0.20", fc=C_TINT, ec=C_MAIN, lw=0.85),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.18", color=C_MAIN, lw=1.1))
    ax1.set_xticks([6, 10, 14, 18, 20, 24])
    ax1.set_ylim(4e-5, 1.0)
    ax1.set_xlabel(r"Phonon basis size $N_{\mathrm{st}}$")
    ax1.set_ylabel(r"$\max_E |\Delta P_{\mathrm{diss}}(E)|$")
    ax1.set_title(r"(a) Polaron Convergence ($\Delta z_{\mathrm{eq}}=0.14$ $\mathrm{\AA}$)", fontweight="bold", color=C_DEEP, loc="left")
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", fontsize=7.3)
    clean_ax(ax1)

    # (b) Analytical Poisson Franck-Condon overlap spectrum: S=9.15 vs S_eff=2.29
    n_idx = np.arange(0, 25)
    S_bare = 9.15
    S_mid = S_bare / 4.0
    fc_bare = np.exp(-S_bare + n_idx * math.log(S_bare) - gammaln(n_idx + 1))
    fc_mid = np.exp(-S_mid + n_idx * math.log(S_mid) - gammaln(n_idx + 1))
    ax2.bar(n_idx - 0.18, fc_bare, width=0.36, color=C_ORANGE, alpha=0.80, label=r"Bare $Q=0$ ($S=9.15$)")
    ax2.bar(n_idx + 0.18, fc_mid, width=0.36, color=C_MAIN, alpha=0.88, label=r"Midpoint ($S_{\mathrm{eff}}=2.29$)")
    ax2.axvline(10.5, color=C_TEAL, ls="--", lw=1.1)
    ax2.text(11.1, 0.168, r"Midpoint $>99.98\%$ weight" + "\n" + r"captured by $n \leq 10$",
             fontsize=7.3, color=C_TEAL, fontweight="bold")
    ax2.set_xlim(-0.8, 24.5)
    ax2.set_ylim(0, 0.30)
    ax2.set_xlabel(r"Basis quantum number $n$")
    ax2.set_ylabel(r"Franck–Condon weight $|\langle n|0_{\mathrm{disp}}\rangle|^2$")
    ax2.set_title("(b) Mechanism: Poisson Tail Compression", fontweight="bold", color=C_DEEP, loc="left")
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=7.4)
    clean_ax(ax2)

    save_pub_fig(fig, "fig3_polaron_midpoint")


# ---------------------------------------------------------------------------
# Figure 4: Model II (M = 2 + Duschinsky) Exact 3D vs Hierarchical Fock PD-TDWP
# ---------------------------------------------------------------------------
def make_fig4_m2(m2_meta):
    print("Rendering fig4_m2_multimode...")
    d2 = np.load(RESULTS_DIR / "m2_benchmark_curves.npz")
    E = d2["energies_ev"] * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=320)
    plt.subplots_adjust(wspace=0.28)

    ax1.plot(E, d2["p3d"], "-", color=C_TEXT, lw=2.1, label="Exact 3D $(s,Q_1,Q_2)$ Ref")
    ax1.plot(E, d2["p_hier_featured"], ":", color=C_RED, lw=2.0,
             label=f"Hier. Fock QVC ($N_{{\\mathrm{{st}}}}={m2_meta['hier_featured_n_st']}$)")
    ax1.plot(E, d2["pm1"], "--", color=C_ORANGE, lw=1.35,
             label=f"$M=1$ only (omits $Q_2$, RMS {m2_meta['m1_only']['rms']:.1e})")
    ax1.set_xlim(15, 180)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Incident energy $E_i$ (meV)")
    ax1.set_ylabel(r"Dissociation prob. $P_{\mathrm{diss}}$")
    ax1.set_title("(a) Model II ($M=2$ + Duschinsky Mixing)", fontweight="bold", color=C_DEEP, loc="left")
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=7.2)
    clean_ax(ax1)

    nd = [r["n_st"] for r in m2_meta["direct"]]
    ed = [r["rms"] for r in m2_meta["direct"]]
    ns = [r["n_st"] for r in m2_meta["simplex"]]
    es = [r["rms"] for r in m2_meta["simplex"]]
    nh = [r["n_st"] for r in m2_meta["hierarchical"]]
    eh = [r["rms"] for r in m2_meta["hierarchical"]]

    ax2.semilogy(nd, ed, "o--", color="#64748B", lw=1.4, ms=4.5, label="Direct product")
    ax2.semilogy(ns, es, "^-", color=C_TEAL, lw=1.6, ms=4.8, label="Simplex Fock")
    ax2.semilogy(nh, eh, "s-", color=C_MAIN, lw=1.8, ms=4.8, label="Hierarchical Fock")
    ax2.axhline(m2_meta["m1_only"]["rms"], color=C_ORANGE, ls=":", lw=1.2, label="$M=1$ error floor")
    ax2.set_xlabel(r"Total phonon channels $N_{\mathrm{st}}$")
    ax2.set_ylabel(r"$\mathrm{RMS}|\Delta P_{\mathrm{diss}}|$ vs Exact 3D")
    ax2.set_title("(b) Basis Efficiency vs Exact 3D Grid", fontweight="bold", color=C_DEEP, loc="left")
    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", fontsize=7.2)
    clean_ax(ax2)

    save_pub_fig(fig, "fig4_m2_multimode")


# ---------------------------------------------------------------------------
# Figure 5: Bulk Phonon Dissipation (Unitary vs Naive vs MCWF Quantum Jumps)
# ---------------------------------------------------------------------------
def make_fig5_dissipation():
    print("Rendering fig5_dissipation_mcwf...")
    d = np.load(PROTO_RES / "benchmark_curves.npz")
    t = d["t_ps"]
    u_sum = d["u_diss"] + d["u_refl"] + d["u_int"]
    mc_sum = d["mc_diss"] + d["mc_refl"] + d["mc_int"]
    nh_sum = d["nh_diss"] + d["nh_refl"] + d["nh_int"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.90), dpi=320)
    plt.subplots_adjust(wspace=0.28)

    ax1.plot(t, u_sum, "-", color=C_TEXT, lw=1.8, label=f"Unitary ({u_sum[-1]:.4f})")
    ax1.plot(t, mc_sum, "--", color=C_MAIN, lw=2.0, label=f"MCWF jumps ({mc_sum[-1]:.4f})")
    ax1.plot(t, nh_sum, "-.", color=C_RED, lw=1.8, label=f"Naive $-i\\Gamma/2$ ({nh_sum[-1]:.3f}, lost!)")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xlabel("Propagation time $t$ (ps)")
    ax1.set_ylabel(r"Total probability $P_{\mathrm{diss}}+P_{\mathrm{refl}}+P_{\mathrm{int}}$")
    ax1.set_title("(a) Probability Continuity Check", fontweight="bold", color=C_DEEP, loc="left")
    ax1.legend(loc="center right", frameon=True, facecolor="#FFFFFF", fontsize=7.6)
    clean_ax(ax1)

    ax2.plot(t, d["u_nph"], ":", color="#64748B", lw=1.7, label=r"Unitary $\langle n_{\mathrm{ph}}(t)\rangle$ (recurrence)")
    ax2.plot(t, d["mc_nph"], "-", color=C_TEAL, lw=1.8, label=r"MCWF $\langle n_{\mathrm{ph}}(t)\rangle$ (damped)")
    ax2.fill_between(t, d["mc_nph"], d["u_nph"], where=(d["u_nph"] > d["mc_nph"]), color=C_TEAL, alpha=0.14)
    ax2.set_ylim(0.0, float(np.max(d["u_nph"])) * 1.28)
    ax2.set_xlabel("Propagation time $t$ (ps)")
    ax2.set_ylabel(r"Interior phonon quanta $\langle n_{\mathrm{ph}}(t)\rangle$")
    ax2.set_title(r"(b) Bulk Decay ($\hbar\Gamma=2$ meV, $\tau_{\mathrm{ph}}=329$ fs)", fontweight="bold", color=C_DEEP, loc="left")
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=7.4)
    clean_ax(ax2)

    save_pub_fig(fig, "fig5_dissipation_mcwf")


if __name__ == "__main__":
    if "--figs-only" in sys.argv and (RESULTS_DIR / "m2_benchmark_summary.json").exists():
        with open(RESULTS_DIR / "m2_benchmark_summary.json", "r", encoding="utf-8") as f:
            m2_meta = json.load(f)
    else:
        m2_meta = run_model2_benchmarks()
    make_fig1_schematic()
    make_fig2_m1()
    make_fig3_polaron()
    make_fig4_m2(m2_meta)
    make_fig5_dissipation()
    print("\nAll M=2 benchmarks and 5 manuscript figures generated cleanly.")
