#!/usr/bin/env python3
"""
1D+1D Minimal Numerical Verification Prototype for
Phonon-Diabatic Time-Dependent Wavepacket (PD-TDWP) Method.

Target Physics & Scales:
  H2 / D2 scattering on Pt1/Ag(111) local vertical phonon mode
  (m_H2 = 2.01565 u, m_Pt = 195.084 u, hbar*omega = 20 meV, z0 = 0.0231 A).

Model PES (physically exact polaron + local softening + nonlinear barrier shift):
  V_PES(s, q) = V_adb(s) + [V_in(s - lambda*q) - V_in(s)]
                + 0.5 * [k_Pt + dk(s)] * (q - dz_eq(s))^2
  where dz_eq(s) and dk(s) switch smoothly from 0 (gas phase) to their chemisorbed
  values across the precursor/TS region (no unphysical slingshot).

Benchmarks Implemented:
  1. Exact 2D (s, q_Pt) FFT Split-Operator Reference vs:
     - PD-TDWP (a): Gauss-Hermite Quadrature + Pre-diagonalization
     - PD-TDWP (b1): LVC (1st-order autodiff) + Scalar-Factored Sparse Taylor
     - PD-TDWP (b2): QVC (2nd-order autodiff) + Scalar-Factored Sparse Taylor
  2. Strict Unitarity, Closed-Channel Zero-Flux, Bare vs Local-Adiabatic Energy Transfer
  3. Finite Surface Temperature T_s = 300 K Boltzmann Average (n0 = 0..4)
  4. Strong Polaron Puckering (dz_eq = 0.14 A, Huang-Rhys S = 9.15):
     Bare Q=0 Basis vs Static Midpoint-Shifted Basis (S_eff = S/4 = 2.29) Convergence
  5. Bulk Phonon Dissipation on Precursor Resonance (Narrow-Band):
     Unitary vs Naive Non-Hermitian (-i Gamma/2) vs Norm-Conserving MCWF Quantum Jumps
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import eval_hermite, gammaln

# ---------------------------------------------------------------------------
# Atomic Unit Conversions
# ---------------------------------------------------------------------------
EV_TO_HA = 1.0 / 27.211386245988
HA_TO_EV = 27.211386245988
MEV_TO_HA = 1.0e-3 * EV_TO_HA
HA_TO_MEV = 1.0e3 * HA_TO_EV
ANG_TO_BOHR = 1.0 / 0.529177210903
BOHR_TO_ANG = 0.529177210903
AMU_TO_ME = 1822.888486209
AU_TIME_TO_FS = 0.024188843265857
AU_TIME_TO_PS = AU_TIME_TO_FS * 1.0e-3
KB_EV_PER_K = 8.617333262e-5

M_H2 = 2.01565 * AMU_TO_ME
M_D2 = 4.02820 * AMU_TO_ME
M_PT = 195.084 * AMU_TO_ME


@dataclass
class ModelParams:
    """Physically calibrated 1D reaction + 1D Pt1 local phonon model."""

    m_mol: float = M_H2
    m_pt: float = M_PT
    hw_mev: float = 20.0
    # 1D relaxed adiabatic reaction path V_adb(s) (energy in eV, length in bohr)
    # Produces sharp precursor resonances near ~20-45 meV converging cleanly in ~2-3 ps
    v_exo_ev: float = 0.22
    s_step: float = 0.0
    g_step: float = 0.85
    a_in_ev: float = 0.128
    s_in: float = 0.45
    sig_in: float = 0.46
    d_well_ev: float = 0.115
    s_well: float = 2.75
    sig_well: float = 0.90
    a_out_ev: float = 0.026
    s_out: float = 5.15
    sig_out: float = 0.46
    # Molecule-phonon coupling parameters
    lambda_bar: float = 1.0  # Nonlinear barrier shift V_in(s - lambda_bar * q_Pt)
    dz_eq_ang: float = 0.06  # Monotonic Pt1 polaron puckering in chemisorption (Angstrom)
    s_pol: float = 2.80
    g_pol: float = 0.70
    eta_soft: float = 0.18  # Local Pt1 force-constant softening fraction (18%)

    @property
    def omega(self) -> float:
        return self.hw_mev * MEV_TO_HA

    @property
    def k_pt(self) -> float:
        return self.m_pt * self.omega**2

    @property
    def alpha(self) -> float:
        return math.sqrt(self.m_pt * self.omega)

    @property
    def z0_bohr(self) -> float:
        return 1.0 / (math.sqrt(2.0) * self.alpha)

    @property
    def dz_eq_bohr(self) -> float:
        return self.dz_eq_ang * ANG_TO_BOHR

    @property
    def huang_rhys(self) -> float:
        return (self.dz_eq_bohr / (2.0 * self.z0_bohr)) ** 2


# ---------------------------------------------------------------------------
# Potential Energy Surface & Exact Double-Difference Decomposition
# ---------------------------------------------------------------------------
def v_in_func(u: np.ndarray, p: ModelParams) -> np.ndarray:
    return (p.a_in_ev * EV_TO_HA) * np.exp(-0.5 * ((u - p.s_in) / p.sig_in) ** 2)


def v_in_deriv1(u: np.ndarray, p: ModelParams) -> np.ndarray:
    v = v_in_func(u, p)
    return v * (-(u - p.s_in) / (p.sig_in**2))


def v_in_deriv2(u: np.ndarray, p: ModelParams) -> np.ndarray:
    v = v_in_func(u, p)
    x = (u - p.s_in) / p.sig_in
    return v * ((x**2 - 1.0) / (p.sig_in**2))


def switch_pol(s: np.ndarray, p: ModelParams) -> np.ndarray:
    """Smooth monotonic switching function: 0 in gas phase (s >> s_pol), 1 in chemisorbed state."""
    return 0.5 * (1.0 - np.tanh(p.g_pol * (s - p.s_pol)))


def v_adb(s: np.ndarray, p: ModelParams) -> np.ndarray:
    v_step = -0.5 * (p.v_exo_ev * EV_TO_HA) * (1.0 - np.tanh(p.g_step * (s - p.s_step)))
    v_well = -(p.d_well_ev * EV_TO_HA) * np.exp(-0.5 * ((s - p.s_well) / p.sig_well) ** 2)
    v_out = (p.a_out_ev * EV_TO_HA) * np.exp(-0.5 * ((s - p.s_out) / p.sig_out) ** 2)
    return v_step + v_well + v_out + v_in_func(s, p)


def v0_rigid(s: np.ndarray, p: ModelParams) -> np.ndarray:
    """
    Rigid-surface PES V0(s) = V_PES(s, q=0) - V_surf(0).
    Includes the positive reorganization penalty 0.5 * k_eff(s) * dz_eq(s)^2
    when Pt1 is artificially frozen at q=0 while the molecule adsorbs.
    """
    sw = switch_pol(s, p)
    k_eff = p.k_pt * (1.0 - p.eta_soft * sw)
    dz = p.dz_eq_bohr * sw
    return v_adb(s, p) + 0.5 * k_eff * (dz**2)


def dv_coup(s: np.ndarray, q: np.ndarray, p: ModelParams) -> np.ndarray:
    """
    Exact double-difference coupling potential:
      Delta V_coup(s, q) = [V_PES(s, q) - V_PES(s, 0)] - [V_surf(q) - V_surf(0)].
    Satisfies Delta V_coup(s, 0) = 0 and Delta V_coup(s -> +inf, q) = 0 identically.
    """
    sw = switch_pol(s, p)
    k_eff = p.k_pt * (1.0 - p.eta_soft * sw)
    dk = -p.eta_soft * p.k_pt * sw
    dz = p.dz_eq_bohr * sw
    dv_bar = v_in_func(s - p.lambda_bar * q, p) - v_in_func(s, p)
    return dv_bar - (k_eff * dz) * q + 0.5 * dk * (q**2)


def coupling_derivatives_at_0(s: np.ndarray, p: ModelParams):
    """Exact 1st derivative g(s) and 2nd derivative h(s) of Delta V_coup wrt q at q=0."""
    sw = switch_pol(s, p)
    k_eff = p.k_pt * (1.0 - p.eta_soft * sw)
    dk = -p.eta_soft * p.k_pt * sw
    dz = p.dz_eq_bohr * sw
    g = -p.lambda_bar * v_in_deriv1(s, p) - k_eff * dz
    h = (p.lambda_bar**2) * v_in_deriv2(s, p) + dk
    return g, h


def build_cap(
    s: np.ndarray,
    s_left_cap: float,
    s_right_cap: float,
    strength_left: float = 0.015,
    strength_right: float = 0.004,
) -> np.ndarray:
    """Cubic complex absorbing potential W_cap(s) >= 0 (applied as exp(-W_cap * dt))."""
    cap = np.zeros_like(s)
    m_l = s < s_left_cap
    cap[m_l] = strength_left * ((s_left_cap - s[m_l]) / (s_left_cap - s[0])) ** 3
    m_r = s > s_right_cap
    cap[m_r] = strength_right * ((s[m_r] - s_right_cap) / (s[-1] - s_right_cap)) ** 3
    return cap


def harmonic_eigenfunc(n: int, x: np.ndarray) -> np.ndarray:
    log_norm = -0.5 * (n * math.log(2.0) + gammaln(n + 1.0) + 0.5 * math.log(math.pi))
    return np.exp(log_norm - 0.5 * x**2) * eval_hermite(n, x)


# ---------------------------------------------------------------------------
# Grid, Wavepacket & Flux Analysis
# ---------------------------------------------------------------------------
def make_s_grid(ns: int = 512, s_min: float = -16.0, s_max: float = 40.0):
    ds = (s_max - s_min) / ns
    s = s_min + np.arange(ns) * ds
    ks = 2.0 * np.pi * np.fft.fftfreq(ns, d=ds)
    return s, ds, ks


def make_initial_wavepacket(
    s: np.ndarray, s0: float, delta_s: float, e0_ev: float, m_mol: float, ks: np.ndarray | None = None
):
    k0 = math.sqrt(2.0 * m_mol * e0_ev * EV_TO_HA)
    psi = ((2.0 * np.pi * delta_s**2) ** (-0.25)) * np.exp(
        -0.25 * ((s - s0) / delta_s) ** 2 - 1j * k0 * (s - s0)
    )
    if ks is not None:
        psi_k = np.fft.fft(psi)
        filt = 0.5 * (1.0 - np.tanh((ks + 0.35) / 0.12))
        psi = np.fft.ifft(psi_k * filt)
        ds = s[1] - s[0]
        psi /= math.sqrt(float(np.sum(np.abs(psi) ** 2) * ds))
    return psi


def incoming_flux_norm(s: np.ndarray, ds: float, psi_in: np.ndarray, energies_ha: np.ndarray, m_mol: float):
    k_i = np.sqrt(2.0 * m_mol * energies_ha)
    phase = np.exp(1j * np.outer(k_i, s))
    g_tilde = (phase @ psi_in) * ds
    return (m_mol / k_i) * (np.abs(g_tilde) ** 2)


def spectral_ds_at_indices(psi_channels: np.ndarray, ks: np.ndarray, idx_list):
    dpsi_all = np.fft.ifft(1j * ks[None, :] * np.fft.fft(psi_channels, axis=-1), axis=-1)
    return [dpsi_all[:, idx] for idx in idx_list]


def compute_channel_fluxes(
    psi_f_E: np.ndarray,
    dpsi_f_E: np.ndarray,
    psi_a_E: np.ndarray,
    dpsi_a_E: np.ndarray,
    j_in: np.ndarray,
    m_mol: float,
):
    p_diss = (-1.0 / m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
    p_scat = (+1.0 / m_mol) * np.imag(np.conj(psi_a_E) * dpsi_a_E) / j_in[None, :]
    return p_diss, p_scat


# ---------------------------------------------------------------------------
# Solver 1: Exact 2D (s, q_Pt) Split-Operator FFT Reference
# ---------------------------------------------------------------------------
def run_exact_2d(
    p: ModelParams,
    s: np.ndarray,
    ds: float,
    ks: np.ndarray,
    psi_in_s: np.ndarray,
    energies_ha: np.ndarray,
    n_proj: int,
    n0: int = 0,
    dt: float = 15.0,
    n_steps: int = 6000,
    nq: int = 96,
    q_max_bohr: float = 0.90,
    s_flux: float = -4.5,
    s_asy: float = 23.0,
    s_left_cap: float = -6.0,
    s_right_cap: float = 26.0,
):
    t_start = time.perf_counter()
    dq = (2.0 * q_max_bohr) / nq
    q = -q_max_bohr + np.arange(nq) * dq
    kq = 2.0 * np.pi * np.fft.fftfreq(nq, d=dq)

    # Bare clean-surface projectors phi_n(q)
    x_q = p.alpha * q
    phi_bare = np.array([math.sqrt(p.alpha) * harmonic_eigenfunc(n, x_q) for n in range(n_proj)])
    phi_bare /= np.sqrt(np.sum(phi_bare**2, axis=1, keepdims=True) * dq)

    # Local adiabatic phonon projectors at s = s_flux (chemisorbed shifted/softened well)
    idx_f = int(np.argmin(np.abs(s - s_flux)))
    idx_a = int(np.argmin(np.abs(s - s_asy)))
    sw_f = float(switch_pol(np.array([s[idx_f]]), p)[0])
    omega_f = p.omega * math.sqrt(1.0 - p.eta_soft * sw_f)
    alpha_f = math.sqrt(p.m_pt * omega_f)
    dz_f = p.dz_eq_bohr * sw_f
    phi_adb_f = np.array([math.sqrt(alpha_f) * harmonic_eigenfunc(n, alpha_f * (q - dz_f)) for n in range(n_proj)])
    phi_adb_f /= np.sqrt(np.sum(phi_adb_f**2, axis=1, keepdims=True) * dq)

    v2d = v0_rigid(s, p)[:, None] + 0.5 * p.k_pt * (q[None, :] ** 2) + dv_coup(s[:, None], q[None, :], p)
    cap_s = build_cap(s, s_left_cap, s_right_cap)

    exp_v_half = np.exp(-0.5j * v2d * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)
    exp_tq = np.exp(-1j * (kq**2 / (2.0 * p.m_pt)) * dt)
    exp_t2d = exp_ts[:, None] * exp_tq[None, :]

    psi2d = np.outer(psi_in_s, phi_bare[n0]).astype(np.complex128)
    e_tot = energies_ha + (n0 + 0.5) * p.omega
    n_e = len(energies_ha)

    psi_f_bare_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_f_bare_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    psi_f_adb_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_f_adb_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    psi_a_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_a_E = np.zeros((n_proj, n_e), dtype=np.complex128)

    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_ds = np.fft.ifft(1j * ks[:, None] * np.fft.fft(psi2d, axis=0), axis=0)

        psi_f_bare_E += np.outer((phi_bare @ psi2d[idx_f, :]) * dq, phase_E)
        dpsi_f_bare_E += np.outer((phi_bare @ dpsi_ds[idx_f, :]) * dq, phase_E)
        psi_f_adb_E += np.outer((phi_adb_f @ psi2d[idx_f, :]) * dq, phase_E)
        dpsi_f_adb_E += np.outer((phi_adb_f @ dpsi_ds[idx_f, :]) * dq, phase_E)
        psi_a_E += np.outer((phi_bare @ psi2d[idx_a, :]) * dq, phase_E)
        dpsi_a_E += np.outer((phi_bare @ dpsi_ds[idx_a, :]) * dq, phase_E)

        psi2d *= exp_v_half
        psi2d = np.fft.ifft2(exp_t2d * np.fft.fft2(psi2d))
        psi2d *= exp_v_half

    j_in = incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_bare, p_scat = compute_channel_fluxes(psi_f_bare_E, dpsi_f_bare_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    p_diss_adb, _ = compute_channel_fluxes(psi_f_adb_E, dpsi_f_adb_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    rem_norm = float(np.sum(np.abs(psi2d) ** 2) * ds * dq)
    elapsed = time.perf_counter() - t_start
    return {
        "p_diss": p_diss_bare,
        "p_diss_adb": p_diss_adb,
        "p_scat": p_scat,
        "omega_f_mev": omega_f * HA_TO_MEV,
        "remaining_norm": rem_norm,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Solver 2: PD-TDWP (a) Gauss-Hermite + Pre-Diagonalization
#           and (c) Static Midpoint-Shifted Basis
# ---------------------------------------------------------------------------
def build_gh_diabatic_matrix(
    s: np.ndarray, p: ModelParams, n_st: int, q_shift_bohr: float = 0.0, n_quad: int | None = None
):
    if n_quad is None:
        n_quad = max(2 * n_st + 8, 28)
    xg, wg = hermgauss(n_quad)
    q_nodes = q_shift_bohr + xg / p.alpha

    # Stable 3-term recurrence for sqrt(w_g) * H_n(x_g) / sqrt(2^n n! sqrt(pi))
    sqrt_wg = np.sqrt(wg)
    u = np.zeros((n_st, n_quad), dtype=np.float64)
    u[0] = (math.pi ** (-0.25)) * sqrt_wg
    if n_st > 1:
        u[1] = math.sqrt(2.0) * xg * u[0]
    for n in range(1, n_st - 1):
        u[n + 1] = math.sqrt(2.0 / (n + 1.0)) * xg * u[n] - math.sqrt(n / (n + 1.0)) * u[n - 1]

    dv_sq = dv_coup(s[:, None], q_nodes[None, :], p)
    C_s = np.einsum("mg,sg,ng->smn", u, dv_sq, u, optimize=True)

    # Bare clean-surface H_ph in static shifted basis (exact tridiagonal)
    idx = np.arange(n_st, dtype=np.float64)
    H_ph = np.diag((idx + 0.5) * p.omega + 0.5 * p.k_pt * (q_shift_bohr**2))
    if abs(q_shift_bohr) > 0.0:
        off = p.k_pt * q_shift_bohr * p.z0_bohr * np.sqrt(np.arange(1, n_st, dtype=np.float64))
        H_ph += np.diag(off, 1) + np.diag(off, -1)

    eps_bare, U_asy = np.linalg.eigh(H_ph)
    for k in range(n_st):
        if U_asy[k, k] < 0:
            U_asy[:, k] *= -1.0

    v0 = v0_rigid(s, p)
    W_s = C_s + H_ph[None, :, :] + v0[:, None, None] * np.eye(n_st)[None, :, :]
    return W_s, U_asy, eps_bare


def run_pd_tdwp_prediag(
    p: ModelParams,
    s: np.ndarray,
    ds: float,
    ks: np.ndarray,
    psi_in_s: np.ndarray,
    energies_ha: np.ndarray,
    n_st: int,
    n0: int = 0,
    q_shift_bohr: float = 0.0,
    dt: float = 15.0,
    n_steps: int = 6000,
    s_flux: float = -4.5,
    s_asy: float = 23.0,
    s_left_cap: float = -6.0,
    s_right_cap: float = 26.0,
):
    t_start = time.perf_counter()
    W_s, U_asy, eps_bare = build_gh_diabatic_matrix(s, p, n_st, q_shift_bohr=q_shift_bohr)
    evals, evecs = np.linalg.eigh(W_s)

    cap_s = build_cap(s, s_left_cap, s_right_cap)
    exp_diag = np.exp(-0.5j * evals * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    P_half = np.einsum("smi,si,sni->smn", evecs, exp_diag, evecs, optimize=True)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)

    psi = np.outer(U_asy[:, n0], psi_in_s).astype(np.complex128)

    idx_f = int(np.argmin(np.abs(s - s_flux)))
    idx_a = int(np.argmin(np.abs(s - s_asy)))
    e_tot = energies_ha + eps_bare[n0]
    n_e = len(energies_ha)

    # Local adiabatic rotation at s_flux directly from pre-diagonalized evecs[idx_f]!
    U_adb_f_T = evecs[idx_f].T
    U_asy_T = U_asy.T

    psi_f_bare_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_f_bare_E = np.zeros((n_st, n_e), dtype=np.complex128)
    psi_f_adb_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_f_adb_E = np.zeros((n_st, n_e), dtype=np.complex128)
    psi_a_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_a_E = np.zeros((n_st, n_e), dtype=np.complex128)

    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_f, dpsi_a = spectral_ds_at_indices(psi, ks, [idx_f, idx_a])

        psi_f_bare_E += np.outer(U_asy_T @ psi[:, idx_f], phase_E)
        dpsi_f_bare_E += np.outer(U_asy_T @ dpsi_f, phase_E)
        psi_f_adb_E += np.outer(U_adb_f_T @ psi[:, idx_f], phase_E)
        dpsi_f_adb_E += np.outer(U_adb_f_T @ dpsi_f, phase_E)
        psi_a_E += np.outer(U_asy_T @ psi[:, idx_a], phase_E)
        dpsi_a_E += np.outer(U_asy_T @ dpsi_a, phase_E)

        psi = np.einsum("smn,ns->ms", P_half, psi)
        psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
        psi = np.einsum("smn,ns->ms", P_half, psi)

    j_in = incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_bare, p_scat = compute_channel_fluxes(psi_f_bare_E, dpsi_f_bare_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    p_diss_adb, _ = compute_channel_fluxes(psi_f_adb_E, dpsi_f_adb_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    rem_norm = float(np.sum(np.abs(psi) ** 2) * ds)
    elapsed = time.perf_counter() - t_start
    return {
        "p_diss": p_diss_bare,
        "p_diss_adb": p_diss_adb,
        "p_scat": p_scat,
        "eps_bare": eps_bare,
        "evals_f": evals[idx_f],
        "remaining_norm": rem_norm,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Solver 3: PD-TDWP (b) LVC / QVC + Matrix-Free Scalar-Factored Short-Step Taylor
# ---------------------------------------------------------------------------
def apply_lvc_qvc_operator(
    psi: np.ndarray,
    eps_diag: np.ndarray,
    kappa: np.ndarray,
    gamma: np.ndarray | None,
    sq_n: np.ndarray,
    sq_n2: np.ndarray,
    two_n_plus_1: np.ndarray,
) -> np.ndarray:
    out = eps_diag[:, None] * psi
    out[:-1] += kappa[None, :] * sq_n[:, None] * psi[1:]
    out[1:] += kappa[None, :] * sq_n[:, None] * psi[:-1]
    if gamma is not None:
        out += gamma[None, :] * two_n_plus_1[:, None] * psi
        if psi.shape[0] > 2:
            out[:-2] += gamma[None, :] * sq_n2[:, None] * psi[2:]
            out[2:] += gamma[None, :] * sq_n2[:, None] * psi[:-2]
    return out


def apply_short_step_exp(
    psi: np.ndarray,
    dt_half: float,
    exp_scalar_half: np.ndarray,
    eps_diag: np.ndarray,
    kappa: np.ndarray,
    gamma: np.ndarray | None,
    sq_n: np.ndarray,
    sq_n2: np.ndarray,
    two_n_plus_1: np.ndarray,
    order: int = 6,
) -> np.ndarray:
    psi_scaled = exp_scalar_half[None, :] * psi
    res = psi_scaled.copy()
    term = psi_scaled
    factor = -1j * dt_half
    for k in range(1, order + 1):
        term = (factor / k) * apply_lvc_qvc_operator(term, eps_diag, kappa, gamma, sq_n, sq_n2, two_n_plus_1)
        res += term
    return res


def run_pd_tdwp_lvc_qvc(
    p: ModelParams,
    s: np.ndarray,
    ds: float,
    ks: np.ndarray,
    psi_in_s: np.ndarray,
    energies_ha: np.ndarray,
    n_st: int,
    include_qvc: bool = True,
    n0: int = 0,
    dt: float = 15.0,
    n_steps: int = 6000,
    taylor_order: int = 6,
    s_flux: float = -4.5,
    s_asy: float = 23.0,
    s_left_cap: float = -6.0,
    s_right_cap: float = 26.0,
):
    t_start = time.perf_counter()
    v0 = v0_rigid(s, p)
    g_s, h_s = coupling_derivatives_at_0(s, p)

    # Repulsive-wall safety window & positive curvature floor
    v_cut = 3.5 * EV_TO_HA
    damp = 0.5 * (1.0 - np.tanh((v0 - v_cut) / (0.5 * EV_TO_HA)))
    g_s = g_s * damp
    h_s = np.maximum(h_s * damp, -0.75 * p.k_pt)

    kappa = g_s * p.z0_bohr
    gamma = (0.5 * h_s * (p.z0_bohr**2)) if include_qvc else None

    n_idx = np.arange(n_st, dtype=np.float64)
    eps_diag = (n_idx + 0.5) * p.omega
    two_n_plus_1 = 2.0 * n_idx + 1.0
    sq_n = np.sqrt(np.arange(1, n_st, dtype=np.float64))
    sq_n2 = np.sqrt(np.arange(1, max(n_st - 1, 1), dtype=np.float64) * np.arange(2, max(n_st, 2), dtype=np.float64))
    if n_st <= 2:
        sq_n2 = np.array([], dtype=np.float64)

    cap_s = build_cap(s, s_left_cap, s_right_cap)
    exp_scalar_half = np.exp(-0.5j * v0 * dt) * np.exp(-0.5 * cap_s * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)

    psi = np.zeros((n_st, len(s)), dtype=np.complex128)
    psi[n0] = psi_in_s

    idx_f = int(np.argmin(np.abs(s - s_flux)))
    idx_a = int(np.argmin(np.abs(s - s_asy)))
    e_tot = energies_ha + eps_diag[n0]
    n_e = len(energies_ha)

    psi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
    psi_a_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_a_E = np.zeros((n_st, n_e), dtype=np.complex128)

    dt_half = 0.5 * dt
    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_f, dpsi_a = spectral_ds_at_indices(psi, ks, [idx_f, idx_a])

        psi_f_E += np.outer(psi[:, idx_f], phase_E)
        dpsi_f_E += np.outer(dpsi_f, phase_E)
        psi_a_E += np.outer(psi[:, idx_a], phase_E)
        dpsi_a_E += np.outer(dpsi_a, phase_E)

        psi = apply_short_step_exp(
            psi, dt_half, exp_scalar_half, eps_diag, kappa, gamma, sq_n, sq_n2, two_n_plus_1, taylor_order
        )
        psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
        psi = apply_short_step_exp(
            psi, dt_half, exp_scalar_half, eps_diag, kappa, gamma, sq_n, sq_n2, two_n_plus_1, taylor_order
        )

    j_in = incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss, p_scat = compute_channel_fluxes(psi_f_E, dpsi_f_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    rem_norm = float(np.sum(np.abs(psi) ** 2) * ds)
    elapsed = time.perf_counter() - t_start
    return {
        "p_diss": p_diss,
        "p_scat": p_scat,
        "remaining_norm": rem_norm,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Solver 4: Bulk Phonon Dissipation on Precursor Resonance (Narrow-Band)
#           Unitary vs Naive Non-Hermitian (-i Gamma/2) vs MCWF Quantum Jumps
# ---------------------------------------------------------------------------
def run_dissipation_comparison(
    p: ModelParams,
    s: np.ndarray,
    ds: float,
    ks: np.ndarray,
    e_center_ev: float,
    n_st: int = 12,
    gamma_mev: float = 2.0,
    dt: float = 18.0,
    n_steps: int = 3500,
    n_traj: int = 40,
    seed: int = 42,
):
    """
    Compare Unitary, Naive Non-Hermitian (-i Gamma/2), and MCWF Quantum Jumps on a
    narrow-band wavepacket tuned to the precursor resonance.
    Uses exact signed flux integration (no max(j,0) bias) and sufficient separation
    between s0=13.5 (delta_s=1.5) and s_asy=23.5 (>6.5*delta_s) for exact norm conservation.
    """
    W_s, _, _ = build_gh_diabatic_matrix(s, p, n_st, q_shift_bohr=0.0)
    evals, evecs = np.linalg.eigh(W_s)
    cap_s = build_cap(s, -6.0, 26.0)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)

    psi_in_s = make_initial_wavepacket(s, s0=13.5, delta_s=1.5, e0_ev=e_center_ev, m_mol=p.m_mol, ks=ks)

    gamma_au = gamma_mev * MEV_TO_HA
    n_vec = np.arange(n_st, dtype=np.float64)
    damp_half = np.exp(-0.5 * (0.5 * gamma_au * n_vec) * dt)

    exp_diag = np.exp(-0.5j * evals * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    P_half = np.einsum("smi,si,sni->smn", evecs, exp_diag, evecs, optimize=True)

    idx_f = int(np.argmin(np.abs(s - (-4.5))))
    idx_a = int(np.argmin(np.abs(s - 23.5)))
    sample_every = 10
    n_samp = n_steps // sample_every + 1
    times_ps = np.arange(n_samp) * (sample_every * dt * AU_TIME_TO_PS)
    # Monitor interior survival norm strictly between s_flux and s_asy so
    # P_diss(t) + P_refl(t) + P_interior(t) = 1.0000 identically at every instant t!
    interior_mask = (s >= s[idx_f]) & (s <= s[idx_a])

    def propagate_single(mode: str, rng=None):
        psi = np.zeros((n_st, len(s)), dtype=np.complex128)
        psi[0] = psi_in_s
        cum_diss = 0.0
        cum_refl = 0.0
        cum_e_bulk = 0.0
        n_jumps = 0

        hist_diss = np.zeros(n_samp)
        hist_refl = np.zeros(n_samp)
        hist_int = np.zeros(n_samp)
        hist_nph = np.zeros(n_samp)
        hist_ebulk = np.zeros(n_samp)
        sqrt_n = np.sqrt(np.arange(1, n_st, dtype=np.float64))

        for step in range(n_steps + 1):
            if step % sample_every == 0:
                k_s = step // sample_every
                pop_int_n = np.sum(np.abs(psi[:, interior_mask]) ** 2, axis=1) * ds
                hist_diss[k_s] = cum_diss
                hist_refl[k_s] = cum_refl
                hist_int[k_s] = float(np.sum(pop_int_n))
                hist_nph[k_s] = float(np.sum(n_vec * pop_int_n))
                hist_ebulk[k_s] = cum_e_bulk

            if step == n_steps:
                break

            # Signed instantaneous fluxes across s_flux and s_asy (exact continuity equation!)
            dpsi_f, dpsi_a = spectral_ds_at_indices(psi, ks, [idx_f, idx_a])
            j_diss = float((-1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi[:, idx_f]) * dpsi_f)))
            j_refl = float((+1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi[:, idx_a]) * dpsi_a)))
            cum_diss += j_diss * dt
            cum_refl += j_refl * dt

            if mode == "unitary":
                psi = np.einsum("smn,ns->ms", P_half, psi)
                psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
                psi = np.einsum("smn,ns->ms", P_half, psi)

            elif mode == "naive_nonherm":
                psi *= damp_half[:, None]
                psi = np.einsum("smn,ns->ms", P_half, psi)
                psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
                psi = np.einsum("smn,ns->ms", P_half, psi)
                psi *= damp_half[:, None]

            elif mode == "mcwf":
                # Apply MCWF only to the interior+scattering region (standard Dalibard-Castin-Molmer)
                pop_n = np.sum(np.abs(psi) ** 2, axis=1) * ds
                norm_before = float(np.sum(pop_n))
                if norm_before > 1e-12:
                    n_expect = float(np.sum(n_vec * pop_n))
                    dp_jump = gamma_au * (n_expect / norm_before) * dt
                    if rng.random() < dp_jump:
                        psi_jump = np.zeros_like(psi)
                        psi_jump[:-1] = sqrt_n[:, None] * psi[1:]
                        norm_jump = float(np.sum(np.abs(psi_jump) ** 2) * ds)
                        if norm_jump > 1e-16:
                            psi = psi_jump * math.sqrt(norm_before / norm_jump)
                            cum_e_bulk += p.hw_mev * norm_before
                            n_jumps += 1
                    else:
                        # Unitary + CAP reference norm so we renormalize ONLY the phonon-damping loss
                        psi_u = np.einsum("smn,ns->ms", P_half, psi)
                        psi_u = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi_u, axis=-1), axis=-1)
                        psi_u = np.einsum("smn,ns->ms", P_half, psi_u)
                        norm_u = float(np.sum(np.abs(psi_u) ** 2) * ds)

                        psi = psi * damp_half[:, None]
                        psi = np.einsum("smn,ns->ms", P_half, psi)
                        psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
                        psi = np.einsum("smn,ns->ms", P_half, psi)
                        psi = psi * damp_half[:, None]
                        norm_d = float(np.sum(np.abs(psi) ** 2) * ds)
                        if norm_d > 1e-16:
                            psi *= math.sqrt(norm_u / norm_d)

        return {
            "diss": hist_diss,
            "refl": hist_refl,
            "interior": hist_int,
            "nph": hist_nph,
            "ebulk_mev": hist_ebulk,
            "n_jumps": n_jumps,
        }

    res_u = propagate_single("unitary")
    res_nh = propagate_single("naive_nonherm")

    rng = np.random.default_rng(seed)
    mcwf_acc = {k: np.zeros(n_samp) for k in ("diss", "refl", "interior", "nph", "ebulk_mev")}
    total_jumps = 0
    for _ in range(n_traj):
        r = propagate_single("mcwf", rng=rng)
        for k in mcwf_acc:
            mcwf_acc[k] += r[k] / n_traj
        total_jumps += r["n_jumps"]
    mcwf_acc["avg_jumps"] = total_jumps / n_traj

    return {
        "times_ps": times_ps,
        "unitary": res_u,
        "naive_nonherm": res_nh,
        "mcwf": mcwf_acc,
    }


# ---------------------------------------------------------------------------
# Main Verification Suite & Plotting
# ---------------------------------------------------------------------------
def main():
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    s, ds, ks = make_s_grid(ns=512, s_min=-16.0, s_max=40.0)
    energies_ev = np.linspace(0.010, 0.220, 211)  # 1 meV spacing
    energies_ha = energies_ev * EV_TO_HA

    p_mod = ModelParams(m_mol=M_H2, dz_eq_ang=0.06, eta_soft=0.18)
    psi_in_h2 = make_initial_wavepacket(s, s0=15.0, delta_s=0.46, e0_ev=0.075, m_mol=M_H2, ks=ks)

    dt = 15.0
    n_steps = 9000  # 135,000 au = 3.27 ps (tightly converges sharp Feshbach resonances)

    print("=" * 74)
    print("PD-TDWP 1D+1D Minimal Numerical Verification Prototype (v2: Physical Polaron)")
    print("=" * 74)
    print(
        f"System: H2 on Pt1 (hw={p_mod.hw_mev:.1f} meV, z0={p_mod.z0_bohr*BOHR_TO_ANG:.4f} A, "
        f"dz_eq={p_mod.dz_eq_ang:.2f} A, Huang-Rhys S={p_mod.huang_rhys:.2f}, T={n_steps*dt*AU_TIME_TO_PS:.2f} ps)"
    )

    # ------------------------------------------------------------------
    # Benchmark 0: Rigid 1D baseline (n_st=1, zero coupling)
    # ------------------------------------------------------------------
    p_rigid = ModelParams(m_mol=M_H2, lambda_bar=0.0, dz_eq_ang=0.0, eta_soft=0.0)
    res_rigid = run_pd_tdwp_prediag(p_rigid, s, ds, ks, psi_in_h2, energies_ha, n_st=1, dt=dt, n_steps=n_steps)
    p_rigid_diss = res_rigid["p_diss"][0]
    p_rigid_scat = res_rigid["p_scat"][0]
    rigid_unitarity_err = float(np.max(np.abs(p_rigid_diss + p_rigid_scat - 1.0)))
    low_mask = (energies_ev >= 0.015) & (energies_ev <= 0.075)
    res_idx = int(np.argmax(p_rigid_diss[low_mask]))
    e_res_rigid_ev = float(energies_ev[low_mask][res_idx])
    p_res_rigid = float(p_rigid_diss[low_mask][res_idx])
    print(
        f"[Rigid 1D] Unitarity max|P_d+P_s-1| = {rigid_unitarity_err:.2e}, "
        f"rem_norm = {res_rigid['remaining_norm']:.2e}, "
        f"Low-E resonance at E = {e_res_rigid_ev*1e3:.1f} meV (P = {p_res_rigid:.4f})"
    )

    # ------------------------------------------------------------------
    # Benchmark 1: Exact 2D Grid vs PD-TDWP (GH, LVC, QVC) at dz_eq = 0.06 A
    # ------------------------------------------------------------------
    n_st_bench = 18
    print(f"\n[Benchmark 1] Exact 2D FFT Reference (512 x 96 grid) vs PD-TDWP (N_st={n_st_bench})...")
    res_2d = run_exact_2d(
        p_mod, s, ds, ks, psi_in_h2, energies_ha, n_proj=n_st_bench, dt=dt, n_steps=n_steps, nq=96, q_max_bohr=0.90
    )
    res_gh = run_pd_tdwp_prediag(p_mod, s, ds, ks, psi_in_h2, energies_ha, n_st=n_st_bench, dt=dt, n_steps=n_steps)
    res_lvc = run_pd_tdwp_lvc_qvc(
        p_mod, s, ds, ks, psi_in_h2, energies_ha, n_st=n_st_bench, include_qvc=False, dt=dt, n_steps=n_steps
    )
    res_qvc = run_pd_tdwp_lvc_qvc(
        p_mod, s, ds, ks, psi_in_h2, energies_ha, n_st=n_st_bench, include_qvc=True, dt=dt, n_steps=n_steps
    )

    p2d_tot = np.sum(res_2d["p_diss"], axis=0)
    pgh_tot = np.sum(res_gh["p_diss"], axis=0)
    plvc_tot = np.sum(res_lvc["p_diss"], axis=0)
    pqvc_tot = np.sum(res_qvc["p_diss"], axis=0)

    err_gh_vs_2d = float(np.max(np.abs(pgh_tot - p2d_tot)))
    err_gh_med_vs_2d = float(np.median(np.abs(pgh_tot - p2d_tot)))
    err_gh_rms_vs_2d = float(np.sqrt(np.mean((pgh_tot - p2d_tot) ** 2)))
    err_gh_ch_vs_2d = float(np.max(np.abs(res_gh["p_diss"] - res_2d["p_diss"])))
    err_gh_adb_vs_2d = float(np.max(np.abs(res_gh["p_diss_adb"] - res_2d["p_diss_adb"])))
    err_lvc_vs_2d = float(np.max(np.abs(plvc_tot - p2d_tot)))
    err_qvc_vs_2d = float(np.max(np.abs(pqvc_tot - p2d_tot)))
    err_qvc_rms_vs_2d = float(np.sqrt(np.mean((pqvc_tot - p2d_tot) ** 2)))
    err_lvc_rms_vs_2d = float(np.sqrt(np.mean((plvc_tot - p2d_tot) ** 2)))

    u_gh_vec = np.abs(np.sum(res_gh["p_diss"] + res_gh["p_scat"], axis=0) - 1.0)
    u_2d_vec = np.abs(np.sum(res_2d["p_diss"] + res_2d["p_scat"], axis=0) - 1.0)
    u_qvc_vec = np.abs(np.sum(res_qvc["p_diss"] + res_qvc["p_scat"], axis=0) - 1.0)
    unitarity_2d = float(np.max(u_2d_vec))
    unitarity_gh = float(np.max(u_gh_vec))
    unitarity_qvc = float(np.max(u_qvc_vec))
    unitarity_gh_med = float(np.median(u_gh_vec))
    unitarity_gh_hiE = float(np.max(u_gh_vec[energies_ev >= 0.080]))

    closed_mask = energies_ev < (p_mod.hw_mev * 1e-3 - 0.001)
    closed_flux_gh = float(np.max(np.abs(res_gh["p_scat"][1:, closed_mask])))

    # Bare vs local-adiabatic phonon energy transfer at s_flux
    dn_bare_mev = np.arange(n_st_bench) * p_mod.hw_mev
    dn_adb_mev = (res_gh["evals_f"] - res_gh["evals_f"][0]) * HA_TO_MEV
    dE_diss_bare_2d = (dn_bare_mev @ res_2d["p_diss"]) / np.maximum(p2d_tot, 1e-12)
    dE_diss_bare_gh = (dn_bare_mev @ res_gh["p_diss"]) / np.maximum(pgh_tot, 1e-12)
    dE_diss_adb_gh = (dn_adb_mev @ res_gh["p_diss_adb"]) / np.maximum(pgh_tot, 1e-12)
    p_scat_tot_gh = np.sum(res_gh["p_scat"], axis=0)
    dE_scat_gh = (dn_bare_mev @ res_gh["p_scat"]) / np.maximum(p_scat_tot_gh, 1e-12)

    print(f"  Timings: 2D={res_2d['elapsed_s']:.2f}s, GH={res_gh['elapsed_s']:.2f}s, LVC={res_lvc['elapsed_s']:.2f}s, QVC={res_qvc['elapsed_s']:.2f}s")
    print(f"  rem_norm: 2D={res_2d['remaining_norm']:.2e}, GH={res_gh['remaining_norm']:.2e}, QVC={res_qvc['remaining_norm']:.2e}")
    print(f"  GH Pre-diag vs Exact 2D:  max|dP|={err_gh_vs_2d:.3e}, rms={err_gh_rms_vs_2d:.3e}, med={err_gh_med_vs_2d:.3e}")
    print(f"  QVC Taylor  vs Exact 2D:  max|dP|={err_qvc_vs_2d:.3e}, rms={err_qvc_rms_vs_2d:.3e}  (captures 18% softening + V''_in)")
    print(f"  LVC Taylor  vs Exact 2D:  max|dP|={err_lvc_vs_2d:.3e}, rms={err_lvc_rms_vs_2d:.3e}  (misses 18% softening + V''_in)")
    print(f"  Unitarity |P_d+P_s-1| (GH): med={unitarity_gh_med:.2e}, E>=80meV max={unitarity_gh_hiE:.2e}, all-E max={unitarity_gh:.2e} (sharp Feshbach)")
    print(f"  Closed-channel max|P_scat(n>=1, E<19 meV)| = {closed_flux_gh:.2e}")

    # ------------------------------------------------------------------
    # Benchmark 2: Finite Surface Temperature T_s = 300 K (n0 = 0..4)
    # ------------------------------------------------------------------
    print("\n[Benchmark 2] Finite Surface Temperature T_s = 300 K Boltzmann Average (n0 = 0..4)...")
    t_surf = 300.0
    n0_list = [0, 1, 2, 3, 4]
    beta_ev = 1.0 / (KB_EV_PER_K * t_surf)
    raw_w = np.array([math.exp(-n0 * (p_mod.hw_mev * 1e-3) * beta_ev) for n0 in n0_list])
    z_exact = 1.0 / (1.0 - math.exp(-(p_mod.hw_mev * 1e-3) * beta_ev))
    weights_300k = raw_w / z_exact
    cov_300k = float(np.sum(weights_300k))
    weights_norm = weights_300k / cov_300k

    p_diss_by_n0 = {0: pgh_tot}
    for n0 in n0_list[1:]:
        r_n0 = run_pd_tdwp_prediag(
            p_mod, s, ds, ks, psi_in_h2, energies_ha, n_st=16, n0=n0, dt=dt, n_steps=n_steps
        )
        p_diss_by_n0[n0] = np.sum(r_n0["p_diss"], axis=0)
    p_diss_300k = sum(w * p_diss_by_n0[n0] for w, n0 in zip(weights_norm, n0_list))
    print(f"  n0=0..4 Boltzmann coverage at 300 K: {cov_300k*100:.2f}%")

    # ------------------------------------------------------------------
    # Benchmark 3: Strong Polaron Puckering (dz_eq = 0.14 A, S = 9.15)
    #              Bare Q=0 Basis vs Static Midpoint-Shifted Basis (S_eff = S/4)
    # ------------------------------------------------------------------
    p_pol = ModelParams(m_mol=M_H2, dz_eq_ang=0.14, eta_soft=0.18)
    q_mid = 0.5 * p_pol.dz_eq_bohr
    print(
        f"\n[Benchmark 3] Strong Polaron Puckering (dz_eq={p_pol.dz_eq_ang:.2f} A, "
        f"S={p_pol.huang_rhys:.2f}, S_eff_mid={p_pol.huang_rhys/4.0:.2f})..."
    )
    res_pol_ref = run_exact_2d(
        p_pol, s, ds, ks, psi_in_h2, energies_ha, n_proj=24, dt=dt, n_steps=n_steps, nq=112, q_max_bohr=1.10
    )
    # Use adiabatic sum on 2D ref (all 24 local states cover 100% of shifted chemisorbed product!)
    p_pol_ref = np.sum(res_pol_ref["p_diss_adb"], axis=0)

    n_st_sweep = [6, 8, 10, 12, 14, 16, 20, 24]
    err_bare_list = []
    err_mid_list = []
    for nst in n_st_sweep:
        rb = run_pd_tdwp_prediag(
            p_pol, s, ds, ks, psi_in_h2, energies_ha, n_st=nst, q_shift_bohr=0.0, dt=dt, n_steps=n_steps
        )
        rm = run_pd_tdwp_prediag(
            p_pol, s, ds, ks, psi_in_h2, energies_ha, n_st=nst, q_shift_bohr=q_mid, dt=dt, n_steps=n_steps
        )
        eb = float(np.max(np.abs(np.sum(rb["p_diss_adb"], axis=0) - p_pol_ref)))
        em = float(np.max(np.abs(np.sum(rm["p_diss_adb"], axis=0) - p_pol_ref)))
        err_bare_list.append(eb)
        err_mid_list.append(em)
        print(f"  N_st={nst:2d}: bare Q=0 max|dP| = {eb:.3e}  |  static midpoint max|dP| = {em:.3e}")

    # ------------------------------------------------------------------
    # Benchmark 4: Narrow-Band Bulk Phonon Dissipation on Precursor Resonance
    # ------------------------------------------------------------------
    res_c_idx = int(np.argmax(pgh_tot[low_mask]))
    e_res_coupled_ev = float(energies_ev[low_mask][res_c_idx])
    print(
        f"\n[Benchmark 4] Bulk Phonon Dissipation at Resonance E={e_res_coupled_ev*1e3:.1f} meV "
        f"(hbar*Gamma = 2.0 meV, tau_ph = 329 fs, 40 MCWF trajectories)..."
    )
    res_diss_test = run_dissipation_comparison(
        p_mod, s, ds, ks, e_center_ev=e_res_coupled_ev, n_st=12, gamma_mev=2.0, dt=18.0, n_steps=3200, n_traj=40
    )
    u_tot_final = float(
        res_diss_test["unitary"]["diss"][-1]
        + res_diss_test["unitary"]["refl"][-1]
        + res_diss_test["unitary"]["interior"][-1]
    )
    nh_tot_final = float(
        res_diss_test["naive_nonherm"]["diss"][-1]
        + res_diss_test["naive_nonherm"]["refl"][-1]
        + res_diss_test["naive_nonherm"]["interior"][-1]
    )
    mc_tot_final = float(
        res_diss_test["mcwf"]["diss"][-1]
        + res_diss_test["mcwf"]["refl"][-1]
        + res_diss_test["mcwf"]["interior"][-1]
    )
    print(f"  Exact Continuity Check (P_diss + P_refl + P_interior):")
    print(
        f"    Unitary       : {u_tot_final:.5f} (P_diss={res_diss_test['unitary']['diss'][-1]:.4f}, "
        f"P_refl={res_diss_test['unitary']['refl'][-1]:.4f}, P_int={res_diss_test['unitary']['interior'][-1]:.4f})"
    )
    print(
        f"    Naive -iG/2   : {nh_tot_final:.5f} (ARTIFICIAL NORM LOSS = {1.0 - nh_tot_final:.4f}!!)"
    )
    print(
        f"    MCWF (40 traj): {mc_tot_final:.5f} (P_diss={res_diss_test['mcwf']['diss'][-1]:.4f}, "
        f"P_refl={res_diss_test['mcwf']['refl'][-1]:.4f}, avg_jumps={res_diss_test['mcwf']['avg_jumps']:.2f}, "
        f"E_bulk={res_diss_test['mcwf']['ebulk_mev'][-1]:.2f} meV)"
    )

    summary = {
        "model": {
            "m_mol_amu": M_H2 / AMU_TO_ME,
            "m_pt_amu": M_PT / AMU_TO_ME,
            "hw_mev": p_mod.hw_mev,
            "z0_ang": p_mod.z0_bohr * BOHR_TO_ANG,
            "dz_eq_mod_ang": p_mod.dz_eq_ang,
            "huang_rhys_mod": p_mod.huang_rhys,
            "dz_eq_strong_ang": p_pol.dz_eq_ang,
            "huang_rhys_strong": p_pol.huang_rhys,
            "eta_soft": p_mod.eta_soft,
            "propagation_ps": n_steps * dt * AU_TIME_TO_PS,
        },
        "benchmark1_accuracy": {
            "rigid_unitarity_err": rigid_unitarity_err,
            "rigid_lowE_resonance_mev": e_res_rigid_ev * 1e3,
            "coupled_lowE_resonance_mev": e_res_coupled_ev * 1e3,
            "gh_vs_2d_max_abs_tot": err_gh_vs_2d,
            "gh_vs_2d_rms_tot": err_gh_rms_vs_2d,
            "gh_vs_2d_med_tot": err_gh_med_vs_2d,
            "gh_vs_2d_max_abs_bare_ch": err_gh_ch_vs_2d,
            "gh_vs_2d_max_abs_adb_ch": err_gh_adb_vs_2d,
            "qvc_vs_2d_max_abs_tot": err_qvc_vs_2d,
            "qvc_vs_2d_rms_tot": err_qvc_rms_vs_2d,
            "lvc_vs_2d_max_abs_tot": err_lvc_vs_2d,
            "lvc_vs_2d_rms_tot": err_lvc_rms_vs_2d,
            "unitarity_err_2d": unitarity_2d,
            "unitarity_err_gh_all": unitarity_gh,
            "unitarity_err_gh_median": unitarity_gh_med,
            "unitarity_err_gh_Ege80meV": unitarity_gh_hiE,
            "unitarity_err_qvc": unitarity_qvc,
            "closed_channel_max_flux": closed_flux_gh,
            "elapsed_s_2d": res_2d["elapsed_s"],
            "elapsed_s_gh": res_gh["elapsed_s"],
            "elapsed_s_qvc": res_qvc["elapsed_s"],
            "elapsed_s_lvc": res_lvc["elapsed_s"],
        },
        "benchmark2_300K": {
            "n0_coverage_pct": cov_300k * 100.0,
            "weights_n0": weights_300k.tolist(),
        },
        "benchmark3_polaron_compression": {
            "n_st": n_st_sweep,
            "bare_q0_max_err": err_bare_list,
            "static_midpoint_max_err": err_mid_list,
        },
        "benchmark4_dissipation": {
            "e_center_mev": e_res_coupled_ev * 1e3,
            "gamma_mev": 2.0,
            "unitary_total_prob": u_tot_final,
            "naive_nonherm_total_prob": nh_tot_final,
            "naive_norm_loss": 1.0 - nh_tot_final,
            "mcwf_total_prob": mc_tot_final,
            "mcwf_avg_jumps": float(res_diss_test["mcwf"]["avg_jumps"]),
            "mcwf_bulk_energy_mev": float(res_diss_test["mcwf"]["ebulk_mev"][-1]),
            "unitary_p_diss": float(res_diss_test["unitary"]["diss"][-1]),
            "naive_p_diss": float(res_diss_test["naive_nonherm"]["diss"][-1]),
            "mcwf_p_diss": float(res_diss_test["mcwf"]["diss"][-1]),
        },
    }
    with open(out_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        out_dir / "benchmark_curves.npz",
        energies_ev=energies_ev,
        p_rigid_diss=p_rigid_diss,
        p2d_tot=p2d_tot,
        pgh_tot=pgh_tot,
        pqvc_tot=pqvc_tot,
        plvc_tot=plvc_tot,
        p_diss_adb=res_gh["p_diss_adb"],
        p_scat_gh=res_gh["p_scat"],
        dE_diss_bare_2d=dE_diss_bare_2d,
        dE_diss_bare_gh=dE_diss_bare_gh,
        dE_diss_adb_gh=dE_diss_adb_gh,
        dE_scat_gh=dE_scat_gh,
        p_diss_300k=p_diss_300k,
        n_st_sweep=np.array(n_st_sweep),
        err_bare_list=np.array(err_bare_list),
        err_mid_list=np.array(err_mid_list),
        t_ps=res_diss_test["times_ps"],
        u_diss=res_diss_test["unitary"]["diss"],
        u_refl=res_diss_test["unitary"]["refl"],
        u_int=res_diss_test["unitary"]["interior"],
        u_nph=res_diss_test["unitary"]["nph"],
        nh_diss=res_diss_test["naive_nonherm"]["diss"],
        nh_refl=res_diss_test["naive_nonherm"]["refl"],
        nh_int=res_diss_test["naive_nonherm"]["interior"],
        mc_diss=res_diss_test["mcwf"]["diss"],
        mc_refl=res_diss_test["mcwf"]["refl"],
        mc_int=res_diss_test["mcwf"]["interior"],
        mc_nph=res_diss_test["mcwf"]["nph"],
    )

    # ------------------------------------------------------------------
    # Publication-Quality Diagnostic Plots
    # ------------------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11.2,
            "legend.fontsize": 8.4,
            "figure.dpi": 220,
        }
    )

    # Figure 1: 4-Panel Accuracy, Channel Fluxes, Bare vs Adiabatic Energy Transfer, and 300 K
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.3))

    ax = axes[0, 0]
    ax.plot(energies_ev * 1e3, p_rigid_diss, "--", color="0.55", lw=1.4, label="Rigid 1D (frozen Pt$_1$)")
    ax.plot(energies_ev * 1e3, p2d_tot, "-", color="k", lw=2.4, label="Exact 2D (s, Q) Grid Ref")
    ax.plot(
        energies_ev * 1e3,
        pgh_tot,
        ":",
        color="#d62728",
        lw=2.2,
        label=f"PD-TDWP GH Pre-diag (err={err_gh_vs_2d:.1e})",
    )
    ax.plot(
        energies_ev * 1e3,
        pqvc_tot,
        "-.",
        color="#1f77b4",
        lw=1.5,
        label=f"PD-TDWP QVC Taylor (err={err_qvc_vs_2d:.1e})",
    )
    ax.plot(
        energies_ev * 1e3,
        plvc_tot,
        "--",
        color="#ff7f0e",
        lw=1.3,
        label=f"PD-TDWP LVC Taylor (err={err_lvc_vs_2d:.1e})",
    )
    ax.axvline(p_mod.hw_mev, color="purple", ls=":", lw=1.1, alpha=0.7, label=r"1-phonon $\hbar\omega=20$ meV")
    ax.set_xlabel("Incident Energy $E_i$ (meV)")
    ax.set_ylabel("Total Dissociation Probability $P_{\\mathrm{diss}}$")
    ax.set_title("(a) Exact 2D vs PD-TDWP ($T_s=0$ K, $\\Delta z_{\\mathrm{eq}}=0.06$ Å, 18% softening)")
    ax.set_xlim(10, 200)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for n_ch in range(4):
        ax.plot(
            energies_ev * 1e3,
            res_gh["p_diss_adb"][n_ch],
            "-",
            color=colors[n_ch],
            lw=1.7,
            label=f"$P^{{\\mathrm{{diss,adb}}}}_{{0\\to {n_ch}}}$",
        )
    ax.plot(
        energies_ev * 1e3,
        res_gh["p_scat"][1],
        "--",
        color="#d62728",
        lw=1.5,
        label="$P^{\\mathrm{scat}}_{0\\to 1}$ (opens at 20 meV)",
    )
    ax.axvline(p_mod.hw_mev, color="purple", ls=":", lw=1.1, alpha=0.7)
    ax.set_xlabel("Incident Energy $E_i$ (meV)")
    ax.set_ylabel("Channel-Resolved Probability")
    ax.set_title("(b) State-Resolved Dissociation (Local Adiabatic) & Inelastic Scattering")
    ax.set_xlim(10, 200)
    ax.set_ylim(-0.02, 0.95)
    ax.legend(ncol=2, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    mask_d = pgh_tot > 0.015
    mask_s = p_scat_tot_gh > 0.025
    ax.plot(
        energies_ev[mask_d] * 1e3,
        dE_diss_bare_2d[mask_d],
        "-",
        color="k",
        lw=2.2,
        label="Bare $\\langle\\Delta E_{\\mathrm{ph}}^{\\mathrm{diss}}\\rangle$ (2D Ref, incl. polaron dressing)",
    )
    ax.plot(
        energies_ev[mask_d] * 1e3,
        dE_diss_bare_gh[mask_d],
        ":",
        color="#d62728",
        lw=2.1,
        label="Bare $\\langle\\Delta E_{\\mathrm{ph}}^{\\mathrm{diss}}\\rangle$ (PD-TDWP GH)",
    )
    ax.plot(
        energies_ev[mask_d] * 1e3,
        dE_diss_adb_gh[mask_d],
        "-.",
        color="#2ca02c",
        lw=1.8,
        label="Local-Adiabatic $\\langle\\Delta E_{\\mathrm{vib}}^{\\mathrm{diss}}\\rangle$ (dynamical only)",
    )
    ax.plot(
        energies_ev[mask_s] * 1e3,
        dE_scat_gh[mask_s],
        "--",
        color="#1f77b4",
        lw=1.6,
        label="Asymptotic $\\langle\\Delta E_{\\mathrm{ph}}^{\\mathrm{scat}}\\rangle$ ($P_{\\mathrm{scat}}>2.5\\%$)",
    )
    ax.axvline(p_mod.hw_mev, color="purple", ls=":", lw=1.1, alpha=0.7)
    ax.set_xlabel("Incident Energy $E_i$ (meV)")
    ax.set_ylabel("Mean Phonon Energy Transfer (meV)")
    ax.set_title("(c) Quantized Phonon Energy Transfer: Bare vs Local-Adiabatic Projection")
    ax.set_xlim(10, 200)
    ax.set_ylim(-4, 112)
    ax.legend(loc="lower right", frameon=True, fontsize=7.9)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(energies_ev * 1e3, p_diss_by_n0[0], "-", color="#1f77b4", lw=1.8, label="$n_0=0$ ($T_s=0$ K)")
    ax.plot(energies_ev * 1e3, p_diss_by_n0[1], "--", color="#ff7f0e", lw=1.4, label="$n_0=1$ (1 phonon excited)")
    ax.plot(energies_ev * 1e3, p_diss_by_n0[2], ":", color="#2ca02c", lw=1.4, label="$n_0=2$ (2 phonons excited)")
    ax.plot(energies_ev * 1e3, p_diss_300k, "-", color="#d62728", lw=2.2, label="Boltzmann Avg ($T_s=300$ K)")
    ax.set_xlabel("Incident Energy $E_i$ (meV)")
    ax.set_ylabel("Total Dissociation Probability $P_{\\mathrm{diss}}$")
    ax.set_title("(d) Finite-Temperature Surface Broadening ($T_s = 0$ K vs $300$ K)")
    ax.set_xlim(10, 140)
    ax.set_ylim(-0.02, 1.03)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_dir / "fig1_method_benchmark.png", dpi=220)
    plt.close(fig)

    # Figure 2: Polaron Midpoint Basis Compression + Dissipation Continuity Check
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))

    ax = axes[0]
    ax.semilogy(
        n_st_sweep, err_bare_list, "o-", color="#d62728", lw=2.0, ms=6, label="Bare $Q=0$ Basis ($S=9.15$)"
    )
    ax.semilogy(
        n_st_sweep,
        err_mid_list,
        "s-",
        color="#1f77b4",
        lw=2.0,
        ms=6,
        label="Static Midpoint Basis ($S_{\\mathrm{eff}}=S/4=2.29$)",
    )
    ax.axhline(1e-4, color="0.4", ls="--", lw=1.0, label="Benchmark target $10^{-4}$")
    ax.set_xlabel("Number of Phonon Basis States $N_{\\mathrm{st}}$")
    ax.set_ylabel("Max Absolute Error $\\max_E |\\Delta P_{\\mathrm{diss}}(E)|$")
    ax.set_title("(a) Strong Polaron Shift ($\\Delta z_{\\mathrm{eq}}=0.14$ Å): 4$\\times$ $S_{\\mathrm{eff}}$ Compression")
    ax.set_xticks(n_st_sweep)
    ax.legend(loc="lower left", frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    t_ps = res_diss_test["times_ps"]
    u_sum = res_diss_test["unitary"]["diss"] + res_diss_test["unitary"]["refl"] + res_diss_test["unitary"]["interior"]
    nh_sum = (
        res_diss_test["naive_nonherm"]["diss"]
        + res_diss_test["naive_nonherm"]["refl"]
        + res_diss_test["naive_nonherm"]["interior"]
    )
    mc_sum = res_diss_test["mcwf"]["diss"] + res_diss_test["mcwf"]["refl"] + res_diss_test["mcwf"]["interior"]

    l1, = ax.plot(t_ps, u_sum, "-", color="k", lw=2.0, label=f"Unitary $P_{{tot}}$ ({u_sum[-1]:.4f})")
    l2, = ax.plot(t_ps, mc_sum, "--", color="#1f77b4", lw=2.2, label=f"MCWF $P_{{tot}}$ ({mc_sum[-1]:.4f}, conserved)")
    l3, = ax.plot(t_ps, nh_sum, "-.", color="#d62728", lw=2.0, label=f"Naive $-i\\Gamma/2$ $P_{{tot}}$ ({nh_sum[-1]:.3f}, LOST!)")
    ax.set_xlabel("Propagation Time $t$ (ps)")
    ax.set_ylabel("Total Molecular Probability $P_{\\mathrm{diss}}+P_{\\mathrm{refl}}+P_{\\mathrm{int}}$")
    ax.set_ylim(0.0, 1.15)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l4, = ax2.plot(t_ps, res_diss_test["unitary"]["nph"], ":", color="0.45", lw=1.7, label="Unitary $\\langle n_{\\mathrm{ph}}(t)\\rangle$ (right axis)")
    l5, = ax2.plot(t_ps, res_diss_test["mcwf"]["nph"], "-", color="#2ca02c", lw=1.8, label="MCWF $\\langle n_{\\mathrm{ph}}(t)\\rangle$ (damped, right axis)")
    ax2.set_ylabel("Interior Mean Phonon Quanta $\\langle n_{\\mathrm{ph}}(t)\\rangle$", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    max_nph = max(float(np.max(res_diss_test["unitary"]["nph"])), float(np.max(res_diss_test["mcwf"]["nph"])))
    ax2.set_ylim(0.0, max_nph * 1.15)

    ax.set_title(f"(b) Bulk Damping at Resonance ($E={e_res_coupled_ev*1e3:.1f}$ meV, $\\hbar\\Gamma=2$ meV)")
    lines = [l1, l2, l3, l4, l5]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, fontsize=7.8)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_polaron_and_dissipation.png", dpi=220)
    plt.close(fig)

    print(f"\nSaved numerical summary & figures to: {out_dir}")


if __name__ == "__main__":
    main()
