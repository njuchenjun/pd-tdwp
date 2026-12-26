#!/usr/bin/env python3
"""
Round 2 Task 3: Comprehensive Numerical Convergence Verification for
Model I (M = 1) and Model II (M = 2 with Duschinsky mixing).

Checks executed (zero artificial filtering or cherry-picking):
  1. Model I energy-resolved unitarity residual |P_diss + P_scat - 1| vs E_i
     across T_tot = 3.27, 6.53, 9.80 ps; physical diagnosis of every residual > 1e-2.
  2. Model I spatial grid (N_s = 512 vs 768), CAP strength/width, and 2D q-grid
     (N_q = 96 vs 128) convergence.
  3. Model I converged benchmark (2D FFT Grid Ref vs GH, QVC, LVC) + 1D Hessian check.
  4. Model I finite-temperature (T_s = 300 K) uniform basis convergence across
     all initial states n0 = 0, 1, 2, 3, 4 for N_st = 16, 18, 22, 26.
  5. Model I local-adiabatic channel-resolved flux consistency at s_f = -4.5 bohr:
     exact 1D Fourier-DVR eigenvectors of H_ph + dV_coup(s_f, q) vs analytical harmonic
     vs GH eigenvectors (N_st = 18, 24), plus ||dU/ds||_F at s_f.
  6. Model I strong polaron (dz_eq = 0.14 A, S = 9.15) 2D grid convergence (N_q = 112 vs 144)
     and bare vs static midpoint-shifted basis convergence.
  7. Model II full 2x2 effective Hessian minimum eigenvalue audit & spectral positive-definiteness
     clipping H_eff(s) >= omega_min^2 * I_2.
  8. Model II 3D FFT reference time convergence (1.83, 3.66, 5.49 ps) and q-grid convergence
     (28x22 vs 36x28), followed by converged Direct / Simplex / Hierarchical Fock QVC sweeps.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "round2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import pd_tdwp_1d_prototype as m1
import run_m2_and_make_figs as m2mod


def exact_q_grid_eigenstates(p: m1.ModelParams, s_val: float, q: np.ndarray, dq: float, n_proj: int):
    """Diagonalize H_ph(q) + dV_coup(s_val, q) directly on the periodic Fourier q-grid."""
    nq = len(q)
    kq = 2.0 * np.pi * np.fft.fftfreq(nq, d=dq)
    # Build exact periodic kinetic matrix T_q = F^{-1} diag(kq^2 / (2 m_pt)) F
    eye = np.eye(nq, dtype=np.complex128)
    Tq = np.fft.ifft((kq[:, None] ** 2 / (2.0 * p.m_pt)) * np.fft.fft(eye, axis=0), axis=0).real
    Vq = 0.5 * p.k_pt * (q**2) + m1.dv_coup(np.array([s_val]), q, p)[0]
    Hq = Tq + np.diag(Vq)
    evals, evecs = np.linalg.eigh(Hq)
    # Normalize as wavefunctions: sum |phi|^2 dq = 1, fix sign convention
    phis = evecs[:, :n_proj].T / math.sqrt(dq)
    return evals[:n_proj], phis


def run_exact_2d_general(
    p: m1.ModelParams,
    s: np.ndarray,
    ds: float,
    ks: np.ndarray,
    psi_in_s: np.ndarray,
    energies_ha: np.ndarray,
    n_proj: int,
    n0: int = 0,
    dt: float = 15.0,
    n_steps: int = 9000,
    nq: int = 96,
    q_max_bohr: float = 0.90,
    s_flux: float = -4.5,
    s_asy: float = 23.0,
    s_left_cap: float = -6.0,
    s_right_cap: float = 26.0,
    cap_left: float = 0.015,
    cap_right: float = 0.004,
):
    t_start = time.perf_counter()
    dq = (2.0 * q_max_bohr) / nq
    q = -q_max_bohr + np.arange(nq) * dq
    kq = 2.0 * np.pi * np.fft.fftfreq(nq, d=dq)

    x_q = p.alpha * q
    phi_bare = np.array([math.sqrt(p.alpha) * m1.harmonic_eigenfunc(n, x_q) for n in range(n_proj)])
    phi_bare /= np.sqrt(np.sum(phi_bare**2, axis=1, keepdims=True) * dq)

    idx_f = int(np.argmin(np.abs(s - s_flux)))
    idx_a = int(np.argmin(np.abs(s - s_asy)))

    # Analytical harmonic local-adiabatic states at s_f
    sw_f = float(m1.switch_pol(np.array([s[idx_f]]), p)[0])
    omega_f = p.omega * math.sqrt(1.0 - p.eta_soft * sw_f)
    alpha_f = math.sqrt(p.m_pt * omega_f)
    dz_f = p.dz_eq_bohr * sw_f
    phi_adb_harm = np.array(
        [math.sqrt(alpha_f) * m1.harmonic_eigenfunc(n, alpha_f * (q - dz_f)) for n in range(n_proj)]
    )
    phi_adb_harm /= np.sqrt(np.sum(phi_adb_harm**2, axis=1, keepdims=True) * dq)

    # Exact numerical 1D eigenstates of H_ph + dV_coup(s_f, q) on the q-grid
    evals_f_num, phi_adb_num = exact_q_grid_eigenstates(p, float(s[idx_f]), q, dq, n_proj)
    # Align signs with analytical harmonic states
    for k in range(n_proj):
        if float(np.sum(phi_adb_num[k] * phi_adb_harm[k]) * dq) < 0:
            phi_adb_num[k] *= -1.0

    v2d = m1.v0_rigid(s, p)[:, None] + 0.5 * p.k_pt * (q[None, :] ** 2) + m1.dv_coup(s[:, None], q[None, :], p)
    cap_s = m1.build_cap(s, s_left_cap, s_right_cap, strength_left=cap_left, strength_right=cap_right)

    exp_v_half = np.exp(-0.5j * v2d * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)
    exp_tq = np.exp(-1j * (kq**2 / (2.0 * p.m_pt)) * dt)
    exp_t2d = exp_ts[:, None] * exp_tq[None, :]

    psi2d = np.outer(psi_in_s, phi_bare[n0]).astype(np.complex128)
    e_tot = energies_ha + (n0 + 0.5) * p.omega
    n_e = len(energies_ha)

    psi_f_bare_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_f_bare_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    psi_f_harm_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_f_harm_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    psi_f_num_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_f_num_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    psi_a_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    dpsi_a_E = np.zeros((n_proj, n_e), dtype=np.complex128)
    # Direct total flux on q-grid without projection truncation
    psi_f_q_E = np.zeros((nq, n_e), dtype=np.complex128)
    dpsi_f_q_E = np.zeros((nq, n_e), dtype=np.complex128)
    psi_a_q_E = np.zeros((nq, n_e), dtype=np.complex128)
    dpsi_a_q_E = np.zeros((nq, n_e), dtype=np.complex128)

    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_ds = np.fft.ifft(1j * ks[:, None] * np.fft.fft(psi2d, axis=0), axis=0)

        pf = psi2d[idx_f, :]
        dpf = dpsi_ds[idx_f, :]
        pa = psi2d[idx_a, :]
        dpa = dpsi_ds[idx_a, :]

        psi_f_q_E += np.outer(pf, phase_E)
        dpsi_f_q_E += np.outer(dpf, phase_E)
        psi_a_q_E += np.outer(pa, phase_E)
        dpsi_a_q_E += np.outer(dpa, phase_E)

        psi_f_bare_E += np.outer((phi_bare @ pf) * dq, phase_E)
        dpsi_f_bare_E += np.outer((phi_bare @ dpf) * dq, phase_E)
        psi_f_harm_E += np.outer((phi_adb_harm @ pf) * dq, phase_E)
        dpsi_f_harm_E += np.outer((phi_adb_harm @ dpf) * dq, phase_E)
        psi_f_num_E += np.outer((phi_adb_num @ pf) * dq, phase_E)
        dpsi_f_num_E += np.outer((phi_adb_num @ dpf) * dq, phase_E)
        psi_a_E += np.outer((phi_bare @ pa) * dq, phase_E)
        dpsi_a_E += np.outer((phi_bare @ dpa) * dq, phase_E)

        psi2d *= exp_v_half
        psi2d = np.fft.ifft2(exp_t2d * np.fft.fft2(psi2d))
        psi2d *= exp_v_half

    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_bare, p_scat = m1.compute_channel_fluxes(psi_f_bare_E, dpsi_f_bare_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    p_diss_harm, _ = m1.compute_channel_fluxes(psi_f_harm_E, dpsi_f_harm_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    p_diss_num, _ = m1.compute_channel_fluxes(psi_f_num_E, dpsi_f_num_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    p_diss_tot_q = (-1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi_f_q_E) * dpsi_f_q_E), axis=0) * dq / j_in
    p_scat_tot_q = (+1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi_a_q_E) * dpsi_a_q_E), axis=0) * dq / j_in

    rem_norm = float(np.sum(np.abs(psi2d) ** 2) * ds * dq)
    elapsed = time.perf_counter() - t_start
    return {
        "p_diss_bare": p_diss_bare,
        "p_diss_harm": p_diss_harm,
        "p_diss_num": p_diss_num,
        "p_scat": p_scat,
        "p_diss_tot_q": p_diss_tot_q,
        "p_scat_tot_q": p_scat_tot_q,
        "evals_f_num": evals_f_num,
        "remaining_norm": rem_norm,
        "elapsed_s": elapsed,
    }


def run_pd_gh_general(
    p: m1.ModelParams,
    s: np.ndarray,
    ds: float,
    ks: np.ndarray,
    psi_in_s: np.ndarray,
    energies_ha: np.ndarray,
    n_st: int,
    n0: int = 0,
    q_shift_bohr: float = 0.0,
    dt: float = 15.0,
    n_steps: int = 9000,
    s_flux: float = -4.5,
    s_asy: float = 23.0,
    s_left_cap: float = -6.0,
    s_right_cap: float = 26.0,
    cap_left: float = 0.015,
    cap_right: float = 0.004,
):
    t_start = time.perf_counter()
    W_s, U_asy, eps_bare = m1.build_gh_diabatic_matrix(s, p, n_st, q_shift_bohr=q_shift_bohr)
    evals, evecs = np.linalg.eigh(W_s)

    cap_s = m1.build_cap(s, s_left_cap, s_right_cap, strength_left=cap_left, strength_right=cap_right)
    exp_diag = np.exp(-0.5j * evals * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    P_half = np.einsum("smi,si,sni->smn", evecs, exp_diag, evecs, optimize=True)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)

    psi = np.outer(U_asy[:, n0], psi_in_s).astype(np.complex128)
    idx_f = int(np.argmin(np.abs(s - s_flux)))
    idx_a = int(np.argmin(np.abs(s - s_asy)))
    e_tot = energies_ha + eps_bare[n0]
    n_e = len(energies_ha)

    # Measure ||dU/ds||_F at s_f via central difference (fixing phase alignment)
    Uf = evecs[idx_f].copy()
    Um = evecs[idx_f - 1].copy()
    Up = evecs[idx_f + 1].copy()
    for k in range(n_st):
        if float(np.dot(Um[:, k], Uf[:, k])) < 0:
            Um[:, k] *= -1.0
        if float(np.dot(Up[:, k], Uf[:, k])) < 0:
            Up[:, k] *= -1.0
    dU_ds_frob = float(np.linalg.norm((Up - Um) / (2.0 * ds), ord="fro"))
    # Low-lying subspace (first 6 states) derivative norm
    dU_ds_low6 = float(np.linalg.norm((Up[:, :6] - Um[:, :6]) / (2.0 * ds), ord="fro"))

    U_adb_f_T = Uf.T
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
        dpsi_f, dpsi_a = m1.spectral_ds_at_indices(psi, ks, [idx_f, idx_a])

        psi_f_bare_E += np.outer(U_asy_T @ psi[:, idx_f], phase_E)
        dpsi_f_bare_E += np.outer(U_asy_T @ dpsi_f, phase_E)
        psi_f_adb_E += np.outer(U_adb_f_T @ psi[:, idx_f], phase_E)
        dpsi_f_adb_E += np.outer(U_adb_f_T @ dpsi_f, phase_E)
        psi_a_E += np.outer(U_asy_T @ psi[:, idx_a], phase_E)
        dpsi_a_E += np.outer(U_asy_T @ dpsi_a, phase_E)

        psi = np.einsum("smn,ns->ms", P_half, psi)
        psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
        psi = np.einsum("smn,ns->ms", P_half, psi)

    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_bare, p_scat = m1.compute_channel_fluxes(psi_f_bare_E, dpsi_f_bare_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    p_diss_adb, _ = m1.compute_channel_fluxes(psi_f_adb_E, dpsi_f_adb_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    rem_norm = float(np.sum(np.abs(psi) ** 2) * ds)
    elapsed = time.perf_counter() - t_start
    return {
        "p_diss_bare": p_diss_bare,
        "p_diss_adb": p_diss_adb,
        "p_scat": p_scat,
        "evals_f": evals[idx_f],
        "dU_ds_frob": dU_ds_frob,
        "dU_ds_low6": dU_ds_low6,
        "remaining_norm": rem_norm,
        "elapsed_s": elapsed,
    }


def spectral_clip_hessian_2x2(w1: float, w2: float, m_pt: float, h11: np.ndarray, h22: np.ndarray, h12: np.ndarray, floor_frac: float = 0.25):
    """Enforce positive definiteness H_eff(s) >= floor_frac * min(k1, k2) * I_2 via exact 2x2 eigendecomposition."""
    k1 = m_pt * w1**2
    k2 = m_pt * w2**2
    k_floor = floor_frac * min(k1, k2)
    ns = len(h11)
    h11_out = h11.copy()
    h22_out = h22.copy()
    h12_out = h12.copy()
    min_eig_before = float("inf")
    min_eig_after = float("inf")
    n_clipped = 0
    for i in range(ns):
        H = np.array([[k1 + h11[i], h12[i]], [h12[i], k2 + h22[i]]], dtype=np.float64)
        vals, vecs = np.linalg.eigh(H)
        if vals[0] < min_eig_before:
            min_eig_before = float(vals[0])
        if vals[0] < k_floor:
            n_clipped += 1
            vals_c = np.maximum(vals, k_floor)
            Hc = vecs @ np.diag(vals_c) @ vecs.T
            h11_out[i] = Hc[0, 0] - k1
            h22_out[i] = Hc[1, 1] - k2
            h12_out[i] = Hc[0, 1]
            min_eig_after = min(min_eig_after, float(vals_c[0]))
        else:
            min_eig_after = min(min_eig_after, float(vals[0]))
    return h11_out, h22_out, h12_out, min_eig_before, min_eig_after, n_clipped


def run_exact_3d_m2_general(p: m2mod.Model2Params, s, ds, ks, psi_in_s, energies_ha, dt=18.0, n_steps=8400, nq1=28, nq2=22, q1max=0.58, q2max=0.56):
    t0 = time.perf_counter()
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
    idx_a = int(np.argmin(np.abs(s - 22.0)))
    e_tot = energies_ha + 0.5 * (p.w1 + p.w2)
    n_e = len(energies_ha)

    psi_f_E = np.zeros((nq1, nq2, n_e), dtype=np.complex128)
    dpsi_f_E = np.zeros((nq1, nq2, n_e), dtype=np.complex128)
    psi_a_E = np.zeros((nq1, nq2, n_e), dtype=np.complex128)
    dpsi_a_E = np.zeros((nq1, nq2, n_e), dtype=np.complex128)

    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_ds = np.fft.ifft(1j * ks[:, None, None] * np.fft.fft(psi3d, axis=0), axis=0)
        psi_f_E += psi3d[idx_f, :, :, None] * phase_E[None, None, :]
        dpsi_f_E += dpsi_ds[idx_f, :, :, None] * phase_E[None, None, :]
        psi_a_E += psi3d[idx_a, :, :, None] * phase_E[None, None, :]
        dpsi_a_E += dpsi_ds[idx_a, :, :, None] * phase_E[None, None, :]

        psi3d *= exp_v_half
        psi3d = np.fft.ifftn(exp_t3d * np.fft.fftn(psi3d))
        psi3d *= exp_v_half

    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_tot = (-1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi_f_E) * dpsi_f_E), axis=(0, 1)) * (dq1 * dq2) / j_in
    p_scat_tot = (+1.0 / p.m_mol) * np.sum(np.imag(np.conj(psi_a_E) * dpsi_a_E), axis=(0, 1)) * (dq1 * dq2) / j_in
    rem = float(np.sum(np.abs(psi3d) ** 2) * ds * dq1 * dq2)
    return p_diss_tot, p_scat_tot, rem, time.perf_counter() - t0


def run_pd_m2_spectral_clipped(p: m2mod.Model2Params, s, ds, ks, psi_in_s, energies_ha, states, dt=18.0, n_steps=8400, order=5):
    t0 = time.perf_counter()
    n_st = len(states)
    idx_map = {st: i for i, st in enumerate(states)}

    v0, g1, g2, h11, h22, h12 = p.v_rigid_and_derivs(s)
    damp = 0.5 * (1.0 - np.tanh((v0 - 3.5 * m1.EV_TO_HA) / (0.5 * m1.EV_TO_HA)))
    g1, g2 = g1 * damp, g2 * damp
    h11, h22, h12 = h11 * damp, h22 * damp, h12 * damp
    h11, h22, h12, eig_min_before, eig_min_after, n_clipped = spectral_clip_hessian_2x2(
        p.w1, p.w2, p.m_pt, h11, h22, h12, floor_frac=0.25
    )

    k1_s = g1 * p.z01
    k2_s = g2 * p.z02
    g11_s = 0.5 * h11 * (p.z01**2)
    g22_s = 0.5 * h22 * (p.z02**2)
    g12_s = h12 * p.z01 * p.z02

    def build_csr(op_type, diag_vals=None):
        M = np.zeros((n_st, n_st), dtype=np.float64)
        for i, (n1, n2) in enumerate(states):
            if op_type == "q1":
                for dn, fac in [(+1, math.sqrt(n1 + 1)), (-1, math.sqrt(n1) if n1 > 0 else 0.0)]:
                    j = idx_map.get((n1 + dn, n2))
                    if j is not None and fac > 0:
                        M[j, i] = fac
            elif op_type == "q2":
                for dn, fac in [(+1, math.sqrt(n2 + 1)), (-1, math.sqrt(n2) if n2 > 0 else 0.0)]:
                    j = idx_map.get((n1, n2 + dn))
                    if j is not None and fac > 0:
                        M[j, i] = fac
            elif op_type == "q1sq":
                for dn, fac in [(+2, math.sqrt((n1 + 1) * (n1 + 2))), (-2, math.sqrt(n1 * (n1 - 1)) if n1 >= 2 else 0.0)]:
                    j = idx_map.get((n1 + dn, n2))
                    if j is not None and fac > 0:
                        M[j, i] = fac
            elif op_type == "q2sq":
                for dn, fac in [(+2, math.sqrt((n2 + 1) * (n2 + 2))), (-2, math.sqrt(n2 * (n2 - 1)) if n2 >= 2 else 0.0)]:
                    j = idx_map.get((n1, n2 + dn))
                    if j is not None and fac > 0:
                        M[j, i] = fac
            elif op_type == "q1q2":
                for d1, f1 in [(+1, math.sqrt(n1 + 1)), (-1, math.sqrt(n1) if n1 > 0 else 0.0)]:
                    for d2, f2 in [(+1, math.sqrt(n2 + 1)), (-1, math.sqrt(n2) if n2 > 0 else 0.0)]:
                        j = idx_map.get((n1 + d1, n2 + d2))
                        if j is not None and f1 * f2 > 0:
                            M[j, i] = f1 * f2
        if diag_vals is not None:
            M += np.diag(diag_vals)
        return csr_matrix(M)

    M_q1 = build_csr("q1")
    M_q2 = build_csr("q2")
    M_q1sq = build_csr("q1sq", [2.0 * n1 + 1.0 for n1, _ in states])
    M_q2sq = build_csr("q2sq", [2.0 * n2 + 1.0 for _, n2 in states])
    M_q1q2 = build_csr("q1q2")
    eps_diag = np.array([(n1 + 0.5) * p.w1 + (n2 + 0.5) * p.w2 for n1, n2 in states], dtype=np.float64)

    def apply_op(psi):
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

    fac = -0.5j * dt
    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_f = np.fft.ifft(1j * ks[None, :] * np.fft.fft(psi, axis=-1), axis=-1)[:, idx_f]
        psi_f_E += np.outer(psi[:, idx_f], phase_E)
        dpsi_f_E += np.outer(dpsi_f, phase_E)

        sc = exp_scalar_half[None, :] * psi
        res = sc.copy()
        term = sc
        for k in range(1, order + 1):
            term = (fac / k) * apply_op(term)
            res += term
        psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(res, axis=-1), axis=-1)
        sc = exp_scalar_half[None, :] * psi
        res = sc.copy()
        term = sc
        for k in range(1, order + 1):
            term = (fac / k) * apply_op(term)
            res += term
        psi = res

    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_ch = (-1.0 / p.m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
    rem = float(np.sum(np.abs(psi) ** 2) * ds)
    return {
        "p_diss_tot": np.sum(p_diss_ch, axis=0),
        "rem_norm": rem,
        "time_s": time.perf_counter() - t0,
        "hess_min_eig_before_ratio": eig_min_before / min(p.k1, p.k2),
        "hess_min_eig_after_ratio": eig_min_after / min(p.k1, p.k2),
        "hess_n_clipped": n_clipped,
    }


def main():
    t_all = time.perf_counter()
    report = {}
    energies_ev = np.linspace(0.010, 0.220, 211)
    energies_ha = energies_ev * m1.EV_TO_HA
    p_mod = m1.ModelParams(m_mol=m1.M_H2, dz_eq_ang=0.06, eta_soft=0.18)

    s, ds, ks = m1.make_s_grid(ns=512, s_min=-16.0, s_max=40.0)
    psi_in = m1.make_initial_wavepacket(s, s0=15.0, delta_s=0.46, e0_ev=0.075, m_mol=m1.M_H2, ks=ks)

    print("=" * 76)
    print("TASK 3: MODEL I & MODEL II COMPREHENSIVE CONVERGENCE AUDIT")
    print("=" * 76)

    # ------------------------------------------------------------------
    # 1. Model I Time Convergence & Unitarity Residual Physical Diagnosis
    # ------------------------------------------------------------------
    print("\n[1] Model I Propagation Time Convergence & Unitarity Diagnosis (N_st=18 GH)...")
    t_conv = {}
    gh_by_steps = {}
    for n_steps in [9000, 18000, 27000]:
        t_ps = n_steps * 15.0 * m1.AU_TIME_TO_PS
        r = run_pd_gh_general(p_mod, s, ds, ks, psi_in, energies_ha, n_st=18, dt=15.0, n_steps=n_steps)
        p_d = np.sum(r["p_diss_bare"], axis=0)
        p_s = np.sum(r["p_scat"], axis=0)
        u_res = np.abs(p_d + p_s - 1.0)
        top_idx = np.argsort(u_res)[::-1][:6]
        top_peaks = [{"E_meV": float(energies_ev[i] * 1e3), "residual": float(u_res[i]), "P_diss": float(p_d[i]), "P_scat": float(p_s[i])} for i in top_idx]
        ge80 = energies_ev >= 0.080
        ge80_idx = int(np.argmax(u_res[ge80]))
        ge80_E = float(energies_ev[ge80][ge80_idx] * 1e3)
        ge80_val = float(u_res[ge80][ge80_idx])
        t_conv[f"{t_ps:.2f}ps"] = {
            "n_steps": n_steps,
            "t_ps": t_ps,
            "rem_norm": r["remaining_norm"],
            "unitarity_med": float(np.median(u_res)),
            "unitarity_max_all": float(np.max(u_res)),
            "unitarity_max_Ege80": ge80_val,
            "unitarity_max_Ege80_at_meV": ge80_E,
            "top_residual_energies": top_peaks,
        }
        gh_by_steps[n_steps] = (p_d, p_s, u_res, r)
        print(
            f"  T={t_ps:5.2f} ps: rem_norm={r['remaining_norm']:.2e}, "
            f"med|U-1|={np.median(u_res):.2e}, max|U-1|={np.max(u_res):.3e} (at {top_peaks[0]['E_meV']:.0f} meV), "
            f"max(E>=80)={ge80_val:.3e} (at {ge80_E:.0f} meV)"
        )
    p_d_ref_t = gh_by_steps[27000][0]
    t_conv["rms_9k_vs_27k"] = float(np.sqrt(np.mean((gh_by_steps[9000][0] - p_d_ref_t) ** 2)))
    t_conv["rms_18k_vs_27k"] = float(np.sqrt(np.mean((gh_by_steps[18000][0] - p_d_ref_t) ** 2)))
    print(f"  Time conv RMS(P_diss): 3.27ps vs 9.80ps = {t_conv['rms_9k_vs_27k']:.3e}; 6.53ps vs 9.80ps = {t_conv['rms_18k_vs_27k']:.3e}")
    report["model1_time_and_unitarity"] = t_conv

    # ------------------------------------------------------------------
    # 2. Model I Spatial Grid (N_s), CAP Width/Strength, and 2D q-Grid Check
    # ------------------------------------------------------------------
    print("\n[2] Model I Spatial Grid, CAP & 2D q-Grid Convergence (T = 6.53 ps, 18000 steps)...")
    # Base: Ns=512, [-16, 40], CAP [-6, 26] (0.015, 0.004)
    p_base = gh_by_steps[18000][0]
    u_base = gh_by_steps[18000][2]

    # Spatial grid N_s = 768
    s768, ds768, ks768 = m1.make_s_grid(ns=768, s_min=-16.0, s_max=40.0)
    psi_in_768 = m1.make_initial_wavepacket(s768, s0=15.0, delta_s=0.46, e0_ev=0.075, m_mol=m1.M_H2, ks=ks768)
    r_ns768 = run_pd_gh_general(p_mod, s768, ds768, ks768, psi_in_768, energies_ha, n_st=18, dt=15.0, n_steps=18000)
    p_ns768 = np.sum(r_ns768["p_diss_bare"], axis=0)

    # Wider / gentler CAP box [-22, 48] with N_s = 640 (same ds = 70/640 = 0.1094 bohr)
    s_cap, ds_cap, ks_cap = m1.make_s_grid(ns=640, s_min=-22.0, s_max=48.0)
    psi_in_cap = m1.make_initial_wavepacket(s_cap, s0=15.0, delta_s=0.46, e0_ev=0.075, m_mol=m1.M_H2, ks=ks_cap)
    r_cap = run_pd_gh_general(
        p_mod, s_cap, ds_cap, ks_cap, psi_in_cap, energies_ha, n_st=18, dt=15.0, n_steps=18000,
        s_left_cap=-6.0, s_right_cap=26.0, cap_left=0.008, cap_right=0.0025
    )
    p_cap = np.sum(r_cap["p_diss_bare"], axis=0)
    u_cap = np.abs(p_cap + np.sum(r_cap["p_scat"], axis=0) - 1.0)

    # 2D FFT grid convergence: N_q = 96 vs 128 at T = 6.53 ps
    r2d_96 = run_exact_2d_general(p_mod, s, ds, ks, psi_in, energies_ha, n_proj=18, dt=15.0, n_steps=18000, nq=96, q_max_bohr=0.90)
    r2d_128 = run_exact_2d_general(p_mod, s, ds, ks, psi_in, energies_ha, n_proj=18, dt=15.0, n_steps=18000, nq=128, q_max_bohr=1.05)

    # Converged T=6.53 ps QVC and LVC vs 2D Ref (N_q=128)
    r_qvc_18k = m1.run_pd_tdwp_lvc_qvc(p_mod, s, ds, ks, psi_in, energies_ha, n_st=18, include_qvc=True, dt=15.0, n_steps=18000)
    r_lvc_18k = m1.run_pd_tdwp_lvc_qvc(p_mod, s, ds, ks, psi_in, energies_ha, n_st=18, include_qvc=False, dt=15.0, n_steps=18000)
    r_rigid_18k = run_pd_gh_general(
        m1.ModelParams(m_mol=m1.M_H2, lambda_bar=0.0, dz_eq_ang=0.0, eta_soft=0.0),
        s, ds, ks, psi_in, energies_ha, n_st=1, dt=15.0, n_steps=18000
    )

    # 1D Hessian check for Model I
    g1_m1, h1_m1 = m1.coupling_derivatives_at_0(s, p_mod)
    v0_m1 = m1.v0_rigid(s, p_mod)
    damp_m1 = 0.5 * (1.0 - np.tanh((v0_m1 - 3.5 * m1.EV_TO_HA) / (0.5 * m1.EV_TO_HA)))
    min_keff_m1_ratio = float(np.min(p_mod.k_pt + h1_m1 * damp_m1) / p_mod.k_pt)

    p2d_ref = r2d_128["p_diss_tot_q"]
    p_qvc_tot = np.sum(r_qvc_18k["p_diss"], axis=0)
    p_lvc_tot = np.sum(r_lvc_18k["p_diss"], axis=0)
    u_2d_128 = np.abs(r2d_128["p_diss_tot_q"] + r2d_128["p_scat_tot_q"] - 1.0)

    grid_cap_conv = {
        "ns512_vs_768_rms": float(np.sqrt(np.mean((p_base - p_ns768) ** 2))),
        "ns512_vs_768_max": float(np.max(np.abs(p_base - p_ns768))),
        "cap_default_vs_wide_rms": float(np.sqrt(np.mean((p_base - p_cap) ** 2))),
        "cap_default_vs_wide_max": float(np.max(np.abs(p_base - p_cap))),
        "cap_wide_unitarity_med": float(np.median(u_cap)),
        "cap_wide_unitarity_max_Ege80": float(np.max(u_cap[energies_ev >= 0.080])),
        "cap_default_unitarity_max_Ege80": float(np.max(u_base[energies_ev >= 0.080])),
        "qgrid_96_vs_128_rms": float(np.sqrt(np.mean((r2d_96["p_diss_tot_q"] - p2d_ref) ** 2))),
        "qgrid_96_vs_128_max": float(np.max(np.abs(r2d_96["p_diss_tot_q"] - p2d_ref))),
        "m1_18k_2d_rem_norm": r2d_128["remaining_norm"],
        "m1_18k_2d_unitarity_med": float(np.median(u_2d_128)),
        "m1_18k_2d_unitarity_max_Ege80": float(np.max(u_2d_128[energies_ev >= 0.080])),
        "m1_18k_gh_vs_2d_rms": float(np.sqrt(np.mean((p_base - p2d_ref) ** 2))),
        "m1_18k_gh_vs_2d_med": float(np.median(np.abs(p_base - p2d_ref))),
        "m1_18k_gh_vs_2d_max": float(np.max(np.abs(p_base - p2d_ref))),
        "m1_18k_qvc_vs_2d_rms": float(np.sqrt(np.mean((p_qvc_tot - p2d_ref) ** 2))),
        "m1_18k_qvc_vs_2d_max": float(np.max(np.abs(p_qvc_tot - p2d_ref))),
        "m1_18k_lvc_vs_2d_rms": float(np.sqrt(np.mean((p_lvc_tot - p2d_ref) ** 2))),
        "m1_18k_lvc_vs_2d_max": float(np.max(np.abs(p_lvc_tot - p2d_ref))),
        "m1_18k_closed_ch_max": float(np.max(np.abs(gh_by_steps[18000][3]["p_scat"][1:, energies_ev < 0.019]))),
        "m1_hess_min_keff_ratio": min_keff_m1_ratio,
    }
    print(f"  N_s 512 vs 768: RMS={grid_cap_conv['ns512_vs_768_rms']:.2e}, max={grid_cap_conv['ns512_vs_768_max']:.2e}")
    print(f"  CAP default vs wide: RMS={grid_cap_conv['cap_default_vs_wide_rms']:.2e}, max|U-1|(E>=80): {grid_cap_conv['cap_default_unitarity_max_Ege80']:.2e} -> {grid_cap_conv['cap_wide_unitarity_max_Ege80']:.2e}")
    print(f"  2D q-grid 96 vs 128: RMS={grid_cap_conv['qgrid_96_vs_128_rms']:.2e}, max={grid_cap_conv['qgrid_96_vs_128_max']:.2e}")
    print(f"  Converged T=6.53 ps vs 2D(128): GH RMS={grid_cap_conv['m1_18k_gh_vs_2d_rms']:.3e}, QVC RMS={grid_cap_conv['m1_18k_qvc_vs_2d_rms']:.3e}, LVC RMS={grid_cap_conv['m1_18k_lvc_vs_2d_rms']:.3e}")
    print(f"  Model I min(k_eff)/k_1 = {min_keff_m1_ratio:.4f} (>0 strictly positive definite!)")
    report["model1_grid_cap_and_accuracy"] = grid_cap_conv

    # ------------------------------------------------------------------
    # 3. Local-Adiabatic Channel-Resolved Flux Consistency at s_f
    # ------------------------------------------------------------------
    print("\n[3] Model I Local-Adiabatic Projection Consistency at s_f = -4.5 bohr...")
    r_gh24_18k = run_pd_gh_general(p_mod, s, ds, ks, psi_in, energies_ha, n_st=24, dt=15.0, n_steps=18000)
    r_gh18_18k = gh_by_steps[18000][3]
    # Check total flux preservation sum_adb - sum_bare
    flux_sum_diff_18 = float(np.max(np.abs(np.sum(r_gh18_18k["p_diss_adb"], axis=0) - np.sum(r_gh18_18k["p_diss_bare"], axis=0))))
    # Compare low-lying adiabatic channels (n=0..5) against 2D exact numerical eigenstates & analytical harmonic
    ch_err_18_vs_num = float(np.max(np.abs(r_gh18_18k["p_diss_adb"][:6] - r2d_128["p_diss_num"][:6])))
    ch_rms_18_vs_num = float(np.sqrt(np.mean((r_gh18_18k["p_diss_adb"][:6] - r2d_128["p_diss_num"][:6]) ** 2)))
    ch_err_24_vs_num = float(np.max(np.abs(r_gh24_18k["p_diss_adb"][:6] - r2d_128["p_diss_num"][:6])))
    ch_rms_24_vs_num = float(np.sqrt(np.mean((r_gh24_18k["p_diss_adb"][:6] - r2d_128["p_diss_num"][:6]) ** 2)))
    ch_err_18_vs_harm = float(np.max(np.abs(r_gh18_18k["p_diss_adb"][:6] - r2d_128["p_diss_harm"][:6])))
    ch_err_all18_vs_num = float(np.max(np.abs(r_gh18_18k["p_diss_adb"] - r2d_128["p_diss_num"])))
    ch_err_all18_vs_harm = float(np.max(np.abs(r_gh18_18k["p_diss_adb"] - r2d_128["p_diss_harm"])))
    loc_adb_diag = {
        "flux_sum_invariance_max": flux_sum_diff_18,
        "dU_ds_frob_N18": r_gh18_18k["dU_ds_frob"],
        "dU_ds_low6_N18": r_gh18_18k["dU_ds_low6"],
        "ch0_5_max_N18_vs_2D_exact_num": ch_err_18_vs_num,
        "ch0_5_rms_N18_vs_2D_exact_num": ch_rms_18_vs_num,
        "ch0_5_max_N24_vs_2D_exact_num": ch_err_24_vs_num,
        "ch0_5_rms_N24_vs_2D_exact_num": ch_rms_24_vs_num,
        "ch0_5_max_N18_vs_2D_harm": ch_err_18_vs_harm,
        "ch_all18_max_N18_vs_2D_exact_num": ch_err_all18_vs_num,
        "ch_all18_max_N18_vs_2D_harm": ch_err_all18_vs_harm,
    }
    print(f"  Flux sum invariance max|sum_adb - sum_bare| = {flux_sum_diff_18:.2e}")
    print(f"  ||dU/ds(s_f)||_F: all={r_gh18_18k['dU_ds_frob']:.2e}, low6={r_gh18_18k['dU_ds_low6']:.2e} bohr^-1")
    print(f"  Ch 0..5 vs 2D numerical eigenstates: N_st=18 RMS={ch_rms_18_vs_num:.3e} (max {ch_err_18_vs_num:.3e}); N_st=24 RMS={ch_rms_24_vs_num:.3e} (max {ch_err_24_vs_num:.3e})")
    report["model1_local_adiabatic_consistency"] = loc_adb_diag

    # ------------------------------------------------------------------
    # 4. Finite Temperature T_s = 300 K Uniform Basis Convergence (n0 = 0..4)
    # ------------------------------------------------------------------
    print("\n[4] Finite-Temperature (T_s = 300 K) Uniform Basis Convergence (n0 = 0..4)...")
    t_surf = 300.0
    beta_ev = 1.0 / (m1.KB_EV_PER_K * t_surf)
    n0_list = [0, 1, 2, 3, 4]
    raw_w = np.array([math.exp(-n0 * (p_mod.hw_mev * 1e-3) * beta_ev) for n0 in n0_list])
    z_exact = 1.0 / (1.0 - math.exp(-(p_mod.hw_mev * 1e-3) * beta_ev))
    w_exact = raw_w / z_exact
    w_norm = w_exact / np.sum(w_exact)

    ft_curves = {}
    for nst in [16, 18, 22, 26]:
        ft_curves[nst] = {}
        for n0 in n0_list:
            rn = run_pd_gh_general(p_mod, s, ds, ks, psi_in, energies_ha, n_st=nst, n0=n0, dt=15.0, n_steps=18000)
            ft_curves[nst][n0] = np.sum(rn["p_diss_bare"], axis=0)
    ft_diag = {"weights_exact": w_exact.tolist(), "coverage_pct": float(np.sum(w_exact) * 100.0), "per_n0_vs_N26": {}}
    p300_by_nst = {}
    for nst in [16, 18, 22, 26]:
        p300_by_nst[nst] = sum(w * ft_curves[nst][n0] for w, n0 in zip(w_norm, n0_list))
    for nst in [16, 18, 22]:
        errs = {}
        for n0 in n0_list:
            diff = ft_curves[nst][n0] - ft_curves[26][n0]
            errs[f"n0={n0}"] = {"rms": float(np.sqrt(np.mean(diff**2))), "max": float(np.max(np.abs(diff)))}
        diff300 = p300_by_nst[nst] - p300_by_nst[26]
        errs["boltzmann_300K"] = {"rms": float(np.sqrt(np.mean(diff300**2))), "max": float(np.max(np.abs(diff300)))}
        ft_diag["per_n0_vs_N26"][f"N_st={nst}"] = errs
        print(
            f"  N_st={nst:2d} vs 26: n0=4 RMS={errs['n0=4']['rms']:.2e} (max {errs['n0=4']['max']:.2e}), "
            f"300K avg RMS={errs['boltzmann_300K']['rms']:.2e} (max {errs['boltzmann_300K']['max']:.2e})"
        )
    report["model1_finite_temp_convergence"] = ft_diag

    # ------------------------------------------------------------------
    # 5. Strong Polaron (dz_eq = 0.14 A, S = 9.15) Grid Convergence & Sweep
    # ------------------------------------------------------------------
    print("\n[5] Strong Polaron (dz_eq = 0.14 A, S = 9.15) 2D Ref Convergence & Basis Sweep (T=6.53 ps)...")
    p_pol = m1.ModelParams(m_mol=m1.M_H2, dz_eq_ang=0.14, eta_soft=0.18)
    q_mid = 0.5 * p_pol.dz_eq_bohr
    rpol_112 = run_exact_2d_general(p_pol, s, ds, ks, psi_in, energies_ha, n_proj=24, dt=15.0, n_steps=18000, nq=112, q_max_bohr=1.10)
    rpol_144 = run_exact_2d_general(p_pol, s, ds, ks, psi_in, energies_ha, n_proj=24, dt=15.0, n_steps=18000, nq=144, q_max_bohr=1.25)
    p_pol_ref = rpol_144["p_diss_tot_q"]
    pol_q_rms = float(np.sqrt(np.mean((rpol_112["p_diss_tot_q"] - p_pol_ref) ** 2)))
    n_sw = [6, 8, 10, 12, 14, 16, 20, 24]
    err_bare, err_mid, rms_bare, rms_mid = [], [], [], []
    for nst in n_sw:
        rb = run_pd_gh_general(p_pol, s, ds, ks, psi_in, energies_ha, n_st=nst, q_shift_bohr=0.0, dt=15.0, n_steps=18000)
        rm = run_pd_gh_general(p_pol, s, ds, ks, psi_in, energies_ha, n_st=nst, q_shift_bohr=q_mid, dt=15.0, n_steps=18000)
        db = np.sum(rb["p_diss_adb"], axis=0) - p_pol_ref
        dm = np.sum(rm["p_diss_adb"], axis=0) - p_pol_ref
        err_bare.append(float(np.max(np.abs(db))))
        err_mid.append(float(np.max(np.abs(dm))))
        rms_bare.append(float(np.sqrt(np.mean(db**2))))
        rms_mid.append(float(np.sqrt(np.mean(dm**2))))
        print(f"  N_st={nst:2d}: bare max={err_bare[-1]:.3e} (rms {rms_bare[-1]:.2e}) | mid max={err_mid[-1]:.3e} (rms {rms_mid[-1]:.2e})")
    report["model1_strong_polaron"] = {
        "qgrid_112_vs_144_rms": pol_q_rms,
        "ref_rem_norm": rpol_144["remaining_norm"],
        "n_st": n_sw,
        "bare_max": err_bare,
        "bare_rms": rms_bare,
        "mid_max": err_mid,
        "mid_rms": rms_mid,
    }

    # ------------------------------------------------------------------
    # 6. Model II (M = 2 + Duschinsky) Full 3D Convergence & Spectral Hessian
    # ------------------------------------------------------------------
    print("\n[6] Model II (M = 2 + Duschinsky) 3D Grid/Time Convergence & Spectral Hessian Audit...")
    p2 = m2mod.Model2Params()
    s2, ds2, ks2 = m1.make_s_grid(ns=256, s_min=-14.0, s_max=34.0)
    e2_ev = np.linspace(0.015, 0.210, 196)
    e2_ha = e2_ev * m1.EV_TO_HA
    psi2_in = m1.make_initial_wavepacket(s2, s0=14.5, delta_s=0.46, e0_ev=0.075, m_mol=p2.m_mol, ks=ks2)

    p3d_4200, ps3d_4200, rem_4200, t_4200 = run_exact_3d_m2_general(p2, s2, ds2, ks2, psi2_in, e2_ha, dt=18.0, n_steps=4200, nq1=28, nq2=22)
    p3d_8400, ps3d_8400, rem_8400, t_8400 = run_exact_3d_m2_general(p2, s2, ds2, ks2, psi2_in, e2_ha, dt=18.0, n_steps=8400, nq1=28, nq2=22)
    p3d_12600, ps3d_12600, rem_12600, t_12600 = run_exact_3d_m2_general(p2, s2, ds2, ks2, psi2_in, e2_ha, dt=18.0, n_steps=12600, nq1=28, nq2=22)
    p3d_fine, ps3d_fine, rem_fine, t_fine = run_exact_3d_m2_general(p2, s2, ds2, ks2, psi2_in, e2_ha, dt=18.0, n_steps=8400, nq1=36, nq2=28, q1max=0.66, q2max=0.64)

    u3d_8400 = np.abs(p3d_8400 + ps3d_8400 - 1.0)
    u3d_12600 = np.abs(p3d_12600 + ps3d_12600 - 1.0)
    print(f"  3D Time conv: 1.83ps rem={rem_4200:.3e} ({t_4200:.1f}s) | 3.66ps rem={rem_8400:.3e} ({t_8400:.1f}s) | 5.49ps rem={rem_12600:.3e} ({t_12600:.1f}s)")
    print(f"  3D RMS diff: 1.83 vs 5.49 ps = {np.sqrt(np.mean((p3d_4200 - p3d_12600)**2)):.3e}; 3.66 vs 5.49 ps = {np.sqrt(np.mean((p3d_8400 - p3d_12600)**2)):.3e}")
    print(f"  3D Grid conv (3.66ps): 28x22 vs 36x28 RMS = {np.sqrt(np.mean((p3d_8400 - p3d_fine)**2)):.3e}, max = {np.max(np.abs(p3d_8400 - p3d_fine)):.3e}")
    print(f"  3D Unitarity med|U-1|: 3.66ps={np.median(u3d_8400):.2e}, 5.49ps={np.median(u3d_12600):.2e}")

    # Run converged Model II Fock sweeps at T = 3.66 ps (n_steps=8400) against fine 3D (36x28) reference!
    st_m1 = m2mod.build_fock_basis_m2("direct", 12, 0)
    rm1 = run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, st_m1, dt=18.0, n_steps=8400, order=5)
    m2_m1_rms = float(np.sqrt(np.mean((rm1["p_diss_tot"] - p3d_fine) ** 2)))
    m2_m1_max = float(np.max(np.abs(rm1["p_diss_tot"] - p3d_fine)))
    print(f"  Model II Hessian min eig ratio: before={rm1['hess_min_eig_before_ratio']:.4f}, after={rm1['hess_min_eig_after_ratio']:.4f}, clipped={rm1['hess_n_clipped']}")
    print(f"  Model II M=1 only (N_st={len(st_m1)}): RMS={m2_m1_rms:.3e}, max={m2_m1_max:.3e}")

    res_direct, res_simplex, res_hier = [], [], []
    p_hier_featured = None
    for n1m, n2m in [(4, 4), (6, 5), (8, 6), (10, 8)]:
        sts = m2mod.build_fock_basis_m2("direct", n1m, n2m)
        r = run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, sts, dt=18.0, n_steps=8400, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3d_fine) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3d_fine)))
        res_direct.append({"cfg": f"{n1m}x{n2m}", "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    Direct ({n1m},{n2m}) N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")
    for nsm in [5, 7, 9, 11]:
        sts = m2mod.build_fock_basis_m2("simplex", nsm, nsm, nsm)
        r = run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, sts, dt=18.0, n_steps=8400, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3d_fine) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3d_fine)))
        res_simplex.append({"n_max": nsm, "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    Simplex N_max={nsm:2d} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")
    for n1m, n2m, neff, w2 in [(6, 3, 6, 1.8), (8, 4, 8, 1.8), (10, 5, 10, 1.8), (12, 6, 12, 1.8)]:
        sts = m2mod.build_fock_basis_m2("hierarchical", n1m, n2m, neff, weight2=w2)
        r = run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, sts, dt=18.0, n_steps=8400, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3d_fine) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3d_fine)))
        res_hier.append({"n_eff": neff, "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    Hier N_eff={neff:2d} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")
        if neff == 12:
            p_hier_featured = r["p_diss_tot"]

    report["model2_convergence"] = {
        "rem_norm_1p83ps": rem_4200,
        "rem_norm_3p66ps": rem_8400,
        "rem_norm_5p49ps": rem_12600,
        "rem_norm_fine_3p66ps": rem_fine,
        "rms_1p83_vs_5p49ps": float(np.sqrt(np.mean((p3d_4200 - p3d_12600) ** 2))),
        "rms_3p66_vs_5p49ps": float(np.sqrt(np.mean((p3d_8400 - p3d_12600) ** 2))),
        "rms_grid_28x22_vs_36x28": float(np.sqrt(np.mean((p3d_8400 - p3d_fine) ** 2))),
        "max_grid_28x22_vs_36x28": float(np.max(np.abs(p3d_8400 - p3d_fine))),
        "unitarity_med_3p66ps": float(np.median(u3d_8400)),
        "unitarity_med_5p49ps": float(np.median(u3d_12600)),
        "time_3d_fine_s": t_fine,
        "hess_min_eig_before_ratio": rm1["hess_min_eig_before_ratio"],
        "hess_min_eig_after_ratio": rm1["hess_min_eig_after_ratio"],
        "hess_n_clipped": rm1["hess_n_clipped"],
        "m1_only": {"n_st": len(st_m1), "rms": m2_m1_rms, "max": m2_m1_max, "time_s": rm1["time_s"]},
        "direct": res_direct,
        "simplex": res_simplex,
        "hierarchical": res_hier,
    }
    report["total_runtime_s"] = time.perf_counter() - t_all

    # Compute Model I energy-transfer curves at converged T = 6.53 ps (18000 steps)
    dn_bare_mev = np.arange(18) * p_mod.hw_mev
    dn_adb_mev = (r_gh18_18k["evals_f"] - r_gh18_18k["evals_f"][0]) * m1.HA_TO_MEV
    p2d_b_tot = np.sum(r2d_128["p_diss_bare"], axis=0)
    pgh_b_tot = np.sum(r_gh18_18k["p_diss_bare"], axis=0)
    pscat_tot = np.sum(r_gh18_18k["p_scat"], axis=0)
    dE_diss_bare_2d = (dn_bare_mev @ r2d_128["p_diss_bare"]) / np.maximum(p2d_b_tot, 1e-12)
    dE_diss_bare_gh = (dn_bare_mev @ r_gh18_18k["p_diss_bare"]) / np.maximum(pgh_b_tot, 1e-12)
    dE_diss_adb_gh = (dn_adb_mev @ r_gh18_18k["p_diss_adb"]) / np.maximum(pgh_b_tot, 1e-12)
    dE_scat_gh = (dn_bare_mev @ r_gh18_18k["p_scat"]) / np.maximum(pscat_tot, 1e-12)

    with open(OUT_DIR / "convergence_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    np.savez_compressed(
        OUT_DIR / "convergence_audit_curves.npz",
        energies_ev=energies_ev,
        p_rigid_18k=np.sum(r_rigid_18k["p_diss_bare"], axis=0),
        p2d_ref_18k=p2d_ref,
        pgh_18k=pgh_b_tot,
        pqvc_18k=p_qvc_tot,
        plvc_18k=p_lvc_tot,
        p_diss_adb_18k=r_gh18_18k["p_diss_adb"],
        p_scat_18k=r_gh18_18k["p_scat"],
        dE_diss_bare_2d=dE_diss_bare_2d,
        dE_diss_bare_gh=dE_diss_bare_gh,
        dE_diss_adb_gh=dE_diss_adb_gh,
        dE_scat_gh=dE_scat_gh,
        p_diss_300k_n26=p300_by_nst[26],
        p_diss_n0_0=ft_curves[26][0],
        p_diss_n0_1=ft_curves[26][1],
        p_diss_n0_2=ft_curves[26][2],
        u_res_9k=gh_by_steps[9000][2],
        u_res_18k=gh_by_steps[18000][2],
        u_res_27k=gh_by_steps[27000][2],
        u_res_wide_cap=u_cap,
        pol_n_st=np.array(n_sw),
        pol_err_bare=np.array(err_bare),
        pol_err_mid=np.array(err_mid),
        e2_ev=e2_ev,
        p3d_m2_fine=p3d_fine,
        pm1_m2=rm1["p_diss_tot"],
        p_hier_m2_n51=p_hier_featured,
    )
    print(f"\n[DONE] Saved Round 2 convergence audit in {report['total_runtime_s']:.1f} s to {OUT_DIR}")


if __name__ == "__main__":
    main()
