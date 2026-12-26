#!/usr/bin/env python3
"""
Round 3 P0 Mandatory Scientific Audit Suite:
  1. Model I:
     - Time-step convergence (dt = 15 vs 7.5 au at T = 6.53 ps, N_st = 22 GH)
     - Energy-resolved unitarity |P_diss + P_scat - 1| across T = 3.27, 6.53, 9.80 ps
       (GH N_st=22, 2D FFT Ref, and Rigid 1D baseline) + incident spectral weight |g_tilde|^2
     - Baseline V_path(s) vs true relaxed min_z V_PES(s, z) deviation audit
     - Finite-temperature (T_s = 300 K) separation of thermal-state truncation
       (n0 = 0..8, 99.91% of Z_ph; renormalized vs unrenormalized) and propagation-basis
       truncation (N_st = 18, 22, 26, 30 vs 34)
  2. Model II:
     - Time-step convergence (dt = 18 vs 9 au at T = 3.66 ps, Hier N_eff=12)
     - Energy-resolved unitarity & T = 3.66 vs 5.49 ps convergence across low-E and E >= 60 meV,
       verifying relative basis ranking at T = 5.49 ps (Direct 10x8 vs Hier N_eff=12)
     - Baseline V_path(s) vs true min_{z1,z2} V_PES(s, z1, z2) audit
  3. Model III:
     - Exact unconstrained weighted-simplex basis definition (fixing Round 2's 326 vs 328 cap)
       and reference convergence: N_eff = 14 (173), 16 (241), 18 (328), 20 (433), plus single-mode
       limit verification
     - Independent nonlinear 4D PES vs QVC matrix-element audit via 3D Gauss-Hermite quadrature
       at 5 representative reaction coordinates
     - Propagation-time convergence (T = 2.61, 3.92, 5.22 ps), energy-resolved unitarity
       (adding s_asy = 22.0 bohr), time-step convergence (dt = 18 vs 9 au), and Taylor order (K = 5 vs 7)
     - Converged M=2 omission floor (N_eff = 14, 16, 18 with n3=0), mode-3 excitation probability
       P_diss(n3 >= 1; E), and mode-resolved bare energy transfer <dE_1>, <dE_2>, <dE_3>
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.sparse import vstack

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
R2_DIR = REPO_ROOT / "results" / "round2"
OUT_DIR = REPO_ROOT / "results" / "round3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import pd_tdwp_1d_prototype as m1
import run_convergence_audit as ca
import run_m2_and_make_figs as m2mod
import run_model3_benchmark as m3mod


def build_unconstrained_hier_m3(n_eff: float, weights=(1.0, 1.8, 2.5), n_caps=None):
    """Unconstrained weighted simplex: w1*n1 + w2*n2 + w3*n3 <= n_eff (+ optional explicit caps)."""
    w1, w2, w3 = weights
    n1m = int(math.floor((n_eff + 1e-9) / w1))
    n2m = int(math.floor((n_eff + 1e-9) / w2))
    n3m = int(math.floor((n_eff + 1e-9) / w3))
    if n_caps is not None:
        n1m = min(n1m, n_caps[0])
        n2m = min(n2m, n_caps[1])
        n3m = min(n3m, n_caps[2])
    states = []
    for n1 in range(n1m + 1):
        for n2 in range(n2m + 1):
            for n3 in range(n3m + 1):
                if w1 * n1 + w2 * n2 + w3 * n3 <= n_eff + 1e-9:
                    states.append((n1, n2, n3))
    return states


def run_m3_mf_with_scat(
    p: m3mod.Model3Params,
    s,
    ds,
    ks,
    psi_in_s,
    energies_ha,
    states,
    dt=18.0,
    n_steps=6000,
    order=5,
    s_flux=-4.0,
    s_asy=22.0,
):
    """Optimized float64-view Matrix-Free Sparse Taylor propagator for Model III with BOTH diss & scat fluxes."""
    t0 = time.perf_counter()
    n_st = len(states)
    ns = len(s)
    v0, g, h, hess_info = p.v_rigid_and_derivs(s)
    idx_map, ops_q, ops_q2, ops_cross = m3mod.build_m3_sparse_ops(states)

    kappa = g * p.z0[:, None]
    gamma_diag = np.array([0.5 * h[i, i] * (p.z0[i] ** 2) for i in range(3)])
    gamma_cross = {(a, b): h[a, b] * p.z0[a] * p.z0[b] for a in range(3) for b in range(a + 1, 3)}
    eps_diag = np.array(
        [(st[0] + 0.5) * p.w[0] + (st[1] + 0.5) * p.w[1] + (st[2] + 0.5) * p.w[2] for st in states],
        dtype=np.float64,
    )

    all_ops = ops_q + ops_q2 + [ops_cross[(0, 1)], ops_cross[(0, 2)], ops_cross[(1, 2)]]
    M_stack = vstack(all_ops, format="csr")
    coeff_9 = np.vstack([
        kappa[0], kappa[1], kappa[2],
        gamma_diag[0], gamma_diag[1], gamma_diag[2],
        gamma_cross[(0, 1)], gamma_cross[(0, 2)], gamma_cross[(1, 2)],
    ])
    # Use float64 view (n_st, 2*ns) to avoid complex upcasting inside SciPy CSR SpMM
    coeff_9_f = np.repeat(coeff_9[:, None, :], 2, axis=2)  # (9, 1, 2*ns)
    eps_col = eps_diag[:, None]

    cap_s = m1.build_cap(s, -5.5, 24.5, strength_left=0.015, strength_right=0.004)
    exp_scalar_half = np.exp(-0.5j * v0 * dt) * np.exp(-0.5 * cap_s * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)

    def apply_op(psi_c):
        psi_f = np.ascontiguousarray(psi_c).view(np.float64)
        stacked = M_stack.dot(psi_f).reshape(9, n_st, 2 * ns)
        np.multiply(stacked, coeff_9_f, out=stacked)
        out_f = stacked.sum(axis=0)
        out_f += eps_col * psi_f
        return out_f.view(np.complex128)

    psi = np.zeros((n_st, ns), dtype=np.complex128)
    psi[idx_map[(0, 0, 0)]] = psi_in_s

    idx_f = int(np.argmin(np.abs(s - s_flux)))
    idx_a = int(np.argmin(np.abs(s - s_asy)))
    e_tot = energies_ha + 0.5 * float(np.sum(p.w))
    n_e = len(energies_ha)
    psi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
    psi_a_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_a_E = np.zeros((n_st, n_e), dtype=np.complex128)

    fac = -0.5j * dt
    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_all = np.fft.ifft(1j * ks[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
        psi_f_E += np.outer(psi[:, idx_f], phase_E)
        dpsi_f_E += np.outer(dpsi_all[:, idx_f], phase_E)
        psi_a_E += np.outer(psi[:, idx_a], phase_E)
        dpsi_a_E += np.outer(dpsi_all[:, idx_a], phase_E)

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
    p_diss_ch, p_scat_ch = m1.compute_channel_fluxes(psi_f_E, dpsi_f_E, psi_a_E, dpsi_a_E, j_in, p.m_mol)
    rem = float(np.sum(np.abs(psi) ** 2) * ds)
    return {
        "p_diss_tot": np.sum(p_diss_ch, axis=0),
        "p_scat_tot": np.sum(p_scat_ch, axis=0),
        "p_diss_ch": p_diss_ch,
        "p_scat_ch": p_scat_ch,
        "rem_norm": rem,
        "time_s": time.perf_counter() - t0,
        "hess_info": hess_info,
    }


def gh_basis_u(n_max_1d: int, n_quad: int):
    xg, wg = hermgauss(n_quad)
    sqrt_wg = np.sqrt(wg)
    u = np.zeros((n_max_1d + 1, n_quad), dtype=np.float64)
    u[0] = (math.pi ** (-0.25)) * sqrt_wg
    if n_max_1d >= 1:
        u[1] = math.sqrt(2.0) * xg * u[0]
    for n in range(1, n_max_1d):
        u[n + 1] = math.sqrt(2.0 / (n + 1.0)) * xg * u[n] - math.sqrt(n / (n + 1.0)) * u[n - 1]
    return xg, u


def audit_m3_nonlinear_vs_qvc(p3: m3mod.Model3Params, s_points):
    """Independent 3D Gauss-Hermite quadrature of full nonlinear Model III PES vs QVC matrix elements."""
    states = build_unconstrained_hier_m3(6.0, weights=(1.0, 1.8, 2.5))  # 24 states (n1<=6, n2<=3, n3<=2)
    n_st = len(states)
    nq1, nq2, nq3 = 18, 12, 10
    x1, u1 = gh_basis_u(6, nq1)
    x2, u2 = gh_basis_u(3, nq2)
    x3, u3 = gh_basis_u(2, nq3)
    q1 = x1 / p3.alpha[0]
    q2 = x2 / p3.alpha[1]
    q3 = x3 / p3.alpha[2]
    Q1, Q2, Q3 = np.meshgrid(q1, q2, q3, indexing="ij")  # (nq1, nq2, nq3)
    Q_flat = np.stack([Q1.ravel(), Q2.ravel(), Q3.ravel()], axis=0)  # (3, Nq)

    # Basis weights U_3d(n_st, Nq)
    U_3d = np.empty((n_st, nq1 * nq2 * nq3), dtype=np.float64)
    for i, (n1, n2, n3) in enumerate(states):
        U_3d[i] = (u1[n1][:, None, None] * u2[n2][None, :, None] * u3[n3][None, None, :]).ravel()

    idx_map, ops_q, ops_q2, ops_cross = m3mod.build_m3_sparse_ops(states)
    eps_diag = np.array(
        [(st[0] + 0.5) * p3.w[0] + (st[1] + 0.5) * p3.w[1] + (st[2] + 0.5) * p3.w[2] for st in states]
    )

    s_arr = np.array(s_points, dtype=np.float64)
    v0_arr, g_arr, h_arr, _ = p3.v_rigid_and_derivs(s_arr)
    results = []
    for k_idx, s_val in enumerate(s_points):
        sw = float(p3.sw(s_val))
        K_pol = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            K_pol[i, i] = p3.k[i] * (1.0 - p3.eta[i] * sw)
            for j in range(i + 1, 3):
                val = p3.c_mat[i, j] * math.sqrt(p3.k[i] * p3.k[j]) * sw
                K_pol[i, j] = val
                K_pol[j, i] = val
        dz = p3.dz * sw
        qt = Q_flat - dz[:, None]
        # Full nonlinear V_PES(s_val, q1, q2, q3)
        u_bar = s_val - (p3.lam[0] * Q_flat[0] + p3.lam[1] * Q_flat[1] + p3.lam[2] * Q_flat[2])
        v_pes = p3.v_adb(s_val) + (p3.v_in(u_bar) - p3.v_in(s_val)) + 0.5 * np.einsum("in,ij,jn->n", qt, K_pol, qt)
        v_surf = 0.5 * (p3.k[0] * Q_flat[0] ** 2 + p3.k[1] * Q_flat[1] ** 2 + p3.k[2] * Q_flat[2] ** 2)
        v0 = float(v0_arr[k_idx])
        dv_full = (v_pes - v0) - v_surf

        # Exact 3D GH coupling matrix C_GH
        C_gh = (U_3d * dv_full[None, :]) @ U_3d.T
        W_gh = np.diag(eps_diag + v0) + C_gh

        # QVC coupling matrix C_QVC (and LVC matrix C_LVC)
        C_lvc = np.zeros((n_st, n_st), dtype=np.float64)
        C_qvc = np.zeros((n_st, n_st), dtype=np.float64)
        for m in range(3):
            term1 = (g_arr[m, k_idx] * p3.z0[m]) * ops_q[m].toarray()
            C_lvc += term1
            C_qvc += term1 + (0.5 * h_arr[m, m, k_idx] * (p3.z0[m] ** 2)) * ops_q2[m].toarray()
        for (a, b), op in ops_cross.items():
            C_qvc += (h_arr[a, b, k_idx] * p3.z0[a] * p3.z0[b]) * op.toarray()

        W_lvc = np.diag(eps_diag + v0) + C_lvc
        W_qvc = np.diag(eps_diag + v0) + C_qvc

        ev_gh = np.linalg.eigvalsh(W_gh)
        ev_qvc = np.linalg.eigvalsh(W_qvc)
        ev_lvc = np.linalg.eigvalsh(W_lvc)

        results.append({
            "s_bohr": float(s_val),
            "c_qvc_vs_gh_max_mev": float(np.max(np.abs(C_qvc - C_gh)) * m1.HA_TO_MEV),
            "c_qvc_vs_gh_rms_mev": float(np.sqrt(np.mean((C_qvc - C_gh) ** 2)) * m1.HA_TO_MEV),
            "c_lvc_vs_gh_max_mev": float(np.max(np.abs(C_lvc - C_gh)) * m1.HA_TO_MEV),
            "c_lvc_vs_gh_rms_mev": float(np.sqrt(np.mean((C_lvc - C_gh) ** 2)) * m1.HA_TO_MEV),
            "eig0_5_qvc_vs_gh_max_mev": float(np.max(np.abs(ev_qvc[:6] - ev_gh[:6])) * m1.HA_TO_MEV),
            "eig0_5_lvc_vs_gh_max_mev": float(np.max(np.abs(ev_lvc[:6] - ev_gh[:6])) * m1.HA_TO_MEV),
        })
    return results


def check_vpath_vs_true_min(p1: m1.ModelParams, p2: m2mod.Model2Params, p3: m3mod.Model3Params):
    """Quantify max|min_z V_PES(s, z) - V_path(s)| across the reaction path (Audit 3.9)."""
    s_grid = np.linspace(-6.0, 12.0, 361)
    # Model I
    diffs1 = []
    for sv in s_grid:
        sw = float(m1.switch_pol(np.array([sv]), p1)[0])
        k_eff = p1.k_pt * (1.0 - p1.eta_soft * sw)
        dz = p1.dz_eq_bohr * sw
        vpath = float(m1.v_adb(np.array([sv]), p1)[0])
        def f1(q):
            return vpath + float(m1.v_in_func(sv - p1.lambda_bar * q[0], p1) - m1.v_in_func(sv, p1)) + 0.5 * k_eff * (q[0] - dz) ** 2
        res = minimize(f1, x0=[dz], method="BFGS")
        diffs1.append((sv, (res.fun - vpath) * m1.HA_TO_MEV))
    i1 = int(np.argmax([abs(d[1]) for d in diffs1]))

    # Model II
    diffs2 = []
    for sv in s_grid:
        sw = float(p2.sw(sv))
        vpath = float(p2.v_adb(sv))
        def f2(q):
            return float(p2.v_full_3d(sv, q[0], q[1]))
        res = minimize(f2, x0=[p2.dz1 * sw, p2.dz2 * sw], method="BFGS")
        diffs2.append((sv, (res.fun - vpath) * m1.HA_TO_MEV))
    i2 = int(np.argmax([abs(d[1]) for d in diffs2]))

    # Model III
    diffs3 = []
    for sv in s_grid:
        sw = float(p3.sw(sv))
        vpath = float(p3.v_adb(sv))
        K_pol = np.zeros((3, 3))
        for i in range(3):
            K_pol[i, i] = p3.k[i] * (1.0 - p3.eta[i] * sw)
            for j in range(i + 1, 3):
                K_pol[i, j] = K_pol[j, i] = p3.c_mat[i, j] * math.sqrt(p3.k[i] * p3.k[j]) * sw
        dz = p3.dz * sw
        def f3(q):
            qt = q - dz
            return vpath + float(p3.v_in(sv - np.dot(p3.lam, q)) - p3.v_in(sv)) + 0.5 * float(qt @ K_pol @ qt)
        res = minimize(f3, x0=dz, method="BFGS")
        diffs3.append((sv, (res.fun - vpath) * m1.HA_TO_MEV))
    i3 = int(np.argmax([abs(d[1]) for d in diffs3]))

    return {
        "model1_max_diff_mev": float(diffs1[i1][1]),
        "model1_at_s_bohr": float(diffs1[i1][0]),
        "model1_at_sf_mev": float(diffs1[int(np.argmin(np.abs(s_grid - (-4.5))))][1]),
        "model2_max_diff_mev": float(diffs2[i2][1]),
        "model2_at_s_bohr": float(diffs2[i2][0]),
        "model3_max_diff_mev": float(diffs3[i3][1]),
        "model3_at_s_bohr": float(diffs3[i3][0]),
    }


def main():
    log_path = OUT_DIR / "round3_p0_audit.log"
    log_f = open(log_path, "w", encoding="utf-8", buffering=1)

    class Tee:
        def write(self, msg):
            sys.__stdout__.write(msg)
            sys.__stdout__.flush()
            log_f.write(msg)
            log_f.flush()
        def flush(self):
            sys.__stdout__.flush()
            log_f.flush()

    sys.stdout = Tee()
    t_all = time.perf_counter()
    out = {}

    print("=" * 78)
    print("ROUND 3 P0 MANDATORY SCIENTIFIC AUDIT")
    print("=" * 78)

    p1 = m1.ModelParams(m_mol=m1.M_H2, dz_eq_ang=0.06, eta_soft=0.18)
    p2 = m2mod.Model2Params()
    p3 = m3mod.Model3Params()

    # ------------------------------------------------------------------
    # 0. V_path(s) vs true min_z V_PES(s, z) check (Audit 3.9)
    # ------------------------------------------------------------------
    print("\n[0] Checking V_path(s) vs true relaxed min_z V_PES(s, z) (Audit 3.9)...")
    vpath_audit = check_vpath_vs_true_min(p1, p2, p3)
    out["vpath_vs_true_min"] = vpath_audit
    print(f"    Model I : max(V_min - V_path) = {vpath_audit['model1_max_diff_mev']:+.3f} meV at s={vpath_audit['model1_at_s_bohr']:.2f} bohr (at s_f: {vpath_audit['model1_at_sf_mev']:+.2e} meV)")
    print(f"    Model II: max(V_min - V_path) = {vpath_audit['model2_max_diff_mev']:+.3f} meV at s={vpath_audit['model2_at_s_bohr']:.2f} bohr")
    print(f"    Model III: max(V_min - V_path) = {vpath_audit['model3_max_diff_mev']:+.3f} meV at s={vpath_audit['model3_at_s_bohr']:.2f} bohr")

    # ------------------------------------------------------------------
    # 1. Model I: dt convergence, unitarity curves, rigid 1D resonances, spectral weight
    # ------------------------------------------------------------------
    print("\n[1] Model I: dt convergence, energy-resolved unitarity & rigid-1D resonance diagnosis...")
    s1, ds1, ks1 = m1.make_s_grid(ns=512, s_min=-16.0, s_max=40.0)
    e1_ev = np.linspace(0.010, 0.220, 211)
    e1_ha = e1_ev * m1.EV_TO_HA
    psi1_in = m1.make_initial_wavepacket(s1, s0=15.0, delta_s=0.46, e0_ev=0.075, m_mol=m1.M_H2, ks=ks1)
    j_in_1 = m1.incoming_flux_norm(s1, ds1, psi1_in, e1_ha, m1.M_H2)
    k1_i = np.sqrt(2.0 * m1.M_H2 * e1_ha)
    g_amp_sq = j_in_1 * (k1_i / m1.M_H2)
    g_amp_rel = g_amp_sq / np.max(g_amp_sq)

    r1_dt15 = ca.run_pd_gh_general(p1, s1, ds1, ks1, psi1_in, e1_ha, n_st=22, dt=15.0, n_steps=18000)
    r1_dt7p5 = ca.run_pd_gh_general(p1, s1, ds1, ks1, psi1_in, e1_ha, n_st=22, dt=7.5, n_steps=36000)
    p1_dt15 = np.sum(r1_dt15["p_diss_bare"], axis=0)
    p1_dt7p5 = np.sum(r1_dt7p5["p_diss_bare"], axis=0)
    dt1_rms = float(np.sqrt(np.mean((p1_dt15 - p1_dt7p5) ** 2)))
    dt1_max = float(np.max(np.abs(p1_dt15 - p1_dt7p5)))
    print(f"    Model I dt=15 vs 7.5 au (T=6.53 ps, N_st=22): RMS={dt1_rms:.3e}, max={dt1_max:.3e}")

    # Rigid 1D baseline at T=3.27, 6.53, 9.80 ps to distinguish bare shape resonances from coupled resonances
    p1_rig = m1.ModelParams(m_mol=m1.M_H2, lambda_bar=0.0, dz_eq_ang=0.0, eta_soft=0.0)
    rig_18k = ca.run_pd_gh_general(p1_rig, s1, ds1, ks1, psi1_in, e1_ha, n_st=1, dt=15.0, n_steps=18000)
    u_rig_18k = np.abs(rig_18k["p_diss_bare"][0] + rig_18k["p_scat"][0] - 1.0)
    # GH N_st=22 unitarity across 3.27, 6.53, 9.80 ps
    r1_9k = ca.run_pd_gh_general(p1, s1, ds1, ks1, psi1_in, e1_ha, n_st=22, dt=15.0, n_steps=9000)
    r1_27k = ca.run_pd_gh_general(p1, s1, ds1, ks1, psi1_in, e1_ha, n_st=22, dt=15.0, n_steps=27000)
    u1_9k = np.abs(np.sum(r1_9k["p_diss_bare"], axis=0) + np.sum(r1_9k["p_scat"], axis=0) - 1.0)
    u1_18k = np.abs(p1_dt15 + np.sum(r1_dt15["p_scat"], axis=0) - 1.0)
    u1_27k = np.abs(np.sum(r1_27k["p_diss_bare"], axis=0) + np.sum(r1_27k["p_scat"], axis=0) - 1.0)

    # Identify rigid 1D shape resonance peaks
    p_rig = rig_18k["p_diss_bare"][0]
    rig_peaks = [
        {"E_meV": float(e1_ev[i] * 1e3), "P_diss": float(p_rig[i]), "u_res": float(u_rig_18k[i])}
        for i in range(1, len(e1_ev) - 1)
        if p_rig[i] > p_rig[i - 1] and p_rig[i] > p_rig[i + 1] and e1_ev[i] < 0.12
    ]
    out["model1_dt_and_unitarity"] = {
        "dt15_vs_7p5_rms": dt1_rms,
        "dt15_vs_7p5_max": dt1_max,
        "g_amp_rel_at_10meV": float(g_amp_rel[0]),
        "g_amp_rel_at_15meV": float(g_amp_rel[5]),
        "g_amp_rel_at_20meV": float(g_amp_rel[10]),
        "g_amp_rel_at_220meV": float(g_amp_rel[-1]),
        "rigid_1d_rem_norm_6p53ps": rig_18k["remaining_norm"],
        "rigid_1d_unitarity_med": float(np.median(u_rig_18k)),
        "rigid_1d_unitarity_max": float(np.max(u_rig_18k)),
        "rigid_1d_unitarity_max_at_meV": float(e1_ev[int(np.argmax(u_rig_18k))] * 1e3),
        "rigid_1d_peaks": rig_peaks,
        "gh22_rem_norm_3p27_6p53_9p80": [r1_9k["remaining_norm"], r1_dt15["remaining_norm"], r1_27k["remaining_norm"]],
        "gh22_u_med_3p27_6p53_9p80": [float(np.median(u1_9k)), float(np.median(u1_18k)), float(np.median(u1_27k))],
        "gh22_u_frac_below_1e2_6p53": float(np.mean(u1_18k < 1e-2)),
        "gh22_u_frac_below_1e2_9p80": float(np.mean(u1_27k < 1e-2)),
        "gh22_time_rms_6p53_vs_9p80_all": float(np.sqrt(np.mean((p1_dt15 - np.sum(r1_27k["p_diss_bare"], axis=0)) ** 2))),
        "gh22_time_rms_6p53_vs_9p80_Ege60": float(
            np.sqrt(np.mean((p1_dt15[e1_ev >= 0.060] - np.sum(r1_27k["p_diss_bare"], axis=0)[e1_ev >= 0.060]) ** 2))
        ),
    }
    print(f"    Spectral weight |g|^2 rel: 10meV={g_amp_rel[0]:.3f}, 15meV={g_amp_rel[5]:.3f}, 20meV={g_amp_rel[10]:.3f}, 220meV={g_amp_rel[-1]:.3f}")
    print(f"    Rigid 1D (6.53 ps): rem_norm={rig_18k['remaining_norm']:.2e}, med|U-1|={np.median(u_rig_18k):.2e}, max={np.max(u_rig_18k):.3e} at {e1_ev[int(np.argmax(u_rig_18k))]*1e3:.0f} meV")
    print(f"    GH22 time RMS (6.53 vs 9.80 ps): all={out['model1_dt_and_unitarity']['gh22_time_rms_6p53_vs_9p80_all']:.3e}, E>=60meV={out['model1_dt_and_unitarity']['gh22_time_rms_6p53_vs_9p80_Ege60']:.3e}")

    # ------------------------------------------------------------------
    # 2. Model I Finite Temperature (T_s = 300 K): n0 = 0..8 (99.91% weight!)
    # ------------------------------------------------------------------
    print("\n[2] Model I Finite Temperature (300 K): n0 = 0..8 (99.91% weight), N_st = 22, 26, 30, 34...")
    t_surf = 300.0
    beta_ev = 1.0 / (m1.KB_EV_PER_K * t_surf)
    n0_all = list(range(9))  # 0..8 -> 99.905%
    z_exact = 1.0 / (1.0 - math.exp(-(p1.hw_mev * 1e-3) * beta_ev))
    w_exact_all = np.array([math.exp(-n0 * (p1.hw_mev * 1e-3) * beta_ev) / z_exact for n0 in n0_all])

    ft_grid = {}
    for nst in [22, 26, 30, 34]:
        ft_grid[nst] = {}
        for n0 in n0_all:
            rn = ca.run_pd_gh_general(p1, s1, ds1, ks1, psi1_in, e1_ha, n_st=nst, n0=n0, dt=15.0, n_steps=18000)
            ft_grid[nst][n0] = np.sum(rn["p_diss_bare"], axis=0)

    def boltz_avg(nst, n0_max, renormalize=True):
        ws = w_exact_all[: n0_max + 1].copy()
        if renormalize:
            ws = ws / np.sum(ws)
        return sum(ws[k] * ft_grid[nst][k] for k in range(n0_max + 1))

    p300_ref = boltz_avg(34, 8, renormalize=True)  # 99.905% coverage, N_st=34
    thermal_trunc = {}
    for n0m in [3, 4, 5, 6, 7, 8]:
        cov = float(np.sum(w_exact_all[: n0m + 1]) * 100.0)
        p_ren = boltz_avg(34, n0m, renormalize=True)
        p_raw = boltz_avg(34, n0m, renormalize=False)
        thermal_trunc[f"n0_0_to_{n0m}"] = {
            "coverage_pct": cov,
            "renorm_vs_n0_8_rms": float(np.sqrt(np.mean((p_ren - p300_ref) ** 2))),
            "renorm_vs_n0_8_max": float(np.max(np.abs(p_ren - p300_ref))),
            "unrenorm_vs_n0_8_rms": float(np.sqrt(np.mean((p_raw - p300_ref) ** 2))),
            "unrenorm_vs_n0_8_max": float(np.max(np.abs(p_raw - p300_ref))),
        }
        print(
            f"    Thermal trunc n0=0..{n0m} ({cov:6.3f}%): "
            f"renorm RMS={thermal_trunc[f'n0_0_to_{n0m}']['renorm_vs_n0_8_rms']:.2e} (max {thermal_trunc[f'n0_0_to_{n0m}']['renorm_vs_n0_8_max']:.2e}) | "
            f"unrenorm RMS={thermal_trunc[f'n0_0_to_{n0m}']['unrenorm_vs_n0_8_rms']:.2e}"
        )

    basis_trunc_ft = {}
    for nst in [22, 26, 30]:
        per_n = {}
        for n0 in n0_all:
            d = ft_grid[nst][n0] - ft_grid[34][n0]
            per_n[f"n0={n0}"] = {"rms": float(np.sqrt(np.mean(d**2))), "max": float(np.max(np.abs(d)))}
        d_avg = boltz_avg(nst, 8, renormalize=True) - p300_ref
        per_n["boltzmann_n0_0_to_8"] = {"rms": float(np.sqrt(np.mean(d_avg**2))), "max": float(np.max(np.abs(d_avg)))}
        basis_trunc_ft[f"N_st={nst}"] = per_n
        print(
            f"    Basis trunc N_st={nst} vs 34 (n0=0..8): n0=4 RMS={per_n['n0=4']['rms']:.2e}, "
            f"n0=8 RMS={per_n['n0=8']['rms']:.2e}, 300K avg RMS={per_n['boltzmann_n0_0_to_8']['rms']:.2e}"
        )

    out["model1_finite_temp_complete"] = {
        "weights_exact_0_to_8": w_exact_all.tolist(),
        "thermal_truncation_at_N34": thermal_trunc,
        "basis_truncation_vs_N34": basis_trunc_ft,
    }

    # ------------------------------------------------------------------
    # 3. Model II: dt convergence & T = 3.66 vs 5.49 ps ranking + energy breakdown
    # ------------------------------------------------------------------
    print("\n[3] Model II: dt convergence (18 vs 9 au) & T = 5.49 ps basis ranking check...")
    s2, ds2, ks2 = m1.make_s_grid(ns=256, s_min=-14.0, s_max=34.0)
    e2_ev = np.linspace(0.015, 0.210, 196)
    e2_ha = e2_ev * m1.EV_TO_HA
    psi2_in = m1.make_initial_wavepacket(s2, s0=14.5, delta_s=0.46, e0_ev=0.075, m_mol=p2.m_mol, ks=ks2)

    st2_h12 = m2mod.build_fock_basis_m2("hierarchical", 12, 6, 12, weight2=1.8)
    st2_d10x8 = m2mod.build_fock_basis_m2("direct", 10, 8)
    r2_dt18 = ca.run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, st2_h12, dt=18.0, n_steps=8400, order=5)
    r2_dt9 = ca.run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, st2_h12, dt=9.0, n_steps=16800, order=5)
    dt2_rms = float(np.sqrt(np.mean((r2_dt18["p_diss_tot"] - r2_dt9["p_diss_tot"]) ** 2)))
    dt2_max = float(np.max(np.abs(r2_dt18["p_diss_tot"] - r2_dt9["p_diss_tot"])))
    print(f"    Model II dt=18 vs 9 au (T=3.66 ps, Hier N_st=51): RMS={dt2_rms:.3e}, max={dt2_max:.3e}")

    # Load Round 2 3D FFT reference at 3.66 and 5.49 ps, and verify T = 5.49 ps ranking
    d_r2 = np.load(R2_DIR / "convergence_audit_curves.npz")
    p3d_8400_ref = d_r2["p3d_m2_8400"] if "p3d_m2_8400" in d_r2 else None
    # Run 3D 28x22 at 8400 and 12600 if not stored in npz to get exact energy-resolved unitarity too
    p3d_8400, ps3d_8400, rem2_8400, _ = ca.run_exact_3d_m2_general(p2, s2, ds2, ks2, psi2_in, e2_ha, dt=18.0, n_steps=8400, nq1=28, nq2=22)
    p3d_12600, ps3d_12600, rem2_12600, _ = ca.run_exact_3d_m2_general(p2, s2, ds2, ks2, psi2_in, e2_ha, dt=18.0, n_steps=12600, nq1=28, nq2=22)
    u2_8400 = np.abs(p3d_8400 + ps3d_8400 - 1.0)
    u2_12600 = np.abs(p3d_12600 + ps3d_12600 - 1.0)
    diff2_t = p3d_8400 - p3d_12600
    m2_hi = e2_ev >= 0.060

    r2_h12_5p49 = ca.run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, st2_h12, dt=18.0, n_steps=12600, order=5)
    r2_d10_5p49 = ca.run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, st2_d10x8, dt=18.0, n_steps=12600, order=5)
    out["model2_p0_audit"] = {
        "dt18_vs_9_rms": dt2_rms,
        "dt18_vs_9_max": dt2_max,
        "t3p66_vs_5p49_rms_all": float(np.sqrt(np.mean(diff2_t**2))),
        "t3p66_vs_5p49_rms_Ege60": float(np.sqrt(np.mean(diff2_t[m2_hi] ** 2))),
        "t3p66_vs_5p49_max_all": float(np.max(np.abs(diff2_t))),
        "t3p66_vs_5p49_max_at_meV": float(e2_ev[int(np.argmax(np.abs(diff2_t)))] * 1e3),
        "u_med_3p66": float(np.median(u2_8400)),
        "u_med_5p49": float(np.median(u2_12600)),
        "u_max_Ege60_3p66": float(np.max(u2_8400[m2_hi])),
        "u_max_Ege60_5p49": float(np.max(u2_12600[m2_hi])),
        "at_5p49ps_hier51_vs_3d28x22_rms": float(np.sqrt(np.mean((r2_h12_5p49["p_diss_tot"] - p3d_12600) ** 2))),
        "at_5p49ps_direct99_vs_3d28x22_rms": float(np.sqrt(np.mean((r2_d10_5p49["p_diss_tot"] - p3d_12600) ** 2))),
        "at_3p66ps_hier51_vs_3d28x22_rms": float(np.sqrt(np.mean((r2_dt18["p_diss_tot"] - p3d_8400) ** 2))),
    }
    print(f"    Model II time diff 3.66 vs 5.49 ps: all RMS={out['model2_p0_audit']['t3p66_vs_5p49_rms_all']:.3e}, E>=60meV RMS={out['model2_p0_audit']['t3p66_vs_5p49_rms_Ege60']:.3e}, max at {out['model2_p0_audit']['t3p66_vs_5p49_max_at_meV']:.0f} meV")
    print(f"    Model II at 5.49 ps: Hier(51) RMS={out['model2_p0_audit']['at_5p49ps_hier51_vs_3d28x22_rms']:.3e} vs Direct(99) RMS={out['model2_p0_audit']['at_5p49ps_direct99_vs_3d28x22_rms']:.3e}")

    # ------------------------------------------------------------------
    # 4. Model III: Independent 3D GH Nonlinear vs QVC Check (Audit 3.2)
    # ------------------------------------------------------------------
    print("\n[4] Model III: Independent 3D Gauss-Hermite Nonlinear PES vs QVC Matrix Audit...")
    m3_nl_audit = audit_m3_nonlinear_vs_qvc(p3, [5.0, 2.75, 0.90, 0.45, -4.0])
    out["model3_nonlinear_vs_qvc"] = m3_nl_audit
    for row in m3_nl_audit:
        print(
            f"    s={row['s_bohr']:+5.2f} bohr: C_QVC vs GH max={row['c_qvc_vs_gh_max_mev']:.3f} meV (RMS {row['c_qvc_vs_gh_rms_mev']:.3f}), "
            f"eig0..5 max={row['eig0_5_qvc_vs_gh_max_mev']:.3f} meV | LVC eig0..5 max={row['eig0_5_lvc_vs_gh_max_mev']:.3f} meV"
        )

    # ------------------------------------------------------------------
    # 5. Model III: Unconstrained Basis Counts, Reference Convergence (326 vs 328 vs 433)
    #    & Mode-3 Contribution + Converged M=2 Floor (Audits 3.1 & 3.6)
    # ------------------------------------------------------------------
    print("\n[5] Model III: Unconstrained Basis Definition (326 vs 328 vs 433) & Mode-3 Analysis...")
    s3, ds3, ks3 = s2, ds2, ks2
    e3_ev, e3_ha, psi3_in = e2_ev, e2_ha, psi2_in

    state_counts_check = {}
    for ne in [6, 8, 10, 12, 14, 16, 18, 20]:
        sts_u = build_unconstrained_hier_m3(float(ne))
        state_counts_check[f"Neff={ne}"] = {
            "n_st_unconstrained": len(sts_u),
            "max_n1": max(st[0] for st in sts_u),
            "max_n2": max(st[1] for st in sts_u),
            "max_n3": max(st[2] for st in sts_u),
        }
    st_r2_326 = build_unconstrained_hier_m3(18.0, n_caps=(18, 9, 6))
    st_328 = build_unconstrained_hier_m3(18.0)
    missing_from_326 = sorted(set(st_328) - set(st_r2_326))
    print(f"    Unconstrained state counts: { {k: v['n_st_unconstrained'] for k, v in state_counts_check.items()} }")
    print(f"    Exact states excluded by Round 2 tuple (18,9,6) at Neff=18 ({len(st_r2_326)} vs {len(st_328)}): {missing_from_326}")

    # Run unconstrained Neff = 14 (173), 16 (241), 18 (328), 20 (433), plus Round 2's 326 to verify diff!
    st_14 = build_unconstrained_hier_m3(14.0)
    st_16 = build_unconstrained_hier_m3(16.0)
    st_20 = build_unconstrained_hier_m3(20.0)
    # Also test larger primary-mode cap: (20, 10, 7) with Neff=18 is identical to 328; test Neff=18 with cap n1<=16 vs 18
    st_18_cap16 = build_unconstrained_hier_m3(18.0, n_caps=(16, 10, 7))

    r3_14 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_14, dt=18.0, n_steps=6000, order=5)
    r3_16 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_16, dt=18.0, n_steps=6000, order=6)
    r3_326 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_r2_326, dt=18.0, n_steps=6000, order=6)
    r3_328 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_328, dt=18.0, n_steps=6000, order=6)
    r3_20 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_20, dt=18.0, n_steps=6000, order=6)
    p3_ref20 = r3_20["p_diss_tot"]

    print(f"    Ref 326 vs 328 (effect of (0,10,0),(0,0,7)): RMS={np.sqrt(np.mean((r3_326['p_diss_tot']-r3_328['p_diss_tot'])**2)):.3e}, max={np.max(np.abs(r3_326['p_diss_tot']-r3_328['p_diss_tot'])):.3e}")
    print(f"    Ref 241 vs 328: RMS={np.sqrt(np.mean((r3_16['p_diss_tot']-r3_328['p_diss_tot'])**2)):.3e}")
    print(f"    Ref 328 vs 433 (Neff=18 vs 20): RMS={np.sqrt(np.mean((r3_328['p_diss_tot']-p3_ref20)**2)):.3e}, max={np.max(np.abs(r3_328['p_diss_tot']-p3_ref20)):.3e}")
    print(f"    Hier Neff=14 (N_st={len(st_14)}) vs Ref(433): RMS={np.sqrt(np.mean((r3_14['p_diss_tot']-p3_ref20)**2)):.3e}, max={np.max(np.abs(r3_14['p_diss_tot']-p3_ref20)):.3e}")
    print(f"    Hier Neff=16 (N_st={len(st_16)}) vs Ref(433): RMS={np.sqrt(np.mean((r3_16['p_diss_tot']-p3_ref20)**2)):.3e}, max={np.max(np.abs(r3_16['p_diss_tot']-p3_ref20)):.3e}")

    # Mode-omission convergence: M=2 only at Neff = 14 (67), 16 (86), 18 (107), 20 (130)
    m2_floors = {}
    p_m2_conv = None
    for ne_m2 in [14, 16, 18, 20]:
        st_m2 = build_unconstrained_hier_m3(float(ne_m2), n_caps=(ne_m2, int(ne_m2 / 1.8), 0))
        r_m2 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_m2, dt=18.0, n_steps=6000, order=5)
        rms_vs_ref = float(np.sqrt(np.mean((r_m2["p_diss_tot"] - p3_ref20) ** 2)))
        max_vs_ref = float(np.max(np.abs(r_m2["p_diss_tot"] - p3_ref20)))
        m2_floors[f"Neff={ne_m2}"] = {"n_st": len(st_m2), "rms": rms_vs_ref, "max": max_vs_ref, "time_s": r_m2["time_s"]}
        print(f"    M=2 only (n3=0) Neff={ne_m2:2d} (N_st={len(st_m2):3d}) vs M=3 Ref(433): RMS={rms_vs_ref:.3e}, max={max_vs_ref:.3e}")
        if ne_m2 == 20:
            p_m2_conv = r_m2["p_diss_tot"]

    # Self-convergence of M=2 only (Neff=18 vs 20)
    st_m2_18 = build_unconstrained_hier_m3(18.0, n_caps=(18, 10, 0))
    # Extract physical Q3 excitation & mode-resolved bare phonon energy transfer from Ref(433)
    n1_vec = np.array([st[0] for st in st_20], dtype=np.float64)
    n2_vec = np.array([st[1] for st in st_20], dtype=np.float64)
    n3_vec = np.array([st[2] for st in st_20], dtype=np.float64)
    mask_n3_ge1 = n3_vec >= 1
    p_n3_ge1 = np.sum(r3_20["p_diss_ch"][mask_n3_ge1], axis=0)
    p_n2_ge1 = np.sum(r3_20["p_diss_ch"][n2_vec >= 1], axis=0)
    p_n1_ge1 = np.sum(r3_20["p_diss_ch"][n1_vec >= 1], axis=0)
    valid_m3 = p3_ref20 > 0.05
    frac_n3_ge1 = p_n3_ge1[valid_m3] / p3_ref20[valid_m3]
    dE1_mev = ((n1_vec * p3.hw_mev[0]) @ r3_20["p_diss_ch"])[valid_m3] / p3_ref20[valid_m3]
    dE2_mev = ((n2_vec * p3.hw_mev[1]) @ r3_20["p_diss_ch"])[valid_m3] / p3_ref20[valid_m3]
    dE3_mev = ((n3_vec * p3.hw_mev[2]) @ r3_20["p_diss_ch"])[valid_m3] / p3_ref20[valid_m3]
    dE_tot_mev = dE1_mev + dE2_mev + dE3_mev

    diff_m3_m2 = p3_ref20 - p_m2_conv
    idx_q3_max = int(np.argmax(np.abs(diff_m3_m2)))

    out["model3_basis_and_mode3"] = {
        "unconstrained_counts": state_counts_check,
        "round2_326_missing_states": [list(x) for x in missing_from_326],
        "ref_326_vs_328_rms": float(np.sqrt(np.mean((r3_326["p_diss_tot"] - r3_328["p_diss_tot"]) ** 2))),
        "ref_326_vs_328_max": float(np.max(np.abs(r3_326["p_diss_tot"] - r3_328["p_diss_tot"]))),
        "ref_241_vs_328_rms": float(np.sqrt(np.mean((r3_16["p_diss_tot"] - r3_328["p_diss_tot"]) ** 2))),
        "ref_328_vs_433_rms": float(np.sqrt(np.mean((r3_328["p_diss_tot"] - p3_ref20) ** 2))),
        "ref_328_vs_433_max": float(np.max(np.abs(r3_328["p_diss_tot"] - p3_ref20))),
        "hier_neff14_173_vs_433_rms": float(np.sqrt(np.mean((r3_14["p_diss_tot"] - p3_ref20) ** 2))),
        "hier_neff14_173_vs_433_max": float(np.max(np.abs(r3_14["p_diss_tot"] - p3_ref20))),
        "hier_neff16_241_vs_433_rms": float(np.sqrt(np.mean((r3_16["p_diss_tot"] - p3_ref20) ** 2))),
        "hier_neff16_241_vs_433_max": float(np.max(np.abs(r3_16["p_diss_tot"] - p3_ref20))),
        "m2_only_convergence": m2_floors,
        "q3_excitation_frac_mean_Evalid": float(np.mean(frac_n3_ge1)),
        "q3_excitation_frac_max_Evalid": float(np.max(frac_n3_ge1)),
        "q3_excitation_prob_max": float(np.max(p_n3_ge1)),
        "mean_bare_dE_mev_mode1_2_3": [float(np.mean(dE1_mev)), float(np.mean(dE2_mev)), float(np.mean(dE3_mev))],
        "share_bare_dE_pct_mode1_2_3": [
            float(np.mean(dE1_mev / dE_tot_mev) * 100.0),
            float(np.mean(dE2_mev / dE_tot_mev) * 100.0),
            float(np.mean(dE3_mev / dE_tot_mev) * 100.0),
        ],
        "q3_max_Pdiss_shift": float(diff_m3_m2[idx_q3_max]),
        "q3_max_Pdiss_shift_at_meV": float(e3_ev[idx_q3_max] * 1e3),
    }
    print(f"    Q3 excitation fraction (P_diss>0.05): mean={np.mean(frac_n3_ge1)*100:.2f}%, max={np.max(frac_n3_ge1)*100:.2f}% (max abs prob {np.max(p_n3_ge1):.3f})")
    print(f"    Mean bare <dE> shares (mode 1 / 2 / 3): {np.mean(dE1_mev):.2f} / {np.mean(dE2_mev):.2f} / {np.mean(dE3_mev):.2f} meV "
          f"({out['model3_basis_and_mode3']['share_bare_dE_pct_mode1_2_3'][0]:.1f}% / {out['model3_basis_and_mode3']['share_bare_dE_pct_mode1_2_3'][1]:.1f}% / {out['model3_basis_and_mode3']['share_bare_dE_pct_mode1_2_3'][2]:.1f}%)")
    print(f"    Max Q3 shift on P_diss: {diff_m3_m2[idx_q3_max]:+.4f} at E={e3_ev[idx_q3_max]*1e3:.0f} meV")

    # ------------------------------------------------------------------
    # 6. Model III: Time Convergence (2.61, 3.92, 5.22 ps), Unitarity, dt & Taylor K
    # ------------------------------------------------------------------
    print("\n[6] Model III: Propagation-time (2.61, 3.92, 5.22 ps), unitarity, dt & K convergence (Hier N_st=117)...")
    st_12 = build_unconstrained_hier_m3(12.0)
    r3_t2p61 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_12, dt=18.0, n_steps=6000, order=5)
    r3_t3p92 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_12, dt=18.0, n_steps=9000, order=5)
    r3_t5p22 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_12, dt=18.0, n_steps=12000, order=5)
    r3_dt9 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_12, dt=9.0, n_steps=12000, order=5)
    r3_k7 = run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, st_12, dt=18.0, n_steps=6000, order=7)

    u3_2p61 = np.abs(r3_t2p61["p_diss_tot"] + r3_t2p61["p_scat_tot"] - 1.0)
    u3_3p92 = np.abs(r3_t3p92["p_diss_tot"] + r3_t3p92["p_scat_tot"] - 1.0)
    u3_5p22 = np.abs(r3_t5p22["p_diss_tot"] + r3_t5p22["p_scat_tot"] - 1.0)
    u3_ref20 = np.abs(r3_20["p_diss_tot"] + r3_20["p_scat_tot"] - 1.0)
    m3_hi = e3_ev >= 0.060

    out["model3_time_dt_K_audit"] = {
        "rem_norm_2p61_3p92_5p22": [r3_t2p61["rem_norm"], r3_t3p92["rem_norm"], r3_t5p22["rem_norm"]],
        "u_med_2p61_3p92_5p22": [float(np.median(u3_2p61)), float(np.median(u3_3p92)), float(np.median(u3_5p22))],
        "u_med_ref20_2p61": float(np.median(u3_ref20)),
        "ref20_rem_norm_2p61": r3_20["rem_norm"],
        "t2p61_vs_5p22_rms_all": float(np.sqrt(np.mean((r3_t2p61["p_diss_tot"] - r3_t5p22["p_diss_tot"]) ** 2))),
        "t2p61_vs_5p22_rms_Ege60": float(np.sqrt(np.mean((r3_t2p61["p_diss_tot"][m3_hi] - r3_t5p22["p_diss_tot"][m3_hi]) ** 2))),
        "t3p92_vs_5p22_rms_all": float(np.sqrt(np.mean((r3_t3p92["p_diss_tot"] - r3_t5p22["p_diss_tot"]) ** 2))),
        "t3p92_vs_5p22_rms_Ege60": float(np.sqrt(np.mean((r3_t3p92["p_diss_tot"][m3_hi] - r3_t5p22["p_diss_tot"][m3_hi]) ** 2))),
        "dt18_vs_9_rms": float(np.sqrt(np.mean((r3_t2p61["p_diss_tot"] - r3_dt9["p_diss_tot"]) ** 2))),
        "dt18_vs_9_max": float(np.max(np.abs(r3_t2p61["p_diss_tot"] - r3_dt9["p_diss_tot"]))),
        "K5_vs_K7_rms": float(np.sqrt(np.mean((r3_t2p61["p_diss_tot"] - r3_k7["p_diss_tot"]) ** 2))),
        "K5_vs_K7_max": float(np.max(np.abs(r3_t2p61["p_diss_tot"] - r3_k7["p_diss_tot"]))),
    }
    print(f"    Model III rem_norm (2.61 / 3.92 / 5.22 ps): {r3_t2p61['rem_norm']:.3e} / {r3_t3p92['rem_norm']:.3e} / {r3_t5p22['rem_norm']:.3e}")
    print(f"    Model III med|U-1| (2.61 / 3.92 / 5.22 ps): {np.median(u3_2p61):.2e} / {np.median(u3_3p92):.2e} / {np.median(u3_5p22):.2e}")
    print(f"    Model III time RMS vs 5.22 ps: 2.61ps all={out['model3_time_dt_K_audit']['t2p61_vs_5p22_rms_all']:.3e} (E>=60: {out['model3_time_dt_K_audit']['t2p61_vs_5p22_rms_Ege60']:.3e}); "
          f"3.92ps all={out['model3_time_dt_K_audit']['t3p92_vs_5p22_rms_all']:.3e} (E>=60: {out['model3_time_dt_K_audit']['t3p92_vs_5p22_rms_Ege60']:.3e})")
    print(f"    Model III dt=18 vs 9 au: RMS={out['model3_time_dt_K_audit']['dt18_vs_9_rms']:.3e}, max={out['model3_time_dt_K_audit']['dt18_vs_9_max']:.3e}")
    print(f"    Model III Taylor K=5 vs 7: RMS={out['model3_time_dt_K_audit']['K5_vs_K7_rms']:.3e}, max={out['model3_time_dt_K_audit']['K5_vs_K7_max']:.3e}")

    out["total_runtime_s"] = time.perf_counter() - t_all
    with open(OUT_DIR / "round3_p0_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(
        OUT_DIR / "round3_p0_audit_curves.npz",
        e1_ev=e1_ev,
        g_amp_rel=g_amp_rel,
        u1_9k=u1_9k,
        u1_18k=u1_18k,
        u1_27k=u1_27k,
        u_rig_18k=u_rig_18k,
        p300_ref_n34_n0_8=p300_ref,
        p300_n34_n0_4_renorm=boltz_avg(34, 4, renormalize=True),
        e2_ev=e2_ev,
        u2_8400=u2_8400,
        u2_12600=u2_12600,
        p3d_8400=p3d_8400,
        p3d_12600=p3d_12600,
        e3_ev=e3_ev,
        p3_ref_433=p3_ref20,
        p3_ref_328=r3_328["p_diss_tot"],
        p3_hier_117=r3_t2p61["p_diss_tot"],
        p3_hier_173=r3_14["p_diss_tot"],
        p3_m2_conv=p_m2_conv,
        p3_n3_ge1=p_n3_ge1,
        u3_2p61=u3_2p61,
        u3_3p92=u3_3p92,
        u3_5p22=u3_5p22,
    )
    print(f"\n[DONE] Round 3 P0 audit completed in {out['total_runtime_s']:.1f} s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
