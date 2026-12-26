#!/usr/bin/env python3
"""
Round 2 Task 4: Three-Phonon-Mode (M = 3) Reactive Scattering Benchmark
with Anisotropic Coupling and Full 3x3 Duschinsky Mode Mixing.

Physical model (H2 on heavy active surface atom, m_s = 195.084 u):
  Mode Q1 (vertical puckering)     : hw1 = 20 meV, lam1 = 0.85, dz1 = 0.050 A, eta1 = 0.16
  Mode Q2 (in-plane lateral)       : hw2 = 14 meV, lam2 = 0.30, dz2 = 0.025 A, eta2 = 0.10
  Mode Q3 (host-shell breathing)   : hw3 = 11 meV, lam3 = 0.18, dz3 = 0.015 A, eta3 = 0.06
  Duschinsky bilinear couplings    : c12 = 0.14, c13 = 0.10, c23 = 0.08 (plus barrier cross-terms)

Systematic comparisons:
  1. Full 3x3 effective Hessian minimum eigenvalue audit + spectral positive-definiteness clipping.
  2. Self-converged large-basis M=3 reference verification (Ref A vs Ref B) & remaining norm check.
  3. Accuracy vs channel count N_st: M=1 only, M=2 only, Direct-Product, Uniform Simplex,
     and Energy/Coupling-Weighted Hierarchical Fock truncation.
  4. Actual measured operator memory (bytes), wavepacket memory (bytes), setup/pre-diagonalization
     time, and propagation wall-clock time: Dense Pre-Diagonalization vs Matrix-Free Sparse Taylor.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "round2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import pd_tdwp_1d_prototype as m1


class Model3Params:
    def __init__(self):
        self.m_mol = m1.M_H2
        self.m_pt = m1.M_PT
        self.hw_mev = np.array([20.0, 14.0, 11.0], dtype=np.float64)
        self.w = self.hw_mev * m1.MEV_TO_HA
        self.k = self.m_pt * (self.w**2)
        self.alpha = np.sqrt(self.m_pt * self.w)
        self.z0 = 1.0 / (math.sqrt(2.0) * self.alpha)

        # Reaction path V_adb(s) matching Model II scale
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

        # Anisotropic molecule-phonon couplings for 3 modes
        self.lam = np.array([0.85, 0.30, 0.18], dtype=np.float64)
        self.dz_ang = np.array([0.050, 0.025, 0.015], dtype=np.float64)
        self.dz = self.dz_ang * m1.ANG_TO_BOHR
        self.eta = np.array([0.16, 0.10, 0.06], dtype=np.float64)
        self.s_pol = 2.80
        self.g_pol = 0.70

        # Off-diagonal Duschinsky fractions c_ij * sqrt(k_i * k_j) * sw(s)
        self.c_mat = np.array([
            [0.00, 0.14, 0.10],
            [0.14, 0.00, 0.08],
            [0.10, 0.08, 0.00],
        ], dtype=np.float64)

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
        Full 4D PES (s, q1, q2, q3):
          V_PES = V_adb(s) + [V_in(s - sum_i lam_i q_i) - V_in(s)]
                  + 0.5 * sum_{i,j} K_pol,ij(s) (q_i - dz_i(s)) (q_j - dz_j(s))
        Returns v0(s), g(3, ns), h(3, 3, ns) with exact bare-surface subtraction & spectral Hessian clipping.
        """
        ns = len(s)
        sw = self.sw(s)
        d1 = self.v_in_d1(s)
        d2 = self.v_in_d2(s)

        # Build K_pol(3, 3, ns) and dz(3, ns)
        K_pol = np.zeros((3, 3, ns), dtype=np.float64)
        for i in range(3):
            K_pol[i, i] = self.k[i] * (1.0 - self.eta[i] * sw)
            for j in range(i + 1, 3):
                val = self.c_mat[i, j] * math.sqrt(self.k[i] * self.k[j]) * sw
                K_pol[i, j] = val
                K_pol[j, i] = val

        dz_s = self.dz[:, None] * sw[None, :]  # (3, ns)

        # V0(s) = V_adb(s) + 0.5 * dz^T K_pol dz
        reorg = 0.5 * np.einsum("is,ijs,js->s", dz_s, K_pol, dz_s)
        v0 = self.v_adb(s) + reorg

        # First derivative at q=0: g_i = -lam_i d1 - sum_j K_pol,ij dz_j
        g = -self.lam[:, None] * d1[None, :] - np.einsum("ijs,js->is", K_pol, dz_s)

        # Second derivative shift h_ij = lam_i lam_j d2 + K_pol,ij - k_i delta_ij
        h = np.zeros((3, 3, ns), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                h[i, j] = (self.lam[i] * self.lam[j]) * d2 + K_pol[i, j] - (self.k[i] if i == j else 0.0)

        # Repulsive-wall damping window
        damp = 0.5 * (1.0 - np.tanh((v0 - 3.5 * m1.EV_TO_HA) / (0.5 * m1.EV_TO_HA)))
        g *= damp[None, :]
        h *= damp[None, None, :]

        # Spectral positive-definiteness check & clipping of full 3x3 H_eff(s) = diag(k) + h(s)
        k_floor = 0.25 * float(np.min(self.k))
        min_eig_before = float("inf")
        min_eig_after = float("inf")
        n_clipped = 0
        for idx in range(ns):
            H = np.diag(self.k) + h[:, :, idx]
            vals, vecs = np.linalg.eigh(H)
            if vals[0] < min_eig_before:
                min_eig_before = float(vals[0])
            if vals[0] < k_floor:
                n_clipped += 1
                vals_c = np.maximum(vals, k_floor)
                Hc = vecs @ np.diag(vals_c) @ vecs.T
                h[:, :, idx] = Hc - np.diag(self.k)
                min_eig_after = min(min_eig_after, float(vals_c[0]))
            else:
                min_eig_after = min(min_eig_after, float(vals[0]))

        hess_info = {
            "min_eig_before_ratio": min_eig_before / float(np.min(self.k)),
            "min_eig_after_ratio": min_eig_after / float(np.min(self.k)),
            "n_clipped": n_clipped,
        }
        return v0, g, h, hess_info


def build_fock_basis_m3(scheme: str, n_max_tuple, n_eff=None, weights=(1.0, 1.8, 2.5)):
    n1m, n2m, n3m = n_max_tuple
    w1, w2, w3 = weights
    states = []
    for n1 in range(n1m + 1):
        for n2 in range(n2m + 1):
            for n3 in range(n3m + 1):
                if scheme == "direct":
                    states.append((n1, n2, n3))
                elif scheme == "simplex":
                    if n1 + n2 + n3 <= n_eff:
                        states.append((n1, n2, n3))
                elif scheme == "hierarchical":
                    if w1 * n1 + w2 * n2 + w3 * n3 <= n_eff + 1e-9:
                        states.append((n1, n2, n3))
    return states


def build_m3_sparse_ops(states):
    """Build constant sparse ladder matrices for M=3 LVC + full QVC (10 operator terms total)."""
    n_st = len(states)
    idx_map = {st: i for i, st in enumerate(states)}

    def csr_from_entries(rows, cols, vals):
        return csr_matrix((vals, (rows, cols)), shape=(n_st, n_st), dtype=np.float64)

    ops_q = []
    ops_q2 = []
    for m in range(3):
        r, c, v = [], [], []
        r2, c2, v2 = [], [], []
        for i, st in enumerate(states):
            nm = st[m]
            # (a + a^dag)
            for dn, fac in [(+1, math.sqrt(nm + 1)), (-1, math.sqrt(nm) if nm > 0 else 0.0)]:
                nst = list(st); nst[m] = nm + dn
                j = idx_map.get(tuple(nst))
                if j is not None and fac > 0:
                    r.append(j); c.append(i); v.append(fac)
            # (2n + 1 + a^2 + a^dag^2)
            r2.append(i); c2.append(i); v2.append(2.0 * nm + 1.0)
            for dn, fac in [(+2, math.sqrt((nm + 1) * (nm + 2))), (-2, math.sqrt(nm * (nm - 1)) if nm >= 2 else 0.0)]:
                nst = list(st); nst[m] = nm + dn
                j = idx_map.get(tuple(nst))
                if j is not None and fac > 0:
                    r2.append(j); c2.append(i); v2.append(fac)
        ops_q.append(csr_from_entries(r, c, v))
        ops_q2.append(csr_from_entries(r2, c2, v2))

    ops_cross = {}
    for a in range(3):
        for b in range(a + 1, 3):
            r, c, v = [], [], []
            for i, st in enumerate(states):
                na, nb = st[a], st[b]
                for da, fa in [(+1, math.sqrt(na + 1)), (-1, math.sqrt(na) if na > 0 else 0.0)]:
                    for db, fb in [(+1, math.sqrt(nb + 1)), (-1, math.sqrt(nb) if nb > 0 else 0.0)]:
                        if fa * fb <= 0:
                            continue
                        nst = list(st); nst[a] = na + da; nst[b] = nb + db
                        j = idx_map.get(tuple(nst))
                        if j is not None:
                            r.append(j); c.append(i); v.append(fa * fb)
            ops_cross[(a, b)] = csr_from_entries(r, c, v)
    return idx_map, ops_q, ops_q2, ops_cross


def run_m3_matrix_free(p: Model3Params, s, ds, ks, psi_in_s, energies_ha, states, dt=18.0, n_steps=8400, order=5):
    t_setup0 = time.perf_counter()
    n_st = len(states)
    ns = len(s)
    v0, g, h, hess_info = p.v_rigid_and_derivs(s)
    idx_map, ops_q, ops_q2, ops_cross = build_m3_sparse_ops(states)

    kappa = g * p.z0[:, None]  # (3, ns)
    gamma_diag = np.array([0.5 * h[i, i] * (p.z0[i] ** 2) for i in range(3)])  # (3, ns)
    gamma_cross = {(a, b): h[a, b] * p.z0[a] * p.z0[b] for a in range(3) for b in range(a + 1, 3)}
    eps_diag = np.array(
        [(st[0] + 0.5) * p.w[0] + (st[1] + 0.5) * p.w[1] + (st[2] + 0.5) * p.w[2] for st in states],
        dtype=np.float64,
    )

    # Stack all 9 sparse ladder operators into one CSR matrix for single-dispatch C++ SpMM
    all_ops = ops_q + ops_q2 + [ops_cross[(0, 1)], ops_cross[(0, 2)], ops_cross[(1, 2)]]
    M_stack = vstack(all_ops, format="csr")
    coeff_9 = np.vstack([
        kappa[0], kappa[1], kappa[2],
        gamma_diag[0], gamma_diag[1], gamma_diag[2],
        gamma_cross[(0, 1)], gamma_cross[(0, 2)], gamma_cross[(1, 2)],
    ])  # (9, ns)

    # Exact measured operator memory (10 scalar fields on s-grid + constant CSR index arrays)
    scalar_bytes = (
        v0.nbytes + kappa.nbytes + gamma_diag.nbytes
        + sum(arr.nbytes for arr in gamma_cross.values())
        + eps_diag.nbytes
    )
    csr_bytes = M_stack.data.nbytes + M_stack.indices.nbytes + M_stack.indptr.nbytes
    op_mem_bytes = scalar_bytes + csr_bytes

    cap_s = m1.build_cap(s, -5.5, 24.5, strength_left=0.015, strength_right=0.004)
    exp_scalar_half = np.exp(-0.5j * v0 * dt) * np.exp(-0.5 * cap_s * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)
    t_setup = time.perf_counter() - t_setup0

    coeff_9_b = coeff_9[:, None, :]

    def apply_op(psi):
        stacked = M_stack.dot(psi).reshape(9, n_st, ns)
        np.multiply(stacked, coeff_9_b, out=stacked)
        out = stacked.sum(axis=0)
        out += eps_diag[:, None] * psi
        return out

    t_prop0 = time.perf_counter()
    psi = np.zeros((n_st, ns), dtype=np.complex128)
    psi[idx_map[(0, 0, 0)]] = psi_in_s
    psi_mem_bytes = psi.nbytes

    idx_f = int(np.argmin(np.abs(s - (-4.0))))
    e_tot = energies_ha + 0.5 * float(np.sum(p.w))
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

    t_prop = time.perf_counter() - t_prop0
    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_ch = (-1.0 / p.m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
    rem = float(np.sum(np.abs(psi) ** 2) * ds)
    return {
        "p_diss_tot": np.sum(p_diss_ch, axis=0),
        "p_diss_ch": p_diss_ch,
        "rem_norm": rem,
        "setup_s": t_setup,
        "prop_s": t_prop,
        "total_s": t_setup + t_prop,
        "op_mem_kb": op_mem_bytes / 1024.0,
        "psi_mem_kb": psi_mem_bytes / 1024.0,
        "hess_info": hess_info,
    }


def run_m3_dense_prediag(p: Model3Params, s, ds, ks, psi_in_s, energies_ha, states, dt=18.0, n_steps=8400):
    """Exact dense pre-diagonalization of the same M=3 QVC Hamiltonian for direct memory & timing comparison."""
    t_setup0 = time.perf_counter()
    n_st = len(states)
    ns = len(s)
    v0, g, h, _ = p.v_rigid_and_derivs(s)
    idx_map, ops_q, ops_q2, ops_cross = build_m3_sparse_ops(states)

    kappa = g * p.z0[:, None]
    gamma_diag = np.array([0.5 * h[i, i] * (p.z0[i] ** 2) for i in range(3)])
    gamma_cross = {(a, b): h[a, b] * p.z0[a] * p.z0[b] for a in range(3) for b in range(a + 1, 3)}
    eps_diag = np.array(
        [(st[0] + 0.5) * p.w[0] + (st[1] + 0.5) * p.w[1] + (st[2] + 0.5) * p.w[2] for st in states],
        dtype=np.float64,
    )

    # Assemble W(s) of shape (ns, n_st, n_st) and pre-diagonalize
    W_s = np.zeros((ns, n_st, n_st), dtype=np.float64)
    eye = np.eye(n_st, dtype=np.float64)
    W_s += v0[:, None, None] * eye[None, :, :] + np.diag(eps_diag)[None, :, :]
    for m in range(3):
        W_s += kappa[m][:, None, None] * ops_q[m].toarray()[None, :, :]
        W_s += gamma_diag[m][:, None, None] * ops_q2[m].toarray()[None, :, :]
    for (a, b), op in ops_cross.items():
        W_s += gamma_cross[(a, b)][:, None, None] * op.toarray()[None, :, :]

    evals, evecs = np.linalg.eigh(W_s)
    cap_s = m1.build_cap(s, -5.5, 24.5, strength_left=0.015, strength_right=0.004)
    exp_diag = np.exp(-0.5j * evals * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    # Store U(s) (8 * ns * n_st^2 bytes, matching Sec. II.D memory model) and apply U exp(-i L dt/2) U^T
    op_mem_bytes = evecs.nbytes + exp_diag.nbytes
    del W_s
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p.m_mol)) * dt)
    t_setup = time.perf_counter() - t_setup0

    t_prop0 = time.perf_counter()
    psi = np.zeros((ns, n_st), dtype=np.complex128)
    psi[:, idx_map[(0, 0, 0)]] = psi_in_s
    psi_mem_bytes = psi.nbytes
    idx_f = int(np.argmin(np.abs(s - (-4.0))))
    e_tot = energies_ha + 0.5 * float(np.sum(p.w))
    n_e = len(energies_ha)
    psi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
    dpsi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)

    evecs_T = np.swapaxes(evecs, 1, 2).copy()
    for step in range(n_steps):
        t = step * dt
        phase_E = np.exp(1j * e_tot * t) * dt
        dpsi_f = np.fft.ifft(1j * ks[:, None] * np.fft.fft(psi, axis=0), axis=0)[idx_f, :]
        psi_f_E += np.outer(psi[idx_f, :], phase_E)
        dpsi_f_E += np.outer(dpsi_f, phase_E)

        # U * exp_diag * U^T * psi (batched over s via matmul)
        tmp = np.matmul(evecs_T, psi[:, :, None])[:, :, 0]
        tmp *= exp_diag
        psi = np.matmul(evecs, tmp[:, :, None])[:, :, 0]
        psi = np.fft.ifft(exp_ts[:, None] * np.fft.fft(psi, axis=0), axis=0)
        tmp = np.matmul(evecs_T, psi[:, :, None])[:, :, 0]
        tmp *= exp_diag
        psi = np.matmul(evecs, tmp[:, :, None])[:, :, 0]

    t_prop = time.perf_counter() - t_prop0
    j_in = m1.incoming_flux_norm(s, ds, psi_in_s, energies_ha, p.m_mol)
    p_diss_ch = (-1.0 / p.m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
    rem = float(np.sum(np.abs(psi) ** 2) * ds)
    return {
        "p_diss_tot": np.sum(p_diss_ch, axis=0),
        "rem_norm": rem,
        "setup_s": t_setup,
        "prop_s": t_prop,
        "total_s": t_setup + t_prop,
        "op_mem_kb": op_mem_bytes / 1024.0,
        "psi_mem_kb": psi_mem_bytes / 1024.0,
    }


def main():
    log_path = OUT_DIR / "model3_benchmark.log"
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
    t0_all = time.perf_counter()
    p3 = Model3Params()
    s, ds, ks = m1.make_s_grid(ns=256, s_min=-14.0, s_max=34.0)
    e_ev = np.linspace(0.015, 0.210, 196)
    e_ha = e_ev * m1.EV_TO_HA
    psi_in = m1.make_initial_wavepacket(s, s0=14.5, delta_s=0.46, e0_ev=0.075, m_mol=p3.m_mol, ks=ks)

    dt = 18.0
    n_steps = 6000  # 108,000 au = 2.61 ps (fast, clean convergence verified via Ref A vs Ref B)

    print("=" * 76)
    print("TASK 4: MODEL III (M = 3 PHONON MODES + 3x3 DUSCHINSKY) BENCHMARK")
    print("=" * 76)

    # 1. Self-converged large-basis reference (Ref A vs Ref B)
    st_refA = build_fock_basis_m3("hierarchical", (16, 8, 6), n_eff=16.0, weights=(1.0, 1.8, 2.5))
    st_refB = build_fock_basis_m3("hierarchical", (18, 9, 6), n_eff=18.0, weights=(1.0, 1.8, 2.5))
    print(f"[1] Running self-converged M=3 references: Ref A (N_st={len(st_refA)}) vs Ref B (N_st={len(st_refB)})...")
    r_refA = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, st_refA, dt=dt, n_steps=n_steps, order=6)
    r_refB = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, st_refB, dt=dt, n_steps=n_steps, order=6)
    ref_diff = r_refA["p_diss_tot"] - r_refB["p_diss_tot"]
    ref_rms = float(np.sqrt(np.mean(ref_diff**2)))
    ref_max = float(np.max(np.abs(ref_diff)))
    print(f"    Hessian 3x3 min eig ratio: before={r_refB['hess_info']['min_eig_before_ratio']:.4f}, after={r_refB['hess_info']['min_eig_after_ratio']:.4f}, clipped={r_refB['hess_info']['n_clipped']}")
    print(f"    Ref A vs Ref B self-convergence: RMS={ref_rms:.3e}, max={ref_max:.3e}, rem_norm(Ref B)={r_refB['rem_norm']:.3e}, t(Ref B)={r_refB['total_s']:.1f}s")
    p_ref = r_refB["p_diss_tot"]

    # 2. Lower-mode error floors (M=1 only and M=2 only)
    print("\n[2] Mode-truncation error floors (M=1 only, M=2 only)...")
    st_m1 = build_fock_basis_m3("direct", (14, 0, 0))
    st_m2 = build_fock_basis_m3("hierarchical", (14, 7, 0), n_eff=14.0, weights=(1.0, 1.8, 2.5))
    r_m1 = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, st_m1, dt=dt, n_steps=n_steps, order=5)
    r_m2 = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, st_m2, dt=dt, n_steps=n_steps, order=5)
    m1_rms = float(np.sqrt(np.mean((r_m1["p_diss_tot"] - p_ref) ** 2)))
    m2_rms = float(np.sqrt(np.mean((r_m2["p_diss_tot"] - p_ref) ** 2)))
    print(f"    M=1 only (N_st={len(st_m1):3d}): RMS={m1_rms:.3e}, max={np.max(np.abs(r_m1['p_diss_tot']-p_ref)):.3e}")
    print(f"    M=2 only (N_st={len(st_m2):3d}): RMS={m2_rms:.3e}, max={np.max(np.abs(r_m2['p_diss_tot']-p_ref)):.3e}")

    # 3. Direct-Product vs Uniform Simplex vs Hierarchical Fock sweeps
    direct_cfgs = [(4, 3, 2), (6, 4, 3), (8, 5, 3), (10, 5, 4)]
    simplex_cfgs = [5, 7, 9, 11]
    hier_cfgs = [(6, 3, 2, 6.0), (8, 4, 3, 8.0), (10, 5, 4, 10.0), (12, 6, 4, 12.0)]

    res_direct, res_simplex, res_hier = [], [], []
    mf_cache = {}
    p_hier_featured = None
    n_hier_featured = None

    print("\n[3] Direct-Product basis sweep (Matrix-Free Sparse Taylor, K=5)...")
    for cfg in direct_cfgs:
        sts = build_fock_basis_m3("direct", cfg)
        r = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, sts, dt=dt, n_steps=n_steps, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p_ref)))
        entry = {"cfg": f"{cfg[0]}x{cfg[1]}x{cfg[2]}", "n_st": len(sts), "rms": rms, "max": mx, "prop_s": r["prop_s"], "total_s": r["total_s"], "op_mem_kb": r["op_mem_kb"], "psi_mem_kb": r["psi_mem_kb"]}
        res_direct.append(entry)
        print(f"    Direct {entry['cfg']:>7s} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={r['prop_s']:.2f}s, op_mem={r['op_mem_kb']:.1f} KB")

    print("\n[4] Uniform Simplex Fock sweep (n1+n2+n3 <= N_max)...")
    for nmax in simplex_cfgs:
        sts = build_fock_basis_m3("simplex", (nmax, nmax, nmax), n_eff=nmax)
        r = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, sts, dt=dt, n_steps=n_steps, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p_ref)))
        entry = {"n_max": nmax, "n_st": len(sts), "rms": rms, "max": mx, "prop_s": r["prop_s"], "total_s": r["total_s"], "op_mem_kb": r["op_mem_kb"], "psi_mem_kb": r["psi_mem_kb"]}
        res_simplex.append(entry)
        if nmax == 9:
            mf_cache["Simplex N_max=9"] = (sts, r)
        print(f"    Simplex N_max={nmax:2d} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={r['prop_s']:.2f}s, op_mem={r['op_mem_kb']:.1f} KB")

    print("\n[5] Hierarchical Fock sweep (n1 + 1.8 n2 + 2.5 n3 <= N_eff)...")
    for n1m, n2m, n3m, neff in hier_cfgs:
        sts = build_fock_basis_m3("hierarchical", (n1m, n2m, n3m), n_eff=neff, weights=(1.0, 1.8, 2.5))
        r = run_m3_matrix_free(p3, s, ds, ks, psi_in, e_ha, sts, dt=dt, n_steps=n_steps, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p_ref)))
        entry = {"n_eff": neff, "n_st": len(sts), "rms": rms, "max": mx, "prop_s": r["prop_s"], "total_s": r["total_s"], "op_mem_kb": r["op_mem_kb"], "psi_mem_kb": r["psi_mem_kb"]}
        res_hier.append(entry)
        mf_cache[f"Hier N_eff={int(neff)}"] = (sts, r)
        print(f"    Hier N_eff={neff:4.1f} N_st={len(sts):3d}: RMS={rms:.3e}, max={mx:.3e}, t={r['prop_s']:.2f}s, op_mem={r['op_mem_kb']:.1f} KB")
        if neff == 12.0:
            p_hier_featured = r["p_diss_tot"]
            n_hier_featured = len(sts)

    # 4. Direct Measured Comparison: Dense Pre-Diagonalization vs Matrix-Free Sparse Taylor (reusing cached MF!)
    print("\n[6] Direct Measured Performance & Memory: Dense Pre-Diag vs Matrix-Free Sparse Taylor...")
    perf_cmp = []
    for label in ["Hier N_eff=6", "Hier N_eff=8", "Hier N_eff=10", "Hier N_eff=12", "Simplex N_max=9"]:
        sts, rmf = mf_cache[label]
        rpd = run_m3_dense_prediag(p3, s, ds, ks, psi_in, e_ha, sts, dt=dt, n_steps=n_steps)
        diff_alg = float(np.sqrt(np.mean((rmf["p_diss_tot"] - rpd["p_diss_tot"]) ** 2)))
        entry = {
            "label": label,
            "n_st": len(sts),
            "mf_vs_pd_rms": diff_alg,
            "mf_setup_s": rmf["setup_s"],
            "mf_prop_s": rmf["prop_s"],
            "mf_total_s": rmf["total_s"],
            "mf_op_mem_kb": rmf["op_mem_kb"],
            "pd_setup_s": rpd["setup_s"],
            "pd_prop_s": rpd["prop_s"],
            "pd_total_s": rpd["total_s"],
            "pd_op_mem_kb": rpd["op_mem_kb"],
            "mem_ratio_pd_over_mf": rpd["op_mem_kb"] / max(rmf["op_mem_kb"], 1e-9),
            "speedup_total_pd_over_mf": rpd["total_s"] / max(rmf["total_s"], 1e-9),
            "speedup_prop_pd_over_mf": rpd["prop_s"] / max(rmf["prop_s"], 1e-9),
        }
        perf_cmp.append(entry)
        print(
            f"    {label:15s} (N_st={len(sts):3d}): MF vs PD RMS={diff_alg:.2e} | "
            f"OpMem PD={rpd['op_mem_kb']/1024:.2f} MB vs MF={rmf['op_mem_kb']/1024:.3f} MB ({entry['mem_ratio_pd_over_mf']:.1f}x) | "
            f"Total PD={rpd['total_s']:.2f}s (setup {rpd['setup_s']:.2f}s) vs MF={rmf['total_s']:.2f}s ({entry['speedup_total_pd_over_mf']:.2f}x)"
        )

    out = {
        "model": {
            "hw_mev": p3.hw_mev.tolist(),
            "lam": p3.lam.tolist(),
            "dz_ang": p3.dz_ang.tolist(),
            "eta": p3.eta.tolist(),
            "c_mat": p3.c_mat.tolist(),
            "n_s": 256,
            "dt_au": dt,
            "n_steps": n_steps,
            "t_ps": n_steps * dt * m1.AU_TIME_TO_PS,
        },
        "reference": {
            "refA_n_st": len(st_refA),
            "refB_n_st": len(st_refB),
            "refA_vs_refB_rms": ref_rms,
            "refA_vs_refB_max": ref_max,
            "refB_rem_norm": r_refB["rem_norm"],
            "refB_time_s": r_refB["total_s"],
            "hess_info": r_refB["hess_info"],
        },
        "m1_only": {"n_st": len(st_m1), "rms": m1_rms, "max": float(np.max(np.abs(r_m1["p_diss_tot"] - p_ref))), "time_s": r_m1["prop_s"]},
        "m2_only": {"n_st": len(st_m2), "rms": m2_rms, "max": float(np.max(np.abs(r_m2["p_diss_tot"] - p_ref))), "time_s": r_m2["prop_s"]},
        "direct": res_direct,
        "simplex": res_simplex,
        "hierarchical": res_hier,
        "hier_featured_n_st": n_hier_featured,
        "perf_dense_vs_matrix_free": perf_cmp,
        "total_runtime_s": time.perf_counter() - t0_all,
    }
    with open(OUT_DIR / "model3_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(
        OUT_DIR / "model3_benchmark_curves.npz",
        energies_ev=e_ev,
        p_ref=p_ref,
        p_m1=r_m1["p_diss_tot"],
        p_m2=r_m2["p_diss_tot"],
        p_hier_featured=p_hier_featured,
    )
    print(f"\n[DONE] Saved Model III benchmark in {out['total_runtime_s']:.1f} s to {OUT_DIR}")


if __name__ == "__main__":
    main()
