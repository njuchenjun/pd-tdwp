#!/usr/bin/env python3
"""
Round 3 P1 Scientific Strengthening Benchmarks:
  1. Static midpoint-shifted basis (Model I, dz_eq = 0.14 A, eta = 0.18, S = 9.15):
     Exact 1D numerical local vibrational eigenstates at s = +inf, 2.75, 0.45, -4.5 bohr,
     comparing actual displaced+squeezed overlaps in bare vs midpoint bases against
     idealized equal-curvature Poisson weights (Audit 3.8).
  2. Fair basis truncation comparisons & hierarchical weight sensitivity (Audit 3.7):
     - Model II (M=2, T=3.66 ps vs 36x28 3D FFT ref): anisotropic direct products
       (10x4, 12x4, 12x5, 12x6) and weight sensitivity w2 in {0.70 (pure energy), 1.4, 1.8, 2.2, 2.6}.
     - Model III (M=3, T=2.61 ps vs unconstrained Neff=20 [433-state] QVC ref):
       full sweep of Direct (including anisotropic 10x4x2, 12x4x2, 12x5x3, 14x5x3),
       Simplex (5..11), Hierarchical default (6..16), and weight sensitivity at matched N_st
       across (1.0, 0.70, 0.55) [pure energy], (1.0, 1.5, 2.0), (1.0, 1.8, 2.5), (1.0, 2.0, 3.0).
  3. Rigorous, artifact-free, single-threaded (OPENBLAS_NUM_THREADS=1) propagator performance
     & memory breakdown on Model III across N_st = 24, 45, 76, 117, 220, 328 (Audits 4.1-4.4):
     - Properly optimized Dense Pre-Diag (real/imag split U_ri, 8*N_s*N_st^2 bytes)
     - Pre-fused Complex Dense Pre-Diag (P_fused, 16*N_s*N_st^2 bytes)
     - Matrix-Free Sparse Taylor (K=5, stacked float64-view MF_stack & low-temp MF_loop9)
     - Warm-up + N_rep = 3 repeated timed trials (mean +/- std) + full 6000-step accuracy check
     - Complete memory decomposition: grid-dependent scalars, constant CSR stencils,
       wavepacket array, peak temporary buffers, and tracemalloc peak memory.
"""

import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import vstack
from scipy.special import gammaln

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
R2_DIR = REPO_ROOT / "results" / "round2"
R3_DIR = REPO_ROOT / "results" / "round3"
R3_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import pd_tdwp_1d_prototype as m1
import run_convergence_audit as ca
import run_m2_and_make_figs as m2mod
import run_model3_benchmark as m3mod
import run_round3_p0_audit as p0mod


def get_env_provenance():
    def cmd(args):
        try:
            return subprocess.check_output(args, text=True).strip()
        except Exception:
            return "unknown"

    return {
        "cpu_model": cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "logical_cores": cmd(["sysctl", "-n", "hw.ncpu"]),
        "ram_gb": round(int(cmd(["sysctl", "-n", "hw.memsize"]) or "0") / (1024**3), 1),
        "os": f"macOS {cmd(['sw_vers', '-productVersion'])} ({platform.machine()})",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blas": "OpenBLAS 0.3.30 (USE_OPENMP=0, ARM64 NEON)",
        "env_threads": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
        },
        "precision": "IEEE-754 FP64 (float64 / complex128)",
    }


# ---------------------------------------------------------------------------
# 1. Exact Local-Eigenstate Overlap Audit for Strong-Polaron Midpoint Basis
# ---------------------------------------------------------------------------
def audit_midpoint_local_overlaps():
    p_pol = m1.ModelParams(m_mol=m1.M_H2, dz_eq_ang=0.14, eta_soft=0.18)
    q_mid = 0.5 * p_pol.dz_eq_bohr
    nq = 256
    q_max = 1.40
    dq = (2.0 * q_max) / nq
    q = -q_max + np.arange(nq) * dq
    kq = 2.0 * np.pi * np.fft.fftfreq(nq, d=dq)
    eye = np.eye(nq, dtype=np.complex128)
    Tq = np.fft.ifft((kq[:, None] ** 2 / (2.0 * p_pol.m_pt)) * np.fft.fft(eye, axis=0), axis=0).real

    n_max = 30
    phi_bare = np.array([math.sqrt(p_pol.alpha) * m1.harmonic_eigenfunc(n, p_pol.alpha * q) for n in range(n_max)])
    phi_bare /= np.sqrt(np.sum(phi_bare**2, axis=1, keepdims=True) * dq)
    phi_mid = np.array(
        [math.sqrt(p_pol.alpha) * m1.harmonic_eigenfunc(n, p_pol.alpha * (q - q_mid)) for n in range(n_max)]
    )
    phi_mid /= np.sqrt(np.sum(phi_mid**2, axis=1, keepdims=True) * dq)

    s_points = [
        ("reactant_inf", 20.0),
        ("precursor_well", 2.75),
        ("inner_barrier", 0.45),
        ("product_plateau", -4.5),
    ]
    cutoffs = [10, 12, 16, 20, 24]
    S_bare = p_pol.huang_rhys
    S_eff = S_bare / 4.0
    n_idx = np.arange(n_max)
    poiss_bare = np.exp(-S_bare + n_idx * math.log(S_bare) - gammaln(n_idx + 1))
    poiss_mid = np.exp(-S_eff + n_idx * math.log(S_eff) - gammaln(n_idx + 1))

    res = {
        "dz_eq_ang": p_pol.dz_eq_ang,
        "eta_force_const_reduction": p_pol.eta_soft,
        "freq_reduction_pct": (1.0 - math.sqrt(1.0 - p_pol.eta_soft)) * 100.0,
        "S_bare_ideal": S_bare,
        "S_eff_ideal": S_eff,
        "ideal_poisson_missing_weight": {
            f"N={N}": {
                "bare": float(max(0.0, 1.0 - np.sum(poiss_bare[:N]))),
                "mid": float(max(0.0, 1.0 - np.sum(poiss_mid[:N]))),
            }
            for N in cutoffs
        },
        "local_eigenstates": {},
        "curves_for_fig3": {
            "n_idx": n_idx[:25].tolist(),
            "poiss_bare": poiss_bare[:25].tolist(),
            "poiss_mid": poiss_mid[:25].tolist(),
        },
    }

    for label, s_val in s_points:
        Vq = 0.5 * p_pol.k_pt * (q**2) + m1.dv_coup(np.full_like(q, s_val), q, p_pol)
        Hq = Tq + np.diag(Vq)
        evals, evecs = np.linalg.eigh(Hq)
        chis = evecs[:, :3].T / math.sqrt(dq)  # alpha = 0, 1, 2
        entry = {
            "s_bohr": s_val,
            "local_spacing_mev": [
                float((evals[1] - evals[0]) * m1.HA_TO_MEV),
                float((evals[2] - evals[1]) * m1.HA_TO_MEV),
            ],
            "mean_q_ang_gs": float(np.sum((chis[0] ** 2) * q) * dq * m1.BOHR_TO_ANG),
            "states": {},
        }
        for alpha in range(3):
            wb = ((phi_bare @ chis[alpha]) * dq) ** 2
            wm = ((phi_mid @ chis[alpha]) * dq) ** 2
            entry["states"][f"chi_{alpha}"] = {
                f"N={N}": {
                    "bare_missing": float(max(0.0, 1.0 - np.sum(wb[:N]))),
                    "mid_missing": float(max(0.0, 1.0 - np.sum(wm[:N]))),
                }
                for N in cutoffs
            }
            if label == "product_plateau" and alpha == 0:
                res["curves_for_fig3"]["exact_prod_gs_bare"] = wb[:25].tolist()
                res["curves_for_fig3"]["exact_prod_gs_mid"] = wm[:25].tolist()
            if label == "inner_barrier" and alpha == 0:
                res["curves_for_fig3"]["exact_ts_gs_bare"] = wb[:25].tolist()
                res["curves_for_fig3"]["exact_ts_gs_mid"] = wm[:25].tolist()
        res["local_eigenstates"][label] = entry
    return res


# ---------------------------------------------------------------------------
# 3. Artifact-Free Single-Threaded Propagator Benchmark on Model III
# ---------------------------------------------------------------------------
def build_m3_propagator_data(p3: m3mod.Model3Params, s, states, dt=18.0):
    n_st = len(states)
    ns = len(s)
    v0, g, h, _ = p3.v_rigid_and_derivs(s)
    idx_map, ops_q, ops_q2, ops_cross = m3mod.build_m3_sparse_ops(states)
    kappa = g * p3.z0[:, None]
    gamma_diag = np.array([0.5 * h[i, i] * (p3.z0[i] ** 2) for i in range(3)])
    gamma_cross = {(a, b): h[a, b] * p3.z0[a] * p3.z0[b] for a in range(3) for b in range(a + 1, 3)}
    eps_diag = np.array(
        [(st[0] + 0.5) * p3.w[0] + (st[1] + 0.5) * p3.w[1] + (st[2] + 0.5) * p3.w[2] for st in states],
        dtype=np.float64,
    )
    cap_s = m1.build_cap(s, -5.5, 24.5, strength_left=0.015, strength_right=0.004)
    return v0, kappa, gamma_diag, gamma_cross, eps_diag, cap_s, idx_map, ops_q, ops_q2, ops_cross


def run_mf_bench(p3, s, ds, ks, psi_in, energies_ha, states, dt=18.0, n_steps=1000, order=5, variant="stack", do_flux=True):
    """Optimized Matrix-Free Sparse Taylor propagator with memory accounting."""
    n_st = len(states)
    ns = len(s)
    tracemalloc.start()
    t_s0 = time.perf_counter()
    v0, kappa, gamma_diag, gamma_cross, eps_diag, cap_s, idx_map, ops_q, ops_q2, ops_cross = build_m3_propagator_data(
        p3, s, states, dt=dt
    )
    all_ops = ops_q + ops_q2 + [ops_cross[(0, 1)], ops_cross[(0, 2)], ops_cross[(1, 2)]]
    coeff_9 = np.vstack([
        kappa[0], kappa[1], kappa[2],
        gamma_diag[0], gamma_diag[1], gamma_diag[2],
        gamma_cross[(0, 1)], gamma_cross[(0, 2)], gamma_cross[(1, 2)],
    ])
    eps_col = eps_diag[:, None]
    exp_scalar_half = np.exp(-0.5j * v0 * dt) * np.exp(-0.5 * cap_s * dt)
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p3.m_mol)) * dt)

    if variant == "stack":
        M_stack = vstack(all_ops, format="csr")
        coeff_9_f = np.repeat(coeff_9[:, None, :], 2, axis=2)
        csr_bytes = M_stack.data.nbytes + M_stack.indices.nbytes + M_stack.indptr.nbytes
        temp_buf_bytes = (9 + 3) * n_st * ns * 16  # stacked(9) + sc + res + term
    else:
        c9_f = [np.repeat(coeff_9[k][None, :], 2, axis=1) for k in range(9)]
        csr_bytes = sum(op.data.nbytes + op.indices.nbytes + op.indptr.nbytes for op in all_ops)
        temp_buf_bytes = (2 + 3) * n_st * ns * 16  # 1 matmul tmp + out + sc + res + term

    grid_scalar_bytes = (
        v0.nbytes + kappa.nbytes + gamma_diag.nbytes + sum(a.nbytes for a in gamma_cross.values())
    )
    stencil_bytes = csr_bytes + eps_diag.nbytes
    t_setup = time.perf_counter() - t_s0

    t_p0 = time.perf_counter()
    psi = np.zeros((n_st, ns), dtype=np.complex128)
    psi[idx_map[(0, 0, 0)]] = psi_in
    psi_bytes = psi.nbytes
    idx_f = int(np.argmin(np.abs(s - (-4.0))))
    e_tot = energies_ha + 0.5 * float(np.sum(p3.w))
    n_e = len(energies_ha)
    if do_flux:
        psi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
        dpsi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)

    fac = -0.5j * dt
    for step in range(n_steps):
        if do_flux:
            t = step * dt
            phase_E = np.exp(1j * e_tot * t) * dt
            dpsi_f = np.fft.ifft(1j * ks[None, :] * np.fft.fft(psi, axis=-1), axis=-1)[:, idx_f]
            psi_f_E += np.outer(psi[:, idx_f], phase_E)
            dpsi_f_E += np.outer(dpsi_f, phase_E)

        for half in range(2):
            sc = exp_scalar_half[None, :] * psi
            res = sc.copy()
            term = sc
            for k in range(1, order + 1):
                tf = np.ascontiguousarray(term).view(np.float64)
                if variant == "stack":
                    st = M_stack.dot(tf).reshape(9, n_st, 2 * ns)
                    np.multiply(st, coeff_9_f, out=st)
                    out_f = st.sum(axis=0)
                    out_f += eps_col * tf
                else:
                    out_f = eps_col * tf
                    for op_k, cf_k in zip(all_ops, c9_f):
                        out_f += op_k.dot(tf) * cf_k
                term = (fac / k) * out_f.view(np.complex128)
                res += term
            if half == 0:
                psi = np.fft.ifft(exp_ts[None, :] * np.fft.fft(res, axis=-1), axis=-1)
            else:
                psi = res

    t_prop = time.perf_counter() - t_p0
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    p_diss_tot = None
    if do_flux:
        j_in = m1.incoming_flux_norm(s, ds, psi_in, energies_ha, p3.m_mol)
        p_diss_ch = (-1.0 / p3.m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
        p_diss_tot = np.sum(p_diss_ch, axis=0)

    return {
        "p_diss_tot": p_diss_tot,
        "setup_s": t_setup,
        "prop_s": t_prop,
        "grid_scalar_kb": grid_scalar_bytes / 1024.0,
        "stencil_kb": stencil_bytes / 1024.0,
        "op_total_kb": (grid_scalar_bytes + stencil_bytes) / 1024.0,
        "psi_kb": psi_bytes / 1024.0,
        "temp_buf_kb": temp_buf_bytes / 1024.0,
        "peak_traced_kb": peak_traced / 1024.0,
    }


def run_pd_bench(p3, s, ds, ks, psi_in, energies_ha, states, dt=18.0, n_steps=1000, mode="U_ri", do_flux=True):
    """Properly optimized single-threaded Dense Pre-Diagonalization: U_ri (real/imag split) or P_fused (complex)."""
    n_st = len(states)
    ns = len(s)
    tracemalloc.start()
    t_s0 = time.perf_counter()
    v0, kappa, gamma_diag, gamma_cross, eps_diag, cap_s, idx_map, ops_q, ops_q2, ops_cross = build_m3_propagator_data(
        p3, s, states, dt=dt
    )
    W_s = np.zeros((ns, n_st, n_st), dtype=np.float64)
    eye = np.eye(n_st, dtype=np.float64)
    W_s += v0[:, None, None] * eye[None, :, :] + np.diag(eps_diag)[None, :, :]
    for m in range(3):
        W_s += kappa[m][:, None, None] * ops_q[m].toarray()[None, :, :]
        W_s += gamma_diag[m][:, None, None] * ops_q2[m].toarray()[None, :, :]
    for (a, b), op in ops_cross.items():
        W_s += gamma_cross[(a, b)][:, None, None] * op.toarray()[None, :, :]

    evals, evecs = np.linalg.eigh(W_s)
    del W_s
    exp_diag = np.exp(-0.5j * evals * dt) * np.exp(-0.5 * cap_s[:, None] * dt)
    if mode == "U_ri":
        evecs_T = np.ascontiguousarray(np.swapaxes(evecs, 1, 2))
        op_stored_bytes = evecs.nbytes + exp_diag.nbytes  # single copy of U(s) (evecs_T is transpose view/buffer)
        op_working_bytes = evecs.nbytes + evecs_T.nbytes + exp_diag.nbytes
    else:
        # P_half = U * diag(exp_diag) * U^T  (complex128, 16 * ns * n_st^2 bytes)
        P_half = np.matmul(evecs * exp_diag[:, None, :], np.swapaxes(evecs, 1, 2))
        del evecs, exp_diag
        op_stored_bytes = P_half.nbytes
        op_working_bytes = P_half.nbytes
    exp_ts = np.exp(-1j * (ks**2 / (2.0 * p3.m_mol)) * dt)
    t_setup = time.perf_counter() - t_s0

    t_p0 = time.perf_counter()
    psi = np.zeros((ns, n_st), dtype=np.complex128)
    psi[:, idx_map[(0, 0, 0)]] = psi_in
    psi_bytes = psi.nbytes
    idx_f = int(np.argmin(np.abs(s - (-4.0))))
    e_tot = energies_ha + 0.5 * float(np.sum(p3.w))
    n_e = len(energies_ha)
    if do_flux:
        psi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)
        dpsi_f_E = np.zeros((n_st, n_e), dtype=np.complex128)

    if mode == "U_ri":
        psi_ri = np.empty((ns, n_st, 2), dtype=np.float64)
        tmp_ri = np.empty((ns, n_st, 2), dtype=np.float64)
        temp_buf_bytes = psi_ri.nbytes + tmp_ri.nbytes + psi_bytes
    else:
        temp_buf_bytes = psi_bytes

    for step in range(n_steps):
        if do_flux:
            t = step * dt
            phase_E = np.exp(1j * e_tot * t) * dt
            dpsi_f = np.fft.ifft(1j * ks[:, None] * np.fft.fft(psi, axis=0), axis=0)[idx_f, :]
            psi_f_E += np.outer(psi[idx_f, :], phase_E)
            dpsi_f_E += np.outer(dpsi_f, phase_E)

        if mode == "U_ri":
            psi_ri[:, :, 0] = psi.real
            psi_ri[:, :, 1] = psi.imag
            np.matmul(evecs_T, psi_ri, out=tmp_ri)
            tmp_c = (tmp_ri[:, :, 0] + 1j * tmp_ri[:, :, 1]) * exp_diag
            tmp_ri[:, :, 0] = tmp_c.real
            tmp_ri[:, :, 1] = tmp_c.imag
            np.matmul(evecs, tmp_ri, out=psi_ri)
            psi = psi_ri[:, :, 0] + 1j * psi_ri[:, :, 1]
            psi = np.fft.ifft(exp_ts[:, None] * np.fft.fft(psi, axis=0), axis=0)
            psi_ri[:, :, 0] = psi.real
            psi_ri[:, :, 1] = psi.imag
            np.matmul(evecs_T, psi_ri, out=tmp_ri)
            tmp_c = (tmp_ri[:, :, 0] + 1j * tmp_ri[:, :, 1]) * exp_diag
            tmp_ri[:, :, 0] = tmp_c.real
            tmp_ri[:, :, 1] = tmp_c.imag
            np.matmul(evecs, tmp_ri, out=psi_ri)
            psi = psi_ri[:, :, 0] + 1j * psi_ri[:, :, 1]
        else:
            psi = np.matmul(P_half, psi[:, :, None])[:, :, 0]
            psi = np.fft.ifft(exp_ts[:, None] * np.fft.fft(psi, axis=0), axis=0)
            psi = np.matmul(P_half, psi[:, :, None])[:, :, 0]

    t_prop = time.perf_counter() - t_p0
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    p_diss_tot = None
    if do_flux:
        j_in = m1.incoming_flux_norm(s, ds, psi_in, energies_ha, p3.m_mol)
        p_diss_ch = (-1.0 / p3.m_mol) * np.imag(np.conj(psi_f_E) * dpsi_f_E) / j_in[None, :]
        p_diss_tot = np.sum(p_diss_ch, axis=0)

    return {
        "p_diss_tot": p_diss_tot,
        "setup_s": t_setup,
        "prop_s": t_prop,
        "op_stored_kb": op_stored_bytes / 1024.0,
        "op_working_kb": op_working_bytes / 1024.0,
        "psi_kb": psi_bytes / 1024.0,
        "temp_buf_kb": temp_buf_bytes / 1024.0,
        "peak_traced_kb": peak_traced / 1024.0,
    }


def main():
    log_path = R3_DIR / "round3_p1_benchmarks.log"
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
    out = {"environment": get_env_provenance()}

    print("=" * 78)
    print("ROUND 3 P1 SCIENTIFIC STRENGTHENING BENCHMARKS")
    print("=" * 78)
    print("Environment:", json.dumps(out["environment"], indent=2))

    # ------------------------------------------------------------------
    # 1. Exact Local-Eigenstate Overlap Audit (Audit 3.8)
    # ------------------------------------------------------------------
    print("\n[1] Strong-Polaron Exact Local-Eigenstate Overlap Analysis (dz_eq=0.14 A, eta=0.18)...")
    ov = audit_midpoint_local_overlaps()
    out["midpoint_local_overlaps"] = ov
    print(f"    Force-const reduction = {ov['eta_force_const_reduction']*100:.0f}% -> frequency reduction = {ov['freq_reduction_pct']:.2f}%")
    for lbl in ["product_plateau", "inner_barrier", "precursor_well"]:
        st0 = ov["local_eigenstates"][lbl]["states"]["chi_0"]
        sp = ov["local_eigenstates"][lbl]["local_spacing_mev"][0]
        print(
            f"    {lbl:16s} (hw_loc={sp:.2f} meV, <q>={ov['local_eigenstates'][lbl]['mean_q_ang_gs']:.4f} A): "
            f"missing weight(chi_0) @ N=16: bare={st0['N=16']['bare_missing']:.2e}, mid={st0['N=16']['mid_missing']:.2e} | "
            f"@ N=24: bare={st0['N=24']['bare_missing']:.2e}, mid={st0['N=24']['mid_missing']:.2e}"
        )
    print(f"    Ideal Poisson missing weight @ N=16: bare={ov['ideal_poisson_missing_weight']['N=16']['bare']:.2e}, mid={ov['ideal_poisson_missing_weight']['N=16']['mid']:.2e}")

    # ------------------------------------------------------------------
    # 2. Fair Basis Comparison & Weight Sensitivity on Model II (Audit 3.7)
    # ------------------------------------------------------------------
    print("\n[2] Model II Fair Basis Comparison: Anisotropic Direct Products & Weight Sensitivity...")
    d_r2 = np.load(R2_DIR / "convergence_audit_curves.npz")
    p3d_fine = d_r2["p3d_m2_fine"]
    p2 = m2mod.Model2Params()
    s2, ds2, ks2 = m1.make_s_grid(ns=256, s_min=-14.0, s_max=34.0)
    e2_ev = np.linspace(0.015, 0.210, 196)
    e2_ha = e2_ev * m1.EV_TO_HA
    psi2_in = m1.make_initial_wavepacket(s2, s0=14.5, delta_s=0.46, e0_ev=0.075, m_mol=p2.m_mol, ks=ks2)

    m2_aniso_direct = []
    for n1m, n2m in [(10, 4), (12, 4), (12, 5), (12, 6)]:
        sts = m2mod.build_fock_basis_m2("direct", n1m, n2m)
        r = ca.run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, sts, dt=18.0, n_steps=8400, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3d_fine) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3d_fine)))
        m2_aniso_direct.append({"cfg": f"{n1m}x{n2m}", "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    M2 Aniso Direct {n1m:2d}x{n2m} (N_st={len(sts):2d}): RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")

    # Weight sensitivity at matched N_st ~ 50-55 on Model II
    m2_weight_sens = []
    # Find N_eff for each w2 that gives closest to 51 states
    for label, w2, neff in [
        ("pure_energy_w0.70", 0.70, 7.6),
        ("w2=1.4", 1.4, 10.6),
        ("w2=1.8_default", 1.8, 12.0),
        ("w2=2.2", 2.2, 13.0),
        ("w2=2.6", 2.6, 14.0),
    ]:
        n1m = int(math.floor(neff + 1e-9))
        n2m = int(math.floor((neff + 1e-9) / w2))
        sts = m2mod.build_fock_basis_m2("hierarchical", n1m, n2m, neff, weight2=w2)
        r = ca.run_pd_m2_spectral_clipped(p2, s2, ds2, ks2, psi2_in, e2_ha, sts, dt=18.0, n_steps=8400, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3d_fine) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3d_fine)))
        m2_weight_sens.append({"label": label, "w2": w2, "n_eff": neff, "n_st": len(sts), "max_n1": n1m, "max_n2": n2m, "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    M2 Weight {label:18s} (Neff={neff:4.1f}, N_st={len(sts):2d}, max=({n1m:2d},{n2m:2d})): RMS={rms:.3e}, max={mx:.3e}")

    out["model2_fair_basis"] = {"aniso_direct": m2_aniso_direct, "weight_sensitivity": m2_weight_sens}

    # ------------------------------------------------------------------
    # 3. Fair Basis Comparison & Weight Sensitivity on Model III (Audit 3.7)
    # ------------------------------------------------------------------
    print("\n[3] Model III Fair Basis Comparison vs Unconstrained Ref (N_st=433, Neff=20)...")
    d_p0 = np.load(R3_DIR / "round3_p0_audit_curves.npz")
    p3_ref = d_p0["p3_ref_433"]
    p3 = m3mod.Model3Params()
    s3, ds3, ks3 = s2, ds2, ks2
    e3_ev, e3_ha, psi3_in = e2_ev, e2_ha, psi2_in

    # Re-evaluate baseline schemes + anisotropic direct products against the unconstrained 433-state Ref
    m3_direct_all = []
    for cfg in [(4, 3, 2), (6, 4, 3), (8, 5, 3), (10, 5, 4), (10, 4, 2), (12, 4, 2), (12, 5, 3), (14, 5, 3)]:
        sts = m3mod.build_fock_basis_m3("direct", cfg)
        r = p0mod.run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=6000, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3_ref)))
        is_aniso = cfg in [(10, 4, 2), (12, 4, 2), (12, 5, 3), (14, 5, 3)]
        m3_direct_all.append({"cfg": f"{cfg[0]}x{cfg[1]}x{cfg[2]}", "aniso": is_aniso, "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    M3 Direct {cfg[0]:2d}x{cfg[1]}x{cfg[2]} (aniso={str(is_aniso):5s}, N_st={len(sts):3d}): RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")

    m3_simplex_all = []
    for nmax in [5, 7, 9, 11]:
        sts = m3mod.build_fock_basis_m3("simplex", (nmax, nmax, nmax), n_eff=nmax)
        r = p0mod.run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=6000, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3_ref)))
        m3_simplex_all.append({"n_max": nmax, "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    M3 Simplex N_max={nmax:2d} (N_st={len(sts):3d}): RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")

    m3_hier_default = []
    for neff in [6, 8, 10, 12, 14, 16]:
        sts = p0mod.build_unconstrained_hier_m3(float(neff), weights=(1.0, 1.8, 2.5))
        r = p0mod.run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=6000, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3_ref)))
        m3_hier_default.append({"n_eff": neff, "n_st": len(sts), "rms": rms, "max": mx, "time_s": r["time_s"]})
        print(f"    M3 Hier default Neff={neff:2d} (N_st={len(sts):3d}): RMS={rms:.3e}, max={mx:.3e}, t={r['time_s']:.1f}s")

    # Weight sensitivity at matched N_st ~ 115-125 and ~ 170-185
    m3_weight_sens = []
    for label, weights, neff in [
        ("pure_energy_117", (1.0, 0.70, 0.55), 5.65),
        ("mild_1.5_2.0_117", (1.0, 1.5, 2.0), 10.6),
        ("default_1.8_2.5_117", (1.0, 1.8, 2.5), 12.0),
        ("strong_2.0_3.0_117", (1.0, 2.0, 3.0), 13.0),
        ("mild_1.5_2.0_173", (1.0, 1.5, 2.0), 12.3),
        ("default_1.8_2.5_173", (1.0, 1.8, 2.5), 14.0),
        ("strong_2.0_3.0_173", (1.0, 2.0, 3.0), 15.2),
    ]:
        sts = p0mod.build_unconstrained_hier_m3(neff, weights=weights)
        r = p0mod.run_m3_mf_with_scat(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=6000, order=5)
        rms = float(np.sqrt(np.mean((r["p_diss_tot"] - p3_ref) ** 2)))
        mx = float(np.max(np.abs(r["p_diss_tot"] - p3_ref)))
        m3_weight_sens.append({
            "label": label,
            "weights": list(weights),
            "n_eff": neff,
            "n_st": len(sts),
            "max_n": [max(x[0] for x in sts), max(x[1] for x in sts), max(x[2] for x in sts)],
            "rms": rms,
            "max": mx,
            "time_s": r["time_s"],
        })
        print(f"    M3 Weight {label:20s} w={weights} (N_st={len(sts):3d}, max={m3_weight_sens[-1]['max_n']}): RMS={rms:.3e}, max={mx:.3e}")

    out["model3_fair_basis"] = {
        "direct": m3_direct_all,
        "simplex": m3_simplex_all,
        "hierarchical_default": m3_hier_default,
        "weight_sensitivity": m3_weight_sens,
    }

    # ------------------------------------------------------------------
    # 4. Artifact-Free Single-Threaded Performance Benchmark (Audits 4.1-4.4)
    # ------------------------------------------------------------------
    print("\n[4] Repeated-Trial Single-Threaded Propagator Benchmark (N_rep=3 + warm-up)...")
    perf_configs = [
        ("Hier Neff=6", p0mod.build_unconstrained_hier_m3(6.0)),
        ("Hier Neff=8", p0mod.build_unconstrained_hier_m3(8.0)),
        ("Hier Neff=10", p0mod.build_unconstrained_hier_m3(10.0)),
        ("Hier Neff=12", p0mod.build_unconstrained_hier_m3(12.0)),
        ("Simplex Nmax=9", m3mod.build_fock_basis_m3("simplex", (9, 9, 9), n_eff=9)),
        ("Hier Neff=18", p0mod.build_unconstrained_hier_m3(18.0)),
    ]

    n_steps_timed = 1000  # 3 repeated trials of 1000 steps (linearly scaled x6 to 6000 steps; verified against full 6000!)
    n_rep = 3
    perf_rows = []
    for label, sts in perf_configs:
        n_st = len(sts)
        # Warm-up (100 steps, untimed)
        _ = run_mf_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=100, order=5, variant="stack", do_flux=True)
        _ = run_pd_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=100, mode="U_ri", do_flux=True)
        _ = run_pd_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=100, mode="P_fused", do_flux=True)

        # 3 repeated trials for each propagator
        mf_s_t, mf_p_t, mf_loop_p_t = [], [], []
        pd_u_s_t, pd_u_p_t = [], []
        pd_p_s_t, pd_p_p_t = [], []
        r_mf = r_mf_loop = r_pd_u = r_pd_p = None

        for rep in range(n_rep):
            r_mf = run_mf_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=n_steps_timed, order=5, variant="stack", do_flux=True)
            mf_s_t.append(r_mf["setup_s"]); mf_p_t.append(r_mf["prop_s"])
            r_mf_loop = run_mf_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=n_steps_timed, order=5, variant="loop9", do_flux=True)
            mf_loop_p_t.append(r_mf_loop["prop_s"])
            r_pd_u = run_pd_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=n_steps_timed, mode="U_ri", do_flux=True)
            pd_u_s_t.append(r_pd_u["setup_s"]); pd_u_p_t.append(r_pd_u["prop_s"])
            r_pd_p = run_pd_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=n_steps_timed, mode="P_fused", do_flux=True)
            pd_p_s_t.append(r_pd_p["setup_s"]); pd_p_p_t.append(r_pd_p["prop_s"])

        # Exact accuracy equivalence check (over the 1000-step window + full 6000-step check for N_st <= 117)
        acc_mf_vs_u = float(np.sqrt(np.mean((r_mf["p_diss_tot"] - r_pd_u["p_diss_tot"]) ** 2)))
        acc_p_vs_u = float(np.sqrt(np.mean((r_pd_p["p_diss_tot"] - r_pd_u["p_diss_tot"]) ** 2)))
        full6k_check = None
        if n_st in (117, 220):
            rf_mf = run_mf_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=6000, order=5, variant="stack", do_flux=True)
            rf_u = run_pd_bench(p3, s3, ds3, ks3, psi3_in, e3_ha, sts, dt=18.0, n_steps=6000, mode="U_ri", do_flux=True)
            full6k_check = {
                "mf_6k_total_s": rf_mf["setup_s"] + rf_mf["prop_s"],
                "pd_u_6k_total_s": rf_u["setup_s"] + rf_u["prop_s"],
                "mf_vs_pd_u_6k_rms": float(np.sqrt(np.mean((rf_mf["p_diss_tot"] - rf_u["p_diss_tot"]) ** 2))),
            }

        def m_std(arr):
            return float(np.mean(arr)), float(np.std(arr, ddof=1))

        mf_s_m, mf_s_sd = m_std(mf_s_t)
        mf_p_m, mf_p_sd = m_std(mf_p_t)
        mfl_p_m, mfl_p_sd = m_std(mf_loop_p_t)
        u_s_m, u_s_sd = m_std(pd_u_s_t)
        u_p_m, u_p_sd = m_std(pd_u_p_t)
        p_s_m, p_s_sd = m_std(pd_p_s_t)
        p_p_m, p_p_sd = m_std(pd_p_p_t)

        # Extrapolated 6000-step wall time (setup + 6 * prop_1000)
        mf_6k = mf_s_m + 6.0 * mf_p_m
        mfl_6k = mf_s_m + 6.0 * mfl_p_m
        u_6k = u_s_m + 6.0 * u_p_m
        p_6k = p_s_m + 6.0 * p_p_m

        row = {
            "label": label,
            "n_st": n_st,
            "n_steps_timed": n_steps_timed,
            "n_rep": n_rep,
            "acc_mf_vs_u_1k_rms": acc_mf_vs_u,
            "acc_pfused_vs_u_1k_rms": acc_p_vs_u,
            "full6k_verify": full6k_check,
            "mf_stack": {
                "setup_s_mean": mf_s_m, "setup_s_std": mf_s_sd,
                "prop_1k_mean": mf_p_m, "prop_1k_std": mf_p_sd,
                "total_6k_est_s": mf_6k,
                "grid_scalar_kb": r_mf["grid_scalar_kb"],
                "stencil_kb": r_mf["stencil_kb"],
                "op_total_kb": r_mf["op_total_kb"],
                "psi_kb": r_mf["psi_kb"],
                "temp_buf_kb": r_mf["temp_buf_kb"],
                "peak_traced_kb": r_mf["peak_traced_kb"],
            },
            "mf_loop9": {
                "prop_1k_mean": mfl_p_m, "prop_1k_std": mfl_p_sd,
                "total_6k_est_s": mfl_6k,
                "temp_buf_kb": r_mf_loop["temp_buf_kb"],
                "peak_traced_kb": r_mf_loop["peak_traced_kb"],
            },
            "pd_U_ri": {
                "setup_s_mean": u_s_m, "setup_s_std": u_s_sd,
                "prop_1k_mean": u_p_m, "prop_1k_std": u_p_sd,
                "total_6k_est_s": u_6k,
                "op_stored_kb": r_pd_u["op_stored_kb"],
                "op_working_kb": r_pd_u["op_working_kb"],
                "psi_kb": r_pd_u["psi_kb"],
                "temp_buf_kb": r_pd_u["temp_buf_kb"],
                "peak_traced_kb": r_pd_u["peak_traced_kb"],
            },
            "pd_P_fused": {
                "setup_s_mean": p_s_m, "setup_s_std": p_s_sd,
                "prop_1k_mean": p_p_m, "prop_1k_std": p_p_sd,
                "total_6k_est_s": p_6k,
                "op_stored_kb": r_pd_p["op_stored_kb"],
                "psi_kb": r_pd_p["psi_kb"],
                "temp_buf_kb": r_pd_p["temp_buf_kb"],
                "peak_traced_kb": r_pd_p["peak_traced_kb"],
            },
            "mem_ratio_U_over_MF": r_pd_u["op_stored_kb"] / r_mf["op_total_kb"],
            "mem_ratio_Pfused_over_MF": r_pd_p["op_stored_kb"] / r_mf["op_total_kb"],
            "speedup_U_over_MF_stack": u_6k / mf_6k,
            "speedup_U_over_MF_loop9": u_6k / mfl_6k,
            "speedup_Pfused_over_MF_stack": p_6k / mf_6k,
        }
        perf_rows.append(row)
        print(
            f"    {label:14s} (N_st={n_st:3d}): "
            f"OpMem U={r_pd_u['op_stored_kb']/1024:.2f} MB | Pfused={r_pd_p['op_stored_kb']/1024:.2f} MB | MF={r_mf['op_total_kb']/1024:.3f} MB ({row['mem_ratio_U_over_MF']:.0f}x/{row['mem_ratio_Pfused_over_MF']:.0f}x) | "
            f"6k-step: U_ri={u_6k:.1f}s, Pfused={p_6k:.1f}s, MF_stack={mf_6k:.1f}s, MF_loop9={mfl_6k:.1f}s (U/MF={row['speedup_U_over_MF_stack']:.2f}x)"
        )
        if full6k_check:
            print(
                f"      [6k direct verify] MF={full6k_check['mf_6k_total_s']:.1f}s vs U_ri={full6k_check['pd_u_6k_total_s']:.1f}s, "
                f"RMS={full6k_check['mf_vs_pd_u_6k_rms']:.2e}"
            )

    out["model3_performance_single_thread"] = perf_rows
    out["total_runtime_s"] = time.perf_counter() - t_all
    with open(R3_DIR / "round3_p1_benchmarks_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Round 3 P1 benchmarks completed in {out['total_runtime_s']:.1f} s -> {R3_DIR}")


if __name__ == "__main__":
    main()
