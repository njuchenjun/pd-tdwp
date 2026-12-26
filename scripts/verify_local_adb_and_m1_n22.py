#!/usr/bin/env python3
"""
Fast precision check (~30 s) fixing the 1-line broadcast bug in exact_q_grid_eigenstates()
and verifying Model I N_st=22 convergence & exact local-adiabatic channel consistency
against the 2D FFT grid reference at T = 6.53 ps (18,000 steps).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "round2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
import pd_tdwp_1d_prototype as m1
import run_convergence_audit as ca


def exact_q_grid_eigenstates_fixed(p: m1.ModelParams, s_val: float, q: np.ndarray, dq: float, n_proj: int):
    nq = len(q)
    kq = 2.0 * np.pi * np.fft.fftfreq(nq, d=dq)
    eye = np.eye(nq, dtype=np.complex128)
    Tq = np.fft.ifft((kq[:, None] ** 2 / (2.0 * p.m_pt)) * np.fft.fft(eye, axis=0), axis=0).real
    # FIX: pass scalar s_val so dv_coup returns shape (nq,) directly!
    Vq = 0.5 * p.k_pt * (q**2) + m1.dv_coup(np.full_like(q, s_val), q, p)
    Hq = Tq + np.diag(Vq)
    evals, evecs = np.linalg.eigh(Hq)
    phis = evecs[:, :n_proj].T / math.sqrt(dq)
    return evals[:n_proj], phis


# Monkey-patch fixed function into ca
ca.exact_q_grid_eigenstates = exact_q_grid_eigenstates_fixed


def main():
    p_mod = m1.ModelParams(m_mol=m1.M_H2, dz_eq_ang=0.06, eta_soft=0.18)
    s, ds, ks = m1.make_s_grid(ns=512, s_min=-16.0, s_max=40.0)
    energies_ev = np.linspace(0.010, 0.220, 211)
    energies_ha = energies_ev * m1.EV_TO_HA
    psi_in = m1.make_initial_wavepacket(s, s0=15.0, delta_s=0.46, e0_ev=0.075, m_mol=m1.M_H2, ks=ks)

    r2d = ca.run_exact_2d_general(p_mod, s, ds, ks, psi_in, energies_ha, n_proj=24, dt=15.0, n_steps=18000, nq=128, q_max_bohr=1.05)
    r18 = ca.run_pd_gh_general(p_mod, s, ds, ks, psi_in, energies_ha, n_st=18, dt=15.0, n_steps=18000)
    r22 = ca.run_pd_gh_general(p_mod, s, ds, ks, psi_in, energies_ha, n_st=22, dt=15.0, n_steps=18000)
    r24 = ca.run_pd_gh_general(p_mod, s, ds, ks, psi_in, energies_ha, n_st=24, dt=15.0, n_steps=18000)
    rqvc22 = m1.run_pd_tdwp_lvc_qvc(p_mod, s, ds, ks, psi_in, energies_ha, n_st=22, include_qvc=True, dt=15.0, n_steps=18000)
    rlvc22 = m1.run_pd_tdwp_lvc_qvc(p_mod, s, ds, ks, psi_in, energies_ha, n_st=22, include_qvc=False, dt=15.0, n_steps=18000)

    p2d = r2d["p_diss_tot_q"]
    res = {}
    for label, r in [("GH_N18", r18), ("GH_N22", r22), ("GH_N24", r24)]:
        ptot = np.sum(r["p_diss_bare"], axis=0)
        d_tot = ptot - p2d
        d_ch_num = r["p_diss_adb"][:6] - r2d["p_diss_num"][:6]
        d_ch_harm = r["p_diss_adb"][:6] - r2d["p_diss_harm"][:6]
        d_bare_ch = r["p_diss_bare"][:6] - r2d["p_diss_bare"][:6]
        res[label] = {
            "tot_rms": float(np.sqrt(np.mean(d_tot**2))),
            "tot_med": float(np.median(np.abs(d_tot))),
            "tot_max": float(np.max(np.abs(d_tot))),
            "adb_ch0_5_vs_2D_exact_num_rms": float(np.sqrt(np.mean(d_ch_num**2))),
            "adb_ch0_5_vs_2D_exact_num_max": float(np.max(np.abs(d_ch_num))),
            "adb_ch0_5_vs_2D_harm_rms": float(np.sqrt(np.mean(d_ch_harm**2))),
            "adb_ch0_5_vs_2D_harm_max": float(np.max(np.abs(d_ch_harm))),
            "bare_ch0_5_vs_2D_rms": float(np.sqrt(np.mean(d_bare_ch**2))),
            "bare_ch0_5_vs_2D_max": float(np.max(np.abs(d_bare_ch))),
            "flux_sum_invariance": float(np.max(np.abs(np.sum(r["p_diss_adb"], axis=0) - ptot))),
            "dU_ds_low6": r["dU_ds_low6"],
            "elapsed_s": r["elapsed_s"],
        }
        print(
            f"  {label}: tot RMS={res[label]['tot_rms']:.3e} (med {res[label]['tot_med']:.2e}, max {res[label]['tot_max']:.3e}) | "
            f"adb ch0..5 vs 2D_num RMS={res[label]['adb_ch0_5_vs_2D_exact_num_rms']:.3e} (max {res[label]['adb_ch0_5_vs_2D_exact_num_max']:.3e}) | "
            f"vs harm max={res[label]['adb_ch0_5_vs_2D_harm_max']:.3e}"
        )

    pq22 = np.sum(rqvc22["p_diss"], axis=0)
    pl22 = np.sum(rlvc22["p_diss"], axis=0)
    res["QVC_N22"] = {
        "tot_rms": float(np.sqrt(np.mean((pq22 - p2d) ** 2))),
        "tot_med": float(np.median(np.abs(pq22 - p2d))),
        "tot_max": float(np.max(np.abs(pq22 - p2d))),
        "elapsed_s": rqvc22["elapsed_s"],
    }
    res["LVC_N22"] = {
        "tot_rms": float(np.sqrt(np.mean((pl22 - p2d) ** 2))),
        "tot_med": float(np.median(np.abs(pl22 - p2d))),
        "tot_max": float(np.max(np.abs(pl22 - p2d))),
        "elapsed_s": rlvc22["elapsed_s"],
    }
    res["exact_2d_elapsed_s"] = r2d["elapsed_s"]
    res["exact_2d_num_vs_harm_ch0_5_max"] = float(np.max(np.abs(r2d["p_diss_num"][:6] - r2d["p_diss_harm"][:6])))
    print(f"  QVC_N22: tot RMS={res['QVC_N22']['tot_rms']:.3e}, max={res['QVC_N22']['tot_max']:.3e}")
    print(f"  LVC_N22: tot RMS={res['LVC_N22']['tot_rms']:.3e}, max={res['LVC_N22']['tot_max']:.3e}")
    print(f"  2D_num vs 2D_harm ch0..5 max = {res['exact_2d_num_vs_harm_ch0_5_max']:.3e}")

    with open(OUT_DIR / "local_adb_and_n22_check.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # Save converged N_st=22 curves for publication Fig. 2!
    dn_bare_mev = np.arange(22) * p_mod.hw_mev
    dn_adb_mev = (r22["evals_f"] - r22["evals_f"][0]) * m1.HA_TO_MEV
    pgh22 = np.sum(r22["p_diss_bare"], axis=0)
    pscat22 = np.sum(r22["p_scat"], axis=0)
    np.savez_compressed(
        OUT_DIR / "model1_converged_n22_curves.npz",
        energies_ev=energies_ev,
        p2d_ref=p2d,
        pgh22=pgh22,
        pqvc22=pq22,
        plvc22=pl22,
        p_diss_adb_gh22=r22["p_diss_adb"],
        p_diss_adb_2d_num=r2d["p_diss_num"],
        p_scat_gh22=r22["p_scat"],
        dE_diss_bare_2d=(np.arange(24) * p_mod.hw_mev @ r2d["p_diss_bare"]) / np.maximum(np.sum(r2d["p_diss_bare"], axis=0), 1e-12),
        dE_diss_bare_gh22=(dn_bare_mev @ r22["p_diss_bare"]) / np.maximum(pgh22, 1e-12),
        dE_diss_adb_gh22=(dn_adb_mev @ r22["p_diss_adb"]) / np.maximum(pgh22, 1e-12),
        dE_scat_gh22=(dn_bare_mev @ r22["p_scat"]) / np.maximum(pscat22, 1e-12),
    )
    print(f"Saved local_adb_and_n22_check.json and model1_converged_n22_curves.npz to {OUT_DIR}")


if __name__ == "__main__":
    main()
