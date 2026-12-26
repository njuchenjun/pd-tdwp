==============================================================================
Source Data for Figures 1-5 and Supporting Information Figure S1 (paper_v1)
==============================================================================

Manuscript:
  A Time-Dependent Wavepacket Framework for Molecule-Surface Reactive
  Scattering with Quantized Lattice Motion
Author:
  Jun Chen (chenjun@fjirsm.ac.cn)
Repository:
  https://github.com/njuchenjun/pd-tdwp

Format:
  All files in this directory are UTF-8 plain-text comma-separated values
  (.csv) with explicit header rows and physical units embedded in column
  names. They can be opened directly in Excel, Origin, Python, R, or any
  plain-text editor without NumPy.

------------------------------------------------------------------------------
File-by-File Description
------------------------------------------------------------------------------

1. fig1b_basis_scaling.csv  [Main Text Fig. 1(b), Table I]
   Columns:
     M                  : Number of surface vibrational modes
     truncation_label   : Fock or hierarchical truncation specification
     direct_product_N   : Direct-product basis dimension
     fock_or_hier_Nst   : Truncated channel count N_st
     compression_ratio  : direct_product_N / fock_or_hier_Nst

2. fig2a_m1_dissociation_curves.csv  [Main Text Fig. 2(a)]
   Model I (M=1, hbar*omega=20 meV, dz_eq=0.06 A, eta=0.18, T_tot=6.53 ps).
   Columns:
     E_i_meV            : Incident translational energy (meV)
     P_diss_rigid_1D    : Rigid 1D baseline dissociation probability
     P_diss_2D_FFT_ref  : 512 x 128 2D FFT grid-based reference
     P_diss_GH_N22      : PD-TDWP Gauss-Hermite pre-diagonalization (N_st=22)
     P_diss_QVC_N22     : PD-TDWP matrix-free QVC Taylor (K=6, N_st=22)
     P_diss_LVC_N22     : PD-TDWP matrix-free LVC Taylor (K=6, N_st=22)

3. fig2b_m1_state_resolved_fluxes.csv  [Main Text Fig. 2(b)]
   Model I state-resolved probabilities from n_0 = 0 (GH, N_st=22, T=6.53 ps).
   Columns:
     E_i_meV                 : Incident energy (meV)
     P_diss_adb_0to0..0to3   : Local-adiabatic dissociation channels 0 -> 0..3
     P_scat_inelastic_0to1   : Asymptotic inelastic reflection channel 0 -> 1

4. fig2c_m1_energy_transfer.csv  [Main Text Fig. 2(c)]
   Model I conditional mean phonon energy transfer (meV). Note: in Fig. 2(c),
   dissociation curves are plotted where P_diss_GH_N22 > 0.015 and reflection
   curve where P_scat_tot_GH_N22 > 0.025.
   Columns:
     E_i_meV                        : Incident energy (meV)
     P_diss_GH_N22                  : Total dissociation probability (mask)
     P_scat_tot_GH_N22              : Total reflection probability (mask)
     dE_diss_bare_2D_ref_meV        : Bare reactive transfer, 2D ref (meV)
     dE_diss_bare_GH_N22_meV        : Bare reactive transfer, GH N_st=22 (meV)
     dE_diss_local_adb_GH_N22_meV   : Local-adiabatic excitation at s_f (meV)
     dE_scat_asymptotic_GH_N22_meV  : Asymptotic inelastic transfer (meV)

5. fig2d_m1_finite_temperature.csv  [Main Text Fig. 2(d)]
   Model I finite-temperature dissociation probability (T_tot=6.53 ps).
   Columns:
     E_i_meV                  : Incident energy (meV)
     P_diss_0K_n0_0           : T_s = 0 K (n_0 = 0)
     P_diss_300K_n0_0to8_N34  : T_s = 300 K Boltzmann avg (n_0=0..8, 99.91%
                                of Z_ph, uniform N_st=34, renormalized)
     P_diss_rigid_1D          : Rigid 1D baseline

6. fig3a_strong_displacement_convergence.csv  [Main Text Fig. 3(a)]
   Strong lattice displacement (dz_eq=0.14 A, eta=0.18, S=9.15, T=6.53 ps)
   compared against 512 x 144 2D FFT grid-based reference.
   Columns:
     N_st               : Phonon basis size
     max_err_bare_Q0    : max_E |Delta P_diss| for bare Q=0 basis
     rms_err_bare_Q0    : RMS |Delta P_diss| for bare Q=0 basis
     max_err_midpoint   : max_E |Delta P_diss| for static midpoint basis
     rms_err_midpoint   : RMS |Delta P_diss| for static midpoint basis

7. fig3b_barrier_local_overlaps.csv  [Main Text Fig. 3(b), SI Table S3]
   Exact numerical 1D local vibrational ground-state overlap weights
   |<n|chi_0(s)>|^2 for strong displacement (dz_eq=0.14 A, eta=0.18) vs
   idealized equal-curvature Poisson distributions.
   Columns:
     n_quantum_number              : Basis quantum number n = 0..24
     weight_barrier_chi0_bare      : Inner barrier (s=0.45 bohr), bare basis
     weight_barrier_chi0_midpoint  : Inner barrier (s=0.45 bohr), midpoint
     weight_product_chi0_bare      : Product plateau (s=-4.5 bohr), bare
     weight_product_chi0_midpoint  : Product plateau (s=-4.5 bohr), midpoint
     ideal_poisson_S9p15           : Ideal Poisson exp(-S) S^n / n!, S=9.15
     ideal_poisson_Seff2p29        : Ideal Poisson, S_eff = S/4 = 2.29

8. fig4a_m2_dissociation_curves.csv  [Main Text Fig. 4(a)]
   Model II (M=2 with Duschinsky mixing, T_tot=3.66 ps).
   Columns:
     E_i_meV                  : Incident energy (meV)
     P_diss_3D_FFT_ref_36x28  : 256 x 36 x 28 3D FFT grid-based reference
     P_diss_hier_QVC_N51      : Hierarchical Fock QVC (N_eff=12, N_st=51)
     P_diss_M1_only_N13       : Single-mode truncation (N_st=13)

9. fig4b_m2_basis_efficiency.csv  [Main Text Fig. 4(b), SI Table S5(a)]
   Complete Model II basis-truncation and weight-sensitivity sweep vs 3D Ref.
   Columns:
     scheme             : Basis truncation family
     config             : Grid / cutoff / weight label
     N_st               : Total phonon channels
     rms_err_vs_3D_ref  : RMS |Delta P_diss| vs 36 x 28 3D FFT reference
     max_err_vs_3D_ref  : max_E |Delta P_diss| vs 36 x 28 3D FFT reference
     wall_time_s        : Wall-clock runtime (s)

10. fig5a_m3_dissociation_deviations.csv  [Main Text Fig. 5(a) + inset]
    Model III (M=3 with full 3x3 Duschinsky mixing, QVC, T_tot=2.61 ps)
    relative to the unconstrained N_eff=20 (N_st=433) large-basis QVC ref.
    Columns:
      E_i_meV               : Incident energy (meV)
      P_diss_ref_N433       : Large-basis QVC reference (N_st=433)
      P_diss_M1_only_N15    : M=1 only (N_st=15)
      P_diss_M2_conv_N129   : Converged M=2 only (n_3=0, N_st=129)
      P_diss_M3_hier_N117   : M=3 hierarchical Fock (N_eff=12, N_st=117)
      P_diss_M3_hier_N172   : M=3 hierarchical Fock (N_eff=14, N_st=172)
      dP_*_minus_ref        : Deviation P - P_diss_ref_N433

11. fig5b_m3_basis_compression.csv  [Main Text Fig. 5(b), SI Table S6]
    Complete Model III basis-truncation, mode-omission, and weight-sensitivity
    sweep vs the N_eff=20 (N_st=433) QVC reference (single-threaded runs).
    Columns:
      scheme                 : Basis truncation family
      config_or_weights      : Cutoff / direct-product / weight specification
      N_st                   : Total phonon channels
      rms_err_vs_QVC_ref433  : RMS |Delta P_diss| vs N_st=433 QVC reference
      max_err_vs_QVC_ref433  : max_E |Delta P_diss| vs N_st=433 QVC reference
      wall_time_s            : Single-threaded propagation wall time (s)

12. fig5cd_m3_single_thread_performance.csv  [Main Text Fig. 5(c,d), Table III, SI Table S7]
    Single-threaded FP64 propagator benchmark on Apple M3 Max (OpenBLAS 0.3.30,
    OPENBLAS_NUM_THREADS=1, warm-up + 3 repeated trials, 6,000 steps).
    Columns include operator storage (MB/KB), wavepacket storage (MB),
    tracemalloc peak memory (MB), 6,000-step wall-clock times and standard
    deviations (s), memory ratios, and speedups for dense pre-diagonalization
    (U_ri and P_fused) vs matrix-free sparse Taylor (MF_stack and MF_loop9).

13. figS1a_m1_unitarity_residuals.csv  [SI Fig. S1(a)]
    Unfiltered Model I unitarity residual |P_diss + P_scat - 1| across
    T_tot = 3.27, 6.53, 9.80 ps (N_st=22), rigid 1D (6.53 ps), and relative
    incoming wavepacket spectral weight |g_tilde(-k_i)|^2.

14. figS1b_m2_m3_unitarity_residuals.csv  [SI Fig. S1(b)]
    Unfiltered unitarity residuals |P_diss + P_scat - 1| for Model II
    (3D FFT reference at 3.66 and 5.49 ps) and Model III (N_st=117 at
    2.61, 3.92, and 5.22 ps).

15. figS1c_m1_300K_thermal_vs_basis.csv  [SI Fig. S1(c), SI Table S4]
    Model I T_s = 300 K Boltzmann average RMS and max errors separating
    thermal initial-state cutoff (n_0=0..k at N_st=34, renormalized vs
    unrenormalized) from propagation-basis cutoff (N_st=22, 26, 30 vs 34).
