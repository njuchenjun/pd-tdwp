# PD-TDWP Benchmarks

Reference Python implementation, raw benchmark datasets, execution logs, and figure-generation scripts accompanying the manuscript:

> **A Time-Dependent Wavepacket Framework for Molecule–Surface Reactive Scattering with Quantized Lattice Motion**  
> Jun Chen  
> *State Key Laboratory of Structural Chemistry, Fujian Institute of Research on the Structure of Matter, Chinese Academy of Sciences, Fuzhou 350002, China*  
> *Fujian Provincial Key Laboratory of Theoretical and Computational Chemistry, Xiamen 361005, China*

---

## Overview

This repository provides self-contained numerical benchmarks for the **phonon-diabatic time-dependent wavepacket (PD-TDWP)** framework across one-, two-, and three-phonon-mode reduced-dimensional molecule–surface reactive scattering models:

- **Model I ($M=1$)**: 1D reaction coordinate coupled to one surface vibrational mode with nonlinear barrier shift, monotonic polaron puckering, and local force-constant reduction; compared against $512 \times 128$ and $512 \times 144$ 2D FFT grid-based references (including Gauss–Hermite pre-diagonalization, sparse LVC/QVC, static midpoint-shifted basis for strong displacement $\Delta z_{\mathrm{eq}} = 0.14\text{ \AA}$, local-adiabatic dividing-surface flux projection, and $T_s = 300\text{ K}$ Boltzmann averaging over $n_0 = 0\text{--}8$).
- **Model II ($M=2$)**: Two coupled surface vibrational modes with bilinear Duschinsky mixing; compared against $256 \times 36 \times 28$ 3D FFT grid-based references across regular direct-product, anisotropic direct-product, uniform simplex, and coupling-weighted hierarchical Fock truncations.
- **Model III ($M=3$)**: Three anisotropically coupled surface modes with full $3 \times 3$ Duschinsky mixing; includes independent 3D Gauss–Hermite nonlinear matrix-element audits, unconstrained weighted-simplex basis convergence up to $N_{\mathrm{eff}} = 20$ ($N_{\mathrm{st}} = 433$), mode-omission and weight-sensitivity sweeps, and single-threaded repeated-trial timing and peak-memory benchmarks comparing optimized dense pre-diagonalization ($\mathbf{U}_{\mathrm{ri}}$ and $\mathbf{P}_{1/2}$) against matrix-free sparse Taylor propagation ($K=5$).

---

## Repository Structure

```text
pd-tdwp-benchmarks/
├── README.md                          # Overview and reproduction instructions
├── LICENSE                            # MIT License
├── CITATION.cff                       # Citation metadata
├── environment.yml                    # Conda environment specification
├── requirements.txt                   # Pip package requirements
├── run_all_benchmarks.sh              # End-to-end single-threaded reproduction script
├── scripts/
│   ├── pd_tdwp_1d_prototype.py        # Model I core 1D+1D solvers & utilities
│   ├── run_m2_and_make_figs.py        # Model II 1D+2D Duschinsky model definition
│   ├── run_convergence_audit.py       # Models I & II spatial/CAP/grid/time/strong-displacement benchmarks
│   ├── verify_local_adb_and_m1_n22.py # Model I N_st=22/24 and local-adiabatic channel verification
│   ├── run_model3_benchmark.py        # Model III 1D+3D Duschinsky model & sparse ladder operators
│   ├── run_round3_p0_audit.py         # P0 audit (dt, unitarity, 300 K n0=0..8, 3D GH vs QVC, M=3 433-state ref)
│   ├── run_round3_p1_benchmarks.py    # P1 benchmarks (barrier overlaps, fair basis/weight sweeps, CPU timings)
│   └── make_figures.py                # Regenerates Figs. 1-5 and SI Fig. S1 from saved datasets
├── data/
│   ├── round2/                        # Archived JSON summaries, NPZ curve files, and logs (Models I-III)
│   └── round3/                        # Archived P0 & P1 JSON summaries, NPZ curve files, and logs
├── figures/                           # Publication-ready PDF and PNG figures (Figs. 1-5, Fig. S1)
└── paper_v1/                          # Manuscript (main.tex/pdf), SI (tex/pdf), references.bib, figures & CSV figure source data (data/ + README.txt)
```

---

## Quick Start

### 1. Set Up the Environment

Using Conda (recommended for exact OpenBLAS/SciPy parity):

```bash
conda env create -f environment.yml
conda activate pd-tdwp-benchmarks
```

Or using `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Regenerate All Publication Figures from Archived Data (~5 s)

```bash
python scripts/make_figures.py
```

This regenerates `fig1_schematic`, `fig2_m1_accuracy_energy`, `fig3_polaron_midpoint`, `fig4_m2_multimode`, `fig5_m3_multimode_perf`, and Supporting Information `figS1_convergence_diagnostics` (both `.pdf` and `.png`) in `figures/`.

### 3. Full End-to-End Numerical Reproduction (~1.5–2 h on 1 CPU Core)

```bash
bash run_all_benchmarks.sh
```

`run_all_benchmarks.sh` pins single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`) so that dense pre-diagonalization and single-threaded SciPy CSR matrix-free timings are directly comparable without multi-threaded BLAS synchronization overhead.

### 4. Compile the Manuscript and Supporting Information (`paper_v1/`)

Compiled PDFs (`paper_v1/main.pdf` and `paper_v1/supporting_information.pdf`) and full LaTeX sources are archived in `paper_v1/`. To rebuild from source with TeX Live:

```bash
cd paper_v1
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
pdflatex supporting_information.tex && pdflatex supporting_information.tex
```

---

## Reference Hardware and Software Provenance

The timings reported in Table III, Fig. 5(d), and SI Table S7 of the manuscript were collected on an idle workstation under single-threaded execution:

- **CPU**: Apple M3 Max (14 logical cores, ARM64 NEON)
- **Memory**: 36.0 GB unified RAM
- **OS**: macOS 26.7.3 (`arm64`)
- **Python / Libraries**: Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, OpenBLAS 0.3.30 (`USE_OPENMP=0`)
- **Precision**: IEEE-754 double precision (`float64` / `complex128`)

---

## Citation

If you use this codebase or dataset, please cite the accompanying manuscript (see `CITATION.cff`; journal/arXiv details to be updated upon publication).

## License

This project is released under the MIT License; see [LICENSE](LICENSE) for details.
