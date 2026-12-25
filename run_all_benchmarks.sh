#!/usr/bin/env bash
set -euo pipefail

# Pin single-threaded BLAS/OpenMP for fair, reproducible CPU propagator benchmarks
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON_BIN="${PYTHON_BIN:-python}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="${REPO_DIR}/scripts"

echo "[1/5] Running Model I & II spatial/CAP/q-grid/time/strong-displacement audit..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/run_convergence_audit.py"

echo "[2/5] Running Model I N_st=22/24 and local-adiabatic dividing-surface verification..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/verify_local_adb_and_m1_n22.py"

echo "[3/5] Running Model I-III P0 audit (dt, unitarity, 300 K n0=0..8, 3D GH vs QVC, M=3 433-state ref)..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/run_round3_p0_audit.py"

echo "[4/5] Running P1 benchmarks (barrier overlaps, fair basis/weight sweeps, single-threaded timings)..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/run_round3_p1_benchmarks.py"

echo "[5/5] Regenerating publication Figures 1-5 and Supporting Information Figure S1..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_figures.py"

echo "[DONE] Full PD-TDWP benchmark and figure reproduction pipeline completed."
