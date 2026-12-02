#!/bin/bash
#SBATCH --job-name=DefaultPyName
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=45
#SBATCH --time=04:00:00

# Run one Python sampling process inside the Slurm allocation.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    printf 'Usage: %s WORK_DIR PYTHON_SCRIPT [ARGUMENTS...]\n' "$0" >&2
    exit 2
fi
WORK_DIR="$1"
SCRIPT_NAME="$2"
shift 2

# Activate your own Python environment before submission, or configure
# TARA_PYTHON with its interpreter path. See cluster_sampling/README.md.
# The site default partition is used unless you set SBATCH_PARTITION.

# TARA uses Numba for parallel kernels. Limit unrelated BLAS thread pools.
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

cd -- "$WORK_DIR"
if [[ ! -f "$SCRIPT_NAME" ]]; then
    printf 'Script not found: %s\n' "$WORK_DIR/$SCRIPT_NAME" >&2
    exit 1
fi

printf 'Job %s | %s | %s Numba threads\n' "${SLURM_JOB_ID:-local}" "$SCRIPT_NAME" "$NUMBA_NUM_THREADS"
time "${TARA_PYTHON:-python}" "$SCRIPT_NAME" "$@"
