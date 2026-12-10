#!/bin/bash
#SBATCH --job-name=DefaultPyName
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=45
#SBATCH --time=04:00:00
#SBATCH --partition=par_IB

# Run one Python sampling process inside the Slurm allocation.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    printf 'Usage: %s WORK_DIR PYTHON_SCRIPT [ARGUMENTS...] or WORK_DIR -m PYTHON_MODULE [ARGUMENTS...]\n' "$0" >&2
    exit 2
fi
WORK_DIR="$1"
shift
MODULE_MODE=false
if [[ "$1" == "-m" ]]; then
    if [[ $# -lt 2 || -z "$2" ]]; then
        printf 'Missing Python module name.\n' >&2
        exit 2
    fi
    MODULE_MODE=true
    SCRIPT_NAME="$2"
    PYTHON_ARGS=(-m "$SCRIPT_NAME")
    shift 2
else
    SCRIPT_NAME="$1"
    PYTHON_ARGS=("$SCRIPT_NAME")
    shift
fi

# Only clean a dispatcher-owned staging directory, never a user-supplied
# --staged-inputs path. A queued job cancelled before starting may leave its
# private directory behind; the dispatcher prints that path for manual cleanup.
if [[ "$MODULE_MODE" == true && "$SCRIPT_NAME" == dataset_generation.create_dataset && $# -eq 2 \
        && "$1" == --staged-inputs && "$2" == "$WORK_DIR"/hpc/.tara-inputs.??????/sources ]]; then
    stage="${2%/sources}"
    if [[ -d "$stage" && ! -L "$stage" && -O "$stage" && -f "$stage/.dispatch-owned" \
            && ! -L "$stage/.dispatch-owned" && "$(cat "$stage/.dispatch-owned")" == 'TARA_Samples dispatcher' ]]; then
        trap 'rm -rf -- "$stage"' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
    fi
fi

# Activate your TARA environment before submitting, or add your HPC setup here.
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate tara

# TARA uses Numba for parallel kernels. Limit unrelated BLAS thread pools.
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

cd -- "$WORK_DIR"
if [[ "$MODULE_MODE" == false && ! -f "$SCRIPT_NAME" ]]; then
    printf 'Script not found: %s\n' "$WORK_DIR/$SCRIPT_NAME" >&2
    exit 1
fi

printf 'Job %s | %s | %s Numba threads\n' "${SLURM_JOB_ID:-local}" "$SCRIPT_NAME" "$NUMBA_NUM_THREADS"
time "${TARA_PYTHON:-python}" "${PYTHON_ARGS[@]}" "$@"
