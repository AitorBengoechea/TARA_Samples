#!/bin/bash
# Check all selected materials before submitting one Slurm sampling job.
set -euo pipefail

if (( $# != 0 )); then
    printf 'Set SELECTED_MATERIALS in dataset_generation/dataset_parameters.py and run: %s\n' "$0" >&2
    exit 2
fi

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="$(cd -- "$HERE/.." && pwd)"
MODULE_NAME="dataset_generation.create_dataset"
JOB_NAME="create_dataset"

(
    cd -- "$DATASET_ROOT"
    "${TARA_PYTHON:-python}" -m "$MODULE_NAME" --check-inputs
)

LOG_BASE="$HERE/slurm_logs"
mkdir -p "$LOG_BASE/out" "$LOG_BASE/err"
submission="$(sbatch --parsable \
    --job-name="$JOB_NAME" \
    --output="$LOG_BASE/out/slurm_%x_%j.out" \
    --error="$LOG_BASE/err/slurm_%x_%j.err" \
    "$HERE/launcher.sh" "$DATASET_ROOT" -m "$MODULE_NAME")"

# Slurm can append a cluster name after a semicolon.
job_id="${submission%%;*}"
if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
    printf 'Unexpected sbatch response: %s\n' "$submission" >&2
    exit 1
fi
printf 'Submitted %s as job %s\n' "$MODULE_NAME" "$job_id"
