#!/bin/bash
# Check all selected materials before submitting one Slurm sampling job.
set -euo pipefail

if (( $# != 0 )); then
    printf 'Set SELECTED_MATERIALS in dataset_parameters.py and run: %s\n' "$0" >&2
    exit 2
fi

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="$(cd -- "$HERE/.." && pwd)"
SCRIPT_NAME="create_dataset.py"

"${TARA_PYTHON:-python}" "$DATASET_ROOT/$SCRIPT_NAME" --check-inputs

LOG_BASE="$HERE/slurm_logs"
mkdir -p "$LOG_BASE/out" "$LOG_BASE/err"
submission="$(sbatch --parsable \
    --job-name="${SCRIPT_NAME%.py}" \
    --output="$LOG_BASE/out/slurm_%x_%j.out" \
    --error="$LOG_BASE/err/slurm_%x_%j.err" \
    "$HERE/launcher.sh" "$DATASET_ROOT" "$SCRIPT_NAME")"

# Slurm can append a cluster name after a semicolon.
job_id="${submission%%;*}"
if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
    printf 'Unexpected sbatch response: %s\n' "$submission" >&2
    exit 1
fi
printf 'Submitted %s as job %s\n' "$SCRIPT_NAME" "$job_id"
