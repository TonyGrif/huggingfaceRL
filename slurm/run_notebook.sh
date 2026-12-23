#!/bin/bash
# Execute a Jupyter notebook on a Perlmutter GPU node and save the outputs back into it.
#
# Usage (from the repository root):
#   sbatch slurm/run_notebook.sh "notebooks/Unit 1 - Lunar Lander.ipynb"
#
# Install the prod environment beforehand (e.g. on a login node) so no GPU time
# is spent installing:
#   pixi install -e prod
#
#SBATCH --job-name=notebook
#SBATCH --account=mXXXX            # <-- your NERSC project
#SBATCH --constraint=gpu
#SBATCH --qos=regular              # use "debug" for quick tests (max 30 min)
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

NOTEBOOK="${1:?Usage: sbatch slurm/run_notebook.sh <notebook.ipynb>}"

cd "${SLURM_SUBMIT_DIR}"
[[ -f "${NOTEBOOK}" ]] || { echo "Notebook not found: ${NOTEBOOK}" >&2; exit 1; }

echo "Job ${SLURM_JOB_ID} on $(hostname): executing ${NOTEBOOK}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

# --frozen: use pixi.lock as-is, never re-solve or update it inside a job.
# --allow-errors: keep going past a failing cell so the outputs are always saved
#   (otherwise nbconvert writes nothing, and the whole run's output is lost).
# timeout=-1: no per-cell time limit (training cells can run for a long time).
pixi run --frozen -e prod \
    jupyter nbconvert \
        --to notebook \
        --execute \
        --inplace \
        --allow-errors \
        --ExecutePreprocessor.kernel_name=python3 \
        --ExecutePreprocessor.timeout=-1 \
        "${NOTEBOOK}"

echo "Outputs saved to ${NOTEBOOK}"

# Fail the job if any cell raised, so errors still show up in sacct.
pixi run --frozen -e prod python - "${NOTEBOOK}" <<'EOF'
import json, sys

nb = json.load(open(sys.argv[1]))
errors = [
    (cell.get("execution_count"), out["ename"], out["evalue"])
    for cell in nb["cells"]
    for out in cell.get("outputs", [])
    if out.get("output_type") == "error"
]
for count, name, value in errors:
    print(f"Error in cell [{count}]: {name}: {value}", file=sys.stderr)
sys.exit(1 if errors else 0)
EOF
