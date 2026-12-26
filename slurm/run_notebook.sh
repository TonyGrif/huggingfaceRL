#!/bin/bash
# Execute a Jupyter notebook on a Perlmutter GPU node and save the outputs back into it.
#
# Usage (from the repository root):
#   sbatch slurm/run_notebook.sh "notebooks/Unit 1 - Lunar Lander.ipynb"
#
# Install the prod environment beforehand (e.g. on a login node) so no GPU time
# is spent installing:
#   pixi install -e prod --platform linux-64-cuda-12   (the flag is only needed on CPU-only login nodes)
#
#SBATCH --job-name=rlnote
#SBATCH --account=m5207
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

NOTEBOOK="${1:?Usage: sbatch slurm/run_notebook.sh <notebook.ipynb>}"

cd "${SLURM_SUBMIT_DIR}"
[[ -f "${NOTEBOOK}" ]] || { echo "Notebook not found: ${NOTEBOOK}" >&2; exit 1; }

echo "Job ${SLURM_JOB_ID} on $(hostname): executing ${NOTEBOOK}"
# Launch GPU work with srun: Slurm applies the GPU binding (--gpus-per-task) to job
# steps, and the batch script itself may see every GPU on the node.
export SLURM_CPU_BIND="cores"
srun bash -c 'echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true'

# Activate the prod environment directly instead of through `pixi run`
ENV_PREFIX="${SLURM_SUBMIT_DIR}/.pixi/envs/prod"
[[ -x "${ENV_PREFIX}/bin/python" ]] || {
    echo "prod environment not found; run 'pixi install -e prod' on a login node first" >&2
    exit 1
}
export CONDA_PREFIX="${ENV_PREFIX}"
export PATH="${ENV_PREFIX}/bin:${PATH}"
set +u  # the packages' activation scripts may reference unset variables
for script in "${ENV_PREFIX}"/etc/conda/activate.d/*.sh; do
    if [[ -e "${script}" ]]; then source "${script}"; fi
done
set -u

# Tell the notebook it's running unattended, so steps that wait for a person fail
export HFRL_BATCH=1

# Compute nodes have no display: pygame-rendered envs (FrozenLake, Taxi, ...) need
# SDL's dummy video driver to render rgb_array frames without one
export SDL_VIDEODRIVER=dummy

# --allow-errors: keep going past a failing cell so the outputs are always saved
#   (otherwise nbconvert writes nothing, and the whole run's output is lost).
# timeout=-1: no per-cell time limit (training cells can run for a long time).
srun jupyter nbconvert \
    --to notebook \
    --execute \
    --inplace \
    --allow-errors \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=-1 \
    "${NOTEBOOK}"

echo "Outputs saved to ${NOTEBOOK}"

# Fail the job if any cell raised, so errors still show up in sacct.
python - "${NOTEBOOK}" <<'EOF'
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
