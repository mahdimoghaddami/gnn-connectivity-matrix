#!/bin/bash
#SBATCH --job-name=adni_samseg_sbtiv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --array=1-32
#SBATCH --output=/projects/adresearch/moghaddami/gnn-connectivity-matrix/slurm_logs/samseg_sbtiv_%A_%a.out
#SBATCH --error=/projects/adresearch/moghaddami/gnn-connectivity-matrix/slurm_logs/samseg_sbtiv_%A_%a.err
#SBATCH --mail-user=moghaddami@oakland.edu
#SBATCH --mail-type=END

module purge
module load DefaultModules
module load Singularity/3.9.6

set -euo pipefail

REPO_DIR="/projects/adresearch/moghaddami/gnn-connectivity-matrix"
NUM_SHARDS="${NUM_SHARDS:-32}"

cd "${REPO_DIR}"

SIF_ARGS=()
if [ -n "${SIF_IMAGE:-}" ]; then
  SIF_ARGS=(--sif-image "${SIF_IMAGE}")
fi

echo "=== SAMSEG sbTIV Shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS} on $(hostname) at $(date) ==="

uv run src/gnn_connectivity_matrix/10c-extract-samseg-sbtiv.py \
  --workers 4 \
  --samseg-threads 4 \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --num-shards "${NUM_SHARDS}" \
  "${SIF_ARGS[@]}" \
  "$@"

echo "=== Completed Shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS} at $(date) ==="
