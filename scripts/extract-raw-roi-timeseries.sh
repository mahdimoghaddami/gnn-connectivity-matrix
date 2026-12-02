#!/bin/bash
#SBATCH --job-name=adni_raw_roi_ts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=1-4
#SBATCH --output=/projects/adresearch/moghaddami/gnn-connectivity-matrix/slurm_logs/raw_roi_ts_%A_%a.out
#SBATCH --error=/projects/adresearch/moghaddami/gnn-connectivity-matrix/slurm_logs/raw_roi_ts_%A_%a.err
#SBATCH --mail-user=moghaddami@oakland.edu
#SBATCH --mail-type=END

set -euo pipefail

REPO_DIR="/projects/adresearch/moghaddami/gnn-connectivity-matrix"
NUM_SHARDS="${NUM_SHARDS:-4}"

mkdir -p "${REPO_DIR}/slurm_logs"
cd "${REPO_DIR}"

echo "=== Raw ROI Timeseries Extraction Shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS} on $(hostname) at $(date) ==="

uv run src/gnn_connectivity_matrix/09b-extract-raw-roi-timeseries.py \
  --workers 16 \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --num-shards "${NUM_SHARDS}" \
  "$@"

echo "=== Completed Shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS} at $(date) ==="
