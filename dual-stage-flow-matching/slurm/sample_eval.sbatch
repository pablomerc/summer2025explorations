#!/bin/bash
#SBATCH -J dsfm_sample
#SBATCH -p mi2101x
#SBATCH -N 1
#SBATCH -t 08:00:00
#SBATCH -o /work1/jeroenaudenaert/pablomer/logs/dsfm_sample_%j.out

# usage: sbatch sample_eval.sbatch <run_dir> [<run_dir> ...]
# Samples the full NFE sweep for each run dir (skips existing files).
set -euo pipefail
source /work1/jeroenaudenaert/pablomer/miniconda3/etc/profile.d/conda.sh
conda activate torchenv
export TORCH_BLAS_PREFER_HIPBLASLT=0
export MIOPEN_USER_DB_PATH=/tmp/miopen_${USER}_${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"
export CMD_DATA_DIR=/work1/jeroenaudenaert/pablomer/cosmology-experiment/data
cd /work1/jeroenaudenaert/pablomer/cosmology-experiment/repo/dual-stage-flow-matching

for RUN_DIR in "$@"; do
  python sample.py --run-dir "$RUN_DIR"
done
