#!/bin/bash
#SBATCH -J dsfm
#SBATCH -p mi2101x
#SBATCH -N 1
#SBATCH -t 11:55:00
#SBATCH -o /work1/jeroenaudenaert/pablomer/logs/dsfm_%x_%j.out

# usage: sbatch --job-name=dsfm_<source>_<coupling> train_run.sbatch <source> <coupling> [extra train.py args...]
set -euo pipefail
SOURCE=$1; COUPLING=$2; shift 2

source /work1/jeroenaudenaert/pablomer/miniconda3/etc/profile.d/conda.sh
conda activate torchenv

# ROCm workarounds (MI210/MI300X): hipBLASLt off + writable MIOpen cache
export TORCH_BLAS_PREFER_HIPBLASLT=0
export MIOPEN_USER_DB_PATH=/tmp/miopen_${USER}_${SLURM_JOB_ID}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"

export CMD_DATA_DIR=/work1/jeroenaudenaert/pablomer/cosmology-experiment/data
cd /work1/jeroenaudenaert/pablomer/cosmology-experiment/repo/dual-stage-flow-matching

python train.py --source "$SOURCE" --coupling "$COUPLING" "$@"
