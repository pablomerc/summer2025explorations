#!/bin/bash
# Submit the experiment matrix. Each run is a chain of 2 x 12h mi2101x jobs
# (train.py is resumable and exits immediately once DONE exists).
# usage: ./submit_all.sh [core|all] [extra train.py args...]
set -euo pipefail
cd "$(dirname "$0")"

MODE=${1:-core}; shift || true
CORE=("gaussian independent" "grf independent" "grf ot" "grf phase")
EXTRA=("lognormal phase" "lognormal ot" "gaussian ot")

RUNS=("${CORE[@]}")
[[ $MODE == all ]] && RUNS+=("${EXTRA[@]}")

for rc in "${RUNS[@]}"; do
  read -r SRC CPL <<<"$rc"
  NAME="dsfm_${SRC}_${CPL}"
  J1=$(sbatch --parsable --job-name="$NAME" train_run.sbatch "$SRC" "$CPL" "$@")
  J2=$(sbatch --parsable --job-name="${NAME}_c2" --dependency=afterany:$J1 \
       train_run.sbatch "$SRC" "$CPL" "$@")
  echo "$NAME: jobs $J1 -> $J2"
done
