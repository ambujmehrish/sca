#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=preserve_train
#SBATCH -o ./slurm_scripts/logs/preserve_train_%j.out
#SBATCH -e ./slurm_scripts/logs/preserve_train_%j.out
# CPU only. Copy the TRAINING set (annotation file, clips, audio; about 155 GiB) from scratch to
# the work area of IscrC_HYMISS before the ~40-day scratch purge (scripts/preserve_data.py
# --train-media). Sources are only read; DATA_ROOT is not changed. Safe to run again: files
# already copied are skipped, so a job that hits its time limit is continued by the next one.
# PRESERVE_DRY_RUN=1 lists sizes and copies nothing.
#   PRESERVE_TRAIN_DEST  destination (default /leonardo_work/IscrC_HYMISS/sca_data)
#   -> experiments/results/harvest/preserve_train_media.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
: "${DATA_ROOT:?DATA_ROOT is not set}"
DEST="${PRESERVE_TRAIN_DEST:-/leonardo_work/IscrC_HYMISS/sca_data}"
mkdir -p slurm_scripts/logs experiments/results/harvest
mkdir -p "$DEST" && [ -w "$DEST" ] || { echo "FATAL: cannot write to $DEST" >&2; exit 2; }
echo "destination: $DEST"; df -h "$DEST" | tail -1
python3 scripts/preserve_data.py --dest "$DEST" --train-media --threads 8 ${PRESERVE_DRY_RUN:+--dry-run} \
  --report experiments/results/harvest/preserve_train_media.txt
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
