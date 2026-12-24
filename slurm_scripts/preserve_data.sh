#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=preserve
#SBATCH -o ./slurm_scripts/logs/preserve_%j.out
#SBATCH -e ./slurm_scripts/logs/preserve_%j.out
# CPU only. Copy what the results depend on from scratch to ${WORK_ROOT}/sca_data before the
# ~40-day scratch purge (scripts/preserve_data.py): the test clips of MSR-VTT, DiDeMo,
# ActivityNet and VATEX, the final model file of every reported run, the BaryBind checkpoint,
# and the evaluation outputs. Sources are only read. Safe to run again: files already copied are
# skipped. PRESERVE_DRY_RUN=1 lists sizes and copies nothing.
#   -> experiments/results/harvest/preserve_data.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
: "${WORK_ROOT:?WORK_ROOT is not set}" "${DATA_ROOT:?DATA_ROOT is not set}" "${SCRATCH_ROOT:?SCRATCH_ROOT is not set}"
mkdir -p slurm_scripts/logs experiments/results/harvest
python3 scripts/preserve_data.py --dest "$WORK_ROOT/sca_data" ${PRESERVE_DRY_RUN:+--dry-run} \
  --report experiments/results/harvest/preserve_data.txt
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
