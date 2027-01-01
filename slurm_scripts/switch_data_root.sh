#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --job-name=switch_root
#SBATCH -o ./slurm_scripts/logs/switch_root_%j.out
#SBATCH -e ./slurm_scripts/logs/switch_root_%j.out
# CPU. Point DATA_ROOT in sca_env.rc at the preserved copy on WORK (scripts/switch_data_root.py):
# one line of that file, the old file kept as a backup. Runs only if the copy check said COPIES
# COMPLETE for exactly this root; then sources the file in a fresh shell, the way every job does,
# and puts the backup back if DATA_ROOT is not the new root there. Nothing on scratch is touched.
#   -> experiments/results/harvest/data_root_switch.txt
set -uo pipefail
RC="${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
source "$RC"
cd "$CODE_DIR"
: "${WORK_ROOT:?WORK_ROOT is not set}"
NEW="$WORK_ROOT/sca_data/Multimodal_HyperGraph_Dataset"
CHECK=experiments/results/harvest/data_switch_check.txt
REPORT=experiments/results/harvest/data_root_switch.txt
grep -q '^COPIES COMPLETE' "$CHECK" 2>/dev/null && grep -qxF "  export DATA_ROOT=$NEW" "$CHECK" \
  || { echo "FATAL: $CHECK does not say COPIES COMPLETE for $NEW -- run check_data_switch.sh first" >&2; exit 2; }
for d in vast27m_150k/clips vast27m_150k/audios_wav MSRVTT_full DiDeMo ActivityNet VATEX; do
  [ -d "$NEW/$d" ] || { echo "FATAL: $NEW/$d not found" >&2; exit 2; }
done
echo "before: DATA_ROOT=${DATA_ROOT:-unset}"
python3 scripts/switch_data_root.py --rc "$RC" --new-root "$NEW" --report "$REPORT" || exit 1
# what a job sees: the file sourced in a fresh shell, then the models' env file as the jobs do
GOT=$(env -u DATA_ROOT bash -c 'source "$0" >/dev/null 2>&1; [ -f "${MODELS_DIR:-/nonexistent}/env.sh" ] && source "$MODELS_DIR/env.sh" >/dev/null 2>&1; echo "${DATA_ROOT:-unset}"' "$RC")
echo "after : DATA_ROOT=$GOT (as a new job sees it)" | tee -a "$REPORT"
if [ "$GOT" != "$NEW" ]; then
  BAK=$(sed -n 's/^backup: //p' "$REPORT" | head -1)
  if [ -n "$BAK" ] && [ -f "$BAK" ]; then cp -p "$BAK" "$RC" && echo "RESTORED the previous file from $BAK" | tee -a "$REPORT"; fi
  echo "FAILED: a new job would not see the new root (is DATA_ROOT set again after this file?)" | tee -a "$REPORT"
  echo "EXIT=1 DONE $(date +%T)"; exit 1
fi
echo "SWITCH OK" | tee -a "$REPORT"
echo "EXIT=0 DONE $(date +%T)"
