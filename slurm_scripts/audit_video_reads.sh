#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=audit_vreads
#SBATCH --array=0-3
#SBATCH -o ./slurm_scripts/logs/audit_vreads_%A_%a.out
#SBATCH -e ./slurm_scripts/logs/audit_vreads_%A_%a.out
# Read-only, CPU-only: replays the data loader's test-time video read on every test clip
# (scripts/audit_video_reads.py), one shard per array task, into workdir/audit_video_reads/.
# Merge afterwards:
#   python3 scripts/audit_video_reads.py --merge workdir/audit_video_reads \
#       --report experiments/results/harvest/video_reads.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
N="${SLURM_ARRAY_TASK_COUNT:-4}"   # lrd_all_serial refuses a 16-task array (QOSMaxSubmitJobPerUserLimit)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$IDX" = 0 ]; then
  # which fallbacks the cluster's (uncommitted) data package actually has
  for f in data/IndexAnno.py data/vision_mapper.py; do
    echo "== $f  sha256 $(sha256sum "$f" | cut -c1-16)"
    grep -n -E "random.choice|returns wrong|raise ValueError|return None" "$f" | head -20
  done
fi
# AUDIT_BENCHES / AUDIT_OUT: rerun a subset into its own directory (default: all, workdir/audit_video_reads)
python3 scripts/audit_video_reads.py --shard "$IDX" --nshards $N --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${AUDIT_BENCHES:+--bench $AUDIT_BENCHES} ${AUDIT_OUT:+--out "$AUDIT_OUT"}
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
