#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=audit_fcount
#SBATCH -o ./slurm_scripts/logs/audit_fcount_%j.out
#SBATCH -e ./slurm_scripts/logs/audit_fcount_%j.out
# Read-only, CPU-only: header frame count vs decodable frames per test clip
# (scripts/audit_frame_counts.py) into experiments/results/harvest/frame_counts_<bench>.txt.
#   AUDIT_BENCH=audiocaps sbatch slurm_scripts/audit_frame_counts.sh
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
B="${AUDIT_BENCH:?set AUDIT_BENCH}"
python3 scripts/audit_frame_counts.py --bench "$B" --workers "${SLURM_CPUS_PER_TASK:-4}" \
  --out "experiments/results/harvest/frame_counts_${B}.txt"
rc=$?
command -v ffprobe >/dev/null && echo "ffprobe available: $(ffprobe -version | head -1)" || echo "ffprobe not on PATH"
command -v ffmpeg >/dev/null && echo "ffmpeg available" || echo "ffmpeg not on PATH"
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
