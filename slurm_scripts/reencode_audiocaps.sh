#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=reenc_ac
#SBATCH -o ./slurm_scripts/logs/reenc_ac_%j.out
#SBATCH -e ./slurm_scripts/logs/reenc_ac_%j.out
# CPU only. Re-encode the 704 AudioCaps test videos so each header's frame count is true, copy
# their audio next to them, and check every file (scripts/reencode_videos.py):
#   ${WORK_ROOT}/sca_data/AudioCaps_reenc/{videos,audios}
#   -> experiments/results/harvest/reencode_audiocaps.txt
# The originals under $DATA_ROOT are only read. Then the frame-count audit is run on the new
# videos (it reads the benchmark's config, which points there) as an independent check.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
: "${WORK_ROOT:?WORK_ROOT is not set}" "${DATA_ROOT:?DATA_ROOT is not set}"
OUT="$WORK_ROOT/sca_data/AudioCaps_reenc"
mkdir -p slurm_scripts/logs experiments/results/harvest "$OUT"
grep -q 'AudioCaps_reenc/videos' benchmark_eval/configs_qweight/sca_audiocaps.json \
  || { echo "FATAL: the AudioCaps config does not point at the re-encoded videos" >&2; exit 2; }
python3 scripts/reencode_videos.py --bench audiocaps --out "$OUT" \
  --video-src "$DATA_ROOT/AudioCaps/videos" --audio-src "$DATA_ROOT/AudioCaps/audios" \
  --report experiments/results/harvest/reencode_audiocaps.txt
rc=$?
echo "reencode exit $rc"
[ $rc -eq 0 ] || exit $rc
python3 scripts/audit_frame_counts.py --bench audiocaps --workers 4 \
  --out experiments/results/harvest/frame_counts_audiocaps_reenc.txt || exit 3
head -3 experiments/results/harvest/frame_counts_audiocaps_reenc.txt
grep -q "header > decoded: 0 clips" experiments/results/harvest/frame_counts_audiocaps_reenc.txt \
  || { echo "FATAL: the audit still finds clips whose header exceeds their frames" >&2; exit 3; }
echo "AUDIOCAPS RE-ENCODED OK"
