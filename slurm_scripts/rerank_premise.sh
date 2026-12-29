#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=rr_premise
#SBATCH -o ./slurm_scripts/logs/rr_premise_%j.out
#SBATCH -e ./slurm_scripts/logs/rr_premise_%j.out
# Premise test for retraining the reranker (scripts/rerank_premise.py). No test data is read and
# nothing is trained. On PREMISE_GROUPS (default 500) training clips, each with the 50 look-alikes
# mined on 5 Dec, the reported model's first stage and its reranker rank the clip's own text among
# the 51 candidates, for three texts of the clip (training caption, a short vision caption, a
# short audio caption) and the two modality sets the benchmarks rerank with, at 8 frames.
#   -> experiments/results/harvest/rerank_premise.txt
# Needs the training media under $DATA_ROOT/vast27m_150k and the mined neighbour file.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh" \
  || { echo "FATAL: $MODELS_DIR/env.sh not found -- run scripts/prefetch_models.py first" >&2; exit 1; }
export WANDB_MODE=offline GRAM_MP_CTX=forkserver PYTHONUNBUFFERED=1
ARM="${FIX_ARM:-T9_qweight_only}"
export T9_ARM="workdir_pretrain/fixed_$(echo "$ARM" | tr 'A-Z' 'a-z')"      # the reported model only
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/parity_common.sh" || exit 2
mkdir -p slurm_scripts/logs

CFG=config/sca/reranker/P2_mined_rerank.json
NB="$CODE_DIR/workdir_pretrain/fixed_p2_mined_rerank/neighbours.pt"
RUN=workdir_pretrain/rerank_premise
OUT="$CODE_DIR/experiments/results/harvest/rerank_premise.txt"
GPUS="${SLURM_GPUS_ON_NODE:-4}"
mkdir -p "$RUN"
[ -f "$NB" ] || { echo "FATAL: mined neighbour file missing: $NB" >&2; exit 2; }
[ -d "$DATA_ROOT/vast27m_150k/clips" ] || { echo "FATAL: training clips missing under $DATA_ROOT/vast27m_150k" >&2; exit 2; }
check_ckpt sca || exit 2
export SCA_P2_INIT; SCA_P2_INIT="$(realpath "$(ckpt_for sca)")"
[ -f "$SCA_CACHE_ROOT/s_star_150k.pt" ] || { echo "FATAL: $SCA_CACHE_ROOT/s_star_150k.pt missing (the config names it)" >&2; exit 2; }
echo "model (reported SCALAR, final checkpoint): $SCA_P2_INIT"
echo "neighbours                               : $NB"

LOG="$RUN/premise.log"
rm -f "$OUT" "$OUT".r*
PREMISE_NB="$NB" PREMISE_OUT="$OUT" PREMISE_GROUPS="${PREMISE_GROUPS:-500}" PREMISE_SEED="${PREMISE_SEED:-0}" \
  SCA_P2_NEIGHBOURS=unused \
  srun python3 -m torch.distributed.launch --nnodes 1 --node_rank 0 --nproc_per_node "$GPUS" \
    --master_port 9821 scripts/rerank_premise.py --config "$CFG" --output_dir "$RUN/out" > "$LOG" 2>&1
rc=$?
grep -h '\[PREMISE\] chunk' "$LOG" | sed 's/^.*INFO - [^ ]* -  *//' | tail -3
if [ $rc -ne 0 ] || [ ! -s "$OUT" ]; then
  echo "== FAILED (rc=$rc): first traceback in $LOG"
  awk '/Traceback \(most recent call last\)/ {p=1} p {print; n++} n>=70 {exit}' "$LOG" | cut -c1-300
  tail -15 "$LOG" | cut -c1-300
  exit 1
fi
cat "$OUT"
echo "EXIT=0 DONE $(date +%T)"
