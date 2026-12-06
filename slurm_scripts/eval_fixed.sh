#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=evalfix
#SBATCH -o ./slurm_scripts/logs/evalfix_%j.out
#SBATCH -e ./slurm_scripts/logs/evalfix_%j.out
# Evaluation only: the SCALAR checkpoint retrained with the adapter fix (retrain_fixed.sh),
# final step, on every protocol of experiments/results/valid/RESULTS.md:
#   8 frames (5 benchmarks) -> T-VA on the subtitle benchmarks (3 cells) -> BaryBind frames (5)
# into workdir/fixed/, the only place the valid-results file reads SCALAR from.
# Refuses a checkpoint whose vision or audio adapters are still at zero.
#
#   FIX_ARM         as for retrain_fixed.sh (default T9_qweight_only)
#   FIX_EVAL_PARTS  which protocols this job runs, in order (default "fs8 tva fsbb"). Short jobs
#                   start much sooner than long ones on this cluster, so the three protocols can
#                   be queued as separate short jobs; a finished cell is never run twice.
#   FIX_EVAL_FSBB   benchmarks of the fsbb part this job runs (default all five). ActivityNet at
#                   32 frames alone takes over an hour, so it gets its own job.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh" \
  || { echo "FATAL: $MODELS_DIR/env.sh not found -- run scripts/prefetch_models.py first" >&2; exit 1; }
export WANDB_MODE=offline GRAM_MP_CTX=forkserver PYTHONUNBUFFERED=1
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/cell_done.sh" || { echo "FATAL: cannot source scripts/cell_done.sh" >&2; exit 2; }
command -v cell_is_done >/dev/null || {
  echo "FATAL: sourced scripts/cell_done.sh but cell_is_done is not defined." >&2; exit 2; }
ARM="${FIX_ARM:-T9_qweight_only}"
export T9_ARM="workdir_pretrain/fixed_$(echo "$ARM" | tr 'A-Z' 'a-z')"
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/parity_common.sh" || exit 2
mkdir -p slurm_scripts/logs workdir/fixed

check_ckpt sca || exit 2
CKPT=$(ckpt_for sca)
echo "checkpoint: $CKPT"
grep -h '\[LoRA\] .* adapter B tensors received gradient' "$T9_ARM"/train_run.*.log 2>/dev/null \
  | sed 's/^.*INFO - [^ ]* -  *//' | sort -u
INIT="$WORK_ROOT/GRAM/code/pretrained_models/VAST_foundation/pretrain_vast/ckpt/model_step_204994.pt"
python3 scripts/audit_lora_weights.py --require-trained --init "$INIT" \
  --out "experiments/results/harvest/lora_weights_fixed_$(echo "$ARM" | tr 'A-Z' 'a-z').txt" "$CKPT" \
  || { echo "FATAL: $CKPT has an encoder whose adapters are all zero -- not a fixed run" >&2; exit 3; }

PARTS="${FIX_EVAL_PARTS:-fs8 tva fsbb}"
for part in $PARTS; do
  case "$part" in fs8|tva|fsbb) ;; *) echo "FATAL: unknown part '$part' in FIX_EVAL_PARTS (fs8, tva, fsbb)" >&2; exit 2 ;; esac
done
FSBB="${FIX_EVAL_FSBB:-msrvtt didemo vatex audiocaps activitynet}"
for b in $FSBB; do
  case "$b" in msrvtt|didemo|vatex|audiocaps|activitynet) ;; *) echo "FATAL: unknown benchmark '$b' in FIX_EVAL_FSBB" >&2; exit 2 ;; esac
done
echo "parts: $PARTS   fsbb benchmarks: $FSBB"
rc_all=0
for part in $PARTS; do
  case "$part" in
    fs8)
      for bench in msrvtt didemo activitynet vatex audiocaps; do
        run_cell "workdir/fixed/sca_fs8_$bench" "$(cfg_for sca "$bench" fs8)" "$CKPT" || rc_all=1
      done ;;
    tva)
      run_cell workdir/fixed/sca_tva_fs8_msrvtt "$(cfg_for sca msrvtt tva_fs8)" "$CKPT" || rc_all=1
      run_cell workdir/fixed/sca_tva_fs8_vatex  "$(cfg_for sca vatex tva_fs8)"  "$CKPT" || rc_all=1
      run_cell workdir/fixed/sca_tva_fsbb_vatex "$(cfg_for sca vatex tva_fsbb)" "$CKPT" || rc_all=1 ;;
    fsbb)
      for bench in $FSBB; do
        run_cell "workdir/fixed/sca_fsbb_$bench" "$(cfg_for sca "$bench" fsbb)" "$CKPT" || rc_all=1
      done ;;
  esac
done
# experiments/results/valid/RESULTS.md is rebuilt by the queue's post step (build_valid_results.py)
echo "EXIT=$rc_all DONE $(date +%T)"
exit $rc_all
