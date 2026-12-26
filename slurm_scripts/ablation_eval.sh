#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=01:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=ablev
#SBATCH -o ./slurm_scripts/logs/ablev_%j.out
#SBATCH -e ./slurm_scripts/logs/ablev_%j.out
# Evaluation only, for the analyses and ablations built on the fixed SCALAR model. One model per
# job, 8 test frames, into workdir/fixed/ (never into the cells Table 1 reads).
#
#   ABL_MODEL    a config name under config/sca/ablations/ whose run retrain_fixed.sh trained
#                (T9_qweight_only = the reported model, G10_mask0, H1_no_qweight, ...), or "gram".
#   ABL_PART     std      the standard evaluation, with the two score matrices saved for the
#                         rerank-depth sweep and the paired tests
#                         -> workdir/fixed/abl/<model>_fs8_<benchmark>[/dumps]
#                missing  the missing-modality sweep: a share of the gallery clips loses one
#                         modality (the same clips for every model, nested across rates)
#                         -> workdir/fixed/missing/<model>_<benchmark>_<rate>
#   ABL_BENCHES  benchmarks of this job (default "msrvtt didemo activitynet vatex")
#   ABL_RATES    rates of the missing part (default "r00 r25 r50 r75 r90"; r00 is the control: it
#                must reproduce the standard evaluation)
#
# A SCALAR arm is scored the way it was trained: with query weighting when its run used it,
# with the uniform centroid when it did not. Every cell is refused if the loader replaced a
# test clip; a finished cell is never run twice.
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

MODEL="${ABL_MODEL:?set ABL_MODEL (a config name under config/sca/ablations/, or gram)}"
PART="${ABL_PART:-std}"
BENCHES="${ABL_BENCHES:-msrvtt didemo activitynet vatex}"
RATES="${ABL_RATES:-r00 r25 r50 r75 r90}"
case "$PART" in std|missing) ;; *) echo "FATAL: ABL_PART='$PART' (std or missing)" >&2; exit 2 ;; esac
for b in $BENCHES; do
  case "$b" in msrvtt|didemo|activitynet|vatex) ;; *) echo "FATAL: unknown benchmark '$b' in ABL_BENCHES" >&2; exit 2 ;; esac
done
for r in $RATES; do
  case "$r" in r00|r25|r50|r75|r90) ;; *) echo "FATAL: unknown rate '$r' in ABL_RATES" >&2; exit 2 ;; esac
done

NAME="$(echo "$MODEL" | tr 'A-Z' 'a-z')"
if [ "$MODEL" = gram ]; then
  KIND=gram
else
  KIND=sca
  [ -f "config/sca/ablations/${MODEL}.json" ] || { echo "FATAL: no config config/sca/ablations/${MODEL}.json" >&2; exit 2; }
  export T9_ARM="workdir_pretrain/fixed_${NAME}"       # runs of the fixed code only
fi
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/parity_common.sh" || exit 2
mkdir -p slurm_scripts/logs workdir/fixed/abl workdir/fixed/missing

CKPT=$(ckpt_for "$KIND")
[ -n "$CKPT" ] && [ -f "$CKPT" ] || { echo "FATAL: no checkpoint for $MODEL (got '$CKPT')" >&2; exit 2; }
echo "model: $MODEL   checkpoint: $CKPT   part: $PART   benchmarks: $BENCHES"

STD_CFG_DIR=benchmark_eval/configs_e1                   # gram, and SCALAR arms without query weighting
if [ "$KIND" = sca ]; then
  # how the arm was trained decides how it is scored; anything this script has no config for is refused
  QW=$(python3 -c "
import json, sys
m = json.load(open('$T9_ARM/log/hps.json'))['model_cfg']
if m.get('sca_frame_slots') or m.get('sca_tau_w', 0.1) != 0.1:
    sys.exit('FATAL: $T9_ARM uses frame slots or another tau_w: no evaluation config here matches it')
print(('yes' if m.get('sca_query_weighting') else 'no') + (' adapters' if m.get('use_lora') else ' full'))") || exit 2
  FT=${QW#* }; QW=${QW% *}
  [ "$QW" = yes ] && STD_CFG_DIR=benchmark_eval/configs_qweight
  if [ "$FT" = full ]; then
    # a full fine-tune: the same evaluation, with no adapters wrapped into the model
    [ "$QW" = yes ] || { echo "FATAL: a full fine-tune without query weighting has no evaluation config" >&2; exit 2; }
    STD_CFG_DIR=benchmark_eval/configs_qweight_fullft
  fi
  echo "query weighting in training: $QW, $FT -> scored with $STD_CFG_DIR"
  grep -h '\[LoRA\] .* adapter B tensors received gradient\|\[GRAD\]' "$T9_ARM"/train_run.*.log 2>/dev/null \
    | sed 's/^.*INFO - [^ ]* -  *//' | sort -u
  INIT="$WORK_ROOT/GRAM/code/pretrained_models/VAST_foundation/pretrain_vast/ckpt/model_step_204994.pt"
  # full fine-tune: the init file holds no vision-encoder weights, so that encoder is compared
  # with the frozen backbone of the reported adapter run (the same initial values)
  REF=""
  if [ "$FT" = full ]; then
    REF=$(ls workdir_pretrain/fixed_t9_qweight_only/ckpt/model_step_*.pt 2>/dev/null | sort -V | tail -1)
    [ -n "$REF" ] || { echo "FATAL: no reference checkpoint (fixed_t9_qweight_only) for the full fine-tune audit" >&2; exit 2; }
  fi
  python3 scripts/audit_lora_weights.py --require-trained --init "$INIT" ${REF:+--reference "$REF"} \
    --out "experiments/results/harvest/lora_weights_fixed_${NAME}.txt" "$CKPT" \
    || { echo "FATAL: $CKPT has an encoder that did not train (adapters all zero, or no adapters and no weight changed)" >&2; exit 3; }
fi

rc_all=0
if [ "$PART" = std ]; then
  for bench in $BENCHES; do
    out="workdir/fixed/abl/${NAME}_fs8_${bench}"
    run_cell "$out" "$STD_CFG_DIR/${KIND}_${bench}.json" "$CKPT" SCA_DUMP_RERANK="$CODE_DIR/$out/dumps" || rc_all=1
    n=$(ls "$out"/dumps/rerank_*.pt 2>/dev/null | wc -l)
    [ "$n" -eq 1 ] || { echo "FATAL: expected one score dump in $out/dumps, found $n" >&2; rc_all=1; }
  done
else
  [ "$KIND" = gram ] || [ "${FT:-adapters}" = adapters ] || {
    echo "FATAL: the missing-modality configs carry adapters; $MODEL is a full fine-tune" >&2; exit 2; }
  [ "$KIND" = gram ] || [ "$QW" = yes ] || {
    echo "FATAL: the missing-modality configs score SCALAR with query weighting; $MODEL was trained without it" >&2; exit 2; }
  if [ "$KIND" = gram ]; then                            # the GRAM side is generated; never stale
    if command -v flock >/dev/null; then
      flock benchmark_eval/configs_missing/.lock python3 scripts/make_missing_configs.py || exit 2
    else
      python3 scripts/make_missing_configs.py || exit 2
    fi
  fi
  for bench in $BENCHES; do
    for rate in $RATES; do
      out="workdir/fixed/missing/${NAME}_${bench}_${rate}"
      was_done=0; cell_is_done "$out" "benchmark_eval/configs_missing/${rate}/${KIND}_${bench}.json" && was_done=1
      run_cell "$out" "benchmark_eval/configs_missing/${rate}/${KIND}_${bench}.json" "$CKPT" || { rc_all=1; continue; }
      if [ "$KIND" = gram ] && [ "$was_done" -eq 0 ]; then
        # GRAM's checkpoint goes through our class with strict=False: the cell counts only if
        # its own log shows a full load (contra_head_d is our unused depth head, absent there)
        python3 scripts/verify_ckpt_load.py "$out/run.log" --allow-prefix contra_head_d || {
          echo "== [$out] LOAD NOT VERIFIED -- cell refused" >&2; rm -f "$out/.done"; rc_all=3; }
      fi
    done
  done
fi
echo "EXIT=$rc_all DONE $(date +%T)"
exit $rc_all
