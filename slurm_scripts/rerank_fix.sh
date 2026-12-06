#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=rerankfix
#SBATCH -o ./slurm_scripts/logs/rerankfix_%j.out
#SBATCH -e ./slurm_scripts/logs/rerankfix_%j.out
# The reranker fix on the FIXED SCALAR model (the T9 recipe retrained after the adapter fix of
# 2 Dec 2026: workdir_pretrain/fixed_t9_qweight_only). Never the pre-fix model.
#
# SCALAR's stage 1 beats GRAM's on every benchmark, and its reranker gives most of that back.
# The reranker was trained on easy in-batch negatives, picked by a score stage 1 does not use at
# inference, on video+audio only. This fine-tunes ONLY the reranker of the trained model on the
# candidates stage 1 actually produces:
#
#   1 smoke   mine 2,048 clips and run 60 training steps on them: fails early, and reports the
#             mining rate (clips/s) and the training speed (s/step) the real stages will have
#   2 mine    rank the 150k training corpus with T9's stage 1 (8 frames, query-weighted
#             centroid, video+audio and video+audio+subtitle): each clip's top-50
#   3 train   one epoch, batches built from those neighbours; only the cross-attention blocks,
#             the ITM head and the cross-encoder's input projections train (everything stage 1
#             reads is frozen), ITM loss alone, both modality sets
#   4 eval    the five benchmarks at 8 frames, final checkpoint
#   5 check   stage-1 R@1 must equal T9's on every benchmark: the candidate lists did not move
#
# Every stage is skipped when its output exists, so a resubmission continues. No test data is
# read before stage 4, and nothing is selected on it: one configuration, final checkpoint.
#
#   P2_STAGES  the stages this job runs, in order (default "smoke mine train eval"). Short jobs
#              start far sooner than long ones on this cluster, so the stages are queued as
#              separate jobs; a stage whose input is missing stops with an error.
#   FIX_ARM    the fixed arm to start from (default T9_qweight_only)
#   P2_SEGMENT_MINUTES  the train stage stops after this many minutes of training, saves its
#              exact state and exits; the next job with the train stage resumes at that step
#              (utils/segment.py). Queue as many such jobs as the epoch needs.
#   P2_MINE_SHARD  "i/n": the mine stage only ENCODES part i of n of the corpus (parallel short
#                  jobs); P2_MINE_MERGE "n": the mine stage ranks the neighbours from the n
#                  encoded parts. Without either, one job does both.
#
# Outputs: workdir_pretrain/fixed_p2_mined_rerank (neighbours, checkpoint),
#          workdir/fixed/sca_rerank_fs8_<benchmark> (the cells experiments/results/valid/RESULTS.md
#          reads for "SCALAR + reranker fix"), experiments/results/valid/rerank_fix.txt.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh" \
  || { echo "FATAL: $MODELS_DIR/env.sh not found -- run scripts/prefetch_models.py first" >&2; exit 1; }
export WANDB_MODE=offline GRAM_MP_CTX=forkserver PYTHONUNBUFFERED=1
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/cell_done.sh" || { echo "FATAL: cannot source scripts/cell_done.sh" >&2; exit 2; }
command -v claim_outdir >/dev/null && command -v cell_is_done >/dev/null || {
  echo "FATAL: sourced scripts/cell_done.sh but its functions are not defined." >&2; exit 2; }
ARM="${FIX_ARM:-T9_qweight_only}"
export T9_ARM="workdir_pretrain/fixed_$(echo "$ARM" | tr 'A-Z' 'a-z')"      # the base: the fixed model only
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/parity_common.sh" || exit 2
mkdir -p slurm_scripts/logs workdir/fixed

STAGES="${P2_STAGES:-smoke mine train eval}"
for st in $STAGES; do
  case "$st" in smoke|mine|train|eval) ;; *) echo "FATAL: unknown stage '$st' in P2_STAGES (smoke, mine, train, eval)" >&2; exit 2 ;; esac
done
has_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
echo "stages: $STAGES"

CFG=config/sca/reranker/P2_mined_rerank.json
RUN=workdir_pretrain/fixed_p2_mined_rerank
SMOKE=workdir_pretrain/fixed_p2_smoke
EVAL=workdir/fixed
FATAL_RE='Traceback \(most recent call last\)|OutOfMemoryError|ChildFailedError'
GPUS="${SLURM_GPUS_ON_NODE:-4}"
mkdir -p "$RUN" "$SMOKE" "$EVAL"
# one writer per directory: the smoke and the mine job may run at the same time, never two of a kind
MINE_SHARD_SPEC="${P2_MINE_SHARD:-}"; MINE_MERGE_N="${P2_MINE_MERGE:-}"
[ -z "$MINE_SHARD_SPEC" ] || [ -z "$MINE_MERGE_N" ] || { echo "FATAL: P2_MINE_SHARD and P2_MINE_MERGE are separate jobs" >&2; exit 2; }
if [ -n "$MINE_SHARD_SPEC" ]; then
  case "$MINE_SHARD_SPEC" in [0-9]*/[0-9]*) ;; *) echo "FATAL: P2_MINE_SHARD='$MINE_SHARD_SPEC': expected i/n" >&2; exit 2 ;; esac
  [ "$STAGES" = mine ] || { echo "FATAL: P2_MINE_SHARD goes with P2_STAGES=mine alone" >&2; exit 2; }
fi
if has_stage smoke; then claim_outdir "$SMOKE" || exit 2; fi
if [ -n "$MINE_SHARD_SPEC" ]; then                       # parallel shard jobs: each owns its own marker
  SHARD_TAG="${MINE_SHARD_SPEC%/*}of${MINE_SHARD_SPEC#*/}"
  mkdir -p "$RUN/shard_$SHARD_TAG"; claim_outdir "$RUN/shard_$SHARD_TAG" || exit 2
elif has_stage mine || has_stage train; then claim_outdir "$RUN" || exit 2; fi

check_ckpt sca || exit 2
export SCA_P2_INIT; SCA_P2_INIT="$(realpath "$(ckpt_for sca)")"
[ -f "$SCA_CACHE_ROOT/s_star_150k.pt" ] || { echo "FATAL: $SCA_CACHE_ROOT/s_star_150k.pt missing (the config names it)" >&2; exit 2; }
echo "init (fixed SCALAR, final checkpoint): $SCA_P2_INIT"
echo "config                               : $CFG"
# the base must be a run whose vision and audio adapters trained (every pre-fix run fails this)
VAST_INIT="$WORK_ROOT/GRAM/code/pretrained_models/VAST_foundation/pretrain_vast/ckpt/model_step_204994.pt"
python3 scripts/audit_lora_weights.py --require-trained --init "$VAST_INIT" \
  --out "$RUN/base_lora_weights.txt" "$SCA_P2_INIT" >/dev/null \
  || { echo "FATAL: $SCA_P2_INIT has an encoder whose adapters are all zero -- not a fixed run" >&2; exit 3; }
echo "base adapters: trained in all three encoders ($RUN/base_lora_weights.txt)"

launch() {            # launch <log> <port> <script> [args...]: one DDP run, ended on a fatal error
  local log="$1" port="$2"; shift 2
  EXIT_WATCH_FATAL="$FATAL_RE" exit_watch "$log" '' 0 -- \
    srun python3 -m torch.distributed.launch --nnodes 1 --node_rank 0 --nproc_per_node "$GPUS" \
      --master_port "$port" "$@"
  local rc=$?
  { grep -v -E "$PARITY_NOISE" "$log" || true; } | tail -25
  if [ $rc -ne 0 ]; then                 # the whole first traceback, not only its last frames
    echo "---- first traceback in $log"
    awk '/Traceback \(most recent call last\)/ {p=1} p {print; n++} n>=70 {exit}' "$log" | cut -c1-300
  fi
  return $rc
}

# ---- 1. smoke: both new code paths on 2,048 clips
if ! has_stage smoke; then echo "== [smoke] not in this job"
elif [ ! -f "$SMOKE/.ok" ]; then
  echo "== [smoke] START $(date +%T)"
  rm -rf "$SMOKE"/ckpt "$SMOKE"/neighbours.pt*
  MINE_OUT="$CODE_DIR/$SMOKE/neighbours.pt" MINE_LIMIT=2048 SCA_P2_NEIGHBOURS=unused \
    launch "$SMOKE/mine.log" 9811 scripts/mine_hard_negatives.py --config "$CFG" --output_dir "$SMOKE/mine" \
    || { echo "== [smoke] FAILED: mining" >&2; exit 1; }
  [ -f "$SMOKE/neighbours.pt" ] || { echo "== [smoke] FAILED: no neighbour file" >&2; exit 1; }
  python3 - "$CFG" "$SMOKE/cfg.json" <<'PY' || exit 2
import json, sys
c = json.load(open(sys.argv[1]))
t = c['data_cfg']['train'][0]
t.pop('epoch'); t['steps'] = 60; t['epoch'] = 0; t['hard_batches_subset'] = True
json.dump(c, open(sys.argv[2], 'w'), indent=1)
PY
  SCA_P2_NEIGHBOURS="$CODE_DIR/$SMOKE/neighbours.pt" \
    launch "$SMOKE/train.log" 9812 ./run.py --config "$SMOKE/cfg.json" --output_dir "$SMOKE" \
    || { echo "== [smoke] FAILED: training" >&2; exit 1; }
  grep -q '\[RERANK-ONLY\] training' "$SMOKE/train.log" && ls "$SMOKE"/ckpt/model_step_*.pt >/dev/null 2>&1 \
    || { echo "== [smoke] FAILED: no reranker-only optimizer line or no final checkpoint" >&2; exit 1; }
  grep -h '\[RERANK-ONLY\]\|\[HARD-BATCH\]\|\[MINE\] [0-9]\|\[MINE\] rate\|\[SPEED\]\|\[DATA-FILTER\] finetune' "$SMOKE"/train.log "$SMOKE"/mine.log | sed 's/^.*INFO - [^ ]* -  *//' | sort -u
  grep -q '\[RERANK-ONLY\] cross-encoder in training mode' "$SMOKE/train.log" \
    || { echo "== [smoke] FAILED: the cross-encoder was not put in training mode" >&2; exit 1; }
  grep -q '\[MINE\] rate' "$SMOKE/mine.log" && grep -q '\[SPEED\]' "$SMOKE/train.log" \
    || { echo "== [smoke] FAILED: no mining rate or no training speed was measured" >&2; exit 1; }
  rm -f "$SMOKE"/ckpt/*.pt; touch "$SMOKE/.ok"
  echo "== [smoke] OK $(date +%T)"
else echo "== [smoke] already done, skip"; fi

# ---- 2. mine the whole training corpus
NB="$CODE_DIR/$RUN/neighbours.pt"
if ! has_stage mine; then echo "== [mine] not in this job"
elif [ -f "$NB" ]; then echo "== [mine] already done, skip"
elif [ -n "$MINE_SHARD_SPEC" ]; then
  DONE="$NB.enc.$SHARD_TAG.done"
  if [ -f "$DONE" ]; then echo "== [mine shard $MINE_SHARD_SPEC] already encoded, skip"
  else
    echo "== [mine shard $MINE_SHARD_SPEC] START $(date +%T)"
    MINE_OUT="$NB" MINE_SHARD="$MINE_SHARD_SPEC" SCA_P2_NEIGHBOURS=unused \
      launch "$RUN/mine.shard_$SHARD_TAG.log" 9813 scripts/mine_hard_negatives.py --config "$CFG" --output_dir "$RUN/mine_$SHARD_TAG" \
      || { echo "== [mine shard $MINE_SHARD_SPEC] FAILED" >&2; exit 1; }
    [ -f "$DONE" ] || { echo "== [mine shard $MINE_SHARD_SPEC] FAILED: no completion marker" >&2; exit 1; }
    echo "== [mine shard $MINE_SHARD_SPEC] OK $(date +%T)"
  fi
  grep -h '\[MINE\] rate\|\[MINE\] shard' "$RUN/mine.shard_$SHARD_TAG.log" 2>/dev/null | sed 's/^.*INFO - [^ ]* -  *//'
else
  echo "== [mine] START $(date +%T)${MINE_MERGE_N:+  (ranking from $MINE_MERGE_N encoded shards)}"
  MINE_OUT="$NB" MINE_MERGE="${MINE_MERGE_N:-0}" SCA_P2_NEIGHBOURS=unused \
    launch "$RUN/mine.log" 9813 scripts/mine_hard_negatives.py --config "$CFG" --output_dir "$RUN/mine" \
    || { echo "== [mine] FAILED" >&2; exit 1; }
  [ -f "$NB" ] || { echo "== [mine] FAILED: no neighbour file" >&2; exit 1; }
  echo "== [mine] OK $(date +%T)"
fi
grep -h '\[MINE\] [0-9]' "$RUN/mine.log" 2>/dev/null | sed 's/^.*INFO - [^ ]* -  *//'

# ---- 3. fine-tune the reranker, one epoch, final checkpoint
SEG_MIN="${P2_SEGMENT_MINUTES:-}"
if ! has_stage train; then echo "== [train] not in this job"
elif [ ! -f "$RUN/.trained" ]; then
  [ -f "$NB" ] || { echo "FATAL: [train] needs the mined neighbours ($NB); run the mine stage first" >&2; exit 2; }
  RESUME=""
  if [ -n "$SEG_MIN" ] && [ -f "$RUN/ckpt/segment.json" ] && ls "$RUN"/ckpt/optimizer_step_*.pt >/dev/null 2>&1; then
    RESUME="--resume"; echo "== [train] RESUME $(date +%T)  previous segment: $(cat "$RUN/ckpt/segment.json")"
  else
    echo "== [train] START $(date +%T)${SEG_MIN:+  (in segments of $SEG_MIN min)}"
    rm -f "$RUN"/ckpt/*.pt "$RUN"/ckpt/segment.json
  fi
  TLOG="$RUN/train.$(( $(ls "$RUN"/train.*.log 2>/dev/null | wc -l) + 1 )).log"
  # shellcheck disable=SC2086
  SCA_SEGMENT_MINUTES="$SEG_MIN" SCA_P2_NEIGHBOURS="$NB" launch "$TLOG" 9814 ./run.py --config "$CFG" --output_dir "$RUN" $RESUME \
    || { echo "== [train] FAILED" >&2; exit 1; }
  grep -h '\[RERANK-ONLY\]\|\[HARD-BATCH\]\|\[SAVE\]\|\[SEGMENT\]\|\[SPEED\]' "$TLOG" \
    | sed 's/^.*INFO - [^ ]* -  *//' | awk '!/\[SPEED\]/ || ++n % 8 == 1'
  if grep -q '\[SAVE\] final checkpoint' "$TLOG" && ls "$RUN"/ckpt/model_step_*.pt >/dev/null 2>&1; then
    touch "$RUN/.trained"
    echo "== [train] OK $(date +%T): training finished"
  elif [ -n "$SEG_MIN" ] && grep -q '\[SEGMENT\] stopped at step' "$TLOG" && [ -f "$RUN/ckpt/segment.json" ]; then
    echo "== [train] SEGMENT DONE $(date +%T): training not finished yet, the next train job continues"
  else
    echo "== [train] FAILED: neither a final checkpoint nor a saved segment" >&2; exit 1
  fi
else echo "== [train] already done, skip"; fi

rc_all=0
if has_stage eval; then
  [ -f "$RUN/.trained" ] && ls "$RUN"/ckpt/model_step_*.pt >/dev/null 2>&1 \
    || { echo "FATAL: [eval] needs the fine-tuned reranker ($RUN/.trained); run the train stage first" >&2; exit 2; }
  P2_CKPT="$(ls "$RUN"/ckpt/model_step_*.pt | sort -V | tail -1)"
  echo "phase-2 final checkpoint: $P2_CKPT"
  # ---- 4. evaluate: five benchmarks, 8 frames, the reported configs
  for bench in msrvtt didemo activitynet vatex audiocaps; do
    run_cell "$EVAL/sca_rerank_fs8_$bench" "$(cfg_for sca "$bench" fs8)" "$P2_CKPT" || rc_all=1
  done
  # ---- 5. the candidate lists must not have moved, then the table
  python3 scripts/summarize_rerank_fix.py --out experiments/results/valid/rerank_fix.txt || rc_all=1
else echo "== [eval] not in this job"; fi
echo "EXIT=$rc_all DONE $(date +%T)"
exit $rc_all
