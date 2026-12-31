#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=rerank_list
#SBATCH -o ./slurm_scripts/logs/rerank_list_%j.out
#SBATCH -e ./slurm_scripts/logs/rerank_list_%j.out
# List-wise retraining of the reranker of the reported SCALAR model (model/rerank_list.py,
# config/sca/reranker/P3_listwise.json). One configuration, final checkpoint, nothing chosen on
# a benchmark. The first stage is frozen; only the ITM head and the cross-attention adapters
# train (tensors the reported run already trained: no parameter is added).
#
#   smoke    60 training steps: the new code path runs, the right tensors get gradient
#   before   the reported model on 1,000 HELD-OUT training clips and their 50 look-alikes
#            (scripts/rerank_premise.py, clips never used as training queries)
#   train    one epoch (1,075 steps on 4 GPUs), then the weight check: every tensor outside
#            the ITM head and the cross-attention adapters must be bit-identical to the start
#   after    the retrained model on the same held-out clips and texts
#   gate     scripts/summarize_rerank_list.py --gate: short-caption R@1 up by >= 2 points and
#            long-caption-with-subtitles R@1 down by <= 2, or the job stops here
#   eval     the five benchmarks at 8 frames, final checkpoint, then the table and the check
#            that the first-stage R@1 did not move
#
#   P3_STAGES  the stages this job runs, in order (default: all six). A stage whose input is
#              missing stops with an error; a stage whose output exists is skipped.
#   P3_SEGMENT_MINUTES  the train stage stops after this many minutes, saves its exact state,
#              and the next job with the train stage resumes there (utils/segment.py).
#
# Outputs: workdir_pretrain/fixed_p3_listwise (checkpoint),
#          experiments/results/harvest/rerank_list_heldout_{before,after}.txt, rerank_list_weights.txt,
#          experiments/results/valid/rerank_list_gate.txt, rerank_list.txt,
#          workdir/fixed/sca_rerank_list_fs8_<benchmark>.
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
export T9_ARM="workdir_pretrain/fixed_$(echo "$ARM" | tr 'A-Z' 'a-z')"      # the reported model only
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/parity_common.sh" || exit 2
mkdir -p slurm_scripts/logs workdir/fixed experiments/results/harvest experiments/results/valid

STAGES="${P3_STAGES:-smoke before train after gate eval}"
for st in $STAGES; do
  case "$st" in smoke|before|train|after|gate|eval) ;; *) echo "FATAL: unknown stage '$st' in P3_STAGES" >&2; exit 2 ;; esac
done
has_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
echo "stages: $STAGES"

CFG=config/sca/reranker/P3_listwise.json
PREMISE_CFG=config/sca/reranker/P2_mined_rerank.json       # the same model, read-only scoring
RUN=workdir_pretrain/fixed_p3_listwise
SMOKE=workdir_pretrain/fixed_p3_smoke
EVAL=workdir/fixed
NB="$CODE_DIR/workdir_pretrain/fixed_p2_mined_rerank/neighbours.pt"
HELD_PER_MILLE=$(python3 -c "import json; print(json.load(open('$CFG'))['model_cfg']['rerank_holdout_per_mille'])") || exit 2
HELD_GROUPS="${P3_HELDOUT_GROUPS:-1000}"
BEFORE="$CODE_DIR/experiments/results/harvest/rerank_list_heldout_before.txt"
AFTER="$CODE_DIR/experiments/results/harvest/rerank_list_heldout_after.txt"
GATE=experiments/results/valid/rerank_list_gate.txt
FATAL_RE='Traceback \(most recent call last\)|OutOfMemoryError|ChildFailedError'
GPUS="${SLURM_GPUS_ON_NODE:-4}"
[ "$GPUS" = 4 ] || { echo "FATAL: the recipe is defined on 4 GPUs (32 clips and 12 query lists per GPU and step); got $GPUS" >&2; exit 2; }
mkdir -p "$RUN" "$SMOKE"
claim_outdir "$RUN" || exit 2

[ -f "$NB" ] || { echo "FATAL: mined neighbour file missing: $NB" >&2; exit 2; }
[ -d "$DATA_ROOT/vast27m_150k/clips" ] || { echo "FATAL: training clips missing under $DATA_ROOT/vast27m_150k" >&2; exit 2; }
check_ckpt sca || exit 2
BASE_CKPT="$(realpath "$(ckpt_for sca)")"
[ -f "$SCA_CACHE_ROOT/s_star_150k.pt" ] || { echo "FATAL: $SCA_CACHE_ROOT/s_star_150k.pt missing (the config names it)" >&2; exit 2; }
echo "start (reported SCALAR, final checkpoint): $BASE_CKPT"
echo "config                                   : $CFG"

launch() {            # launch <log> <port> <script> [args...]: one DDP run, ended on a fatal error
  local log="$1" port="$2"; shift 2
  EXIT_WATCH_FATAL="$FATAL_RE" exit_watch "$log" '' 0 -- \
    srun python3 -m torch.distributed.launch --nnodes 1 --node_rank 0 --nproc_per_node "$GPUS" \
      --master_port "$port" "$@"
  local rc=$?
  { grep -v -E "$PARITY_NOISE" "$log" || true; } | tail -25
  if [ $rc -ne 0 ]; then
    echo "---- first traceback in $log"
    awk '/Traceback \(most recent call last\)/ {p=1} p {print; n++} n>=70 {exit}' "$log" | cut -c1-300
  fi
  return $rc
}

heldout() {           # heldout <checkpoint> <report> <log>: the premise test on the held-out clips
  local ckpt="$1" out="$2" log="$3"
  rm -f "$out" "$out".r*
  SCA_P2_INIT="$ckpt" SCA_P2_NEIGHBOURS=unused PREMISE_NB="$NB" PREMISE_OUT="$out" \
    PREMISE_HELDOUT="$HELD_PER_MILLE" PREMISE_GROUPS="$HELD_GROUPS" PREMISE_SEED=0 \
    launch "$log" 9831 scripts/rerank_premise.py --config "$PREMISE_CFG" --output_dir "$RUN/premise_out" \
    || return 1
  [ -s "$out" ] || { echo "no report at $out" >&2; return 1; }
  cat "$out"
}

# ---- 1. smoke: 60 steps of the new training path
if ! has_stage smoke; then echo "== [smoke] not in this job"
elif [ ! -f "$SMOKE/.ok" ]; then
  echo "== [smoke] START $(date +%T)"
  rm -rf "$SMOKE"/ckpt
  python3 - "$CFG" "$SMOKE/cfg.json" <<'PY' || exit 2
import json, sys
c = json.load(open(sys.argv[1]))
t = c['data_cfg']['train'][0]
t.pop('epoch'); t['steps'] = 60; t['epoch'] = 0
json.dump(c, open(sys.argv[2], 'w'), indent=1)
PY
  SCA_P2_INIT="$BASE_CKPT" SCA_P2_NEIGHBOURS="$NB" \
    launch "$SMOKE/train.log" 9832 ./run.py --config "$SMOKE/cfg.json" --output_dir "$SMOKE" \
    || { echo "== [smoke] FAILED: training" >&2; exit 1; }
  grep -h '\[RERANK-ONLY\]\|\[RERANK-LIST\]\|\[HARD-BATCH\]\|\[SPEED\]\|\[GRAD\]\|\[LoRA\] multimodal' "$SMOKE/train.log" \
    | sed 's/^.*INFO - [^ ]* -  *//' | sort -u | cut -c1-400
  grep -q '\[RERANK-LIST\] step' "$SMOKE/train.log" && ls "$SMOKE"/ckpt/model_step_*.pt >/dev/null 2>&1 \
    || { echo "== [smoke] FAILED: no list-wise step was logged or no final checkpoint" >&2; exit 1; }
  python3 scripts/check_rerank_list_ckpt.py "$BASE_CKPT" "$(ls "$SMOKE"/ckpt/model_step_*.pt | sort -V | tail -1)" \
    || { echo "== [smoke] FAILED: the weight check" >&2; exit 1; }
  rm -f "$SMOKE"/ckpt/*.pt; touch "$SMOKE/.ok"
  echo "== [smoke] OK $(date +%T)"
else echo "== [smoke] already done, skip"; fi

# ---- 2. held-out clips, before
if ! has_stage before; then echo "== [before] not in this job"
elif [ -s "$BEFORE" ]; then echo "== [before] already done, skip"
else
  echo "== [before] START $(date +%T)"
  heldout "$BASE_CKPT" "$BEFORE" "$RUN/heldout_before.log" || { echo "== [before] FAILED" >&2; exit 1; }
  echo "== [before] OK $(date +%T)"
fi

# ---- 3. train: one epoch, final checkpoint
SEG_MIN="${P3_SEGMENT_MINUTES:-}"
if ! has_stage train; then echo "== [train] not in this job"
elif [ ! -f "$RUN/.trained" ]; then
  RESUME=""
  if [ -n "$SEG_MIN" ] && [ -f "$RUN/ckpt/segment.json" ] && ls "$RUN"/ckpt/optimizer_step_*.pt >/dev/null 2>&1; then
    RESUME="--resume"; echo "== [train] RESUME $(date +%T)  previous segment: $(cat "$RUN/ckpt/segment.json")"
  else
    echo "== [train] START $(date +%T)${SEG_MIN:+  (in segments of $SEG_MIN min)}"
    rm -f "$RUN"/ckpt/*.pt "$RUN"/ckpt/segment.json
  fi
  TLOG="$RUN/train.$(( $(ls "$RUN"/train.*.log 2>/dev/null | wc -l) + 1 )).log"
  # shellcheck disable=SC2086
  SCA_SEGMENT_MINUTES="$SEG_MIN" SCA_P2_INIT="$BASE_CKPT" SCA_P2_NEIGHBOURS="$NB" \
    launch "$TLOG" 9833 ./run.py --config "$CFG" --output_dir "$RUN" $RESUME \
    || { echo "== [train] FAILED" >&2; exit 1; }
  grep -h '\[RERANK-ONLY\]\|\[RERANK-LIST\]\|\[HARD-BATCH\]\|\[SAVE\]\|\[SEGMENT\]\|\[GRAD\]' "$TLOG" \
    | sed 's/^.*INFO - [^ ]* -  *//' | awk '!/\[RERANK-LIST\] step/ || ++n % 4 == 1' | cut -c1-400
  echo "training clips replaced by the loader: $(grep -cE "$LOADER_SUBST_RE" "$TLOG")"
  if grep -q '\[SAVE\] final checkpoint' "$TLOG" && ls "$RUN"/ckpt/model_step_*.pt >/dev/null 2>&1; then
    python3 scripts/check_rerank_list_ckpt.py "$BASE_CKPT" "$(ls "$RUN"/ckpt/model_step_*.pt | sort -V | tail -1)" \
      --out experiments/results/harvest/rerank_list_weights.txt \
      || { echo "== [train] FAILED: the weight check" >&2; exit 1; }
    touch "$RUN/.trained"
    echo "== [train] OK $(date +%T): training finished"
  elif [ -n "$SEG_MIN" ] && grep -q '\[SEGMENT\] stopped at step' "$TLOG" && [ -f "$RUN/ckpt/segment.json" ]; then
    echo "== [train] SEGMENT DONE $(date +%T): training not finished yet, the next train job continues"
    echo "EXIT=0 DONE $(date +%T)"; exit 0
  else
    echo "== [train] FAILED: neither a final checkpoint nor a saved segment" >&2; exit 1
  fi
else echo "== [train] already done, skip"; fi

need_trained() {
  [ -f "$RUN/.trained" ] && ls "$RUN"/ckpt/model_step_*.pt >/dev/null 2>&1 \
    || { echo "FATAL: [$1] needs the retrained reranker ($RUN/.trained); run the train stage first" >&2; exit 2; }
  P3_CKPT="$(realpath "$(ls "$RUN"/ckpt/model_step_*.pt | sort -V | tail -1)")"
}

# ---- 4. held-out clips, after
if ! has_stage after; then echo "== [after] not in this job"
elif [ -s "$AFTER" ]; then echo "== [after] already done, skip"
else
  need_trained after
  echo "== [after] START $(date +%T)  checkpoint $P3_CKPT"
  heldout "$P3_CKPT" "$AFTER" "$RUN/heldout_after.log" || { echo "== [after] FAILED" >&2; exit 1; }
  echo "== [after] OK $(date +%T)"
fi

# ---- 5. the gate: decided on held-out training clips, before any benchmark is read
if has_stage gate || has_stage eval; then
  [ -s "$BEFORE" ] && [ -s "$AFTER" ] || { echo "FATAL: [gate] needs both held-out reports" >&2; exit 2; }
  if python3 scripts/summarize_rerank_list.py --gate "$BEFORE" "$AFTER" --out "$GATE"; then
    echo "== [gate] PASSED"
  else
    echo "== [gate] NOT PASSED: no benchmark is evaluated with this checkpoint"
    echo "EXIT=0 DONE $(date +%T)"; exit 0
  fi
fi

rc_all=0
if has_stage eval; then
  need_trained eval
  echo "retrained reranker, final checkpoint: $P3_CKPT"
  # ---- 6. five benchmarks, 8 frames, the reported configs; then the table and the stage-1 check
  for bench in msrvtt didemo activitynet vatex audiocaps; do
    run_cell "$EVAL/sca_rerank_list_fs8_$bench" "$(cfg_for sca "$bench" fs8)" "$P3_CKPT" \
      SCA_DUMP_RERANK="$CODE_DIR/$EVAL/sca_rerank_list_fs8_$bench/dumps" || rc_all=1
  done
  python3 scripts/summarize_rerank_list.py --table --out experiments/results/valid/rerank_list.txt || rc_all=1
else echo "== [eval] not in this job"; fi
echo "EXIT=$rc_all DONE $(date +%T)"
exit $rc_all
