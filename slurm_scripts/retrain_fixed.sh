#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=retrainfix
#SBATCH -o ./slurm_scripts/logs/retrainfix_%j.out
#SBATCH -e ./slurm_scripts/logs/retrainfix_%j.out
# SCALAR retrained with the adapter fix: the same recipe as T9, launched the same way, with
# gradient checkpointing that reaches the adapters (utils/grad_checkpoint.py). Before the fix
# no LoRA run trained its vision or audio adapters, so this is the first run of the method as
# planned. Nothing else changes: config/sca/ablations/T9_qweight_only.json, --checkpointing true.
#
#   FIX_ARM          config name under config/sca/ablations/ (default T9_qweight_only)
#   FIX_SMOKE_STEPS  timing run: train only this many steps of the same recipe (no validation,
#                    no checkpoint, its own directory) and report whether every encoder's
#                    adapters receive gradient, the seconds per step, the peak GPU memory and
#                    the length that projects for the full run. Not a result.
#
# Output: workdir_pretrain/fixed_<arm>/ (a new directory; the pre-fix runs are not touched).
# The run stops at its first step unless every encoder's adapters receive gradient
# (model/lora.py::check_adapter_gradients). It resumes from its last saved step if resubmitted.
# Evaluation is a separate, evaluation-only job: slurm_scripts/eval_fixed.sh.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
: "${DATA_ROOT:?export DATA_ROOT}"
: "${WORK_ROOT:?export WORK_ROOT}"
: "${SCA_CACHE_ROOT:?export SCA_CACHE_ROOT (must hold s_star_150k.pt)}"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh" \
  || { echo "FATAL: $MODELS_DIR/env.sh not found -- run scripts/prefetch_models.py first" >&2; exit 1; }
export WANDB_MODE=offline GRAM_MP_CTX=forkserver PYTHONUNBUFFERED=1
mkdir -p slurm_scripts/logs
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/cell_done.sh" || { echo "FATAL: cannot source scripts/cell_done.sh" >&2; exit 2; }
command -v claim_outdir >/dev/null || {
  echo "FATAL: sourced scripts/cell_done.sh but claim_outdir is not defined." >&2; exit 2; }
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/exit_watch.sh" || { echo "FATAL: cannot source scripts/exit_watch.sh" >&2; exit 2; }

ARM="${FIX_ARM:-T9_qweight_only}"
CFG="config/sca/ablations/${ARM}.json"
[ -f "$CFG" ] || { echo "FATAL: no config $CFG" >&2; exit 2; }
OUT="workdir_pretrain/fixed_$(echo "$ARM" | tr 'A-Z' 'a-z')"
SMOKE="${FIX_SMOKE_STEPS:-}"
if [ -n "$SMOKE" ]; then
  case "$SMOKE" in *[!0-9]*) echo "FATAL: FIX_SMOKE_STEPS='$SMOKE' is not a step count" >&2; exit 2 ;; esac
  [ "$SMOKE" -ge 75 ] || { echo "FATAL: FIX_SMOKE_STEPS=$SMOKE: at least 75 steps are needed for two speed readings" >&2; exit 2; }
  OUT="workdir_pretrain/fixed_smoke_$(echo "$ARM" | tr 'A-Z' 'a-z')"
  rm -rf "$OUT"                      # a timing run keeps nothing; never the real run's directory
fi
mkdir -p "$OUT"
claim_outdir "$OUT" || exit 2
python3 -c "
import sys
sys.path.insert(0, '.')
import inspect, utils.grad_checkpoint as g
assert \"setdefault('use_reentrant', False)\" in inspect.getsource(g), 'adapter fix missing'
print('adapter fix present: utils/grad_checkpoint.py')" || { echo "FATAL: this checkout does not have the adapter fix" >&2; exit 2; }
[ -f "$SCA_CACHE_ROOT/s_star_150k.pt" ] || { echo "FATAL: $SCA_CACHE_ROOT/s_star_150k.pt missing" >&2; exit 2; }

RESUME=""
FULL_CFG="$CFG"
if [ -n "$SMOKE" ]; then
  # the same config with the step count cut and validation off; everything else untouched
  CFG="$OUT/cfg_smoke.json"
  python3 scripts/project_run_length.py --make-smoke-config "$FULL_CFG" "$CFG" "$SMOKE" || exit 2
  echo "SMOKE: $SMOKE steps of $FULL_CFG -> $CFG (no validation, no checkpoint)"
elif ls "$OUT"/ckpt/optimizer_step_*.pt >/dev/null 2>&1; then
  RESUME="--resume"; echo "RESUME: $OUT has an optimizer checkpoint -> continue"
else
  echo "FRESH: $OUT"
fi
echo "arm    : $ARM"
echo "config : $CFG"
echo "outdir : $OUT"
echo "START=$(date +%T)"

LOG="$OUT/train_run.$(date +%m%d_%H%M).log"
# the lines that say whether the run is healthy and how long it will take, as they are written
# (the full log stays in $LOG; this job's output is what gets collected)
KEY_RE='\[LoRA\]|\[GRAD\]|\[SPEED\]|\[SAVE\]|Traceback|OutOfMemoryError|Create Dataset|returns wrong'
: > "$LOG"
( tail -n +1 -F "$LOG" 2>/dev/null | grep --line-buffered -E "$KEY_RE" | sed -u 's/^.*INFO - [^ ]* -  */  | /' ) &
TAIL_PID=$!
# shellcheck disable=SC2086
EXIT_WATCH_FATAL='Traceback \(most recent call last\)|OutOfMemoryError|ChildFailedError' \
exit_watch "$LOG" '' 0 -- \
  srun python3 -m torch.distributed.launch --nnodes 1 --node_rank 0 --nproc_per_node 4 \
    --master_port $((9900 + ${SLURM_JOB_ID:-0} % 50)) \
    ./run.py --config "$CFG" --output_dir "$OUT" --checkpointing true $RESUME
rc=$?
sleep 2; pkill -P "$TAIL_PID" 2>/dev/null; kill "$TAIL_PID" 2>/dev/null
NOISE="mmco: unref short failure|number of reference frames .+ exceeds max|co located POCs unavailable|UserWarning: The default value of the antialias parameter|^  warnings.warn\($"
{ grep -v -E "$NOISE" "$LOG" || true; } | tail -30
echo "== adapters on the first backward pass:"
grep -h '\[LoRA\] .* adapter B tensors received gradient\|\[GRAD\]' "$OUT"/train_run.*.log | sed 's/^.*INFO - [^ ]* -  *//' | sort -u
# real data only: how many training clips were loaded, and how often the upstream loader
# replaced an unreadable clip by a random other (real) clip -- recorded for every run
echo "== training data:"
grep -h 'Create Dataset' "$OUT"/train_run.*.log | sed 's/^.*INFO - [^ ]* -  *//' | sort | uniq -c
echo "training clips replaced by the loader (unreadable file): $(cat "$OUT"/train_run.*.log | grep -c 'returns wrong')"
echo "EXIT=$rc DONE $(date +%T)"
[ $rc -eq 0 ] || exit $rc
FULL_FT=$(python3 -c "import json,sys; print('yes' if json.load(open(sys.argv[1]))['model_cfg'].get('use_lora') is False else 'no')" "$FULL_CFG")
for enc in vision_encoder audio_encoder multimodal_encoder; do
  if [ "$FULL_FT" = yes ]; then
    # no adapters: the [GRAD] line must show the backbone's own tensors receiving gradient
    grep -h '\[GRAD\]' "$OUT"/train_run.*.log | grep -oE "$enc [0-9]+/[0-9]+" | grep -qvE "^$enc 0/" \
      || { echo "FATAL: no [GRAD] entry shows $enc's own tensors receiving gradient" >&2; exit 3; }
  else
    grep -h "\[LoRA\] $enc: " "$OUT"/train_run.*.log | grep -qv ": 0 of " \
      || { echo "FATAL: no log line shows $enc's adapters receiving gradient" >&2; exit 3; }
  fi
done
if [ -n "$SMOKE" ]; then
  python3 scripts/project_run_length.py "$LOG" "$FULL_CFG" || exit 3
  echo "SMOKE OK $(date +%T)"; exit 0
fi
ls "$OUT"/ckpt/model_step_*.pt >/dev/null 2>&1 || { echo "FATAL: no checkpoint in $OUT/ckpt" >&2; exit 3; }
echo "final checkpoint: $(ls "$OUT"/ckpt/model_step_*.pt | sort -V | tail -1)"
