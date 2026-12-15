#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=bbauth
#SBATCH --array=0-1
#SBATCH -o ./slurm_scripts/logs/bbauth_%A_%a.out
#SBATCH -e ./slurm_scripts/logs/bbauth_%A_%a.out
# BaryBind's released checkpoint, run by BaryBind's own code, on our annotation files and media.
#
#   index 0  fs8   8 test frames on every benchmark (our protocol)
#   index 1  fsbb  BaryBind's test frames: MSR-VTT 8, DiDeMo 32, ActivityNet 32, VATEX 16, AudioCaps 8
#
# Setup, once, on a login node:
#   git clone --depth 1 https://github.com/xl-tang3/BaryBind "$WORK/barybind"
#   gdown --folder https://drive.google.com/drive/folders/1poY_-gGBng8XDNsUGXqntQbWaRC-PpWU -O <dir>
#
# The released folder holds a bare T-VA checkpoint (barybindTVA.pt), no log/hps.json, so it is
# loaded with their --checkpoint option and scored as T-VA on every benchmark (BB_TASK=ret%tva).
# Their loader uses strict=False; a run whose log reports missing keys is marked FAILED.
#
#   BB_CKPT=<dir>/barybindTVA.pt BB_TASK=ret%tva sbatch slurm_scripts/barybind_authors.sh
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh" \
  || { echo "FATAL: $MODELS_DIR/env.sh not found -- run scripts/prefetch_models.py first" >&2; exit 1; }
export WANDB_MODE=offline GRAM_MP_CTX=forkserver PYTHONUNBUFFERED=1
HELPER="${CODE_DIR:-.}/scripts/cell_done.sh"
# shellcheck source=/dev/null
source "$HELPER" || { echo "FATAL: cannot source $HELPER" >&2; exit 2; }
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/exit_watch.sh" || { echo "FATAL: cannot source scripts/exit_watch.sh" >&2; exit 2; }
command -v cell_is_done >/dev/null || {
  echo "FATAL: sourced scripts/cell_done.sh but cell_is_done is not defined." >&2; exit 2; }
mkdir -p slurm_scripts/logs

FRAMESETS=(fs8 fsbb)
IDX="${SLURM_ARRAY_TASK_ID:-${1:-}}"
FS="${FRAMESETS[$IDX]:-}"
[ -n "$FS" ] || { echo "FATAL: array index '$IDX' is not 0 (fs8) or 1 (fsbb)" >&2; exit 2; }

BB_ROOT="${BARYBIND_ROOT:-$WORK_ROOT/barybind}"
[ -f "$BB_ROOT/run.py" ] && [ -f "$BB_ROOT/config/barybind/default_model_cfg.json" ] || {
  echo "FATAL: $BB_ROOT is not a BaryBind checkout (see the setup lines at the top)" >&2; exit 2; }
: "${BB_CKPT:?set BB_CKPT to the released checkpoint file (barybindTVA.pt)}"
[ -f "$BB_CKPT" ] || { echo "FATAL: $BB_CKPT not found" >&2; exit 2; }
BB_TASK="${BB_TASK:-}"
echo "BaryBind code : $BB_ROOT @ $(git -C "$BB_ROOT" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "BaryBind ckpt : $BB_CKPT   task override: ${BB_TASK:-none (our per-benchmark tasks)}"

# their repo omits the vendored caption-eval package and the encoder weights; link ours in
link_dep() {
  local dst="$BB_ROOT/$1" src="$CODE_DIR/$1"
  [ -e "$src" ] || { echo "FATAL: $src missing" >&2; return 1; }
  if [ -L "$dst" ] && [ ! -e "$dst" ]; then rm -f "$dst"; fi
  [ -e "$dst" ] || ln -s "$src" "$dst" || { echo "FATAL: cannot link $1 into $BB_ROOT" >&2; return 1; }
  [ -e "$dst" ] || { echo "FATAL: $dst does not resolve" >&2; return 1; }
}
# their repo ships an incomplete evaluation_tools/ (no pycocoevalcap/tokenizer/ptbtokenizer.py):
# link in only the files it lacks, from ours; theirs are never touched
if [ -d "$BB_ROOT/evaluation_tools" ] && [ ! -L "$BB_ROOT/evaluation_tools" ]; then
  ( cd "$CODE_DIR/evaluation_tools" && find . \( -name __pycache__ -o -name 'tmp*' \) -prune -o \( -type f -o -type l \) -print ) \
    | while read -r rel; do
        rel=${rel#./}; dst="$BB_ROOT/evaluation_tools/$rel"
        [ -e "$dst" ] && continue
        mkdir -p "$(dirname "$dst")" && ln -s "$CODE_DIR/evaluation_tools/$rel" "$dst" && echo "linked evaluation_tools/$rel (their copy lacks it)"
      done
else
  link_dep evaluation_tools || exit 2
fi
# their repo commits pretrained_weights/ holding only a .gitignore ('*'): link our encoder
# folders inside it (ignored by that .gitignore, so their checkout stays clean)
if [ -d "$BB_ROOT/pretrained_weights" ] && [ ! -L "$BB_ROOT/pretrained_weights" ]; then
  for sub in clip beats bert; do
    dst="$BB_ROOT/pretrained_weights/$sub"
    [ -L "$dst" ] && [ ! -e "$dst" ] && rm -f "$dst"
    [ -e "$dst" ] || ln -s "$CODE_DIR/pretrained_weights/$sub" "$dst" \
      || { echo "FATAL: cannot link pretrained_weights/$sub into $BB_ROOT" >&2; exit 2; }
  done
else
  link_dep pretrained_weights || exit 2
fi
for f in clip/EVA01_CLIP_g_14_psz14_s11B.pt beats/BEATs_iter3_plus_AS2M.pt bert/bert-base-uncased; do
  [ -e "$BB_ROOT/pretrained_weights/$f" ] || { echo "FATAL: encoder weight $f missing under pretrained_weights" >&2; exit 2; }
done
export PYTHONPATH="$BB_ROOT${PYTHONPATH:+:$PYTHONPATH}"
( cd "$BB_ROOT" && PYTHONDONTWRITEBYTECODE=1 python3 -c "from evaluation.evaluation_mm import evaluate_mm; from model import model_registry; assert 'barybind' in model_registry" ) \
  || { echo "FATAL: BaryBind's model package does not import in this environment" >&2; exit 2; }

# their checkout must be pristine apart from the links and their own run outputs
DIRTY=$(git -C "$BB_ROOT" status --porcelain -- ':!evaluation_tools' ':!pretrained_weights' \
          ':!results' ':!wandb' ':!output' ':!*__pycache__*' 2>/dev/null | head -5)
[ -z "$DIRTY" ] || { echo "FATAL: $BB_ROOT has local modifications:" >&2; echo "$DIRTY" >&2; exit 2; }

# ActivityNet test annotations without the clips too short for the sampled frames
python3 scripts/make_activitynet_subsets.py || { echo "FATAL: cannot build the ActivityNet test subsets" >&2; exit 2; }
CFG_DIR="$CODE_DIR/workdir/barybind_cfg"
python3 scripts/make_parity_configs.py barybind --out "$CFG_DIR" ${BB_TASK:+--task "$BB_TASK"} >/dev/null || exit 2

NOISE="mmco: unref short failure|number of reference frames .+ exceeds max|co located POCs unavailable|UserWarning: The default value of the antialias parameter|^  warnings.warn\($"
rc_all=0
# BB_BENCHES: benchmarks to run, in this order (default all five)
BENCHES="${BB_BENCHES:-msrvtt didemo activitynet vatex audiocaps}"
for b in $BENCHES; do
  case "$b" in msrvtt|didemo|activitynet|vatex|audiocaps) ;; *) echo "FATAL: unknown benchmark '$b' in BB_BENCHES" >&2; exit 2 ;; esac
done
for bench in $BENCHES; do
  cfg="$CFG_DIR/$FS/$bench.json"
  # BB_OUT_SUFFIX: a control cell beside the reported one (e.g. "_chunked"), never over it
  out="$CODE_DIR/workdir/parity/barybind_${FS}_${bench}${BB_OUT_SUFFIX:-}"
  cell_is_done "$out" "$cfg" && { echo "== [barybind/$FS/$bench] already done, skip"; continue; }
  mkdir -p "$out"
  echo "== [barybind/$FS/$bench] START $(date +%T)  cfg=$cfg"
  # their run.py can hang at shutdown after printing the results: end it once they are logged.
  # Their DataLoader forks its workers; here a forked worker's audio read fails ("not valid in a
  # forked process"), their AudioMapper returns None and IndexAnno raises ValueError at test.
  # run_with_forkserver.py sets the start method before their code runs (same as HyperGRAM).
  EXIT_WATCH_FATAL="OutOfMemoryError|ChildFailedError" \
  exit_watch "$out/run.log" 'evaluation--.*ret_itm' 180 -- \
    bash -c 'cd "$0" && exec "$@"' "$BB_ROOT" srun --chdir="$BB_ROOT" python3 -m torch.distributed.launch --nnodes 1 --node_rank 0 \
      --nproc_per_node "${SLURM_GPUS_ON_NODE:-4}" --master_port $((9400 + IDX * 10 + ${SLURM_JOB_ID:-$$} % 10)) \
      "$CODE_DIR/scripts/run_with_forkserver.py" ./run.py \
      --config "$cfg" --checkpoint "$BB_CKPT" --output_dir "$out" --mode testing
  rc=$?
  { grep -v -E "$NOISE" "$out/run.log" || true; } | tail -40
  # strict=False loading: any missing key means weights left at their random initialization
  miss=$(python3 - "$out/run.log" "$out"/log/log*.txt <<'PY'
import ast, os, sys
m = [l for f in sys.argv[1:] if os.path.isfile(f) for l in open(f, errors='replace') if 'missing_keys' in l]
if not m:
    print('NO missing_keys LINE'); sys.exit()
keys = ast.literal_eval(m[-1][m[-1].index('['):m[-1].rindex(']') + 1])
keys = [k for k in keys if not k.endswith('position_ids')]
print(len(keys), keys[:5])
PY
)
  echo "== [barybind/$FS/$bench] missing keys: $miss"
  if [ -n "${VOLUME_CHUNK_ROWS:-}" ] && ! grep -q "text rows at a time" "$out/run.log"; then
    echo "== [barybind/$FS/$bench] FAILED: VOLUME_CHUNK_ROWS set but the log never shows the chunked scorer" >&2
    rc=4
  fi
  subst=$(grep -cE "returns wrong (image/video|audio)" "$out/run.log" 2>/dev/null)
  echo "== [barybind/$FS/$bench] test clips replaced by the loader: ${subst:-0}"
  if [ "${subst:-0}" -gt 0 ]; then
    echo "== [barybind/$FS/$bench] FAILED: their loader replaced ${subst} test clip(s) by random ones" >&2; rc_all=1
  elif [ $rc -eq 0 ] && grep -q "ret_itm_area" "$out/run.log" && [ "${miss%% *}" = 0 ]; then
    cell_mark_done "$out" "$cfg"; echo "== [barybind/$FS/$bench] OK $(date +%T)"
  else echo "== [barybind/$FS/$bench] FAILED rc=$rc (no ret_itm_area block, or missing keys: $miss)" >&2; rc_all=1; fi
done
echo
echo "  python3 scripts/summarize_parity.py"
echo "EXIT=$rc_all DONE $(date +%T)"
exit $rc_all
