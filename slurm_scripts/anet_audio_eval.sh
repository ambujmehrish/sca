#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --job-name=anetaudio
#SBATCH --array=0-2
#SBATCH -o ./slurm_scripts/logs/anetaudio_%A_%a.out
#SBATCH -e ./slurm_scripts/logs/anetaudio_%A_%a.out
# Evaluation only. ActivityNet, 8 frames, on the test clips that have an audio file: the set
# PMRL's and BaryBind's own loaders keep (their protocol; 4,684 of the 4,916 clips). SCALAR
# (fixed, final step), GRAM and VAST are scored here on exactly that set, same checkpoints and
# settings as their Table 1 cells otherwise, so all five methods can be compared on one set.
# Array: 0 SCALAR, 1 GRAM, 2 VAST -> workdir/anet_audio/<model>_fs8_activitynet
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh" || { echo "FATAL: prefetch first" >&2; exit 1; }
export WANDB_MODE=offline GRAM_MP_CTX=forkserver PYTHONUNBUFFERED=1
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/cell_done.sh" || { echo "FATAL: cannot source scripts/cell_done.sh" >&2; exit 2; }
command -v cell_is_done >/dev/null || {
  echo "FATAL: sourced scripts/cell_done.sh but cell_is_done is not defined." >&2; exit 2; }
export T9_ARM="workdir_pretrain/fixed_t9_qweight_only"      # the reported SCALAR run
# shellcheck source=/dev/null
source "$CODE_DIR/scripts/parity_common.sh" || exit 2
mkdir -p slurm_scripts/logs workdir/anet_audio
python3 scripts/make_activitynet_subsets.py --audio || { echo "FATAL: cannot build the matched-audio subset" >&2; exit 2; }

MODELS=(sca gram vast)
MODEL="${MODELS[${SLURM_ARRAY_TASK_ID:-${1:-}}]:-}"
[ -n "$MODEL" ] || { echo "FATAL: array index must be 0 (sca), 1 (gram) or 2 (vast)" >&2; exit 2; }
check_ckpt "$MODEL" || exit 2
CKPT=$(ckpt_for "$MODEL")
CLS=$MODEL; [ "$CLS" = vast ] && CLS=gram                    # VAST is scored through the GRAM class
run_cell "workdir/anet_audio/${MODEL}_fs8_activitynet" "benchmark_eval/configs_anet_audio/${CLS}_activitynet.json" "$CKPT"
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
