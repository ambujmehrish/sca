#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --job-name=count_params
#SBATCH -o ./slurm_scripts/logs/count_params_%j.out
#SBATCH -e ./slurm_scripts/logs/count_params_%j.out
# Read-only, CPU-only: how many parameters each row of Table 1 trains, measured from the
# checkpoints that are evaluated (scripts/count_trained_params.py).
#   -> experiments/results/valid/trained_params.json
# SCALAR is the fixed model's final checkpoint; GRAM, PMRL and BaryBind are the checkpoints
# behind their rows. A checkpoint that is missing is recorded as missing, not estimated.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ -f "$MODELS_DIR/env.sh" ] && source "$MODELS_DIR/env.sh"
mkdir -p slurm_scripts/logs experiments/results/valid

SCALAR_DIR="${SCALAR_CKPT_DIR:-workdir_pretrain/fixed_t9_qweight_only/ckpt}"
GRAM="${GRAM_RELEASED_CKPT:-}"
PMRL="${PMRL_CKPT:-$WORK_ROOT/pmrl_weights/model_ckpts/pmrl_base.pt}"
BARY="${BB_CKPT:-}"
# the full fine-tune of SCALAR, once trained (no adapters: every tensor of its checkpoint trains)
FULLFT_DIR="${FULLFT_CKPT_DIR:-workdir_pretrain/fixed_h2_full_ft/ckpt}"
FULLFT=$(ls "$FULLFT_DIR"/model_step_*.pt 2>/dev/null | sort -V | tail -1)
echo "SCALAR   : $SCALAR_DIR"
echo "GRAM     : ${GRAM:-NOT SET (GRAM_RELEASED_CKPT)}"
echo "PMRL     : $PMRL"
echo "BaryBind : ${BARY:-NOT SET (BB_CKPT)}"

python3 scripts/count_trained_params.py --scalar "$SCALAR_DIR" \
  --all "gram=$GRAM" --all "pmrl=$PMRL" --all "barybind=$BARY" \
  ${FULLFT:+--all "scalar_fullft=$FULLFT"}
rc=$?
echo "count_trained_params exit $rc"
exit $rc
