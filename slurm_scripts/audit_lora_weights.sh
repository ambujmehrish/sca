#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=audit_lora
#SBATCH -o ./slurm_scripts/logs/audit_lora_%j.out
#SBATCH -e ./slurm_scripts/logs/audit_lora_%j.out
# Read-only, CPU-only: are the LoRA adapters of the trained T9 checkpoints still at their zero
# initialisation, and are the encoders bit-identical to the VAST checkpoint they started from?
# (scripts/audit_lora_weights.py) -> experiments/results/harvest/lora_weights.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
INIT="$WORK_ROOT/GRAM/code/pretrained_models/VAST_foundation/pretrain_vast/ckpt/model_step_204994.pt"
[ -f "$INIT" ] || { echo "FATAL: $INIT not found" >&2; exit 2; }
CKPTS=()
for arm in t9_qweight_only s1_t9_seed51 s2_t9_seed52; do
  c=$(ls workdir_pretrain/$arm/ckpt/model_step_*.pt 2>/dev/null | sort -V | tail -1)
  [ -n "$c" ] && CKPTS+=("$c") || echo "no checkpoint for $arm"
done
[ ${#CKPTS[@]} -gt 0 ] || { echo "FATAL: no T9 checkpoint found" >&2; exit 2; }
python3 scripts/audit_lora_weights.py --init "$INIT" --out experiments/results/harvest/lora_weights.txt "${CKPTS[@]}"
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
