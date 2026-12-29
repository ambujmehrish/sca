#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=rr_trainaudit
#SBATCH -o ./slurm_scripts/logs/rr_trainaudit_%j.out
#SBATCH -e ./slurm_scripts/logs/rr_trainaudit_%j.out
# Read-only, CPU, no model run, no test data: what the reranker would be trained on
# (scripts/reranker_train_audit.py). Caption fields and their lengths next to the benchmarks'
# train-split query lengths; clips per source video; and, for the look-alikes mined on 5 Dec,
# how many are other segments of the same source video and how much their captions overlap.
#   -> experiments/results/harvest/reranker_train_audit.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
python3 scripts/reranker_train_audit.py \
  --train "$DATA_ROOT/vast27m_150k/annotations150k.json" \
  --neighbours "$CODE_DIR/workdir_pretrain/fixed_p2_mined_rerank/neighbours.pt" \
  --bench-root "$CODE_DIR/datasets/annotations"
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
