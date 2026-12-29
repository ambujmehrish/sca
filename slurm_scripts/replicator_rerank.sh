#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=rr_replicator
#SBATCH -o ./slurm_scripts/logs/rr_replicator_%j.out
#SBATCH -e ./slurm_scripts/logs/rr_replicator_%j.out
# Read-only, CPU, no model run: replicator-dynamics / consensus reranking on the saved score
# matrices of SCALAR, GRAM and VAST (scripts/replicator_rerank.py): candidates that support or
# compete with their look-alikes, and scorers weighted by agreement with the consensus.
# Test queries: go/no-go only.
#   -> experiments/results/harvest/replicator_rerank.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
python3 scripts/replicator_rerank.py
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
