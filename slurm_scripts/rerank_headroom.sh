#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=rr_headroom
#SBATCH -o ./slurm_scripts/logs/rr_headroom_%j.out
#SBATCH -e ./slurm_scripts/logs/rr_headroom_%j.out
# Read-only, CPU, no model run: from the saved score matrices of SCALAR, GRAM and VAST, how often
# the reranker breaks a correct first-stage answer, how often it fixes a wrong one, the ceiling
# of any method that chooses between the two, and R@1 when the first stage is trusted on its
# most confident queries (scripts/rerank_headroom.py). Test queries: go/no-go only.
#   -> experiments/results/harvest/rerank_headroom.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
python3 scripts/rerank_headroom.py
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
