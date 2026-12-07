#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=analyze_dumps
#SBATCH -o ./slurm_scripts/logs/analyze_dumps_%j.out
#SBATCH -e ./slurm_scripts/logs/analyze_dumps_%j.out
# Read-only, CPU-only: rerank depth and paired tests from the score matrices the evaluations
# saved (scripts/analyze_dumps.py). No model is run.
#   -> experiments/results/valid/analysis.json and analysis.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
mkdir -p slurm_scripts/logs experiments/results/valid
python3 scripts/analyze_dumps.py
rc=$?
echo "analyze_dumps exit $rc"
exit $rc
