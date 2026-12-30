#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p boost_usr_prod
#SBATCH --qos=normal
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --job-name=rr_premise1
#SBATCH -o ./slurm_scripts/logs/rr_premise1_%j.out
#SBATCH -e ./slurm_scripts/logs/rr_premise1_%j.out
# The reranker premise test (slurm_scripts/rerank_premise.sh, same script, same 500 clips, same
# report) on ONE GPU: a whole 4-GPU node waited more than a day in the queue on 29-30 Dec while
# single-GPU jobs started within hours. About the same GPU-hours, four times the wall time.
#   -> experiments/results/harvest/rerank_premise.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
[ "${SLURM_GPUS_ON_NODE:-1}" = 1 ] || { echo "FATAL: this variant is for one GPU, got ${SLURM_GPUS_ON_NODE}" >&2; exit 2; }
export SLURM_GPUS_ON_NODE=1
bash slurm_scripts/rerank_premise.sh
