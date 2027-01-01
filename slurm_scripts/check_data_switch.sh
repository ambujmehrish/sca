#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=data_switch
#SBATCH -o ./slurm_scripts/logs/data_switch_%j.out
#SBATCH -e ./slurm_scripts/logs/data_switch_%j.out
# CPU, read-only except for one symbolic link inside the copy on WORK. Checks that the preserved
# copies (test clips on $WORK_ROOT/sca_data, training set on the IscrC_HYMISS work area) hold
# every file the reranker training and the five evaluations read under DATA_ROOT, with the same
# sizes as on scratch (scripts/check_data_switch.py). Nothing on scratch is touched and no
# setting is changed; it prints the one line for sca_env.rc.
#   -> experiments/results/harvest/data_switch_check.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
: "${WORK_ROOT:?WORK_ROOT is not set}" "${DATA_ROOT:?DATA_ROOT is not set}"
python3 scripts/make_activitynet_subsets.py || exit 2
python3 scripts/check_data_switch.py \
  --new-root "$WORK_ROOT/sca_data/Multimodal_HyperGraph_Dataset" \
  --link-train "${PRESERVE_TRAIN_DEST:-/leonardo_work/IscrC_HYMISS/sca_data}/Multimodal_HyperGraph_Dataset/vast27m_150k" \
  --report experiments/results/harvest/data_switch_check.txt
rc=$?
echo "== what else the jobs read from scratch (age in days; scratch deletes at about 40)"
for p in workdir_pretrain/fixed_t9_qweight_only/ckpt workdir_pretrain/fixed_p2_mined_rerank/neighbours.pt \
         "${SCA_CACHE_ROOT:-}/s_star_150k.pt" "${CONDA_PREFIX:-/leonardo_scratch/fast/AIFAC_S07_041/conda_envs/sca}/bin/python"; do
  r=$(realpath "$p" 2>/dev/null) || { echo "  missing: $p"; continue; }
  f=$(find "$r" -maxdepth 1 -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | head -1)
  [ -n "$f" ] && echo "  $(( ( $(date +%s) - ${f%%.*} ) / 86400 )) days  ${f#* }"
done
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
