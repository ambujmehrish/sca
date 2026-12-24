#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=audit_real
#SBATCH -o ./slurm_scripts/logs/audit_real_%j.out
#SBATCH -e ./slurm_scripts/logs/audit_real_%j.out
# Read-only audit: did every training run and every evaluation use the real data, all of it?
#  1. the data-loader source each project ran (ours: the untracked upstream data/*.py; PMRL,
#     BaryBind, HyperGRAM: their checkouts) -> experiments/results/harvest/loader_src/<project>/
#     so every place that can drop, replace or fabricate an item can be read in the repo
#  2. per training run (workdir_pretrain/fixed_*): training clips loaded, and how often the
#     loader replaced an unreadable clip by a random other clip
#  3. per evaluation cell: test clips scored (last run) and test clips replaced
# Writes experiments/results/harvest/real_data_audit.txt. Changes nothing else.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
OUT=experiments/results/harvest/real_data_audit.txt
SRC=experiments/results/harvest/loader_src
mkdir -p "$SRC"
{
echo "real-data audit $(date -Is)"
echo
echo "== 1. data-loader source copied to $SRC/<project>/ (sha256)"
for pair in "sca:$CODE_DIR" "pmrl:${PMRL_ROOT:-$WORK_ROOT/pmrl}" "barybind:${BARYBIND_ROOT:-$WORK_ROOT/barybind}" \
            "hypergram:${HYPERGRAM_ROOT:-$WORK_ROOT/hypergram}"; do
  name=${pair%%:*}; root=${pair#*:}
  if [ ! -d "$root/data" ]; then echo "  $name: no data/ under $root"; continue; fi
  mkdir -p "$SRC/$name"
  # the loader itself only (dataset, readers, batching); saved as .py.txt because the results
  # collector commits text files, not code
  for f in "$root"/data/IndexAnno*.py "$root"/data/IndexSrc.py "$root"/data/loader.py \
           "$root"/data/audio_mapper.py "$root"/data/vision_mapper.py "$root"/data/__init__.py; do
    [ -f "$f" ] || continue
    cp "$f" "$SRC/$name/$(basename "$f").txt"
    echo "  $name/$(basename "$f")  $(sha256sum "$f" | cut -c1-16)"
  done
done
echo
echo "== 2. training runs: clips loaded (Create Dataset ... Len, when logged) and clips replaced"
for d in workdir_pretrain/fixed_*; do
  [ -d "$d" ] || continue
  logs=$(ls "$d"/train_run.*.log 2>/dev/null)
  if [ -z "$logs" ]; then echo "  $d: no train_run log"; continue; fi
  # shellcheck disable=SC2086
  sizes=$(grep -h 'Create Dataset' $logs | grep -oE '[a-z0-9_]+ Success(\. Len [0-9]+)?' | sort | uniq -c | tr '\n' ';')
  # shellcheck disable=SC2086
  rep=$(cat $logs | grep -c 'returns wrong')
  echo "  $d: replaced ${rep}; datasets: ${sizes:-none logged}"
done
echo
echo "== 3. evaluation cells: test clips scored (last logged size) and test clips replaced"
for d in workdir/fixed/* workdir/fixed/abl/* workdir/fixed/missing/* workdir/rerank_swap/own_* \
         workdir/rerank_swap/swap_* workdir/parity/* workdir/pmrl_eval/*; do
  [ -d "$d" ] || continue
  files=$(ls "$d"/log/log*.txt "$d"/run.log 2>/dev/null)
  [ -n "$files" ] || continue
  # shellcheck disable=SC2086
  size=$(grep -hoE 'Create Dataset \S+ Success\. Len [0-9]+|DataLoader over \S+: [0-9]+ items' $files | tail -1 | grep -oE '[0-9]+( items)?$')
  # shellcheck disable=SC2086
  rep=$(cat $files | grep -cE 'returns wrong (image/video|audio)')
  echo "  ${d#workdir/}: scored ${size:-NOT LOGGED}; replaced ${rep}"
done
} > "$OUT" 2>&1
cat "$OUT"
echo "AUDIT DONE"
