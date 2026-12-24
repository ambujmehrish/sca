#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --job-name=data_age
#SBATCH -o ./slurm_scripts/logs/data_age_%j.out
#SBATCH -e ./slurm_scripts/logs/data_age_%j.out
# Read-only: how big and how old is everything on scratch that the experiments read?
# Leonardo scratch deletes files about 40 days after they were written/last used. Lists, per
# directory: files, total size, oldest and newest modification time, oldest and newest access
# time -- for (1) every media/annotation directory the training and evaluation configs read,
# (2) our own run directories (checkpoints, score dumps), and the space left on $WORK.
# Only directory listings and file metadata are read: no file is opened, copied or changed.
# Writes experiments/results/harvest/data_age.txt.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
OUT=experiments/results/harvest/data_age.txt
mkdir -p "$(dirname "$OUT")"
summ() {   # summ <label> <dir-or-file>
  local p="$1"
  if [ ! -e "$p" ]; then printf '  %-70s MISSING\n' "$p"; return; fi
  find -L "$p" -type f -printf '%s %T@ %A@\n' 2>/dev/null | awk -v p="$p" '
    { n++; s+=$1; if (n==1||$2<mo) mo=$2; if ($2>mn) mn=$2; if (n==1||$3<ao) ao=$3; if ($3>an) an=$3 }
    END { if (!n) { printf "  %-70s EMPTY\n", p; exit }
          printf "  %-70s %8d files %8.1f GiB  modified %s .. %s  accessed %s .. %s\n", p, n, s/2^30,
            strftime("%Y-%m-%d", mo), strftime("%Y-%m-%d", mn), strftime("%Y-%m-%d", ao), strftime("%Y-%m-%d", an) }'
}
{
echo "data age audit $(date -Is)   (today minus 40 days: $(date -d '40 days ago' +%Y-%m-%d))"
echo
echo "== 1. directories and annotation files the configs read"
python3 - <<'PY' | sort -u | while IFS= read -r p; do summ "$p"; done
import glob, json, os
paths = set()
def add(e):
    for k in ('vision', 'audio', 'txt', 'subtitle', 'depth'):
        v = e.get(k)
        if isinstance(v, str) and v:
            v = os.path.expandvars(v)
            if '$' not in v:
                paths.add(v if os.path.isabs(v) else os.path.join(os.getcwd(), v))
for f in ['config/sca/pretrain_cfg/sca_paper.json'] + sorted(glob.glob('benchmark_eval/configs_qweight/sca_*.json')) \
        + sorted(glob.glob('benchmark_eval/configs_e1/gram_*.json')):
    c = json.load(open(f))
    for split in ('train', 'val'):
        for e in c.get('data_cfg', {}).get(split, []):
            add(e)
print('\n'.join(sorted(paths)))
PY
echo
echo "== 2. our own files on scratch"
for d in workdir_pretrain/fixed_*/ckpt; do summ "$(readlink -f "$d")"; done
summ "$(readlink -f workdir/rerank_swap/dumps 2>/dev/null || echo workdir/rerank_swap/dumps)"
summ "$(readlink -f workdir/fixed 2>/dev/null || echo workdir/fixed)"
summ "${SCRATCH_ROOT:-/nonexistent}/sca_runs/barybind_ckpt"
summ "${SCA_CACHE_ROOT:-/nonexistent}"
summ "${MODELS_DIR:-/nonexistent}"
summ "${FAST:-/nonexistent}/conda_envs/sca"
echo
echo "== 3. space on WORK ($WORK)"
df -h "$WORK" 2>&1 | tail -2
(cindata 2>/dev/null || echo "cindata not available") | head -30
(lfs quota -h -p "$(lsattr -pd "$WORK" 2>/dev/null | awk '{print $1}')" "$WORK" 2>/dev/null || true) | head -8
du -sh "$WORK/sca_data" 2>/dev/null
} > "$OUT" 2>&1
cat "$OUT"
echo "DATA AGE DONE"
