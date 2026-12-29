#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --job-name=fusion_diag
#SBATCH -o ./slurm_scripts/logs/fusion_diag_%j.out
#SBATCH -e ./slurm_scripts/logs/fusion_diag_%j.out
# Read-only, CPU, no model run. Go/no-go for score fusion (final score = reranker + w * first
# stage): the sweep of scripts/sweep_score_fusion.py on the saved score matrices of the reported
# SCALAR run, GRAM and VAST, in probability space (the August sweep on the pre-fix model, which
# lost R@1 on four benchmarks) and in logit space (both terms standardised).
# This looks at the TEST sets, so it only decides whether dev-set runs are worth their GPU
# hours: no weight is taken from it. Also lists the dev annotation files a real selection of w
# would use.  -> experiments/results/harvest/score_fusion_fixed.txt
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
OUT=experiments/results/harvest/score_fusion_fixed.txt
mkdir -p "$(dirname "$OUT")"
shopt -s nullglob
SCA=(workdir/fixed/abl/t9_qweight_only_fs8_*/dumps/rerank_*.pt)
GRAM=(workdir/rerank_swap/dumps/gram_*/rerank_*.pt)
VAST=(workdir/rerank_swap/dumps/vast_*/rerank_*.pt)
[ ${#SCA[@]} -gt 0 ] && [ ${#GRAM[@]} -gt 0 ] || { echo "FATAL: no saved score matrices for SCALAR or GRAM" >&2; exit 2; }
{
echo "score fusion on the saved TEST score matrices (go/no-go only; no weight is chosen here)  $(date -Is)"
echo
echo "######## probability space: itm + w * z(first stage)"
python3 scripts/sweep_score_fusion.py "${SCA[@]}" "${GRAM[@]}" "${VAST[@]}" --space prob --weights 0 0.01 0.02 0.05 0.1 0.25 || exit 3
echo
echo "######## logit space: z(logit(itm)) + w * z(first stage)"
python3 scripts/sweep_score_fusion.py "${SCA[@]}" "${GRAM[@]}" "${VAST[@]}" --space logit --weights 0 0.1 0.25 0.5 1 2 || exit 3
echo
echo "######## dev annotation files (for choosing w off the test sets)"
for d in didemo msrvtt activitynet vatex; do
  echo "== datasets/annotations/$d"
  ls -la "datasets/annotations/$d" 2>&1 | head -20
done
python3 - <<'PY'
import glob, json, os
for f in sorted(glob.glob('datasets/annotations/*/descs_ret_*.json')):
    try:
        a = json.load(open(f))
    except Exception as e:
        print(f, 'unreadable', e); continue
    first = a[0] if isinstance(a, list) and a else a
    keys = sorted(first.keys()) if isinstance(first, dict) else type(first).__name__
    desc = first.get('desc') if isinstance(first, dict) else None
    n_desc = len(desc) if isinstance(desc, list) else (1 if desc else 0)
    ids = {str(x.get('video_id', x.get('clip_id'))) for x in a} if isinstance(a, list) and isinstance(first, dict) else set()
    print('%-62s entries %6d  unique ids %6d  keys %s  captions in first entry %d' % (f, len(a), len(ids), keys, n_desc))
PY
} > "$OUT" 2>&1
rc=$?
cat "$OUT"
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
