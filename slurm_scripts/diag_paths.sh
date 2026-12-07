#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=diag_paths
#SBATCH -o ./slurm_scripts/logs/diag_paths_%j.out
#SBATCH -e ./slurm_scripts/logs/diag_paths_%j.out
# Read-only: where the T9 run's files are, what the data loader does with multi-caption test
# entries and unreadable test videos, and whether past eval logs show test-time resampling.
# Writes experiments/results/harvest/diag_paths.txt; changes nothing else.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
OUT=experiments/results/harvest/diag_paths.txt
mkdir -p "$(dirname "$OUT")"
T9=workdir_pretrain/t9_qweight_only
{
  echo "== symlinks"
  for p in workdir workdir_pretrain slurm_scripts/logs "$T9"; do
    printf '%-32s -> %s\n' "$p" "$(readlink -f "$p" 2>/dev/null || echo MISSING)"
  done
  echo; echo "== $T9 (top two levels)"
  ls -la "$T9" 2>&1 | head -20
  ls -la "$T9/log" 2>&1 | head -20
  ls -la "$T9/ckpt" 2>&1 | head -20
  echo; echo "== training arms that still have log/hps.json"
  find -L workdir_pretrain -maxdepth 3 -name hps.json 2>/dev/null | sort | head -80
  echo; echo "== eval cells of T9 that recorded their resolved config"
  find -L workdir -maxdepth 4 -path '*t9_qweight_only*' -name hps.json 2>/dev/null | sort | head -40
  echo; echo "== data loader: caption choice and test-time resampling (data/IndexAnno.py)"
  if [ -f data/IndexAnno.py ]; then
    grep -n -E "raw_captions|random.choice|resample|wrong (image|audio)|raise ValueError|self.training|annos_new|\.wav" data/IndexAnno.py
  else
    echo "data/IndexAnno.py MISSING"
  fi
  echo; echo "== eval logs reporting a replaced test item ('returns wrong'), per log"
  grep -r -c --include='log*.txt' "returns wrong" workdir 2>/dev/null | grep -v ':0$' | sort | head -60
  echo; echo "== training loader: how epochs and seeds are handled (data/loader.py, whole file)"
  if [ -f data/loader.py ]; then cat -n data/loader.py | head -220; else echo "data/loader.py MISSING"; fi
  echo; echo "== seeds, epochs and worker seeding across the cluster-local loader code"
  grep -n -E "set_epoch|\.epoch|seed|worker_init_fn|random\.(choice|sample|randint|shuffle)" data/*.py 2>/dev/null | cut -c1-200 | head -80
  echo; echo "== where the run seeds its generators"
  grep -n -E "set_random_seed|manual_seed|random\.seed|np\.random\.seed|def set_random_seed" -A1 run.py utils/*.py 2>/dev/null | cut -c1-200 | head -40
  echo; echo "== timing of the earlier T9 runs: start, first step, validations, end (each run log)"
  for d in "$T9" workdir_pretrain/t9_qweight_only_seed51 workdir_pretrain/t9_qweight_only_seed52; do
    for f in "$d"/train_run.*.log "$d"/log/log*.txt; do
      [ -f "$f" ] || continue
      echo "-- $f ($(wc -l < "$f") lines)"
      grep -E "^[0-9]{2}/[0-9]{2}/[0-9]{4} [0-9:]{8} - INFO" "$f" | head -1 | cut -c1-120
      grep -n -m1 -E "'loss_.*total_loss'" "$f" | cut -c1-140
      grep -E "evaluation--.*ret_itm_area.*step" "$f" | cut -c1-140 | head -4
      grep -E "^[0-9]{2}/[0-9]{2}/[0-9]{4} [0-9:]{8} - INFO" "$f" | tail -1 | cut -c1-120
      tr '\r' '\n' < "$f" | grep -oE "[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+, +[0-9.]+(s/it|it/s)\]" | awk -F/ '$1 % 500 == 0' | head -14
    done
  done
  echo; echo "== training set kept by the dataset, per run (the [DATA-FILTER] line of each training log)"
  for d in "$T9" workdir_pretrain/t9_qweight_only_seed51 workdir_pretrain/t9_qweight_only_seed52 \
           workdir_pretrain/fixed_t9_qweight_only workdir_pretrain/fixed_smoke_t9_qweight_only; do
    for f in "$d"/train_run.*.log "$d"/log/log*.txt; do
      [ -f "$f" ] || continue
      grep -h -m1 "\[DATA-FILTER\] finetune_area" "$f" | cut -c1-260 | sed "s|^|$f: |"
    done
  done
  echo; echo "== training media on disk now (files per directory)"
  for d in "${DATA_ROOT:-MISSING}/vast27m_150k/clips" "${DATA_ROOT:-MISSING}/vast27m_150k/audios_wav"; do
    printf '%-70s %s files, newest: %s\n' "$d" "$(ls -U "$d" 2>/dev/null | wc -l)" \
      "$(ls -t "$d" 2>/dev/null | head -1 | xargs -I{} stat -c '%y {}' "$d/{}" 2>/dev/null | cut -c1-19)"
  done
  echo "files changed in the last 20 days: clips $(find "${DATA_ROOT:-MISSING}/vast27m_150k/clips" -maxdepth 1 -newermt '20 days ago' 2>/dev/null | wc -l), audios_wav $(find "${DATA_ROOT:-MISSING}/vast27m_150k/audios_wav" -maxdepth 1 -newermt '20 days ago' 2>/dev/null | wc -l)"
  echo; echo "== the dataset's filter rule (data/IndexAnno.py around DATA-FILTER)"
  grep -n -B28 -A6 "DATA-FILTER" data/IndexAnno.py 2>/dev/null | cut -c1-200 | head -90
  echo; echo "== startup of the fixed retrain: every distinct log minute before the first training step"
  for f in workdir_pretrain/fixed_t9_qweight_only/train_run.*.log; do
    [ -f "$f" ] || continue
    echo "-- $f"
    awk '/loss_.*total_loss/ {exit} /^[0-9][0-9]\/[0-9][0-9]\/[0-9]{4} [0-9:]{8} - INFO/ {m=substr($0,1,16); if (m!=last) {print substr($0,1,170); last=m}}' "$f" | head -60
    grep -h "\[SPEED\]" "$f" | awk 'NR % 20 == 1' | sed 's/^.*INFO - [^ ]* -  *//' | head -14
  done
  echo; echo "== training clips the loader could not read and replaced, per run (lines, distinct clips)"
  for f in "$T9"/log/log.txt workdir_pretrain/fixed_t9_qweight_only/log/log.txt; do
    [ -f "$f" ] || continue
    printf '%s: %s lines, %s distinct\n' "$f" "$(grep -c -E "returns wrong (image/video|audio)" "$f")" \
      "$(grep -o -E "returns wrong (image/video|audio)[^,]*" "$f" | sort -u | wc -l)"
    grep -E "returns wrong (image/video|audio)" "$f" | sed 's/^.*INFO - [^ ]* -  *//' | sort | uniq -c | sort -rn | head -12 | cut -c1-200
  done
  echo; echo "== training media: size and date of a random sample of 1,500 files per directory"
  python3 - "${DATA_ROOT:-MISSING}/vast27m_150k/clips" "${DATA_ROOT:-MISSING}/vast27m_150k/audios_wav" <<'PY'
import collections, os, random, sys, time
for d in sys.argv[1:]:
    try:
        names = sorted(e.name for e in os.scandir(d))
    except OSError as e:
        print(d, 'cannot list:', e); continue
    rng = random.Random(0)
    pick = rng.sample(names, min(1500, len(names)))
    sizes, days, links = [], collections.Counter(), 0
    for n in pick:
        p = os.path.join(d, n)
        links += os.path.islink(p)
        st = os.stat(p)
        sizes.append(st.st_size)
        days[time.strftime('%Y-%m-%d', time.localtime(st.st_mtime))] += 1
    sizes.sort()
    print('%s: %d entries; sample %d: symbolic links %d, smaller than 2 kB %d, median %.0f kB, smallest %d B'
          % (d, len(names), len(pick), links, sum(s < 2000 for s in sizes), sizes[len(sizes) // 2] / 1e3, sizes[0]))
    print('   written on:', ', '.join('%s x%d' % kv for kv in sorted(days.items())))
PY
  echo; echo "== mined neighbours of the reranker fix: how many come from the clip's own source video"
  python3 - workdir_pretrain/fixed_p2_mined_rerank/neighbours.pt "${DATA_ROOT:-MISSING}/vast27m_150k/annotations150k.json" <<'PY'
import collections, json, os, sys
import torch
nb_path, anno_path = sys.argv[1], sys.argv[2]
if not os.path.isfile(nb_path):
    print(nb_path, 'MISSING'); sys.exit(0)
d = torch.load(nb_path, map_location='cpu')
ids, nb = [str(i) for i in d['ids']], d['neighbours']
vid = [i.rsplit('.', 1)[0] for i in ids]                      # clip id = <source video>.<clip number>
per_video = collections.Counter(vid)
sizes = sorted(per_video.values())
print('%d clips from %d source videos; clips per video: median %d, mean %.1f, max %d; videos with one clip: %d'
      % (len(ids), len(per_video), sizes[len(sizes) // 2], len(ids) / len(per_video), sizes[-1],
         sum(1 for v in sizes if v == 1)))
same = torch.tensor([[vid[j] == vid[r] for j in row] for r, row in enumerate(nb.tolist())])
k = nb.shape[1]
print('neighbour from the same source video: nearest %.1f%%, top-5 %.1f%%, top-10 %.1f%%, top-%d %.1f%%'
      % (100 * same[:, 0].float().mean(), 100 * same[:, :5].float().mean(), 100 * same[:, :10].float().mean(),
         k, 100 * same.float().mean()))
print('clips with at least one same-video clip among their %d neighbours: %.1f%%; among their 5 nearest: %.1f%%'
      % (k, 100 * same.any(1).float().mean(), 100 * same[:, :5].any(1).float().mean()))
# how alike are the captions of a clip and its nearest neighbour (word overlap), same video vs other
try:
    annos = json.load(open(anno_path))
    cap = {}
    for a in annos:
        c = a.get('vision_cap') or a.get('caption') or a.get('desc') or ''
        cap[str(a.get('clip_id'))] = set(str(c[0] if isinstance(c, list) and c else c).lower().split())
    def jac(a, b):
        return len(a & b) / max(len(a | b), 1)
    import random
    rng = random.Random(0)
    rows = rng.sample(range(len(ids)), 5000)
    near = [jac(cap[ids[r]], cap[ids[nb[r, 0]]]) for r in rows]
    far = [jac(cap[ids[r]], cap[ids[rng.randrange(len(ids))]]) for r in rows]
    ident = sum(1 for r in rows if cap[ids[r]] == cap[ids[nb[r, 0]]])
    print('caption word overlap (Jaccard, 5,000 sampled clips): with the nearest mined neighbour %.2f, with a random clip %.2f; '
          'identical caption word set with the nearest neighbour: %.1f%%'
          % (sum(near) / len(near), sum(far) / len(far), 100 * ident / len(rows)))
except Exception as e:                                          # the annotation layout is not ours: report, do not guess
    print('caption comparison not done:', type(e).__name__, str(e)[:160])
PY
  echo; echo "== trained parameters of the fixed SCALAR model (final checkpoint, counted by the optimizer's own rule)"
  python3 - workdir_pretrain/fixed_t9_qweight_only/ckpt <<'PY'
import collections, os, re, sys
import torch
ckpt_dir = sys.argv[1]
steps = sorted(int(m.group(1)) for m in (re.match(r'model_step_(\d+)\.pt$', n) for n in os.listdir(ckpt_dir)) if m) \
    if os.path.isdir(ckpt_dir) else []
if not steps:
    print(ckpt_dir, 'has no model_step_N.pt'); sys.exit(0)
path = os.path.join(ckpt_dir, 'model_step_%d.pt' % steps[-1])
try:
    sd = torch.load(path, map_location='cpu', mmap=True)      # shapes only are needed
except TypeError:
    sd = torch.load(path, map_location='cpu')
sd = sd.get('model', sd)
# utils/build_optimizer.py: with adapters on, a tensor trains unless its name contains one of the
# three backbone names and is not an adapter tensor. Integer tensors are buffers, not parameters.
BACKBONES = ('vision_encoder', 'audio_encoder', 'multimodal_encoder')
train, frozen, skipped = collections.Counter(), collections.Counter(), 0
for k, v in sd.items():
    k = k[7:] if k.startswith('module.') else k
    if not torch.is_tensor(v) or not v.is_floating_point():
        skipped += 1; continue
    in_backbone = next((b for b in BACKBONES if b in k), None)
    if in_backbone and 'lora_' not in k:
        frozen[in_backbone] += v.numel()
    else:
        train[(in_backbone + ' adapters') if in_backbone else k.split('.')[0]] += v.numel()
n_train, n_frozen = sum(train.values()), sum(frozen.values())
print('%s' % path)
print('trained %d, frozen %d, all %d: trained share %.3f%%   (%d non-float tensors not counted; '
      'floating-point buffers, if any, are counted with their group)'
      % (n_train, n_frozen, n_train + n_frozen, 100.0 * n_train / (n_train + n_frozen), skipped))
print('adapters only: %d' % sum(v for k, v in train.items() if k.endswith(' adapters')))
for k, v in sorted(train.items(), key=lambda kv: -kv[1]):
    print('  trained  %-34s %12d' % (k, v))
for k, v in sorted(frozen.items(), key=lambda kv: -kv[1]):
    print('  frozen   %-34s %12d' % (k, v))
opt = os.path.join(ckpt_dir, 'optimizer_step_%d.pt' % steps[-1])
if os.path.isfile(opt):
    o = torch.load(opt, map_location='cpu')
    o = o.get('optimizer', o)
    st = o.get('state', {})
    upd = sum(e['exp_avg'].numel() for e in st.values() if torch.is_tensor(e.get('exp_avg')))
    reg = sum(len(g['params']) for g in o.get('param_groups', []))
    print('optimizer file: %d tensors registered, %d received at least one update, holding %d parameters'
          % (reg, len(st), upd))
else:
    print(opt, 'MISSING')
PY
  echo "(end)"
} > "$OUT.partial" 2>&1
mv "$OUT.partial" "$OUT"
cat "$OUT"
