#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=audio_farms
#SBATCH -o ./slurm_scripts/logs/audio_farms_%j.out
#SBATCH -e ./slurm_scripts/logs/audio_farms_%j.out
# Rebuild the <audio_dir>_mp3link symlink farms that HyperGRAM's and PMRL's own loaders need
# (their IndexAnno keeps a sample only if <id>.mp3 exists; see scripts/hypergram_audio_shim.py).
# Pairs: the training annotation and the five test annotations, from our configs.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
python3 scripts/make_activitynet_subsets.py || exit 2
mapfile -t PAIRS < <(python3 - <<'PY'
import json, os
def ex(p):
    v = os.path.expandvars(p)
    assert '$' not in v, p
    return v if os.path.isabs(v) else os.path.join(os.getcwd(), v)
out = []
t = json.load(open('config/sca/pretrain_cfg/sca_paper.json'))['data_cfg']['train'][0]
out.append(ex(t['txt']) + ':' + ex(t['audio']))
for b in ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps'):
    for e in json.load(open('benchmark_eval/configs_e1/gram_%s.json' % b))['data_cfg']['val']:
        if 'audio' in e:
            out.append(ex(e['txt']) + ':' + ex(e['audio']))
print('\n'.join(out))
PY
)
printf '  %s\n' "${PAIRS[@]}"
python3 scripts/hypergram_audio_shim.py --build --pairs "${PAIRS[@]}"
rc=$?
echo "EXIT=$rc DONE $(date +%T)"
exit $rc
