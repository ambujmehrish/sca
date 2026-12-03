#!/bin/bash
#SBATCH -A AIFAC_S07_041
#SBATCH -p lrd_all_serial
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --job-name=diag_queue
#SBATCH -o ./slurm_scripts/logs/diag_queue_%j.out
#SBATCH -e ./slurm_scripts/logs/diag_queue_%j.out
# Read-only: why the account's GPU jobs are not starting -- budget, fair share, priority,
# partition load. Writes experiments/results/harvest/diag_queue.txt; changes nothing else.
set -uo pipefail
source "${SCA_ENV_RC:-/leonardo_work/AIFAC_S07_041/sca_env.rc}"
cd "$CODE_DIR"
OUT=experiments/results/harvest/diag_queue.txt
mkdir -p "$(dirname "$OUT")"
{
  echo "== budget (saldo -b)"; (command -v saldo >/dev/null && saldo -b 2>&1 | head -30) || echo "saldo not available"
  echo; echo "== fair share (sshare)"; sshare -A aifac_s07_041 -l 2>&1 | head -20
  echo; echo "== priority of our pending GPU jobs (sprio)"; sprio -u "$USER" -l 2>&1 | head -25
  echo; echo "== our pending jobs and reasons"; squeue --me -t PD -h -o "%i %j %Q %r %S" 2>&1 | sort -k3 -n -r | head -25
  echo; echo "== boost_usr_prod load (sinfo)"; sinfo -p boost_usr_prod -o "%P %a %D %T" 2>&1 | head -15
  echo; echo "== partition queue depth"; squeue -p boost_usr_prod -h -t PD 2>/dev/null | wc -l; squeue -p boost_usr_prod -h -t R 2>/dev/null | wc -l
  echo; echo "== partition definition (scontrol show partition boost_usr_prod)"; scontrol show partition boost_usr_prod 2>&1 | head -25
  echo; echo "== reservations (scontrol show res)"; scontrol show res 2>&1 | head -40
  echo; echo "== our jobs in full"; for j in $(squeue --me -h -t PD -o %A | sort -u | head -6); do scontrol show job "$j" 2>&1 | grep -E "JobId=|JobState=|Reason=|Account=|QOS=|TimeLimit=|Partition=|StartTime=" ; echo; done
  echo; echo "== fair share of every account we hold"; sshare -U -l 2>&1 | head -12
  echo; echo "== QOS limits"; sacctmgr -n show assoc user="$USER" format=account%20,qos%40,grptres%30,maxjobs,maxsubmit 2>&1 | head -10
  echo; echo "== pending reasons across boost_usr_prod (count reason)"; squeue -p boost_usr_prod -h -t PD -o "%r" 2>/dev/null | sed 's/,.*//' | sort | uniq -c | sort -rn | head -12
  echo; echo "== jobs started in boost_usr_prod in the last 30 min (count), and the 8 latest starts"
  squeue -p boost_usr_prod -h -t R -o "%S %M %l %D %b %a" 2>/dev/null | sort -r > /tmp/diag_starts.$$
  awk -v t="$(date -d '30 min ago' +%Y-%m-%dT%H:%M:%S)" '$1 >= t' /tmp/diag_starts.$$ | wc -l
  echo "now: $(date +%Y-%m-%dT%H:%M:%S)"; head -8 /tmp/diag_starts.$$; rm -f /tmp/diag_starts.$$
  echo; echo "== latest starts of full-node 4-GPU jobs (start, elapsed, limit, gres, account)"
  squeue -p boost_usr_prod -h -t R -o "%S %M %l %b %a" 2>/dev/null | grep -E "gpu:(a100:)?4" | sort -r | head -6
  echo; echo "== queue position: pending boost_usr_prod jobs that could run (not held, not waiting on a dependency), by priority"
  MYP="$(squeue --me -h -t PD -n retrainfix -o %Q | head -1)"
  squeue -p boost_usr_prod -h -t PD -o "%Q %r %l %b" 2>/dev/null | grep -v -E "Dependency|JobHeld|held state|BeginTime|JobArrayTaskLimit" > /tmp/diag_pd.$$
  echo "runnable pending jobs: $(wc -l < /tmp/diag_pd.$$); with priority above the retrain's ($MYP): $(awk -v p="$MYP" '$1+0 > p+0' /tmp/diag_pd.$$ | wc -l)"
  echo "of those above us, full-node 4-GPU: $(awk -v p="$MYP" '$1+0 > p+0' /tmp/diag_pd.$$ | grep -c -E 'gpu:(a100:)?4')"
  rm -f /tmp/diag_pd.$$
  echo; echo "== priority of jobs that started in the last 60 min, by time limit (limit-class count min median max)"
  squeue -p boost_usr_prod -h -t R -o "%S %Q %l" 2>/dev/null | awk -v t="$(date -d '60 min ago' +%Y-%m-%dT%H:%M:%S)" '$1 >= t {print $2, $3}' \
    | python3 -c "
import sys, statistics as st
def hours(l):
    d, _, r = l.partition('-') if '-' in l else ('0', '', l)
    p = [int(x) for x in r.split(':')]
    while len(p) < 3: p.insert(0, 0)
    return int(d) * 24 + p[0] + p[1] / 60
g = {}
for line in sys.stdin:
    q, l = line.split()
    h = hours(l)
    g.setdefault('<=1h' if h <= 1 else '<=6h' if h <= 6 else '<=12h' if h <= 12 else '>12h', []).append(int(q))
for k in ('<=1h', '<=6h', '<=12h', '>12h'):
    v = sorted(g.get(k, []))
    print(k, len(v), *( (v[0], int(st.median(v)), v[-1]) if v else ()))
"
  echo; echo "== the retrain job, every field"; scontrol show job "$(squeue --me -h -t PD -n retrainfix -o %A | head -1)" 2>&1 | head -40
  echo; echo "== login message (CINECA notices)"; (cat /etc/motd 2>/dev/null | head -40) || echo "no /etc/motd"
  echo "(end)"
} > "$OUT.partial" 2>&1
mv "$OUT.partial" "$OUT"
cat "$OUT"
