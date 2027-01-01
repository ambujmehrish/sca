"""scripts/switch_data_root.py and its job: one line of sca_env.rc, with a backup and a check."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import switch_data_root as sw  # noqa: E402

RC = '''# environment of every job
export WORK_ROOT=/work/x
export DATA_ROOT=/scratch/other/Multimodal_HyperGraph_Dataset  # shared read-only staging
export SCRATCH_ROOT=/scratch/me
# DATA_ROOT=/old/commented/out
export MODELS_DIR="$WORK_ROOT/models"
'''


def test_rewrites_only_the_assignment_and_keeps_everything_else():
    new, old = sw.rewrite(RC, '/work/x/sca_data/Multimodal_HyperGraph_Dataset', '2027-01-01')
    assert old == '/scratch/other/Multimodal_HyperGraph_Dataset'
    a, b = RC.split('\n'), new.split('\n')
    assert len(a) == len(b)
    changed = [i for i in range(len(a)) if a[i] != b[i]]
    assert changed == [2]
    assert b[2].startswith('export DATA_ROOT=/work/x/sca_data/Multimodal_HyperGraph_Dataset   # switched 2027-01-01 from /scratch/other/')
    assert sw.rewrite(new, '/work/x/sca_data/Multimodal_HyperGraph_Dataset', '2027-01-02') == (None, '/work/x/sca_data/Multimodal_HyperGraph_Dataset')
    assert sw.value_of('"/a b/c"  # note') == '/a b/c' and sw.value_of("'/a'") == '/a'


def test_refuses_when_the_assignment_is_missing_or_repeated():
    with pytest.raises(ValueError):
        sw.rewrite('export WORK_ROOT=/w\n', '/new', 'd')
    with pytest.raises(ValueError):
        sw.rewrite(RC + 'DATA_ROOT=/again\n', '/new', 'd')


def test_file_is_backed_up_and_a_sourcing_shell_sees_the_new_root(tmp_path):
    rc = tmp_path / 'sca_env.rc'
    rc.write_text(RC)
    new = tmp_path / 'copy'
    new.mkdir()
    script = os.path.join(ROOT, 'scripts', 'switch_data_root.py')
    r = subprocess.run([sys.executable, script, '--rc', str(rc), '--new-root', str(new), '--report', str(tmp_path / 'r.txt')],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    baks = [p for p in tmp_path.iterdir() if p.name.startswith('sca_env.rc.bak.')]
    assert len(baks) == 1 and baks[0].read_text() == RC
    seen = subprocess.run(['bash', '-c', 'source "$0"; echo "$DATA_ROOT|$SCRATCH_ROOT|$MODELS_DIR"', str(rc)],
                          capture_output=True, text=True).stdout.strip()
    assert seen == '%s|/scratch/me|/work/x/models' % new
    assert 'backup: %s' % baks[0] in (tmp_path / 'r.txt').read_text()
    r = subprocess.run([sys.executable, script, '--rc', str(rc), '--new-root', str(new)], capture_output=True, text=True)
    assert r.returncode == 0 and 'unchanged' in r.stdout
    r = subprocess.run([sys.executable, script, '--rc', str(rc), '--new-root', str(tmp_path / 'nowhere')], capture_output=True, text=True)
    assert r.returncode == 1 and 'NOT SWITCHED' in r.stdout


def test_job_runs_only_after_the_copy_check_and_restores_on_a_failed_verification():
    sh = open(os.path.join(ROOT, 'slurm_scripts/switch_data_root.sh')).read()
    assert "grep -q '^COPIES COMPLETE'" in sh and 'grep -qxF "  export DATA_ROOT=$NEW"' in sh
    assert sh.index('COPIES COMPLETE') < sh.index('switch_data_root.py --rc')
    assert 'cp -p "$BAK" "$RC"' in sh and 'env -u DATA_ROOT bash -c' in sh and 'lrd_all_serial' in sh
    check = open(os.path.join(ROOT, 'experiments/results/harvest/data_switch_check.txt')).read()
    assert '\nCOPIES COMPLETE' in check and '\n  export DATA_ROOT=/leonardo_work/AIFAC_S07_041/sca_data/Multimodal_HyperGraph_Dataset\n' in check
