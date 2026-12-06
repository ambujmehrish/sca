"""The timing run of the fixed retrain, the speed log, and the resume flag.

- every launcher passes --resume as a flag: the parser refuses "--resume true" (argparse
  store_true), so a resubmitted run would stop at argument parsing instead of resuming;
- the timing config is the recipe with only the step count cut and validation off;
- the report fails unless every encoder's adapters got gradient and two speeds were measured.
"""
import glob
import json
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(REPO, 'scripts'))
import project_run_length as prl  # noqa: E402

T9 = os.path.join(REPO, 'config/sca/ablations/T9_qweight_only.json')


def test_no_launcher_passes_a_value_to_the_resume_flag():
    bad = [f for f in glob.glob(os.path.join(REPO, 'slurm_scripts', '*.sh'))
           if re.search(r'--resume\s+(true|false|1|0)\b', open(f).read())]
    assert not bad, 'argparse refuses a value after --resume: %s' % bad


def _parse(extra, tmp_path):
    code = ("import sys; sys.argv=['run.py','--config',%r,'--output_dir',%r,'--checkpointing','true']+%r;"
            "import utils.args as a; print('RESUME=%%s' %% a.get_args().run_cfg.resume)"
            % (T9, str(tmp_path), extra))
    env = dict(os.environ, LOCAL_RANK='0', WORK_ROOT='/w', DATA_ROOT='/d', SCA_CACHE_ROOT='/c')
    return subprocess.run([sys.executable, '-c', code], cwd=REPO, env=env, capture_output=True, text=True)


def test_parser_accepts_the_flag_and_refuses_a_value(tmp_path):
    ok = _parse(['--resume'], tmp_path)
    if ok.returncode != 0 and 'ModuleNotFoundError' in ok.stderr:
        pytest.skip('utils.args does not import here')
    assert 'RESUME=True' in ok.stdout, ok.stderr[-400:]
    assert 'RESUME=False' in _parse([], tmp_path).stdout
    bad = _parse(['--resume', 'true'], tmp_path)
    assert bad.returncode == 2 and 'unrecognized arguments: true' in bad.stderr


def test_retrain_launcher_resume_and_timing_mode():
    s = open(os.path.join(REPO, 'slurm_scripts/retrain_fixed.sh')).read()
    assert 'RESUME="--resume"' in s
    # the timing run never touches the real run's directory and never resumes
    assert 'OUT="workdir_pretrain/fixed_smoke_' in s
    smoke_branch = s[s.index('if [ -n "$SMOKE" ]; then\n  # the same config'):s.index('echo "arm    :')]
    assert smoke_branch.index('--make-smoke-config') < smoke_branch.index('elif ls "$OUT"/ckpt/optimizer_step_')
    assert 'project_run_length.py "$LOG" "$FULL_CFG" || exit 3' in s
    # the rm -rf is only ever applied to the smoke directory
    for m in re.finditer(r'rm -rf ([^\n;]+)', s):
        before = s[:m.start()]
        assert before.rindex('fixed_smoke_') > before.rindex('OUT="workdir_pretrain/fixed_$('), m.group(0)


def test_smoke_config_changes_only_steps_and_validation(tmp_path):
    out = tmp_path / 'smoke.json'
    prl.make_smoke_config(T9, str(out), '100')
    full, smoke = json.load(open(T9)), json.load(open(out))
    assert smoke['data_cfg']['train'][0].pop('steps') == 100
    assert smoke['data_cfg']['val'] == [] and smoke['run_cfg']['save_best'] is False
    full['data_cfg']['val'] = []
    full['run_cfg']['save_best'] = False
    assert smoke == full


def _log(tmp_path, lora, speeds):
    lines = ['12/03/2026 10:00:00 - INFO - x -   [LoRA] %s: %d of %d adapter B tensors received gradient' % e
             for e in lora]
    lines += ['12/03/2026 10:00:00 - INFO - x -   [SPEED] step %d of 100: %.2f s/step over the last 25 steps, '
              '0.01 h of training steps left, peak GPU memory %.1f GiB' % (25 * (i + 2), s, 40 + i)
              for i, s in enumerate(speeds)]
    p = tmp_path / 'train.log'
    p.write_text('\n'.join(lines) + '\n')
    return str(p)


@pytest.fixture
def recipe(tmp_path):
    anno = tmp_path / 'anno.json'
    anno.write_text(json.dumps([{'video_id': i} for i in range(1000)]))
    cfg = tmp_path / 'full.json'
    cfg.write_text(json.dumps({'run_cfg': {}, 'data_cfg': {'train': [
        {'txt': str(anno), 'batch_size': 128, 'epoch': 5}], 'val': []}}))
    return str(cfg)


GOOD = [('vision_encoder', 80, 80), ('audio_encoder', 24, 24), ('multimodal_encoder', 48, 48)]


def test_report_projects_the_full_run(tmp_path, recipe, capsys):
    assert prl.report(_log(tmp_path, GOOD, [4.0, 5.0, 6.0]), recipe) == 0
    out = capsys.readouterr().out
    assert 'median 5.00 s/step' in out and 'peak GPU memory 42.0 GiB' in out
    assert '1000 clips in the annotation file' in out and '-> 35 steps' in out   # (1000 // 128) * 5


def test_report_counts_the_clips_the_dataset_keeps(tmp_path, recipe, capsys):
    """150,154 annotated clips, 136,674 on disk: the run is 5,335 steps, not 5,865."""
    log = _log(tmp_path, GOOD, [4.0, 5.0])
    with open(log, 'a') as f:
        f.write('11/26/2026 16:42:37 - INFO - __main__ -   [DATA-FILTER] finetune_area: annotation 150154 '
                '-> kept 136674 (dropped 13480 clips missing the ANCHOR modality)\n')
    assert prl.report(log, recipe) == 0
    out = capsys.readouterr().out
    assert '136674 clips kept by the dataset -> 5335 steps' in out


@pytest.mark.parametrize('lora', [
    [('vision_encoder', 0, 80), ('audio_encoder', 24, 24), ('multimodal_encoder', 48, 48)],
    [('vision_encoder', 79, 80), ('audio_encoder', 24, 24), ('multimodal_encoder', 48, 48)],
    [('audio_encoder', 24, 24), ('multimodal_encoder', 48, 48)],
])
def test_report_fails_when_an_encoder_has_dead_adapters(tmp_path, recipe, lora):
    assert prl.report(_log(tmp_path, lora, [4.0, 5.0]), recipe) == 1


def test_report_fails_without_two_speed_readings(tmp_path, recipe):
    assert prl.report(_log(tmp_path, GOOD, [4.0]), recipe) == 1


def test_speed_line_written_by_the_loop_is_the_one_the_report_reads():
    src = open(os.path.join(REPO, 'utils/pipeline.py')).read()
    fmt = re.search(r"LOGGER\.info\('(\[SPEED\][^']*)'\s*\n\s*'([^']*)'", src)
    line = (fmt.group(1) + fmt.group(2)) % (50, 5859, 4.2, 25, 6.78, 41.3)
    assert prl.SPEED_RE.search(line), line
    lora = open(os.path.join(REPO, 'model/lora.py')).read()
    assert "'[LoRA] %s: %d of %d adapter B tensors received gradient'" in lora


def test_eval_launcher_runs_only_the_requested_parts():
    s = open(os.path.join(REPO, 'slurm_scripts/eval_fixed.sh')).read()
    assert 'PARTS="${FIX_EVAL_PARTS:-fs8 tva fsbb}"' in s          # default: everything, as before
    assert "fs8|tva|fsbb) ;; *) echo \"FATAL: unknown part" in s   # a typo cannot skip a protocol silently
    body = s[s.index('rc_all=0'):]
    fs8, tva, fsbb = body.index('fs8)\n'), body.index('tva)\n'), body.index('fsbb)\n')
    assert fs8 < tva < fsbb
    assert 'workdir/fixed/sca_fs8_$bench' in body[fs8:tva]
    assert body[tva:fsbb].count('run_cell workdir/fixed/sca_tva_') == 3
    assert 'workdir/fixed/sca_fsbb_$bench' in body[fsbb:]
    # the two queued short jobs together cover the three parts, and the second waits for the first
    q = os.path.join(REPO, 'ops', 'queue')
    a = json.load(open(os.path.join(q, '2026-12-05-eval-fixed-fs8.json')))
    b = json.load(open(os.path.join(q, '2026-12-05-eval-fixed-rest.json')))
    assert (a['env']['FIX_EVAL_PARTS'] + ' ' + b['env']['FIX_EVAL_PARTS']).split() == ['fs8', 'tva', 'fsbb']
    assert a['after'] == ['2026-12-02-retrain-fixed-t9'] and 'after_mode' not in a   # afterok
    assert b['after'] == [a['id']]


def test_eval_launcher_can_run_single_benchmarks_of_the_barybind_frames_part():
    s = open(os.path.join(REPO, 'slurm_scripts/eval_fixed.sh')).read()
    assert 'FSBB="${FIX_EVAL_FSBB:-msrvtt didemo vatex audiocaps activitynet}"' in s     # default: all five
    assert "FATAL: unknown benchmark '$b' in FIX_EVAL_FSBB" in s
    assert 'for bench in $FSBB; do\n        run_cell "workdir/fixed/sca_fsbb_$bench"' in s
    # the three queued short jobs cover T-VA and every fsbb benchmark exactly once
    q = os.path.join(REPO, 'ops', 'queue')
    jobs = [json.load(open(os.path.join(q, '2026-12-06-eval-fixed-%s.json' % n)))
            for n in ('tva', 'fsbb-didemo', 'fsbb-anet')]
    assert 'tva' in jobs[0]['env']['FIX_EVAL_PARTS'].split()
    covered = sum((j['env']['FIX_EVAL_FSBB'].split() for j in jobs), [])
    assert sorted(covered) == ['activitynet', 'audiocaps', 'didemo', 'msrvtt', 'vatex']
    assert all('fsbb' in j['env']['FIX_EVAL_PARTS'].split() for j in jobs)
