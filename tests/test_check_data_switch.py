"""scripts/check_data_switch.py: the copies must hold what the jobs read, before DATA_ROOT moves."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCRIPT = os.path.join(ROOT, 'scripts', 'check_data_switch.py')
BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps')


def _world(tmp_path):
    repo, old, new, train_copy = (tmp_path / n for n in ('repo', 'scratch', 'work', 'hymiss'))
    (repo / 'config/sca/reranker').mkdir(parents=True)
    (repo / 'benchmark_eval/configs_qweight').mkdir(parents=True)
    (repo / 'annos').mkdir()
    train = {'txt': '${DATA_ROOT}/vast27m_150k/annotations150k.json', 'vision': '${DATA_ROOT}/vast27m_150k/clips',
             'audio': '${DATA_ROOT}/vast27m_150k/audios_wav'}
    (repo / 'config/sca/reranker/P3_listwise.json').write_text(json.dumps({'data_cfg': {'train': [train]}}))
    ids = ['a.1', 'b.2']
    for root in (old, train_copy.parent / 'x'):
        pass
    for base in (old / 'vast27m_150k', train_copy):
        (base / 'clips').mkdir(parents=True)
        (base / 'audios_wav').mkdir()
        (base / 'annotations150k.json').write_text(json.dumps([{'clip_id': i} for i in ids]))
        for i in ids:
            (base / 'clips' / (i + '.mp4')).write_bytes(b'v' * 30)
            (base / 'audios_wav' / (i + '.wav')).write_bytes(b'a' * 20)
    for b in BENCHES:
        (repo / 'annos' / (b + '.json')).write_text(json.dumps([{'video_id': b + '0', 'desc': ['x']}]))
        entry = {'txt': 'annos/%s.json' % b, 'vision': '${DATA_ROOT}/%s/videos' % b, 'audio': '${DATA_ROOT}/%s/audios' % b}
        if b == 'audiocaps':
            entry['vision'] = str(tmp_path / 'elsewhere')                 # already on WORK, not under DATA_ROOT
        (repo / 'benchmark_eval/configs_qweight' / ('sca_%s.json' % b)).write_text(json.dumps({'data_cfg': {'val': [entry]}}))
        for base in (old, new):
            (base / b / 'videos').mkdir(parents=True)
            (base / b / 'audios').mkdir()
            (base / b / 'videos' / (b + '0.mp4')).write_bytes(b'v' * 10)
            if b != 'activitynet':                                        # a clip without audio, in both
                (base / b / 'audios' / (b + '0.wav')).write_bytes(b'a' * 5)
    return repo, old, new, train_copy


def _run(repo, old, new, train_copy, tmp_path, link=True):
    cmd = [sys.executable, SCRIPT, '--repo', str(repo), '--old-root', str(old), '--new-root', str(new),
           '--report', str(tmp_path / 'r.txt')] + (['--link-train', str(train_copy)] if link else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (tmp_path / 'r.txt').read_text() if (tmp_path / 'r.txt').exists() else r.stdout + r.stderr


def test_links_the_training_copy_and_accepts_identical_copies(tmp_path):
    repo, old, new, train_copy = _world(tmp_path)
    rc, text = _run(repo, old, new, train_copy, tmp_path)
    assert rc == 0, text
    # a training annotation without media is not an error (the loader drops it), in old and new alike
    ann = json.loads((old / 'vast27m_150k' / 'annotations150k.json').read_text()) + [{'clip_id': 'nofile.9'}]
    for base in (old / 'vast27m_150k', train_copy):
        (base / 'annotations150k.json').write_text(json.dumps(ann))
    rc, text = _run(repo, old, new, train_copy, tmp_path)
    assert rc == 0 and '3 clips,      2 with a file in the copy' in text, text
    assert 'COPIES COMPLETE' in text and 'export DATA_ROOT=%s' % new in text and 'vast27m_150k' in text
    assert os.path.islink(new / 'vast27m_150k') and os.path.realpath(new / 'vast27m_150k') == os.path.realpath(train_copy)
    assert 'not under DATA_ROOT' in text                                   # audiocaps video directory
    assert (old / 'vast27m_150k' / 'clips' / 'a.1.mp4').read_bytes() == b'v' * 30       # scratch untouched
    rc, text = _run(repo, old, new, train_copy, tmp_path)                  # again: the link is kept
    assert rc == 0 and '(already there)' in text


def test_refuses_a_copy_that_lacks_or_changes_a_file(tmp_path):
    repo, old, new, train_copy = _world(tmp_path)
    (train_copy / 'clips' / 'b.2.mp4').unlink()
    rc, text = _run(repo, old, new, train_copy, tmp_path)
    assert rc == 1 and 'NOT READY' in text and 'training vision' in text
    repo, old, new, train_copy = _world(tmp_path / 'second')
    (new / 'msrvtt' / 'videos' / 'msrvtt0.mp4').write_bytes(b'v' * 9)     # truncated copy
    rc, text = _run(repo, old, new, train_copy, tmp_path / 'second')
    assert rc == 1 and 'msrvtt vision' in text and 'another size' in text
    repo, old, new, train_copy = _world(tmp_path / 'third')
    rc, text = _run(repo, old, new, train_copy, tmp_path / 'third', link=False)
    assert rc == 1 and 'vast27m_150k' in text                              # no training set under the new root


def test_without_scratch_the_copy_alone_must_hold_every_video(tmp_path):
    import shutil
    repo, old, new, train_copy = _world(tmp_path)
    shutil.rmtree(old)
    rc, text = _run(repo, old, new, train_copy, tmp_path)
    assert rc == 0 and 'scratch directory gone' in text
    (new / 'didemo' / 'videos' / 'didemo0.mp4').unlink()
    rc, text = _run(repo, old, new, train_copy, tmp_path)
    assert rc == 1 and 'didemo vision' in text
