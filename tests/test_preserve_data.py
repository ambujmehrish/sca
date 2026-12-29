"""scripts/preserve_data.py: copy test clips, final checkpoints and outputs off scratch."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCRIPT = os.path.join(ROOT, 'scripts', 'preserve_data.py')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import preserve_data as pd  # noqa: E402


def _w(path, data=b'x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def _world(tmp, drop_video=None):
    """A repo, a DATA_ROOT with train and test clips, checkpoints and a BaryBind directory."""
    repo, data, bb = str(tmp / 'repo'), str(tmp / 'scratch' / 'data'), str(tmp / 'scratch' / 'bb')
    for bench, (cfg, anno) in pd.BENCHES.items():
        entry = json.load(open(os.path.join(ROOT, cfg)))['data_cfg']['val'][0]
        txt = anno or entry['txt']
        ids = ['%s_t%d' % (bench, i) for i in range(3)]
        _w(os.path.join(repo, txt), json.dumps([{'video_id': i, 'desc': ['c']} for i in ids]).encode())
        _w(os.path.join(repo, cfg), json.dumps({'data_cfg': {'val': [entry]}}).encode())
        vdir = os.path.join(data, entry['vision'][len(pd.DATA_PREFIX):])
        adir = os.path.join(data, entry['audio'][len(pd.DATA_PREFIX):])
        for i in ids + ['%s_train0' % bench]:                     # a non-test clip must stay behind
            if i != drop_video:
                _w(os.path.join(vdir, i + '.mp4'), (i + 'video').encode())
            if i != 'activitynet_t2':                              # one test clip without audio
                _w(os.path.join(adir, i + '.wav'), (i + 'audio').encode())
    for run in pd.RUNS[:2]:
        for step in (100, 5369):
            _w(os.path.join(repo, 'workdir_pretrain', run, 'ckpt', 'model_step_%d.pt' % step), b'm%d' % step)
        _w(os.path.join(repo, 'workdir_pretrain', run, 'ckpt', 'optimizer_step_5369.pt'), b'opt')
    _w(os.path.join(bb, 'barybindTVA.pt'), b'bary')
    _w(os.path.join(repo, 'workdir', 'fixed', 'sca_fs8_msrvtt', 'log', 'log.txt'), b'log')
    return repo, data, bb


def _run(repo, data, bb, dest, *extra):
    return subprocess.run([sys.executable, SCRIPT, '--repo', repo, '--data-root', data, '--barybind', bb,
                           '--dest', dest, '--max-fraction', '1.0'] + list(extra), capture_output=True, text=True)


def test_copies_only_test_clips_final_checkpoints_and_outputs_and_is_resumable(tmp_path):
    repo, data, bb = _world(tmp_path)
    dest = str(tmp_path / 'work' / 'sca_data')
    before = sorted(os.path.join(b, f) for b, _, fs in os.walk(str(tmp_path / 'scratch')) for f in fs)
    r = _run(repo, data, bb, dest, '--dry-run')
    assert r.returncode == 0 and not os.path.exists(os.path.join(dest, pd.DATA_NAME))      # nothing copied
    r = _run(repo, data, bb, dest)
    assert r.returncode == 0 and 'PRESERVED OK' in r.stdout, r.stdout + r.stderr
    new_root = os.path.join(dest, pd.DATA_NAME)
    for bench, (cfg, _) in pd.BENCHES.items():
        entry = json.load(open(os.path.join(ROOT, cfg)))['data_cfg']['val'][0]
        vdir = os.path.join(new_root, entry['vision'][len(pd.DATA_PREFIX):])       # same relative layout
        assert sorted(os.listdir(vdir)) == ['%s_t%d.mp4' % (bench, i) for i in range(3)]
        assert open(os.path.join(vdir, bench + '_t0.mp4'), 'rb').read() == (bench + '_t0video').encode()
    adir = os.path.join(new_root, 'ActivityNet', 'audios')
    assert sorted(os.listdir(adir)) == ['activitynet_t0.wav', 'activitynet_t1.wav']          # none invented
    assert 'activitynet  audio      3 test clips,     2 with a file, 1 without' in r.stdout
    ck = os.path.join(dest, 'ckpt', pd.RUNS[0], 'ckpt')
    assert os.listdir(ck) == ['model_step_5369.pt']                                          # final, no optimizer
    assert os.path.isfile(os.path.join(dest, 'barybind_ckpt', 'barybindTVA.pt'))
    assert os.path.isfile(os.path.join(dest, 'workdir', 'fixed', 'sca_fs8_msrvtt', 'log', 'log.txt'))
    after = sorted(os.path.join(b, f) for b, _, fs in os.walk(str(tmp_path / 'scratch')) for f in fs)
    assert before == after                                                                   # sources untouched
    r = _run(repo, data, bb, dest)
    assert r.returncode == 0 and 'copied 0 files' in r.stdout                                # second run: all skipped
    os.remove(os.path.join(ck, 'model_step_5369.pt'))
    r = _run(repo, data, bb, dest)
    assert r.returncode == 0 and 'copied 1 files' in r.stdout


def test_refuses_when_a_test_video_is_missing_or_space_is_short(tmp_path):
    repo, data, bb = _world(tmp_path, drop_video='didemo_t1')
    dest = str(tmp_path / 'work' / 'sca_data')
    r = _run(repo, data, bb, dest)
    assert r.returncode == 2 and 'didemo: 1 test clip(s) have no video file' in r.stdout
    assert not os.path.exists(os.path.join(dest, pd.DATA_NAME))
    repo, data, bb = _world(tmp_path / 'b')
    r = _run(repo, data, bb, str(tmp_path / 'b' / 'work'), '--max-fraction', '0')
    assert r.returncode == 3 and 'NOT COPIED' in r.stdout
    r = _run(repo, data, bb, os.path.join(data, 'inside'))
    assert r.returncode != 0 and 'inside DATA_ROOT' in r.stderr


def test_train_media_copies_the_training_set_alone_resumes_and_refuses_a_missing_part(tmp_path):
    data = tmp_path / 'scratch' / 'Multimodal_HyperGraph_Dataset'
    tr = data / 'vast27m_150k'
    (tr / 'clips').mkdir(parents=True)
    (tr / 'audios_wav').mkdir()
    (tr / 'annotations150k.json').write_text('[{"clip_id": "a.1"}, {"clip_id": "b.2"}]')
    for name in ('a.1', 'b.2'):
        (tr / 'clips' / (name + '.mp4')).write_bytes(os.urandom(300))
        (tr / 'audios_wav' / (name + '.wav')).write_bytes(os.urandom(200))
    (data / 'MSRVTT_full').mkdir()
    (data / 'MSRVTT_full' / 'x.mp4').write_bytes(b'test clip, not training data')
    dest = tmp_path / 'work' / 'sca_data'
    report = tmp_path / 'report.txt'
    cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'preserve_data.py'), '--dest', str(dest),
           '--data-root', str(data), '--train-media', '--threads', '4', '--report', str(report)]

    r = subprocess.run(cmd + ['--dry-run'], capture_output=True, text=True)
    assert r.returncode == 0 and not dest.joinpath('Multimodal_HyperGraph_Dataset').exists()

    out = dest / 'Multimodal_HyperGraph_Dataset' / 'vast27m_150k'
    out.joinpath('clips').mkdir(parents=True)
    out.joinpath('clips', 'a.1.mp4.part.123').write_bytes(b'half')        # a killed job's leftover
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    text = report.read_text()
    assert 'TRAINING MEDIA PRESERVED OK' in text and 'copied 5 files, 0 already there (1 unfinished' in text
    got = sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file())
    assert got == ['annotations150k.json', 'audios_wav/a.1.wav', 'audios_wav/b.2.wav', 'clips/a.1.mp4', 'clips/b.2.mp4']
    for rel in got:
        assert (out / rel).read_bytes() == (tr / rel).read_bytes()
    assert not (dest / 'Multimodal_HyperGraph_Dataset' / 'MSRVTT_full').exists()      # nothing else
    assert (tr / 'clips' / 'a.1.mp4').exists()                                         # sources untouched

    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0 and 'copied 0 files, 5 already there' in report.read_text()

    (tr / 'annotations150k.json').unlink()
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 2 and 'annotations150k.json not found' in report.read_text()
