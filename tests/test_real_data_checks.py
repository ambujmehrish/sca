"""Checks that every evaluation scored the benchmark's own clips: no substitutes, none dropped."""
import os
import subprocess
import sys
import types

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)


class _Dataset:
    def __init__(self, ids, key='video_id'):
        self.annos = [{key: i} for i in ids]
        self.name = 'bench_ret'


def _loader(ids, key='video_id'):
    # the shape of upstream PrefetchLoader: the DataLoader is .loader, the dataset .loader.dataset
    return types.SimpleNamespace(loader=types.SimpleNamespace(dataset=_Dataset(ids, key)))


def _check():
    em = pytest.importorskip('evaluation.evaluation_mm')
    return em.check_test_items


def test_scored_clips_equal_to_the_annotation_pass_duplicates_included():
    check = _check()
    check(_loader(['a', 'b', 'b', 'c']), ['b', 'a', 'c', 'b'])              # order free, repeats kept
    check(_loader(['x1', 'x2'], key='clip_id'), ['x2', 'x1'])


def test_a_clip_replaced_by_a_random_other_clip_stops_the_evaluation():
    check = _check()
    with pytest.raises(RuntimeError, match='replaced or dropped'):
        check(_loader(['a', 'b', 'c']), ['a', 'b', 'b'])                    # c unreadable -> b again
    with pytest.raises(RuntimeError, match='replaced or dropped'):
        check(_loader(['a', 'b', 'c']), ['a', 'b'])                         # c dropped
    with pytest.raises(RuntimeError, match='exposes no dataset'):
        check(types.SimpleNamespace(), ['a'])


def test_the_launcher_logs_the_size_of_every_dataset_their_code_loads(tmp_path):
    torch = pytest.importorskip('torch')
    script = tmp_path / 'their_run.py'
    script.write_text(
        'import torch.utils.data as d\n'
        'class IndexAnno(d.Dataset):\n'
        '    dataset_name = "activitynet_ret"\n'
        '    def __init__(self): self.annos = [{"video_id": str(i)} for i in range(5)] + [{"video_id": "0"}]\n'
        '    def __len__(self): return len(self.annos)\n'
        '    def __getitem__(self, i): return i\n'
        'print(sum(1 for _ in d.DataLoader(IndexAnno(), batch_size=2)))\n')
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_with_forkserver.py'), str(script)],
                         capture_output=True, text=True, cwd=str(tmp_path), check=True).stdout
    assert '[run_with_forkserver] DataLoader over activitynet_ret: 6 items, 5 unique ids' in out
    assert out.strip().endswith('3')                                         # their code ran unchanged


def test_our_evaluation_and_the_launcher_log_the_same_fingerprint_for_the_same_clips(tmp_path, caplog):
    import hashlib, logging, re
    pytest.importorskip('torch')
    check = _check()
    ids = ['v_b', 'v_a', 'v_c', 'v_a']
    with caplog.at_level(logging.INFO):
        check(_loader(ids), list(reversed(ids)))
    ours = re.search(r'ids sha256 ([0-9a-f]{16})', caplog.text).group(1)
    script = tmp_path / 'their_run.py'
    script.write_text(
        'import torch.utils.data as d\n'
        'class IndexAnno(d.Dataset):\n'
        '    dataset_name = "activitynet_ret"\n'
        '    def __init__(self): self.annos = [{"video_id": i} for i in %r]\n'
        '    def __len__(self): return len(self.annos)\n'
        '    def __getitem__(self, i): return i\n'
        'd.DataLoader(IndexAnno(), batch_size=2)\n' % ids)
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_with_forkserver.py'), str(script)],
                         capture_output=True, text=True, cwd=str(tmp_path), check=True).stdout
    theirs = re.search(r'4 items, 3 unique ids, ids sha256 ([0-9a-f]{16})', out).group(1)
    assert ours == theirs == hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:16]
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import make_activitynet_subsets as mk
    assert mk.ids_hash(ids) == ours


def test_matched_audio_subset_keeps_exactly_the_clips_with_an_audio_file(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import make_activitynet_subsets as mk
    monkeypatch.setattr(mk, 'ROOT', str(tmp_path))
    os.makedirs(tmp_path / 'benchmark_eval' / 'derived')
    annos = [{'video_id': 'v_%d' % i, 'desc': ['c']} for i in range(5)]
    json.dump(annos, open(tmp_path / (mk.DERIVED % 8), 'w'))
    audio = tmp_path / 'audios'
    audio.mkdir()
    for i in (0, 2, 3):
        (audio / ('v_%d.wav' % i)).write_bytes(b'x')
    assert mk.build_audio(str(audio)) == ['v_0', 'v_2', 'v_3']
    kept = json.load(open(tmp_path / mk.AUDIO_DERIVED))
    assert [a['video_id'] for a in kept] == ['v_0', 'v_2', 'v_3']
    with pytest.raises(SystemExit, match='not found'):
        mk.build_audio(str(tmp_path / 'gone'))
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(SystemExit, match='no test clip'):
        mk.build_audio(str(empty))


def test_matched_audio_configs_differ_from_the_reported_ones_only_in_the_annotation():
    import json
    for src, dst in (('benchmark_eval/configs_qweight/sca_activitynet.json', 'sca_activitynet.json'),
                     ('benchmark_eval/configs_e1/gram_activitynet.json', 'gram_activitynet.json')):
        a = json.load(open(os.path.join(ROOT, src)))
        b = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_anet_audio', dst)))
        for split in ('train', 'val'):
            for e in b['data_cfg'][split]:
                assert e['txt'] == 'benchmark_eval/derived/activitynet_test_fs8_audio.json'
                e['txt'] = 'benchmark_eval/derived/activitynet_test_fs8.json'
        assert a == b
