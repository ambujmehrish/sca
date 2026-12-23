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
