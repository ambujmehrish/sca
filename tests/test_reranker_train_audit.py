"""scripts/reranker_train_audit.py: same-source look-alikes and caption statistics."""
import json
import os
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import reranker_train_audit as ra  # noqa: E402


def test_source_of_a_clip_id_and_caption_by_the_loaders_priority():
    assert ra.source_of('DYY8KovKO3M.52') == 'DYY8KovKO3M'
    assert ra.source_of('a.b.7') == 'a.b'
    assert ra.source_of('video123') == 'video123'
    assert ra.train_caption({'vast_cap': 'omni', 'caption': ['first', 'second']}) == 'first'
    assert ra.train_caption({'vast_cap': 'omni'}) == 'omni'
    with pytest.raises(KeyError):
        ra.train_caption({'video_id': 'x'})
    with pytest.raises(KeyError):
        ra.clip_id({'vast_cap': 'x'})


def test_same_source_share_by_rank_and_caption_overlap():
    ids = ['a.0', 'a.1', 'b.0', 'c.0']
    caps = {'a.0': 'a dog runs on the beach', 'a.1': 'a dog runs on the sand',
            'b.0': 'a man plays guitar', 'c.0': 'cars race on a track'}
    nb = [[1, 2], [0, 3], [3, 0], [2, 1]]          # only a.0 <-> a.1 share a source, at rank 1
    s = ra.neighbour_stats(ids, nb, caps, sample=4)
    assert s['same_at'] == [0.5, 0.0]
    assert s['any_same'] == 0.5 and s['mean_same'] == 0.5
    assert len(s['overlap']['same source']) == 2 and len(s['overlap']['other source']) == 6
    assert min(s['overlap']['same source']) > max(s['overlap']['other source'])
    assert ra.jaccard(['a', 'b'], ['b', 'c']) == pytest.approx(1 / 3)


def test_report_reads_real_files_and_refuses_a_neighbour_file_from_other_annotations(tmp_path):
    annos = [{'video_id': 'a.0', 'vast_cap': 'a dog runs on the beach', 'vision_cap': ['a dog', 'a beach']},
             {'video_id': 'a.1', 'vast_cap': 'a dog runs on the sand', 'vision_cap': ['a dog']},
             {'video_id': 'b.0', 'vast_cap': 'a man plays guitar', 'vision_cap': ['a man']}]
    train = tmp_path / 'train.json'
    train.write_text(json.dumps(annos))
    bench = tmp_path / 'bench' / 'msrvtt'
    bench.mkdir(parents=True)
    (bench / 'descs_ret_train.json').write_text(json.dumps([{'video_id': 'v', 'desc': ['a short query']}]))
    nbf = tmp_path / 'nb.pt'
    torch.save({'ids': ['a.0', 'a.1', 'b.0'], 'neighbours': torch.tensor([[1], [0], [0]]), 'frames': 8}, nbf)
    lines, rc = ra.report(str(train), str(nbf), str(tmp_path / 'bench'))
    text = '\n'.join(lines)
    assert rc == 0
    assert '3 clips from 2 source videos' in text
    assert 'train: vision_cap' in text and 'msrvtt train queries' in text
    assert 'nearest 66.7%' in text
    assert 'didemo train queries' in text and 'not found' in text        # absent files are named

    torch.save({'ids': ['zzz.0'], 'neighbours': torch.tensor([[0]])}, nbf)
    lines, rc = ra.report(str(train), str(nbf), str(tmp_path / 'bench'))
    assert rc == 1 and 'MISMATCH' in '\n'.join(lines)
    lines, rc = ra.report(str(train), str(tmp_path / 'none.pt'), str(tmp_path / 'bench'))
    assert rc == 1 and 'NOT FOUND' in '\n'.join(lines)
