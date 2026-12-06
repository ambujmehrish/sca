"""utils/fast_exists.py: the listing-backed existence check gives the SAME answers as the real one."""
import os
import sys

import pytest

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO)
from utils import fast_exists as fe  # noqa: E402


@pytest.fixture
def media(tmp_path):
    d = tmp_path / 'clips'
    d.mkdir()
    for i in range(40):
        (d / ('c%02d.mp4' % i)).write_bytes(b'x')
    (d / 'sub').mkdir()
    os.symlink(str(d / 'c00.mp4'), str(d / 'good_link.mp4'))
    os.symlink(str(d / 'nowhere.mp4'), str(d / 'broken_link.mp4'))
    return d


def test_same_answers_as_the_real_check(media, tmp_path):
    real = os.path.exists
    probes = [str(media / n) for n in ('c00.mp4', 'c39.mp4', 'c40.mp4', 'zzz.wav', 'sub', 'good_link.mp4',
                                       'broken_link.mp4', '')]
    probes += [str(media) + '/c01.mp4', str(media) + '//c01.mp4', str(media / 'sub' / 'x.mp4'),
               str(tmp_path / 'elsewhere.txt'), str(tmp_path), 'relative/name.mp4', '']
    want = [real(p) for p in probes]
    with fe.listed_dirs([str(media)]):
        assert os.path.exists is not real
        got = [os.path.exists(p) for p in probes]
    assert got == want
    assert os.path.exists is real                      # restored


def test_listing_is_what_answers_inside_the_directory(media, monkeypatch):
    """Inside a listed directory no filesystem call is made for plain files and absent names."""
    real = os.path.exists
    calls = []

    def spy(p):
        calls.append(p)
        return real(p)
    monkeypatch.setattr(os.path, 'exists', spy)
    with fe.listed_dirs([str(media)], sample=5):
        n_check = len(calls)                           # the self-check's sampled names
        assert os.path.exists(str(media / 'c07.mp4')) is True
        assert os.path.exists(str(media / 'missing.mp4')) is False
        assert len(calls) == n_check                   # answered from the listing
        assert os.path.exists(str(media / 'broken_link.mp4')) is False
        assert os.path.exists(str(media / 'good_link.mp4')) is True
        assert len(calls) == n_check + 2               # symbolic links go to the real check
    assert os.path.exists is spy


def test_restored_when_the_block_raises(media):
    real = os.path.exists
    with pytest.raises(ValueError):
        with fe.listed_dirs([str(media)]):
            raise ValueError('boom')
    assert os.path.exists is real


def test_a_listing_that_disagrees_with_the_filesystem_is_refused(media, monkeypatch):
    real = os.path.exists
    monkeypatch.setattr(os.path, 'exists', lambda p: False if str(p).endswith('.mp4') else real(p))
    with pytest.raises(RuntimeError, match='disagrees with the filesystem'):
        with fe.listed_dirs([str(media)]):
            pass


def test_no_directories_means_no_patch(tmp_path):
    real = os.path.exists
    with fe.listed_dirs([str(tmp_path / 'not_there')]):
        assert os.path.exists is real
    with fe.listed_dirs([]):
        assert os.path.exists is real


def test_filter_like_the_training_dataset_keeps_the_same_clips(tmp_path):
    """The dataset's rule (audio AND video file present), evaluated both ways on one corpus."""
    v, a = tmp_path / 'clips', tmp_path / 'audios_wav'
    v.mkdir()
    a.mkdir()
    ids = ['clip.%d.x' % i for i in range(300)]        # ids with dots, as in the real annotation
    for i, c in enumerate(ids):
        if i % 7:
            (v / (c + '.mp4')).write_bytes(b'x')
        if i % 5:
            (a / (c + '.wav')).write_bytes(b'x')

    def kept():
        return [c for c in ids if os.path.exists(os.path.join(str(a), c + '.wav'))
                and os.path.exists(os.path.join(str(v), c + '.mp4'))]
    slow = kept()
    with fe.listed_dirs([str(v), str(a)]):
        fast = kept()
    assert fast == slow and 0 < len(slow) < len(ids)


def test_media_dirs_reads_the_entry(tmp_path):
    from easydict import EasyDict as edict
    (tmp_path / 'v').mkdir()
    d = edict({'vision': str(tmp_path / 'v'), 'audio': str(tmp_path / 'missing'), 'txt': 'x.json'})
    assert fe.media_dirs(d) == [str(tmp_path / 'v')]
    assert fe.media_dirs(edict({'txt': 'x.json'})) == []


def test_both_training_dataset_constructions_use_it():
    b = open(os.path.join(REPO, 'utils', 'build_dataloader.py')).read()
    train = b[b.index('def create_train_dataloaders'):b.index('def create_val_dataloaders')]
    assert 'with listed_dirs(media_dirs(d_cfg), LOGGER):\n            dataset = data_registry[d_cfg.type](d_cfg, args)' in train
    m = open(os.path.join(REPO, 'scripts', 'mine_hard_negatives.py')).read()
    assert 'with listed_dirs(media_dirs(d_cfg), LOGGER):\n            dataset = data_registry[d_cfg.type](d_cfg, args)' in m
    assert m.count('data_registry[d_cfg.type](d_cfg, args)') == 1          # the only construction, and it is wrapped
