"""scripts/run_with_forkserver.py: the opt-in row-chunked volume scorer is exact."""
import os
import subprocess
import sys
import textwrap

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import run_with_forkserver as rwf  # noqa: E402

# BaryBind's utils/volume.py volume_computation3, verbatim in substance
VOLUME_PY = textwrap.dedent('''
    import torch
    def volume_computation3(language, video, audio):
        batch_size2 = video.shape[0]
        bary = language.unsqueeze(1)
        b = bary.expand(-1, batch_size2, -1)
        v = bary - video.unsqueeze(0)
        a = bary - audio.unsqueeze(0)
        diffs = torch.stack([b, v, a], dim=2)
        G_new = torch.matmul(diffs, diffs.transpose(-1, -2))
        return torch.sqrt(torch.abs(torch.det(G_new.float())))
    def volume_computation2(language, video):
        batch_size2 = video.shape[0]
        bary = language.unsqueeze(1)
        b = bary.expand(-1, batch_size2, -1)
        v = bary - video.unsqueeze(0)
        diffs = torch.stack([b, v], dim=2)
        G_new = torch.matmul(diffs, diffs.transpose(-1, -2))
        return torch.sqrt(torch.abs(torch.det(G_new.float())))
''')


def _module(tmp_path):
    pkg = tmp_path / 'bb' / 'utils'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    (pkg / 'volume.py').write_text(VOLUME_PY)
    return tmp_path / 'bb'


def test_chunked_scores_equal_the_original_and_ranking_is_unchanged(tmp_path):
    ns = {}
    exec(VOLUME_PY, ns)
    g = torch.Generator().manual_seed(0)
    lang, vid, aud = (torch.nn.functional.normalize(torch.randn(37, 16, generator=g), dim=-1) for _ in range(3))
    for fn, args in ((ns['volume_computation3'], (vid, aud)), (ns['volume_computation2'], (vid,))):
        ref = fn(lang, *args)
        for rows in (1, 5, 36, 37, 100):
            got = rwf.chunk_rows(fn, rows)(lang, *args)
            assert got.shape == ref.shape
            assert torch.allclose(got, ref, rtol=0, atol=1e-6), rows
            assert torch.equal(got.argsort(dim=1), ref.argsort(dim=1)), rows


def test_patch_replaces_their_functions_before_anything_imports_them(tmp_path):
    bb = _module(tmp_path)
    probe = tmp_path / 'probe.py'
    probe.write_text(textwrap.dedent('''
        import sys
        from utils.volume import volume_computation3, volume_computation2
        assert getattr(volume_computation3, 'chunk_rows', None) == 4, 'not patched'
        assert getattr(volume_computation2, 'chunk_rows', None) == 4, 'not patched'
        print('PATCHED-OK')
    '''))
    (bb / 'run.py').write_text(probe.read_text())
    env = dict(os.environ, VOLUME_CHUNK_ROWS='4', GRAM_MP_CTX='spawn')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_with_forkserver.py'), './run.py'],
                       cwd=str(bb), env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'PATCHED-OK' in r.stdout and 'text rows at a time' in r.stdout


def test_without_the_variable_nothing_is_patched_and_bad_values_are_refused(tmp_path):
    bb = _module(tmp_path)
    (bb / 'run.py').write_text('from utils.volume import volume_computation3 as f\n'
                               'assert not hasattr(f, "chunk_rows")\nprint("UNPATCHED-OK")\n')
    env = {k: v for k, v in os.environ.items() if k != 'VOLUME_CHUNK_ROWS'}
    env['GRAM_MP_CTX'] = 'spawn'
    env['PYTHONPATH'] = str(bb)          # barybind_authors.sh exports PYTHONPATH=$BB_ROOT
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_with_forkserver.py'), './run.py'],
                       cwd=str(bb), env=env, capture_output=True, text=True)
    assert r.returncode == 0 and 'UNPATCHED-OK' in r.stdout, r.stdout + r.stderr
    env['VOLUME_CHUNK_ROWS'] = 'zero'
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_with_forkserver.py'), './run.py'],
                       cwd=str(bb), env=env, capture_output=True, text=True)
    assert r.returncode != 0 and 'not a positive row count' in (r.stdout + r.stderr)
