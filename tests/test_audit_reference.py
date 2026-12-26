"""audit_lora_weights.py --reference: a full fine-tune's vision encoder is checked against the
frozen backbone of an adapter run, because the initialisation file holds no vision weights."""
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCRIPT = os.path.join(ROOT, 'scripts', 'audit_lora_weights.py')


def _save(path, sd):
    torch.save({'model': sd}, path)


def _run(tmp, ckpt, ref=None):
    cmd = [sys.executable, SCRIPT, '--require-trained', '--init', str(tmp / 'init.pt'), '--out', str(tmp / 'out.txt')]
    if ref:
        cmd += ['--reference', str(ref)]
    return subprocess.run(cmd + [str(ckpt)], capture_output=True, text=True)


def test_full_finetune_vision_encoder_is_checked_against_a_frozen_adapter_run(tmp_path):
    v0, a0, m0 = torch.ones(2, 2), torch.ones(2), torch.ones(3)
    _save(tmp_path / 'init.pt', {'audio_encoder.w': a0, 'multimodal_encoder.w': m0})       # no vision weights
    adapter = {'vision_encoder.l.base.weight': v0, 'vision_encoder.l.lora_B': torch.ones(1),
               'audio_encoder.w': a0, 'audio_encoder.lora_B': torch.ones(1),
               'multimodal_encoder.w': m0, 'multimodal_encoder.lora_B': torch.ones(1)}
    _save(tmp_path / 'adapter.pt', adapter)
    full = {'vision_encoder.l.weight': v0 + 0.1, 'audio_encoder.w': a0 + 0.1, 'multimodal_encoder.w': m0 + 0.1}
    _save(tmp_path / 'full.pt', full)
    r = _run(tmp_path, tmp_path / 'full.pt')                       # nothing to compare vision with
    assert r.returncode == 1 and 'vision_encoder' in r.stderr
    r = _run(tmp_path, tmp_path / 'full.pt', tmp_path / 'adapter.pt')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'compared with the frozen backbone of --reference' in r.stdout
    frozen = dict(full, **{'vision_encoder.l.weight': v0})         # a vision encoder that never moved
    _save(tmp_path / 'frozen.pt', frozen)
    r = _run(tmp_path, tmp_path / 'frozen.pt', tmp_path / 'adapter.pt')
    assert r.returncode == 1 and 'vision_encoder' in r.stderr
    # a reference whose backbones are not known to be frozen (no adapters) is refused
    r = _run(tmp_path, tmp_path / 'full.pt', tmp_path / 'full.pt')
    assert r.returncode != 0 and 'no adapters' in (r.stdout + r.stderr)
