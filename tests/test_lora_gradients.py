"""LoRA adapters must LEARN under the settings training is launched with.

The bug this guards against: every training launcher passes --checkpointing true, and
torch.utils.checkpoint's reentrant mode (the default on the cluster's torch 2.1.2) passes no
gradient into a block whose inputs do not require grad. With LoRA the embeddings before the
first block are frozen, so the whole vision and audio towers were cut off and their adapters
stayed at zero for every LoRA run. The older tests checked that adapters are wired in; none
checked that a gradient reaches them through a checkpointed encoder.

These tests run in an environment without torchvision / torchaudio / transformers: the real
EVA-CLIP and BEATs encoder classes are imported with those optional packages stubbed, because
a test that is skipped protects nothing.
"""
import importlib
import os
import re
import sys
import types
import warnings

import pytest
import torch
import torch.nn as nn

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)

from model.lora import (check_adapter_gradients, check_trainable_gradients,   # noqa: E402
                        inject_lora)
from utils.grad_checkpoint import checkpoint                     # noqa: E402


class _Stubs:
    """Stand-ins for optional packages this environment lacks, present only while an encoder
    file is being imported. They are removed afterwards so other test modules still see the
    packages as missing (their pytest.importorskip must keep skipping, not half-import)."""

    def __init__(self, *names):
        self.names, self.added = names, []

    def __enter__(self):
        for n in self.names:
            if n in sys.modules:
                continue
            try:
                importlib.import_module(n)
            except Exception:
                m = types.ModuleType(n)
                m.__path__ = []
                sys.modules[n] = m
                self.added.append(n)
        return self

    def __exit__(self, *exc):
        for n in self.added:
            sys.modules.pop(n, None)


def _private_package(alias, rel_dir):
    """Import encoder files without running the package __init__ (which pulls in everything)."""
    if alias not in sys.modules:
        pkg = types.ModuleType(alias)
        pkg.__path__ = [os.path.join(ROOT, rel_dir)]
        sys.modules[alias] = pkg
    return alias


def _eva():
    with _Stubs('torchvision', 'torchvision.ops', 'torchvision.ops.misc', 'torchvision.transforms',
                'torchvision.transforms.functional', 'einops', 'xformers', 'xformers.ops', 'timm',
                'timm.models', 'timm.models.layers', 'timm.layers'):
        for attr in ('rearrange', 'repeat'):
            if not hasattr(sys.modules['einops'], attr):
                setattr(sys.modules['einops'], attr, None)
        if not hasattr(sys.modules['torchvision.ops.misc'], 'FrozenBatchNorm2d'):
            sys.modules['torchvision.ops.misc'].FrozenBatchNorm2d = type('FrozenBatchNorm2d', (nn.Module,), {})
        return importlib.import_module(
            _private_package('_evapkg', 'model/vision_encoders/evaclip') + '.eva_vit_model')


def _beats():
    with _Stubs('torchaudio', 'torchaudio.compliance', 'torchaudio.compliance.kaldi'):
        return importlib.import_module(
            _private_package('_beatspkg', 'model/audio_encoders/beats') + '.beats')


def _freeze_all_but_lora(m):
    """What utils/build_optimizer.py does to a backbone under use_lora."""
    for k, v in m.named_parameters():
        v.requires_grad = 'lora_' in k


def _lora_b_grads(m):
    return [(k, p.grad) for k, p in m.named_parameters() if 'lora_B' in k]


# ------------------------------------------------------------- the helper itself
class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(4, 4)

    def forward(self, x):
        return self.w(x)


def test_checkpoint_reaches_parameters_behind_a_frozen_input():
    blk, x = _Block(), torch.randn(2, 4)            # x does not require grad: a frozen embedding
    out = checkpoint(blk, x)
    assert out.requires_grad
    out.sum().backward()
    assert blk.w.weight.grad is not None and blk.w.weight.grad.abs().sum() > 0


def test_the_reentrant_mode_is_the_one_that_cut_the_gradient():
    """Documents the bug: the same call in reentrant mode returns a graph-less output."""
    import torch.utils.checkpoint as tuc
    blk, x = _Block(), torch.randn(2, 4)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = tuc.checkpoint(blk, x, use_reentrant=True)
    assert not out.requires_grad
    assert any('None of the inputs have requires_grad=True' in str(i.message) for i in w)


def test_no_encoder_calls_torch_checkpoint_directly():
    """Every checkpoint call in model/ goes through utils/grad_checkpoint.py."""
    bad = []
    for d, _, files in os.walk(os.path.join(ROOT, 'model')):
        for f in files:
            if not f.endswith('.py'):
                continue
            src = open(os.path.join(d, f), errors='replace').read()
            src = re.sub(r'(?m)^\s*#.*$', '', src)
            if re.search(r'torch\.utils\.checkpoint\.checkpoint\(|\bcheckpoint\.checkpoint\(|'
                         r'from torch\.utils\.checkpoint import checkpoint', src):
                bad.append(os.path.relpath(os.path.join(d, f), ROOT))
    assert not bad, bad


# ------------------------------------------------------------- the real encoders
def _vit(eva, grad_checkpointing):
    torch.manual_seed(0)
    v = eva.EVAVisionTransformer(img_size=28, patch_size=14, embed_dim=32, depth=3, num_heads=2,
                                 mlp_ratio=2.0, qkv_bias=True, drop_path_rate=0.0, xattn=False,
                                 num_classes=0)
    inject_lora(v, r=4, alpha=8)
    _freeze_all_but_lora(v)
    v.train()
    v.set_grad_checkpointing(grad_checkpointing)
    return v


@pytest.mark.parametrize('grad_checkpointing', [False, True])
def test_eva_vision_adapters_get_gradient_with_and_without_checkpointing(grad_checkpointing):
    v = _vit(_eva(), grad_checkpointing)
    out = v(torch.randn(2, 3, 28, 28), return_all_features=True)
    nn.Linear(32, 8)(out[:, 0]).pow(2).sum().backward()
    grads = _lora_b_grads(v)
    assert len(grads) == 6                                  # 3 blocks x (B_q, B_v)
    assert all(g is not None and g.abs().sum() > 0 for _, g in grads), \
        [k for k, g in grads if g is None]


def _beats_encoder(beats, checkpointing):
    torch.manual_seed(0)
    cfg = beats.BEATsConfig({'encoder_layers': 2, 'encoder_embed_dim': 32, 'encoder_ffn_embed_dim': 64,
                             'encoder_attention_heads': 2, 'conv_pos': 8, 'conv_pos_groups': 4,
                             'num_buckets': 16, 'max_distance': 32, 'encoder_layerdrop': 0.0,
                             'dropout': 0.0, 'attention_dropout': 0.0, 'activation_dropout': 0.0,
                             'dropout_input': 0.0})
    enc = beats.TransformerEncoder(cfg, checkpointing=checkpointing)
    inject_lora(enc, r=4, alpha=8)
    _freeze_all_but_lora(enc)
    return enc.train()


@pytest.mark.parametrize('checkpointing', [False, True])
def test_beats_audio_adapters_get_gradient_with_and_without_checkpointing(checkpointing):
    enc = _beats_encoder(_beats(), checkpointing)
    x, _ = enc(torch.randn(2, 12, 32))                       # frozen features in: no grad on x
    x.pow(2).sum().backward()
    grads = _lora_b_grads(enc)
    assert grads and all(g is not None and g.abs().sum() > 0 for _, g in grads), \
        [k for k, g in grads if g is None]


def test_bert_calls_the_helper_in_its_checkpointed_layer_loop():
    """bert.py needs transformers<5 and cannot be imported here; pin the call at source level."""
    src = open(os.path.join(ROOT, 'model/text_encoders/bert/bert.py')).read()
    assert 'from utils.grad_checkpoint import checkpoint as grad_checkpoint' in src
    assert re.search(r'layer_outputs = grad_checkpoint\(\s*create_custom_forward\(layer_module\)', src)


# ------------------------------------------------------------- the training-start guard
class _Tower(nn.Module):
    def __init__(self, cut):
        super().__init__()
        self.query = nn.Linear(4, 4)        # a name inject_lora wraps
        self.cut = cut

    def forward(self, x):
        y = self.query(x)
        return y.detach() if self.cut else y


class _Model(nn.Module):
    def __init__(self, cut_vision=False):
        super().__init__()
        self.vision_encoder = nn.ModuleDict({'blk': _Tower(cut_vision)})
        self.audio_encoder = nn.ModuleDict({'blk': _Tower(False)})
        self.head = nn.Linear(4, 1)
        for enc in (self.vision_encoder, self.audio_encoder):
            inject_lora(enc, r=2, alpha=4)
        _freeze_all_but_lora(self)
        for p in self.head.parameters():
            p.requires_grad = True

    def loss(self):
        x = torch.randn(3, 4)
        return self.head(self.vision_encoder['blk'](x) + self.audio_encoder['blk'](x)).sum()


def test_guard_passes_when_every_encoder_with_adapters_gets_gradient():
    m = _Model()
    m.loss().backward()
    rep = check_adapter_gradients(m)
    assert rep == {'vision_encoder': (1, 1), 'audio_encoder': (1, 1)}


def test_guard_stops_training_when_an_encoders_adapters_get_no_gradient():
    m = _Model(cut_vision=True)
    m.loss().backward()
    with pytest.raises(RuntimeError, match='vision_encoder'):
        check_adapter_gradients(m)


def test_guard_ignores_frozen_adapters_and_models_without_adapters():
    m = _Model(cut_vision=True)
    for k, p in m.named_parameters():
        if k.startswith('vision_encoder') and 'lora_' in k:
            p.requires_grad = False                 # reranker-only fine-tuning freezes them
    m.loss().backward()
    assert check_adapter_gradients(m) == {'audio_encoder': (1, 1)}
    assert check_adapter_gradients(nn.Linear(2, 2)) == {}


class _Reranker(nn.Module):
    def __init__(self, cut_cross=False):
        super().__init__()
        self.multimodal_encoder = nn.ModuleDict({'layer': nn.ModuleDict({
            'attention': nn.Linear(4, 4), 'crossattention': nn.ModuleDict({'q': nn.Linear(4, 4)})})})
        self.itm_head = nn.Linear(4, 2)
        self.cut_cross = cut_cross
        for k, p in self.named_parameters():
            p.requires_grad = '.crossattention.' in k or k.startswith('itm_head')

    def loss(self):
        h = self.multimodal_encoder['layer']['crossattention']['q'](torch.randn(3, 4))
        return self.itm_head(h.detach() if self.cut_cross else h).sum()


def test_reranker_groups_are_reported_and_a_dead_group_stops_the_run():
    m = _Reranker()
    m.loss().backward()
    assert check_trainable_gradients(m, require=('crossattention', 'itm_head')) == {
        'crossattention': (2, 2), 'itm_head': (2, 2)}
    dead = _Reranker(cut_cross=True)
    dead.loss().backward()
    with pytest.raises(RuntimeError, match="no gradient reached \\['crossattention'\\]"):
        check_trainable_gradients(dead, require=('crossattention', 'itm_head'))
    with pytest.raises(RuntimeError, match='no trainable tensors'):
        check_trainable_gradients(m, require=('hidden_trans_vision_multimodal',))
