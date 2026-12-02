import contextlib
import math
import torch
import torch.nn as nn

# LoRA for the three frozen backbones (plan item 1.3.1) -- genuinely new here: the trunk has no
# adapter code anywhere (GRAM full-finetunes). Injected into the attention W_q and W_v only,
# per-modality rank r in {4, 8, 16} (A6 sweeps ranks incl. asymmetric). merge()/unmerge() folds
# the update into the frozen weight for zero-overhead inference and exact round-trip.
#
# Attention naming across the backbones:
#   text  (BERT)          : .query / .value          (separate nn.Linear)
#   audio (BEATs)         : .q_proj / .v_proj        (separate nn.Linear)
#   vision (EVA-CLIP)     : .q_proj / .v_proj  OR a fused .qkv nn.Linear (subln off)
# Separate layers get LoRALinear; a fused qkv gets LoRAQKVLinear updating only the q and v
# slices of the output.

_Q_NAMES = ('q_proj', 'query')
_V_NAMES = ('v_proj', 'value')
_QKV_NAMES = ('qkv',)


class _EffectiveWeightMixin:
    """Some trunk call sites bypass the module call and read the raw tensor -- EVA-CLIP's
    Attention does F.linear(x, self.qkv.weight, ...) and BEATs' fairseq-style MHA
    torch.cat's q/k/v_proj.weight in its fast path. Exposing `weight`/`bias` as the
    EFFECTIVE tensors (base + LoRA delta, unmerged; plain base when merged -- the delta is
    already folded in) makes the wrappers transparent to every such site, with gradients
    flowing to lora_A/B through the delta exactly as through the module call."""

    @property
    def _delta_active(self):
        """False when the delta must not be applied: already folded into base (merged), or
        switched off for this forward by lora_disabled()."""
        return self.enabled and not self.merged

    @property
    def weight(self):
        w = self.base.weight
        if not self._delta_active:
            return w
        return w + self._delta().to(w.dtype)

    @property
    def bias(self):
        return self.base.bias


class LoRALinear(_EffectiveWeightMixin, nn.Module):
    """Wraps a frozen nn.Linear with a rank-r update: y = W x + (alpha/r) * B A x."""

    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))     # B zero-init => identity at step 0
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False
        self.enabled = True

    def _delta(self):
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x):
        out = self.base(x)
        if self._delta_active:
            h = self.lora_dropout(x) @ self.lora_A.T.to(x.dtype)
            out = out + (h @ self.lora_B.T.to(x.dtype)) * self.scaling
        return out

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self._delta().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self._delta().to(self.base.weight.dtype)
            self.merged = False


class LoRAQKVLinear(_EffectiveWeightMixin, nn.Module):
    """LoRA on the q and v slices of a fused qkv nn.Linear (out_features = 3 * d).
    k stays frozen with no update, matching the W_q/W_v-only recipe."""

    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        assert isinstance(base, nn.Linear) and base.out_features % 3 == 0
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.d = base.out_features // 3
        self.r = r
        self.scaling = alpha / r
        self.lora_A_q = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B_q = nn.Parameter(torch.zeros(self.d, r))
        self.lora_A_v = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B_v = nn.Parameter(torch.zeros(self.d, r))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False
        self.enabled = True

    def _delta(self):
        delta = torch.zeros_like(self.base.weight, dtype=self.lora_A_q.dtype)
        delta[:self.d] = (self.lora_B_q @ self.lora_A_q) * self.scaling
        delta[2 * self.d:] = (self.lora_B_v @ self.lora_A_v) * self.scaling
        return delta

    def forward(self, x):
        out = self.base(x)
        if self._delta_active:
            xd = self.lora_dropout(x)
            dq = (xd @ self.lora_A_q.T.to(x.dtype)) @ self.lora_B_q.T.to(x.dtype) * self.scaling
            dv = (xd @ self.lora_A_v.T.to(x.dtype)) @ self.lora_B_v.T.to(x.dtype) * self.scaling
            out = torch.cat((out[..., :self.d] + dq,
                             out[..., self.d:2 * self.d],
                             out[..., 2 * self.d:] + dv), dim=-1)
        return out

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self._delta().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self._delta().to(self.base.weight.dtype)
            self.merged = False


def inject_lora(module, r=8, alpha=16, dropout=0.0, prefix=''):
    """Replace every attention W_q / W_v (or fused qkv) nn.Linear under `module` with its LoRA
    wrapper. Returns the list of wrapped module paths. Idempotent: already-wrapped layers are
    skipped."""
    wrapped = []
    for name, child in list(module.named_children()):
        path = f'{prefix}.{name}' if prefix else name
        if isinstance(child, (LoRALinear, LoRAQKVLinear)):
            continue
        if isinstance(child, nn.Linear) and name in _QKV_NAMES:
            setattr(module, name, LoRAQKVLinear(child, r=r, alpha=alpha, dropout=dropout))
            wrapped.append(path)
        elif isinstance(child, nn.Linear) and name in _Q_NAMES + _V_NAMES:
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            wrapped.append(path)
        else:
            wrapped += inject_lora(child, r=r, alpha=alpha, dropout=dropout, prefix=path)
    return wrapped


def lora_modules(module):
    for m in module.modules():
        if isinstance(m, (LoRALinear, LoRAQKVLinear)):
            yield m


@contextlib.contextmanager
def lora_disabled(module):
    """Run a forward pass through the FROZEN backbone, with every adapter switched off.

    The two stages of the retrieval system want different weights. The dual encoder is what
    the adapters were trained for -- a contrastive retrieval objective -- and it should keep
    them. The reranker is a cross-encoder plus an ITM head that came pretrained and was never
    trained again here: the retrieval loss reaches its BERT through the same `multimodal_encoder`
    adapters, so every LoRA step drifts the cross-encoder away from the calibration its own
    frozen head expects, for a gradient that is not the ITM objective. This context gives that
    stage back the weights its head was fitted to.

    Refuses when the adapters are merged: the delta is folded into the base weight there, so
    there is nothing left to switch off and returning silently would produce a pass that
    LOOKS adapter-free and is not.
    """
    mods = [m for m in lora_modules(module)]
    merged = [m for m in mods if m.merged]
    if merged:
        raise RuntimeError(
            'lora_disabled() on %d merged adapter(s): the delta is already folded into the '
            'base weight, so it cannot be switched off. unmerge_all() first.' % len(merged))
    prev = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield len(mods)
    finally:
        for m, p in zip(mods, prev):
            m.enabled = p


def merge_all(module):
    for m in module.modules():
        if isinstance(m, (LoRALinear, LoRAQKVLinear)):
            m.merge()


def unmerge_all(module):
    for m in module.modules():
        if isinstance(m, (LoRALinear, LoRAQKVLinear)):
            m.unmerge()


def check_adapter_gradients(model, logger=None):
    """After a backward pass: does every encoder that has trainable adapters send them gradient?

    Returns {encoder: (lora_B tensors with a gradient, trainable lora_B tensors)} and raises if
    an encoder's adapters got none at all. lora_B is the half to look at: B starts at zero, so
    the gradient of A is exactly zero at step one even in a healthy run, while the gradient of
    B is not.

    Why this exists. A LoRA adapter that receives no gradient stays at B = 0, a silent no-op.
    Every LoRA run before Dec 2026 trained no vision or audio adapter that way (gradient
    checkpointing in reentrant mode cut the frozen towers off, utils/grad_checkpoint.py), and
    nothing failed. Called once from utils/pipeline.train after the first backward.
    """
    stats = {}
    for k, p in model.named_parameters():
        if 'lora_B' not in k or not p.requires_grad:
            continue
        name = k[7:] if k.startswith('module.') else k
        enc = name.split('.')[0]
        got, tot = stats.get(enc, (0, 0))
        stats[enc] = (got + int(p.grad is not None and bool(p.grad.abs().sum() > 0)), tot + 1)
    if logger is not None:
        for enc, (got, tot) in stats.items():
            logger.info('[LoRA] %s: %d of %d adapter B tensors received gradient' % (enc, got, tot))
    dead = [enc for enc, (got, tot) in stats.items() if got == 0]
    if dead:
        raise RuntimeError(
            'LoRA adapters in %s received NO gradient on the first backward pass (of %s trainable '
            'B tensors). They would stay at their zero initialisation for the whole run and the '
            'encoder would be exactly its frozen starting weights. Check gradient checkpointing '
            '(utils/grad_checkpoint.py) and anything that detaches the encoder output.'
            % (', '.join(dead), {e: stats[e][1] for e in dead}))
    return stats


def check_trainable_gradients(model, logger=None, require=()):
    """After a backward pass: which trainable parameter groups received gradient?

    Groups are top-level modules, with a BERT layer's cross-attention counted as its own group.
    Returns {group: (tensors with a non-zero gradient, trainable tensors)}; raises if a group
    named in `require` has trainable tensors and none of them got gradient. Used for
    reranker-only fine-tuning, where everything that trains is a non-adapter weight and the
    adapter check above has nothing to look at.
    """
    stats = {}
    for k, p in model.named_parameters():
        if not p.requires_grad:
            continue
        name = k[7:] if k.startswith('module.') else k
        group = 'crossattention' if '.crossattention.' in name else name.split('.')[0]
        got, tot = stats.get(group, (0, 0))
        stats[group] = (got + int(p.grad is not None and bool(p.grad.abs().sum() > 0)), tot + 1)
    if logger is not None:
        logger.info('[GRAD] trainable tensors with gradient after the first backward: %s'
                    % ', '.join('%s %d/%d' % (g, a, b) for g, (a, b) in sorted(stats.items())))
    missing = [g for g in require if g not in stats]
    dead = [g for g in require if g in stats and stats[g][0] == 0]
    if missing or dead:
        raise RuntimeError(
            'reranker-only training: %s%s. These parameters would not train and the run would '
            'report a fine-tuned reranker that is the starting one.'
            % ('no trainable tensors in %s; ' % missing if missing else '',
               'no gradient reached %s' % dead if dead else ''))
    return stats


def setup_lora_backbones(model, cfg, logger=None):
    """Shared LoRA wiring for every model class that trains adapters on the trunk (SCA, the
    GRAM-LoRA parity baseline, the PMRL head): inject into the attention W_q/W_v of the three
    backbones with per-modality ranks. Returns the list of wrapped module paths (feed it to
    remap_lora_checkpoint in modify_checkpoint). An encoder that yields ZERO wrapped layers is
    a hard error -- a silent no-op adapter would "train" a fully frozen model."""
    wrapped_all = []
    lora_alpha = int(getattr(cfg, 'lora_alpha', 16))
    lora_dropout = float(getattr(cfg, 'lora_dropout', 0.0))
    for enc_name, r_key in (('vision_encoder', 'lora_r_vision'),
                            ('audio_encoder', 'lora_r_audio'),
                            ('multimodal_encoder', 'lora_r_text')):
        r = int(getattr(cfg, r_key, 8))
        if r <= 0 or not hasattr(model, enc_name):
            continue
        wrapped = inject_lora(getattr(model, enc_name), r=r, alpha=lora_alpha,
                              dropout=lora_dropout, prefix=enc_name)
        if not wrapped:
            raise RuntimeError(
                f'[LoRA] use_lora=true but no attention W_q/W_v layer was found in '
                f'{enc_name} -- naming drift in the encoder? Refusing to run with a '
                f'zero-parameter adapter.')
        wrapped_all += wrapped
        if logger is not None:
            logger.info(f'[LoRA] {enc_name}: r={r}, wrapped {len(wrapped)} layers')
    return wrapped_all


def remap_lora_checkpoint(checkpoint, wrapped_paths):
    """A LoRA-wrapped linear renames <path>.weight -> <path>.base.weight. Remap a pretrained
    state dict (VAST ckpt, GRAM ckpts) so the frozen base weights still load after injection.
    Non-wrapped keys pass through untouched; LoRA A/B keys are absent from old checkpoints by
    construction (load_state_dict(strict=False) reports them as missing, which is correct)."""
    wrapped = set(wrapped_paths)
    remapped = {}
    for k, v in checkpoint.items():
        stem, _, leaf = k.rpartition('.')
        if stem in wrapped and leaf in ('weight', 'bias'):
            remapped[f'{stem}.base.{leaf}'] = v
        else:
            remapped[k] = v
    return remapped


def lora_parameters(module):
    """Iterator over (name, param) of all LoRA A/B matrices -- the optimizer's LoRA group."""
    for name, p in module.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            yield name, p
