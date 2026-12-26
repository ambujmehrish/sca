#!/usr/bin/env python3
"""Did the LoRA adapters of a trained checkpoint ever move?  Read-only, CPU.

    python3 scripts/audit_lora_weights.py --init <VAST init .pt> --out <report.txt> <ckpt.pt> [...]

A LoRA update is B @ A with B initialised to zero, so an adapter that never received a gradient
has B == 0 exactly and is a no-op. For each checkpoint, per encoder:
  - how many lora_B tensors there are, how many are exactly zero, and the largest |B| entry;
  - how many of the encoder's own (non-adapter) tensors are bit-identical to the initialisation.
The trainable heads are listed with whether they changed, as a positive control.

--reference <ckpt of an adapter run>: the initialisation file holds no vision-encoder weights
(they come from a separate file), so a full fine-tune's vision encoder has nothing to be
compared with there. An adapter run keeps every backbone frozen, so its backbone tensors ARE the
initial values: an encoder with no comparable tensor in --init is compared with those instead.
An encoder without adapters that can be compared with neither counts as not trained.
"""
import argparse
import os
import sys
from collections import OrderedDict

import torch

ENCODERS = ('vision_encoder', 'audio_encoder', 'multimodal_encoder')


def load(path):
    sd = torch.load(path, map_location='cpu')
    sd = sd.get('model', sd)
    return OrderedDict((k[7:] if k.startswith('module.') else k, v) for k, v in sd.items()
                       if torch.is_tensor(v))


def frozen_base(ref):
    """{key: tensor} of the frozen backbone tensors of an adapter-run checkpoint, under the names
    the same tensors have without adapters; None unless every encoder there has adapters (only
    then are its backbones known to be frozen at their initial values)."""
    if ref is None:
        return None
    for enc in ENCODERS:
        if not any(k.startswith(enc + '.') and 'lora_B' in k for k in ref):
            raise SystemExit('FATAL: --reference has no adapters in %s, so its weights there are not '
                             'known to be the initial ones' % enc)
    return {k.replace('.base.', '.'): v for k, v in ref.items()
            if k.split('.')[0] in ENCODERS and 'lora_' not in k}


def compare(sd, enc, other):
    same = diff = 0
    for k, v in sd.items():
        if not k.startswith(enc + '.') or 'lora_' in k:
            continue
        k0 = k.replace('.base.', '.')            # a LoRA wrapper keeps the frozen layer as .base
        if k0 in other and other[k0].shape == v.shape and v.is_floating_point():
            if torch.equal(other[k0].to(v.dtype), v):
                same += 1
            else:
                diff += 1
    return same, diff


def report(path, init, out, ref=None):
    """Appends the report for one checkpoint; returns the encoders whose adapters are all zero."""
    sd = load(path)
    untrained = []
    out.append('== %s  (%d tensors)' % (path, len(sd)))
    out.append('%-20s %8s %8s %12s | %10s %10s %10s' % (
        'encoder', 'lora_B', 'all-zero', 'max |B|', 'base', 'identical', 'changed'))
    for enc in ENCODERS:
        b = [(k, v) for k, v in sd.items() if k.startswith(enc + '.') and 'lora_B' in k]
        zero = sum(int(v.abs().max() == 0) for _, v in b)
        mx = max((float(v.abs().max()) for _, v in b), default=float('nan'))
        if b and zero == len(b):
            untrained.append(enc)
        same, diff = compare(sd, enc, init)
        note = ''
        if same + diff == 0 and ref is not None:
            same, diff = compare(sd, enc, ref)
            note = '   (compared with the frozen backbone of --reference)'
        out.append('%-20s %8d %8d %12.3e | %10d %10d %10d%s' % (enc, len(b), zero, mx, same + diff, same, diff, note))
        if not b and diff == 0:
            # no adapters (a full fine-tune): then the encoder's own weights must have moved
            untrained.append(enc)
    out.append('trainable heads (positive control: these should have changed):')
    for k, v in sd.items():
        top = k.split('.')[0]
        if top in ENCODERS or 'lora_' in k or not v.is_floating_point():
            continue
        if k in init and init[k].shape == v.shape:
            d = float((init[k].to(v.dtype) - v).abs().max())
            out.append('  %-52s max |change| %.3e' % (k, d))
        else:
            out.append('  %-52s (not comparable: %s)' % (k, 'absent in init' if k not in init else 'shape differs'))
    out.append('')
    return untrained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reference', default=None,
                    help='checkpoint of an adapter run: its frozen backbones are the initial values of '
                         'any encoder the --init file does not hold')
    ap.add_argument('--require-trained', action='store_true',
                    help='exit 1 if a checkpoint has an encoder whose adapters are all exactly zero')
    ap.add_argument('ckpts', nargs='+')
    a = ap.parse_args()
    init = load(a.init)
    ref = frozen_base(load(a.reference)) if a.reference else None
    lines = ['LoRA adapters and encoder weights of trained checkpoints, against the initialisation',
             'init: %s' % a.init] + (['reference: %s' % a.reference] if a.reference else []) + ['']
    bad = []
    for p in a.ckpts:
        if not os.path.isfile(p):
            lines += ['== %s  MISSING' % p, '']
            bad.append('%s: missing' % p)
            continue
        dead = report(p, init, lines, ref)
        if dead:
            bad.append('%s: not trained in %s (adapters all zero, or no adapters and no weight changed)'
                       % (p, ', '.join(dead)))
    text = '\n'.join(lines)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    open(a.out, 'w').write(text + '\n')
    print(text)
    if a.require_trained and bad:
        print('NOT TRAINED: ' + '; '.join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
