#!/usr/bin/env python3
"""Did the LoRA adapters of a trained checkpoint ever move?  Read-only, CPU.

    python3 scripts/audit_lora_weights.py --init <VAST init .pt> --out <report.txt> <ckpt.pt> [...]

A LoRA update is B @ A with B initialised to zero, so an adapter that never received a gradient
has B == 0 exactly and is a no-op. For each checkpoint, per encoder:
  - how many lora_B tensors there are, how many are exactly zero, and the largest |B| entry;
  - how many of the encoder's own (non-adapter) tensors are bit-identical to the initialisation.
The trainable heads are listed with whether they changed, as a positive control.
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


def report(path, init, out):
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
        same = diff = 0
        for k, v in sd.items():
            if not k.startswith(enc + '.') or 'lora_' in k:
                continue
            k0 = k.replace('.base.', '.')            # a LoRA wrapper keeps the frozen layer as .base
            if k0 in init and init[k0].shape == v.shape and v.is_floating_point():
                if torch.equal(init[k0].to(v.dtype), v):
                    same += 1
                else:
                    diff += 1
        out.append('%-20s %8d %8d %12.3e | %10d %10d %10d' % (enc, len(b), zero, mx, same + diff, same, diff))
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
    ap.add_argument('--require-trained', action='store_true',
                    help='exit 1 if a checkpoint has an encoder whose adapters are all exactly zero')
    ap.add_argument('ckpts', nargs='+')
    a = ap.parse_args()
    init = load(a.init)
    lines = ['LoRA adapters and encoder weights of trained checkpoints, against the initialisation',
             'init: %s' % a.init, '']
    bad = []
    for p in a.ckpts:
        if not os.path.isfile(p):
            lines += ['== %s  MISSING' % p, '']
            bad.append('%s: missing' % p)
            continue
        dead = report(p, init, lines)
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
