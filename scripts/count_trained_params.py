#!/usr/bin/env python3
"""How many parameters each row of Table 1 trains.  -> experiments/results/valid/trained_params.json

    python3 scripts/count_trained_params.py \
        --scalar workdir_pretrain/fixed_t9_qweight_only/ckpt \
        --all gram=<GRAM checkpoint> --all pmrl=<PMRL checkpoint> --all barybind=<BaryBind checkpoint>

One rule for every row: a parameter counts as trained when the recipe's optimizer may update it,
and it is counted as a floating-point tensor of the evaluated checkpoint. Read-only, CPU.

  --all KEY=PATH   a recipe that updates every parameter (GRAM, PMRL and BaryBind: no module is
                   frozen in their configs and their optimizer registers every parameter), so the
                   count is every floating-point tensor in the checkpoint.
  --scalar DIR     SCALAR's checkpoint directory. Its optimizer (utils/build_optimizer.py) freezes
                   every tensor of the three backbones except the adapter tensors, so trained =
                   adapter tensors + everything outside the backbones. The optimizer state saved
                   beside the final checkpoint is read as a cross-check: how many of those
                   parameters received at least one update.

A checkpoint that cannot be read is recorded with its error and no number; nothing is estimated.
"""
import argparse
import collections
import json
import os
import re
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(REPO, 'experiments/results/valid/trained_params.json')
BACKBONES = ('vision_encoder', 'audio_encoder', 'multimodal_encoder')
RULE = ('trained = parameters the recipe\'s optimizer may update, counted as floating-point tensors of '
        'the evaluated checkpoint; integer tensors are not parameters and are not counted')


def anon(path):
    """A path inside the repo as it is; one outside it by its last three components only (the
    prefix names the cluster account and the user, which the anonymous paper must not carry)."""
    p = os.path.relpath(os.path.abspath(path), REPO)
    if not p.startswith(os.pardir):
        return p
    return os.path.join('<external>', *os.path.normpath(path).split(os.sep)[-3:])


def load(path):
    import torch
    try:
        sd = torch.load(path, map_location='cpu', mmap=True)     # only shapes are needed
    except (TypeError, RuntimeError, ValueError):                 # older torch, or not a zip checkpoint
        sd = torch.load(path, map_location='cpu')
    return sd


def float_tensors(sd):
    """(name, element count) of every floating-point tensor in a model state dict."""
    import torch
    if isinstance(sd, dict) and isinstance(sd.get('model'), dict):
        sd = sd['model']
    out = []
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point():
            out.append((k[7:] if k.startswith('module.') else k, v.numel()))
    if not out:
        raise ValueError('no floating-point tensors: not a model checkpoint')
    return out


def count_all(path):
    tensors = float_tensors(load(path))
    n = sum(c for _, c in tensors)
    return {'checkpoint': anon(path), 'recipe': 'updates every parameter', 'tensors': len(tensors),
            'all': n, 'trained': n}


def split_scalar(tensors):
    """The optimizer's rule: a tensor is frozen when its name contains a backbone name and it is
    not an adapter tensor. Returns (trained per group, frozen per backbone)."""
    train, frozen = collections.Counter(), collections.Counter()
    for k, n in tensors:
        backbone = next((b for b in BACKBONES if b in k), None)
        if backbone and 'lora_' not in k:
            frozen[backbone] += n
        else:
            train[(backbone + ' adapters') if backbone else k.split('.')[0]] += n
    return train, frozen


def count_scalar(ckpt_dir):
    import torch
    steps = sorted(int(m.group(1)) for m in
                   (re.match(r'model_step_(\d+)\.pt$', n) for n in os.listdir(ckpt_dir)) if m)
    if not steps:
        raise FileNotFoundError('no model_step_N.pt in %s' % ckpt_dir)
    path = os.path.join(ckpt_dir, 'model_step_%d.pt' % steps[-1])      # the final checkpoint
    tensors = float_tensors(load(path))
    train, frozen = split_scalar(tensors)
    adapters = sum(n for k, n in train.items() if k.endswith(' adapters'))
    if adapters == 0:
        raise ValueError('%s holds no adapter tensors: not an adapter-trained checkpoint' % path)
    row = {'checkpoint': anon(path), 'recipe': 'adapters on three frozen backbones + modules outside them',
           'tensors': len(tensors), 'trained': sum(train.values()), 'frozen': sum(frozen.values()),
           'all': sum(train.values()) + sum(frozen.values()), 'adapters': adapters,
           'trained_groups': dict(sorted(train.items(), key=lambda kv: -kv[1])),
           'frozen_groups': dict(sorted(frozen.items(), key=lambda kv: -kv[1]))}
    opt = os.path.join(ckpt_dir, 'optimizer_step_%d.pt' % steps[-1])
    if os.path.isfile(opt):
        o = torch.load(opt, map_location='cpu')
        o = o.get('optimizer', o)
        state = o.get('state', {})
        row['optimizer'] = {
            'file': anon(opt),
            'tensors_registered': sum(len(g['params']) for g in o.get('param_groups', [])),
            'tensors_updated': len(state),
            'updated': sum(e['exp_avg'].numel() for e in state.values() if torch.is_tensor(e.get('exp_avg')))}
    else:
        row['optimizer'] = {'error': 'no %s' % os.path.basename(opt)}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scalar', help="SCALAR's checkpoint directory")
    ap.add_argument('--all', action='append', default=[], metavar='KEY=PATH',
                    help='a checkpoint of a recipe that updates every parameter')
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()

    rows, failed = {}, 0
    jobs = [('scalar', args.scalar, count_scalar)] if args.scalar else []
    for item in args.all:
        key, sep, path = item.partition('=')
        if not sep or not key:
            ap.error('--all takes KEY=PATH, got %r' % item)
        jobs.append((key, path, count_all))
    if not jobs:
        ap.error('nothing to count')
    for key, path, fn in jobs:
        try:
            if not path or not os.path.exists(path):
                raise FileNotFoundError('not found: %r' % path)
            rows[key] = fn(path)
            r = rows[key]
            print('%-9s trained %13s of %13s  (%.3f%%)  %s' % (
                key, format(r['trained'], ','), format(r['all'], ','), 100.0 * r['trained'] / r['all'],
                r['checkpoint']))
        except Exception as e:                       # recorded, never replaced by a guess
            failed += 1
            rows[key] = {'error': '%s: %s' % (type(e).__name__, str(e)[:200])}
            print('%-9s NOT COUNTED: %s' % (key, rows[key]['error']))
    if 'scalar' in rows and 'trained_groups' in rows['scalar']:
        s = rows['scalar']
        print('scalar: adapters %s' % format(s['adapters'], ','))
        for k, n in s['trained_groups'].items():
            print('   trained  %-34s %13s' % (k, format(n, ',')))
        for k, n in s['frozen_groups'].items():
            print('   frozen   %-34s %13s' % (k, format(n, ',')))
        print('   optimizer:', json.dumps(s['optimizer']))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'rule': RULE, 'rows': rows}, f, indent=1, sort_keys=True)
        f.write('\n')
    print('written:', os.path.relpath(args.out, REPO))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
