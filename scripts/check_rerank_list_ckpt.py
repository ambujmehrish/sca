#!/usr/bin/env python3
"""After list-wise reranker training: which tensors differ from the model it started from?

    python3 scripts/check_rerank_list_ckpt.py <base.pt> <trained.pt> [--out FILE]

Only the ITM head and the LoRA factors inside the cross-attention blocks may have changed
(model/rerank_list.py::is_listwise_param), and both kinds must have. Anything else that moved
means the first stage is no longer the reported one; nothing of either kind moving means the run
trained nothing. Exit 1 in both cases. Also prints how many parameters the run updated.
"""
import argparse
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

COUNTERS = ('sca_step',)          # step counters: not weights


def compare(base, new):
    """-> (changed allowed, changed not allowed, unchanged allowed, missing or reshaped)."""
    import torch
    from model.rerank_list import is_listwise_param
    ok, bad, still, odd = [], [], [], []
    for k in sorted(set(base) | set(new)):
        if k in COUNTERS:
            continue
        if k not in base or k not in new or base[k].shape != new[k].shape:
            odd.append(k)
            continue
        same = torch.equal(base[k], new[k])
        if is_listwise_param(k):
            (still if same else ok).append(k)
        elif not same:
            bad.append(k)
    return ok, bad, still, odd


def render(base, new, names=('base', 'trained')):
    ok, bad, still, odd = compare(base, new)
    kinds = {'itm_head': [k for k in ok if k.startswith('itm_head.')],
             'cross-attention adapters': [k for k in ok if not k.startswith('itm_head.')]}
    lines = ['list-wise reranker training: tensors that differ between',
             '  %s' % names[0], '  %s' % names[1], '']
    for kind, ks in kinds.items():
        lines.append('%-26s %4d tensors changed, %10d parameters' % (kind, len(ks), sum(new[k].numel() for k in ks)))
    lines.append('%-26s %4d tensors, %10d parameters updated in all'
                 % ('total', len(ok), sum(new[k].numel() for k in ok)))
    lines.append('allowed to train but unchanged: %d %s' % (len(still), still[:4]))
    lines.append('changed outside the ITM head and the cross-attention adapters: %d %s' % (len(bad), bad[:6]))
    lines.append('missing in one file or reshaped: %d %s' % (len(odd), odd[:6]))
    fail = bool(bad or odd) or not all(kinds.values())
    lines.append('FAILED: the checkpoint is not "the reported first stage with a retrained reranker"' if fail
                 else 'OK: every first-stage weight is bit-identical to the reported model')
    return lines, (1 if fail else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('trained')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    from audit_lora_weights import load
    lines, rc = render(load(args.base), load(args.trained), (args.base, args.trained))
    text = '\n'.join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
