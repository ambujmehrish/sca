#!/usr/bin/env python3
"""The reranker fix against the fixed SCALAR, from the eval logs.
    python3 scripts/summarize_rerank_fix.py [--out FILE]

Rows: SCALAR (workdir/fixed/sca_fs8_*: the T9 recipe retrained after the adapter fix), SCALAR +
reranker fix (workdir/fixed/sca_rerank_fs8_*), GRAM (workdir/rerank_swap/own_gram_*). No pre-fix
SCALAR cell is read. Final results are the two-stage R@1; the stage-1 line is a check, not a
result: phase 2 trains nothing stage 1 reads, so it must not move. Exit 1 if a cell is missing
or stage 1 moved. AudioCaps is shown as -- in the result rows (its test videos are mis-sampled
for every method until they are re-encoded); it still takes part in the stage-1 check.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_parity as sp  # noqa: E402

TOL = 0.15      # rerunning one checkpoint moves R@1 by up to 0.1 (seen on DiDeMo); more is a change
BASE, FIX = 'SCALAR', 'SCALAR + reranker fix'
BLOCKED = ('audiocaps',)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    w = os.path.join(sp.ROOT, 'workdir')
    cells = {BASE: lambda b: os.path.join(w, 'fixed', 'sca_fs8_%s' % b),
             FIX: lambda b: os.path.join(w, 'fixed', 'sca_rerank_fs8_%s' % b),
             'GRAM': lambda b: os.path.join(w, 'rerank_swap', 'own_gram_%s' % b)}
    got = {n: {b: (sp.cell(f(b)) if os.path.isdir(f(b)) else {}) for b in sp.BENCHES}
           for n, f in cells.items()}
    hdr = [sp.LABEL[b] for b in sp.BENCHES]
    lines = []
    def shown(n, b):
        v = got[n][b].get('itm')
        if v is None:
            return 'MISSING'
        return '--' if b in BLOCKED else sp.fmt(v)
    sp.table('FINAL two-stage T->V R@1, 8 frames, final checkpoints',
             hdr, [(n, [shown(n, b) for b in sp.BENCHES]) for n in cells], lines)
    p2, t9 = got[FIX], got[BASE]
    delta = []
    for b in sp.BENCHES:
        a, c = p2[b].get('itm'), t9[b].get('itm')
        delta.append('MISSING' if a is None or c is None else '--' if b in BLOCKED else '%+.1f' % (a - c))
    sp.table('Change from the reranker fix (two-stage R@1)', hdr, [('fix - SCALAR', delta)], lines)
    moved, check = False, []
    for b in sp.BENCHES:
        a, c = p2[b].get('stage1'), t9[b].get('stage1')
        if a is None or c is None:
            check.append('MISSING')
        elif abs(a - c) > TOL:
            check.append('MOVED %.1f -> %.1f' % (c, a))
            moved = True
        else:
            check.append('same (%.1f)' % a)
    sp.table('CHECK, not a result: stage-1 R@1 after the fix vs before (phase 2 trains nothing stage 1 reads)',
             hdr, [('stage 1', check)], lines)
    text = '\n'.join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    if moved:
        print('FAILED: stage 1 moved -- the fine-tune touched something the dual encoder reads.', file=sys.stderr)
    return 1 if moved or 'MISSING' in text else 0


if __name__ == '__main__':
    sys.exit(main())
