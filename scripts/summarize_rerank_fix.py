#!/usr/bin/env python3
"""The reranker fix against T9, from the eval logs.  python3 scripts/summarize_rerank_fix.py [--out FILE]

Rows: T9 (workdir/rerank_swap/own_sca_*), T9 + mined-negative reranker (workdir/rerank_p2/*),
GRAM (workdir/rerank_swap/own_gram_*). Final results are the two-stage R@1; the stage-1 line is
a check, not a result: phase 2 trains nothing stage 1 reads, so it must not move. Exit 1 if a
cell is missing or stage 1 moved.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_parity as sp  # noqa: E402

TOL = 0.15      # rerunning one checkpoint moves R@1 by up to 0.1 (seen on DiDeMo); more is a change


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    w = os.path.join(sp.ROOT, 'workdir')
    cells = {'T9': lambda b: os.path.join(w, 'rerank_swap', 'own_sca_%s' % b),
             'T9 + mined-negative reranker': lambda b: os.path.join(w, 'rerank_p2', b),
             'GRAM': lambda b: os.path.join(w, 'rerank_swap', 'own_gram_%s' % b)}
    got = {n: {b: (sp.cell(f(b)) if os.path.isdir(f(b)) else {}) for b in sp.BENCHES}
           for n, f in cells.items()}
    hdr = [sp.LABEL[b] for b in sp.BENCHES]
    lines = []
    sp.table('FINAL two-stage T->V R@1, 8 frames, final checkpoints (AudioCaps provisional: header frame counts)',
             hdr, [(n, [sp.fmt(got[n][b].get('itm')) for b in sp.BENCHES]) for n in cells], lines)
    p2, t9 = got['T9 + mined-negative reranker'], got['T9']
    delta = []
    for b in sp.BENCHES:
        a, c = p2[b].get('itm'), t9[b].get('itm')
        delta.append('MISSING' if a is None or c is None else '%+.1f' % (a - c))
    sp.table('Change from the reranker fix (two-stage R@1)', hdr, [('fix - T9', delta)], lines)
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
    sp.table('CHECK, not a result: stage-1 R@1 after the fix vs T9 (phase 2 trains nothing stage 1 reads)',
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
