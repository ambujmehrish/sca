#!/usr/bin/env python3
"""List-wise reranker training: the held-out gate, and the benchmark table.

    python3 scripts/summarize_rerank_list.py --gate BEFORE.txt AFTER.txt [--out FILE]
    python3 scripts/summarize_rerank_list.py --table [--out FILE]

--gate reads two reports of scripts/rerank_premise.py on the SAME held-out training clips and
texts, before and after the training, and decides whether the benchmarks are evaluated at all.
The rule was fixed before the run:
    pass  if the reranker's R@1 with the short vision caption (mean of the two modality sets)
          rose by at least RISE points, and its R@1 with the long caption and subtitles (the
          case it already solved) fell by at most DROP points.
No benchmark data takes part in this decision. Exit 0 = pass, 1 = stop.

--table: SCALAR (workdir/fixed/sca_fs8_*), SCALAR + list-wise reranker
(workdir/fixed/sca_rerank_list_fs8_*) and GRAM, final two-stage R@1 at 8 frames, and the check
that the first-stage R@1 did not move. Exit 1 if a cell is missing or the first stage moved.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RISE, DROP = 2.0, 2.0
S1_NOISE = 2.0      # points of first-stage R@1 two runs on the same clips may differ by
ROW = re.compile(r'^(caption|vision caption|audio caption)\s+(va|vas)\s+(\d+)\s*\|\s*([\d.]+)\s+([\d.]+)\s*\|\s*([\d.]+)')
TOL = 0.15
BASE, NEW = 'SCALAR', 'SCALAR + list-wise reranker'


def read_premise(path):
    """{(query, set): {'n', 's1', 'rr', 'rr5'}} and the clip-sampling line of a premise report."""
    rows, sample = {}, ''
    for line in open(path):
        m = ROW.match(line)
        if m:
            rows[(m.group(1), m.group(2))] = {'n': int(m.group(3)), 's1': float(m.group(4)),
                                              'rr': float(m.group(5)), 'rr5': float(m.group(6))}
        elif 'clips sampled' in line:
            sample = line.strip()
    return rows, sample


def gate(before, after):
    b, sb = read_premise(before)
    a, sa = read_premise(after)
    lines = ['Held-out gate of the list-wise reranker training (training clips never used as queries).',
             'before: %s' % sb, 'after : %s' % sa, '',
             '%-15s %-4s %7s | %10s | %9s %9s %8s' % ('query', 'set', 'groups', 'first stage', 'rr before', 'rr after', 'change')]
    need = [('vision caption', 'va'), ('vision caption', 'vas'), ('caption', 'vas')]
    problems = []
    if sb != sa:
        problems.append('the two reports are not on the same sample of clips')
    if 'held out' not in sb:
        problems.append('the reports are not on held-out clips')
    for k in sorted(set(b) | set(a)):
        if k not in b or k not in a:
            problems.append('%s / %s is in one report only' % k)
            continue
        if b[k]['n'] != a[k]['n']:
            problems.append('%s / %s: %d groups before, %d after' % (k + (b[k]['n'], a[k]['n'])))
        # the training entry samples frames at random, so two runs differ by a little; the weights
        # themselves are compared bit for bit by scripts/check_rerank_list_ckpt.py
        if abs(b[k]['s1'] - a[k]['s1']) > S1_NOISE:
            problems.append('%s / %s: the first stage differs by more than frame-sampling noise (%.1f -> %.1f)'
                            % (k + (b[k]['s1'], a[k]['s1'])))
        lines.append('%-15s %-4s %7d | %10.1f | %9.1f %9.1f %+8.1f'
                     % (k[0], k[1], a[k]['n'], a[k]['s1'], b[k]['rr'], a[k]['rr'], a[k]['rr'] - b[k]['rr']))
    problems += ['%s / %s is missing' % k for k in need if k not in b or k not in a]
    lines.append('')
    if problems:
        lines += ['GATE NOT DECIDED:'] + ['  ' + p for p in problems]
        return lines, 1
    rise = sum(a[k]['rr'] - b[k]['rr'] for k in need[:2]) / 2.0
    drop = b[need[2]]['rr'] - a[need[2]]['rr']
    ok = rise >= RISE and drop <= DROP
    lines += ['short vision caption, mean of the two sets: %+.1f points (needs at least +%.1f)' % (rise, RISE),
              'long caption with subtitles: %+.1f points (may fall by at most %.1f)' % (-drop, DROP),
              'GATE PASSED: the benchmarks are evaluated' if ok else
              'GATE FAILED: the benchmarks are NOT evaluated with this checkpoint']
    return lines, (0 if ok else 1)


def table():
    import summarize_parity as sp
    w = os.path.join(sp.ROOT, 'workdir')
    cells = {BASE: lambda b: os.path.join(w, 'fixed', 'sca_fs8_%s' % b),
             NEW: lambda b: os.path.join(w, 'fixed', 'sca_rerank_list_fs8_%s' % b),
             'GRAM': lambda b: os.path.join(w, 'rerank_swap', 'own_gram_%s' % b)}
    got = {n: {b: (sp.cell(f(b)) if os.path.isdir(f(b)) else {}) for b in sp.BENCHES} for n, f in cells.items()}
    hdr = [sp.LABEL[b] for b in sp.BENCHES]
    lines = []
    show = lambda v: 'MISSING' if v is None else sp.fmt(v)                 # noqa: E731
    sp.table('FINAL two-stage T->V R@1, 8 frames, final checkpoints',
             hdr, [(n, [show(got[n][b].get('itm')) for b in sp.BENCHES]) for n in cells], lines)
    new, base = got[NEW], got[BASE]
    delta = ['MISSING' if new[b].get('itm') is None or base[b].get('itm') is None
             else '%+.1f' % (new[b]['itm'] - base[b]['itm']) for b in sp.BENCHES]
    sp.table('Change from the list-wise reranker training (two-stage R@1)', hdr, [('new - SCALAR', delta)], lines)
    moved, check = False, []
    for b in sp.BENCHES:
        a, c = new[b].get('stage1'), base[b].get('stage1')
        if a is None or c is None:
            check.append('MISSING')
        elif abs(a - c) > TOL:
            check.append('MOVED %.1f -> %.1f' % (c, a))
            moved = True
        else:
            check.append('same (%.1f)' % a)
    sp.table('CHECK, not a result: first-stage R@1 with the new checkpoint vs the reported one',
             hdr, [('stage 1', check)], lines)
    if moved:
        lines.append('FAILED: the first stage moved -- the training touched something the dual encoder reads.')
    return lines, (1 if moved or any('MISSING' in l for l in lines) else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', nargs=2, metavar=('BEFORE', 'AFTER'))
    ap.add_argument('--table', action='store_true')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    if bool(args.gate) == bool(args.table):
        ap.error('give --gate BEFORE AFTER or --table')
    lines, rc = gate(*args.gate) if args.gate else table()
    text = '\n'.join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
