#!/usr/bin/env python3
"""Rerank depth and paired tests, from the score matrices the evaluations saved. CPU, read-only.

    python3 scripts/analyze_dumps.py            -> experiments/results/valid/analysis.json (+ .txt)

Every evaluation run with SCA_DUMP_RERANK saves its first-stage score matrix and the reranker's
scores for the top 50 candidates. From those two matrices this computes, without running a model:

  depth   text-to-video R@1 when only the top k first-stage candidates are reranked, and the
          share of queries whose correct clip is among those k. For k <= 50 this is exactly what
          an evaluation at that depth would report (the top-k set is a subset of the saved top
          50). The depths are fixed in advance (DEPTHS); no depth is chosen from these numbers,
          and the reported setting stays 50.
  paired  for two models on the same queries: the difference in R@1, a 95% bootstrap interval
          over queries, and the exact two-sided sign test on the queries where exactly one of
          the two is right. Covers what a different set of test queries would change -- not
          what a different training seed would change.

A model whose dump is missing is listed as missing; nothing is filled in.
"""
import argparse
import glob
import json
import math
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex')
DEPTHS = (5, 10, 20, 50)
REPORTED = 'T9_qweight_only'
ARMS = ('H1_no_qweight', 'G11_train_nomask', 'G10_mask0', 'G8_sem0', 'G6_lambda0', 'H2_full_ft')
# model key -> directory holding its one rerank_*.pt for a benchmark (under workdir/)
MODELS = {'scalar': 'fixed/abl/%s_fs8_%%s/dumps' % REPORTED.lower(),
          'gram': 'rerank_swap/dumps/gram_%s',
          'vast': 'rerank_swap/dumps/vast_%s'}
MODELS.update({a: 'fixed/abl/%s_fs8_%%s/dumps' % a.lower() for a in ARMS})
PAIRS = [('scalar', 'gram'), ('scalar', 'vast')] + [(a, 'scalar') for a in ARMS]
# the evaluation cell whose run wrote each dump (its log holds the R@1 that run reported)
LOGGED = {'scalar': 'fixed/abl/%s_fs8_%%s' % REPORTED.lower(),
          'gram': 'rerank_swap/own_gram_%s', 'vast': 'rerank_swap/own_vast_%s'}
LOGGED.update({a: 'fixed/abl/%s_fs8_%%s' % a.lower() for a in ARMS})


def load(root, model, bench):
    """The dump of one model on one benchmark, or a string saying why there is none."""
    import torch
    d = os.path.join(root, MODELS[model] % bench)
    files = sorted(glob.glob(os.path.join(d, 'rerank_*.pt')))
    if len(files) != 1:
        return 'expected one rerank_*.pt in %s, found %d' % (os.path.relpath(d, root), len(files))
    return torch.load(files[0], map_location='cpu')


def hits(dump, k):
    """Per query: (correct clip ranked first after reranking the top k, correct clip in the
    top k, correct clip ranked first by the first stage alone)."""
    import torch
    from sweep_rerank_depth import at_depth
    from sweep_score_fusion import gt_maps
    dual, itm = dump['dual'].float(), dump['itm_fwd'].float()
    if k > int(dump['itm_rerank_num']):
        raise ValueError('depth %d is deeper than the saved top %d' % (k, int(dump['itm_rerank_num'])))
    gt_cols, _ = gt_maps(dump['ids'], dump['ids_txt'])
    score, mask = at_depth(dual, itm, k, 'forward')
    # the same ranking rule as the evaluation: argsort descending, position of the correct clip
    final = (score.argsort(dim=1, descending=True) == gt_cols.unsqueeze(1)).float().argmax(dim=1) == 0
    stage1 = (dual.argsort(dim=1, descending=True) == gt_cols.unsqueeze(1)).float().argmax(dim=1) == 0
    return final, mask.gather(1, gt_cols.unsqueeze(1)).squeeze(1), stage1


def tie_bounds(score, gt_cols):
    """Per query: (correct clip strictly above every other clip, correct clip at least level with
    every other clip). The two differ only where another gallery column has exactly the correct
    clip's score -- e.g. a duplicated gallery clip, whose copies score identically. There the
    rank depends on how a sort orders equal values, which the evaluation (GPU, ascending
    distance) and this script (CPU, descending score) need not do alike."""
    import torch
    gt = score.gather(1, gt_cols.unsqueeze(1)).squeeze(1)
    others = score.clone()
    others.scatter_(1, gt_cols.unsqueeze(1), float('-inf'))
    best = others.max(dim=1).values
    return gt > best, gt >= best


def ties(dump):
    """R@1 range over tie orders, final (k = saved depth) and first stage, in percent."""
    from sweep_rerank_depth import at_depth
    from sweep_score_fusion import gt_maps
    dual, itm = dump['dual'].float(), dump['itm_fwd'].float()
    gt_cols, _ = gt_maps(dump['ids'], dump['ids_txt'])
    score, _ = at_depth(dual, itm, min(int(dump['itm_rerank_num']), dual.shape[1]), 'forward')
    out = {}
    for stage, m in (('final', score), ('first_stage', dual)):
        lo, hi = tie_bounds(m, gt_cols)
        out[stage] = [100.0 * lo.float().mean().item(), 100.0 * hi.float().mean().item()]     # unrounded
    return out


def sign_test(n_a, n_b):
    """Exact two-sided sign test on the discordant queries (a right and b wrong: n_a; reverse: n_b)."""
    n = n_a + n_b
    if n == 0:
        return 1.0
    k = min(n_a, n_b)
    # integers throughout: 2.0 ** n overflows a float once more than 1023 queries are discordant
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)
    return min(1.0, 2.0 * tail)


def paired(a, b, n_boot=10000, seed=0):
    """a, b: per-query boolean hits of two models on the same queries, same order."""
    import torch
    a, b = a.float(), b.float()
    n = a.numel()
    g = torch.Generator().manual_seed(seed)
    diff = a - b
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    boots = (100.0 * diff[idx].mean(dim=1)).sort().values
    return {'queries': n, 'a': round(100.0 * a.mean().item(), 2), 'b': round(100.0 * b.mean().item(), 2),
            'diff': round(100.0 * diff.mean().item(), 2),
            'ci95': [round(boots[int(0.025 * n_boot)].item(), 2), round(boots[int(0.975 * n_boot) - 1].item(), 2)],
            'a_only': int((diff > 0).sum()), 'b_only': int((diff < 0).sum()),
            'p_sign': sign_test(int((diff > 0).sum()), int((diff < 0).sum()))}


def analyse(root):
    out = {'depths': list(DEPTHS), 'depth': {}, 'paired': {}, 'missing': {}}
    dumps = {}
    for m in MODELS:
        for b in BENCHES:
            d = load(root, m, b)
            if isinstance(d, str):
                out['missing']['%s/%s' % (m, b)] = d
            else:
                dumps[m, b] = d
    for (m, b), d in dumps.items():
        rows = {}
        for k in DEPTHS:
            final, cand, _ = hits(d, k)
            rows[str(k)] = {'r1': round(100.0 * final.float().mean().item(), 2),
                            'candidates': round(100.0 * cand.float().mean().item(), 2)}
        out['depth'].setdefault(m, {})[b] = rows
        t = ties(d)
        logged = {}
        cell = os.path.join(root, LOGGED[m] % b)
        if os.path.isdir(cell):
            import summarize_parity as sp
            c = sp.cell(cell)
            logged = {'final': c.get('itm'), 'first_stage': c.get('stage1')}
        _, _, s1 = hits(d, DEPTHS[-1])
        recomputed = {'final': rows[str(DEPTHS[-1])]['r1'], 'first_stage': round(100.0 * s1.float().mean().item(), 2)}
        out.setdefault('ties', {}).setdefault(m, {})[b] = {
            # the evaluation logs R@1 rounded to one decimal: compare at that precision (32.445
            # is logged as 32.4, which is inside a range that prints as 32.45)
            st: {'range': [round(v, 2) for v in t[st]], 'recomputed': recomputed[st], 'logged': logged.get(st),
                 'logged_in_range': None if logged.get(st) is None else
                 bool(round(t[st][0], 1) - 1e-9 <= logged[st] <= round(t[st][1], 1) + 1e-9)} for st in t}
    for a, c in PAIRS:
        for b in BENCHES:
            if (a, b) not in dumps or (c, b) not in dumps:
                continue
            da, dc = dumps[a, b], dumps[c, b]
            if list(da['ids_txt']) != list(dc['ids_txt']) or list(da['ids']) != list(dc['ids']):
                out['missing']['%s vs %s/%s' % (a, c, b)] = 'the two dumps do not hold the same queries and clips in the same order'
                continue
            fa, _, sa = hits(da, DEPTHS[-1])
            fc, _, sc = hits(dc, DEPTHS[-1])
            out['paired'].setdefault('%s vs %s' % (a, c), {})[b] = {
                'final': paired(fa, fc), 'first_stage': paired(sa, sc)}
    return out


def render(res):
    lines = ['Rerank depth: text-to-video R@1 when the top k first-stage candidates are reranked',
             '(in brackets: share of queries whose correct clip is among the k). k = 50 is the reported setting.', '']
    for m, per in res['depth'].items():
        lines.append(m)
        for b, rows in per.items():
            lines.append('  %-12s ' % b + '   '.join(
                'k=%-2s %5.1f (%5.1f)' % (k, rows[k]['r1'], rows[k]['candidates']) for k in map(str, res['depths'])))
    lines += ['', 'Paired comparison on the same queries: R@1 of a, R@1 of b, difference, 95% bootstrap interval,',
              'queries only a / only b gets right, exact sign test.', '']
    for pair, per in res['paired'].items():
        lines.append(pair)
        for b, r in per.items():
            for stage in ('final', 'first_stage'):
                s = r[stage]
                lines.append('  %-12s %-11s %5.1f  %5.1f  %+5.1f  [%+5.1f, %+5.1f]  %4d / %4d  p=%.4f  (%d queries)' % (
                    b, stage, s['a'], s['b'], s['diff'], s['ci95'][0], s['ci95'][1], s['a_only'], s['b_only'],
                    s['p_sign'], s['queries']))
    if res.get('ties'):
        lines += ['', 'Ties: R@1 over every order of equal scores [strict, lenient], this script\'s recomputation,',
                  'and the R@1 the evaluation run that wrote the dump logged. Where the range is wider than',
                  'one point the correct clip shares its score with another clip (duplicated gallery clips',
                  'score identically). The logged value must lie in the range.', '']
        for m, per in res['ties'].items():
            lines.append(m)
            for b, r in per.items():
                lines.append('  %-12s ' % b + '   '.join(
                    '%s [%5.1f, %5.1f] recomputed %5.1f logged %s%s' % (
                        st, r[st]['range'][0], r[st]['range'][1], r[st]['recomputed'],
                        '--' if r[st]['logged'] is None else '%.1f' % r[st]['logged'],
                        '' if r[st]['logged_in_range'] in (None, True) else '  OUTSIDE')
                    for st in ('final', 'first_stage')))
    if res['missing']:
        lines += ['', 'No dump (not analysed):'] + ['  %s: %s' % kv for kv in sorted(res['missing'].items())]
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(REPO, 'workdir'))
    ap.add_argument('--out', default=os.path.join(REPO, 'experiments/results/valid/analysis.json'))
    args = ap.parse_args()
    res = analyse(args.root)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write('\n')
    text = render(res)
    with open(os.path.splitext(args.out)[0] + '.txt', 'w') as f:
        f.write(text)
    print(text)
    # the reported model and GRAM are the minimum; an ablation arm may simply not be trained yet
    need = [k for k in res['missing'] if k.split('/')[0] in ('scalar', 'gram')]
    return 1 if need else 0


if __name__ == '__main__':
    sys.exit(main())
