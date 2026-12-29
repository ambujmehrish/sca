#!/usr/bin/env python3
"""How much of the first stage's advantage could ANY first-stage-aware reranking recover?
CPU, read-only, from the score matrices the evaluations saved (no model is run).

    python3 scripts/rerank_headroom.py            -> experiments/results/harvest/rerank_headroom.txt

The final ranking is the reranker's alone: the first-stage score only picks the 50 candidates.
For each model and benchmark this reports, per text query:

  agreement   first stage right and reranker right / first stage right but the reranker moved
              another clip to the top ("broken") / reranker right where the first stage was
              wrong ("fixed") / both wrong. The union (either is right) is the ceiling of every
              method that only chooses between the two top-1 answers.
  gate        R@1 if the first stage's answer is kept on its q% most confident queries (largest
              standardised gap between its 1st and 2nd candidate) and the reranker decides the
              rest; q = 0 is the reported protocol. Also the share of cross-encoder calls saved.

These are TEST queries: the numbers say whether such a method has room to help, and must not be
used to choose q or any other setting.
"""
import argparse
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_dumps import BENCHES, MODELS, load  # noqa: E402

SHOW = ('scalar', 'gram', 'vast')
GATES = (0, 10, 20, 30, 40, 50, 60, 70)


def per_query(dump):
    """(first stage right, reranker right, confidence of the first stage) per text query."""
    import torch
    from sweep_rerank_depth import at_depth
    from sweep_score_fusion import gt_maps
    dual, itm = dump['dual'].float(), dump['itm_fwd'].float()
    k = min(int(dump['itm_rerank_num']), dual.shape[1])
    gt_cols, _ = gt_maps(dump['ids'], dump['ids_txt'])
    top = dual.topk(k, dim=1)
    s1_top = top.indices[:, 0]
    score, _ = at_depth(dual, itm, k, 'forward')
    fin_top = score.argmax(dim=1)
    # gap between the two best candidates, in standard deviations of that query's candidate scores
    sd = top.values.std(dim=1).clamp(min=1e-6)
    conf = (top.values[:, 0] - top.values[:, 1]) / sd
    in_cand = (top.indices == gt_cols.unsqueeze(1)).any(dim=1)
    return s1_top == gt_cols, fin_top == gt_cols, conf, in_cand, torch.tensor(float(k))


def gate(s1, fin, conf, q):
    """R@1 (percent) when the first stage's top-1 is kept on its q% most confident queries."""
    import torch
    n = s1.numel()
    keep = torch.zeros(n, dtype=torch.bool)
    m = int(round(n * q / 100.0))
    if m:
        keep[conf.argsort(descending=True)[:m]] = True
    return 100.0 * torch.where(keep, s1, fin).float().mean().item()


def analyse(root):
    lines = []
    for m in SHOW:
        for b in BENCHES:
            d = load(root, m, b)
            if isinstance(d, str):
                lines.append('%-7s %-12s no saved score matrix (%s)' % (m, b, d))
                continue
            s1, fin, conf, in_cand, _ = per_query(d)
            n = float(s1.numel())
            pct = lambda x: 100.0 * x.float().sum().item() / n       # noqa: E731
            lines.append('%-7s %-12s first stage %5.1f  final %5.1f | both right %5.1f  broken by the reranker %5.1f  '
                         'fixed by the reranker %5.1f  both wrong %5.1f (of which correct clip among the candidates %5.1f) '
                         '| either right (ceiling) %5.1f'
                         % (m, b, pct(s1), pct(fin), pct(s1 & fin), pct(s1 & ~fin), pct(~s1 & fin), pct(~s1 & ~fin),
                            pct(~s1 & ~fin & in_cand), pct(s1 | fin)))
            lines.append('%-7s %-12s keep the first stage on its q%% most confident queries -> R@1: %s'
                         % ('', '', '   '.join('q=%d %.1f' % (q, gate(s1, fin, conf, q)) for q in GATES)))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(REPO, 'workdir'))
    ap.add_argument('--out', default=os.path.join(REPO, 'experiments/results/harvest/rerank_headroom.txt'))
    args = ap.parse_args()
    head = ['Headroom for first-stage-aware reranking, text-to-video R@1, 8 frames, top 50 reranked.',
            'TEST queries: go/no-go only; no setting may be chosen from this file.',
            'q%% of queries kept = q%% fewer cross-encoder calls (50 per query otherwise).', '']
    lines = [h.replace('%%', '%') for h in head] + analyse(args.root)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
