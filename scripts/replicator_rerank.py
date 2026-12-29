#!/usr/bin/env python3
"""Does a replicator-dynamics / consensus reranking carry the first stage's lead into the final
ranking?  CPU, read-only, from the score matrices the evaluations saved (no model is run).

    python3 scripts/replicator_rerank.py      -> experiments/results/harvest/replicator_rerank.txt

Each query's 50 first-stage candidates are a population with shares x (a distribution over the
candidates). One step of the discrete replicator equation in its exponential form is

    x_i  <-  x_i * exp(eta * u_i) / Z          u_i = payoff of candidate i this step

and the final ranking is the order of x after T steps. Three payoffs are measured:

  A  no interaction     u_i = r_i, the reranker's standardised logit. Then x_T is
                        x_0 * exp(eta*T*r): started uniform it IS the reported ranking, started
                        from the first stage it IS logit-space score fusion at weight
                        w = 1/(eta*T). These two rows only check the code against numbers that
                        are already known.
  B  candidate game     u_i = r_i + lam * sum_j A_ij x_j. A_ij is how alike clips i and j are;
                        lam > 0 lets look-alike candidates support each other (consensus,
                        dominant set), lam < 0 makes them compete. lam = 0 is row A.
  C  scorer game        two populations: candidates x and scorers w. u_i = sum_m w_m S_mi, and
                        a scorer grows by its agreement with the current consensus,
                        w_m <- w_m * exp(eta * <x, S_m>) / Z. Per query this decides which
                        scorer to trust; its ceiling is "either right" in rerank_headroom.txt.

Two things here use the TEST query set and would not be a fair protocol as they stand:
A_ij is the correlation of the two clips' first-stage scores across all test queries (the dumps
hold no clip embeddings), and the "reciprocal" scorer standardises a clip's score over all test
queries. They are used only to see whether the mechanism has any effect worth building properly
(from clip embeddings, which need no queries).

TEST queries: go/no-go only; no setting may be chosen from this file.
"""
import argparse
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_dumps import BENCHES, load  # noqa: E402

SHOW = ('scalar', 'gram', 'vast')
STEPS = 50
LAMS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
FUSION_W = 0.1          # the logit-fusion weight already reported in score_fusion_fixed.txt


def zscore(x, dim=1):
    return (x - x.mean(dim=dim, keepdim=True)) / x.std(dim=dim, keepdim=True).clamp(min=1e-6)


def candidates(dump):
    """Per text query: candidate columns, and the three standardised scores over them."""
    import torch
    from sweep_score_fusion import gt_maps
    dual, itm = dump['dual'].float(), dump['itm_fwd'].float()
    k = min(int(dump['itm_rerank_num']), dual.shape[1])
    gt_cols, _ = gt_maps(dump['ids'], dump['ids_txt'])
    top = dual.topk(k, dim=1)
    p = itm.gather(1, top.indices).double().clamp(1e-7, 1 - 1e-7)
    rerank = zscore((p.log() - (-p).log1p()).float())
    first = zscore(top.values)
    # the clip's score for this query against its scores for every test query (transductive)
    recip = zscore(zscore(dual, dim=0).gather(1, top.indices))
    return {'idx': top.indices, 'gt': gt_cols, 'first': first, 'rerank': rerank, 'recip': recip,
            'reported': itm.gather(1, top.indices)}


def affinity(dual, idx):
    """(Nt, k, k): correlation across the test queries of the first-stage scores of each pair of
    a query's candidates, zero on the diagonal."""
    import torch
    z = zscore(dual.float(), dim=0)
    corr = (z.t() @ z) / max(z.shape[0] - 1, 1)                  # (Nv, Nv)
    a = corr[idx.unsqueeze(2), idx.unsqueeze(1)]
    eye = torch.eye(idx.shape[1], dtype=torch.bool).unsqueeze(0)
    return a.masked_fill(eye, 0.0)


def candidate_game(rerank, aff, lam, eta, steps=STEPS, start=None):
    """Shares x after `steps` replicator steps with payoff rerank + lam * A x."""
    import torch
    logx = torch.zeros_like(rerank) if start is None else start.clone()
    logx = logx - logx.logsumexp(dim=1, keepdim=True)
    for _ in range(steps):
        u = rerank
        if lam:
            u = u + lam * torch.bmm(aff, logx.exp().unsqueeze(2)).squeeze(2)
        logx = logx + eta * u
        logx = logx - logx.logsumexp(dim=1, keepdim=True)
    return logx


def scorer_game(scores, eta, steps=STEPS):
    """Candidates x and scorer weights w evolved together; returns (log x, w)."""
    import torch
    s = torch.stack(scores, dim=1)                                # (Nt, M, k)
    logx = torch.zeros_like(scores[0])
    logx = logx - logx.logsumexp(dim=1, keepdim=True)
    logw = torch.zeros(s.shape[0], s.shape[1])
    logw = logw - logw.logsumexp(dim=1, keepdim=True)
    for _ in range(steps):
        x, w = logx.exp(), logw.exp()
        u = (w.unsqueeze(2) * s).sum(dim=1) * s.shape[1]          # equal weights = plain sum
        agree = (s * x.unsqueeze(1)).sum(dim=2)                   # (Nt, M) <x, S_m>
        logx = logx + eta * u
        logx = logx - logx.logsumexp(dim=1, keepdim=True)
        logw = logw + eta * agree
        logw = logw - logw.logsumexp(dim=1, keepdim=True)
    return logx, logw.exp()


def r1(score, c):
    """R@1 (percent) of ranking each query's candidates by `score`."""
    best = c['idx'].gather(1, score.argmax(dim=1, keepdim=True)).squeeze(1)
    return 100.0 * (best == c['gt']).float().mean().item()


def analyse(root):
    lines = []
    for m in SHOW:
        for b in BENCHES:
            d = load(root, m, b)
            if isinstance(d, str):
                lines.append('%-7s %-12s no saved score matrix (%s)' % (m, b, d))
                continue
            c = candidates(d)
            aff = affinity(d['dual'], c['idx'])
            eta = 1.0 / STEPS
            fus = 1.0 / (FUSION_W * STEPS)
            lines.append('%-7s %-12s first stage %5.1f  reported %5.1f' % (m, b, r1(c['first'], c), r1(c['reported'], c)))
            lines.append('%-7s %-12s A no interaction : from uniform %5.1f (= reported)   from the first stage %5.1f (= logit fusion, w=%.1f)'
                         % ('', '', r1(candidate_game(c['rerank'], aff, 0.0, eta), c),
                            r1(candidate_game(c['rerank'], aff, 0.0, fus, start=c['first']), c), FUSION_W))
            lines.append('%-7s %-12s B candidate game, from uniform        : %s' % ('', '', '  '.join(
                'lam=%+.1f %5.1f' % (lam, r1(candidate_game(c['rerank'], aff, lam, eta), c)) for lam in LAMS)))
            lines.append('%-7s %-12s B candidate game, from the first stage: %s' % ('', '', '  '.join(
                'lam=%+.1f %5.1f' % (lam, r1(candidate_game(c['rerank'], aff, lam, fus, start=c['first']), c)) for lam in LAMS)))
            for name, keys in (('first stage + reranker', ('first', 'rerank')),
                               ('first stage + reranker + reciprocal', ('first', 'rerank', 'recip'))):
                plain = sum(c[k] for k in keys)
                out = []
                for e in (0.02, 0.1, 0.5):
                    logx, w = scorer_game([c[k] for k in keys], e)
                    out.append('eta=%.2f %5.1f (mean weight of the reranker %.2f)' % (e, r1(logx, c), w[:, 1].mean().item()))
                lines.append('%-7s %-12s C scorer game, %s: plain sum %5.1f | %s' % ('', '', name, r1(plain, c), '  '.join(out)))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(REPO, 'workdir'))
    ap.add_argument('--out', default=os.path.join(REPO, 'experiments/results/harvest/replicator_rerank.txt'))
    args = ap.parse_args()
    head = ['Replicator-dynamics / consensus reranking, text-to-video R@1, 8 frames, top 50 candidates, %d steps.' % STEPS,
            'TEST queries: go/no-go only; no setting may be chosen from this file.',
            'The clip-to-clip affinity (B) and the reciprocal scorer (C) are computed from the test queries here;',
            'a fair version would need clip embeddings instead. lam > 0: look-alike candidates support each other;',
            'lam < 0: they compete; lam = 0 is row A.', '']
    lines = head + analyse(args.root)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
