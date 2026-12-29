"""scripts/replicator_rerank.py: the replicator steps reduce to known rankings when they should."""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import replicator_rerank as rr  # noqa: E402
from sweep_rerank_depth import at_depth  # noqa: E402
from sweep_score_fusion import fuse_logit, gt_maps  # noqa: E402


def toy(n=40, k=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = ['c%d' % j for j in range(n)]
    dual = torch.randn(n, n, generator=g) + 2.0 * torch.eye(n)
    itm = torch.sigmoid(torch.randn(n, n, generator=g) + 1.5 * torch.eye(n))
    return {'dual': dual, 'itm_fwd': itm, 'itm_bwd': itm, 'ids': ids, 'ids_txt': ids, 'itm_rerank_num': k}


def test_without_interaction_the_dynamics_are_the_reported_ranking_and_logit_fusion():
    d = toy()
    c = rr.candidates(d)
    aff = rr.affinity(d['dual'], c['idx'])
    k = d['itm_rerank_num']
    gt, _ = gt_maps(d['ids'], d['ids_txt'])

    score, mask = at_depth(d['dual'], d['itm_fwd'], k, 'forward')
    reported = 100.0 * (score.argmax(dim=1) == gt).float().mean().item()
    uniform = rr.candidate_game(c['rerank'], aff, 0.0, 1.0 / rr.STEPS)
    assert rr.r1(uniform, c) == pytest.approx(reported)
    assert rr.r1(c['reported'], c) == pytest.approx(reported)
    # same order as the reranker for every query, not only the same top-1
    assert (uniform.argsort(dim=1) == c['rerank'].argsort(dim=1)).all()

    w = 0.25
    fused = fuse_logit(d['itm_fwd'], d['dual'], mask, w, 'forward')
    fusion = 100.0 * (fused.argmax(dim=1) == gt).float().mean().item()
    started = rr.candidate_game(c['rerank'], aff, 0.0, 1.0 / (w * rr.STEPS), start=c['first'])
    assert rr.r1(started, c) == pytest.approx(fusion)


def test_shares_stay_a_distribution_and_the_affinity_has_no_self_support():
    d = toy(seed=1)
    c = rr.candidates(d)
    aff = rr.affinity(d['dual'], c['idx'])
    assert aff.shape == (40, 12, 12)
    assert aff.diagonal(dim1=1, dim2=2).abs().max().item() == 0.0
    assert torch.allclose(aff, aff.transpose(1, 2), atol=1e-5)
    for lam in (-2.0, 2.0):
        logx = rr.candidate_game(c['rerank'], aff, lam, 0.02)
        assert torch.isfinite(logx).all()
        assert torch.allclose(logx.exp().sum(dim=1), torch.ones(40), atol=1e-5)


def test_interaction_moves_mass_toward_or_away_from_look_alikes():
    # three candidates with equal reranker score; 0 and 1 are alike, 2 is alone
    rerank = torch.zeros(1, 3)
    aff = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    support = rr.candidate_game(rerank, aff, 1.0, 0.1).exp()[0]
    compete = rr.candidate_game(rerank, aff, -1.0, 0.1).exp()[0]
    assert support[0] > support[2] and support[1] > support[2]
    assert compete[2] > compete[0] and compete[2] > compete[1]


def test_scorer_game_trusts_the_scorer_that_agrees_with_the_consensus():
    # scorers 0 and 1 agree on candidate 0, scorer 2 alone prefers candidate 3
    a = torch.tensor([[2.0, 0.0, -1.0, -1.0]])
    b = torch.tensor([[1.5, 0.5, -1.0, -1.0]])
    odd = torch.tensor([[-1.0, -1.0, 0.0, 2.0]])
    logx, w = rr.scorer_game([a, b, odd], 0.1)
    assert logx.argmax(dim=1).item() == 0
    assert w[0, 2] < w[0, 0] and w[0, 2] < w[0, 1]
    assert torch.allclose(w.sum(dim=1), torch.ones(1), atol=1e-5)
    # with nothing learned yet (zero steps) the weights are equal
    _, w0 = rr.scorer_game([a, b, odd], 0.1, steps=0)
    assert torch.allclose(w0, torch.full((1, 3), 1.0 / 3))
