"""Logit-space score fusion keeps the reranker's margins where the probability saturates."""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import sweep_score_fusion as sf  # noqa: E402


def test_logit_fusion_reproduces_the_reranker_at_zero_and_resists_small_weights():
    # one query, four candidates: the reranker is confident in clip 0 (0.9990 vs 0.9900, a wide
    # margin in logits, a tiny one in probability); the first stage prefers clip 1
    itm = torch.tensor([[0.9990, 0.9900, 0.5000, 0.1000]])
    dual = torch.tensor([[0.10, 0.90, 0.20, 0.00]])
    mask = torch.ones_like(itm, dtype=torch.bool)
    assert sf.fuse_logit(itm, dual, mask, 0.0, 'forward').argmax(dim=1).item() == 0
    assert sf.fuse_logit(itm, dual, mask, 0.0, 'forward').argsort(dim=1, descending=True).tolist() == \
        itm.argsort(dim=1, descending=True).tolist()                      # w = 0: the reranker's order
    assert sf.fuse(itm, dual, mask, 0.05, 'forward').argmax(dim=1).item() == 1        # probability space flips
    assert sf.fuse_logit(itm, dual, mask, 0.05, 'forward').argmax(dim=1).item() == 0  # logit space does not
    assert sf.fuse_logit(itm, dual, mask, 5.0, 'forward').argmax(dim=1).item() == 1   # a large weight does
    # clips outside the candidate set stay below every candidate
    mask2 = torch.tensor([[True, True, False, False]])
    out = sf.fuse_logit(itm, dual, mask2, 1.0, 'forward')
    assert (out[0, 2:] == 0).all() and (out[0, :2] > 0).all()
