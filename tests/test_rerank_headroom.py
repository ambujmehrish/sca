"""scripts/rerank_headroom.py: agreement between the first stage and the reranker, and gating."""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import rerank_headroom as rh  # noqa: E402


def test_agreement_counts_and_gating_by_first_stage_confidence():
    ids = ['c%d' % j for j in range(4)]
    # q0: first stage right and very confident; the reranker prefers another clip ("broken")
    # q1: first stage wrong; the reranker fixes it      q2: both right      q3: both wrong
    dual = torch.tensor([[0.90, 0.10, 0.05, 0.00],
                         [0.50, 0.45, 0.10, 0.00],
                         [0.10, 0.20, 0.60, 0.00],
                         [0.50, 0.40, 0.30, 0.20]])
    itm = torch.tensor([[0.60, 0.90, 0.10, 0.10],
                        [0.20, 0.90, 0.10, 0.10],
                        [0.10, 0.20, 0.90, 0.10],
                        [0.90, 0.20, 0.10, 0.30]])
    d = {'dual': dual, 'itm_fwd': itm, 'itm_bwd': itm, 'ids': ids, 'ids_txt': ids, 'itm_rerank_num': 4}
    s1, fin, conf, in_cand, _ = rh.per_query(d)
    assert s1.tolist() == [True, False, True, False]
    assert fin.tolist() == [False, True, True, False]
    assert in_cand.all() and conf.argmax().item() == 0            # q0 has the widest gap
    assert rh.gate(s1, fin, conf, 0) == 50.0                       # the reported protocol
    assert rh.gate(s1, fin, conf, 25) == 75.0                      # trust the first stage on q0 only
    assert rh.gate(s1, fin, conf, 100) == 50.0                     # the first stage alone
