"""scripts/rerank_premise.py: group sampling, the rank of the clip's own text, the summary."""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import rerank_premise as rp  # noqa: E402


def test_groups_are_the_anchor_then_its_look_alikes_and_every_rank_draws_the_same():
    members = list(range(10, 30))
    nbrs = {m: [members[(i + j) % 20] for j in (1, 2, 3)] for i, m in enumerate(members)}
    a = rp.sample_groups(members, nbrs, 6, seed=0)
    b = rp.sample_groups(list(reversed(members)), nbrs, 6, seed=0)
    assert a == b and len(a) == 6
    for g in a:
        assert g[1:] == nbrs[g[0]] and len(g) == 4
    assert [g[0] for g in a] == sorted(g[0] for g in a)
    assert rp.sample_groups(members, nbrs, 6, seed=1) != a
    with pytest.raises(ValueError):
        rp.sample_groups(members, nbrs, 21, seed=0)
    nbrs[10] = [10, 11, 12]
    with pytest.raises(ValueError):
        rp.sample_groups(members, nbrs, 20, seed=0)


def test_rank_of_the_own_clip_counts_ties_against_it():
    assert rp.rank_of_first(torch.tensor([0.9, 0.1, 0.5])) == 1
    assert rp.rank_of_first(torch.tensor([0.4, 0.1, 0.5, 0.9])) == 3
    assert rp.rank_of_first(torch.tensor([0.5, 0.5, 0.1])) == 2          # a tie is not a win
    assert rp.rank_of_first(torch.tensor([0.5, 0.5, 0.5])) == 3


def test_summary_counts_per_query_and_modality_set():
    rows = [{('caption', 'va'): {'s1': 1, 'itm': 1, 'p_pos': 0.9, 'p_neg': 0.2},
             ('vision caption', 'va'): {'s1': 3, 'itm': 1, 'p_pos': 0.8, 'p_neg': 0.4}},
            {('caption', 'va'): {'s1': 1, 'itm': 2, 'p_pos': 0.5, 'p_neg': 0.6},
             ('vision caption', 'va'): {'s1': 2, 'itm': 7, 'p_pos': 0.2, 'p_neg': 0.8}}]
    lines = rp.summarise(rows)
    cap = next(l for l in lines if l.startswith('caption'))
    vis = next(l for l in lines if l.startswith('vision caption'))
    assert lines.index(cap) < lines.index(vis)                           # the training caption first
    nums = lambda l: [float(x) for x in l.replace('|', ' ').split()[-8:]]   # noqa: E731
    # groups, s1 R@1, reranker R@1, R@5, rr right & s1 wrong, rr wrong & s1 right, p own, p best other
    assert nums(cap) == [2, 100.0, 50.0, 100.0, 0.0, 50.0, 0.7, 0.4]
    assert nums(vis) == [2, 0.0, 50.0, 50.0, 50.0, 0.0, 0.5, 0.6]
