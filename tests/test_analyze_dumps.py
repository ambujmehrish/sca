"""scripts/analyze_dumps.py: depth sweep and paired tests computed from saved score matrices."""
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import analyze_dumps as ad  # noqa: E402


def _dump(dual, itm, k=3):
    n_t, n_g = dual.shape
    ids = ['c%d' % j for j in range(n_g)]
    return {'dual': dual, 'itm_fwd': itm, 'itm_bwd': itm, 'ids': ids, 'ids_txt': ids[:n_t], 'itm_rerank_num': k}


def test_hits_follow_the_evaluations_rule_at_every_depth():
    # query 0: first stage ranks the right clip first, reranker agrees
    # query 1: right clip is 2nd of the first stage; the reranker lifts it, but only if depth >= 2
    # query 2: right clip is outside the top 3: no depth up to 3 can recover it
    # query 3: first stage is right, the reranker prefers another clip once it sees it (depth >= 2)
    dual = torch.tensor([[0.9, 0.2, 0.1, 0.0], [0.8, 0.7, 0.1, 0.0], [0.9, 0.8, 0.1, 0.7],
                         [0.5, 0.1, 0.0, 0.9]])
    itm = torch.tensor([[0.9, 0.1, 0.1, 0.1], [0.2, 0.9, 0.1, 0.1], [0.5, 0.4, 0.99, 0.3],
                        [0.8, 0.1, 0.1, 0.6]])
    d = _dump(dual, itm)
    f1, c1, s1 = ad.hits(d, 1)
    f2, c2, _ = ad.hits(d, 2)
    f3, c3, _ = ad.hits(d, 3)
    assert f1.tolist() == [True, False, False, True] and c1.tolist() == [True, False, False, True]
    assert f2.tolist() == [True, True, False, False] and c2.tolist() == [True, True, False, True]
    assert f3.tolist() == [True, True, False, False] and c3.tolist() == [True, True, False, True]
    assert s1.tolist() == [True, False, False, True]                # first stage alone, any depth
    try:
        ad.hits(d, 4)                                               # deeper than what was saved
    except ValueError as e:
        assert 'deeper' in str(e)
    else:
        raise AssertionError('a depth beyond the saved candidates was accepted')


def test_sign_test_is_exact_and_two_sided():
    assert ad.sign_test(0, 0) == 1.0
    assert ad.sign_test(5, 5) == 1.0
    assert abs(ad.sign_test(10, 0) - 2 / 2 ** 10) < 1e-12
    assert abs(ad.sign_test(0, 10) - ad.sign_test(10, 0)) < 1e-15
    assert abs(ad.sign_test(8, 2) - 2 * (1 + 10 + 45) / 2 ** 10) < 1e-12
    # thousands of discordant queries (ActivityNet has 4,916): no float overflow, sane values
    assert ad.sign_test(1500, 1500) == 1.0
    assert 0.0 <= ad.sign_test(1700, 1300) < 1e-10
    assert 0.3 < ad.sign_test(1520, 1480) < 0.6


def test_paired_reports_difference_interval_and_discordant_counts():
    a = torch.tensor([True] * 60 + [False] * 40)
    b = torch.tensor([True] * 40 + [False] * 60)
    r = ad.paired(a, b, n_boot=2000)
    assert r['queries'] == 100 and r['a'] == 60.0 and r['b'] == 40.0 and r['diff'] == 20.0
    assert r['a_only'] == 20 and r['b_only'] == 0
    assert r['ci95'][0] > 0 and r['ci95'][0] < 20.0 < r['ci95'][1]
    same = ad.paired(a, a, n_boot=200)
    assert same['diff'] == 0.0 and same['ci95'] == [0.0, 0.0] and same['p_sign'] == 1.0


def test_missing_dumps_are_listed_and_never_filled(tmp_path):
    root = tmp_path
    dual = torch.eye(4) + 0.1 * torch.rand(4, 4)
    for model, pat in (('scalar', ad.MODELS['scalar']), ('gram', ad.MODELS['gram'])):
        d = root / (pat % 'msrvtt')
        d.mkdir(parents=True)
        itm = torch.eye(4) if model == 'scalar' else torch.eye(4).flip(0)
        dump = _dump(dual, itm, k=50)
        dump['itm_rerank_num'] = 50
        torch.save(dump, d / 'rerank_tvas_step1.pt')
    # only 4 clips exist, so cut the depths to what the toy gallery has
    old = ad.DEPTHS
    ad.DEPTHS = (2, 4)
    try:
        res = ad.analyse(str(root))
    finally:
        ad.DEPTHS = old
    assert set(res['depth']) == {'scalar', 'gram'} and set(res['depth']['scalar']) == {'msrvtt'}
    assert res['depth']['scalar']['msrvtt']['4']['r1'] == 100.0
    assert res['depth']['gram']['msrvtt']['4']['r1'] == 0.0
    assert res['paired']['scalar vs gram']['msrvtt']['final']['diff'] == 100.0
    assert res['paired']['scalar vs gram']['msrvtt']['first_stage']['diff'] == 0.0
    assert 'scalar/didemo' in res['missing'] and 'vast/msrvtt' in res['missing']
    assert 'G10_mask0/msrvtt' in res['missing']
    assert 'scalar vs vast' not in res['paired']                   # no pair without both dumps
    text = ad.render(res)
    assert 'scalar vs gram' in text and 'No dump' in text


def test_dumps_in_a_different_order_are_not_compared(tmp_path):
    root = tmp_path
    dual = torch.eye(3)
    for model, order in (('scalar', [0, 1, 2]), ('gram', [1, 0, 2])):
        d = root / (ad.MODELS[model] % 'vatex')
        d.mkdir(parents=True)
        dump = _dump(dual, dual, k=50)
        dump['ids'] = ['c%d' % j for j in order]
        dump['ids_txt'] = list(dump['ids'])
        torch.save(dump, d / 'rerank_tva_step1.pt')
    old = ad.DEPTHS
    ad.DEPTHS = (3,)
    try:
        res = ad.analyse(str(root))
    finally:
        ad.DEPTHS = old
    assert 'scalar vs gram' not in res['paired']
    assert 'scalar vs gram/vatex' in res['missing']


def test_tie_range_brackets_any_sort_order_of_equal_scores():
    # query 0: correct clip strictly best; query 1: a duplicated clip scores exactly like the
    # correct one (stage 1 and reranker), so R@1 depends on how a sort orders equal values
    dual = torch.tensor([[0.9, 0.2, 0.1, 0.0], [0.7, 0.7, 0.1, 0.0], [0.1, 0.2, 0.9, 0.0],
                         [0.1, 0.2, 0.3, 0.9]])
    itm = torch.tensor([[0.9, 0.1, 0.1, 0.1], [0.6, 0.6, 0.1, 0.1], [0.1, 0.1, 0.8, 0.1],
                        [0.1, 0.1, 0.1, 0.8]])
    d = _dump(dual, itm, k=3)
    t = ad.ties(d)
    assert t['final'] == [75.0, 100.0] and t['first_stage'] == [75.0, 100.0]
    # compared at the evaluation's one-decimal precision: 1595 of 4916 right is 32.445 -> logged 32.4
    assert round(100.0 * 1595 / 4916, 1) == 32.4 and round(100.0 * 1595 / 4916, 2) == 32.45
    lo, hi = ad.tie_bounds(dual, torch.tensor([0, 1, 2, 3]))
    assert lo.tolist() == [True, False, True, True] and hi.tolist() == [True, True, True, True]
