"""experiments/results/valid/RESULTS.md may only carry usable numbers."""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import build_valid_results as bv  # noqa: E402


def _cell(root, rel, r1):
    d = os.path.join(root, rel, 'log')
    os.makedirs(d)
    open(os.path.join(d, 'log.txt'), 'w').write(
        "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': " + str(r1) + "}\n")


def test_scalar_is_read_only_from_post_fix_cells(tmp_path):
    root = str(tmp_path)
    _cell(root, 'rerank_swap/own_sca_msrvtt', 54.4)          # a pre-fix SCALAR cell
    _cell(root, 'rerank_swap/own_gram_msrvtt', 52.5)
    reasons = {}
    assert bv.value(root, 'SCALAR', 'msrvtt', 'fixed/sca_fs8_msrvtt', reasons) == '--'
    assert bv.value(root, 'GRAM', 'msrvtt', 'rerank_swap/own_gram_msrvtt', reasons) == '52.5'
    _cell(root, 'fixed/sca_fs8_msrvtt', 55.5)
    assert bv.value(root, 'SCALAR', 'msrvtt', 'fixed/sca_fs8_msrvtt', reasons) == '55.5'
    for _, _, rows in bv.TABLES:
        for method, pat in rows:
            if method.startswith('SCALAR'):
                assert pat.startswith('fixed/'), (method, pat)
    assert all(pat.startswith('fixed/') for m, pat in bv.TVA[2] if m.startswith('SCALAR'))


def test_blocked_cells_print_dashes_even_when_a_log_has_a_number(tmp_path):
    root = str(tmp_path)
    _cell(root, 'rerank_swap/own_gram_audiocaps', 32.2)
    reasons = {}
    assert bv.value(root, 'GRAM', 'audiocaps', 'rerank_swap/own_gram_audiocaps', reasons) == '--'
    assert any('AudioCaps' in r for r in reasons)

