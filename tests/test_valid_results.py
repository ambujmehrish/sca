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



def _params(tmp_path, rows):
    import json
    p = tmp_path / 'trained_params.json'
    p.write_text(json.dumps({'rule': 'x', 'rows': rows}))
    return bv.load_params(str(p))


def test_table1_holds_only_usable_rows_and_reads_scalar_from_post_fix_cells():
    assert 'audiocaps' not in bv.TABLE1_BENCHES
    names = [m for m, _, _ in bv.TABLE1]
    assert 'HyperGRAM' not in names and not any('reranker' in m for m in names)
    for m, pat, key in bv.TABLE1:
        if m.startswith('SCALAR'):
            assert pat.startswith('fixed/') and key == 'scalar'


def test_trained_parameters_come_only_from_the_measured_file(tmp_path):
    reasons = {}
    assert bv.load_params(str(tmp_path / 'absent.json')) == {}
    assert bv.fmt_params(bv.trained({}, 'GRAM', 'gram', reasons)) == '--'      # not measured: no number
    assert any('GRAM' in r and 'not measured' in r for r in reasons)
    params = _params(tmp_path, {'gram': {'trained': 1396646248, 'all': 1396646248},
                                'scalar': {'trained': 11911684, 'all': 1400054121},
                                'barybind': {'error': 'FileNotFoundError: gone'}})
    assert bv.fmt_params(bv.trained(params, 'GRAM', 'gram', reasons)) == '1396.6 M (100%)'
    assert bv.fmt_params(bv.trained(params, 'SCALAR', 'scalar', reasons)) == '11.9 M (0.85%)'
    assert bv.fmt_params(bv.trained(params, 'BaryBind (T-VA)', 'barybind', reasons)) == '--'
    assert any('BaryBind' in r and 'gone' in r for r in reasons)
    assert bv.fmt_params(bv.trained(params, 'VAST (starting point)', None, reasons)) == '--'
    assert bv.NOT_TRAINED in reasons


def test_table1_marks_best_and_second_and_leaves_missing_cells_unmarked(tmp_path):
    root = str(tmp_path)
    _cell(root, 'rerank_swap/own_gram_msrvtt', 52.5)
    _cell(root, 'pmrl_eval/msrvtt', 54.3)
    _cell(root, 'fixed/sca_fs8_msrvtt', 54.9)
    _cell(root, 'rerank_swap/own_sca_didemo', 99.0)            # a pre-fix SCALAR cell: must not appear
    reasons = {}
    rows = bv.table1(root, {}, reasons)
    by = {m: vals for m, _, vals in rows}
    assert by['SCALAR'][0] == 54.9 and by['SCALAR'][1] is None
    assert bv.ranks(rows)[0] == (54.9, 54.3) and bv.ranks(rows)[1] == (None, None)
    tex = bv.table1_tex(rows)
    assert 'SCALAR & -- & \\textbf{54.9} & -- & -- & --' in tex
    assert 'PMRL & -- & \\underline{54.3}' in tex and 'GRAM & -- & 52.5' in tex
    assert '99.0' not in tex and 'AudioCaps' not in tex
