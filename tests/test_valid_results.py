"""experiments/results/valid/RESULTS.md may only carry usable numbers."""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import build_valid_results as bv  # noqa: E402


def _size(rel):
    """The test-set size line our trunk logs, with the benchmark's full size."""
    bench = next(b for b in bv.BENCHES if b in rel)
    return 'Create Dataset %s_ret Success. Len %d\n' % (bench, bv.expected_items(rel, bench))


def _cell(root, rel, r1):
    d = os.path.join(root, rel, 'log')
    os.makedirs(d)
    open(os.path.join(d, 'log.txt'), 'w').write(_size(rel) +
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
    assert 'audiocaps' in bv.TABLE1_BENCHES and 'audiocaps' not in bv.ANALYSIS_BENCHES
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
    assert 'SCALAR & -- & \\textbf{54.9} & -- & -- & -- & --' in tex
    assert 'PMRL & -- & \\underline{54.3}' in tex and 'GRAM & -- & 52.5' in tex
    assert '99.0' not in tex


def _cell2(root, rel, s1, itm):
    d = os.path.join(root, rel, 'log')
    os.makedirs(d)
    open(os.path.join(d, 'log.txt'), 'w').write(_size(rel) +
        "==== evaluation--ret%tvas--x_ret_ret_area_forward========\n{'volume_T2D_r1': " + str(s1) + "}\n"
        "==== evaluation--ret%tvas--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': " + str(itm) + "}\n")


def test_missing_sweep_is_reported_only_when_complete_and_its_control_matches_table1(tmp_path):
    root = str(tmp_path)
    pat, ref = 'fixed/missing/t9_qweight_only_%s_%s', 'fixed/sca_fs8_%s'
    _cell2(root, ref % 'msrvtt', 44.4, 54.9)
    for rate, s1, itm in (('r00', 44.5, 54.7), ('r25', 43.0, 54.0), ('r50', 41.0, 53.0), ('r75', 39.0, 52.0)):   # 0%: within repeat spread
        _cell2(root, pat % ('msrvtt', rate), s1, itm)
    reasons = {}
    assert bv.missing_row(root, pat, ref, 'msrvtt', reasons, 'SCALAR') is None        # r90 not there yet
    _cell2(root, pat % ('msrvtt', 'r90'), 37.0, 51.0)
    row = bv.missing_row(root, pat, ref, 'msrvtt', reasons, 'SCALAR')
    assert row[0] == (44.5, 54.7) and row[-1] == (37.0, 51.0) and not reasons
    # a control that does not reproduce Table 1 refuses the whole row
    _cell2(root, ref % 'didemo', 34.7, 50.0)
    for rate in ('r00', 'r25', 'r50', 'r75', 'r90'):
        _cell2(root, pat % ('didemo', rate), 30.0, 48.0)
    assert bv.missing_row(root, pat, ref, 'didemo', reasons, 'SCALAR') is None
    assert any('DiDeMo' in r and 'not reported' in r for r in reasons)
    for _, p, _ in bv.MISSING:
        assert p.startswith('fixed/missing/')


def _log(root, rel, text):
    d = os.path.join(root, rel, 'log')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'log.txt'), 'a') as f:
        f.write(_size(rel) + text)


def test_audiocaps_counts_only_after_a_run_on_the_reencoded_videos(tmp_path):
    root = str(tmp_path)
    rel = 'fixed/sca_fs8_audiocaps'
    old_run = ("'vision': '/data/AudioCaps/videos'\n"
               "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': 33.0}\n")
    _log(root, rel, old_run)
    reasons = {}
    assert bv.number(root, 'SCALAR', 'audiocaps', rel, reasons) is None          # old videos only
    assert bv.AC_PENDING in reasons
    _log(root, rel, "'vision': '/work/sca_data/AudioCaps_reenc/videos'\n")      # re-run crashed before a result
    assert bv.number(root, 'SCALAR', 'audiocaps', rel, {}) is None
    _log(root, rel, "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': 36.4}\n")
    assert bv.number(root, 'SCALAR', 'audiocaps', rel, {}) == 36.4
    _log(root, rel, old_run)                                                      # a later run on the old videos
    assert bv.number(root, 'SCALAR', 'audiocaps', rel, {}) is None


def test_barybind_activitynet_needs_the_chunked_scorer_and_a_matching_control(tmp_path):
    root = str(tmp_path)
    anet, ctl, ref = 'parity/barybind_fs8_activitynet', bv.BB_CONTROL[0], bv.BB_CONTROL[1]
    res = lambda s1, itm: ("==== evaluation--ret%tva--x_ret_ret_area_forward========\n{'volume_T2D_r1': " + str(s1) + "}\n"
                           "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': " + str(itm) + "}\n")
    _log(root, anet, res(30.0, 53.0))
    _log(root, ref, res(35.0, 51.3))
    m = 'BaryBind (T-VA)'
    assert bv.number(root, m, 'activitynet', anet, {}) is None                    # no chunked-scorer line
    open(os.path.join(root, anet, 'run.txt'), 'w').write('[run_with_forkserver] ... 512 text rows at a time\n')
    reasons = {}
    assert bv.number(root, m, 'activitynet', anet, reasons) is None               # no control yet
    assert bv.BB_PENDING in reasons
    _log(root, ctl, res(35.0, 52.0))
    open(os.path.join(root, ctl, 'run.txt'), 'w').write('... 512 text rows at a time\n')
    assert bv.number(root, m, 'activitynet', anet, {}) is None                    # control off by 0.7
    os.remove(os.path.join(root, ctl, 'log', 'log.txt'))
    _log(root, ctl, res(35.1, 51.2))
    assert bv.number(root, m, 'activitynet', anet, {}) == 53.0
    assert bv.number(root, m, 'msrvtt', ref, {}) == 51.3                          # other cells untouched


def _audit(harvest, arm, audio_zero=0):
    os.makedirs(harvest, exist_ok=True)
    open(os.path.join(harvest, 'lora_weights_fixed_%s.txt' % arm), 'w').write(
        'encoder                lora_B all-zero      max |B| |       base  identical    changed\n'
        'vision_encoder             80        0    3.3e-03 |          0          0          0\n'
        'audio_encoder              24        %d    2.2e-03 |        250        250          0\n'
        'multimodal_encoder         48        0    4.3e-03 |        324        324          0\n' % audio_zero)


def test_seed_table_needs_a_clean_adapter_audit_and_every_cell(tmp_path):
    root, harvest = str(tmp_path / 'w'), str(tmp_path / 'h')
    vals = {'seed 50 (reported)': (44.4, 54.9), 'seed 51': (44.7, 54.5), 'seed 52': (44.5, 54.5)}
    for name, pat, arm in bv.SEEDS:
        for b in bv.ANALYSIS_BENCHES:
            _cell2(root, pat % b, *vals[name])
        _audit(harvest, arm)
    reasons = {}
    rows, stats = bv.seed_rows(root, reasons, harvest)
    assert not reasons and [r[1][0] for r in rows] == list(vals.values())
    assert abs(stats[0][0] - 44.533) < 1e-2 and abs(stats[0][2] - 54.633) < 1e-2 and stats[0][1] > 0
    # an untrained audio adapter in the final checkpoint removes that seed and the mean
    _audit(harvest, 's2_t9_seed52', audio_zero=2)
    rows, stats = bv.seed_rows(root, reasons, harvest)
    assert stats is None and rows[2][1][0] == (None, None) and any('seed 52' in r for r in reasons)
    assert not bv.adapters_all_trained('no_such_arm', harvest)


def test_a_cell_counts_only_when_it_scored_the_full_test_set(tmp_path):
    root = str(tmp_path)
    rel = 'pmrl_eval/activitynet'
    d = os.path.join(root, rel, 'log')
    os.makedirs(d)
    res = "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': 54.1}\n"
    open(os.path.join(d, 'log.txt'), 'w').write(res)
    reasons = {}
    assert bv.number(root, 'PMRL', 'activitynet', rel, reasons) is None           # size never logged
    assert any('do not state' in r for r in reasons)
    open(os.path.join(root, rel, 'run.txt'), 'w').write(
        '[run_with_forkserver] DataLoader over activitynet_ret: 4684 items, 4684 unique ids\n')
    reasons = {}
    assert bv.number(root, 'PMRL', 'activitynet', rel, reasons) is None           # 232 clips dropped
    assert any('4684' in r and 'not comparable' in r for r in reasons)
    open(os.path.join(root, rel, 'run.txt'), 'w').write(
        '[run_with_forkserver] DataLoader over activitynet_ret: 4684 items\n'
        '[run_with_forkserver] DataLoader over activitynet_ret: 4916 items\n')   # last run: full set
    assert bv.number(root, 'PMRL', 'activitynet', rel, {}) == 54.1
    assert bv.expected_items('fixed/sca_fsbb_activitynet', 'activitynet') == 4843
    assert bv.expected_items('fixed/sca_fs8_activitynet', 'activitynet') == 4916


def test_matched_audio_table_shows_only_cells_that_scored_the_reference_clips(tmp_path):
    root = str(tmp_path)
    res = lambda s1, itm: ("==== evaluation--ret%tva--x_ret_ret_area_forward========\n{'volume_T2D_r1': " + str(s1) + "}\n"
                           "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': " + str(itm) + "}\n")
    ours = "[DATA] activitynet_ret: 4684 test items scored, exactly the annotation file's 4684 (4684 unique); ids sha256 %s\n"
    theirs = "[run_with_forkserver] DataLoader over activitynet_ret: %d items, %d unique ids, ids sha256 %s\n"
    def put(rel, text):
        d = os.path.join(root, rel, 'log')
        os.makedirs(d)
        open(os.path.join(d, 'log.txt'), 'w').write(text)
    put('anet_audio/gram_fs8_activitynet', ours % ('a' * 16) + res(31.0, 56.0))
    reasons = {}
    rows, clips = bv.anet_audio(root, reasons)                                   # no reference yet
    assert clips is None and all(a is None and b is None for _, a, b in rows)
    put('anet_audio/sca_fs8_activitynet', ours % ('a' * 16) + res(35.0, 56.5))
    put('pmrl_eval/activitynet', theirs % (4684, 4684, 'a' * 16) + res(30.0, 54.1))
    put('anet_audio/vast_fs8_activitynet', (ours % ('b' * 16)) + res(8.0, 29.0))  # other clips
    put('parity/barybind_fs8_activitynet_audio', res(24.9, 55.6))                # no fingerprint
    reasons = {}
    rows, clips = bv.anet_audio(root, reasons)
    got = {m: (a, b) for m, a, b in rows}
    assert clips == 4684
    assert got['SCALAR'] == (35.0, 56.5) and got['GRAM'] == (31.0, 56.0) and got['PMRL'] == (30.0, 54.1)
    assert got['VAST (starting point)'] == (None, None) and got['BaryBind (T-VA)'] == (None, None)
    assert any('VAST' in r and 'fingerprint' in r for r in reasons)
    assert any('BaryBind' in r and 'do not state' in r for r in reasons)


def test_audiocaps_check_ignores_a_log_that_never_carries_results(tmp_path):
    root, rel = str(tmp_path), 'pmrl_eval/audiocaps'
    _log(root, rel, "val_vision : /work/sca_data/AudioCaps_reenc/videos\n"
                    "==== evaluation--ret%tva--x_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': 34.4}\n")
    # the launcher's own output names the videos and the test-set size, never the results
    open(os.path.join(root, rel, 'run.txt'), 'w').write(
        "val_vision : /work/sca_data/AudioCaps_reenc/videos\n"
        "[run_with_forkserver] DataLoader over audiocaps_ret: 704 items, 704 unique ids, ids sha256 0123456789abcdef\n")
    assert bv.number(root, 'PMRL', 'audiocaps', rel, {}) == 34.4
    open(os.path.join(root, rel, 'run.txt'), 'a').write("val_vision : /data/AudioCaps/videos\n")   # old videos last
    assert bv.number(root, 'PMRL', 'audiocaps', rel, {}) is None
