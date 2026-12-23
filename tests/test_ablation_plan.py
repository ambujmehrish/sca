"""The ablation arms are one change from the reported configuration, and their evaluation can
never write into, or read from, anything but the post-fix area."""
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import analyze_dumps as ad  # noqa: E402
import build_valid_results as bv  # noqa: E402
import ops_queue as q  # noqa: E402

ARMS = {'H1_no_qweight': {'sca_query_weighting': False},
        'G11_train_nomask': {'mask_p_full_start': 1.0, 'mask_p_full_end': 1.0},
        'G10_mask0': {'sca_beta': 0.0},
        'G8_sem0': {'sca_alpha': 0.0},
        'G6_lambda0': {'sca_lambda': 0.0},
        'H2_full_ft': {'use_lora': False}}


def _cfg(name):
    return json.load(open(os.path.join(ROOT, 'config/sca/ablations', name + '.json')))


def test_every_arm_is_the_reported_config_with_exactly_its_one_change():
    ref = _cfg('T9_qweight_only')
    for arm, change in ARMS.items():
        c = _cfg(arm)
        assert c['run_cfg'] == ref['run_cfg'], arm
        assert c['data_cfg'] == ref['data_cfg'], arm
        expect = dict(ref['model_cfg'])
        expect.update(change)
        assert c['model_cfg'] == expect, arm


def test_the_analysis_and_the_results_table_name_the_same_arms():
    assert set(ad.ARMS) == set(ARMS)
    cells = [pat for _, pat in bv.ABLATION[1:]]
    assert sorted(cells) == sorted('fixed/abl/%s_fs8_%%s' % a.lower() for a in ARMS)
    assert bv.ABLATION[0][1] == dict((m, p) for m, p, _ in bv.TABLE1)['SCALAR']    # reference = Table 1's cells
    for m in ad.ARMS:
        assert ad.MODELS[m].startswith('fixed/abl/')
    assert ad.MODELS['scalar'].startswith('fixed/abl/')


def test_ablation_table_prints_dashes_until_an_arm_has_both_numbers(tmp_path):
    root = str(tmp_path)
    d = os.path.join(root, 'fixed/abl/g10_mask0_fs8_msrvtt/log')
    os.makedirs(d)
    open(os.path.join(d, 'log.txt'), 'w').write(
        "Create Dataset msrvtt_ret Success. Len 1000\n"
        "==== evaluation--ret%tvas--msrvtt_ret_ret_area_forward========\n{'volume_T2D_r1': 44.0}\n"
        "==== evaluation--ret%tvas--msrvtt_ret_ret_itm_area========\n{'volume_ITM_T2D_r1': 54.0}\n")
    rows = dict(bv.ablation(root))
    assert rows['no mask-agreement loss'][0] == (44.0, 54.0)
    assert rows['no mask-agreement loss'][1] == (None, None)
    assert rows['no semantic loss'][0] == (None, None)


def test_evaluation_script_stays_in_the_post_fix_area_and_never_trains():
    src = open(os.path.join(ROOT, 'slurm_scripts/ablation_eval.sh')).read()
    assert 'export T9_ARM="workdir_pretrain/fixed_${NAME}"' in src          # fixed runs only
    outs = re.findall(r'out="([^"]+)"', src)
    assert outs and all(o.startswith('workdir/fixed/abl/') or o.startswith('workdir/fixed/missing/') for o in outs)
    assert 'workdir/fixed/sca_' not in src                                   # never Table 1's own cells
    assert '--require-trained' in src                                        # refuses untrained adapters
    assert 'configs_qweight' in src and 'configs_e1' in src                  # scored the way it was trained
    assert 'configs_qweight_fullft' in src                                   # a full fine-tune: no adapters at eval
    assert not re.search(r'run_pretrain|--mode training|run_config\.sh|run\.py', src)
    assert {'ablation_eval.sh', 'analyze_dumps.sh'} <= q.EVAL_SCRIPTS
    assert 'ablation_eval.sh' not in q.APPROVED_TRAINING


def test_uniform_and_query_weighted_eval_configs_differ_only_in_the_weighting():
    for b in ('msrvtt', 'didemo', 'activitynet', 'vatex'):
        e1 = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_e1/sca_%s.json' % b)))
        qw = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_qweight/sca_%s.json' % b)))
        assert qw['model_cfg'].pop('sca_query_weighting') is True
        assert qw['model_cfg'].pop('sca_tau_w') == 0.1
        assert e1 == qw, b


def test_full_finetune_eval_configs_differ_from_the_reported_ones_only_in_the_adapters():
    for b in ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps'):
        qw = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_qweight/sca_%s.json' % b)))
        ft = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_qweight_fullft/sca_%s.json' % b)))
        assert qw['model_cfg'].pop('use_lora') is True and ft['model_cfg'].pop('use_lora') is False
        assert qw == ft, b


def test_audiocaps_configs_of_every_method_read_the_reencoded_copy():
    for f in ('configs_qweight/sca_audiocaps.json', 'configs_e1/gram_audiocaps.json',
              'configs_e1/sca_audiocaps.json', 'configs_fsbb/sca_audiocaps.json',
              'configs_fsbb/gram_audiocaps.json', 'configs_qweight_fullft/sca_audiocaps.json'):
        s = open(os.path.join(ROOT, 'benchmark_eval', f)).read()
        assert '${WORK_ROOT}/sca_data/AudioCaps_reenc/videos' in s, f
        assert '${WORK_ROOT}/sca_data/AudioCaps_reenc/audios' in s, f
        assert '/AudioCaps/videos' not in s and '/AudioCaps/audios' not in s, f
