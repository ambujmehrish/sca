"""Protocol-parity and reranker-swap plumbing: external candidates, frame-set configs, summary."""
import importlib.util
import json
import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def _dump(path, task='tvas', ids=('a', 'b', 'c'), ids_txt=('a', 'b', 'c'), dual=None):
    n_t, n_v = len(ids_txt), len(ids)
    torch.save({'task': task, 'dual': dual if dual is not None else torch.randn(n_t, n_v),
                'itm_fwd': torch.zeros(n_t, n_v), 'itm_bwd': torch.zeros(n_t, n_v),
                'ids': list(ids), 'ids_txt': list(ids_txt), 'itm_rerank_num': 2,
                'global_step': 0}, path)


def test_external_candidates_off_by_default(monkeypatch):
    from evaluation.evaluation_mm import _external_candidates
    monkeypatch.delenv('SCA_EXTERNAL_CANDIDATES', raising=False)
    assert _external_candidates('tvas', ['a'], ['a'], torch.zeros(1, 1)) is None


def test_external_candidates_returns_the_dumped_score(tmp_path, monkeypatch):
    from evaluation.evaluation_mm import _external_candidates
    dual = torch.tensor([[0.9, 0.1, 0.2], [0.3, 0.8, 0.1], [0.0, 0.2, 0.7]])
    p = tmp_path / 'rerank_tvas_step0.pt'
    _dump(p, dual=dual)
    monkeypatch.setenv('SCA_EXTERNAL_CANDIDATES', str(p))
    got = _external_candidates('tvas', ['a', 'b', 'c'], ['a', 'b', 'c'], torch.zeros(3, 3))
    assert torch.equal(got, dual)


@pytest.mark.parametrize('kw, ids, ids_txt, task', [
    ({}, ['a', 'c', 'b'], ['a', 'b', 'c'], 'tvas'),        # gallery order differs
    ({}, ['a', 'b', 'c'], ['b', 'a', 'c'], 'tvas'),        # query order differs
    ({}, ['a', 'b', 'c'], ['a', 'b', 'c'], 'tva'),         # different task
])
def test_external_candidates_refuse_to_realign(tmp_path, monkeypatch, kw, ids, ids_txt, task):
    from evaluation.evaluation_mm import _external_candidates
    p = tmp_path / 'd.pt'
    _dump(p, **kw)
    monkeypatch.setenv('SCA_EXTERNAL_CANDIDATES', str(p))
    with pytest.raises(RuntimeError):
        _external_candidates(task, ids, ids_txt, torch.zeros(3, 3))


def test_external_candidates_missing_file_raises(tmp_path, monkeypatch):
    from evaluation.evaluation_mm import _external_candidates
    monkeypatch.setenv('SCA_EXTERNAL_CANDIDATES', str(tmp_path / 'nope.pt'))
    with pytest.raises(FileNotFoundError):
        _external_candidates('tvas', ['a'], ['a'], torch.zeros(1, 1))


def test_external_candidates_choose_which_clips_get_reranked(tmp_path, monkeypatch):
    """The external matrix only decides the top-k; the score written is the reranker's."""
    from evaluation import evaluation_mm as em

    class Cfg:
        sca_itm_qw_gamma = 0.0

    class M:
        config = Cfg()

        def compute_slice_scores(self, cond, ids, mask):
            return cond[:, 0, 0] + ids[:, 0].float() * 0.01

    monkeypatch.setattr(em.dist, 'get_world_size', lambda: 1)
    monkeypatch.setattr(em.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(em, 'all_gather_list', lambda x: [x])
    monkeypatch.setattr(em, 'ddp_allgather', lambda x: x)
    cond = torch.tensor([1.0, 2.0, 3.0]).view(3, 1, 1)
    input_ids = torch.arange(3).view(3, 1)
    mask = torch.ones(3, 1)
    ext = torch.tensor([[0.0, 1.0, 0.9], [1.0, 0.0, 0.9], [1.0, 0.9, 0.0]])
    out = em.refine_score_matrix(cond, input_ids, mask, ext, M(), 2, direction='forward')
    assert (out[0, 0] == 0) and (out[1, 1] == 0) and (out[2, 2] == 0)
    assert torch.isclose(out[0, 1], torch.tensor(2.0)) and torch.isclose(out[2, 0], torch.tensor(1.02))


def _mpc():
    spec = importlib.util.spec_from_file_location('mpc', os.path.join(ROOT, 'scripts/make_parity_configs.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('model', ['sca', 'gram'])
@pytest.mark.parametrize('bench', ['msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps'])
def test_fsbb_configs_change_only_test_frames(model, bench):
    mpc = _mpc()
    cfg = mpc.ours_config(model, bench, 'fsbb')
    v = cfg['data_cfg']['val'][0]
    assert v['vision_sample_num'] == mpc.FRAMESETS['fsbb'][bench]
    assert cfg['data_cfg']['train'][0]['vision_sample_num'] == 8
    committed = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_fsbb/%s_%s.json' % (model, bench))))
    assert committed == cfg, 'committed configs_fsbb is stale; rerun make_parity_configs.py ours'


def test_barybind_configs_use_our_data_and_their_model_defaults(monkeypatch):
    monkeypatch.setenv('DATA_ROOT', '/data')
    monkeypatch.setenv('WORK_ROOT', '/work')        # the re-encoded AudioCaps copy lives there
    monkeypatch.setenv('SCA_CACHE_ROOT', '/cache')
    mpc = _mpc()
    for fs, frames in mpc.FRAMESETS.items():
        for b in mpc.BENCHES:
            cfg = mpc.barybind_config(b, fs)
            ours = mpc.load(mpc.SOURCES['sca'] % b)['data_cfg']['val'][0]
            v = cfg['data_cfg']['val'][0]
            assert cfg['model_cfg']['default'] == './config/barybind/default_model_cfg.json'
            assert cfg['model_cfg']['itm_rerank_num'] == 50
            assert v['task'] == ours['task'] and v['audio_sample_num'] == ours['audio_sample_num']
            assert v['vision_sample_num'] == frames[b]
            assert os.path.isabs(v['txt']) and v['txt'].endswith(mpc.test_annotation(ours['txt'], frames[b]))
            assert '$' not in json.dumps(cfg)
            assert 'epoch' in cfg['data_cfg']['train'][0]


def test_barybind_configs_refuse_unset_data_root(monkeypatch):
    monkeypatch.delenv('DATA_ROOT', raising=False)
    with pytest.raises(KeyError):
        _mpc().barybind_config('msrvtt', 'fs8')


def test_summary_prints_missing_for_absent_cells(tmp_path, monkeypatch, capsys):
    import summarize_parity as sp
    monkeypatch.setattr(sp, 'ROOT', str(tmp_path))
    assert sp.main.__call__ and sp.cell(str(tmp_path / 'none')) == {}
    monkeypatch.setattr(sys, 'argv', ['summarize_parity.py'])
    assert sp.main() == 1
    assert 'MISSING' in capsys.readouterr().out


def test_summary_reads_ours_and_barybind_log_dialects(tmp_path):
    import summarize_parity as sp
    ours = tmp_path / 'own' / 'log'
    ours.mkdir(parents=True)
    (ours / 'log.txt').write_text(
        "==== evaluation--ret%tvas--msrvtt_ret_ret_itm_area========\n"
        "{'volume_ITM_T2D_r1': 54.8, 'volume_ITM_T2D_recall': '54.8/78.0/86.0', 'volume_ITM_D2T_r1': 50.0}\n"
        "==== evaluation--ret%tvas--msrvtt_ret_ret_area_forward========\n"
        "{'volume_T2D_r1': 45.2, 'volume_T2D_recall': '45.2/70.0/80.0'}\n"
        "==== evaluation--ret%tvas--msrvtt_ret_ret_itm_ext========\n"
        "{'volume_ITM_T2D_r1': 55.9, 'volume_ITM_T2D_recall': '55.9/79.0/87.0'}\n")
    got = sp.cell(str(tmp_path / 'own'))
    assert got == {'itm': 54.8, 'stage1': 45.2, 'ext': 55.9}


@pytest.mark.parametrize('model', ['sca', 'gram'])
@pytest.mark.parametrize('bench, fs', [('msrvtt', 'fs8'), ('vatex', 'fs8'), ('vatex', 'fsbb')])
def test_tva_configs_change_only_the_task(model, bench, fs):
    mpc = _mpc()
    cfg = mpc.tva_config(model, bench, fs)
    base = mpc.ours_config(model, bench, 'fsbb') if fs == 'fsbb' else mpc.load(mpc.SOURCES[model] % bench)
    for part in ('train', 'val'):
        for e in cfg['data_cfg'][part]:
            assert e['task'] == 'ret%tva'
            e['task'] = 'ret%tvas'
    assert cfg == base
    committed = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_tva/%s_%s_%s.json' % (model, bench, fs))))
    assert committed == mpc.tva_config(model, bench, fs)


def test_tva_refuses_a_benchmark_that_is_not_tvas():
    with pytest.raises(ValueError):
        _mpc().tva_config('sca', 'didemo', 'fs8')


def test_rerank_is_unchanged_when_the_gallery_shard_sits_in_host_memory(monkeypatch):
    """condition_feats kept on the CPU (32-frame ActivityNet) gives the same scores."""
    from evaluation import evaluation_mm as em

    class Cfg:
        sca_itm_qw_gamma = 0.0

    class M:
        config = Cfg()

        def compute_slice_scores(self, cond, ids, mask):
            assert cond.device == ids.device
            return cond.sum(dim=(1, 2)) + ids[:, 0].float() * 0.01

    monkeypatch.setattr(em.dist, 'get_world_size', lambda: 1)
    monkeypatch.setattr(em.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(em, 'all_gather_list', lambda x: [x])
    monkeypatch.setattr(em, 'ddp_allgather', lambda x: x)
    g = torch.Generator().manual_seed(0)
    cond = torch.randn(6, 3, 4, generator=g)
    ids, mask = torch.arange(5).view(5, 1), torch.ones(5, 1)
    sim = torch.randn(5, 6, generator=g)
    a = em.refine_score_matrix(cond, ids, mask, sim, M(), 3, direction='forward')
    store = [cond[:2], cond[2:4], cond[4:]]
    host = em._concat_to_host(store)
    assert store == [] and torch.equal(host, cond)
    b = em.refine_score_matrix(host, ids, mask, sim, M(), 3, direction='forward')
    assert torch.equal(a, b)


def test_activitynet_test_entries_use_the_subset_for_their_frame_count():
    """No eval config reads the raw ActivityNet test file; 8 and 32 frames use their own lists."""
    import glob
    for f in glob.glob(os.path.join(ROOT, 'benchmark_eval', '**', '*.json'), recursive=True):
        if 'eval_results' in f:
            continue
        txt = open(f).read()
        assert 'activitynet/descs_ret_test' not in txt, f
        if 'activitynet_test_fs' not in txt:
            continue
        for part in ('train', 'val'):
            for e in json.loads(txt)['data_cfg'].get(part, []):
                if 'activitynet_test_fs' in e.get('txt', ''):
                    # configs_anet_audio: the 8-frame subset restricted to clips with audio
                    suffix = '_audio' if os.sep + 'configs_anet_audio' + os.sep in f else ''
                    assert e['txt'] == 'benchmark_eval/derived/activitynet_test_fs%d%s.json' % (
                        e['vision_sample_num'], suffix), f


def test_activitynet_exclusions_nest_and_have_the_audited_sizes():
    def ids(n):
        return {l.strip() for l in open(os.path.join(ROOT, 'benchmark_eval/activitynet_excluded/fs%d.txt' % n))
                if l.strip() and not l.startswith('#')}
    assert len(ids(8)) == 1 and len(ids(32)) == 74 and ids(8) <= ids(32)


def test_activitynet_subsets_builder(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('mas', os.path.join(ROOT, 'scripts/make_activitynet_subsets.py'))
    mas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mas)
    (tmp_path / 'benchmark_eval/activitynet_excluded').mkdir(parents=True)
    (tmp_path / 'benchmark_eval/activitynet_excluded/fs8.txt').write_text('# x\nv_b\n')
    monkeypatch.setattr(mas, 'ROOT', str(tmp_path))
    annos = [{'video_id': 'v_a', 'desc': 'x'}, {'video_id': 'v_b', 'desc': 'y'}]
    assert mas.build(8, annos) == 1
    out = json.load(open(tmp_path / 'benchmark_eval/derived/activitynet_test_fs8.json'))
    assert [a['video_id'] for a in out] == ['v_a']
    with pytest.raises(SystemExit):
        mas.build(8, [{'video_id': 'v_a'}])          # an excluded clip missing from the source


def test_summary_reads_the_authors_itm_dialect(tmp_path):
    """PMRL-style logs: ret_itm_tvas with 'video' = text->video; 'txt' (video->text) is ignored.
    ret_itc_tvas is the ranking their code takes the rerank candidates from: the first stage."""
    import summarize_parity as sp
    d = tmp_path / 'pm' / 'log'
    d.mkdir(parents=True)
    (d / 'log.txt').write_text(
        "==== evaluation--ret%tvas--msrvtt_ret_msrvtt_ret_ret_itc_tvas========\n"
        "{'video_r1': 31.5, 'video_recall': '31.5/56.6/66.5'}\n"
        "==== evaluation--ret%tvas--msrvtt_ret_msrvtt_ret_ret_itm_tvas========\n"
        "{'video_r1': 54.3, 'video_recall': '54.3/73.0/79.5', 'txt_r1': 52.9, 'txt_recall': '52.9/73.2/79.4'}\n")
    assert sp.cell(str(tmp_path / 'pm')) == {'stage1': 31.5, 'itm': 54.3}
