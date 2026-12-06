"""The reranker fix: what trains, what the negatives are, how batches are built."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from easydict import EasyDict as edict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)

from model.centroid import query_centroid_scores          # noqa: E402
from model.sca import SCA, is_reranker_param              # noqa: E402
from utils import hard_batches as hb                      # noqa: E402


# ---------------------------------------------------------------- what trains
@pytest.mark.parametrize('name', [
    'multimodal_encoder.bert.encoder.layer.0.crossattention.self.query.weight',
    'multimodal_encoder.bert.encoder.layer.11.crossattention.output.LayerNorm.bias',
    'module.multimodal_encoder.bert.encoder.layer.3.crossattention.self.value.base.weight',
    'itm_head.linear1.weight', 'hidden_trans_vision_multimodal.0.weight',
    'hidden_trans_audio_multimodal.1.bias', 'hidden_trans_subtitle_multimodal.0.weight',
    'vision_frame_embedding', 'audio_frame_embedding', 'vision_type_embeddings',
    'audio_type_embeddings', 'subtitle_type_embeddings'])
def test_reranker_only_parameters_train(name):
    assert is_reranker_param(name)


@pytest.mark.parametrize('name', [
    'multimodal_encoder.bert.encoder.layer.0.attention.self.query.weight',     # text encoder
    'multimodal_encoder.bert.encoder.layer.0.intermediate.dense.weight',
    'multimodal_encoder.bert.embeddings.word_embeddings.weight',
    'multimodal_encoder.bert.encoder.layer.0.crossattention.self.query.lora_A',  # adapter
    'vision_encoder.visual.blocks.0.attn.q_proj.weight', 'audio_encoder.encoder.layers.0.fc1.weight',
    'contra_head_t.weight', 'contra_head_v.weight', 'contra_head_a.weight', 'sca_tau'])
def test_everything_stage_one_reads_stays_frozen(name):
    assert not is_reranker_param(name)


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.multimodal_encoder = nn.ModuleDict({'bert': nn.ModuleDict({
            'attention': nn.Linear(4, 4), 'crossattention': nn.Linear(4, 4)})})
        self.itm_head = nn.Linear(4, 2)
        self.hidden_trans_vision_multimodal = nn.Linear(4, 4)
        self.hidden_trans_audio_multimodal = nn.Linear(4, 4)
        self.vision_encoder = nn.Linear(4, 4)
        self.contra_head_t = nn.Linear(4, 4)


def _args(**model):
    return edict(model_cfg=dict(vision_encoder_type='evaclip01_giant', use_lora=True, **model),
                 run_cfg=dict(learning_rate=2e-5, weight_decay=0.01, new_params_name=[], new_lr=0,
                              clip_lr=5e-7, optim='adamw', betas=[0.9, 0.98]))


def test_optimizer_trains_exactly_the_reranker_parameters():
    from utils.build_optimizer import build_optimizer
    m = _Toy()
    opt = build_optimizer(m, _args(sca_rerank_only=True), None)
    train = {k for k, v in m.named_parameters() if v.requires_grad}
    assert train == {k for k, _ in m.named_parameters() if is_reranker_param(k)}
    assert any('.crossattention.' in k for k in train) and not any('vision_encoder' in k for k in train)
    in_opt = {id(p) for g in opt.param_groups for p in g['params']}
    assert in_opt == {id(v) for v in m.parameters() if v.requires_grad}
    assert all(g['lr'] == 2e-5 for g in opt.param_groups if g['params'])


def test_optimizer_refuses_a_drifted_parameter_naming():
    from utils.build_optimizer import build_optimizer
    m = _Toy()
    m.itm_head = None
    m.match_head = nn.Linear(4, 2)          # renamed: nothing would train it
    with pytest.raises(RuntimeError, match='naming has drifted'):
        build_optimizer(m, _args(sca_rerank_only=True), None)


# ---------------------------------------------------------------- the negatives
class _Bert(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.emb = nn.Embedding(50, d)
        self.mix = nn.Linear(d, d)
        self.encoder = nn.Identity()                 # stands for the layer stack, as the model
        self.encoder.gradient_checkpointing = True   # sets it up in reranker-only mode

    def forward(self, input_ids, attention_mask, encoder_hidden_states):
        h = self.emb(input_ids) + self.mix(encoder_hidden_states.float().mean(1, keepdim=True))
        return SimpleNamespace(last_hidden_state=h)


class _Fake(SCA):
    """SCA's reranker-only path with the encoders replaced by fixed tensors."""

    def __init__(self, mods='vas', keys=('va', 'vas')):
        nn.Module.__init__(self)
        self.config = edict(itm_neg_topk=0, itm_num_neg=1)
        self.itm_condition_keys, self.rerank_only = list(keys), True
        self.query_weighting, self.sca_tau_w, self.sca_tau, self.itm_ratio = True, 0.1, 0.07, 1.0
        self.register_buffer('sca_step', torch.zeros((), dtype=torch.long))
        self.multimodal_encoder = nn.ModuleDict({'bert': _Bert()})
        self.itm_head = nn.Sequential(nn.Identity())
        self._head = nn.Linear(8, 2)
        self.itm_head.forward = lambda x: self._head(x.float())
        self.vision_encoder, self.audio_encoder = nn.Dropout(0.5), nn.Dropout(0.5)
        self.mods = mods
        self.seen = []

    def batch_get(self, batch, key):
        return batch[key]

    def _gallery_feats(self, batch):
        return {m: batch['feat_' + m] for m in self.mods}

    def _itm_from_sims(self, batch, sim, simT, key, rank, bs):
        self.seen.append((key, sim.clone(), simT.clone()))
        return SCA._itm_from_sims(self, batch, sim, simT, key, rank, bs)


def _batch(B=6, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    unit = lambda *s: torch.nn.functional.normalize(torch.randn(*s, generator=g), dim=-1)  # noqa: E731
    b = {'feat_t': unit(B, d), 'feat_v': unit(B, d), 'feat_a': unit(B, d), 'feat_s': unit(B, d),
         'raw_subtitles': ['x'] * B, 'raw_captions': ['c'] * B,
         'caption_tokens': SimpleNamespace(input_ids=torch.randint(0, 50, (B, 5), generator=g),
                                           attention_mask=torch.ones(B, 5, dtype=torch.long)),
         'condition_feats_va': torch.randn(B, 3, 8, generator=g),
         'condition_feats_vas': torch.randn(B, 4, 8, generator=g)}
    return edict(b)


def test_negatives_come_from_the_stage1_score_of_each_modality_set():
    """Each evaluated modality set draws its negatives from the pairwise query-weighted score
    over exactly its modalities -- what ranks the candidates at inference."""
    f = _Fake().train()
    b = _batch()
    out = f._forward_rerank_only(b)
    assert set(out) == {'loss_itm'} and out['loss_itm'].requires_grad and torch.isfinite(out['loss_itm'])
    assert [k for k, _, _ in f.seen] == ['va', 'vas']
    z = torch.stack([b.feat_v, b.feat_a, b.feat_s], dim=1)
    pres = torch.ones(6, 3)
    for (key, sim, simT), cols in zip(f.seen, ([0, 1], [0, 1, 2])):
        want = query_centroid_scores(b.feat_t, z[:, cols], pres[:, cols], tau=0.1) / 0.07
        assert torch.allclose(sim, want, atol=1e-5) and torch.allclose(simT, want.T, atol=1e-5)
        assert not sim.requires_grad
    # the two sets rank differently, so one set's negatives cannot stand in for the other's
    assert not torch.allclose(f.seen[0][1], f.seen[1][1])


def test_a_modality_set_the_batch_lacks_is_refused():
    f = _Fake(mods='va').train()
    with pytest.raises(ValueError, match='carries no s'):
        f._forward_rerank_only(_batch())


def test_frozen_encoders_stay_in_eval_mode_while_the_reranker_trains():
    f = _Fake()
    f.train()
    assert f.training and not f.vision_encoder.training and not f.audio_encoder.training
    assert f.multimodal_encoder.training
    f.eval()
    assert not f.training and not f.multimodal_encoder.training


def test_frozen_encoders_are_in_eval_mode_from_the_first_step():
    """Nothing calls train() before step 1, so the forward pass itself must set them."""
    f = _Fake()
    assert f.vision_encoder.training                 # as constructed
    f._forward_rerank_only(_batch())
    assert not f.vision_encoder.training and not f.audio_encoder.training


def test_joint_recipe_loss_is_unchanged_by_the_refactor():
    """_itm_loss (T9's path) still draws from feat_t @ mu and reads itm_condition_key."""
    f = _Fake()
    f.config.itm_condition_key = 'va'
    b = _batch()
    mu = torch.nn.functional.normalize(torch.randn(6, 8, generator=torch.Generator().manual_seed(1)), dim=-1)
    SCA._itm_loss(f, b, b.feat_t, mu, b.feat_t, mu, torch.tensor(0.07), 0, 6)
    key, sim, simT = f.seen[-1]
    assert key == 'va'
    assert torch.allclose(sim, b.feat_t @ mu.T / 0.07) and torch.allclose(simT, mu @ b.feat_t.T / 0.07)


# ---------------------------------------------------------------- the batches
def _nbrs(n=400, k=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for i in range(n):
        cand = [j for j in torch.randperm(n, generator=g).tolist() if j != i][:k]
        out[i] = cand
    return list(range(n)), out


def test_every_clip_is_used_once_per_epoch_and_ranks_partition_each_batch():
    members, nbrs = _nbrs()
    world, bs = 4, 8
    per_rank = [list(hb.NeighbourBatchSampler(members, nbrs, bs, world, r, group=11, seed=3))
                for r in range(world)]
    assert all(len(p) == 400 // 32 for p in per_rank)
    seen = []
    for step in range(len(per_rank[0])):
        glob = [i for r in range(world) for i in per_rank[r][step]]
        assert len(glob) == 32 and len(set(glob)) == 32
        assert all(len(per_rank[r][step]) == bs for r in range(world))
        seen += glob
    assert len(seen) == len(set(seen)) == 384


def test_batches_are_made_of_mined_neighbours():
    """In the first global batch (nothing used yet) every non-seed clip is a mined neighbour
    of a clip in the same batch; a random batch of 32 from 400 would almost never be."""
    members, nbrs = _nbrs()
    s = hb.NeighbourBatchSampler(members, nbrs, 32, 1, 0, group=11, seed=0)
    first = s.global_batches(0)[0]
    linked = sum(any(c in nbrs[o] for o in first) for c in first)
    assert linked >= len(first) - 3          # all but the (three) seeds


def test_epochs_differ_and_are_reproducible_across_ranks():
    members, nbrs = _nbrs()
    a = hb.NeighbourBatchSampler(members, nbrs, 8, 4, 0, group=11, seed=5)
    b = hb.NeighbourBatchSampler(members, nbrs, 8, 4, 0, group=11, seed=5)
    e0, e1 = list(a), list(a)
    assert e0 != e1 and e0 == list(b)


def test_sampler_refuses_what_it_cannot_do():
    members, nbrs = _nbrs(n=20, k=3)
    with pytest.raises(ValueError):
        hb.NeighbourBatchSampler(members, nbrs, 8, 4, 0, group=4)      # 20 clips < one batch of 32
    with pytest.raises(ValueError):
        hb.NeighbourBatchSampler(members, nbrs, 2, 2, 0, group=1)


def test_merge_ranked_interleaves_and_deduplicates():
    assert hb.merge_ranked([[1, 2, 3, 4], [2, 9, 1, 7]], 5) == [1, 2, 9, 3, 4]
    assert hb.merge_ranked([[5, 6]], 2) == [5, 6]


class _DS:
    def __init__(self, ids):
        self.annos = [{'clip_id': i} for i in ids]


def _mined(tmp_path, ids, nb, **extra):
    p = tmp_path / 'n.pt'
    torch.save(dict({'ids': ids, 'neighbours': torch.tensor(nb)}, **extra), p)
    return str(p)


def test_neighbour_file_is_mapped_by_clip_id_not_by_position(tmp_path):
    p = _mined(tmp_path, ['c', 'a', 'b'], [[1, 2], [0, 2], [0, 1]])
    members, nbrs = hb.load_neighbours(p, _DS(['a', 'b', 'c']))
    assert members == [2, 0, 1] and nbrs[2] == [0, 1] and nbrs[0] == [2, 1]


def test_neighbour_file_must_cover_the_dataset(tmp_path):
    p = _mined(tmp_path, ['a', 'b'], [[1], [0]])
    with pytest.raises(RuntimeError, match='covers 2 clips'):
        hb.load_neighbours(p, _DS(['a', 'b', 'c']))
    assert hb.load_neighbours(p, _DS(['a', 'b', 'c']), allow_subset=True)[0] == [0, 1]
    q = _mined(tmp_path, ['a', 'b'], [[1], [0]], excluded=['c'])        # unreadable clip, listed
    assert hb.load_neighbours(q, _DS(['a', 'b', 'c']))[0] == [0, 1]


def test_neighbour_file_from_another_corpus_or_with_self_neighbours_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match='does not have'):
        hb.load_neighbours(_mined(tmp_path, ['a', 'zz'], [[1], [0]]), _DS(['a', 'b']))
    with pytest.raises(RuntimeError, match='own neighbour'):
        hb.load_neighbours(_mined(tmp_path, ['a', 'b'], [[0], [0]]), _DS(['a', 'b']))


def test_phase2_config_differs_from_t9_only_where_the_fix_requires():
    import json
    t9 = json.load(open(os.path.join(ROOT, 'config/sca/ablations/T9_qweight_only.json')))
    p2 = json.load(open(os.path.join(ROOT, 'config/sca/reranker/P2_mined_rerank.json')))
    m = dict(p2['model_cfg'])
    assert m.pop('sca_rerank_only') is True and m.pop('itm_condition_keys') == ['va', 'vas']
    assert m.pop('itm_neg_topk') == 50                      # the depth evaluation reranks
    assert m == t9['model_cfg']
    tr, t9tr = dict(p2['data_cfg']['train'][0]), dict(t9['data_cfg']['train'][0])
    assert tr.pop('hard_batch_group') == 51 and tr.pop('hard_batches') == '${SCA_P2_NEIGHBOURS}'
    assert tr.pop('vision_sample_num') == 8 and t9tr.pop('vision_sample_num') == 2   # the test frame count
    assert tr.pop('epoch') == 1 and t9tr.pop('epoch') == 5
    assert tr == t9tr
    assert p2['data_cfg']['val'] == []                      # no test data during training
    r = p2['run_cfg']
    assert r['learning_rate'] == t9['run_cfg']['learning_rate'] and r['save_final'] and not r['save_best']


# ---- the reranker fix runs on the FIXED model only, in stages (5 Dec 2026)

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

def _rerank_script():
    return open(os.path.join(REPO, 'slurm_scripts', 'rerank_fix.sh')).read()


def test_rerank_fix_starts_from_the_fixed_model_only():
    s = _rerank_script()
    assert 'export T9_ARM="workdir_pretrain/fixed_$(echo "$ARM" | tr \'A-Z\' \'a-z\')"' in s
    # set before parity_common.sh resolves the checkpoint, and nothing later points elsewhere
    assert s.index('export T9_ARM=') < s.index('source "$CODE_DIR/scripts/parity_common.sh"')
    assert s.count('T9_ARM=') == 1
    assert 'audit_lora_weights.py --require-trained' in s
    assert s.index('audit_lora_weights.py --require-trained') < s.index('# ---- 1. smoke')
    # its own directories: the pre-fix test run's are never reused
    for old in ('RUN=workdir_pretrain/p2_mined_rerank', 'SMOKE=workdir_pretrain/p2_smoke', 'workdir/rerank_p2'):
        assert old not in s
    assert 'RUN=workdir_pretrain/fixed_p2_mined_rerank' in s
    # the cells the valid-results file reads for "SCALAR + reranker fix"
    assert 'run_cell "$EVAL/sca_rerank_fs8_$bench"' in s and 'EVAL=workdir/fixed' in s
    sys.path.insert(0, os.path.join(REPO, 'scripts'))
    import build_valid_results as bvr
    row = dict(bvr.TABLES[0][2])['SCALAR + reranker fix']
    assert row == 'fixed/sca_rerank_fs8_%s'


def test_rerank_fix_stages_can_run_as_separate_jobs():
    s = _rerank_script()
    assert 'STAGES="${P2_STAGES:-smoke mine train eval}"' in s          # default: everything, in order
    assert 'smoke|mine|train|eval) ;; *) echo "FATAL: unknown stage' in s
    for st in ('smoke', 'mine', 'train'):
        assert 'if ! has_stage %s; then echo "== [%s] not in this job"' % (st, st) in s
    # a stage whose input is missing stops; it never falls back to something else
    assert '[train] needs the mined neighbours' in s and '[eval] needs the fine-tuned reranker' in s
    train = s[s.index('# ---- 3. fine-tune'):s.index('rc_all=0')]
    assert train.index('[ -f "$NB" ] ||') < train.index('launch "$TLOG"')
    ev = s[s.index('if has_stage eval; then'):]
    assert ev.index('"$RUN/.trained"') < ev.index('run_cell')


def test_rerank_summary_reads_no_prefix_scalar_cell(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, os.path.join(REPO, 'scripts'))
    import summarize_parity as sp
    import summarize_rerank_fix as srf
    src = open(os.path.join(REPO, 'scripts', 'summarize_rerank_fix.py')).read()
    assert "'rerank_swap', 'own_sca_" not in src and 'rerank_p2' not in src
    vals = {'fixed/sca_fs8_%s': (54.9, 44.4), 'fixed/sca_rerank_fs8_%s': (56.0, 44.5),
            'rerank_swap/own_gram_%s': (52.5, 38.7)}
    monkeypatch.setattr(sp, 'ROOT', str(tmp_path))
    for pat in vals:
        for b in sp.BENCHES:
            os.makedirs(os.path.join(str(tmp_path), 'workdir', pat % b))
    monkeypatch.setattr(sp, 'cell', lambda p: next(
        {'itm': v[0], 'stage1': v[1]} for pat, v in vals.items() if pat.split('%s')[0] in p.replace(os.sep, '/')
        and ('rerank_fs8' in p) == ('rerank_fs8' in pat)))
    monkeypatch.setattr(sys, 'argv', ['x', '--out', str(tmp_path / 'o.txt')])
    assert srf.main() == 0
    out = capsys.readouterr().out
    assert 'SCALAR + reranker fix' in out and '+1.1' in out and 'same (44.5)' in out
    result_rows = [l for l in out.splitlines() if l.strip().startswith(('SCALAR', 'GRAM', 'fix - SCALAR'))]
    assert result_rows and all(l.rstrip().endswith('--') for l in result_rows)     # AudioCaps is not a result


def test_rerank_summary_fails_when_stage_one_moved(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(REPO, 'scripts'))
    import summarize_parity as sp
    import summarize_rerank_fix as srf
    monkeypatch.setattr(sp, 'ROOT', str(tmp_path))
    for pat in ('fixed/sca_fs8_%s', 'fixed/sca_rerank_fs8_%s', 'rerank_swap/own_gram_%s'):
        for b in sp.BENCHES:
            os.makedirs(os.path.join(str(tmp_path), 'workdir', pat % b))
    monkeypatch.setattr(sp, 'cell', lambda p: {'itm': 55.0, 'stage1': 43.0 if 'rerank_fs8' in p else 44.4})
    monkeypatch.setattr(sys, 'argv', ['x'])
    assert srf.main() == 1


def test_queued_chain_covers_mining_training_and_eval_in_order():
    import json
    q = os.path.join(REPO, 'ops', 'queue')
    load = lambda n: json.load(open(os.path.join(q, '2026-12-06-rerank-%s.json' % n)))
    shards = [load('mine-s%d' % i) for i in range(4)]
    assert [s['env']['P2_MINE_SHARD'] for s in shards] == ['0/4', '1/4', '2/4', '3/4']
    assert all(s['env']['P2_STAGES'] == 'mine' and 'after' not in s for s in shards)     # parallel
    merge = load('mine-merge')
    assert merge['env'] == {'P2_STAGES': 'mine', 'P2_MINE_MERGE': '4'}
    assert sorted(merge['after']) == sorted(s['id'] for s in shards)
    prev = merge['id']
    for n in range(1, 5):                                  # each segment waits for the one before
        t = load('train-%d' % n)
        assert t['env'] == {'P2_STAGES': 'train', 'P2_SEGMENT_MINUTES': '50'} and t['after'] == [prev]
        prev = t['id']
    ev = load('eval')
    assert ev['env']['P2_STAGES'] == 'eval' and ev['after'] == [prev]
    jobs = shards + [merge, ev] + [load('train-%d' % n) for n in range(1, 5)]
    assert all(j['script'] == 'rerank_fix.sh' and j['account'] == 'IscrC_HYMISS' and 'after_mode' not in j for j in jobs)
    # every job is short enough to start within hours on this cluster
    mins = lambda j: sum(int(x) * m for x, m in zip(j['sbatch']['time'].split(':'), (60, 1, 0)))
    assert all(mins(j) <= 75 for j in jobs)


def test_smoke_measures_the_speeds_the_real_stages_need():
    s = _rerank_script()
    assert "t['steps'] = 60" in s                       # one [SPEED] reading needs 50 steps
    assert "no mining rate or no training speed was measured" in s
    m = open(os.path.join(REPO, 'scripts', 'mine_hard_negatives.py')).read()
    assert "'[MINE] rate: %.2f s per batch of %d clips on each of %d ranks = %.1f clips/s in all'" in m
    # two parallel jobs never write one directory: each stage claims only its own
    assert 'if has_stage smoke; then claim_outdir "$SMOKE"' in s
    assert 'if has_stage mine || has_stage train; then claim_outdir "$RUN"' in s


# ---- memory: the cross-encoder is checkpointed in reranker-only mode (out of memory on 5 Dec)

class _MiniLayer(nn.Module):
    """One encoder layer in the shape that matters: a frozen self part, a trainable cross part
    that reads the condition tokens, dropout in both."""
    def __init__(self, d=16):
        super().__init__()
        self.self_part = nn.Linear(d, d)
        self.cross_q, self.cross_v = nn.Linear(d, d), nn.Linear(d, d)
        self.drop = nn.Dropout(0.3)
        for p in self.self_part.parameters():
            p.requires_grad_(False)

    def forward(self, h, cond):
        h = h + self.drop(torch.tanh(self.self_part(h)))
        att = torch.softmax(self.cross_q(h) @ cond.transpose(1, 2), dim=-1)
        return h + self.drop(att @ self.cross_v(cond))


def _mini_stack_grads(checkpointed):
    from utils.grad_checkpoint import checkpoint as grad_checkpoint
    torch.manual_seed(0)
    layers = nn.ModuleList([_MiniLayer() for _ in range(4)])
    proj = nn.Linear(8, 16)                       # the trainable input projection of the conditions
    h = torch.randn(5, 7, 16)                     # text states: come from frozen modules, no grad
    cond = proj(torch.randn(5, 11, 8))
    torch.manual_seed(1)                          # same dropout stream in both runs
    for layer in layers:
        h = grad_checkpoint(layer, h, cond) if checkpointed else layer(h, cond)
    h.pow(2).mean().backward()
    return {n: p.grad.clone() for n, p in list(layers.named_parameters()) + list(proj.named_parameters())
            if p.requires_grad}


def test_checkpointed_layer_stack_gives_the_same_gradients_dropout_included():
    plain, ckpt = _mini_stack_grads(False), _mini_stack_grads(True)
    assert plain.keys() == ckpt.keys() and len(plain) == 4 * 4 + 2
    for n in plain:
        assert plain[n].abs().sum() > 0, n                       # every trainable tensor is reached
        assert torch.allclose(plain[n], ckpt[n], atol=1e-6), n


def test_reranker_only_mode_switches_checkpointing_on_and_the_joint_recipe_does_not():
    s = open(os.path.join(REPO, 'model', 'sca.py')).read()
    block = s[s.index('if self.rerank_only:\n            if not self.itm_condition_keys'):s.index('elif self.itm_condition_keys:')]
    assert "hasattr(m, 'gradient_checkpointing')" in block and 'm.gradient_checkpointing = True' in block
    assert 'its training would not fit in memory' in block      # no silent fall-back to the unchecked path
    assert s.count('gradient_checkpointing = True') == 1        # only inside the reranker-only branch
    b = open(os.path.join(REPO, 'model', 'text_encoders', 'bert', 'bert.py')).read()
    assert 'self.gradient_checkpointing = False' in b
    assert 'if self.gradient_checkpointing and self.training:' in b
    assert 'layer_outputs = grad_checkpoint(' in b and 'from utils.grad_checkpoint import checkpoint as grad_checkpoint' in b


def test_cross_encoder_is_put_in_training_mode_for_the_itm_pass(tmp_path):
    """from_pretrained leaves BERT in evaluation mode and the loop calls model.train() only after
    a validation pass: without this step a run with no validation trains the reranker with
    dropout off and (the layer stack checkpoints only in training mode) out of memory."""
    pytest.importorskip('transformers')
    import warnings
    warnings.filterwarnings('ignore')
    from model.text_encoders.bert.bert import BertForMaskedLM, BertConfig
    cfg = BertConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                     vocab_size=100, max_position_embeddings=32)
    cfg.add_cross_attention, cfg.is_decoder = True, True
    BertForMaskedLM(cfg).save_pretrained(str(tmp_path))
    bert = BertForMaskedLM.from_pretrained(str(tmp_path), config=cfg)
    assert bert.training is False and bert.bert.encoder.training is False        # the trap

    holder = SimpleNamespace(multimodal_encoder=bert)
    with pytest.raises(RuntimeError, match='gradient checkpointing'):            # flag still off
        SCA._cross_encoder_to_training_mode(holder)
    bert.eval()
    bert.bert.encoder.gradient_checkpointing = True
    SCA._cross_encoder_to_training_mode(holder)
    assert bert.bert.encoder.training and bert.bert.encoder.gradient_checkpointing

    # and with it on, the layer stack really goes through the checkpointed path
    import utils.grad_checkpoint as gcm
    calls, orig = [], gcm._tuc.checkpoint
    gcm._tuc.checkpoint = lambda fn, *a, **k: (calls.append(1), orig(fn, *a, **k))[1]
    try:
        cond = nn.Linear(32, 32)(torch.randn(3, 9, 32))
        out = bert.bert(input_ids=torch.randint(5, 90, (3, 6)), attention_mask=torch.ones(3, 6, dtype=torch.long),
                        encoder_hidden_states=cond).last_hidden_state
        out.sum().backward()
    finally:
        gcm._tuc.checkpoint = orig
    assert len(calls) == 2                                                       # one per layer


def test_reranker_only_forward_switches_the_mode_after_stage_one():
    s = open(os.path.join(REPO, 'model', 'sca.py')).read()
    fwd = s[s.index('    def _forward_rerank_only(self, batch):'):s.index('    def _itm_loss(')]
    assert fwd.index('self.stage1_slots(batch)') < fwd.index('self._cross_encoder_to_training_mode()') \
        < fwd.index('self._itm_from_sims(')
    assert "if self.training:\n            self._cross_encoder_to_training_mode()" in fwd
    sh = _rerank_script()
    assert 'the cross-encoder was not put in training mode' in sh      # the smoke refuses to pass without it


def test_reranker_forward_leaves_the_cross_encoder_in_training_mode_even_if_it_was_loaded_in_eval():
    f = _Fake()
    f.multimodal_encoder.eval()                      # what from_pretrained leaves behind
    f._forward_rerank_only(_batch())
    assert f.multimodal_encoder.training and f.multimodal_encoder['bert'].encoder.training
    f.multimodal_encoder['bert'].encoder.gradient_checkpointing = False
    with pytest.raises(RuntimeError, match='would not fit in memory'):
        f._forward_rerank_only(_batch())


# ---- mining in parallel shards (6 Dec: jobs over ~1 h 15 wait a day, shorter ones start in hours)

def _mine_module():
    import importlib
    cwd = os.getcwd()
    try:
        sys.path.insert(0, os.path.join(REPO, 'scripts'))
        return importlib.import_module('mine_hard_negatives')
    finally:
        os.chdir(cwd)


def _toy_corpus(n=48, d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = ['clip.%d' % i for i in range(n)]
    T = F_normalize(torch.randn(n, d, generator=g))
    Z = F_normalize(torch.randn(n, 3, d, generator=g))
    P = torch.ones(n, 3)
    return ids, T, Z, P


def F_normalize(x):
    return x / x.norm(dim=-1, keepdim=True)


def _neighbour_ids(mh, order, ids, T, Z, P, k=5):
    """Rank with the corpus laid out in `order` (the order the encodings are concatenated in)."""
    o = torch.tensor(order)
    score = lambda t, z, p: t @ F_normalize((z * p.unsqueeze(-1)).sum(1)).T
    rows, _, _ = mh.rank_neighbours(score, T[o], Z[o], P[o], list('vas'), ['va', 'vas'], k, 0, chunk=7)
    return {ids[order[r]]: [ids[order[j]] for j in row] for r, row in enumerate(rows)}


def test_sharded_mining_ranks_exactly_like_one_pass():
    mh = _mine_module()
    ids, T, Z, P = _toy_corpus()
    n, world = len(ids), 4
    one_pass = [i for r in range(world) for i in list(range(n))[0::1][r::world]]
    sharded = [i for sh in range(3) for r in range(world) for i in list(range(n))[sh::3][r::world]]
    assert sorted(one_pass) == sorted(sharded) == list(range(n)) and one_pass != sharded
    a, b = _neighbour_ids(mh, one_pass, ids, T, Z, P), _neighbour_ids(mh, sharded, ids, T, Z, P)
    assert a == b
    assert all(c not in nb and len(set(nb)) == 5 for c, nb in a.items())      # never its own neighbour


def test_parse_shard():
    mh = _mine_module()
    assert mh.parse_shard('0/4') == (0, 4) and mh.parse_shard('3/4') == (3, 4)
    for bad in ('4/4', '-1/4', 'x', '1', '1/0'):
        with pytest.raises(SystemExit):
            mh.parse_shard(bad)


def _write_shards(mh, out, n_shards=2, world=2, n=20, drop=None, **override):
    import json
    for sh in range(n_shards):
        if sh == drop:
            continue
        for r in range(world):
            idx = list(range(n))[sh::n_shards][r::world]
            torch.save({'ids': ['c%d' % i for i in idx], 'T': torch.zeros(len(idx), 4), 'Z': torch.zeros(len(idx), 3, 4),
                        'P': torch.ones(len(idx), 3), 'mods': list('vas'), 'bad': []}, mh.enc_path(out, sh, n_shards, r))
        meta = {'corpus': n, 'world': world, 'mods': list('vas'), 'limit': 0, 'checkpoint': 'ckpt.pt', 'frames': 8}
        meta.update({k: v[sh] if isinstance(v, list) else v for k, v in override.items()})
        json.dump(meta, open(mh.done_path(out, sh, n_shards), 'w'))


def test_merge_refuses_incomplete_or_mismatched_shards(tmp_path):
    mh = _mine_module()
    out = str(tmp_path / 'neighbours.pt')
    _write_shards(mh, out)
    parts, meta = mh.load_encodings(out, 2)
    assert sum(len(p['ids']) for p in parts) == 20 and meta['frames'] == 8
    _write_shards(mh, str(tmp_path / 'a.pt'), drop=1)
    with pytest.raises(RuntimeError, match='has not finished'):
        mh.load_encodings(str(tmp_path / 'a.pt'), 2)
    _write_shards(mh, str(tmp_path / 'b.pt'), checkpoint=['ckpt.pt', 'other.pt'])
    with pytest.raises(RuntimeError, match='disagree on checkpoint'):
        mh.load_encodings(str(tmp_path / 'b.pt'), 2)
    _write_shards(mh, str(tmp_path / 'c.pt'), corpus=21)
    with pytest.raises(RuntimeError, match='the corpus has 21'):
        mh.load_encodings(str(tmp_path / 'c.pt'), 2)


def test_launcher_shard_and_merge_modes():
    s = _rerank_script()
    assert 'MINE_OUT="$NB" MINE_SHARD="$MINE_SHARD_SPEC"' in s and 'MINE_MERGE="${MINE_MERGE_N:-0}"' in s
    # parallel shard jobs each claim their own directory, not the run directory
    assert 'claim_outdir "$RUN/shard_$SHARD_TAG"' in s
    assert 'P2_MINE_SHARD goes with P2_STAGES=mine alone' in s
    assert '[ -f "$DONE" ] || { echo "== [mine shard $MINE_SHARD_SPEC] FAILED: no completion marker"' in s
