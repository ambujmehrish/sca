"""model/rerank_list.py: the model-free parts of list-wise reranker training, and its wiring."""
import json
import os
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from model import rerank_list as RL  # noqa: E402


def test_heldout_depends_on_the_id_alone_and_is_about_the_asked_share():
    ids = ['clip%d.%d' % (i, i % 7) for i in range(20000)]
    held = [i for i in ids if RL.is_heldout(i, 15)]
    assert 0.010 < len(held) / len(ids) < 0.020
    assert held == [i for i in ids if RL.is_heldout(i, 15)]
    assert not any(RL.is_heldout(i, 0) for i in ids[:500])
    with pytest.raises(ValueError):
        RL.is_heldout('x', 1000)


def test_the_draw_is_the_same_on_every_gpu_and_follows_the_shares():
    mix = RL.check_mix({'vision': 0.5, 'caption': 0.3, 'audio': 0.2})
    draws = [RL.draw(s, 0, mix, ['va', 'vas']) for s in range(4000)]
    assert draws == [RL.draw(s, 0, mix, ['va', 'vas']) for s in range(4000)]
    share = lambda t: sum(1 for d in draws if d[0] == t) / 4000.0        # noqa: E731
    assert abs(share('vision') - 0.5) < 0.03 and abs(share('caption') - 0.3) < 0.03
    assert abs(sum(1 for d in draws if d[1] == 'vas') / 4000.0 - 0.5) < 0.03
    assert draws != [RL.draw(s, 1, mix, ['va', 'vas']) for s in range(4000)]
    for bad in ({}, {'vision': 0.5}, {'vision': 0.5, 'title': 0.5}, {'vision': 1.2, 'audio': -0.2}):
        with pytest.raises(ValueError):
            RL.check_mix(bad)


def test_candidates_are_the_first_stage_top_k_without_ambiguous_or_own_clips():
    # 3 local queries, pool of 6; local clip b sits at pool index 2 + b
    own = torch.tensor([2, 3, 4])
    sim = torch.tensor([[0.9, 0.1, 0.5, 0.8, 0.2, 0.3],
                        [0.1, 0.9, 0.2, 0.5, 0.8, 0.7],
                        [0.3, 0.2, 0.1, 0.9, 0.5, 0.8]])
    amb = torch.zeros(3, 6, dtype=torch.bool)
    amb[0, 0] = True                                   # the best-scoring clip fits query 0's text too
    rows, cand, valid = RL.build_lists(sim, amb, own, torch.tensor([True, False, True]), 8, 2)
    assert rows.tolist() == [0, 2]                     # query 1 is held out
    assert cand.tolist() == [[2, 3, 5], [4, 3, 5]]     # own first, then top-2 by first stage
    assert valid.all()
    # everything ambiguous for query 0 -> it is dropped; a partly usable list is masked
    amb[0] = True
    amb[2, [0, 1, 2, 5]] = True
    rows, cand, valid = RL.build_lists(sim, amb, own, torch.tensor([True, False, True]), 8, 2)
    assert rows.tolist() == [2] and cand[0, :2].tolist() == [4, 3] and valid.tolist() == [[True, True, False]]
    with pytest.raises(ValueError):
        RL.build_lists(sim, amb, own, torch.ones(3, dtype=torch.bool), 8, 6)
    g = torch.Generator().manual_seed(0)
    rows, _, _ = RL.build_lists(sim, torch.zeros(3, 6, dtype=torch.bool), own, torch.ones(3, dtype=torch.bool), 2, 2, g)
    assert rows.numel() == 2


def test_ambiguous_texts_are_the_closest_share_of_pairs_never_the_own_clip():
    g = torch.Generator().manual_seed(0)
    t = torch.nn.functional.normalize(torch.randn(8, 16, generator=g), dim=1)
    t[5] = t[1]                                        # clip 5 has the same text as clip 1
    own = torch.arange(4)
    mask, thr = RL.ambiguous_mask(t[:4] @ t.T, own, 0.9)
    assert mask[1, 5] and not mask[torch.arange(4), own].any()
    assert 0.08 < mask.float().mean().item() < 0.16    # about the top tenth of 28 pairs
    assert thr < 1.0
    with pytest.raises(ValueError):
        RL.ambiguous_mask(t[:4] @ t.T, own, 0.2)


def test_losses_ignore_masked_entries_and_reward_the_own_clip_first():
    valid = torch.tensor([[True, True, True], [True, True, False]])
    good = torch.tensor([[0., 4.], [3., 0.], [3., 0.], [0., 4.], [3., 0.], [-9., 9.]])
    bad = torch.tensor([[3., 0.], [0., 4.], [3., 0.], [3., 0.], [0., 4.], [-9., 9.]])
    lg, pg, tg = RL.list_losses(good, valid)
    lb, pb, tb = RL.list_losses(bad, valid)
    assert tg.item() == 1.0 and tb.item() == 0.0 and lg < 0.01 < lb and pg < 0.1 < pb
    # the masked entry carries a huge match logit and changes nothing
    other = good.clone()
    other[5] = torch.tensor([0., 0.])
    l2, p2, _ = RL.list_losses(other, valid)
    assert torch.allclose(lg, l2) and torch.allclose(pg, p2)
    x = good.clone().requires_grad_()
    sum(RL.list_losses(x, valid)[:2]).backward()
    assert x.grad[5].abs().sum().item() == 0.0 and x.grad[:5].abs().sum().item() > 0


def test_only_the_itm_head_and_the_cross_attention_adapters_train():
    yes = ['itm_head.0.weight', 'module.itm_head.2.bias',
           'multimodal_encoder.bert.encoder.layer.3.crossattention.self.query.lora_A',
           'multimodal_encoder.bert.encoder.layer.3.crossattention.self.value.lora_B']
    no = ['multimodal_encoder.bert.encoder.layer.3.crossattention.self.query.base.weight',
          'multimodal_encoder.bert.encoder.layer.3.attention.self.query.lora_A',
          'vision_encoder.blocks.0.attn.qkv.lora_B', 'hidden_trans_vision_multimodal.0.weight',
          'contra_head_t.weight', 'vision_frame_embedding']
    assert all(RL.is_listwise_param(n) for n in yes) and not any(RL.is_listwise_param(n) for n in no)


def test_the_config_and_the_wiring():
    c = json.load(open(os.path.join(ROOT, 'config/sca/reranker/P3_listwise.json')))
    p2 = json.load(open(os.path.join(ROOT, 'config/sca/reranker/P2_mined_rerank.json')))
    m = c['model_cfg']
    assert m['sca_rerank_only'] and m['rerank_listwise'] and m['itm_condition_keys'] == ['va', 'vas']
    assert RL.check_mix(m['rerank_query_mix'])
    assert m['rerank_list_queries'] * (1 + m['rerank_list_k']) == 192      # the pairs per GPU the 5 Dec run fitted
    assert c['run_cfg']['checkpoint'] == '${SCA_P2_INIT}' and c['run_cfg']['lora_lr'] == c['run_cfg']['learning_rate']
    assert c['data_cfg'] == p2['data_cfg']                                 # same clips, frames and batches
    for k in ('use_lora', 'lora_r_vision', 'lora_r_audio', 'lora_r_text', 'lora_alpha', 'sca_query_weighting', 'sca_tau_w'):
        assert m[k] == p2['model_cfg'][k]                                  # the same model
    sca = open(os.path.join(ROOT, 'model/sca.py')).read()
    assert 'return self._forward_rerank_list(batch)' in sca
    assert "self.stage1_scores(feat_q, z_all[:, cols], pres_all[:, cols])" in sca    # first-stage candidates
    opt = open(os.path.join(ROOT, 'utils/build_optimizer.py')).read()
    assert 'is_listwise_param as is_reranker_param' in opt and "exactly %s must train" in opt
    pipe = open(os.path.join(ROOT, 'utils/pipeline.py')).read()
    assert "require = ('crossattention', 'itm_head')" in pipe


class _Tok:
    def __init__(self, ids, att):
        self.input_ids, self.attention_mask = ids, att


class _FakeModel:
    """Stands in for SCA: only what _forward_rerank_list touches, with known scores."""
    training = True
    itm_ratio = 0.1
    list_seed, list_queries, list_k, list_amb_q, list_holdout = 0, 4, 3, 0.9, 15
    itm_condition_keys = ['va', 'vas']

    def __init__(self, B=10, d=8):
        g = torch.Generator().manual_seed(0)
        self.list_mix = RL.check_mix({'vision': 0.5, 'caption': 0.3, 'audio': 0.2})
        self.sca_step = torch.zeros((), dtype=torch.long)
        self.z = torch.nn.functional.normalize(torch.randn(B, 3, d, generator=g), dim=-1)
        self.t = torch.nn.functional.normalize(torch.randn(B, d, generator=g), dim=-1)
        self.cond = torch.randn(B, 5, d, generator=g)
        self.w = torch.nn.Parameter(torch.randn(d, 2, generator=g))
        self.calls = {}
        self.vision_encoder = self.audio_encoder = self
        self.multimodal_encoder = self

    def eval(self):
        return self

    def stage1_slots(self, batch):
        return self.t, self.z, torch.ones(self.z.shape[:2]), ['v', 'a', 's']

    def _query_text_feats(self, batch, key):
        self.calls['feat'] = key
        return self.t

    def stage1_scores(self, t, z, p):
        self.calls['cols'] = z.shape[1]
        return t @ torch.nn.functional.normalize(z.sum(dim=1), dim=-1).T

    def _cross_encoder_to_training_mode(self):
        self.calls['train_mode'] = True

    def batch_get(self, batch, key):
        self.calls.setdefault('get', []).append(key)
        if key.startswith('condition_feats_'):
            return self.cond
        B = self.t.shape[0]
        return _Tok(torch.arange(B).unsqueeze(1).repeat(1, 6), torch.ones(B, 6, dtype=torch.long))

    def bert(self, input_ids, attention_mask, encoder_hidden_states):
        self.calls['pairs'] = (input_ids.clone(), encoder_hidden_states.clone())
        out = type('O', (), {})()
        out.last_hidden_state = encoder_hidden_states[:, :1].float()
        return out

    def itm_head(self, x):
        return x.float() @ self.w


def test_one_list_wise_step_scores_each_query_against_its_own_candidate_list():
    from easydict import EasyDict as edict
    from model.sca import SCA
    m = _FakeModel()
    ids = ['clip%d.0' % i for i in range(10)]
    held = [RL.is_heldout(i, 15) for i in ids]
    batch = edict({'ids': ids, 'raw_captions': ids, 'vision_captions': ids, 'audio_captions': ids})
    out = SCA._forward_rerank_list(m, batch)
    assert set(out) == {'loss_list', 'loss_itm'} and all(torch.isfinite(v) for v in out.values())
    qtype, view = RL.draw(0, 0, m.list_mix, m.itm_condition_keys)
    assert m.calls['feat'] == RL.QUERY_KEYS[qtype][0] and m.calls['cols'] == len(view)
    assert 'condition_feats_%s' % view in m.calls['get'] and RL.QUERY_KEYS[qtype][1] in m.calls['get']
    assert m.calls['train_mode'] and int(m.sca_step) == 1
    tok, cond = m.calls['pairs']
    assert tok.shape[0] == cond.shape[0] and tok.shape[0] % (1 + m.list_k) == 0
    lists = tok[:, 0].view(-1, 1 + m.list_k)
    assert (lists == lists[:, :1]).all()                       # one query text per list
    assert not any(held[i] for i in lists[:, 0].tolist())      # held-out clips are never queries
    # column 0 of every list is the query's own clip
    own = cond.view(-1, 1 + m.list_k, 5, 8)[:, 0]
    assert torch.equal(own, m.cond[lists[:, 0]])
    (out['loss_list'] + out['loss_itm']).backward()
    assert m.w.grad.abs().sum().item() > 0

    batch_no_audio = edict({'ids': ids, 'raw_captions': ids, 'vision_captions': ids})
    m2 = _FakeModel()
    step = next(s for s in range(200) if RL.draw(s, 0, m2.list_mix, m2.itm_condition_keys)[0] == 'audio')
    m2.sca_step += step
    with pytest.raises(ValueError, match='audio'):
        SCA._forward_rerank_list(m2, batch_no_audio)
