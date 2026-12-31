"""List-wise reranker retraining: the weight check, the held-out gate, the job script, the queue rule."""
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip('torch')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, ROOT)
import check_rerank_list_ckpt as ck  # noqa: E402
import summarize_rerank_list as sl  # noqa: E402

XA = 'multimodal_encoder.bert.encoder.layer.0.crossattention.self.query.'


def _state():
    g = torch.Generator().manual_seed(0)
    return {'itm_head.0.weight': torch.randn(4, 4, generator=g), XA + 'lora_A': torch.randn(2, 4, generator=g),
            XA + 'lora_B': torch.randn(4, 2, generator=g), XA + 'base.weight': torch.randn(4, 4, generator=g),
            'vision_encoder.blocks.0.attn.qkv.lora_B': torch.randn(4, 2, generator=g),
            'contra_head_t.weight': torch.randn(4, 4, generator=g), 'sca_step': torch.tensor(5)}


def test_weight_check_accepts_only_changes_in_the_head_and_the_cross_attention_adapters():
    base = _state()
    new = {k: v.clone() for k, v in base.items()}
    for k in ('itm_head.0.weight', XA + 'lora_A', XA + 'lora_B'):
        new[k] = new[k] + 0.1
    new['sca_step'] = torch.tensor(1080)                       # a counter, not a weight
    lines, rc = ck.render(base, new)
    assert rc == 0 and 'OK: every first-stage weight is bit-identical' in lines[-1]
    assert any('total' in l and '3 tensors' in l and '32 parameters' in l for l in lines)

    moved = dict(new)
    moved['contra_head_t.weight'] = new['contra_head_t.weight'] + 1e-6      # a first-stage weight
    lines, rc = ck.render(base, moved)
    assert rc == 1 and 'contra_head_t.weight' in '\n'.join(lines)
    moved = dict(new)
    moved[XA + 'base.weight'] = new[XA + 'base.weight'] + 1e-6              # frozen weight under an adapter
    assert ck.render(base, moved)[1] == 1

    only_head = {k: v.clone() for k, v in base.items()}
    only_head['itm_head.0.weight'] += 0.1
    assert ck.render(base, only_head)[1] == 1                               # the adapters did not train
    assert ck.render(base, {k: v.clone() for k, v in base.items()})[1] == 1 # nothing trained
    gone = dict(new)
    gone.pop('contra_head_t.weight')
    assert ck.render(base, gone)[1] == 1


def _report(path, vis_va, vis_vas, cap_vas, s1=33.6, heldout=True, n=1000):
    rows = [('caption', 'va', 7.2, 29.4), ('caption', 'vas', 87.0, cap_vas),
            ('vision caption', 'va', s1, vis_va), ('vision caption', 'vas', s1, vis_vas),
            ('audio caption', 'va', 14.4, 14.4), ('audio caption', 'vas', 13.6, 13.2)]
    lines = ['Reranker premise test on TRAINING clips (no test data, nothing trained).',
             '%d clips sampled (seed 0)%s, each with its 50 mined look-alikes: 51 candidates, 8 frames.'
             % (n, ' from the 15 per mille held out of reranker training' if heldout else ''), '']
    lines += ['%-15s %-4s %7d | %14.1f %14.1f | %12.1f %12.1f %12.1f | %10.3f %12.3f'
              % (q, v, n, a, b, min(b + 20, 100), 5.0, 3.0, 0.9, 0.8) for q, v, a, b in rows]
    open(path, 'w').write('\n'.join(lines) + '\n')
    return str(path)


def test_gate_passes_only_on_a_real_rise_without_losing_the_solved_case(tmp_path):
    before = _report(tmp_path / 'b.txt', 47.8, 45.2, 97.0)
    ok = _report(tmp_path / 'a1.txt', 52.0, 49.0, 96.0)             # +4.0 mean, -1.0
    lines, rc = sl.gate(before, ok)
    assert rc == 0 and 'GATE PASSED' in lines[-1] and '+4.0 points' in '\n'.join(lines)
    assert sl.gate(before, _report(tmp_path / 'a2.txt', 48.8, 46.2, 97.0))[1] == 1      # +1.0: not enough
    assert sl.gate(before, _report(tmp_path / 'a3.txt', 55.0, 52.0, 93.0))[1] == 1      # lost the solved case
    lines, rc = sl.gate(before, _report(tmp_path / 'a4.txt', 55.0, 52.0, 97.0, s1=40.0))
    assert rc == 1 and 'GATE NOT DECIDED' in '\n'.join(lines)                            # not the same first stage
    lines, rc = sl.gate(before, _report(tmp_path / 'a5.txt', 55.0, 52.0, 97.0, n=500))
    assert rc == 1 and 'not on the same sample' in '\n'.join(lines)
    nb = _report(tmp_path / 'b6.txt', 47.8, 45.2, 97.0, heldout=False)
    na = _report(tmp_path / 'a6.txt', 55.0, 52.0, 97.0, heldout=False)
    lines, rc = sl.gate(nb, na)
    assert rc == 1 and 'not on held-out clips' in '\n'.join(lines)


def test_gate_reads_the_real_premise_report():
    rows, sample = sl.read_premise(os.path.join(ROOT, 'experiments/results/harvest/rerank_premise.txt'))
    assert rows[('vision caption', 'va')] == {'n': 500, 's1': 33.6, 'rr': 47.8, 'rr5': 75.0}
    assert rows[('caption', 'vas')]['rr'] == 97.0 and len(rows) == 6 and sample.startswith('500 clips sampled')


def test_job_script_stops_at_the_gate_and_never_reads_a_benchmark_before_it():
    sh = open(os.path.join(ROOT, 'slurm_scripts/rerank_list.sh')).read()
    assert subprocess.run(['bash', '-n', os.path.join(ROOT, 'slurm_scripts/rerank_list.sh')]).returncode == 0
    order = [sh.index(m) for m in ('# ---- 1. smoke', '# ---- 2. held-out clips, before', '# ---- 3. train',
                                   '# ---- 4. held-out clips, after', '# ---- 5. the gate', 'run_cell "$EVAL/sca_rerank_list_fs8_$bench"')]
    assert order == sorted(order)
    gate = sh[sh.index('# ---- 5. the gate'):sh.index('rc_all=0')]
    assert 'if has_stage gate || has_stage eval' in gate and 'NOT PASSED' in gate and 'exit 0' in gate
    assert sh.count('run_cell') == 1                                   # benchmarks only after the gate
    assert 'check_rerank_list_ckpt.py "$BASE_CKPT"' in sh and 'PREMISE_HELDOUT="$HELD_PER_MILLE"' in sh
    assert '--gres=gpu:4' in sh and 'the recipe is defined on 4 GPUs' in sh
    assert 'config/sca/reranker/P3_listwise.json' in sh and 'T9_ARM="workdir_pretrain/fixed_' in sh


def test_queue_accepts_the_retraining_on_rhyme_only():
    import pathlib
    import ops_queue as q
    req = {'id': '2026-12-31-x', 'what': 'list-wise reranker retraining', 'script': 'rerank_list.sh',
           'account': 'IscrC_RHYME_0', 'sbatch': {'time': '03:00:00'}, 'collect': True}
    assert q.validate(req, req['id'], pathlib.Path(ROOT), set()) == []
    assert q.validate(dict(req, account='IscrC_HYMISS'), req['id'], pathlib.Path(ROOT), set())
    assert q.validate(dict(req, sbatch={'time': '05:00:00'}), req['id'], pathlib.Path(ROOT), set())


def test_weight_check_follows_the_loaders_frame_resampling_and_nothing_else():
    """The reported run stores 2 frame positions; training at 8 frames loads them repeated
    (nearest). That is not a changed weight -- but a different value in any position is."""
    base = _state()
    g = torch.Generator().manual_seed(1)
    base['vision_frame_embedding'] = torch.randn(1, 2, 4, generator=g)
    new = {k: v.clone() for k, v in base.items()}
    for k in ('itm_head.0.weight', XA + 'lora_A', XA + 'lora_B'):
        new[k] = new[k] + 0.1
    e = base['vision_frame_embedding']
    new['vision_frame_embedding'] = torch.cat([e[:, :1].repeat(1, 4, 1), e[:, 1:].repeat(1, 4, 1)], dim=1)
    lines, rc = ck.render(base, new)
    assert rc == 0 and any('2 frame positions at the start, 8 here' in l for l in lines)
    # the same rule the model applies at load
    import torch.nn.functional as F
    assert torch.equal(new['vision_frame_embedding'],
                       F.interpolate(e.permute(0, 2, 1), 8, mode='nearest').permute(0, 2, 1))
    moved = dict(new)
    moved['vision_frame_embedding'] = new['vision_frame_embedding'].clone()
    moved['vision_frame_embedding'][0, 5, 0] += 1e-4
    lines, rc = ck.render(base, moved)
    assert rc == 1 and 'vision_frame_embedding' in '\n'.join(lines)
    # any other reshaped tensor is still refused
    other = dict(new)
    other['contra_head_t.weight'] = torch.zeros(4, 8)
    assert ck.render(base, other)[1] == 1
