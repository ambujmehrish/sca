"""scripts/count_trained_params.py: one counting rule, and no number when a file cannot be read."""
import json
import os
import subprocess
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCRIPT = os.path.join(ROOT, 'scripts', 'count_trained_params.py')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import count_trained_params as cp  # noqa: E402


def _scalar_dir(tmp_path):
    d = tmp_path / 'ckpt'
    d.mkdir()
    sd = {'module.vision_encoder.blocks.0.attn.qkv.base.weight': torch.zeros(30, 10),      # frozen
          'vision_encoder.blocks.0.attn.qkv.lora_A_q': torch.zeros(8, 10),                  # adapter
          'vision_encoder.blocks.0.attn.qkv.lora_B_q': torch.zeros(10, 8),                  # adapter
          'multimodal_encoder.bert.embeddings.position_ids': torch.arange(5),               # not a parameter
          'multimodal_encoder.bert.x.weight': torch.zeros(7, 7),                            # frozen
          'hidden_trans_vision_multimodal.0.weight': torch.zeros(7, 10),                    # trained head
          'contra_head_t.linear.weight': torch.zeros(4, 7)}                                 # trained head
    torch.save({'contra_head_t.linear.weight': torch.zeros(1)}, d / 'model_step_3.pt')     # not the final step
    torch.save(sd, d / 'model_step_9.pt')
    torch.save({'state': {0: {'exp_avg': torch.zeros(8, 10)}, 1: {'exp_avg': torch.zeros(4, 7)}},
                'param_groups': [{'params': [0, 1, 2]}, {'params': [3]}]}, d / 'optimizer_step_9.pt')
    return d


def test_scalar_follows_the_optimizer_rule_and_reads_the_final_checkpoint(tmp_path):
    row = cp.count_scalar(str(_scalar_dir(tmp_path)))
    assert row['checkpoint'].endswith('model_step_9.pt')
    assert row['adapters'] == 160
    assert row['trained'] == 160 + 70 + 28 and row['frozen'] == 300 + 49
    assert row['all'] == row['trained'] + row['frozen']
    assert row['trained_groups']['vision_encoder adapters'] == 160
    assert 'hidden_trans_vision_multimodal' in row['trained_groups']     # contains no backbone name
    assert row['optimizer']['tensors_registered'] == 4
    assert row['optimizer']['tensors_updated'] == 2 and row['optimizer']['updated'] == 108


def test_a_checkpoint_without_adapters_is_not_counted_as_scalar(tmp_path):
    d = tmp_path / 'ckpt'
    d.mkdir()
    torch.save({'vision_encoder.w': torch.zeros(3, 3), 'contra_head_t.linear.weight': torch.zeros(2)},
               d / 'model_step_1.pt')
    try:
        cp.count_scalar(str(d))
    except ValueError as e:
        assert 'no adapter tensors' in str(e)
    else:
        raise AssertionError('counted a checkpoint that has no adapters')


def test_full_recipe_counts_every_float_tensor_and_missing_files_get_no_number(tmp_path):
    base = tmp_path / 'base.pt'
    torch.save({'model': {'a.weight': torch.zeros(5, 5), 'ids': torch.arange(3)}}, base)
    out = tmp_path / 'out.json'
    r = subprocess.run([sys.executable, SCRIPT, '--scalar', str(_scalar_dir(tmp_path)),
                        '--all', 'gram=%s' % base, '--all', 'barybind=', '--all',
                        'pmrl=%s' % (tmp_path / 'absent.pt'), '--out', str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 1, r.stdout + r.stderr                 # a missing checkpoint is a failure
    rows = json.load(open(out))['rows']
    assert rows['gram']['trained'] == rows['gram']['all'] == 25
    assert rows['scalar']['trained'] == 258
    for k in ('barybind', 'pmrl'):
        assert 'error' in rows[k] and 'trained' not in rows[k]


def test_paths_outside_the_repo_lose_their_prefix():
    assert cp.anon('/leonardo_scratch/large/userexternal/someone/runs/b/c.pt') == '<external>/runs/b/c.pt'
    assert cp.anon(os.path.join(ROOT, 'workdir_pretrain/x/ckpt/m.pt')) == 'workdir_pretrain/x/ckpt/m.pt'
