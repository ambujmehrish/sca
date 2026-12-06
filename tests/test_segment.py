"""Training in short resumable segments (utils/segment.py).

The end-to-end test drives the real training loop (utils/pipeline.train) on a small deterministic
model: ten steps in one go, and the same ten steps as three segments with a save and a resume
between them, must end in the same weights.
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from easydict import EasyDict as edict

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO)
from utils import hard_batches as hb          # noqa: E402
from utils import segment                     # noqa: E402


# ---------------------------------------------------------------- the sampler resumes mid-epoch
def _sampler(skip=0, rank=0, world=2):
    members = list(range(64))
    nbrs = {m: [(m + d) % 64 for d in range(1, 9)] for m in members}
    return hb.NeighbourBatchSampler(members, nbrs, 4, world, rank, group=5, seed=3, skip=skip)


def test_a_resumed_sampler_continues_with_the_next_batch_of_the_same_epoch():
    full = list(_sampler())
    assert len(full) == 8
    for k in (0, 1, 5, 7):
        assert list(_sampler(skip=k)) == full[k:]
    # both ranks skip the same global batches
    assert list(_sampler(skip=3, rank=1)) == list(_sampler(rank=1))[3:]


def test_skip_past_an_epoch_lands_in_the_next_one():
    s = _sampler()
    first, second = list(s), list(s)              # epoch 0, then epoch 1 (a different shuffle)
    assert first != second
    r = _sampler(skip=8 + 2)
    assert list(r) == second[2:]


def test_latest_optimizer_step(tmp_path):
    assert segment.latest_optimizer_step(str(tmp_path / 'none')) is None
    assert segment.latest_optimizer_step(str(tmp_path)) is None
    for n in (40, 360, 7):
        (tmp_path / ('optimizer_step_%d.pt' % n)).write_bytes(b'')
    (tmp_path / 'model_step_999.pt').write_bytes(b'')
    assert segment.latest_optimizer_step(str(tmp_path)) == 360


def test_minutes_from_env(monkeypatch):
    monkeypatch.delenv('SCA_SEGMENT_MINUTES', raising=False)
    assert segment.minutes_from_env() == 0.0
    monkeypatch.setenv('SCA_SEGMENT_MINUTES', '50')
    assert segment.minutes_from_env() == 50.0
    for bad in ('0', '-5', 'soon'):
        monkeypatch.setenv('SCA_SEGMENT_MINUTES', bad)
        with pytest.raises(ValueError):
            segment.minutes_from_env()


# ---------------------------------------------------------------- restore refuses a wrong state
class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.frozen = nn.Linear(6, 6)
        self.head = nn.Linear(6, 3)
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.config = edict(evaluation_type='none')

    def forward(self, batch, task=None, compute_loss=True):
        return {'loss': (self.head(torch.tanh(self.frozen(batch['x']))) - batch['y']).pow(2).mean()}


def _saver(ckpt):
    from utils.save import ModelSaver
    os.makedirs(ckpt, exist_ok=True)
    return ModelSaver(ckpt, remove_before_ckpt=True)


def test_restore_checks_step_scaler_and_weights(tmp_path):
    from torch.cuda.amp import GradScaler
    ckpt = str(tmp_path / 'ckpt')
    net, scaler = _Net(), GradScaler()
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    seg = segment.Segment(ckpt, 1.0)
    with pytest.raises(RuntimeError, match='did not end cleanly'):
        os.makedirs(ckpt, exist_ok=True)
        segment.restore(ckpt, net, scaler, 4)
    seg.save(net, opt, scaler, 4, 10, _saver(ckpt))
    assert sorted(os.listdir(ckpt)) == ['model_step_4.pt', 'optimizer_step_4.pt', 'scaler_step_4.pt', 'segment.json']
    assert segment.restore(ckpt, net, scaler, 4)['global_step'] == 4
    with pytest.raises(RuntimeError, match='not from the same segment'):
        segment.restore(ckpt, net, scaler, 5)
    with torch.no_grad():                               # weights that were not restored
        net.head.weight.add_(0.01)
    with pytest.raises(RuntimeError, match='do not match the saved segment'):
        segment.restore(ckpt, net, scaler, 4)
    with torch.no_grad():                               # a change in a FROZEN weight is not this check's business
        net.head.weight.sub_(0.01)
    os.remove(os.path.join(ckpt, 'scaler_step_4.pt'))
    with pytest.raises(RuntimeError, match='gradient scaler'):
        segment.restore(ckpt, net, scaler, 4)


# ---------------------------------------------------------------- end to end through the real loop
class _Loader:
    """What the loop iterates: (name, batch) pairs from a fixed list, starting at `skip`."""
    ndata = 1

    def __init__(self, batches, skip=0):
        self.batches, self.skip = batches, skip

    def __iter__(self):
        for b in self.batches[self.skip:]:
            yield 'ret%tv--toy', b


def _run(tmp_path, monkeypatch, name, stops=(), total=10):
    """Train `total` steps into tmp_path/name; stop (segment) after each cumulative step in `stops`."""
    import utils.pipeline as pl
    fake = SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda: 1, is_initialized=lambda: False,
                           all_reduce=lambda *a, **k: None)
    monkeypatch.setattr(pl, 'dist', fake)
    monkeypatch.setattr(segment, 'dist', fake)
    monkeypatch.setattr(pl.wandb, 'log', lambda *a, **k: None)
    monkeypatch.setitem(pl.evaluation_registry, 'none', lambda *a, **k: {})
    import model.lora as lora
    monkeypatch.setattr(lora, 'check_adapter_gradients', lambda *a, **k: None)
    monkeypatch.setattr(lora, 'check_trainable_gradients', lambda *a, **k: None)

    out = str(tmp_path / name)
    ckpt = os.path.join(out, 'ckpt')
    os.makedirs(ckpt, exist_ok=True)
    g = torch.Generator().manual_seed(7)
    batches = [{'x': torch.randn(8, 6, generator=g), 'y': torch.randn(8, 3, generator=g)} for _ in range(total)]
    run_cfg = edict(output_dir=out, num_train_steps=total, remove_before_ckpt=True, fp16=True, use_ddp=True,
                    valid_steps=0, warmup_ratio=0.2, scheduler='warmup_linear', save_final=True)
    args = edict(run_cfg=run_cfg, data_cfg=edict(train=[edict(name='toy')]))

    if stops:
        monkeypatch.setenv('SCA_SEGMENT_MINUTES', '1')
    else:
        monkeypatch.delenv('SCA_SEGMENT_MINUTES', raising=False)
    start, segments = 0, 0
    while True:
        net = _Net()
        opt = torch.optim.Adam([{'params': [p for p in net.parameters() if p.requires_grad], 'lr': 1e-2}])
        for grp in opt.param_groups:
            grp['init_lr'] = grp['lr']
        if start:                                            # what --resume does
            net.load_state_dict(torch.load(os.path.join(ckpt, 'model_step_%d.pt' % start)))
            opt.load_state_dict(torch.load(os.path.join(ckpt, 'optimizer_step_%d.pt' % start)))
            assert segment.latest_optimizer_step(ckpt) == start
        stop_at = next((s for s in stops if s > start), None)
        counter = {'n': start}

        def time_is_up(self, counter=counter, stop_at=stop_at):
            counter['n'] += 1
            return stop_at is not None and counter['n'] >= stop_at
        monkeypatch.setattr(segment.Segment, 'time_is_up', time_is_up)
        pl.train(net, opt, _Loader(batches, skip=start), {}, args, start_step=start)
        segments += 1
        if os.path.isfile(os.path.join(ckpt, 'model_step_%d.pt' % total)):
            return torch.load(os.path.join(ckpt, 'model_step_%d.pt' % total)), segments, sorted(os.listdir(ckpt))
        start = json.load(open(segment.state_path(ckpt)))['global_step']
        assert segments < 20


def test_three_segments_end_in_the_same_weights_as_one_run(tmp_path, monkeypatch):
    straight, n1, _ = _run(tmp_path, monkeypatch, 'straight')
    segmented, n3, files = _run(tmp_path, monkeypatch, 'segmented', stops=(3, 7))
    assert n1 == 1 and n3 == 3
    assert straight.keys() == segmented.keys()
    for k in straight:
        assert torch.equal(straight[k], segmented[k]), k
    assert 'model_step_10.pt' in files and 'optimizer_step_10.pt' in files      # the final save, as in one run


def test_a_segment_stop_writes_no_final_checkpoint(tmp_path, monkeypatch):
    import utils.pipeline as pl
    src = open(os.path.join(REPO, 'utils', 'pipeline.py')).read()
    tail = src[src.index('        if seg is not None and seg.time_is_up():'):src.index("    if getattr(run_cfg, 'save_final', False):")]
    assert 'segment_stopped = True' in tail and 'if segment_stopped:\n        return' in tail
    # the stop is tested only after the end-of-training test, so the last step is never cut off
    loop = src[:src.index('        if seg is not None and seg.time_is_up():')]
    assert loop.rstrip().endswith('if global_step >= run_cfg.num_train_steps:\n            break')


def test_launcher_resumes_only_from_a_saved_segment_and_marks_the_end():
    s = open(os.path.join(REPO, 'slurm_scripts', 'rerank_fix.sh')).read()
    t = s[s.index('SEG_MIN="${P2_SEGMENT_MINUTES:-}"'):s.index('rc_all=0')]
    assert '[ -n "$SEG_MIN" ] && [ -f "$RUN/ckpt/segment.json" ] && ls "$RUN"/ckpt/optimizer_step_*.pt' in t
    assert t.index('RESUME="--resume"') < t.index('rm -f "$RUN"/ckpt/*.pt "$RUN"/ckpt/segment.json')   # never both
    assert 'SCA_SEGMENT_MINUTES="$SEG_MIN"' in t
    # .trained only after the final checkpoint; a stopped segment is success without it
    done = t[t.index("if grep -q '\\[SAVE\\] final checkpoint'"):]
    assert done.index('touch "$RUN/.trained"') < done.index('SEGMENT DONE')
    assert 'neither a final checkpoint nor a saved segment' in done
    ev = s[s.index('if has_stage eval; then'):]
    assert '[ -f "$RUN/.trained" ]' in ev
