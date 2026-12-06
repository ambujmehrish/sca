"""Training in short, resumable segments.

On this cluster a full-node job of more than about 1 h 15 waits a day or more, while shorter ones
start within hours. With SCA_SEGMENT_MINUTES set, a training process stops after that many
minutes at a step boundary, saves everything the next segment needs, and exits; the next job
resumes (--resume) at exactly that step:

    weights, optimizer state      the usual checkpoint pair (ckpt/model_step_G.pt, optimizer_step_G.pt)
    gradient scaler state         ckpt/scaler_step_G.pt
    step counter, a hash          ckpt/segment.json

The learning-rate schedule and the data order follow from the step counter (the loader skips
the batches already trained). On resume the SHA-256 of the trainable weights is recomputed and
must equal the saved one, so a segment can never continue from weights that were not restored. What is NOT carried over is the position of the random streams (dropout, negative
sampling): a segmented run is the same procedure on the same batches, not a bit-identical one.

Without SCA_SEGMENT_MINUTES nothing here runs.
"""
import hashlib
import json
import os
import time

import torch
import torch.distributed as dist


def minutes_from_env():
    raw = os.environ.get('SCA_SEGMENT_MINUTES', '').strip()
    if not raw:
        return 0.0
    try:
        m = float(raw)
    except ValueError:
        raise ValueError('SCA_SEGMENT_MINUTES=%r is not a number of minutes' % raw)
    if m <= 0:
        raise ValueError('SCA_SEGMENT_MINUTES=%r must be positive' % raw)
    return m


def state_path(ckpt_dir):
    return os.path.join(ckpt_dir, 'segment.json')


def latest_optimizer_step(ckpt_dir):
    """The step --resume continues from (same rule as build_model.load_from_resume), or None."""
    if not os.path.isdir(ckpt_dir):
        return None
    steps = [int(f.split('.pt')[0].split('_')[-1]) for f in os.listdir(ckpt_dir)
             if f.startswith('optimizer_step_') and f.endswith('.pt')]
    return max(steps) if steps else None


def fingerprint(model):
    """SHA-256 over the name and the exact bytes of every trainable weight."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if p.requires_grad:
            h.update(name.replace('module.', '', 1).encode() if name.startswith('module.') else name.encode())
            h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Segment:
    def __init__(self, ckpt_dir, minutes, logger=None):
        self.ckpt_dir, self.minutes, self.logger = ckpt_dir, float(minutes), logger
        self.deadline = time.time() + 60.0 * self.minutes
        self.stopped_at = None

    def time_is_up(self):
        """True on every rank at the same step: rank 0 reads the clock, the others follow."""
        mine = 1 if (not dist.is_initialized() or dist.get_rank() == 0) and time.time() >= self.deadline else 0
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return bool(mine)
        flag = torch.tensor([mine], device='cuda' if torch.cuda.is_available() else 'cpu')
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def save(self, model, optimizer, scaler, global_step, num_train_steps, model_saver):
        """Rank 0 writes the state; every rank records that the segment ended here."""
        self.stopped_at = global_step
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        model_saver.save(model, global_step, optimizer, {}, False)
        torch.save(scaler.state_dict(), os.path.join(self.ckpt_dir, 'scaler_step_%d.pt' % global_step))
        for f in os.listdir(self.ckpt_dir):                     # one scaler file, like the other two
            if f.startswith('scaler_step_') and f != 'scaler_step_%d.pt' % global_step:
                os.remove(os.path.join(self.ckpt_dir, f))
        state = {'global_step': int(global_step), 'num_train_steps': int(num_train_steps),
                 'fingerprint': fingerprint(model), 'minutes': self.minutes}
        with open(state_path(self.ckpt_dir) + '.tmp', 'w') as f:
            json.dump(state, f)
        os.replace(state_path(self.ckpt_dir) + '.tmp', state_path(self.ckpt_dir))
        if self.logger is not None:
            self.logger.info('[SEGMENT] stopped at step %d of %d after %.0f min; state saved, resume to continue'
                             % (global_step, num_train_steps, self.minutes))


def restore(ckpt_dir, model, scaler, start_step, logger=None):
    """Called when a segmented run resumes: load the scaler and verify the restored weights."""
    path = state_path(ckpt_dir)
    if not os.path.isfile(path):
        raise RuntimeError('segmented training resumes at step %d but %s is missing: the previous '
                           'segment did not end cleanly.' % (start_step, path))
    state = json.load(open(path))
    if int(state['global_step']) != int(start_step):
        raise RuntimeError('%s says step %s, the checkpoint pair is at step %d: they are not from '
                           'the same segment.' % (path, state['global_step'], start_step))
    sc = os.path.join(ckpt_dir, 'scaler_step_%d.pt' % start_step)
    if not os.path.isfile(sc):
        raise RuntimeError('%s missing: the gradient scaler of the previous segment was not saved.' % sc)
    scaler.load_state_dict(torch.load(sc, map_location='cpu'))
    got, want = fingerprint(model), str(state['fingerprint'])
    if got != want:
        raise RuntimeError('resumed weights do not match the saved segment (hash %s, saved %s): '
                           'refusing to continue from weights that were not restored.' % (got[:16], want[:16]))
    if logger is not None and (not dist.is_initialized() or dist.get_rank() == 0):
        logger.info('[SEGMENT] resumed at step %d of %s; trainable weights are bit-identical to the saved '
                    'segment (sha256 %s); gradient scaler restored' % (start_step, state['num_train_steps'], got[:16]))
    return state
