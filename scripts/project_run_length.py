#!/usr/bin/env python3
"""Timing run of a training recipe: make its config, then read what it measured.

    project_run_length.py --make-smoke-config <full.json> <smoke.json> <steps>
    project_run_length.py <train log> <full.json>

The second form fails (exit 1) unless the log shows every encoder's adapters receiving gradient
and at least two speed readings; it prints the measured seconds per step, the peak GPU memory,
and the length that projects for the full recipe. Nothing here is a result.
"""
import json
import math
import os
import re
import statistics
import sys

ENCODERS = ('vision_encoder', 'audio_encoder', 'multimodal_encoder')
LORA_RE = re.compile(r'\[LoRA\] (\w+): (\d+) of (\d+) adapter B tensors received gradient')
GRAD_RE = re.compile(r'\[GRAD\] trainable tensors with gradient after the first backward: (.*)$')
KEPT_RE = re.compile(r'\[DATA-FILTER\] \S+ annotation (\d+) -> kept (\d+)')
SPEED_RE = re.compile(r'\[SPEED\] step (\d+) of (\d+): ([\d.]+) s/step over the last (\d+) steps, '
                      r'[\d.]+ h of training steps left, peak GPU memory ([\d.]+) GiB')


def make_smoke_config(full, out, steps):
    c = json.load(open(full))
    train = c['data_cfg']['train']
    if len(train) != 1:
        raise SystemExit('FATAL: %s has %d training sets; a timing run expects one' % (full, len(train)))
    if 'epoch' not in train[0] or 'steps' in train[0]:
        raise SystemExit('FATAL: %s is expected to set "epoch" (and not "steps")' % full)
    train[0]['steps'] = int(steps)          # build_dataloader reads "steps" before "epoch"
    c['data_cfg']['val'] = []               # no validation, so nothing is saved either
    c['run_cfg']['save_best'] = False
    c['run_cfg'].pop('save_final', None)
    with open(out, 'w') as f:
        json.dump(c, f, indent=1)


def read_grad(path):
    """{group: (tensors with gradient, trainable tensors)} from the [GRAD] line, {} if none."""
    out = {}
    for line in open(path, errors='replace'):
        m = GRAD_RE.search(line)
        if m:
            for part in m.group(1).split(', '):
                g, frac = part.rsplit(' ', 1)
                a, b = frac.split('/')
                out[g.strip()] = (int(a), int(b))
    return out


def read_log(path):
    lora, speed, kept = {}, [], None
    for line in open(path, errors='replace'):
        m = KEPT_RE.search(line)
        if m:
            kept = int(m.group(2))
        m = LORA_RE.search(line)
        if m:
            lora[m.group(1)] = (int(m.group(2)), int(m.group(3)))
        m = SPEED_RE.search(line)
        if m:
            speed.append((int(m.group(1)), float(m.group(3)), float(m.group(5))))
    return lora, speed, kept


def full_steps(full, kept=None):
    """Steps of the full recipe, by build_dataloader's rule: (clips // batch) * epochs.

    The training set is the clips the dataset KEEPS (it drops annotated clips whose media is
    not on disk and logs the count), so that number is used when the log has it; the
    annotation count is only the fallback, and it overstates the run."""
    t = json.load(open(full))['data_cfg']['train'][0]
    if kept is None:
        txt = os.path.expandvars(t['txt'])
        if '$' in txt:
            raise SystemExit('FATAL: unset variable in %s' % t['txt'])
        kept = len(json.load(open(txt)))
    return (kept // int(t['batch_size'])) * int(t['epoch']), kept


def report(log, full):
    lora, speed, kept = read_log(log)
    ok = True
    full_ft = json.load(open(full)).get('model_cfg', {}).get('use_lora') is False
    grad = read_grad(log) if full_ft else {}
    for enc in ENCODERS:
        if full_ft:                       # no adapters: the backbone's own tensors must train
            got = grad.get(enc)
            if not got or got[0] == 0:
                print('FAILED: %s tensors with gradient: %s' % (enc, '%d of %d' % got if got else 'no [GRAD] entry'))
                ok = False
            else:
                print('backbone tensors with gradient, %s: %d of %d' % (enc, got[0], got[1]))
            continue
        got = lora.get(enc)
        if not got or got[0] == 0 or got[0] != got[1]:
            print('FAILED: %s adapters with gradient: %s' % (enc, '%d of %d' % got if got else 'no log line'))
            ok = False
        else:
            print('adapters with gradient, %s: %d of %d' % (enc, got[0], got[1]))
    if len(speed) < 2:
        print('FAILED: %d speed reading(s) in %s; two are needed' % (len(speed), log))
        return 1
    per_step = statistics.median(s for _, s, _ in speed)
    peak = max(p for _, _, p in speed)
    print('speed readings (s/step): %s' % ', '.join('%.2f' % s for _, s, _ in speed))
    print('median %.2f s/step; peak GPU memory %.1f GiB (rank 0)' % (per_step, peak))
    steps, clips = full_steps(full, kept)
    hours = steps * per_step / 3600
    print('full recipe: %d clips%s -> %d steps -> %.1f h of training steps'
          % (clips, ' kept by the dataset' if kept else ' in the annotation file (the dataset may keep fewer)',
             steps, hours))
    print('  (startup and the validation passes during training come on top)')
    print('suggested time limit: %d h' % int(math.ceil(hours * 1.25 + 0.75)))
    return 0 if ok else 1


def main(argv):
    if len(argv) == 5 and argv[1] == '--make-smoke-config':
        make_smoke_config(argv[2], argv[3], argv[4])
        return 0
    if len(argv) == 3:
        return report(argv[1], argv[2])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
