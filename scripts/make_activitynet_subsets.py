#!/usr/bin/env python3
"""Build the ActivityNet test annotation files every method is evaluated on.

    python3 scripts/make_activitynet_subsets.py          # idempotent; run by every eval launcher

Our ActivityNet copy stores 3 frames per second. A test clip with fewer stored frames than the
frames sampled is replaced by the data loader with a RANDOM other test clip, in our code and in
the baselines' code alike. Those clips are removed from the test annotation instead, one list
per frame count (benchmark_eval/activitynet_excluded/fs<N>.txt):

    datasets/annotations/activitynet/descs_ret_test.json  ->  benchmark_eval/derived/activitynet_test_fs<N>.json

Refuses to write if any excluded clip is absent from the source, so a changed source file
cannot silently shrink the exclusion.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SOURCE = 'datasets/annotations/activitynet/descs_ret_test.json'
EXCLUDED = 'benchmark_eval/activitynet_excluded/fs%d.txt'
DERIVED = 'benchmark_eval/derived/activitynet_test_fs%d.json'
FRAMES = (8, 32)
ID_KEYS = ('clip_id', 'video_id', 'image_id', 'image', 'id')   # the loader's order


def clip_id(entry):
    return str(entry[next(k for k in ID_KEYS if k in entry)])


def excluded(frames):
    return {l.strip() for l in open(os.path.join(ROOT, EXCLUDED % frames))
            if l.strip() and not l.startswith('#')}


def build(frames, annos):
    drop = excluded(frames)
    present = {clip_id(a) for a in annos}
    missing = sorted(drop - present)
    if missing:
        raise SystemExit('FATAL: %d excluded clip(s) not in %s: %s' % (len(missing), SOURCE, missing[:5]))
    kept = [a for a in annos if clip_id(a) not in drop]
    out = os.path.join(ROOT, DERIVED % frames)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    data = json.dumps(kept, sort_keys=True).encode()
    tmp = '%s.%d.tmp' % (out, os.getpid())
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, out)        # concurrent launchers write identical bytes; last rename wins
    clips = len({clip_id(a) for a in kept})
    print('activitynet %2d frames: %d of %d test clips (%d excluded) -> %s  sha256 %s'
          % (frames, clips, len(present), len(present) - clips, DERIVED % frames,
             hashlib.sha256(data).hexdigest()[:16]))
    return clips


def main():
    src = os.path.join(ROOT, SOURCE)
    if not os.path.isfile(src):
        raise SystemExit('FATAL: %s not found (run from the cluster checkout)' % src)
    annos = json.load(open(src))
    for n in FRAMES:
        build(n, annos)
    return 0


if __name__ == '__main__':
    sys.exit(main())
