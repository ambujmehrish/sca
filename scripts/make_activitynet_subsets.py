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

    python3 scripts/make_activitynet_subsets.py --audio  # also the matched-audio subset

PMRL's and BaryBind's own loaders keep a test clip only if its audio file exists, so on
ActivityNet they score 4,684 of the 4,916 clips. --audio writes exactly that set,
benchmark_eval/derived/activitynet_test_fs8_audio.json (the 8-frame subset minus the clips
without an audio file), so that every method can be scored on the same clips.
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
AUDIO_DERIVED = 'benchmark_eval/derived/activitynet_test_fs8_audio.json'
AUDIO_CFG = 'benchmark_eval/configs_anet_audio/sca_activitynet.json'   # names the audio directory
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


def ids_hash(ids):
    """One fingerprint of a set of test clips (repeats kept), the same in every log that states it."""
    return hashlib.sha256('\n'.join(sorted(str(i) for i in ids)).encode()).hexdigest()[:16]


def build_audio(audio_dir=None):
    """The 8-frame subset restricted to clips whose audio file exists (what the baselines' own
    loaders keep). Refuses an audio directory that is missing or that keeps no clip."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hypergram_audio_shim import find_source
    if audio_dir is None:
        raw = json.load(open(os.path.join(ROOT, AUDIO_CFG)))['data_cfg']['val'][0]['audio']
        audio_dir = os.path.expandvars(raw)
        if '$' in audio_dir:
            raise SystemExit('FATAL: unset variable in the audio directory %r' % raw)
    if not os.path.isdir(audio_dir):
        raise SystemExit('FATAL: audio directory %s not found' % audio_dir)
    annos = json.load(open(os.path.join(ROOT, DERIVED % 8)))
    kept = [a for a in annos if find_source(audio_dir, clip_id(a)) is not None]
    if not kept:
        raise SystemExit('FATAL: no test clip has an audio file in %s' % audio_dir)
    out = os.path.join(ROOT, AUDIO_DERIVED)
    data = json.dumps(kept, sort_keys=True).encode()
    tmp = '%s.%d.tmp' % (out, os.getpid())
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, out)
    ids = [clip_id(a) for a in kept]
    print('activitynet  8 frames, clips with audio: %d of %d (%d without an audio file) -> %s  ids sha256 %s'
          % (len(ids), len(annos), len(annos) - len(ids), AUDIO_DERIVED, ids_hash(ids)))
    return ids


def main():
    src = os.path.join(ROOT, SOURCE)
    if not os.path.isfile(src):
        raise SystemExit('FATAL: %s not found (run from the cluster checkout)' % src)
    annos = json.load(open(src))
    for n in FRAMES:
        build(n, annos)
    if '--audio' in sys.argv[1:]:
        build_audio()
    return 0


if __name__ == '__main__':
    sys.exit(main())
