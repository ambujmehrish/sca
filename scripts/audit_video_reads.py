#!/usr/bin/env python3
"""Which test clips does the data loader NOT read as-is?  Read-only.

The cluster's data package (upstream GRAM/VAST loader, not committed here) has two test-time
fallbacks, both random:

  data/IndexAnno.py      vision_mapper.read() -> None  =>  the clip is replaced by a RANDOM
                         other test clip ("returns wrong image/video ... use N instead")
  data/vision_mapper.py  a sampled frame fails to decode  =>  RANDOM other frames of the clip
                         are appended until there are enough (no log line)

This replays the mapper's deterministic first pass (OpenCV, as in their code) for every test
clip at every frame count we evaluate, and classifies each clip:

  ok     every first-pass frame decodes: the input is exactly the protocol's frames
  fill   some first-pass frame fails: random replacement frames (input differs run to run)
  subst  the mapper returns None: the clip is replaced by a random other clip
  absent the video file does not exist

    python3 scripts/audit_video_reads.py --shard 0 --nshards 8 --out <dir>
    python3 scripts/audit_video_reads.py --merge <dir>       # -> table on stdout
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps')
# every test frame count we evaluate: 8 everywhere (our protocol) and BaryBind's counts
FRAMES = {'msrvtt': (8,), 'didemo': (8, 32), 'activitynet': (8, 32), 'vatex': (8, 16), 'audiocaps': (8,)}
ID_KEYS = ('clip_id', 'video_id', 'image_id', 'image', 'id')   # IndexAnno's order


def expand(s):
    out = os.path.expandvars(s)
    if '$' in out:
        raise KeyError('unset variable in %r' % s)
    return out if os.path.isabs(out) else os.path.join(ROOT, out)


def clips(bench):
    v = json.load(open(os.path.join(ROOT, 'benchmark_eval/configs_qweight/sca_%s.json' % bench)))['data_cfg']['val'][0]
    assert v['vision_format'] == 'video_rawvideo', (bench, v['vision_format'])
    annos = json.load(open(expand(v['txt'])))
    ids = []
    for a in annos:
        k = next(k for k in ID_KEYS if k in a)
        ids.append(str(a[k]).split('.')[0] if bench == 'audiocaps' else str(a[k]))
    return expand(v['vision']), sorted(set(ids))


def probe(item):
    """Their first pass, verbatim in logic (vision_mapper.read, video_rawvideo, training=False)."""
    import cv2
    import numpy as np
    bench, vdir, id_, frame_counts = item
    path = os.path.join(vdir, id_) + '.mp4'
    if not os.path.isfile(path):
        return [(bench, n, id_, 'absent', 0, 0, 0.0, '') for n in frame_counts]
    size = os.path.getsize(path)
    rows = []
    for n in frame_counts:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if total < n:
            cap.release()
            rows.append((bench, n, id_, 'subst', total, 0, fps, 'cv2 frame count %d < %d' % (total, n)))
            continue
        split = np.array_split(list(range(total)), n)
        idx = [int(s[(len(s) + 1) // 2 - 1]) for s in split]
        bad = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, _ = cap.read()
            if not ret:
                bad.append(i)
        cap.release()
        note = ('failed frames %s of %d (size %d B)' % (bad[:6], total, size)) if bad else ''
        # their fill loop reads random frames until n succeed; it returns None only when the
        # whole clip yields fewer than n readable frames, which a full scan decides
        status = 'ok' if not bad else 'fill'
        if bad:
            cap = cv2.VideoCapture(path)
            good = 0
            while good < n:
                ret = cap.grab()
                if not ret:
                    break
                good += 1
            cap.release()
            if good < n:
                status, note = 'subst', note + '; only %d readable frames' % good
        rows.append((bench, n, id_, status, total, len(bad), fps, note))
    return rows


def run_shard(args):
    items = []
    for b in args.bench:
        vdir, ids = clips(b)
        items += [(b, vdir, i, FRAMES[b]) for i in ids]
    mine = items[args.shard::args.nshards]
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, 'shard_%03d.tsv' % args.shard)
    print('shard %d/%d: %d clips -> %s' % (args.shard, args.nshards, len(mine), out), flush=True)
    with mp.get_context('spawn').Pool(args.workers) as pool, open(out + '.partial', 'w') as f:
        for k, rows in enumerate(pool.imap_unordered(probe, mine, chunksize=4)):
            for r in rows:
                f.write('\t'.join(str(x) for x in r) + '\n')
            if k % 200 == 0:
                print('  %d/%d' % (k, len(mine)), flush=True)
    os.replace(out + '.partial', out)


def merge(d, report=''):
    lines = []
    _print = print

    def print(*a):  # noqa: A001 - tee the table into the report file
        _print(*a)
        lines.append(' '.join(str(x) for x in a))
    rows = []
    for f in sorted(glob.glob(os.path.join(d, 'shard_*.tsv'))):
        rows += [l.rstrip('\n').split('\t') for l in open(f)]
    stat = {}
    for b, n, id_, s, *_ in rows:
        stat.setdefault((b, int(n)), {}).setdefault(s, []).append(id_)
    print('test clips the loader does not read as-is (OpenCV first pass, training=False)\n')
    print('%-12s %6s %7s %6s %6s %6s %7s' % ('benchmark', 'frames', 'clips', 'ok', 'fill', 'subst', 'absent'))
    for b in BENCHES:
        for n in FRAMES[b]:
            s = stat.get((b, n), {})
            tot = sum(len(v) for v in s.values())
            print('%-12s %6d %7d %6d %6d %6d %7d' % (b, n, tot, *(len(s.get(k, [])) for k in ('ok', 'fill', 'subst', 'absent'))))
    print('\nclips that are not ok:')
    for r in sorted(rows):
        if r[3] != 'ok':
            print('  ' + '  '.join(r))
    shards = len(glob.glob(os.path.join(d, 'shard_*.tsv')))
    print('\nshards merged: %d' % shards)
    if report:
        os.makedirs(os.path.dirname(report) or '.', exist_ok=True)
        open(report, 'w').write('\n'.join(lines) + '\n')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--bench', nargs='+', default=list(BENCHES))
    ap.add_argument('--out', default=os.path.join(ROOT, 'workdir/audit_video_reads'))
    ap.add_argument('--merge', default='')
    ap.add_argument('--report', default='')
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge, a.report)
    run_shard(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
