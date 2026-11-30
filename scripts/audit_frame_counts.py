#!/usr/bin/env python3
"""Header frame count vs frames that actually decode, per test clip.  Read-only.

The loader spaces its samples over OpenCV's CAP_PROP_FRAME_COUNT. Where the header claims more
frames than the file holds, the last samples fall past the end, fail to decode, and the loader
appends random frames instead (vision_mapper.py). This measures, per clip:

  header   cv2 CAP_PROP_FRAME_COUNT
  decoded  frames cv2 actually returns reading the file front to back
  decord   len(decord.VideoReader) -- an independent demuxer's count
  fps      cv2 CAP_PROP_FPS

    python3 scripts/audit_frame_counts.py --bench audiocaps --out experiments/results/harvest/frame_counts_audiocaps.txt
"""
import argparse
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_video_reads import clips  # noqa: E402


def count(item):
    import cv2
    vdir, id_ = item
    path = os.path.join(vdir, id_) + '.mp4'
    if not os.path.isfile(path):
        return id_, None, None, None, None
    cap = cv2.VideoCapture(path)
    header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    decoded = 0
    while cap.grab():
        decoded += 1
    cap.release()
    try:
        import decord
        dlen = len(decord.VideoReader(path))
    except Exception as e:      # reported, not hidden: the column then reads ERR
        dlen = 'ERR:%s' % type(e).__name__
    return id_, header, decoded, dlen, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    vdir, ids = clips(a.bench)
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = sorted(pool.imap_unordered(count, [(vdir, i) for i in ids], chunksize=8))
    absent = [r for r in rows if r[1] is None]
    have = [r for r in rows if r[1] is not None]
    over = [r for r in have if r[1] > r[2]]
    lines = ['%s: header frame count vs frames that decode (%d clips, %d absent)' % (a.bench, len(rows), len(absent)),
             'header > decoded: %d clips   header == decoded: %d   header < decoded: %d'
             % (len(over), sum(r[1] == r[2] for r in have), sum(r[1] < r[2] for r in have))]
    if have:
        secs = sorted(r[2] / r[4] for r in have if r[4])
        lines.append('decoded duration (s): min %.2f  median %.2f  max %.2f'
                     % (secs[0], secs[len(secs) // 2], secs[-1]))
        dec_ok = sum(1 for r in have if isinstance(r[3], int) and r[3] == r[2])
        lines.append('decord length == decoded: %d of %d' % (dec_ok, len(have)))
    lines.append('')
    lines.append('%-36s %7s %8s %7s %7s' % ('clip', 'header', 'decoded', 'decord', 'fps'))
    for r in rows:
        lines.append('%-36s %7s %8s %7s %7s' % (r[0], r[1], r[2], r[3], '%.2f' % r[4] if r[4] else r[4]))
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    open(a.out, 'w').write(text)
    print('\n'.join(lines[:6]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
