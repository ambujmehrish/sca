#!/usr/bin/env python3
"""Re-encode a benchmark's test videos so the frame count in each file's header is true.

    python3 scripts/reencode_videos.py --bench audiocaps --out <dir> --report <txt>

WHY. 621 of the 704 AudioCaps test videos declare more frames in their header than they hold
(experiments/results/harvest/frame_counts_audiocaps.txt). Every data loader in this comparison
spaces its samples over the header count, so the last 1-3 of 8 samples fall past the end of
the file and are replaced -- for every method alike -- and no AudioCaps number is usable.

WHAT. Each video's frames are decoded and written again, every frame once, in order, at the
same frame rate (ffmpeg, H.264, CRF 17, -vsync passthrough: no frame is dropped or repeated).
Audio is not touched: the benchmark reads it from separate files, which are copied unchanged
next to the videos so the re-encoded benchmark does not depend on the original location.

CHECKS, all hard (a clip that fails is reported and the job exits non-zero; nothing is
replaced or skipped silently):
  - every output: header frame count == frames OpenCV decodes == decord's length
                  == frames the ORIGINAL decodes (the video is the same video, only its
                  container is corrected)
  - fidelity on a fixed sample of clips: mean PSNR of every re-encoded frame against the
    original decoded frame >= MIN_PSNR
A clip already re-encoded and passing the checks is kept (the job can be resumed).
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_video_reads import clips  # noqa: E402

MIN_PSNR = 35.0
SAMPLE = 20


def find_ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                       # reported below, not guessed
        return None


def counts(path):
    """(header, decoded by OpenCV, decord length)"""
    import cv2
    cap = cv2.VideoCapture(path)
    header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    decoded = 0
    while cap.grab():
        decoded += 1
    cap.release()
    import decord
    return header, decoded, len(decord.VideoReader(path))


def frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def psnr(a, b):
    import numpy as np
    mse = float(np.mean((a.astype('float64') - b.astype('float64')) ** 2))
    return float('inf') if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def reencode(ffmpeg, src, dst):
    tmp = dst + '.part.mp4'
    cmd = [ffmpeg, '-nostdin', '-y', '-v', 'error', '-i', src, '-map', '0:v:0', '-an',
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p',
           '-vsync', 'passthrough', tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError('ffmpeg exit %d: %s' % (r.returncode, r.stderr.strip()[-300:]))
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True)
    ap.add_argument('--out', required=True, help='new benchmark root: <out>/videos, <out>/audios')
    ap.add_argument('--video-src', required=True, help='directory of the original .mp4 files')
    ap.add_argument('--audio-src', required=True, help='directory of the original .wav files')
    ap.add_argument('--report', required=True)
    a = ap.parse_args()

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.exit('FATAL: no ffmpeg on PATH and no imageio_ffmpeg in this environment')
    _, ids = clips(a.bench)                    # the test ids; the videos come from --video-src
    vdir = a.video_src
    if os.path.abspath(vdir) == os.path.abspath(os.path.join(a.out, 'videos')):
        sys.exit('FATAL: --video-src is the output directory')
    vout, aout = os.path.join(a.out, 'videos'), os.path.join(a.out, 'audios')
    os.makedirs(vout, exist_ok=True)
    os.makedirs(aout, exist_ok=True)
    ver = subprocess.run([ffmpeg, '-version'], capture_output=True, text=True).stdout.splitlines()[:1]

    audio_by_stem = {}
    for name in os.listdir(a.audio_src):
        audio_by_stem.setdefault(os.path.splitext(name)[0], []).append(name)
    rows, bad = [], []
    for i, id_ in enumerate(sorted(ids)):
        src, dst = os.path.join(vdir, id_ + '.mp4'), os.path.join(vout, id_ + '.mp4')
        try:
            o_header, o_dec, _ = counts(src)
            if not (os.path.isfile(dst) and counts(dst) == (o_dec, o_dec, o_dec)):
                reencode(ffmpeg, src, dst)
            n = counts(dst)
            ok = n == (o_dec, o_dec, o_dec)
            rows.append((id_, o_header, o_dec, n[0], n[1], n[2], 'ok' if ok else 'MISMATCH'))
            if not ok:
                bad.append(id_)
        except Exception as e:
            rows.append((id_, '-', '-', '-', '-', '-', 'ERROR %s' % str(e)[:120]))
            bad.append(id_)
        # the audio file(s) of this clip, whatever their extension: copied unchanged
        names = audio_by_stem.get(id_, [])
        if not names:
            rows[-1] = rows[-1][:-1] + (rows[-1][-1] + '; NO AUDIO FILE',)
            bad.append(id_)
        for name in names:
            s_, d_ = os.path.join(a.audio_src, name), os.path.join(aout, name)
            if os.path.isdir(s_):
                shutil.copytree(s_, d_, dirs_exist_ok=True)
            elif not (os.path.isfile(d_) and os.path.getsize(d_) == os.path.getsize(s_)):
                shutil.copy2(s_, d_)
        if (i + 1) % 100 == 0:
            print('%d / %d done, %d failing' % (i + 1, len(ids), len(set(bad))), flush=True)

    rng = random.Random(0)
    good = [r[0] for r in rows if r[-1] == 'ok']
    fid = []
    for id_ in rng.sample(good, min(SAMPLE, len(good))):
        fa, fb = frames(os.path.join(vdir, id_ + '.mp4')), frames(os.path.join(vout, id_ + '.mp4'))
        if len(fa) != len(fb):
            fid.append((id_, len(fa), len(fb), float('nan')))
            bad.append(id_)
            continue
        p = sum(min(psnr(x, y), 99.0) for x, y in zip(fa, fb)) / max(len(fa), 1)
        fid.append((id_, len(fa), len(fb), p))
        if p < MIN_PSNR:
            bad.append(id_)

    lines = ['%s re-encoded: %d test videos -> %s' % (a.bench, len(ids), vout),
             'encoder: %s; libx264 CRF 17, yuv420p, -vsync passthrough, audio stream dropped' % (ver[0] if ver else ffmpeg),
             'audio: the files of %d clips copied unchanged to %s' % (sum(1 for i in ids if i in audio_by_stem), aout),
             'clips failing a check: %d' % len(set(bad)), '',
             'fidelity on %d sampled clips (mean PSNR over every frame, re-encoded vs original decode; need >= %.0f dB):'
             % (len(fid), MIN_PSNR)]
    lines += ['  %-36s frames %4s / %4s   PSNR %6.2f dB' % f for f in fid]
    lines += ['', '%-36s %7s %8s | %7s %8s %7s  %s' % ('clip', 'header', 'decoded', 'header', 'decoded', 'decord', 'check'),
              '%-36s %16s | %24s' % ('', 'original', 're-encoded')]
    lines += ['%-36s %7s %8s | %7s %8s %7s  %s' % r for r in rows]
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:6 + len(fid)]))
    if bad:
        print('FAILED: %d clip(s) did not pass: %s' % (len(set(bad)), ', '.join(sorted(set(bad))[:10])))
        return 1
    print('ALL %d clips pass: header == decoded == decord == original decoded frames' % len(ids))
    return 0


if __name__ == '__main__':
    sys.exit(main())
