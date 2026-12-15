"""scripts/reencode_videos.py: every frame survives, once, in order, at high fidelity."""
import os
import shutil
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
cv2 = pytest.importorskip('cv2')
pytest.importorskip('decord')
import numpy as np  # noqa: E402
import reencode_videos as rv  # noqa: E402

pytestmark = pytest.mark.skipif(rv.find_ffmpeg() is None, reason='no ffmpeg here')


def _video(path, n=45, fps=15.0, size=(96, 64)):
    """A clip whose frames are all different (a moving gradient plus the frame number)."""
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    for i in range(n):
        img = np.stack([(xx * 2 + i * 5) % 256, (yy * 3 + i * 7) % 256, (xx + yy + i) % 256], -1).astype(np.uint8)
        cv2.putText(img, str(i), (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        w.write(img)
    w.release()


def test_reencode_keeps_every_frame_in_order_at_high_psnr(tmp_path):
    src, dst = str(tmp_path / 'a.mp4'), str(tmp_path / 'out.mp4')
    _video(src)
    _, dec, _ = rv.counts(src)
    rv.reencode(rv.find_ffmpeg(), src, dst)
    assert rv.counts(dst) == (dec, dec, dec)
    fa, fb = rv.frames(src), rv.frames(dst)
    assert len(fa) == len(fb) == dec
    ps = [rv.psnr(x, y) for x, y in zip(fa, fb)]
    assert min(ps) > rv.MIN_PSNR, min(ps)
    # order: each re-encoded frame is closest to the original frame with the same index
    for i in (0, dec // 2, dec - 1):
        d = [float(np.mean(np.abs(fb[i].astype(float) - f.astype(float)))) for f in fa]
        assert int(np.argmin(d)) == i
    assert not os.path.exists(dst + '.part.mp4')


def test_a_failing_encode_leaves_no_output(tmp_path):
    bad = tmp_path / 'broken.mp4'
    bad.write_bytes(b'not a video')
    dst = str(tmp_path / 'out.mp4')
    with pytest.raises(RuntimeError):
        rv.reencode(rv.find_ffmpeg(), str(bad), dst)
    assert not os.path.exists(dst) and not os.path.exists(dst + '.part.mp4')
