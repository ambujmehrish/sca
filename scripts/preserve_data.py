#!/usr/bin/env python3
"""Copy what the paper's results depend on from scratch to WORK, before scratch is purged.

    python3 scripts/preserve_data.py --dest $WORK_ROOT/sca_data [--dry-run]

Scratch on Leonardo deletes files about 40 days after they were written. This copies, and
changes nothing at the source:

  test media   the video and audio files of every test clip of MSR-VTT, DiDeMo, ActivityNet
               and VATEX (AudioCaps already lives on WORK, re-encoded), into
               <dest>/Multimodal_HyperGraph_Dataset/<same relative path as under $DATA_ROOT>,
               so that pointing DATA_ROOT at that directory later needs no config change
  checkpoints  the final model file of the reported run, the seed runs, the ablation arms and
               the full fine-tune -> <dest>/ckpt/<run>/ckpt/
  barybind     the BaryBind checkpoint directory -> <dest>/barybind_ckpt/
  outputs      evaluation outputs and saved score matrices -> <dest>/workdir/

Every file is copied to a temporary name and renamed; a file already at the destination with
the source's size is skipped, so the job can be run again after a time limit. Each copy is
checked by size and a sample by SHA-256. Refuses to start if the copy would use more than
--max-fraction of the free space at the destination. A test clip without a video file is an
error (the evaluations need it); a clip without audio is counted and reported (ActivityNet has
232 such clips: there is no audio to copy).
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repro_common import anno_ids  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DATA_PREFIX = '${DATA_ROOT}/'
DATA_NAME = 'Multimodal_HyperGraph_Dataset'
# benchmark -> (config naming its media directories, annotation listing EVERY test clip used at
# any frame count; for ActivityNet that is the source file, not a per-frame-count subset)
BENCHES = {
    'msrvtt': ('benchmark_eval/configs_qweight/sca_msrvtt.json', None),
    'didemo': ('benchmark_eval/configs_qweight/sca_didemo.json', None),
    'activitynet': ('benchmark_eval/configs_qweight/sca_activitynet.json',
                    'datasets/annotations/activitynet/descs_ret_test.json'),
    'vatex': ('benchmark_eval/configs_qweight/sca_vatex.json', None),
}
# training runs whose final model file is kept; the first must exist
RUNS = ('fixed_t9_qweight_only', 'fixed_s1_t9_seed51', 'fixed_s2_t9_seed52', 'fixed_h1_no_qweight',
        'fixed_g11_train_nomask', 'fixed_g10_mask0', 'fixed_g8_sem0', 'fixed_g6_lambda0', 'fixed_h2_full_ft')
OUTPUT_DIRS = ('workdir/fixed', 'workdir/rerank_swap/dumps', 'workdir/anet_audio', 'workdir/pmrl_eval',
               'workdir/parity')


def by_stem(directory):
    """{file name without extension: [file names]} of a flat media directory (the loader's rule)."""
    out = {}
    for name in os.listdir(directory):
        out.setdefault(os.path.splitext(name)[0], []).append(name)
    return out


def media_plan(repo, data_root, dest, problems, notes):
    pairs = []
    for bench, (cfg, anno) in BENCHES.items():
        entry = json.load(open(os.path.join(repo, cfg)))['data_cfg']['val'][0]
        ids = sorted(set(anno_ids(os.path.join(repo, anno or entry['txt']))))
        for kind, required in (('vision', True), ('audio', False)):
            raw = entry[kind]
            if not raw.startswith(DATA_PREFIX):
                problems.append('%s %s directory %r is not under ${DATA_ROOT}' % (bench, kind, raw))
                continue
            rel = raw[len(DATA_PREFIX):]
            src_dir = os.path.join(data_root, rel)
            if not os.path.isdir(src_dir):
                problems.append('%s %s directory %s not found' % (bench, kind, src_dir))
                continue
            stems = by_stem(src_dir)
            missing = [i for i in ids if i not in stems]
            if missing and required:
                problems.append('%s: %d test clip(s) have no video file in %s, e.g. %s'
                                % (bench, len(missing), src_dir, missing[:3]))
            notes.append('%-12s %-6s %5d test clips, %5d with a file, %d without  (%s)'
                         % (bench, kind, len(ids), len(ids) - len(missing), len(missing), rel))
            for i in ids:
                for name in stems.get(i, []):
                    pairs.append((os.path.join(src_dir, name), os.path.join(dest, DATA_NAME, rel, name)))
    return pairs


def step_of(path):
    m = re.search(r'model_step_(\d+)\.pt$', path)
    return int(m.group(1)) if m else -1


def checkpoint_plan(repo, dest, problems, notes):
    pairs = []
    for run in RUNS:
        files = sorted(glob.glob(os.path.join(repo, 'workdir_pretrain', run, 'ckpt', 'model_step_*.pt')), key=step_of)
        if not files:
            (problems if run == RUNS[0] else notes).append('checkpoint: no model_step_*.pt for %s' % run)
            continue
        pairs.append((files[-1], os.path.join(dest, 'ckpt', run, 'ckpt', os.path.basename(files[-1]))))
        notes.append('checkpoint   %-26s %s' % (run, os.path.basename(files[-1])))
    return pairs


def tree_plan(src, dst):
    pairs = []
    for base, _, files in os.walk(src, followlinks=True):
        for name in files:
            p = os.path.join(base, name)
            pairs.append((p, os.path.join(dst, os.path.relpath(p, src))))
    return pairs


def size(path):
    return os.stat(path).st_size            # follows symlinks: the content's size


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def copy_one(src, dst):
    """Copy src to dst (temporary name, then rename). Returns 'skipped' or 'copied'; raises if the
    copy's size differs from the source's."""
    want = size(src)
    if os.path.isfile(dst) and size(dst) == want:
        return 'skipped'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = '%s.part.%d' % (dst, os.getpid())
    shutil.copyfile(src, tmp)
    got = size(tmp)
    if got != want:
        os.remove(tmp)
        raise IOError('%s: copied %d bytes, the source has %d' % (dst, got, want))
    os.replace(tmp, dst)
    return 'copied'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', required=True)
    ap.add_argument('--repo', default=ROOT)
    ap.add_argument('--data-root', default=os.environ.get('DATA_ROOT', ''))
    ap.add_argument('--barybind', default=os.path.join(os.environ.get('SCRATCH_ROOT', ''), 'sca_runs', 'barybind_ckpt'))
    ap.add_argument('--max-fraction', type=float, default=0.8)
    ap.add_argument('--sample', type=int, default=200)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--report', default=None)
    args = ap.parse_args()
    if not args.data_root or not os.path.isdir(args.data_root):
        sys.exit('FATAL: DATA_ROOT %r is not a directory' % args.data_root)
    dest = os.path.abspath(args.dest)
    if os.path.commonpath([dest, os.path.abspath(args.data_root)]) == os.path.abspath(args.data_root):
        sys.exit('FATAL: the destination is inside DATA_ROOT')

    problems, notes, groups = [], [], []
    groups.append(('test media', media_plan(args.repo, args.data_root, dest, problems, notes)))
    groups.append(('checkpoints', checkpoint_plan(args.repo, dest, problems, notes)))
    if os.path.isdir(args.barybind):
        groups.append(('barybind', tree_plan(args.barybind, os.path.join(dest, 'barybind_ckpt'))))
    else:
        problems.append('BaryBind checkpoint directory %s not found' % args.barybind)
    out_pairs = []
    for d in OUTPUT_DIRS:
        src = os.path.join(args.repo, d)
        if os.path.isdir(src):
            out_pairs += tree_plan(src, os.path.join(dest, d))
        else:
            notes.append('outputs: %s not there (skipped)' % d)
    groups.append(('outputs', out_pairs))

    lines = ['preserve_data: %s -> %s%s' % (args.data_root, dest, '  (dry run)' if args.dry_run else ''), '']
    lines += notes + ['']
    todo = 0
    for name, pairs in groups:
        total = sum(size(s) for s, _ in pairs)
        need = sum(size(s) for s, d in pairs if not (os.path.isfile(d) and size(d) == size(s)))
        todo += need
        lines.append('%-12s %7d files %8.1f GiB, still to copy %8.1f GiB' % (name, len(pairs), total / 2 ** 30, need / 2 ** 30))
    os.makedirs(dest, exist_ok=True)
    st = os.statvfs(dest)
    free = st.f_bavail * st.f_frsize
    lines.append('to copy %.1f GiB; free at the destination %.1f GiB' % (todo / 2 ** 30, free / 2 ** 30))

    def finish(code):
        text = '\n'.join(lines) + '\n'
        if args.report:
            os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
            with open(args.report, 'w') as f:
                f.write(text)
        print(text)
        return code

    if problems:
        lines += ['', 'NOT COPIED, problems:'] + ['  ' + p for p in problems]
        return finish(2)
    if todo > args.max_fraction * free:
        lines.append('NOT COPIED: that is more than %.0f%% of the free space' % (100 * args.max_fraction))
        return finish(3)
    if args.dry_run:
        return finish(0)

    done = {'copied': 0, 'skipped': 0}
    for name, pairs in groups:
        for src, dst in pairs:
            done[copy_one(src, dst)] += 1
    every = [p for _, pairs in groups for p in pairs]
    bad = [d for s, d in every if not os.path.isfile(d) or size(d) != size(s)]
    rng = random.Random(0)
    sample = rng.sample(every, min(args.sample, len(every)))
    bad += [d for s, d in sample if sha256(s) != sha256(d)]
    lines += ['', 'copied %d files, %d already there; all %d checked by size, %d by SHA-256'
              % (done['copied'], done['skipped'], len(every), len(sample))]
    if bad:
        lines += ['FAILED: %d file(s) differ from their source, e.g. %s' % (len(bad), bad[:3])]
        return finish(4)
    lines += ['PRESERVED OK',
              'To use the copy once the scratch data is gone: set DATA_ROOT=%s in sca_env.rc' % os.path.join(dest, DATA_NAME),
              '(test sets only: training needs the training media, which are not copied).']
    return finish(0)


if __name__ == '__main__':
    sys.exit(main())
