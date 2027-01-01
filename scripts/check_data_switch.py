#!/usr/bin/env python3
"""Can the jobs read their data from the preserved copies instead of scratch?  CPU, read-only
except for ONE symbolic link it may create inside the copy on WORK.

    python3 scripts/check_data_switch.py --new-root <WORK copy of the dataset root> \
        [--link-train <directory of the training-set copy>] [--report FILE]

Scratch deletes files about 40 days after they were written. The test clips were copied to
<WORK>/sca_data/Multimodal_HyperGraph_Dataset and the training set to the IscrC_HYMISS work area
(scripts/preserve_data.py). This checks that pointing DATA_ROOT at the copy gives every job the
same files:

  link    --link-train: make <new-root>/vast27m_150k a symbolic link to the training-set copy,
          so one DATA_ROOT serves training and evaluation. Nothing is linked over an existing
          directory, and nothing on scratch is touched.
  check   for the reranker-training entry and the five benchmark configs: every path written
          under ${DATA_ROOT} exists under the new root; every annotated clip has the same media
          files there, of the same size, as under the current DATA_ROOT (while that still exists).

It changes no setting. If everything matches it prints the one line to put in sca_env.rc.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preserve_data import DATA_PREFIX, TRAIN_DIR, by_stem  # noqa: E402
from repro_common import anno_ids  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TRAIN_CFG = 'config/sca/reranker/P3_listwise.json'
BENCH_CFG = 'benchmark_eval/configs_qweight/sca_%s.json'
BENCHES = ('msrvtt', 'didemo', 'activitynet', 'vatex', 'audiocaps')


def link_train(new_root, target, problems, notes):
    link = os.path.join(new_root, TRAIN_DIR)
    if not os.path.isdir(target):
        problems.append('training-set copy %s not found' % target)
        return
    if os.path.islink(link):
        if os.path.realpath(link) != os.path.realpath(target):
            problems.append('%s already links to %s, not to %s' % (link, os.path.realpath(link), target))
        else:
            notes.append('link    %s -> %s (already there)' % (link, target))
    elif os.path.exists(link):
        notes.append('link    %s is a real directory: left as it is' % link)
    else:
        os.symlink(target, link)
        notes.append('link    %s -> %s (created)' % (link, target))


def entries(repo):
    """[(name, entry)]: the data entries the reranker training and the evaluations read."""
    out = [('training', json.load(open(os.path.join(repo, TRAIN_CFG)))['data_cfg']['train'][0])]
    for b in BENCHES:
        p = os.path.join(repo, BENCH_CFG % b)
        for e in json.load(open(p))['data_cfg']['val']:
            out.append((b, e))
    return out


def check_entry(name, entry, repo, old_root, new_root, problems, notes):
    raw_txt = entry['txt']
    under = lambda raw: raw.startswith(DATA_PREFIX)                      # noqa: E731
    resolve = lambda raw, root: os.path.join(root, raw[len(DATA_PREFIX):]) if under(raw) else (  # noqa: E731
        raw if os.path.isabs(os.path.expandvars(raw)) else os.path.join(repo, raw))
    txt_new = os.path.expandvars(resolve(raw_txt, new_root))
    if not os.path.isfile(txt_new):
        problems.append('%s: annotation file %s not found' % (name, txt_new))
        return
    if under(raw_txt):
        txt_old = resolve(raw_txt, old_root)
        if os.path.isfile(txt_old) and os.path.getsize(txt_old) != os.path.getsize(txt_new):
            problems.append('%s: annotation file differs in size between %s and %s' % (name, txt_old, txt_new))
    ids = sorted(set(anno_ids(txt_new)))
    # a test clip without a video is an error; the training loader keeps only the clips whose
    # files exist (the annotation lists 150,154, 137,636 are usable), so there it is a count
    for kind, required in (('vision', name != 'training'), ('audio', False)):
        raw = entry.get(kind)
        if not raw:
            continue
        if not under(raw):
            notes.append('%-12s %-6s %s: not under DATA_ROOT, the switch does not move it' % (name, kind, raw))
            continue
        new_dir, old_dir = resolve(raw, new_root), resolve(raw, old_root)
        if not os.path.isdir(new_dir):
            problems.append('%s %s: %s not found' % (name, kind, new_dir))
            continue
        new = by_stem(new_dir)
        old = by_stem(old_dir) if os.path.isdir(old_dir) else None
        have = [i for i in ids if i in new]
        if old is None:
            if required and len(have) < len(ids):
                problems.append('%s %s: %d clip(s) without a file in the copy (scratch is gone: nothing to compare)'
                                % (name, kind, len(ids) - len(have)))
            notes.append('%-12s %-6s %6d clips, %6d with a file in the copy; scratch directory gone'
                         % (name, kind, len(ids), len(have)))
            continue
        lost = [i for i in ids if sorted(old.get(i, [])) != sorted(new.get(i, []))]
        sized = [i for i in ids if i not in lost and any(
            os.path.getsize(os.path.join(old_dir, f)) != os.path.getsize(os.path.join(new_dir, f)) for f in new.get(i, []))]
        if lost or sized:
            problems.append('%s %s: %d clip(s) with other files in the copy, %d with another size, e.g. %s'
                            % (name, kind, len(lost), len(sized), (lost + sized)[:3]))
        if required and len(have) < len(ids) and not lost:
            problems.append('%s %s: %d clip(s) have no file on scratch either' % (name, kind, len(ids) - len(have)))
        notes.append('%-12s %-6s %6d clips, %6d with a file in the copy, %d differ from scratch'
                     % (name, kind, len(ids), len(have), len(lost) + len(sized)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new-root', required=True)
    ap.add_argument('--old-root', default=os.environ.get('DATA_ROOT', ''))
    ap.add_argument('--link-train', default='')
    ap.add_argument('--repo', default=ROOT)
    ap.add_argument('--report', default='')
    args = ap.parse_args()
    new_root, old_root = os.path.abspath(args.new_root), os.path.abspath(args.old_root)
    problems, notes = [], []
    if not os.path.isdir(new_root):
        problems.append('new root %s not found' % new_root)
    elif new_root == old_root:
        notes.append('DATA_ROOT already is %s: the check compares the copy with itself' % new_root)
    if not problems and args.link_train:
        link_train(new_root, os.path.abspath(args.link_train), problems, notes)
    if not problems:
        for name, entry in entries(args.repo):
            check_entry(name, entry, args.repo, old_root, new_root, problems, notes)
    lines = ['data switch check: DATA_ROOT %s -> %s' % (old_root, new_root), ''] + notes + ['']
    if problems:
        lines += ['NOT READY:'] + ['  ' + p for p in problems]
    else:
        lines += ['COPIES COMPLETE: every clip the reranker training and the five evaluations read is in the copy.',
                  'Nothing was switched. To read from the copy, put this line in sca_env.rc:',
                  '  export DATA_ROOT=%s' % new_root]
    text = '\n'.join(lines)
    print(text)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, 'w') as f:
            f.write(text + '\n')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
